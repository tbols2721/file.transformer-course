"""
serve_hf_model.py -- a minimal OpenAI-compatible chat server around a Hugging Face causal LM (Chapter 33.3).

Plain `transformers` + the Python standard library: no vLLM, no TensorRT-LLM, no FastAPI. One request is
generated at a time (a lock around `generate`), so it is the baseline that the real servers improve on
(continuous batching, paged KV cache, fused kernels: Chapter 22.11, Chapter 33.4).

    HF_HOME=~/file.transformer/work/scratch/hf_cache python code/nvidia/serve_hf_model.py \
        --model Qwen/Qwen2.5-0.5B-Instruct --port 8033

    curl -s http://127.0.0.1:8033/v1/chat/completions -H 'Content-Type: application/json' \
        -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","messages":[{"role":"user","content":"Why is the sky blue?"}],"max_tokens":64}'

Endpoints: GET /v1/models, GET /health, POST /v1/chat/completions (non-streaming, or "stream": true for
server-sent events). Each response carries OpenAI's `usage` block plus a `timing` block (seconds, tokens/s).

    python code/nvidia/serve_hf_model.py --selftest     # start, send one request to itself, print it, exit
"""

import argparse
import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


# ---- model ------------------------------------------------------------------------------------
def pick_device(device):
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def load_model(name, device, dtype):
    """tokenizer + model in `dtype` on `device`, eval mode (Chapter 11.3's three-step pattern, step 1 and 2)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()
    if tok.pad_token_id is None:                                   # some chat tokenizers have no pad token
        tok.pad_token = tok.eos_token
    n_params = sum(p.numel() for p in model.parameters())
    n_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"loaded {name} in {time.perf_counter() - t0:.1f}s: {n_params / 1e6:.1f}M params, "
          f"{n_bytes / 2**20:.0f} MiB of weights in {dtype}, device {device}", flush=True)
    if device == "cuda":
        print(f"torch.cuda.memory_allocated = {torch.cuda.memory_allocated() / 2**20:.0f} MiB", flush=True)
    return tok, model


class Engine:
    """Owns the model and serializes generation. `chat` turns OpenAI messages into one completion."""

    def __init__(self, tok, model, device, max_new_tokens=256):
        self.tok, self.model, self.device = tok, model, device
        self.max_new_tokens = max_new_tokens
        self.lock = threading.Lock()                               # one generate() at a time

    def encode(self, messages):
        """Chat messages -> (1, T) token ids via the model's chat template (Chapter 11.6)."""
        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                           return_dict=True)
        return {k: v.to(self.device) for k, v in ids.items()}      # input_ids (1, T), attention_mask (1, T)

    def gen_kwargs(self, body):
        temperature = float(body.get("temperature", 0.7))
        kw = dict(max_new_tokens=min(int(body.get("max_tokens", self.max_new_tokens)), 4096),
                  pad_token_id=self.tok.pad_token_id)
        if temperature <= 0:
            kw.update(do_sample=False)
        else:
            kw.update(do_sample=True, temperature=temperature, top_p=float(body.get("top_p", 1.0)))
        return kw

    def chat(self, body):
        """Non-streaming completion. Returns an OpenAI-style dict with `usage` and `timing`."""
        inputs = self.encode(body["messages"])
        n_prompt = inputs["input_ids"].shape[1]
        with self.lock, torch.inference_mode():
            if self.device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = self.model.generate(**inputs, **self.gen_kwargs(body))     # (1, T + n_new)
            if self.device == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
        new = out[0, n_prompt:]
        n_new = int(new.numel())
        text = self.tok.decode(new, skip_special_tokens=True)
        finish = "stop" if n_new < self.gen_kwargs(body)["max_new_tokens"] else "length"
        return self.response(body, text, n_prompt, n_new, dt, finish)

    def chat_stream(self, body):
        """Yields OpenAI-style chunk dicts; the last one carries usage + timing."""
        from transformers import TextIteratorStreamer

        inputs = self.encode(body["messages"])
        n_prompt = inputs["input_ids"].shape[1]
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        kw = self.gen_kwargs(body)
        holder = {}

        def run():
            with self.lock, torch.inference_mode():
                holder["out"] = self.model.generate(**inputs, streamer=streamer, **kw)

        t0 = time.perf_counter()
        th = threading.Thread(target=run, daemon=True)
        th.start()
        rid = "chatcmpl-" + uuid.uuid4().hex[:12]
        for piece in streamer:                                         # decoded text as it is produced
            if piece:
                yield {"id": rid, "object": "chat.completion.chunk", "model": body.get("model", ""),
                       "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
        th.join()
        dt = time.perf_counter() - t0
        n_new = int(holder["out"].shape[1] - n_prompt)
        finish = "stop" if n_new < kw["max_new_tokens"] else "length"
        last = {"id": rid, "object": "chat.completion.chunk", "model": body.get("model", ""),
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}
        last.update(self.usage(n_prompt, n_new, dt))
        yield last

    @staticmethod
    def usage(n_prompt, n_new, dt):
        return {"usage": {"prompt_tokens": n_prompt, "completion_tokens": n_new, "total_tokens": n_prompt + n_new},
                "timing": {"seconds": round(dt, 4), "tokens_per_s": round(n_new / dt, 2) if dt > 0 else None}}

    def response(self, body, text, n_prompt, n_new, dt, finish):
        r = {"id": "chatcmpl-" + uuid.uuid4().hex[:12], "object": "chat.completion", "created": int(time.time()),
             "model": body.get("model", ""),
             "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}]}
        r.update(self.usage(n_prompt, n_new, dt))
        return r


# ---- HTTP -------------------------------------------------------------------------------------
def make_handler(engine, model_name):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):                         # quieter than the default
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

        def send_json(self, obj, code=200):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                return self.send_json({"status": "ok"})
            if self.path == "/v1/models":
                return self.send_json({"object": "list", "data": [{"id": model_name, "object": "model"}]})
            self.send_json({"error": "not found"}, 404)

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self.send_json({"error": "not found"}, 404)
            n = int(self.headers.get("Content-Length", 0))
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body.get("messages"), list) or not body["messages"]:
                    return self.send_json({"error": "messages (non-empty list) required"}, 400)
            except json.JSONDecodeError:
                return self.send_json({"error": "invalid JSON"}, 400)
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                for chunk in engine.chat_stream(body):
                    self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                return
            r = engine.chat(body)
            print(f"request: {r['usage']['prompt_tokens']} prompt + {r['usage']['completion_tokens']} new tokens "
                  f"in {r['timing']['seconds']:.2f}s = {r['timing']['tokens_per_s']} tok/s", flush=True)
            self.send_json(r)

    return Handler


def serve(engine, model_name, host, port):
    httpd = ThreadingHTTPServer((host, port), make_handler(engine, model_name))
    httpd.daemon_threads = True
    print(f"serving {model_name} at http://{host}:{port}/v1/chat/completions", flush=True)
    return httpd


def selftest(engine, model_name, host, port):
    """Start the server in a thread, send one chat request through HTTP, print the reply, stop."""
    import urllib.request

    httpd = serve(engine, model_name, host, port)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    body = {"model": model_name, "max_tokens": 64, "temperature": 0,
            "messages": [{"role": "user", "content": "In one sentence, what does a KV cache store?"}]}
    req = urllib.request.Request(f"http://{host}:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        print(json.dumps(json.loads(resp.read()), indent=2))
    httpd.shutdown()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--dtype", default="bf16", choices=list(DTYPES))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8033)
    ap.add_argument("--max-new-tokens", type=int, default=256, help="default when the request has no max_tokens")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    device = pick_device(args.device)
    tok, model = load_model(args.model, device, DTYPES[args.dtype])
    engine = Engine(tok, model, device, args.max_new_tokens)
    with torch.inference_mode():                                    # warm-up: CUDA context, kernel loading
        engine.chat({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "temperature": 0})
    if args.selftest:
        return selftest(engine, args.model, args.host, args.port)
    httpd = serve(engine, args.model, args.host, args.port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
