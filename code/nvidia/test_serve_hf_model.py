"""CPU tests for Chapter 33's server and benchmark helpers, on a tiny random Qwen2-shaped model (no download).

    OMP_NUM_THREADS=4 python -m pytest code/nvidia/test_serve_hf_model.py -q
"""

import json
import sys
import threading
import urllib.request
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_decode  # noqa: E402
import serve_hf_model  # noqa: E402

CHAT_TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
                 "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


@pytest.fixture(scope="module")
def tiny():
    """A 2-layer Qwen2 with GQA (4 heads, 2 KV heads) and a byte-level BPE tokenizer trained on a few sentences."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    bpe = Tokenizer(models.BPE())
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=400, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    bpe.train_from_iterator(["the cat sat on the mat", "attention is all you need", "a KV cache stores keys and values"],
                            trainer)
    tok = PreTrainedTokenizerFast(tokenizer_object=bpe, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                  chat_template=CHAT_TEMPLATE)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256, tie_word_embeddings=True)
    model = Qwen2ForCausalLM(cfg).eval()
    return tok, model


def test_kv_bytes_per_token_formula(tiny):
    tok, model = tiny
    # 2 * L * H_kv * D_k * bytes = 2 * 2 * 2 * 8 * 2
    assert bench_decode.kv_bytes_per_token(model.config, torch.bfloat16) == 2 * 2 * 2 * 8 * 2
    assert bench_decode.kv_bytes_per_token(model.config, torch.float32) == 2 * 2 * 2 * 8 * 4


def test_engine_chat_counts_tokens_and_is_greedy_when_temperature_zero(tiny):
    tok, model = tiny
    eng = serve_hf_model.Engine(tok, model, "cpu")
    body = {"messages": [{"role": "user", "content": "the cat"}], "max_tokens": 12, "temperature": 0}
    r1, r2 = eng.chat(body), eng.chat(body)
    assert r1["object"] == "chat.completion" and r1["choices"][0]["message"]["role"] == "assistant"
    assert r1["choices"][0]["message"]["content"] == r2["choices"][0]["message"]["content"]   # greedy is deterministic
    u = r1["usage"]
    assert u["prompt_tokens"] == eng.encode(body["messages"])["input_ids"].shape[1]
    assert 1 <= u["completion_tokens"] <= 12 and u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"]
    assert r1["timing"]["tokens_per_s"] > 0
    assert r1["choices"][0]["finish_reason"] in ("stop", "length")


def test_http_roundtrip_and_stream(tiny):
    tok, model = tiny
    eng = serve_hf_model.Engine(tok, model, "cpu")
    httpd = serve_hf_model.serve(eng, "tiny", "127.0.0.1", 0)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models") as resp:
            assert json.loads(resp.read())["data"][0]["id"] == "tiny"
        body = json.dumps({"messages": [{"role": "user", "content": "sat on"}], "max_tokens": 8, "temperature": 0}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as resp:
            r = json.loads(resp.read())
        assert r["usage"]["completion_tokens"] <= 8
        # streaming: concatenated deltas == the non-streaming text (same greedy decode)
        sbody = json.dumps({"messages": [{"role": "user", "content": "sat on"}], "max_tokens": 8, "temperature": 0,
                            "stream": True}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=sbody,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as resp:
            lines = [l for l in resp.read().decode().split("\n\n") if l.startswith("data: ")]
        assert lines[-1] == "data: [DONE]"
        chunks = [json.loads(l[6:]) for l in lines[:-1]]
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        assert text == r["choices"][0]["message"]["content"]
        assert chunks[-1]["usage"]["completion_tokens"] == r["usage"]["completion_tokens"]
        # bad request
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=b"{}",
                                     headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        assert e.value.code == 400
    finally:
        httpd.shutdown()


def test_bench_fixed_length_batches(tiny):
    """generate with min_new_tokens == max_new_tokens yields exactly (B, T + new) for every batch size."""
    tok, model = tiny
    text = tok.apply_chat_template([{"role": "user", "content": "the cat"}], add_generation_prompt=True, tokenize=False)
    for B in (1, 3):
        enc = tok([text] * B, return_tensors="pt", padding=True, padding_side="left")
        T = enc["input_ids"].shape[1]
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=5, min_new_tokens=5, do_sample=False, pad_token_id=tok.pad_token_id)
        assert out.shape == (B, T + 5)
        assert torch.equal(out[0], out[-1])                        # identical prompts -> identical greedy outputs
