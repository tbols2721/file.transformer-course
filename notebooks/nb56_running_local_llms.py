# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Notebook 56: Local LLM serving, the arithmetic and the protocol, without a GPU
#
# Companion to [Chapter 56: Running local LLMs on the DGX Spark](../tutorial/56_running_local_llms.md).
# The code comes from the chapter's folder `code/local_llms/`: `arithmetic.py` (memory and bandwidth arithmetic),
# `client.py` (a 30-line Chat Completions client), `bench_local.py` (the streaming benchmark: `payload`, `events`,
# `measure`, `main`) and `summarize.py` (recomputes the chapter's comparison table from the recorded responses).
# Nothing is copied.
#
# **Which path runs.** The chapter serves real models with vLLM and llama.cpp on a GPU. This notebook runs on a
# CPU with no model, no Docker and no network, so it takes two routes, and every cell says which:
# - **Recorded evidence (read-only).** The measured numbers come from the chapter's stored runs under `runs/56/`:
#   `arithmetic.txt`, `comparison/qwen.json`, `comparison/llama.json` and the power logs. The notebook recomputes
#   the chapter's tables from them and plots them. It never writes there.
# - **A stand-in server for the protocol.** To exercise the chapter's real client and benchmark code, the notebook
#   starts a tiny HTTP server on this machine's loopback address (`127.0.0.1`, reachable only from this machine).
#   It speaks the same Chat Completions protocol as vLLM, including streaming, but it is **not a language model**:
#   it replies with canned words at a pace you choose. It is the same idea as the stub in the chapter's own test
#   file `test_local_llms.py`. What it demonstrates faithfully is the *wire format and the measurement*, not
#   model quality or real speed.
#
# **What you can tinker with** (look for `# <- edit me`)
# - a model's parameter count, bytes per weight and the machine's memory and bandwidth
# - the layer count, head count and head width in the key/value cache arithmetic
# - the stand-in server's pace: delay before the first token and delay per token
# - the prompt, `max_tokens` and whether the stream includes a usage record
# - which recorded deployment and prompt to look at
#
# **Run time:** about 10 seconds (several seconds are the stand-in server deliberately pausing between tokens).
#
# **How to read this notebook.** Before each code cell a text cell says what the cell does, gives a *Say it aloud*
# line and a *Predict first* prompt. Write your prediction down, then run the cell. After it, *What to notice*
# points at the result. The remarks describe the default values. Times measured live (the stand-in server's)
# vary by a few milliseconds from run to run; the recorded numbers do not.

# %% [markdown]
# ## 0. Setup
#
# The cell loads the chapter's two importable scripts as modules. `arithmetic.py` and `summarize.py` are plain
# scripts that print when run, so a helper, `run_script(name)`, executes one with `runpy.run_path` (run a Python
# file inside this process) and returns the lines it printed.
#
# **Say it aloud:** "`runpy.run_path(file)` runs the file as if I had typed `python file`, in this process."
#
# **Predict first:** the chapter measures speed in tokens per second. Name two different clocks you could start
# and stop to measure "how fast" a streamed answer is.

# %%
import contextlib
import http.client
import io
import json
import os
import runpy
import shutil
import statistics
import sys
import tempfile
import threading
import time
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"                         # nothing here downloads anything
os.environ.pop("LOCAL_LLM_API_KEY", None)                  # the client would send it as a header; not needed here

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, ".")
from nbhelpers import CODE

sys.path.insert(0, str(CODE / "local_llms"))
import bench_local as bench
import client

# %matplotlib inline
ROOT = CODE.parent
RUNS = ROOT / "runs" / "56"                                # recorded evidence: read, never written
TMP = Path(tempfile.mkdtemp(prefix="nb56_"))


def run_script(name):
    """Run code/local_llms/<name> in this process; return the lines it prints."""
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        runpy.run_path(str(CODE / "local_llms" / name), run_name="__main__")
    return captured.getvalue().rstrip().splitlines()


print("chapter code:", (CODE / "local_llms").relative_to(ROOT), "| recorded evidence:", RUNS.relative_to(ROOT))
print("the benchmark's three prompts:", list(bench.PROMPTS))
print("scratch folder: $TMP")

# %% [markdown]
# **What to notice.** Two clocks the chapter uses: time until the *first* piece of text arrives (TTFT, time to
# first token) and time for the *whole* response. They answer different questions, and section 5 measures both.

# %% [markdown]
# ## 1. Will it fit? Weights in bytes
#
# A model's weights occupy `parameters * bytes per parameter`. The bytes per parameter depend on the number
# format: 2 for 16-bit floats (`bf16`), 1 for 8-bit (`fp8`), half a byte for 4-bit (`int4`).
#
# One trap the chapter spells out: **GB** means `10^9` bytes and **GiB** means `2^30` bytes (about 7% more).
# Hardware is advertised in GB; Linux tools such as `free -g` report GiB. Convert before comparing.
#
# **Say it aloud:** "Eight billion parameters at two bytes each is sixteen gigabytes, which is fourteen point nine
# gibibytes."
#
# **Predict first:** a 70-billion-parameter model in 4-bit weights: how many GB? Does it fit in 128 GB with room
# for anything else?

# %%
PARAMS_BILLION = 70.0                                      # <- edit me
BYTES_PER_WEIGHT = {"bf16": 2.0, "fp8": 1.0, "int4": 0.5}  # <- edit me: add a format
MEMORY_GB = 128.0                                          # <- edit me: your machine's memory in decimal GB

for name, b in BYTES_PER_WEIGHT.items():
    gb = PARAMS_BILLION * b                                # billions of parameters * bytes each = GB
    gib = gb * 1e9 / 2**30
    print(f"{PARAMS_BILLION:.0f}B parameters as {name:4s}: {gb:6.1f} GB = {gib:6.1f} GiB "
          f"-> {'fits' if gb < MEMORY_GB else 'does NOT fit'} in {MEMORY_GB:.0f} GB "
          f"({MEMORY_GB * 1e9 / 2**30:.1f} GiB), leaving {MEMORY_GB - gb:.1f} GB")

arithmetic = run_script("arithmetic.py")
print("\nthe chapter's script, arithmetic.py (first 12 lines):")
for line in arithmetic[:12]:
    print("  " + line)
print("identical to the recorded runs/56/arithmetic.txt:", arithmetic == (RUNS / "arithmetic.txt").read_text().rstrip().splitlines())

# %% [markdown]
# **What to notice.** The 70B model fits only in the smaller formats, and "fits" is not "runs": the remaining
# memory must also hold the key/value cache (next section), the runtime and the operating system. The script's
# output is line for line the recorded file, so the table in §56.2 can be regenerated on any machine.

# %% [markdown]
# ## 2. How fast could it possibly go? The bandwidth ceiling
#
# To produce one token, the model reads (nearly) all of its *active* weights from memory once. Memory can only be
# read so fast: the chapter's archived figure for this machine is 262 GB per second. That gives an upper bound on
# single-sequence speed:
#
# `ideal tokens/s = bandwidth in GB/s / (active parameters in billions * bytes per weight)`
#
# "Active" matters for mixture-of-experts models: the `30B-A3B` row is a 30-billion-parameter model that uses
# about 3 billion per token. All 30 must be *stored*; only 3 are *read* each step.
#
# **Say it aloud:** "Ideal tokens per second is bytes per second the memory can deliver, over bytes one token
# needs."
#
# **Predict first:** which is faster in this ideal, an 8B dense model or the 30B model with 3B active? Which needs
# more memory?

# %%
BANDWIDTH_GB_S = 262.0                                     # <- edit me: memory read bandwidth (the chapter's figure)
MODELS = [("3B", 3, 3), ("8B", 8, 8), ("30B-A3B", 30, 3), ("70B", 70, 70)]   # <- edit me: (name, total B, active B)

table = {}
for name, total, active in MODELS:
    for fmt, b in BYTES_PER_WEIGHT.items():
        table[name, fmt] = (total * b, BANDWIDTH_GB_S / (active * b))
print(f"{'model':9s} {'format':6s} {'weights GB':>10s} {'ideal tok/s':>12s}")
for (name, fmt), (gb, rate) in table.items():
    print(f"{name:9s} {fmt:6s} {gb:10.1f} {rate:12.2f}")

fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
x = np.arange(len(MODELS)); width = 0.8 / len(BYTES_PER_WEIGHT)
for k, fmt in enumerate(BYTES_PER_WEIGHT):
    axes[0].bar(x + k * width, [table[m[0], fmt][0] for m in MODELS], width, label=fmt)
    axes[1].bar(x + k * width, [table[m[0], fmt][1] for m in MODELS], width, label=fmt)
axes[0].axhline(MEMORY_GB, color="#c0392b", linestyle="--", linewidth=1)
axes[0].text(-0.3, MEMORY_GB, f"memory: {MEMORY_GB:.0f} GB", ha="left", va="bottom", color="#c0392b", fontsize=9)
axes[0].set_ylabel("weights (GB)"); axes[0].set_title("What must be stored", fontsize=10)
axes[1].set_ylabel("ideal tokens per second"); axes[1].set_title("What must be read per token", fontsize=10)
for ax in axes:
    ax.set_xticks(x + width * (len(BYTES_PER_WEIGHT) - 1) / 2); ax.set_xticklabels([m[0] for m in MODELS]); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The two panels order the models differently. The 30B-A3B model stores ten times what the 3B
# model stores (left) and has the same ideal speed (right), because both read 3 billion parameters per token.
# Halving the bytes per weight doubles the ceiling. This is an *ideal*: it ignores the key/value cache, the
# compute itself and everything else. Section 6 puts it beside a measurement, and shows what it means when a
# measurement lands *above* the "ceiling".

# %% [markdown]
# ## 3. The key/value cache: memory that grows with the conversation
#
# During generation each layer keeps the keys and values of every token so far (Chapter 45's cache). Its size per
# token is
#
# `2 (keys and values) * layers * key/value heads * head width * bytes per number`
#
# and it is multiplied by the context length. The chapter's worked example uses 32 layers, 8 key/value heads and
# a head width of 128 in 16-bit numbers.
#
# **Say it aloud:** "Two times layers times K V heads times head width times bytes each: that many bytes for every
# token of context."
#
# **Predict first:** work out `2 * 32 * 8 * 128 * 2` bytes. Then: how many GiB for a 32,768-token context?

# %%
LAYERS, KV_HEADS, HEAD_WIDTH, BYTES_EACH = 32, 8, 128, 2   # <- edit me (the chapter's example)

per_token = 2 * LAYERS * KV_HEADS * HEAD_WIDTH * BYTES_EACH
print(f"per token: 2 * {LAYERS} * {KV_HEADS} * {HEAD_WIDTH} * {BYTES_EACH} = {per_token} bytes = {per_token / 1024:.0f} KiB")
contexts = [2**k for k in range(12, 19)]
for context in contexts:
    print(f"context {context:7d} tokens: {per_token * context / 2**30:6.2f} GiB")
print("the script's line for this configuration:", arithmetic[12])

fig, ax = plt.subplots(figsize=(6.2, 3.2))
for bytes_each, label in ((2, "16-bit cache"), (1, "8-bit cache")):
    ax.plot(contexts, [2 * LAYERS * KV_HEADS * HEAD_WIDTH * bytes_each * c / 2**30 for c in contexts], marker="o", label=label)
ax.set_xscale("log", base=2)
ax.set_xticks(contexts); ax.set_xticklabels([f"{c // 1024}K" for c in contexts])
ax.set_xlabel("context length (tokens)"); ax.set_ylabel("key/value cache for ONE sequence (GiB)")
ax.set_title("The cache doubles every time the context doubles", fontsize=10)
ax.legend(fontsize=9)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The per-token figure is 128 KiB, so a 32K context costs 4 GiB and a 256K context 32 GiB,
# the numbers in §56.2, *for one sequence*. Serving several users at once multiplies it again. This is why the
# chapter's launcher makes you choose a context preset before starting: the context length is a memory decision.

# %% [markdown]
# ## 4. The protocol: a request, a response
#
# Every server in the chapter (vLLM, llama.cpp) exposes the same HTTP interface, the **Chat Completions** API:
# you `POST` a JSON document to `/v1/chat/completions` and get a JSON document back. Because the interface is
# the same, a client written once works with any of them.
#
# The cell defines the **stand-in server** described at the top and starts it on `127.0.0.1` with port `0`, which
# asks the operating system for any free port. It is not a model: it answers with words from a fixed sentence.
# It supports the three requests the chapter's tools make: `GET /v1/models`, a non-streaming `POST`, and a
# streaming `POST`.
#
# **Say it aloud:** "The server listens on loopback, port chosen by the system. The base address of the API ends
# in slash v one."
#
# **Predict first:** which fields must a request body contain for the server to know *what to answer* and *when to
# stop*?

# %%
MODEL_NAME = "stand-in-not-a-model"                        # <- edit me
PREFILL_DELAY = 0.15                                       # <- edit me: seconds before the first token (reading the prompt)
TOKEN_DELAY = 0.02                                         # <- edit me: seconds between tokens
CANNED = ("A local model server reads its weights from memory once for every token it writes and "
          "keeps the keys and values of earlier tokens in a cache").split()


class StandIn(BaseHTTPRequestHandler):
    """Speaks the Chat Completions wire format. Not a language model: it emits canned words at a set pace."""
    mode = "normal"                                        # or "no_usage" / "truncated", to imitate faulty servers

    def log_message(self, *args):                          # keep the notebook's output free of access-log lines
        pass

    def send_json(self, status, document):
        data = json.dumps(document).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/models":
            self.send_json(200, {"object": "list", "data": [{"id": MODEL_NAME, "object": "model"}]})
        else:
            self.send_json(404, {"error": {"message": f"no route {self.path}"}})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/v1/chat/completions" or body.get("model") != MODEL_NAME:
            self.send_json(404, {"error": {"message": f"The model `{body.get('model')}` does not exist."}})
            return
        budget = body.get("max_tokens", 16)
        words = [CANNED[i % len(CANNED)] for i in range(min(budget, 2 * len(CANNED)))]
        finish = "length" if len(words) == budget else "stop"
        prompt_tokens = sum(len(m["content"].split()) for m in body["messages"])   # a real server uses its tokenizer
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": len(words),
                 "total_tokens": prompt_tokens + len(words)}
        if not body.get("stream"):
            time.sleep(PREFILL_DELAY + TOKEN_DELAY * len(words))
            self.send_json(200, {"id": "chatcmpl-standin", "object": "chat.completion", "model": MODEL_NAME,
                                 "choices": [{"index": 0, "finish_reason": finish,
                                              "message": {"role": "assistant", "content": " ".join(words)}}],
                                 "usage": usage})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def send(event):
            self.wfile.write(("data: " + (event if isinstance(event, str) else json.dumps(event)) + "\n\n").encode())
            self.wfile.flush()

        send({"choices": [{"index": 0, "delta": {"role": "assistant"}}]})
        time.sleep(PREFILL_DELAY)
        for index, word in enumerate(words):
            send({"choices": [{"index": 0, "delta": {"content": word if index == 0 else " " + word}}]})
            time.sleep(TOKEN_DELAY)
        send({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
        if body.get("stream_options", {}).get("include_usage") and self.mode != "no_usage":
            send({"choices": [], "usage": usage})
        if self.mode != "truncated":
            send("[DONE]")


server = ThreadingHTTPServer(("127.0.0.1", 0), StandIn)
threading.Thread(target=server.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{server.server_port}/v1"
print("PATH: stand-in server (not a model) listening on 127.0.0.1, port chosen by the system; base URL ends in /v1")

request_body = dict(model=MODEL_NAME, messages=[dict(role="user", content="Reply with exactly READY")],
                    max_tokens=8, temperature=0)
print("\nthe request body client.chat sends:")
print(json.dumps(request_body, indent=2))
response = client.chat(BASE, MODEL_NAME, "Reply with exactly READY", max_tokens=8)   # <- edit me: prompt, max_tokens
print("\nthe response document:")
print(json.dumps(response, indent=2))
print("\nclient.content(response) ->", repr(client.content(response)))

# %% [markdown]
# **What to notice.** The request names the `model`, carries the conversation as a list of `messages` (each with a
# `role` and `content`), and bounds the answer with `max_tokens`. The response wraps the answer in
# `choices[0].message.content`, says why it stopped in `finish_reason` (`length` means the token budget ran out;
# `stop` means the model ended its answer) and counts tokens in `usage`. The stand-in ignored the instruction
# "Reply with exactly READY": it is not a model. A real server would have answered `READY`.

# %% [markdown]
# ### When the request is wrong
#
# The commonest first error with a local server is a model name that does not match what the server was started
# with. The cell asks the server which models it has (`GET /v1/models`), then sends a wrong name on purpose.
#
# **Say it aloud:** "Status four-oh-four with a JSON error body. The message is in the body, not in the status
# line."
#
# **Predict first:** will `client.chat` return a document with an `error` key, or raise an exception?

# %%
connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
connection.request("GET", "/v1/models")
models = json.load(connection.getresponse())
connection.close()
print("GET /v1/models ->", [entry["id"] for entry in models["data"]])

try:
    client.chat(BASE, "qwen-typo", "hello")
except urllib.error.HTTPError as error:
    print("client.chat raised HTTPError:", error.code, error.reason)
    print("the body the server sent with it:", json.loads(error.read()))
try:
    client.content({"error": {"message": "context length exceeded"}})
except ValueError as error:
    print("client.content on a document with an `error` key raises ValueError:", error)

# %% [markdown]
# **What to notice.** An HTTP error status becomes an exception in `urllib`; the useful explanation is in the
# response *body*, which you must read from the exception. Ask `/v1/models` first: the name there is the only
# name the server accepts, whatever the file on disk is called.

# %% [markdown]
# ## 5. Streaming: what arrives on the wire, and two clocks
#
# With `"stream": true` the server sends the answer piece by piece as **server-sent events** (SSE): text records
# of the form `data: {json}` separated by blank lines, ending with `data: [DONE]`. Each record's `delta` holds the
# new fragment. Asking for `stream_options: {"include_usage": true}` adds one last record with the token counts.
#
# The cell sends a streaming request built by the chapter's `bench.payload(...)`, prints the first and last raw
# lines exactly as they arrive with the time of arrival, then parses the same kind of stream with the chapter's
# `bench.events(...)`.
#
# **Say it aloud:** "Each event is the word data, a colon, and a JSON document. A blank line ends the event.
# The stream ends with data colon DONE in square brackets."
#
# **Predict first:** the first record carries only `{"role": "assistant"}` and no text. Should the clock for
# "time to first token" stop at that record?

# %%
body = bench.payload(MODEL_NAME, "Explain a key/value cache.", 12, "generic")     # <- edit me: prompt and token budget
print("request body from bench.payload:", json.dumps(body))

connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
start = time.monotonic()
connection.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
stream = connection.getresponse()
arrivals = []
for raw in stream:
    line = raw.decode().rstrip("\r\n")
    if line:
        arrivals.append((time.monotonic() - start, line))
connection.close()
print(f"\n{len(arrivals)} data lines arrived. The first three and the last three:")
for seconds, line in arrivals[:3] + arrivals[-3:]:
    print(f"  t={seconds:5.2f}s  {line}")

frames = list(bench.events([(line + "\n").encode() for _, line in arrivals for line in (line, "")]))
text = "".join(choice["delta"].get("content", "") for frame in frames if frame != "[DONE]"
               for choice in json.loads(frame)["choices"])
print("\nbench.events parsed", len(frames), "events; the fragments joined:", repr(text))

# %% [markdown]
# **What to notice.** The role-only record arrives at once; the first *text* arrives after the prefill delay; then
# one fragment per token delay; then a record with `finish_reason`, the usage record, and `[DONE]`. The chapter
# defines TTFT as the time to the first **non-empty content**, so the clock must not stop at the role record.

# %% [markdown]
# ### The chapter's measurement: `bench.measure`
#
# `measure(base, body)` does what the last cell did by hand and returns the two clocks and the throughput:
#
# - `ttft_s`: seconds from sending the request to the first non-empty text;
# - `elapsed_s`: seconds for the whole HTTP exchange;
# - `delivered_tps`: `completion_tokens / elapsed_s`, with `completion_tokens` taken from the server's usage
#   record and **never** estimated by counting chunks (one chunk can hold several tokens, or part of one).
#
# The cell measures the stand-in twice: once as configured, once with a slower per-token pace.
#
# **Say it aloud:** "Delivered tokens per second is completion tokens from the usage record, divided by whole
# request seconds."
#
# **Predict first:** with a prefill delay of 0.15 s and 0.02 s per token, what are the TTFT and the total time for
# 24 tokens? What delivered rate does that give, and how does it compare with `1 / 0.02 = 50` tokens per second?

# %%
TOKENS = 24                                                # <- edit me
timelines = {}
for label, delay in (("as configured", TOKEN_DELAY), ("three times slower per token", 3 * TOKEN_DELAY)):
    saved, TOKEN_DELAY = TOKEN_DELAY, delay                # the handler reads the module-level TOKEN_DELAY
    result = bench.measure(BASE, bench.payload(MODEL_NAME, "Explain a key/value cache.", TOKENS, "generic"))
    TOKEN_DELAY = saved
    expected_total = PREFILL_DELAY + delay * TOKENS
    print(f"{label}: ttft {result['ttft_s']:.2f}s | elapsed {result['elapsed_s']:.2f}s (set pace: {expected_total:.2f}s) | "
          f"tokens {result['completion_tokens']} | delivered {result['delivered_tps']:.1f} tok/s | "
          f"1/token delay = {1 / delay:.1f} tok/s | finish {result['finish_reason']}")
    timelines[label] = (PREFILL_DELAY, delay, result)

fig, ax = plt.subplots(figsize=(6.6, 3.2))
for (label, (prefill, delay, result)), color in zip(timelines.items(), ("#2a9d3a", "#c0392b")):
    times = [0, prefill] + [prefill + delay * k for k in range(1, TOKENS + 1)]
    ax.step(times, [0, 1] + list(range(1, TOKENS + 1)), where="post", color=color,
            label=f"{label}: {result['delivered_tps']:.0f} tok/s delivered")
    ax.axvline(prefill, color="0.6", linestyle=":", linewidth=1)
ax.text(PREFILL_DELAY, TOKENS * 0.55, " TTFT", color="0.3", fontsize=9)
ax.set_xlabel("seconds since the request was sent (the stand-in's set pace)"); ax.set_ylabel("tokens received")
ax.set_title("Time to first token, then a steady rate", fontsize=10)
ax.legend(fontsize=8, loc="lower right")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The delivered rate is *below* one over the per-token delay, because the whole-request clock
# also contains the wait for the first token. For short answers the prefill dominates and the delivered rate looks
# poor; for long answers it approaches the steady rate. That is why the chapter fixes the token budget (256) and
# reports TTFT separately: a "tokens per second" figure without its budget and its clock cannot be compared with
# another.

# %% [markdown]
# ### A benchmark must refuse to guess
#
# Two faulty servers: one never sends the usage record, one drops the connection before `[DONE]`. The stand-in can
# imitate both. `measure` is given each.
#
# **Say it aloud:** "No usage record, no token count, no result."
#
# **Predict first:** the text still arrives in both cases. Could the benchmark count the chunks and report a
# speed anyway? Why does the chapter's code not do that?

# %%
for mode in ("no_usage", "truncated", "normal"):
    StandIn.mode = mode
    try:
        result = bench.measure(BASE, bench.payload(MODEL_NAME, "hello", 8, "generic"))
        print(f"server mode {mode:10s}: measured {result['completion_tokens']} tokens, finish {result['finish_reason']}")
    except ValueError as error:
        print(f"server mode {mode:10s}: ValueError: {error}")
StandIn.mode = "normal"

# %% [markdown]
# **What to notice.** Both faulty streams are rejected with an error. Counting chunks would give *a* number, and
# it would be wrong whenever the server batches several tokens into one chunk; a truncated stream would report a
# speed for an answer that never finished. A missing measurement is better than an invented one.

# %% [markdown]
# ### The whole benchmark, end to end
#
# `bench.main([...])` is the command-line program: a warm-up request, then each of the three prompts `--repeats`
# times, each row saved to the output file as soon as it is measured. Here it runs against the stand-in with a
# small token budget and writes to `$TMP`. The cell hides the per-row lines the program prints (their timings
# change from run to run) and shows the summary rounded.
#
# **Predict first:** the program is asked to write to the same output file a second time. What should a tool that
# records evidence do?

# %%
output = TMP / "standin-bench.json"
with contextlib.redirect_stdout(io.StringIO()):
    summary = bench.main(["--url", BASE, "--repeats", "1", "--tokens", "16", "--output", str(output), "--require-full-budget"])
print("PATH: the chapter's bench_local.main against the stand-in server (not a model)")
print("rows:", len(summary["runs"]), "| tokens per row:", [row["completion_tokens"] for row in summary["runs"]])
print("metric:", summary["metric"], "| cache condition:", summary["cache_condition"])
print(f"overall delivered: {summary['overall_delivered_tps']:.0f} tok/s | median TTFT: {summary['median_ttft_s']:.2f}s")
print("keys saved in the result file:", sorted(json.loads(output.read_text())))
try:
    with contextlib.redirect_stderr(io.StringIO()) as complaint:
        bench.main(["--url", BASE, "--output", str(output)])
except SystemExit as exit_request:
    print("second run with the same --output: exit code", exit_request.code, "|",
          complaint.getvalue().strip().splitlines()[-1].split(": ", 1)[-1])

# %% [markdown]
# **What to notice.** Three rows, each with the full token budget. The result file keeps the prompts, the exact
# request of every row and the raw events, so the table can be recomputed later (the next section does exactly
# that with the chapter's files). The second run is refused: evidence is never overwritten.

# %% [markdown]
# ## 6. The recorded evidence: two real deployments on the DGX Spark
#
# Now the real measurements. `runs/56/comparison/qwen.json` and `llama.json` are the benchmark's output files for
# two deployments of the same model family on the Spark: a 4-bit NVFP4 checkpoint served by vLLM (`qwen`) and a
# GGUF file served by llama.cpp (`llama`; the next cells print its quantisation type from the recorded data). `summarize.py` recomputes the chapter's table from them. The cell runs
# it, then recomputes the first deployment's overall figure by hand.
#
# **Say it aloud:** "Overall tokens per second is all completion tokens over all elapsed seconds; not the average
# of the per-request rates."
#
# **Predict first:** each deployment has 6 rows of 256 tokens. If the six requests took 70 seconds in total, what
# is the overall rate?

# %%
print("PATH: recorded evidence (runs/56/comparison/*.json and runs/56/*/power.csv), recomputed by summarize.py\n")
for line in run_script("summarize.py"):
    print(line)

recorded = {name: json.loads((RUNS / "comparison" / f"{name}.json").read_text()) for name in ("qwen", "llama")}
rows = recorded["qwen"]["runs"]
tokens, seconds = sum(r["completion_tokens"] for r in rows), sum(r["elapsed_s"] for r in rows)
print(f"\nby hand, qwen: {len(rows)} rows, {tokens} tokens in {seconds:.2f} s -> {tokens / seconds:.2f} tok/s overall")
print(f"mean of the six per-request rates instead: {statistics.mean(r['delivered_tps'] for r in rows):.2f} tok/s")
print("model names served:", {name: data["models"]["data"][0]["id"] for name, data in recorded.items()})

fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.3))
prompts = list(bench.PROMPTS)
x = np.arange(len(prompts))
for k, (name, color) in enumerate((("qwen", "#4878a8"), ("llama", "#e08a2e"))):
    data = recorded[name]["runs"]
    medians = [statistics.median(r["delivered_tps"] for r in data if r["prompt"] == p) for p in prompts]
    axes[0].bar(x + (k - 0.5) * 0.38, medians, 0.38, color=color, label=name)
    for p_index, p in enumerate(prompts):
        points = [r["delivered_tps"] for r in data if r["prompt"] == p]
        axes[0].scatter([p_index + (k - 0.5) * 0.38] * len(points), points, color="black", s=12, zorder=3)
    axes[1].scatter([r["ttft_s"] for r in data], [r["delivered_tps"] for r in data], color=color, label=name, s=30)
axes[0].set_xticks(x); axes[0].set_xticklabels(prompts)
axes[0].set_ylabel("delivered tokens per second")
axes[0].set_title("Median per prompt (dots: the two repeats)", fontsize=10); axes[0].legend(fontsize=8)
axes[1].set_xlabel("time to first token (s)"); axes[1].set_ylabel("delivered tokens per second")
axes[1].set_title("Every recorded request", fontsize=10); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The table is the one in §56.10, regenerated from the stored responses. The by-hand overall
# rate equals the table's `Overall tok/s` for `qwen`; the mean of the per-request rates is a different number,
# because slow requests count for more seconds. The speed depends on the *prompt* as much as on the deployment:
# the planning prompt is the slowest for both. And the deployment with the higher throughput also has the shorter
# time to first token here, which is not a law, just this pair.

# %% [markdown]
# ### Measured against the ceiling
#
# Section 2's ideal for this model, taken from the chapter's `arithmetic.py`, can now be put beside the measured
# overall rate. The script prints two ideal figures: one assuming pure 4-bit weights for 27 billion parameters,
# and a cruder one dividing the bandwidth by the size of the checkpoint files.
#
# **Predict first:** an *upper bound* should be above the measurement. Is it?

# %%
ideal_int4 = float(arithmetic[-3].split(":")[1].split()[0])
ideal_files = float(arithmetic[-2].split(":")[1].split()[0])
measured = {name: sum(r["completion_tokens"] for r in data["runs"]) / sum(r["elapsed_s"] for r in data["runs"])
            for name, data in recorded.items()}
print(arithmetic[-3]); print(arithmetic[-2])
print(f"measured overall, qwen (vLLM): {measured['qwen']:.2f} tok/s = {measured['qwen'] / ideal_int4:.2f} x the "
      f"pure-int4 ideal, {measured['qwen'] / ideal_files:.2f} x the file-size proxy")
llama_meta = recorded["llama"]["models"]["data"][0]["meta"]           # llama.cpp reports the file it loaded
llama_proxy = BANDWIDTH_GB_S / (llama_meta["size"] / 1e9)
print(f"llama.cpp file: {llama_meta['ftype']}, {llama_meta['size'] / 1e9:.1f} GB, {llama_meta['n_params'] / 1e9:.2f}B parameters "
      f"-> file-size proxy {llama_proxy:.2f} tok/s")
print(f"measured overall, llama: {measured['llama']:.2f} tok/s = {measured['llama'] / llama_proxy:.2f} x its file-size proxy")

# %% [markdown]
# **What to notice.** Both measured rates are *above* their file-size proxies, and the vLLM one is above the
# pure-int4 figure too. A "ceiling" that is beaten was not a ceiling: one of its assumptions does not describe
# the work actually done. §56.2 draws exactly this conclusion and no more: the result rules out "one delivered
# token per full read of the weights" as a description of these deployments. It does **not** say which omitted
# term is responsible. The chapter lists the candidates (accepted speculative tokens in the vLLM deployment, the
# subset of tensors actually read per token, file bytes that never enter decoding) and states that it has no
# measurement that separates them. Treat the arithmetic as a prediction you can lose: it told you what to
# expect, and losing it told you where to look next.

# %% [markdown]
# ## Try it
#
# Four exercises. For each: change the thing, **write your prediction down**, run, compare. A worked answer cell
# follows each and runs for real.
#
# ### Try it 1: your own model
#
# A 27-billion-parameter dense model in 4-bit weights, with a 32-layer, 8-KV-head, 128-wide, 16-bit cache at a
# 32K context. Predict the weights in GB, the cache in GiB, the total in GiB and the ideal speed.

# %%
params, bytes_each, context = 27.0, 0.5, 32768
weights_gb = params * bytes_each
cache_gib = 2 * 32 * 8 * 128 * 2 * context / 2**30
print(f"weights: {weights_gb:.1f} GB = {weights_gb * 1e9 / 2**30:.1f} GiB")
print(f"cache at {context} tokens: {cache_gib:.2f} GiB")
print(f"total: {weights_gb * 1e9 / 2**30 + cache_gib:.1f} GiB of {MEMORY_GB * 1e9 / 2**30:.1f} GiB")
print(f"ideal speed: {BANDWIDTH_GB_S} / ({params} * {bytes_each}) = {BANDWIDTH_GB_S / (params * bytes_each):.2f} tok/s")
print("the script's own line:", arithmetic[-3])

# %% [markdown]
# The weights are converted to GiB before adding the cache, which is already in GiB. The ideal speed is the
# figure `arithmetic.py` prints for this model.

# %% [markdown]
# ### Try it 2: how long must an answer be for the prefill to stop mattering?
#
# With the stand-in's settings, compute (no server needed) the delivered rate for answers of 8, 32, 128 and 512
# tokens. Predict the token count at which the delivered rate reaches 90% of the steady rate.

# %%
steady = 1 / TOKEN_DELAY
for n in (8, 32, 128, 512):
    delivered = n / (PREFILL_DELAY + TOKEN_DELAY * n)
    print(f"{n:4d} tokens: {delivered:5.1f} tok/s delivered = {100 * delivered / steady:.0f}% of the steady {steady:.0f} tok/s")
needed = 0.9 * PREFILL_DELAY / (0.1 * TOKEN_DELAY)
print(f"90% is reached when n >= 9 * prefill / token delay = {needed:.1f} tokens")

# %% [markdown]
# From `n / (prefill + delay * n) = 0.9 / delay` you get `n = 9 * prefill / delay`. The longer the prefill (a long
# prompt, a cold cache), the longer the answer must be before "tokens per second" describes the model and not the
# wait.

# %% [markdown]
# ### Try it 3: an event split over several `data:` lines
#
# SSE allows one event to span several `data:` lines; a parser must join them with newlines. It also allows
# comment lines starting with `:` (servers send them as heartbeats). Feed `bench.events` a hand-written stream
# with both and predict how many events come out.

# %%
wire = [b": heartbeat\n", b"\n",
        b'data: {"choices": [{"delta":\n', b'data:  {"content": "Hi"}}]}\n', b"\n",
        b"data: [DONE]\n", b"\n"]
parsed = list(bench.events(wire))
print("events:", len(parsed))
for event in parsed:
    print("  ", repr(event))
print("first event parses as JSON:", json.loads(parsed[0]))

# %% [markdown]
# Two events: the comment produces none, the two `data:` lines form one event joined by a newline (still valid
# JSON), and `[DONE]` is the second. A parser that treated every line as one JSON document would have failed on
# the split event.

# %% [markdown]
# ### Try it 4: which recorded prompt varies most between repeats?
#
# Each prompt was run twice per deployment. For each deployment and prompt, compute the gap between the two
# delivered rates. Predict whether the gaps are small compared with the difference between the deployments.

# %%
for name, data in recorded.items():
    for p in prompts:
        rates = [r["delivered_tps"] for r in data["runs"] if r["prompt"] == p]
        print(f"{name:6s} {p:12s} repeats {[round(rate, 2) for rate in rates]} gap {max(rates) - min(rates):.2f} tok/s")
difference = measured["qwen"] - measured["llama"]
print(f"difference between the deployments' overall rates: {difference:.2f} tok/s")

# %% [markdown]
# Compare each printed gap with the printed difference between deployments: a comparison is only meaningful when
# the thing being compared is larger than the run-to-run variation. Two repeats give a first look at that
# variation, not an estimate of it; the chapter says the same of its own table.

# %% [markdown]
# ## Clean up
#
# The stand-in server is stopped and the scratch folder deleted.

# %%
server.shutdown()
server.server_close()
shutil.rmtree(TMP)
print("stand-in server stopped; scratch folder removed:", not TMP.exists())
