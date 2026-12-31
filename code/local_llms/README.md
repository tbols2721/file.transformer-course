# Chapter 56 local serving tools

All Python tools use the standard library except the reused Chapter 33 server
and optional lm-eval integration. CPU tests require the existing pytest.

From the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/local_llms/test_local_llms.py -q
.venv/bin/python code/local_llms/arithmetic.py
```

`client.py` is a 30-line non-streaming client. It takes a `/v1` API base,
a served model name and a positional prompt. `LOCAL_LLM_API_KEY` is optional;
never put a real key in a report or command argument.

```bash
.venv/bin/python code/local_llms/client.py --url http://127.0.0.1:8019/v1 \
  --model qwen38-unsloth-nvfp4 'Reply with exactly READY'
bash code/local_llms/health_check.sh http://127.0.0.1:8019
.venv/bin/python code/local_llms/bench_local.py --url http://127.0.0.1:8019 \
  --engine vllm --require-full-budget --output runs/56/my-new-comparison.json
```

Client/benchmark commands require a live server **owned by a lock-holding
lifecycle**. They do not launch a GPU process or acquire a second lock.
Generic benchmark mode avoids proprietary fields and labels cache state uncontrolled.
It requires usage in the stream; missing usage or incomplete SSE fails explicitly.
The socket timeout is per blocking operation. Use a surrounding lifecycle timeout
for a total experiment deadline. Output includes prompt text and responses: use
synthetic prompts or store private results appropriately.

`serve_vllm.sh` provides the complete bounded Docker lifecycle. Set `MODEL_DIR`
to existing, complete files; HF cache snapshot symlinks must resolve inside the
mounted directory (a dereferenced workspace copy is one option). The default
image is the pre-existing pinned vLLM digest. It never pulls an image.

```bash
MODEL_DIR=/absolute/path/to/checkpoint MODEL_NAME=local-model \
  bash code/local_llms/serve_vllm.sh \
  bash code/local_llms/health_check.sh http://127.0.0.1:8019
```

Optional variables: `PROFILE=generic|qwen38`, `CONTEXT=4096`, `UTIL=0.5`,
`PORT=8019`, `EAGER=0|1`, and inspected `IMAGE` digest. For Qwen3.8 use its
existing revision directory, `PROFILE=qwen38 CONTEXT=32768`. Generic does not
promise every architecture or kernel works. Qwen2.5-0.5B failed in this vLLM
image in both compiled and eager modes; see the retained logs.

The launcher owns `.gpu.lock`, bounds the session to ten minutes, refuses known
conflicts, and removes its container on normal exit, error or termination. Give
it a client command as above to finish earlier. Run from an environment with
working Docker, GPU and user-bus access. Do not wrap it in another acquisition
of the same lock (that would deadlock). No persistent service is installed.

`small_lab.sh` runs the cached Qwen2.5-0.5B through the transparent Chapter 33
Transformers server, then the client, generic benchmark and a two-sample local
lm-eval task. It owns its lock and a five-minute timeout. It requires the existing
HF cache and `runs/56/tasks/` fixtures. Use a new label for another run:

```bash
CH56_LABEL=my-small-run bash code/local_llms/small_lab.sh
```

Optional eval dependency added for this chapter: `tenacity` (see report for
version). The lab does not download weights or datasets. No model outside the
chapter's named preapproved assets is automatically fetched.

The source benchmark and model launchers remain untouched under
`research_notes/file.redux/file.research/`. The reproduction copies under
`runs/56/` redirect only report/cache paths. `serve_profile.md` records the
experiment contract; `runs/56/REPORT.md` contains results and limitations.
