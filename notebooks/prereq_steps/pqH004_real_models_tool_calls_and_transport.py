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
# # Harness H004 workbench: real models, tool calls and transport evidence
#
# Companion to [harness lesson 004](../../prereq/harness/lessons/004_real_models_tool_calls_and_transport.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the numbers the stand-in model asks to add, the argument texts sent through the validator, the usage rows, the byte at which a stream is cut, the timeout and the byte interval of the slow server, the backoff base, cap and seed, and the secret given to the redaction test. Change one value, predict the new output, run again.
#
# **Safety rules this notebook keeps.** It calls no real model and talks to no other machine. Every server it uses is a scripted stand-in that a cell starts on 127.0.0.1, on a port the operating system chooses, and stops before the cell ends. The stand-in imitates the shape of the lesson's messages; it follows no provider exactly. Figures go into one temporary folder, removed at the end. **Run time:** about 10 seconds.

# %% [markdown]
# ## Step 0: imports, the lesson's figure script, and the stand-in helpers
#
# The cell loads the tools and the lesson's figure script `code/prereq_steps/figures/fH004.py` by its path. It defines `show(draw, **settings)`, which draws one of the lesson's figures with your settings; `serve(answer)`, which starts a stand-in server whose replies come from your function `answer` and stops it when the `with` block ends; and `post(url, doc)`, which sends a JSON document and returns the status and the raw reply.
#
# `HTTPServer` listens for requests, and `BaseHTTPRequestHandler` supplies the handling machinery that our class extends. A thread is a separate path of execution in this process: the server thread waits for requests while the main thread sends them. Calling `serve_forever()` directly would block the main thread. `@contextmanager` lets `serve` use `yield` to provide the URL, pause while the `with` body runs, then resume its cleanup.
#
# A proxy forwards requests on a client's behalf; variables such as `http_proxy` can configure one. `ProxyHandler({})` disables environment proxies. A redirect asks the client to use a new URL; the empty proxy table does not disable redirects. These stand-ins return none.
#
# **Say it aloud:** "with serve of answer as url: inside the block a server listens at url; after the block it is stopped and its thread has ended."
#
# **Predict first:** which address will every `url` start with?

# %%
import email.utils
import http.client
import importlib.util
import json
import random
import re
import shutil
import socket
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn

import matplotlib.pyplot as plt
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fH004.py"
spec = importlib.util.spec_from_file_location("fH004", script)
fH004 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fH004)

TMP = Path(tempfile.mkdtemp(prefix="pqH004_"))
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # no proxy can reroute a request


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__ + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


class ThreadedServer(ThreadingMixIn, HTTPServer):
    """One thread per connection; server_close() waits for the handler threads."""


@contextmanager
def serve(answer):
    """Start a stand-in on 127.0.0.1 (port chosen by the OS). answer(handler, path, body) writes the reply."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            answer(self, self.path, body)

    server = ThreadedServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def reply(handler, status, doc_or_bytes, headers=None, content_type="application/json"):
    """Write one complete HTTP reply from a stand-in handler."""
    body = doc_or_bytes if isinstance(doc_or_bytes, bytes) else json.dumps(doc_or_bytes).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", content_type)
    for name, value in (headers or {}).items():
        handler.send_header(name, value)
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def post(url, doc, timeout=5, headers=None):
    """POST a JSON document; return (status, raw body bytes). HTTP errors return their status, body unread."""
    request = urllib.request.Request(url, data=json.dumps(doc).encode(), method="POST",
                                     headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with OPENER.open(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        error.close()
        return error.code, b""


print("figure functions:", [n for n in ("round_trip", "two_level_json", "sse_wire", "backoff", "timeouts")
                            if hasattr(fH004, n)])

# %% [markdown]
# **What to notice.** Five figure functions. Every `url` will start with `http://127.0.0.1:`: the loopback address, which never leaves this machine. `post` never reads an error body, for the reason the lesson's budgets step gives in idea 5.

# %% [markdown]
# ## Step 1: one request, one reply, two parses
#
# The cell sends the lesson's request document to a stand-in that answers with one function-call item, and parses the reply twice: the HTTP body, then the `arguments` string.
#
# **Say it aloud:** "arguments is a STRING; json dot loads of it is the object."
#
# **Predict first:** what does `type(item["arguments"]).__name__` print? What type does the second `json.loads` return? Does it change the field?

# %%
A, B = 17, 25                                                   # <- edit me: the numbers the stand-in asks to add

ADD_TOOL = {"type": "function", "name": "add", "description": "Add two bounded integers.",
            "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                           "required": ["a", "b"], "additionalProperties": False},
            "strict": True}
request_doc = {"model": "stand-in-model", "tools": [ADD_TOOL],
               "input": [{"role": "user", "content": f"Use the add tool to add {A} and {B}."}]}


def one_call_answer(handler, path, body):
    reply(handler, 200, {"id": "resp_001", "status": "completed",
                         "output": [{"type": "function_call", "id": "fc_001", "call_id": "c7", "name": "add",
                                     "arguments": json.dumps({"a": A, "b": B})}]})


with serve(one_call_answer) as url:
    status, raw = post(url + "/v1/responses", request_doc)
item = json.loads(raw)["output"][0]
print("status:", status, "| item type:", item["type"], "| call_id:", item["call_id"])
print("arguments:", repr(item["arguments"]), "->", type(item["arguments"]).__name__)
print("parsed:", json.loads(item["arguments"]), "->", type(json.loads(item["arguments"])).__name__)
show(fH004.two_level_json)

# %% [markdown]
# **What to notice.** The field stays `str`; parsing it returns a new `dict`. The figure is the same picture: the striped box is where a program that parsed once still holds text. Change `A` and `B`: only the inner string changes; the outer shape stays the same.

# %% [markdown]
# ## Step 2: the round trip, traced
#
# The stand-in asks for `add` until it sees a `function_call_output`, then answers with a message. The harness runs the tool, keeps the call item, appends a correlated result, and sends the conversation again, at most `MAX_REQUESTS` times.
#
# **Say it aloud:** "append the call item, then the output that quotes the same call id."
#
# **Predict first:** how many input items does the second request carry?

# %%
MAX_REQUESTS = 4                                                # <- edit me: the request limit


def round_trip_answer(handler, path, body):
    doc = json.loads(body)
    results = [i for i in doc["input"] if i.get("type") == "function_call_output"]
    if not results:
        reply(handler, 200, {"output": [{"type": "function_call", "id": "fc_1", "call_id": "c7", "name": "add",
                                         "arguments": json.dumps({"a": A, "b": B})}]})
    else:
        total = json.loads(results[0]["output"])["sum"]
        reply(handler, 200, {"output": [{"type": "message", "content": [{"type": "output_text",
                                                                           "text": f"The sum is {total}."}]}]})


TOOLS = {"add": lambda a, b: {"sum": a + b}}
conversation = [{"role": "user", "content": f"Use the add tool to add {A} and {B}."}]
with serve(round_trip_answer) as url:
    for step in range(1, MAX_REQUESTS + 1):
        before = len(conversation)
        item = json.loads(post(url + "/v1/responses", {"model": "stand-in-model", "input": conversation})[1])["output"][0]
        if item["type"] == "function_call":
            result = TOOLS[item["name"]](**json.loads(item["arguments"]))
            conversation += [item, {"type": "function_call_output", "call_id": item["call_id"],
                                    "output": json.dumps(result)}]
            print(f"request {step}: {before} items in -> call {item['call_id']} -> ran add -> {len(conversation)} items")
        else:
            print(f"request {step}: {before} items in -> message {item['content'][0]['text']!r} -> stop")
            break
show(fH004.round_trip)

# %% [markdown]
# **What to notice.** The second request carries 3 items: the user message, the model's call item, and the result for `c7`. Set `MAX_REQUESTS = 1`: the loop ends after the tool ran but before the model saw the result, which is a stop by the limit, not a final answer.

# %% [markdown]
# ## Step 3: the validator, with your own argument texts
#
# The six checks of the lesson's idea 3, in order, each with a fixed error code.
#
# **Say it aloud:** "type of x is int, not isinstance: True must not pass."
#
# **Predict first:** which code does `{"b":25,"a":17}` get? And `{"a":17.0,"b":25}`?

# %%
TEXTS = ['{"a":17,"b":25}', '{"b":25,"a":17}', '{"a":17.0,"b":25}', '{"a":false,"b":25}',
         '{"a":1,"a":2,"b":3}', '{"a":-Infinity,"b":0}']          # <- edit me: add your own texts


class Rejected(ValueError):
    pass


def strict_object(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise Rejected("duplicate_key")
        seen[key] = value
    return seen


def no_constants(text):
    raise Rejected("nonfinite_number")


def validate_add(text, limit=1_000_000):
    if type(text) is not str:
        raise Rejected("arguments_not_a_string")
    try:
        value = json.loads(text, object_pairs_hook=strict_object, parse_constant=no_constants)
    except Rejected:
        raise
    except json.JSONDecodeError:
        raise Rejected("invalid_json") from None
    except (ValueError, RecursionError):
        raise Rejected("json_limit_exceeded") from None
    if type(value) is not dict:
        raise Rejected("not_an_object")
    if set(value) != {"a", "b"}:
        raise Rejected("wrong_fields")
    if any(type(value[k]) is not int for k in ("a", "b")):
        raise Rejected("not_an_integer")
    if any(not -limit <= value[k] <= limit for k in ("a", "b")):
        raise Rejected("out_of_bounds")
    return value["a"], value["b"]


for text in TEXTS:
    try:
        print(f"{text:24} accepted {validate_add(text)}")
    except Rejected as error:
        print(f"{text:24} rejected: {error}")

for label, text in (("5000-digit integer", '{"a":' + "9" * 5000 + ',"b":1}'),
                    ("10000 nested arrays", "[" * 10000 + "0" + "]" * 10000)):
    try:
        validate_add(text)
    except Rejected as error:
        print(label, "-> rejected:", error)

# %% [markdown]
# **What to notice.** Parser limits get `json_limit_exceeded`; duplicate and nonfinite-number codes stay distinct because `Rejected` is caught first. These long inputs are printed only by label. This is not a memory or CPU budget. Key order does not matter (`{"b":25,"a":17}` is accepted), but the number type does: `17.0` is a `float` in Python and is rejected, although its value equals 17. Decide whether that is the contract you want, and write it down; the lesson's contract says actual integers.

# %% [markdown]
# ## Step 4: broken bodies and an HTTP error status
#
# One stand-in path per defect; one fixed error code per path.
#
# **Say it aloud:** "check from the outside in: whole body, JSON, call id, allowed name, inner JSON."
#
# **Predict first:** which code does `/cut-off` produce, and which exception causes it?

# The HTML fixture carries HTTP 200; `502` is body text. An actual HTTP 502 is caught by `post` before body parsing and returned by `classify` as `http_status_502`, with no error-body parsing.
#
# %%
GOOD = {"type": "function_call", "id": "fc_1", "call_id": "c7", "name": "add", "arguments": "{\"a\":17,\"b\":25}"}
VARIANTS = {"/good": GOOD, "/bad-arguments": {**GOOD, "arguments": "{\"a\":17,"},
            "/unknown-tool": {**GOOD, "name": "delete_files"},
            "/missing-id": {k: v for k, v in GOOD.items() if k != "call_id"},
            "/arguments-limit": {**GOOD, "arguments": '{"a":' + "9" * 5000 + ',"b":1}'}}


def broken_answer(handler, path, body):
    if path == "/body-limit":
        return reply(handler, 200, ("[" * 10000 + "0" + "]" * 10000).encode())
    if path == "/http-502":
        return reply(handler, 502, b"<html>502 Bad Gateway</html>", content_type="text/html")
    if path == "/not-json":
        return reply(handler, 200, b"<html>502 Bad Gateway</html>", content_type="text/html")
    full = json.dumps({"output": [GOOD]}).encode()
    if path == "/cut-off":                                      # promise everything, send 40 bytes
        handler.send_response(200)
        handler.send_header("Content-Length", str(len(full)))
        handler.end_headers()
        handler.wfile.write(full[:40])
        return
    reply(handler, 200, {"output": [VARIANTS[path]]})


def classify(url):
    try:
        status, raw = post(url, {})
    except http.client.IncompleteRead:
        return "body_cut_off"
    if status != 200:
        return f"http_status_{status}"
    try:
        item = json.loads(raw)["output"][0]
    except json.JSONDecodeError:
        return "body_not_json"
    except (ValueError, RecursionError):
        return "body_json_limit_exceeded"
    if not item.get("call_id"):
        return "missing_call_id"
    if item.get("name") not in TOOLS:
        return "unknown_tool"
    try:
        return ("ok", json.loads(item["arguments"]))
    except json.JSONDecodeError:
        return "arguments_not_json"
    except (ValueError, RecursionError):
        return "arguments_json_limit_exceeded"


with serve(broken_answer) as url:
    for path in ("/good", "/bad-arguments", "/unknown-tool", "/missing-id", "/not-json", "/http-502", "/cut-off", "/body-limit", "/arguments-limit"):
        print(f"{path:15} -> {classify(url + path)}")

# %% [markdown]
# **What to notice.** `/cut-off` gives `body_cut_off`, raised as `http.client.IncompleteRead` because fewer bytes arrived than `Content-Length` promised. No line prints any text that came from the stand-in's broken body.

# %% [markdown]
# ## Step 5: usage, summed once
#
# **Say it aloud:** "input plus output, per response; reasoning is inside output; unknown stays unknown."
#
# **Predict first:** with the rows below, what total prints? What prints if you add `None` to the list?

# %%
ROWS = [(100, 40, 15), (160, 20, 0), (220, 50, 30)]              # <- edit me: (input, output, reasoning); try adding None


def total_usage(rows):
    if any(row is None for row in rows):
        return None
    for i, o, r in rows:
        assert r <= o, "reasoning must be a subset of output"
    inputs, outputs = sum(r[0] for r in rows), sum(r[1] for r in rows)
    return inputs, outputs, inputs + outputs


print("total (input, output, sum):", total_usage(ROWS))
print("wrong total with reasoning added again:", sum(i + o + r for i, o, r in ROWS) if None not in ROWS else None)

# %% [markdown]
# **What to notice.** `(480, 110, 590)` and the wrong `635`, the original's exercise 6. With a `None` row the total is `None`: a sum that hides a missing response is a made-up number.

# %% [markdown]
# ## Step 6: a stream you can cut at any byte
#
# The stand-in streams the lesson's ten SSE lines and stops after `CUT` bytes. The parser dispatches on blank lines and discards an unfinished event. The plot then cuts the same stream at every possible byte and counts the events that survive.
#
# **Say it aloud:** "a blank line dispatches; the end of the stream discards."
#
# **Predict first:** with `CUT = 100`, which events are dispatched? Is the stream complete?

# %%
CUT = 100                                                        # <- edit me: bytes sent before the connection closes
WIRE = (": a comment line, ignored\n" 'data: {"delta": "The sum "}\n' "\n" 'data: {"delta": "is "}\n' "\n"
        'data: {"delta":\n' 'data:  "42."}\n' "\n" "data: [DONE]\n" "\n").encode()


def sse_answer(handler, path, body):
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.end_headers()
    handler.wfile.write(WIRE[:CUT])


def parse_sse(text):
    """(events, leftover): blank line dispatches, ':' is a comment, one leading space dropped, tail kept apart."""
    events, data = [], []
    *complete, tail = text.split("\n")
    for line in complete:
        line = line.removesuffix("\r")
        if line == "":
            if data:
                events.append("\n".join(data))
            data = []
        elif line.startswith(":"):
            continue
        elif line.startswith("data:"):
            value = line[5:]
            data.append(value[1:] if value.startswith(" ") else value)
    return events, data + ([tail] if tail else [])


with serve(sse_answer) as url:
    status, raw = post(url + "/stream", {})
events, leftover = parse_sse(raw.decode("utf-8", errors="replace"))
print(f"received {len(raw)} of {len(WIRE)} bytes | events: {events}")
print("leftover (discarded):", leftover, "| complete:", "[DONE]" in events)

cuts = range(len(WIRE) + 1)
counts = [len(parse_sse(WIRE[:c].decode("utf-8", errors="replace"))[0]) for c in cuts]
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.step(list(cuts), counts, where="post", color="#0072B2", linewidth=2, label="events dispatched")
ax.axvline(CUT, color="#D55E00", linestyle="--", label=f"CUT = {CUT}")
for pos in [i for i, b in enumerate(WIRE) if b == 10]:
    ax.axvline(pos + 1, color="#BBBBBB", linewidth=0.6)
ax.set_xlabel("bytes received before the connection closed (grey: line ends)")
ax.set_ylabel("events dispatched")
ax.set_yticks(range(max(counts) + 1))
ax.set_title("An event counts only after its blank line arrives")
ax.legend(loc="upper left")
fig.tight_layout()
plt.show()
show(fH004.sse_wire, cut_line=4)

# %% [markdown]
# **What to notice.** The stream is 124 bytes long. With `CUT = 100` the connection closes just after `data:` at the start of line 7: events 1 and 2 are dispatched, and the collected `{"delta":` plus the unfinished `data:` are discarded: incomplete. The step plot rises only at the byte that completes a blank line, never in the middle of a data line. Try `CUT = 123` and `CUT = 124`: the very last byte, the blank line after `data: [DONE]`, decides whether `[DONE]` is seen.

# %% [markdown]
# ## Step 7: timeouts, connect against read
#
# A closed port, a full listen queue, a silent server and a trickling server, each against your timeout. A socket is a network endpoint. Its accept queue holds completed connections until the program takes them with `accept()`. On Linux, the full-queue test uses length > backlog: `listen(0)` lets `filler` occupy one slot, then the next connection waits. Nothing here calls `accept()` to drain it. This is Linux-specific, as the lesson explains.
#
# **Say it aloud:** "the timeout limits each blocking wait, not the whole request."
#
# **Predict first:** with `TIMEOUT = 0.5` and `GAP = 0.3`, which cases fail? With `GAP = 0.6`?

# %%
TIMEOUT = 0.5                                                    # <- edit me: seconds per blocking wait
GAP = 0.3                                                        # <- edit me: seconds between bytes of the slow server
N_BYTES = 4


def slow_answer(handler, path, body):
    if path == "/silent":
        time.sleep(TIMEOUT + 0.5)
        return
    handler.send_response(200)
    handler.send_header("Content-Length", str(N_BYTES))
    handler.end_headers()
    for _ in range(N_BYTES):
        time.sleep(GAP)
        try:
            handler.wfile.write(b"x")
            handler.wfile.flush()
        except OSError:                                          # the client gave up and closed
            return


def attempt(url):
    start = time.monotonic()
    try:
        status, raw = post(url, {}, timeout=TIMEOUT)
        outcome = f"got {len(raw)} bytes"
    except urllib.error.URLError as error:
        outcome = f"URLError({type(error.reason).__name__})"
    except TimeoutError:
        outcome = "TimeoutError"
    took = time.monotonic() - start
    when = ("at once" if took < 0.25 * TIMEOUT else "after about one timeout" if took < 1.6 * TIMEOUT
            else "after more than one timeout")
    return outcome, when


spare = socket.socket()
spare.bind(("127.0.0.1", 0))
closed = spare.getsockname()[1]
spare.close()
print("closed port: ", attempt(f"http://127.0.0.1:{closed}/"))
stuck = socket.socket()
stuck.bind(("127.0.0.1", 0))
stuck.listen(0)
filler = socket.create_connection(stuck.getsockname(), timeout=1.0)
print("full queue:  ", attempt(f"http://127.0.0.1:{stuck.getsockname()[1]}/"))
filler.close()
stuck.close()
with serve(slow_answer) as url:
    print("silent:      ", attempt(url + "/silent"))
    print("trickle:     ", attempt(url + "/trickle"))
show(fH004.timeouts, timeout=TIMEOUT, gap=GAP, n_bytes=N_BYTES)

# %% [markdown]
# **What to notice.** The refusal is immediate; the full queue and the silent server each take about one timeout, but the first arrives wrapped in `URLError` (connection phase) and the second as a bare `TimeoutError` (reading phase). The trickle completes in about `N_BYTES * GAP` seconds as long as `GAP < TIMEOUT`. Set `GAP = 0.6`: now the trickle case fails too. (The full-queue case is Linux behaviour; another system may refuse instead.)

# %% [markdown]
# ## Step 8: retries, `Retry-After`, and backoff with jitter
#
# The stand-in has no paid model computation or durable effects, so these retries are permitted for this fixture. A real 429 or 503 does not prove zero prior work or usage: repeating a POST needs a service guarantee, deduplication, or acceptance of possible repeated work. The client retries only the statuses in its chosen policy, waits for `Retry-After` when given, otherwise for a jittered backoff, and records each wait instead of sleeping.
#
# **Say it aloud:** "uniform between zero and the smaller of cap and base times two to the attempt."
#
# **Predict first:** with the script below, how many attempts, and which wait comes from the header?

# %%
SCRIPT = [(503, {}), (429, {"Retry-After": "2"}), (500, {}), (200, {})]   # <- edit me: (status, headers) in order
BASE, CAP, SEED = 0.5, 8.0, 0                                    # <- edit me
RETRYABLE = {408, 429, 500, 502, 503, 504}
NOW = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)


def retry_after_seconds(value, now):
    """Teaching subset: ASCII delay-seconds or a parseable date with an explicit timezone."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    try:
        if value.isascii() and value.isdigit():
            return int(value)
        when = email.utils.parsedate_to_datetime(value)
        if when.tzinfo is None:
            return None
        return max(0.0, (when - now).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def scripted_answer(handler, path, body):
    status, headers = queue.pop(0)
    reply(handler, status, {"ok": status == 200}, headers=headers)


def call_with_retries(url, rng, max_attempts=5):
    waits = []
    for attempt_number in range(max_attempts):
        request = urllib.request.Request(url, data=b"{}", method="POST")
        try:
            with OPENER.open(request, timeout=5) as response:
                return response.status, waits
        except urllib.error.HTTPError as error:
            hint = retry_after_seconds(error.headers.get("Retry-After"), NOW)
            error.close()
            if error.code not in RETRYABLE or attempt_number == max_attempts - 1:
                return error.code, waits
            if hint is not None:
                waits.append((error.code, "Retry-After", hint))
            else:
                waits.append((error.code, "backoff", round(rng.uniform(0, min(CAP, BASE * 2 ** attempt_number)), 3)))


queue = list(SCRIPT)
with serve(scripted_answer) as url:
    print(call_with_retries(url + "/v1/responses", random.Random(SEED)))
for hint in ("120", "Tue, 08 Dec 2026 12:01:30 GMT", "²", "Tue, 08 Dec 2026 12:01:30", "not a date"):
    print(repr(hint), "->", retry_after_seconds(hint, NOW))
print("half a second ahead:", retry_after_seconds("Tue, 08 Dec 2026 12:00:01 GMT", NOW.replace(microsecond=500000)))
show(fH004.backoff, base=BASE, cap=CAP, seed=SEED)

# %% [markdown]
# **What to notice.** The parser accepts ASCII seconds and dates with explicit timezones, preserving fractional waits (0.5 seconds in the added case); unusable hints fall back to backoff. This teaching subset does not implement all HTTP-date forms. Four attempts: backoff after the 503 (attempt 0, ceiling 0.5), the header's 2 s after the 429, backoff after the 500 (attempt 2, ceiling 2.0), then 200. Put `(401, {})` first in `SCRIPT`: the call returns 401 at once with no waits, because waiting cannot fix a credential.

# %% [markdown]
# ## Step 9: the redaction test, with your own secret
#
# A **regular expression** is a pattern for matching text. Here `re.compile(...)` builds a reusable pattern; `BEARER.sub(replacement, text)` returns a new string with matching parts replaced. The `r"..."` prefix makes a raw Python string, so backslashes reach the pattern parser unchanged. In this pattern, `(?i)` ignores case, `\b` marks a word boundary, `\s+` matches one or more whitespace characters (spaces, tabs or newlines), and `[A-Za-z0-9._~+/=-]+` matches one or more characters from the listed token alphabet.
#
# **Say it aloud:** "assert the secret does not occur in the logged text."
#
# **Predict first:** does the secret survive inside `error_text`? Inside `note`?

# %%
SECRET = "sk-my-made-up-value-123"                               # <- edit me: any made-up string
SECRET_HEADERS = {"authorization", "proxy-authorization", "x-api-key", "cookie", "set-cookie"}
BEARER = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+")


def redact(value):
    if isinstance(value, dict):
        return {k: "<redacted>" if isinstance(k, str) and k.lower() in SECRET_HEADERS else redact(v)
                for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, str):
        return BEARER.sub("Bearer <redacted>", value)
    return value


record = {"headers": {"Authorization": "Bearer " + SECRET, "Content-Type": "application/json"},
          "error_text": "upstream said: Authorization: Bearer " + SECRET,
          "attempts": [{"status": 401, "headers": {"x-api-key": SECRET}}],
          "note": "key=" + SECRET}
logged = json.dumps(redact(record))
for field in record:
    print(f"{field:10} secret survives: {SECRET in json.dumps(redact({field: record[field]}))}")
print("whole log line contains the secret:", SECRET in logged)

# %% [markdown]
# **What to notice.** Only `note` leaks, so the whole line still contains the secret: the test would fail on this record. That is the limit the lesson names: redaction finds labelled secrets; a design that never puts the secret into the record is the first defence.

# %% [markdown]
# ## Try it 1
#
# Make the stand-in in Step 1 send `arguments` as a JSON object instead of a string (`"arguments": {"a": A, "b": B}`) and run it through `validate_add`. Which code, and why is rejecting it right?

# %%
def object_arguments(handler, path, body):
    reply(handler, 200, {"output": [{**GOOD, "arguments": {"a": A, "b": B}}]})


with serve(object_arguments) as url:
    item = json.loads(post(url, {})[1])["output"][0]
try:
    validate_add(item["arguments"])
except Rejected as error:
    print("rejected:", error, "| type received:", type(item["arguments"]).__name__)

# %% [markdown]
# **Worked answer.** `arguments_not_a_string`: the received value is a `dict`. The declared shape says the arguments are a string of JSON. A harness that silently accepts both shapes hides a protocol disagreement; if the service really changed its format, that is a fact to record, not to absorb.

# %% [markdown]
# ## Try it 2
#
# Two calls arrive in one response with call ids `c7` and `c7`. Write the check that rejects the response before any tool runs, and show that a set comparison would have accepted it.

# %%
calls = ["c7", "c7"]
results = ["c7", "c7"]
duplicates = [i for i, n in Counter(calls).items() if n > 1]
print("duplicate call ids:", duplicates, "| reject before dispatch:", bool(duplicates))
print("set comparison alone:", set(calls) == set(results))

# %% [markdown]
# **Worked answer.** `Counter` finds `c7` twice, so the response is rejected before any dispatch; the set comparison says `True` because sets forget multiplicity. This is the original's exercise 4.

# %% [markdown]
# ## Try it 3
#
# Feed `parse_sse` a stream that uses `\r\n` line endings and ends with an event that has its blank line but no `[DONE]`. Is it complete?

# %%
text = 'data: {"delta": "hi"}\r\n\r\ndata: {"delta": "!"}\r\n\r\n'
events, leftover = parse_sse(text)
print("events:", events, "| leftover:", leftover, "| complete:", "[DONE]" in events)

# %% [markdown]
# **Worked answer.** Both events are dispatched (`removesuffix("\r")` handles `\r\n`), nothing is left over, and the stream is still not complete: the parser's job ends at events, and completion is an application rule (`[DONE]`, or a final event that says the response completed).

# %% [markdown]
# ## Try it 4
#
# Compute, without running anything first, the six backoff ceilings for base 0.25 and cap 3. Then check.

# %%
print([min(3, 0.25 * 2 ** a) for a in range(6)])

# %% [markdown]
# **Worked answer.** 0.25, 0.5, 1, 2, then 4 is cut to 3, and 3 again: `[0.25, 0.5, 1.0, 2.0, 3, 3]`. The cap is reached at attempt 4. (The `3` prints without a decimal point because `min` returns the cap itself, an `int`.)

# %% [markdown]
# ## Try it 5
#
# Enforce a 0.75-second **receive budget** on an already connected socket pair. The writer sends one byte every 0.3 seconds. A socket pair gives two connected local endpoints; it removes DNS, connection setup and HTTP parsing so we can inspect the receive loop alone.
#
# **Say it aloud:** "remaining equals deadline minus now; each receive may wait only that long."
#
# **Predict first:** how many bytes arrive before the budget? Why would checking the clock only before `response.read(1)` with a fixed 0.5-second timeout accept a third byte at about 0.9 seconds?

# %%
GAP, N_BYTES, BUDGET = 0.3, 4, 0.75                             # <- edit me
reader, writer = socket.socketpair()
stop_writer = threading.Event()


def write_bytes():
    with writer:
        for _ in range(N_BYTES):
            if stop_writer.wait(GAP):
                return
            try:
                writer.sendall(b"x")
            except OSError:
                return


got, stopped = b"", False
thread = threading.Thread(target=write_bytes)
deadline = time.monotonic() + BUDGET
thread.start()
try:
    with reader:
        while len(got) < N_BYTES:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                stopped = True
                break
            reader.settimeout(remaining)                        # shrink the next wait to the remaining budget
            try:
                chunk = reader.recv(min(4096, N_BYTES - len(got)))
            except TimeoutError:
                stopped = True
                break
            if time.monotonic() >= deadline:                    # do not accept data after the budget
                stopped = True
                break
            if not chunk:                                      # peer closed: EOF
                break
            got += chunk                                       # bounded bytes; no wait for a whole line
finally:
    stop_writer.set()                                          # wake the writer if it is waiting
    thread.join()
print("bytes accepted within receive budget:", len(got), "| stopped by budget:", stopped)
print("writer stopped:", not thread.is_alive())

# %% [markdown]
# **Worked answer.** Two bytes arrive at about 0.3 and 0.6 seconds. The next wait has about 0.15 seconds left, so it times out before the third byte. A fixed 0.5-second wait would instead allow that byte at about 0.9 seconds and notice the overrun only afterward. `recv` returns available bytes up to its size limit; it does not wait for a whole line. Recompute `remaining` before every receive and check the deadline before accepting each chunk. `finally` wakes and joins the writer. Scheduling and cleanup can delay the final return; this is a receive budget, not a hard bound on the complete function. A real HTTP client must also handle DNS, connect, TLS, sending, framing and cleanup within its stated deadline scope. See the lesson's socket source for `recv` and `settimeout`.

# %% [markdown]
# ## Clean up
#
# **Say it aloud:** "remove the tree at TMP."
#
# **Predict first:** after this cell, does the folder still exist? Is any server thread left?

# %%
shutil.rmtree(TMP)
print("temporary folder removed:", not TMP.exists())
print("server threads left:", [t.name for t in threading.enumerate()
                              if "serve_forever" in t.name or "process_request" in t.name])

# %% [markdown]
# **What to notice.** `True`, and no server thread is left: every `with serve(...)` block stopped its server. Go back to the [lesson](../../prereq/harness/lessons/004_real_models_tool_calls_and_transport.md) and work its "More practice, fully worked" section on paper.
