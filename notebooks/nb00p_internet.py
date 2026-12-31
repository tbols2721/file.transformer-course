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
# # Notebook 0p-internet: a request and a response, byte by byte, without leaving this machine
#
# Companion to [Day 0 primer: the internet for an ML engineer](../tutorial/00_primer_internet.md).
#
# **This notebook does not use the network.** The lesson talks to `example.com`, GitHub, the Hugging Face Hub and a model server on the Spark. Here, instead:
#
# - **Loopback demonstration.** The notebook starts its own small HTTP server on `127.0.0.1` (the *loopback* address: traffic sent there never leaves the computer) and shuts it down in the last cell. Every request in the notebook goes to that server.
# - **Recorded data.** The server's answers are the files the lesson's author saved in `runs/day0/p0h/` when running the lesson for real (the GitHub and Hub documents, the `example.com` page, the model server's replies), and the timing tables are the lesson's recorded measurements. Each section says **[loopback]** or **[recorded]**.
# - A guard installed in Step 0 refuses any connection to an address that is not loopback, and the last cell lists every destination that was contacted.
#
# The lesson's code is **imported**, not copied: `code/day0/internet.py` (`fetch_json`, `rows`, `Page`), and the scripts `code/day0/socket_pair.py` and `code/day0/chat_client.py`, which are run unchanged. No language model runs: the chat reply is the recorded one.
#
# **What you can tinker with**
# - the URL that is split into its parts
# - the bytes sent over a raw socket, and how they are split into writes
# - the request line and headers of an HTTP request typed by hand
# - which path is requested, to see status 200, 307, 404 and 503
# - a document handed to the lesson's schema check `rows`
# - the HTML given to the lesson's parser
# - how many times the flaky endpoint fails, and the base, cap and jitter of exponential backoff
# - the number of latency samples, and the raw phase timings of the lesson's experiment (paste your own)
#
# Every value you can change is marked `# <- edit me`. Change it and re-run that cell (`Shift+Enter`).
#
# **Run time:** about two seconds on a laptop CPU. Nothing is written to disk.
#
# **How to use each step.** Before each code cell: what the cell does in plain words, a **Say it aloud** line, and a **Predict first** prompt. After the cell, **What to notice**.

# %% [markdown]
# ## Step 0: import the lesson's code, install the loopback guard, start the server
#
# Four things happen in this cell.
#
# 1. **Import.** `import internet as net` loads the lesson's script. Importing it sends nothing; only calling its `table`, `html`, `hub` or `latency` functions would contact the internet, and this notebook never calls them.
# 2. **Guard.** Every outgoing TCP connection in Python goes through `socket.socket.connect`. The cell wraps that method so that a destination other than loopback raises an error, and it records each destination.
# 3. **No proxy.** `urllib` would send requests through a proxy if the environment names one. The cell installs an opener with no proxies, so requests go straight to `127.0.0.1`.
# 4. **Server.** A **server** is a program that waits for requests on a **port** (a number that identifies one service on one address). Port `0` means "operating system, pick any free port". The server runs in a background **thread** so the notebook can be its client.
#
# The server's routes (the paths it answers) reproduce the services of the lesson, with the recorded bodies:
#
# | path | stands in for | body |
# |---|---|---|
# | `/` | `https://example.com` | recorded `example.html` |
# | `/health` | the model server's health check | `{"status": "ok"}` |
# | `/v1/models` | the model server's model list | recorded `models.json` |
# | `/v1/chat/completions` (POST) | the model server's chat endpoint | recorded reply (`post.txt`) |
# | `/repos/pytorch/pytorch` | `api.github.com` | recorded `github.json` |
# | `/api/models/gpt2` | `huggingface.co` | a 307 redirect, as recorded in `hub.json` |
# | `/api/models/openai-community/gpt2` | the redirect's target | recorded `hub-follow.json` |
# | `/echo` | (teaching aid) | the request it received, as JSON |
# | `/flaky/<name>?fail=N` | (teaching aid) | status 503 for the first N requests, then `{"status": "ok"}` |
# | anything else | | status 404, `{"error": "not found"}` |
#
# **Say it aloud:** `127.0.0.1` is "one twenty-seven, zero, zero, one" or "loopback" or "localhost". `("127.0.0.1", 0)` is "the loopback address, any free port".
#
# **Predict first:** will the port number be the same every time you run this cell?

# %%
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "../code/day0")      # the lesson's scripts live here

import contextlib
import hashlib
import io
import json
import os
import runpy
import socket
import statistics
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import matplotlib.pyplot as plt
import numpy as np
# %matplotlib inline

import internet as net                  # the lesson's script: fetch_json, rows, Page

REPO = Path("..").resolve()
RECORDED = REPO / "runs" / "day0" / "p0h"          # the author's saved copies from the real run of the lesson

# --- 2. the guard: only loopback destinations are allowed -------------------------------------------------------
LOOPBACK = {"127.0.0.1", "localhost", "::1"}
contacted = []                                      # every destination a connection was opened to
_real_connect = socket.socket.connect


def guarded_connect(self, address):
    host = address[0] if isinstance(address, tuple) else str(address)
    if host not in LOOPBACK:
        raise OSError(f"this notebook is loopback-only; refused a connection to {host!r}")
    contacted.append(host)
    return _real_connect(self, address)


socket.socket.connect = guarded_connect
# --- 3. no proxy ------------------------------------------------------------------------------------------------
urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))

# --- 4. the loopback server -------------------------------------------------------------------------------------
recorded_chat = json.loads((RECORDED / "post.txt").read_text(encoding="utf-8"))
ROUTES = {                                           # path -> (content type, body bytes)
    "/": ("text/html; charset=utf-8", (RECORDED / "example.html").read_bytes()),
    "/health": ("application/json", b'{"status": "ok"}'),
    "/v1/models": ("application/json", (RECORDED / "models.json").read_bytes()),
    "/repos/pytorch/pytorch": ("application/json", (RECORDED / "github.json").read_bytes()),
    "/api/models/openai-community/gpt2": ("application/json", (RECORDED / "hub-follow.json").read_bytes()),
}
REDIRECTS = {"/api/models/gpt2": "/api/models/openai-community/gpt2"}
flaky_counts = {}                                    # name -> how many requests /flaky/<name> has received
request_log = []                                     # (method, path, status) of every request the server answered


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, content_type, body, extra=()):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for name, value in extra:
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
        request_log.append((self.command, self.path, status))

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path in ROUTES:
            self.reply(200, *ROUTES[url.path])
        elif url.path in REDIRECTS:
            target = REDIRECTS[url.path]
            self.reply(307, "text/plain; charset=utf-8", f"Temporary Redirect. Redirecting to {target}".encode(), [("Location", target)])
        elif url.path == "/echo":
            seen = {"method": self.command, "path": self.path, "headers": {k: v for k, v in self.headers.items()}}
            self.reply(200, "application/json", json.dumps(seen).encode())
        elif url.path.startswith("/flaky/"):
            fail = int(parse_qs(url.query).get("fail", ["2"])[0])
            flaky_counts[url.path] = flaky_counts.get(url.path, 0) + 1
            if flaky_counts[url.path] <= fail:
                self.reply(503, "application/json", b'{"error": "busy"}')
            else:
                self.reply(200, "application/json", b'{"status": "ok"}')
        else:
            self.reply(404, "application/json", b'{"error": "not found"}')

    do_HEAD = do_GET

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        sent = self.rfile.read(length)
        if self.path != "/v1/chat/completions":
            return self.reply(404, "application/json", b'{"error": "not found"}')
        try:
            body = json.loads(sent)
            assert isinstance(body["messages"], list) and body["messages"]
        except (ValueError, KeyError, AssertionError, TypeError):
            return self.reply(400, "application/json", b'{"error": "body must be JSON with a non-empty messages list"}')
        self.reply(200, "application/json", json.dumps(recorded_chat).encode())      # the recorded reply; no model runs

    def log_message(self, *args):                    # the default prints every request to stderr; stay quiet
        pass


server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)       # port 0: let the operating system choose
HOST, PORT = server.server_address
BASE = f"http://{HOST}:{PORT}"
thread = threading.Thread(target=server.serve_forever, daemon=True)
thread.start()

print("lesson's script imported; functions used here:", ", ".join(n for n in ("fetch_json", "rows", "Page") if hasattr(net, n)))
print("recorded files available:", all((RECORDED / n).exists() for n in ("example.html", "github.json", "hub-follow.json", "models.json", "post.txt", "latency.json")))
print(f"loopback server listening on {HOST}, port {PORT}  (the port is chosen afresh on every run)")
print("guard installed: connections to anything but", sorted(LOOPBACK), "are refused")

# %% [markdown]
# **What to notice.** The port differs from run to run because port `0` asked for "any free port". The address does not: `127.0.0.1` always means "this same computer". The lesson's entry 20 ("locate the actual listener") is the same idea from the other side: a server bound to `127.0.0.1` can be reached only from its own machine.
#
# The next cell tests the guard on purpose.
#
# **Predict first:** the cell tries to connect to the address `192.0.2.1` (an address reserved for documentation). What happens?

# %%
try:
    socket.create_connection(("192.0.2.1", 80), timeout=1)
    print("connected (this should not happen)")
except OSError as error:
    print("refused before anything was sent:", error)
print("destinations contacted so far:", sorted(set(contacted)) or "none")

# %% [markdown]
# **What to notice.** The error was raised by the guard inside this process; no packet left the machine.

# %% [markdown]
# ## 1. Read a URL (lesson entry 1)  ·  no connection at all
#
# A **URL** names a resource. Its parts, in order: **scheme** (which protocol), **host** (which machine), optional **port** (which service on it), **path** (which resource), optional **query** (parameters after `?`), optional **fragment** (after `#`; used by the client only, never sent to the server). Splitting a URL is pure text processing.
#
# **Say it aloud:** `https://example.com:443/models?q=gpt2#card` is "scheme https, host example dot com, port four four three, path slash models, query q equals gpt2, fragment card".
#
# **Predict first:** which of the six parts would the server never see?

# %%
url = "https://example.com:443/models?q=gpt2#card"      # <- edit me

u = urlsplit(url)
print(u.scheme, u.hostname, u.port, u.path, u.query, u.fragment)      # the lesson's line
for name, value in (("scheme", u.scheme), ("host", u.hostname), ("port", u.port), ("path", u.path),
                    ("query", u.query), ("fragment", u.fragment)):
    print(f"   {name:<9} {value!r}")
print("query as a dictionary:", parse_qs(u.query))
print("what a client would put on the request line:", repr(u.path + ("?" + u.query if u.query else "")))
print("recorded output of the lesson's command:", (RECORDED / "url.txt").read_text().strip())

# %% [markdown]
# **What to notice.** The first printed line equals the lesson's recorded line. The request line holds the path and the query but not the fragment, and not the scheme or host either: the host travels in a header (section 3), and the scheme decided which protocol to speak before any byte was sent.

# %% [markdown]
# ## 2. A socket is a stream of bytes (lesson's `socket_pair.py`)  ·  [loopback]
#
# A **socket** is one end of a connection. **TCP** gives the two ends a reliable, ordered **stream of bytes**. First the lesson's ten-line script is run unchanged (`runpy.run_path` executes a `.py` file): it opens a listening socket on loopback, a thread connects and sends `hello`, and the listener prints what arrived.
#
# Then the same thing step by step, with one change: the client makes **several separate writes**. The question is whether the reader sees them as separate messages.
#
# **Say it aloud:** `server.bind(("127.0.0.1", 0))` is "bind the server socket to loopback, any free port". `client.sendall(b"...")` is "send all of these bytes". The `b` before the quote means **bytes**, not text.
#
# **Predict first:** the client writes three pieces. Will the reader's single `recv` return one piece or all three?

# %%
print("the lesson's script, run unchanged, printed:")
runpy.run_path(str(REPO / "code" / "day0" / "socket_pair.py"))
print("recorded output of the lesson:", (RECORDED / "socket.txt").read_text().strip(), "\n")

pieces = [b"GET ", b"/health ", b"HTTP/1.0\r\n"]        # <- edit me: the client's separate writes

with socket.socket() as listener:
    listener.bind(("127.0.0.1", 0)); listener.listen(1); listener.settimeout(5)
    with socket.create_connection(listener.getsockname(), timeout=5) as client:
        connection, client_address = listener.accept()
        with connection:
            connection.settimeout(5)
            for piece in pieces:
                client.sendall(piece)                   # three writes ...
            client.shutdown(socket.SHUT_WR)             # "I have nothing more to send"
            time.sleep(0.05)                            # give the bytes time to arrive before one read
            first_read = connection.recv(4096)          # ... one read
            rest = connection.recv(4096)                # the stream is over: an empty result
print(f"the client made {len(pieces)} writes of {[len(p) for p in pieces]} bytes")
print(f"one recv returned {len(first_read)} bytes: {first_read!r}")
print(f"the next recv returned {rest!r}  (empty means: the other side closed its sending direction)")

# %% [markdown]
# **What to notice.** The reader got one run of bytes with no trace of where the writes began and ended. A stream has byte order, not message boundaries: as the lesson says, there is no "one write equals one message". That is why HTTP needs its own rules for where a message ends (a blank line after the headers, a `Content-Length` for the body), and why a streaming reply must be buffered until a complete event has arrived.

# %% [markdown]
# ## 3. An HTTP request typed by hand, and the raw response (lesson entries 3, 4, 10)  ·  [loopback]
#
# **HTTP** is text sent over that stream. A request is:
#
# ```text
# METHOD path HTTP/version        <- the request line
# Header-Name: value              <- zero or more headers
#                                 <- one blank line: "the headers are over"
# (optional body)
# ```
#
# Each line ends with the two bytes `\r\n` (carriage return, line feed). The response has the same shape, with a **status line** first: version, a three-digit **status code**, a reason phrase.
#
# The helper `raw_exchange` opens a socket to the notebook's server, sends exactly the text you give it, reads until the server closes, and prints both sides the way `curl -v` marks them: `>` for what was sent, `<` for what came back.
#
# **Say it aloud:** `GET /health HTTP/1.0` is "get slash health, H T T P one point zero". `200 OK` is "two hundred, okay".
#
# **Predict first:** the body is `{"status": "ok"}`. Count its characters: what will the `Content-Length` header say?

# %%
def raw_exchange(request_text, show=True):
    """Send request_text to the loopback server over a plain socket; return (status line, headers, body bytes)."""
    with socket.create_connection((HOST, PORT), timeout=5) as connection:
        connection.sendall(request_text.encode("ascii"))
        chunks = []
        while True:
            chunk = connection.recv(4096)
            if not chunk:
                break
            chunks.append(chunk)
    response = b"".join(chunks)
    head, _, body = response.partition(b"\r\n\r\n")           # the first blank line separates headers from body
    head_lines = head.decode("iso-8859-1").split("\r\n")
    if show:
        for line in request_text.split("\r\n")[:-1]:
            print(">", line)
        for line in head_lines:
            print("<", line)
        print("<")
        print(f"[body: {len(body)} bytes]", body[:160].decode("utf-8", "replace") + (" ..." if len(body) > 160 else ""))
    headers = dict(line.split(": ", 1) for line in head_lines[1:])
    return head_lines[0], headers, body


request_text = (
    "GET /health HTTP/1.0\r\n"          # <- edit me: try /v1/models, /missing, /api/models/gpt2, or HEAD instead of GET
    f"Host: {HOST}:{PORT}\r\n"
    "User-Agent: by-hand\r\n"           # <- edit me
    "\r\n"
)
status_line, headers, body = raw_exchange(request_text)
print("\nstatus code:", int(status_line.split()[1]), "| Content-Length header:", headers["Content-Length"], "| bytes actually received:", len(body))

# %% [markdown]
# **What to notice.** Nothing here is hidden: a request is a few lines of text, and so is the response. The `Content-Length` equals the number of body bytes received, which is how a client knows the body is complete. Compare with the lesson's recorded headers for the real health endpoint, which have the same header names (the real model server is built on the same Python `http.server` module):

# %%
print("[recorded] runs/day0/p0h/headers.txt (the lesson's entry 10, from the Spark):")
print((RECORDED / "headers.txt").read_text())

# %% [markdown]
# ## 4. Status codes: 200, 307, 404, 503 (lesson entry 9)  ·  [loopback]
#
# The first digit of the status code classifies the outcome: **2xx** success, **3xx** redirect ("look elsewhere"), **4xx** the request was the problem, **5xx** the server was the problem. The cell asks for several paths by raw socket and prints one line each.
#
# **Say it aloud:** "four oh four, not found"; "three oh seven, temporary redirect"; "five oh three, service unavailable".
#
# **Predict first:** `/api/models/gpt2` stands in for the Hub address the lesson fetches. The Hub has renamed that model. What status, and which header tells the client where to go?

# %%
paths = ["/health", "/api/models/gpt2", "/missing", "/flaky/demo?fail=1", "/flaky/demo?fail=1"]      # <- edit me

print(f"{'path':<24} {'status line':<36} {'Location header':<36} body starts")
for path in paths:
    status_line, headers, body = raw_exchange(f"GET {path} HTTP/1.0\r\nHost: {HOST}:{PORT}\r\n\r\n", show=False)
    print(f"{path:<24} {status_line:<36} {headers.get('Location', '-'):<36} {body[:44].decode()}")
print("\n[recorded] what the lesson's author got from the real Hub without following the redirect (hub.json):")
print("  ", (RECORDED / "hub.json").read_text().strip())
print("[recorded] the lesson's 404 from the real model server (status404.txt):")
print("  ", (RECORDED / "status404.txt").read_text().strip().replace("\n", "  "))

# %% [markdown]
# **What to notice.** A redirect is an ordinary response whose `Location` header names the new address; the body is a sentence, not the JSON you wanted. That is exactly what the author's saved `hub.json` contains: a client that does not follow redirects (curl without `-L`) saves that sentence and "succeeds". The same path `/flaky/demo` answered 503 and then 200: a **transient** failure, the kind worth retrying (section 8). A 404 is not transient; asking again gives the same answer.

# %% [markdown]
# ## 5. The lesson's `fetch_json`, and what it does about redirects and failures  ·  [loopback]
#
# `net.fetch_json(url)` is the lesson's helper: build a request with a `User-Agent` and an `Accept` header, open it with a timeout, read the body, parse it as JSON. Underneath it does what section 3 did by hand. `/echo` returns the request the server saw, so you can see the headers the helper sent.
#
# **Say it aloud:** `json.loads(text)` is "json load-s": "parse this JSON text into Python values". A JSON object becomes a `dict`, an array becomes a `list`.
#
# **Predict first:** `fetch_json` is given the redirecting Hub path. Will it return the redirect sentence, raise an error, or return the model's document?

# %%
seen = net.fetch_json(BASE + "/echo")
print("the server saw:", seen["method"], seen["path"])
for name, value in seen["headers"].items():
    print(f"   {name}: {value}")

document = net.fetch_json(BASE + "/api/models/gpt2")              # the redirecting path
print("\nfetch_json on the redirecting path returned a", type(document).__name__, "with id =", document["id"])
print("requests the server answered for it:", [entry for entry in request_log if "gpt2" in entry[1]][-2:])

try:
    net.fetch_json(BASE + "/missing")
except HTTPError as error:
    print("\nfetch_json on /missing raised HTTPError: code", error.code, "| body:", error.read().decode())

github = net.fetch_json(BASE + "/repos/pytorch/pytorch")
print("\nlesson entry 12:", type(github).__name__, github["full_name"], type(github["stargazers_count"]).__name__,
      "| recorded:", (RECORDED / "json-loads.txt").read_text().strip())

# %% [markdown]
# **What to notice.** Python's `urlopen` followed the redirect by itself: the server's log shows two requests, a 307 and then a 200, and the returned `id` is the *new* name, not the one that was asked for. A status of 400 or above arrives as an exception (`HTTPError`) that still carries the status code and the body. The last line reproduces the lesson's entry 12 from the recorded GitHub document, which reached this cell over a real (loopback) HTTP request.

# %% [markdown]
# ## 6. The lesson's three-source table and its schema check `rows`  ·  [loopback] serving [recorded] bodies
#
# The lesson's `table()` fetches one document from GitHub, one from the Hub and one from the local model server, then `rows(documents)` checks that each has the one field the table needs, with the right type, and returns the three identifiers. Here the same three documents are fetched from the loopback server with the lesson's `fetch_json`, and handed to the lesson's `rows`.
#
# A **schema** is a description of the structure and types a document must have. `rows` checks a deliberately small one.
#
# **Say it aloud:** `local["data"][0]["id"]` is "local, at data, item zero, at id": a dictionary holding a list of dictionaries.
#
# **Predict first:** the table asked the Hub for `gpt2`. Which identifier will the Hub row show?

# %%
documents = [net.fetch_json(BASE + path) for path in ("/repos/pytorch/pytorch", "/api/models/gpt2", "/v1/models")]
print("source  identifier")
for name, identifier in net.rows(documents):
    print(f"{name:7} {identifier}")
print("\n[recorded] the same three lines in the lesson's session output:")
print("\n".join((RECORDED / "internet-session.txt").read_text().splitlines()[2:6]))

broken = {"data": []}                   # <- edit me: a "local" document the check should refuse; try {"data": [{"id": 7}]}
try:
    net.rows([documents[0], documents[1], broken])
    print("\nrows accepted the edited document")
except ValueError as error:
    print("\nrows refused the edited document: ValueError:", error)

# %% [markdown]
# **What to notice.** The table is the lesson's, line for line. The Hub row shows `openai-community/gpt2`: the response identifies a different name from the one requested, which the lesson asks you to notice rather than assume. The broken document is valid JSON and was delivered with status 200; only the schema check caught it. Connection, status, valid JSON, right structure and a correct answer are five separate checks.

# %% [markdown]
# ## 7. POST: the lesson's fifteen-line chat client, run unchanged  ·  [loopback] returning the [recorded] reply
#
# **GET** reads; **POST** submits data. The lesson's `chat_client.py` builds a JSON body (model name, a list of `messages` each with a `role` and `content`, generation settings), POSTs it to `/v1/chat/completions`, and prints the reply's text and its `usage`. It reads the server's address from the environment variable `DAY0_BASE_URL`, so the cell sets that to the loopback server and runs the script as it is.
#
# **No model runs here.** The loopback server checks that the body is JSON with a `messages` list and then returns the reply the author recorded from the real model server on the Spark.
#
# **Say it aloud:** `answer["choices"][0]["message"]["content"]` is "answer, at choices, item zero, at message, at content".
#
# **Predict first:** the client asks for at most 8 tokens (`max_tokens`). The recorded `finish_reason` is one of `stop` or `length`. Which?

# %%
os.environ["DAY0_BASE_URL"] = BASE
try:
    print("the lesson's chat_client.py, run unchanged, printed:")
    runpy.run_path(str(REPO / "code" / "day0" / "chat_client.py"))
finally:
    del os.environ["DAY0_BASE_URL"]
print("\n[recorded] client.txt:")
print((RECORDED / "client.txt").read_text().strip())
choice = recorded_chat["choices"][0]
print("\nfinish_reason:", choice["finish_reason"], "| usage:", recorded_chat["usage"])
print("prompt_tokens + completion_tokens =", recorded_chat["usage"]["prompt_tokens"] + recorded_chat["usage"]["completion_tokens"],
      "= total_tokens", recorded_chat["usage"]["total_tokens"])

status_line, _, body = raw_exchange("POST /v1/chat/completions HTTP/1.0\r\nContent-Type: application/json\r\nContent-Length: 9\r\n\r\nnot json!", show=False)
print("\na POST whose body is not JSON:", status_line, "|", body.decode())

# %% [markdown]
# **What to notice.** The reply stops mid-sentence and `finish_reason` is `length`: the token budget ended the generation, not the model. `usage` counts the tokens of the prompt and of the completion, and they add to the total. The last line shows a **400**: the request reached the server, but the server could not use it. The lesson's caution applies to the successful case too: a 200 with valid JSON says nothing about whether the text is true.

# %% [markdown]
# ## 8. HTML is a tree of tags: the lesson's parser on the recorded page (lesson entry 13)  ·  [recorded]
#
# **HTML** marks up a document with **tags**: `<title>` opens an element, `</title>` closes it, and an attribute such as `href="..."` adds a property. The lesson's `Page` class (in `internet.py`; `html20.py` holds the same parser in twenty lines) receives a call for every opening tag, closing tag and run of text, and keeps the title and the `href` of every `<a>` (anchor) element.
#
# The cell fetches the recorded `example.com` page from the loopback server and feeds it to `net.Page`; then feeds a small page you can edit.
#
# **Say it aloud:** `<a href="/docs">Docs</a>` is "an anchor element whose h-ref is slash docs, containing the text Docs".
#
# **Predict first:** the edited page has three `<a>` tags, one without an `href`. How many links will the parser report?

# %%
with urllib.request.urlopen(BASE + "/", timeout=5) as response:
    page_bytes = response.read()
page = net.Page()
page.feed(page_bytes.decode("utf-8"))
print("title:", page.title)
print("links:", page.links)
print("[recorded] html20.txt:", (RECORDED / "html20.txt").read_text().strip().replace("\n", " | "))

my_html = """
<html><head><title>My results</title></head>
<body><a href="/runs/1">run 1</a> <a>no destination</a> <a href="https://example.org/paper.pdf">paper</a></body></html>
"""                                     # <- edit me
mine = net.Page()
mine.feed(my_html)
print("\nyour page -> title:", repr(mine.title), "| links:", mine.links)

# %% [markdown]
# **What to notice.** The recorded page has a title and no anchors, as the lesson says ("the current page has no anchors"). In the edited page the anchor without an `href` is skipped. The parser only reads the text it is given: it does not run JavaScript, so anything a page builds with scripts is invisible to it.

# %% [markdown]
# ## 9. Checksums: are these the bytes that were sent? (lesson entry 19)  ·  [loopback] against a [recorded] hash
#
# A **checksum** is a short fingerprint of a file's bytes. **SHA-256** produces 64 hexadecimal digits; changing a single byte of the input changes the result completely. The lesson records the SHA-256 of its downloaded `example.com` page. The cell hashes the bytes just received from the loopback server and compares.
#
# **Say it aloud:** `hashlib.sha256(data).hexdigest()` is "the S H A two fifty-six of data, as hexadecimal text".
#
# **Predict first:** if one character of the page is changed, how many of the 64 digits will change: one, a few, or about all of them?

# %%
recorded_hash = (RECORDED / "checksum.txt").read_text().split()[0]
received_hash = hashlib.sha256(page_bytes).hexdigest()
print("bytes received:", len(page_bytes))
print("sha256 of them:", received_hash)
print("recorded      :", recorded_hash)
print("identical     :", received_hash == recorded_hash)

position = 100                          # <- edit me: which byte to damage
damaged = page_bytes[:position] + bytes([page_bytes[position] ^ 1]) + page_bytes[position + 1:]      # flip one bit
damaged_hash = hashlib.sha256(damaged).hexdigest()
different = sum(a != b for a, b in zip(received_hash, damaged_hash))
print(f"\nafter flipping one bit of byte {position}: {damaged_hash}")
print(f"hex digits that differ: {different} of {len(received_hash)}")

# %% [markdown]
# **What to notice.** The page that travelled over loopback has the recorded hash, so it is byte-for-byte the page the author downloaded. One flipped bit changes almost every digit. The lesson's gotcha: a hash only detects a difference from a value you obtained *separately*; hashing a bad download gives a perfectly valid hash of bad bytes.

# %% [markdown]
# ## 10. Retry with exponential backoff (lesson entry 15 and "Connect the commands to the ideas")  ·  [loopback]
#
# A **transient** failure may go away without changing the request. **Exponential backoff** waits longer after each consecutive failure: 1, 2, 4, ... times a base delay. The loop below is the lesson's six-line pattern with two changes so it suits a notebook: the delay is multiplied by `base_seconds` (the lesson waits whole seconds), and each attempt is printed. It retries only the status codes the lesson lists, and gives up after three attempts.
#
# **Say it aloud:** `2 ** attempt` is "two to the power attempt": 1, 2, 4 for attempts 0, 1, 2.
#
# **Predict first:** the endpoint fails twice, then works. How many requests does the loop send? What if it fails three times?

# %%
fail_times = 2                          # <- edit me: 3 or more makes the loop give up
base_seconds = 0.02                     # <- edit me: the lesson's pattern uses 1 second

url = f"{BASE}/flaky/backoff-{time.monotonic_ns()}?fail={fail_times}"      # a fresh counter for every run of this cell
waits = []
try:
    for attempt in range(3):
        try:
            data = net.fetch_json(url); print(f"attempt {attempt}: status 200"); break
        except HTTPError as error:
            print(f"attempt {attempt}: status {error.code}", end="")
            if error.code not in (429, 502, 503, 504) or attempt == 2:
                print(" -> giving up"); raise
            waits.append(base_seconds * 2 ** attempt)
            print(f" -> wait {waits[-1]:.2f} s (base * 2**{attempt})")
            time.sleep(waits[-1])
    print("result:", data["status"], "| requests sent:", attempt + 1, f"| total wait: {sum(waits):.2f} s")
except HTTPError as error:
    print(f"the loop raised HTTPError {error.code} after 3 attempts; total wait {sum(waits):.2f} s")

# %% [markdown]
# **What to notice.** With two failures the loop sends three requests and succeeds; the waits doubled. With three failures the third attempt is the last and the error is raised to the caller: a retry loop must have a budget. A 404 would be raised at once, because it is not in the list of retryable codes. The lesson's caution: a retry repeats the remote work, so never retry a paid or modifying request automatically.
#
# The picture shows the schedule for more attempts, with a cap and with **jitter** (a random variation added so that many clients that failed together do not all retry at the same instant).
#
# **Predict first:** with a base of 1 second and no cap, how long is the wait before the 8th retry?

# %%
base = 1.0                              # <- edit me: seconds
cap = 30.0                              # <- edit me: the longest single wait allowed
retries = 8                             # <- edit me
clients = 30                            # <- edit me: how many clients failed at the same moment

attempts = np.arange(retries)
plain = base * 2.0 ** attempts                              # (retries,)
capped = np.minimum(plain, cap)
rng = np.random.default_rng(0)
jittered = rng.uniform(0, capped, size=(clients, retries))  # "full jitter": a random wait between 0 and the capped value

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8))
left.plot(attempts + 1, plain, "o--", color="gray", label="base × 2**attempt (no cap)")
left.plot(attempts + 1, capped, "s-", label=f"capped at {cap:g} s")
left.set(xlabel="retry number", ylabel="wait before this retry (s)", title="Exponential backoff schedule")
left.legend(); left.grid(alpha=0.3)
for row in jittered:
    right.plot(attempts + 1, row, ".", color="tab:orange", alpha=0.5)
right.plot(attempts + 1, capped, "s-", label="without jitter: every client waits exactly this")
right.set(xlabel="retry number", ylabel="wait before this retry (s)", title=f"With jitter: {clients} clients spread out")
right.legend(fontsize=8); right.grid(alpha=0.3)
plt.tight_layout(); plt.show()
print("waits without cap:", plain.tolist())
print("waits with cap   :", capped.tolist(), "| total:", capped.sum())

# %% [markdown]
# **What to notice.** Doubling grows fast: the uncapped wait before the last retry is `base × 2**(retries − 1)`, printed above, which is why real clients cap it. Without jitter, all clients that failed together come back together (the blue squares) and can knock the server over again; with jitter their retries are spread over the interval. The lesson adds: honor a server's `Retry-After` header when it sends one.

# %% [markdown]
# ## 11. Latency: this machine's loopback beside the lesson's recorded measurements  ·  [loopback] and [recorded]
#
# **Latency** is the time one request takes. The lesson's `latency()` times ten complete GETs of `https://example.com` and ten of the model server's `/health`, and reports median, minimum and maximum. The cell runs the same timing loop against this notebook's loopback `/health`, and prints it beside the author's recorded samples (`runs/day0/p0h/latency.json`, measured on the Spark; they are not re-measured here).
#
# **Say it aloud:** "median of ten samples, in milliseconds". A millisecond is a thousandth of a second.
#
# **Predict first:** the recorded internet page took tens of milliseconds. Will a loopback request take about the same, a tenth, or less than a hundredth?

# %%
n_samples = 10                          # <- edit me

samples = []
for _ in range(n_samples):              # the same loop as the lesson's latency(), pointed at loopback
    start = time.perf_counter()
    with urllib.request.urlopen(BASE + "/health", timeout=20) as response:
        response.read()
    samples.append(1000 * (time.perf_counter() - start))

recorded_latency = json.loads((RECORDED / "latency.json").read_text())
groups = {f"[recorded] {label}": values for label, values in recorded_latency.items()}
groups["[loopback] this notebook's /health"] = samples
for label, values in groups.items():
    print(f"{label:<36} n={len(values)} median_ms={statistics.median(values):.3f} min_ms={min(values):.3f} max_ms={max(values):.3f}")
ratio = statistics.median(recorded_latency["example.com"]) / statistics.median(recorded_latency["LAN health"])
print(f"\nrecorded medians: the internet page took {ratio:.0f} times as long as the nearby health check")

fig, ax = plt.subplots(figsize=(8, 3.2))
for position, (label, values) in enumerate(groups.items()):
    ax.plot(values, [position] * len(values), "o", alpha=0.6)
ax.set_yticks(range(len(groups))); ax.set_yticklabels(list(groups)); ax.set_ylim(-0.6, len(groups) - 0.4)
ax.set_xscale("log"); ax.set_xlabel("time of one complete GET (milliseconds, logarithmic axis)")
ax.set_title("One dot per request"); ax.grid(alpha=0.3, which="both")
plt.show()

# %% [markdown]
# **What to notice.** The two recorded lines are the last two lines of the lesson's session output. The recorded groups do not overlap at all: the ranges are separated by roughly two decades on the logarithmic axis, so "the nearby endpoint is faster" needs no statistics. The loopback numbers are this machine's and change on every run; they sit with the nearby group because neither request crossed the internet. What a total cannot say is *where* the time of the slow request went. The lesson's experiment takes it apart.

# %% [markdown]
# ## 12. The lesson's experiment: where does the time of one HTTPS request go?  ·  [recorded]
#
# The lesson times ten `curl` requests to `https://example.com`. For each, `curl -w` prints five **cumulative** timestamps (seconds since the request began): after the name lookup, after the TCP connection, after the TLS handshake, when the first byte of the response arrived, and at the end. A **phase** is the difference between consecutive timestamps:
#
# | phase | what happens | computed as |
# |---|---|---|
# | DNS | turn the name into an address | `time_namelookup` |
# | TCP connect | open the byte stream | `time_connect − time_namelookup` |
# | TLS handshake | agree on encryption, check the server's identity | `time_appconnect − time_connect` |
# | server wait | request sent, waiting for the first byte | `time_starttransfer − time_appconnect` |
# | transfer | the body arrives | `time_total − time_starttransfer` |
#
# This needs the internet, so the notebook uses the author's ten recorded rows from the lesson's reference block. Paste your own `work/day0/internet/phases_raw.txt` in their place after you run the lesson's command. The summary lines are produced by the lesson's code.
#
# **Say it aloud:** "cumulative timestamps; a phase is one timestamp minus the one before it."
#
# **Predict first** (the lesson's prediction): which phase is largest? Is its median larger than every other phase's *maximum*?

# %%
raw = """
0.023131 0.044859 0.081116 0.111541 0.111588
0.002255 0.021590 0.050824 0.076334 0.076402
0.001777 0.023276 0.052761 0.083653 0.083732
0.001886 0.022341 0.054682 0.085232 0.085272
0.002609 0.028396 0.059124 0.091716 0.091788
0.001887 0.025464 0.054684 0.086298 0.086357
0.002082 0.023159 0.050987 0.083524 0.083568
0.002177 0.022654 0.052163 0.083479 0.083521
0.001701 0.023278 0.055193 0.084002 0.084071
0.002360 0.030263 0.073616 0.107950 0.108030
"""                                     # <- edit me: paste your own phases_raw.txt here

rows = [[float(x) for x in line.split()] for line in raw.strip().splitlines()]
names = ["dns", "tcp_connect", "tls_handshake", "server_wait", "transfer"]
phases = {}
for i, name in enumerate(names):
    ms = [1000 * (r[i] - (r[i - 1] if i else 0.0)) for r in rows]
    phases[name] = ms
    print(f"{name:14s} n={len(ms)} median_ms={statistics.median(ms):7.2f} min_ms={min(ms):7.2f} max_ms={max(ms):7.2f}")

medians = {name: statistics.median(ms) for name, ms in phases.items()}
largest = max(medians, key=medians.get)
others_max = max(max(ms) for name, ms in phases.items() if name != largest)
print(f"\nlargest median: {largest} ({medians[largest]:.2f} ms); largest maximum among the other phases: {others_max:.2f} ms")
print(f"the lesson's threshold (median above every other phase's maximum): {medians[largest] > others_max}")
print(f"dns on the first request: {phases['dns'][0]:.2f} ms; median of the later requests: {statistics.median(phases['dns'][1:]):.2f} ms")
print(f"share of the median total spent before any response byte arrived: "
      f"{100 * (1 - medians['transfer'] / sum(medians.values())):.1f}%")

fig, ax = plt.subplots(figsize=(9, 4))
left_edge = np.zeros(len(rows))
for name in names:
    ax.barh(np.arange(1, len(rows) + 1), phases[name], left=left_edge, label=name)
    left_edge += np.array(phases[name])
ax.invert_yaxis(); ax.set_yticks(range(1, len(rows) + 1))
ax.set(xlabel="milliseconds since the request began", ylabel="request number", title="[recorded] Ten HTTPS requests to example.com, split into phases")
ax.legend(ncol=5, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.32)); ax.grid(alpha=0.3, axis="x")
plt.show()

# %% [markdown]
# **What to notice.** With the stored rows, the five summary lines are the lesson's reference output. Three phases of similar size (connect, handshake, server wait) make up nearly the whole bar; the transfer of this tiny page is too thin to see. The two largest phases are nearly tied, so the threshold test prints `False`: there is no single dominant cost. The first bar has a visibly longer first segment: the name lookup was slow once and then answered from a cache. Connect and handshake each cost network round trips, so this request is mostly distance and protocol, not data. For a multi-gigabyte model file the last segment would dominate instead.

# %% [markdown]
# ## Try it
#
# Four exercises. Predict, then run the answer cell.
#
# ### Try it 1: send a header and see it arrive (lesson entry 5)
# Add a header `X-Experiment: day0` to a raw request for `/echo`. Predict whether the server reports the header's name exactly as you typed it.

# %%
my_header = "X-Experiment: day0"        # <- edit me
_, _, body = raw_exchange(f"GET /echo?n=1 HTTP/1.0\r\nHost: {HOST}:{PORT}\r\n{my_header}\r\n\r\n", show=False)
echoed = json.loads(body)
print("the server saw path:", echoed["path"])
for name, value in echoed["headers"].items():
    print(f"   {name}: {value}")

# %% [markdown]
# **Worked answer.** A header is one line, `Name: value`, between the request line and the blank line. The server received exactly the headers that were typed and nothing else: no `User-Agent`, no `Accept`. Tools such as curl and `urllib` add those for you (compare with section 5). Header names are case-insensitive in HTTP, so a program should look them up without relying on capitalization.
#
# ### Try it 2: which failures are worth retrying?
# For each status code below, predict whether the lesson's backoff pattern retries it.

# %%
codes = [400, 401, 403, 404, 429, 500, 502, 503, 504]      # <- edit me
retried_by_pattern = (429, 502, 503, 504)                   # the tuple in the lesson's six lines
meaning = {400: "malformed request", 401: "missing or invalid authentication", 403: "refused", 404: "absent resource",
           429: "rate limit", 500: "server error", 502: "bad gateway", 503: "service unavailable", 504: "gateway timeout"}
for code in codes:
    print(f"{code}  {meaning.get(code, '?'):<34} class {code // 100}xx  retried by the lesson's pattern: {code in retried_by_pattern}")

# %% [markdown]
# **Worked answer.** The 4xx codes say the *request* is the problem; sending the same request again gives the same answer, so they are not retried. The exception is 429, which says "too many requests for now": waiting is exactly the fix. The lesson's small pattern retries 502, 503 and 504 but not 500; curl's `--retry` list in the lesson's entry 15 also includes 408 and 500. Which codes to retry is a choice a client makes and should state.
#
# ### Try it 3: where does a message end?
# A client sends two requests' worth of text in a single write. Predict how many responses come back on the one connection.

# %%
two_requests = (f"GET /health HTTP/1.0\r\nHost: {HOST}:{PORT}\r\n\r\n"
                f"GET /v1/models HTTP/1.0\r\nHost: {HOST}:{PORT}\r\n\r\n")       # <- edit me
with socket.create_connection((HOST, PORT), timeout=5) as connection:
    connection.sendall(two_requests.encode("ascii"))
    received = b""
    while chunk := connection.recv(4096):
        received += chunk
print("status lines in what came back:", received.count(b"HTTP/1.0 "))
print("body:", received.partition(b"\r\n\r\n")[2].decode())

# %% [markdown]
# **Worked answer.** One response. The server read the stream up to the first blank line, which ends the first request; with HTTP/1.0 it then answers and closes the connection, and the second request's bytes are never read. The *protocol's* rules decide where a message ends, not the number of writes. (HTTP/1.1 keeps the connection open and would answer both, in order.)
#
# ### Try it 4: a cached name lookup
# Using the recorded phases of section 12: predict how much shorter the first request would have been if its name lookup had cost what the later ones did.

# %%
first_total = sum(phases[name][0] for name in names)
later_dns = statistics.median(phases["dns"][1:])
saved = phases["dns"][0] - later_dns
print(f"first request total: {first_total:.2f} ms, of which dns {phases['dns'][0]:.2f} ms")
print(f"with the later requests' median dns ({later_dns:.2f} ms) it would be {first_total - saved:.2f} ms: {100 * saved / first_total:.0f}% shorter")
print(f"median total of requests 2 to {len(rows)}: {statistics.median([sum(phases[name][i] for name in names) for i in range(1, len(rows))]):.2f} ms")

# %% [markdown]
# **Worked answer.** Subtract the difference between the first lookup and a cached one from the first total. The adjusted total is still above the median of the later requests, because the first request's other phases happened to be a little slow too. The lesson's point stands: your operating system's cache is part of what you measure, and the first sample of any timing series deserves a separate look.

# %% [markdown]
# ## Shut down the server and prove the notebook stayed on loopback

# %%
server.shutdown()                       # stop serve_forever
server.server_close()                   # release the port
thread.join(timeout=5)
socket.socket.connect = _real_connect   # remove the guard
urllib.request.install_opener(urllib.request.build_opener())

print("server thread still running:", thread.is_alive())
print("requests the loopback server answered:", len(request_log))
print("connections opened by this notebook:", len(contacted), "| distinct destinations:", sorted(set(contacted)))
print("every destination was loopback:", set(contacted) <= LOOPBACK)
