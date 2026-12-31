# Day 0 primer: the internet for an ML engineer

> **Time:** ~90 min · **You need:** your laptop, SSH access to `learner@192.0.2.11`, Bash, `curl`, and the Spark repo at `~/file.transformer` with its `.venv` · **Deep dive:** Chapter 27b §§27b.2–27b.7, Chapter 33 §33.3, Chapter 39 §39.2, Chapter 46 §46.1. · notebook: [notebooks/nb00p_internet.ipynb](../notebooks/nb00p_internet.ipynb)

Today you will inspect downloads, recognize failures, and query the course model server. An **API**, application programming interface, lets one program request work from another. A **server** waits for requests; a **client** sends them. Either machine can play either role.

Read for 40 minutes, do the guided lab for 30, then finish the experiment and questions. **[run on the Spark]** marks real output from `example-gpu-host`, aarch64, on 2026-10-06 through a restricted terminal. **[run here]** means laptop. Laptop **[expected] (unverified)** steps were not executed here.

Your files go under `work/day0/p0h/` (create it once with `mkdir -p work/day0/p0h`); the author's saved copies are under `runs/day0/p0h/`; scripts live in `code/day0/`. API bodies, timestamps, and latency change. Compare meanings, not identical numbers. Archived commands and results are in commands.json (local/historical artifact omitted).

## 1. Mental model

> ```text
> client: URL → name lookup → TCP connection → TLS → HTTP request
>                                                     ↓
> client: bytes ← HTTP response ← server application ← request
> ```
>
> **One-sentence model:** a URL names a resource; successive protocols deliver a request and bring back a response whose meaning your program must check.
>
> **Misconception:** “The connection worked, therefore the model answered correctly.” Connection, authenticated identity, status, valid JSON, and a useful answer are separate checks.
>
> **One-command proof [run on the Spark]:**
>
> `mkdir -p work/day0/p0h && curl -sSv --http1.1 --max-time 20 https://example.com -o work/day0/p0h/example.html`

**DNS**, the Domain Name System, supplies address information for names such as `example.com`. Your application may also consult local name mappings or caches. An **IP address** identifies a network endpoint; a **port** identifies a service endpoint within that address context. **TCP**, Transmission Control Protocol, provides a reliable, ordered byte stream between endpoints ([from docs](https://www.rfc-editor.org/rfc/rfc9293.html), §2.2). A **stream** has byte order, not separate “one write equals one message” boundaries. **TLS**, Transport Layer Security, encrypts traffic and checks the intended peer against the client's trust rules ([from docs](https://www.rfc-editor.org/rfc/rfc8446.html), §1: authentication, confidentiality, integrity). **HTTP**, Hypertext Transfer Protocol, gives those bytes request and response structure.

The proof deliberately asks for HTTP/1.1 so its text is easy to read. Modern browsers may use HTTP/2 over TCP or HTTP/3 over QUIC ([from docs](https://www.rfc-editor.org/rfc/rfc9114.html)), a transport built over UDP ([from docs](https://www.rfc-editor.org/rfc/rfc9000.html), §21.5: “QUIC runs over UDP”); the diagram is the path for this exercise, not every possible web connection. A cached DNS answer or reused connection can also skip fresh setup. For depth, go to Chapter 27b §27b.2, “Names,” and §27b.3, “Ports, sockets, TCP and UDP.”

**[run on the Spark] excerpts from the proof's real verbose output:**

```text
* Host example.com:443 was resolved.
* IPv6: 2606:4700:10::6814:179a, 2606:4700:10::ac42:93f3
* IPv4: 104.20.23.154, 172.66.147.243
*   Trying [2606:4700:10::6814:179a]:443...
* Connected to example.com (2606:4700:10::6814:179a) port 443
```

```text
*  SSL certificate verify ok.
```

```text
> GET / HTTP/1.1
> Host: example.com
> User-Agent: curl/8.5.0
> Accept: */*
```

```text
< HTTP/1.1 200 OK
```

Certificate checks concern peer identity; `200` concerns HTTP. Neither establishes factual truth. The full transcript is verbose.txt (local/historical artifact omitted). Adapted assessment from [prereq/linux/networking/units/04_dns_dhcp_tls_and_application_identity.md](../prereq/linux/networking/units/04_dns_dhcp_tls_and_application_identity.md), exercise D2: if a successful response identifies a different request, reject it for your task while preserving the actual body.

## 2. The 20 things you will use every day

Run entries that contact port 8033 while the CPU server from section 3 is running. A **flag** is an option such as `-I` that changes a command's behavior. A **header** is named metadata accompanying a request or response; the **body** carries the content. The command-line client `curl` lets you see all of them. Its option semantics are documented in the [curl manual](https://curl.se/docs/manpage.html).

### 1. Read a URL

A **URL**, uniform resource locator, contains a scheme, host, optional port, path, and optional query and fragment. The scheme selects a protocol. A query carries parameters; a fragment selects a client-side location and is not sent in the HTTP request ([from docs](https://www.rfc-editor.org/rfc/rfc3986.html#section-3.5): the user agent separates it before it dereferences the URI).

```bash
.venv/bin/python -c 'from urllib.parse import urlsplit; u=urlsplit("https://example.com:443/models?q=gpt2#card"); print(u.scheme,u.hostname,u.port,u.path,u.query,u.fragment)'
```

**[run on the Spark] output; exit status 0**

```text
https example.com 443 /models q=gpt2 card
```

**Gotcha:** Quote URLs containing `&`; Bash otherwise treats it as a background operator.

### 2. Look up a name

`getent` asks the configured Linux name-service mechanism for an address. DNS records called **A** and **AAAA** describe IPv4 and IPv6 respectively; a name can have either or both. This command asks specifically for IPv4.

```bash
getent ahostsv4 example.com | head -2
```

**[run on the Spark] output; exit status 0**

```text
104.20.23.154   STREAM example.com
104.20.23.154   DGRAM
```

**Gotcha:** A successful lookup says nothing about whether the service port accepts connections.

### 3. Watch the conversation with `-v`

Verbose mode writes diagnostics to standard error, the separate diagnostic output stream. The normal response body goes to the file named by `-o`. Here the first lines show resolution and connection before HTTP.

```bash
curl -sSv --http1.1 --max-time 20 https://example.com -o work/day0/p0h/example.html
```

**[run on the Spark] excerpt; exit status 0**

```text
* Host example.com:443 was resolved.
* IPv6: 2606:4700:10::6814:179a, 2606:4700:10::ac42:93f3
* IPv4: 104.20.23.154, 172.66.147.243
*   Trying [2606:4700:10::6814:179a]:443...
* Connected to example.com (2606:4700:10::6814:179a) port 443
* ALPN: curl offers http/1.1
```

**Gotcha:** Verbose authenticated requests can expose credentials. Use public URLs for this exercise.

### 4. Ask for headers with `-I`

`-I` sends **HEAD**, a method that requests response metadata without the response body. A **method** names the requested action. Read status and content type before choosing how to parse a resource.

```bash
curl -sSI --max-time 20 https://example.com
```

**[run on the Spark] excerpt; exit status 0**

```text
HTTP/2 200 
date: Tue, 06 Oct 2026 19:05:11 GMT
content-type: text/html; charset=utf-8
server: cloudflare
last-modified: Sun, 04 Oct 2026 20:44:03 GMT
```

**Gotcha:** HEAD support varies; a HEAD failure does not necessarily imply GET fails.

### 5. Send a header with `-H`

The **Accept** header names a representation your client wants. A representation is an encoding of a resource, such as JSON. This GET reads public PyTorch repository metadata without modifying GitHub.

```bash
curl -fsS --max-time 20 -H 'Accept: application/vnd.github+json' https://api.github.com/repos/pytorch/pytorch -o work/day0/p0h/github.json; jq -r .full_name work/day0/p0h/github.json
```

**[run on the Spark] output; exit status 0**

```text
pytorch/pytorch
```

**Gotcha:** `Accept` describes the wanted response; `Content-Type` describes the body you actually send.

### 6. Fetch model metadata

The Hub is a service holding model repositories and their metadata. `-L` follows an HTTP **redirect**, a response pointing to another URL. This short model name redirects to the organization-qualified repository.

```bash
curl -fsSL --max-time 20 https://huggingface.co/api/models/gpt2 -o work/day0/p0h/hub-follow.json; jq -r .id work/day0/p0h/hub-follow.json
```

**[run on the Spark] output; exit status 0**

```text
openai-community/gpt2
```

**Gotcha:** Without `-L`, this run returned redirect text instead of JSON; inspect failures before retrying.

### 7. Save a body and measure with `-o` and `-w`

`-o` selects an output file; `-w` prints chosen transfer measurements after completion. **Latency** is elapsed delay, whereas **throughput** is work or bytes per unit time. This is total request time, including setup.

```bash
curl -fsS --max-time 20 https://example.com -o work/day0/p0h/example.html -w 'status=%{http_code} bytes=%{size_download} seconds=%{time_total}\n'
```

**[run on the Spark] output; exit status 0**

```text
status=200 bytes=577 seconds=0.081623
```

**Gotcha:** A file being present does not prove it contains the intended response. Check HTTP status and content.

### 8. Send JSON with `-d`

`-d` supplies request data and makes this request a POST. Here **POST** asks the local model to generate text; it is not a download. `jq` selects response fields so the random request identifier does not distract you.

```bash
curl -fsS --max-time 30 http://127.0.0.1:8033/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","messages":[{"role":"user","content":"Say hello."}],"temperature":0,"max_tokens":8}' | jq '{object, model, choices, usage}'
```

**[run on the Spark] output; exit status 0**

```text
{
  "object": "chat.completion",
  "model": "Qwen/Qwen2.5-0.5B-Instruct",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "Hello! How can I assist you today"
      },
      "finish_reason": "length"
    }
  ],
  "usage": {
    "prompt_tokens": 32,
    "completion_tokens": 8,
    "total_tokens": 40
  }
}
```

**Gotcha:** Use `Content-Type: application/json`; otherwise this data flag defaults to a form content type, `application/x-www-form-urlencoded` (local `man curl`, `-d`).

### 9. Read a failure status

HTTP **status codes** classify outcomes: 2xx success, 3xx redirects, 4xx request-side problems, and 5xx server-side problems. This deliberately absent local resource gives a real 404, “not found.”

```bash
curl -sS --max-time 10 http://127.0.0.1:8033/missing -w '
status=%{http_code}
'
```

**[run on the Spark] output; exit status 0**

```text
{"error": "not found"}
status=404
```

**Gotcha:** Plain curl can exit successfully for HTTP 404. Add `-f` when your script needs HTTP errors to fail; curl then exits with code 22 for a status of 400 or greater (local `man curl`, `-f`).

### 10. Inspect headers and body together

`-D -` writes response headers to standard output; the final dash means that output stream rather than a named file. `Content-Length` counts body bytes. `Content-Type` helps distinguish JSON from HTML.

```bash
curl -sS -D - --max-time 10 http://127.0.0.1:8033/health
```

**[run on the Spark] output; exit status 0**

```text
HTTP/1.1 200 OK
Server: BaseHTTP/0.6 Python/3.12.3
Date: Tue, 06 Oct 2026 19:05:36 GMT
Content-Type: application/json
Content-Length: 16

{"status": "ok"}
```

**Gotcha:** Do not save this combined output as a JSON file: its initial lines are not JSON.

### 11. Pretty-print JSON

**JSON**, JavaScript Object Notation, stores objects, arrays, strings, numbers, booleans and null. Objects use string keys; arrays use ordered items. `json.tool` adds readable whitespace without changing the values.

```bash
printf '%s\n' '{"model":"gpt2","ready":true,"tags":["text",null]}' | .venv/bin/python -m json.tool
```

**[run on the Spark] output; exit status 0**

```text
{
    "model": "gpt2",
    "ready": true,
    "tags": [
        "text",
        null
    ]
}
```

**Gotcha:** JSON needs double quotes, lowercase `true`/`false`/`null`, and no trailing comma.

### 12. Turn JSON bytes into Python values

`json.loads` parses a string into Python objects; an object becomes a dictionary and an array becomes a list. A dictionary maps keys to values. `jq -r .full_name` offers a short shell equivalent for one field.

```bash
.venv/bin/python -c 'import json; from pathlib import Path; d=json.loads(Path("work/day0/p0h/github.json").read_text()); print(type(d).__name__, d["full_name"], type(d["stargazers_count"]).__name__)'
```

**[run on the Spark] output; exit status 0**

```text
dict pytorch/pytorch int
```

**Gotcha:** Parsing establishes syntax, not that required keys exist or have suitable types.

### 13. Read HTML as a tree

**HTML**, Hypertext Markup Language, describes document elements using tags. The parser extracts the page title and anchor links; an anchor is an `a` element with an `href` destination. The current page has no anchors.

```bash
.venv/bin/python code/day0/html20.py
```

**[run on the Spark] output:**

```text
title: Example Domain
links: []
```

**Gotcha:** Downloaded HTML is not a JavaScript-executed browser page.

### 14. Check an environment variable without showing it

An **environment variable** is a named string inherited by child processes. API keys identify or authorize a caller. This demo checks a deliberately unset key name and prints only whether a value exists.

```bash
env -u DAY0_API_KEY .venv/bin/python -c 'import os; print("key present:", bool(os.environ.get("DAY0_API_KEY")))'
```

**[run on the Spark] output; exit status 0**

```text
key present: False
```

**Gotcha:** Do not print keys, put them in source code, or paste them into a research log.

### 15. Retry a read within a budget

`--retry` repeats eligible transient failures (a timeout, or HTTP 408, 429, 500, 502, 503 or 504; local `man curl`); `--max-time` bounds a transfer and `--retry-max-time` bounds the retry window. A **transient** failure may disappear without changing your request. This GET succeeded immediately.

```bash
curl -fsS --retry 2 --retry-max-time 15 --max-time 10 https://example.com -o /dev/null -w 'status=%{http_code}\n'
```

**[run on the Spark] output; exit status 0**

```text
status=200
```

**Gotcha:** A retry can repeat remote work. Do not automatically retry paid or modifying requests.

### 16. List and download through `huggingface_hub`

The Python Hub library lists repository files and downloads an individual configuration file into a **cache**, a local reusable copy. This fetches `config.json`, not model weights, and stores it under this exercise directory.

```bash
.venv/bin/python code/day0/internet.py hub
```

**[run on the Spark] output; exit status 0**

```text
config.json listed: True
model_type: gpt2
downloaded bytes: 665
```

**Gotcha:** Use a reviewed revision for reproducibility; the default branch can change.

### 17. Use `gh api`

`gh` is the GitHub command-line client. Its `api` subcommand sends a REST API request, and `--jq` extracts a field. This observed request is a read of a public repository.

```bash
gh api repos/pytorch/pytorch --jq .full_name
```

**[run on the Spark] output; exit status 0**

```text
pytorch/pytorch
```

**Gotcha:** Your shell may lack authentication even when another shell has it. Read the error; public curl GETs remain available.

### 18. Resume a file with `wget -c`

`wget` is a download client. `-c`, continue, can resume a partial file when server support and content permit it (local `man wget`, `-c`). `-O` chooses the destination path. We practice on a small page before handling large weights.

```bash
wget -q -c -O work/day0/p0h/example-wget.html https://example.com; wc -c work/day0/p0h/example-wget.html
```

**[run on the Spark] output; exit status 0**

```text
577 work/day0/p0h/example-wget.html
```

**Gotcha:** Keep a stable URL/revision and verify the complete file. Large-file resumption: **(unverified)**.

### 19. Compute a checksum

A **checksum** summarizes file bytes. SHA-256 produces a hash that makes accidental corruption detectable when compared with an independently trusted expected hash. This line records our downloaded page, not an authenticity certificate.

```bash
sha256sum work/day0/p0h/example-wget.html
```

**[run on the Spark] output; exit status 0**

```text
25ddf2c883e0d1958ea971d279a7e4f0fd446724ee3db7db19dadabd4a62e484  work/day0/p0h/example-wget.html
```

**Gotcha:** Hashing a bad download gives a valid hash of bad bytes. Obtain the expected value separately.

### 20. Locate the actual listener

`ss` reports sockets, the kernel objects used for communication. `-ltnp` means listening sockets, TCP, numeric ports (no service-name lookup), and the owning process (local `man ss`). The observed local server listens on Spark loopback at port 8033.

```bash
ss -ltnp '( sport = :8033 )'
```

**[run on the Spark] output; exit status 0**

```text
State  Recv-Q Send-Q Local Address:Port Peer Address:PortProcess
LISTEN 0      5          127.0.0.1:8033      0.0.0.0:*    users:(("python",pid=5,fd=26))
```

**Gotcha:** A listener can exist before a model is ready; follow this check with `/health` and a real chat request.

### Connect the commands to the ideas

A **REST API** exposes URL resources through HTTP methods. GET reads, HEAD reads metadata, POST submits, PUT commonly replaces, PATCH updates part, and DELETE removes. **Idempotent** means repetition has the same intended effect, not necessarily identical responses or costs. See [HTTP semantics](https://www.rfc-editor.org/rfc/rfc9110.html). Today uses public reads and local generation.

`400` means malformed request, `401` missing or invalid authentication, `403` refusal, `404` absent resource (all [from docs](https://www.rfc-editor.org/rfc/rfc9110.html#section-15.5)), and `429` rate limit ([from docs](https://www.rfc-editor.org/rfc/rfc6585.html#section-4)). A **rate limit** caps request activity over an interval. Inspect allowance/reset headers; GitHub has primary limits (60 requests per hour without authentication on 2026-12-08) and secondary restrictions; the headers are `x-ratelimit-limit`, `x-ratelimit-remaining` and `x-ratelimit-reset`. See the [GitHub rate-limit guide](https://docs.github.com/en/rest/using-the-rest-api/rate-limits-for-the-rest-api).

A **schema** describes acceptable structure and types. Our helper checks required identifiers and refuses missing or wrongly typed values. JSON Schema can express nested constraints; valid syntax or schema still cannot establish factual correctness.

**Exponential backoff** waits longer after consecutive eligible failures. The following six lines use `fetch_json` from `code/day0/internet.py`, with `url` set to the local `/health` endpoint, `HTTPError` imported from `urllib.error`, and `time` imported. They are a small read-only pattern, not a general retry library:

```python
for attempt in range(3):
    try: data = fetch_json(url); break
    except HTTPError as error:
        if error.code not in (429, 502, 503, 504) or attempt == 2: raise
        time.sleep(2 ** attempt)
print(data["status"])
```

**[run on the Spark] output for a healthy first request:**

```text
ok
```

Honor a provider's `Retry-After`; add random variation, **jitter**, to avoid synchronized retries. Investigate malformed bodies and credentials. This small pattern does not retry network exceptions; only its healthy branch was exercised.

Store keys through documented secret mechanisms or environment variables. `.env` stores assignments; Python does not load it automatically. Exclude it from version control, restrict permissions, and never source untrusted assignments as code. `read -rsp 'API key: ' DAY0_API_KEY; export DAY0_API_KEY` is an **[expected] (unverified)** prompt pattern. A bearer token authorizes by possession; protect authenticated traces.

The local **OpenAI-compatible chat API** implements Chapter 33's layout: model identifier, `messages` with `role`/`content`, and generation settings. Read `choices[0].message.content`, finish reason, and `usage`. A **token** is a model input/output unit; Chapter 14 explains tokenization. Finish reason `length` means the budget stopped generation, potentially mid-sentence. Valid responses can contain false claims.

The exact fifteen-line client is [chat_client.py](../code/day0/chat_client.py):

```python
import json
from os import environ
from urllib.request import Request, urlopen
url = environ.get("DAY0_BASE_URL", "http://127.0.0.1:8033") + "/v1/chat/completions"
body = {
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "messages": [{"role": "user", "content": "Say hello."}],
    "max_tokens": 8, "temperature": 0,
}
request = Request(url, data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
with urlopen(request, timeout=30) as response:
    answer = json.loads(response.read())
print(answer["choices"][0]["message"]["content"])
print("usage:", answer["usage"])
```

**Streaming SSE**, server-sent events, sends response pieces as text events over one HTTP response instead of waiting for the entire answer ([from docs](https://html.spec.whatwg.org/multipage/server-sent-events.html): MIME type `text/event-stream`, a blank line ends an event). This server uses `data:` lines, blank-line event separators, JSON chunks containing `choices[0].delta.content`, and a final `data: [DONE]`. Buffer complete events; a network read can contain half an event or several events. Finish and usage information may arrive late. An interrupted stream leaves a partial response. Chapter 33 §33.3 gives streaming evidence; streaming was not rerun here **(unverified)**.

HTML **tags** begin and end elements; attributes add properties such as `href`. The browser builds a **DOM**, document object model, a tree JavaScript can modify. Our [twenty-line parser](../code/day0/html20.py) uses `html.parser`, which needs no extra package. `requests` and `BeautifulSoup` are convenient alternatives if installed. **Scraping**, extracting from page structure, breaks when layout or scripts change. Prefer documented APIs.

The browser's **developer tools Network tab** shows URLs, methods, status, headers, content, timing, and request initiators. On the laptop, open Network, reload, and compare one request with curl: **[run here] [expected] (unverified)**. Cookies, caches, scripts, and proxies can make browser requests differ.

**WebSockets** support a continuing two-way message conversation rather than a sequence of complete HTTP responses. **gRPC**, remote procedure calls using its specific protocol and commonly Protocol Buffers for encoded messages, exposes typed service methods and supports streaming. Neither is required to fetch Hub metadata or use today's chat endpoint. Recognize the protocol before trying curl options or treating a stream as a JSON file.

For **web data for ML**, inspect the site's `robots.txt`, a file declaring crawler access preferences, and the relevant licence, which states permissions for using material. Robots rules are not a copyright licence or access authorization. Record source URLs, collection date, intended use, and exclusions before building a corpus. **Common Crawl** publishes web crawl archives; archive availability does not remove source-specific rights or guarantee usable training text. Chapter 39 §39.2 handles source selection and §39.4 handles cleaning and personal information. See the [robots standard](https://www.rfc-editor.org/rfc/rfc9309.html) and [Common Crawl overview](https://commoncrawl.org/overview).

## 3. Do it now — a visible API table and a local answer

**Minutes 0–5: establish the two terminals.** On your laptop, open a terminal and connect:

```bash
# [run here] [expected] (unverified): laptop
ssh -o BatchMode=yes learner@192.0.2.11
```

Keep the host-key check; investigate an unexpected identity prompt rather than disabling it. Once connected, run `hostname`, then `cd ~/file.transformer`. You should be operating the Spark repo. Use `mkdir -p work/day0/p0h`; this creates the output directory if absent. In this copy the shared interpreter is `.venv/bin/python`; calling it explicitly selects the installed course packages without changing your shell's global Python.

**Minutes 5–10: inspect responses.** Run entries 7, 5, and 6. Use Hub `-L`; pretty-print saved JSON with the shared interpreter. Find repository identifiers. Preserve failing bodies separately; a `.json` suffix does not establish valid JSON.

**Minutes 10–20: start the CPU server and query it.** The author first ran the tutorial's actual self-test, with a deadline and CPU explicitly selected:

```bash
# [run on the Spark]
OMP_NUM_THREADS=4 HF_HOME="$PWD/work/scratch/hf_cache" HF_HUB_OFFLINE=1 timeout 55 .venv/bin/python code/nvidia/serve_hf_model.py --device cpu --dtype fp32 --selftest
```

**[run on the Spark] excerpts; completed successfully before the deadline:**

```text
loaded Qwen/Qwen2.5-0.5B-Instruct in 0.7s: 494.0M params, 1885 MiB of weights in torch.float32, device cpu
serving Qwen/Qwen2.5-0.5B-Instruct at http://127.0.0.1:8033/v1/chat/completions
request: 40 prompt + 24 new tokens in 2.53s = 9.49 tok/s
```

`HF_HOME` points the Hub cache inside the repo; offline mode requires that Chapter 33's model already exists there. `timeout` stops an excessively long run. A **cache miss** means the needed files are absent; follow Chapter 33 §33.3's download instructions before repeating. Do not change to automatic GPU selection to rescue a failing CPU command. The full log, including library warnings and the generated answer, is selftest.txt (local/historical artifact omitted).

For a terminal you can query repeatedly, run the same command without `--selftest`, using `timeout 120` and `CUDA_VISIBLE_DEVICES=''`. Keep it in the foreground. In a second Spark terminal, run entries 8–10 and the fifteen-line client. Stop the foreground server with Ctrl-C when finished. This pattern is **[expected] (unverified)** as an interactive two-terminal workflow; the author's owned driver executed those requests and collected its server automatically.

**Minutes 20–30: produce the visible result.** Run the driver below. It starts the same CPU server, fetches the GitHub, Hub, and local model-list JSON APIs, validates identifiers, saves the bodies, prints a table, sends a chat request, measures latency, and shuts down its own server. It refuses an occupied port. Run it after stopping your manual server:

```bash
# [run on the Spark]
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 .venv/bin/python code/day0/internet.py session --host 192.0.2.11 --lan-url http://192.0.2.11:8033/health
```

**[run on the Spark] output:**

```text
Hello! How can I assist you today
usage: {'prompt_tokens': 32, 'completion_tokens': 8, 'total_tokens': 40}
source  identifier
GitHub  pytorch/pytorch
Hub     openai-community/gpt2
local   Qwen/Qwen2.5-0.5B-Instruct
example.com: n=10 median_ms=87.282 min_ms=73.529 max_ms=116.094
LAN health: n=10 median_ms=0.806 min_ms=0.661 max_ms=1.089
```

The last two lines answer a research question with evidence: is a nearby endpoint faster than an internet page? Ten samples each, 87 ms against 0.8 ms medians, with ranges that do not overlap. What they cannot tell you is where the 87 ms goes, or whether the "nearby" request ever left the Spark (it did not; see section 4). Section 4's experiment takes one total apart.

The temporary server binds the Spark's specified LAN address for this driver, so household LAN clients can reach it during the exercise; keep this short-lived CPU demonstration on your own LAN. The normal manual server binds loopback, which only the Spark can contact directly. To query that loopback server from your laptop, create a foreground SSH forward in another laptop terminal:

```bash
# [run here] [expected] (unverified): laptop
ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -N -L 127.0.0.1:18033:127.0.0.1:8033 learner@192.0.2.11
```

Laptop port 18033 forwards to Spark port 8033. Target `http://127.0.0.1:18033/health` on the laptop; Ctrl-C closes the tunnel. Adapted from `prereq/linux/networking/units/05_ssh_forwarding_and_connection_ownership.md`, P1: label both loopbacks with their owning machines. Forward readiness does not establish destination health; the actual HTTP response does. Go deeper: Chapter 27b §27b.7.

**Done when:** you can point to all three saved JSON files, explain the table identifiers, and find the local reply's `usage` fields. Say aloud which terminal owned each request. No model training has occurred.

## 4. Research practice

### 🔬 Do: where does the time of one HTTPS request go?

**Question.** The session driver above measured complete GETs: about 87 ms for `example.com` against under 1 ms for the local health endpoint. A total hides its parts. Of one HTTPS request from your laptop, how much is name lookup, how much the TCP connection, how much the TLS handshake, how much waiting for the server, and how much the transfer itself?

**Research move: decompose a total into measured phases.** Instead of comparing two totals, you split one total into stages that the client timestamps separately, then ask which stage dominates and whether that is stable across repeats. This is how you find what to fix before you try to fix it.

**Hypothesis and prediction (write both in your log before running).** Name the phase you expect to be largest, and predict yes/no with a threshold: "its median is larger than every other phase's *maximum* across the ten requests" (that is, it dominates even against the others' worst case).

**Design.** Ten sequential `curl` requests to `https://example.com`, each a fresh process with a fresh connection. Held fixed: client, URL, laptop, network. `curl -w` prints cumulative timestamps from the start of the request; the phases are their differences: **DNS** = `time_namelookup`; **TCP connect** = `time_connect − time_namelookup`; **TLS handshake** = `time_appconnect − time_connect`; **server wait** (time to first byte after the handshake) = `time_starttransfer − time_appconnect`; **transfer** = `time_total − time_starttransfer`. Your operating system may cache the DNS answer after the first request; that is part of what you are measuring.

**Metric.** Median milliseconds per phase over the ten requests.

**Variance source (the error bar).** The min–max range of each phase across the ten requests. Routing, server load, Wi-Fi and the DNS cache all vary between requests.

**Commands [run here]** (about two seconds, laptop only, needs internet access):

```bash
mkdir -p work/day0/internet
for i in $(seq 10); do
  curl -fsS --max-time 20 -o /dev/null \
    -w '%{time_namelookup} %{time_connect} %{time_appconnect} %{time_starttransfer} %{time_total}\n' https://example.com
done | tee work/day0/internet/phases_raw.txt
.venv/bin/python - <<'EOF' | tee work/day0/internet/phases.txt
import statistics
rows = [[float(x) for x in line.split()] for line in open("work/day0/internet/phases_raw.txt")]
names = ["dns", "tcp_connect", "tls_handshake", "server_wait", "transfer"]
for i, name in enumerate(names):
    ms = [1000 * (r[i] - (r[i - 1] if i else 0.0)) for r in rows]
    print(f"{name:14s} n={len(ms)} median_ms={statistics.median(ms):7.2f} min_ms={min(ms):7.2f} max_ms={max(ms):7.2f}")
EOF
```

| Phase | Median ms | Min–max ms | Larger than all other phases' max? |
|---|---|---|---|
| DNS | | | |
| TCP connect | | | |
| TLS handshake | | | |
| server wait | | | |
| transfer | | | |

<details><summary>Author's reference output (open after you have written your prediction and run yours)</summary>

The author's laptop, 2026-10-06 **[run here]**, raw timestamps:

```text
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
```

The summary script on those timestamps:

```text
dns            n=10 median_ms=   2.13 min_ms=   1.70 max_ms=  23.13
tcp_connect    n=10 median_ms=  21.54 min_ms=  19.34 max_ms=  27.90
tls_handshake  n=10 median_ms=  30.12 min_ms=  27.83 max_ms=  43.35
server_wait    n=10 median_ms=  31.10 min_ms=  25.51 max_ms=  34.33
transfer       n=10 median_ms=   0.06 min_ms=   0.04 max_ms=   0.08
```

Read as phases: the TCP connect took about 21 ms, the TLS handshake about 30 ms, the server wait about 31 ms, and the transfer of a 1 KB page under 0.1 ms. DNS took 23 ms on the first request and about 2 ms afterwards: the cache at work. The two largest phases are nearly tied, so "TLS dominates" fails the threshold here. The connect and handshake each cost at least one network round trip, so most of this request is distance and protocol, not data.

</details>

**Analysis questions.** Which phase is largest, and does it pass the threshold, or are two phases tied within their ranges? What happened to DNS after the first request? The transfer phase is tiny for a 1 KB page; for which kind of download would it dominate instead (look at entry 18's `wget -c` of a model file)?

**What would change your mind.** If no phase's median exceeds every other phase's maximum, there is no single dominant cost and "make the handshake faster" is not the obvious fix. If the ranking changes when you rerun the ten requests on a different network (phone hotspot versus home Wi-Fi), the decomposition describes your network, not HTTPS.

**What this does not show.** Bandwidth (the page is tiny), server-side computation in general, laptop-to-Spark LAN latency, or anything about HTTP/2 connection reuse, where later requests skip the connect and handshake entirely. The earlier Spark measurement contacted the Spark's own LAN address *from the Spark*, which Linux can deliver locally; it does not measure laptop-to-Spark Ethernet. For that, keep a LAN-bound server running on the Spark and run `internet.py latency --lan-url http://192.0.2.11:8033/health` from the laptop: **[run here] [expected] (unverified)**.

### 📓 Act: the researcher's log

Append an entry to your one Day 0 log, `work/day0/log.md` (create its directory when you do the lesson), in the [research log format](../code/research/research_log_template.md):

```text
### Day 0: internet, phases of one HTTPS request
Date (with timezone), network (home Wi-Fi, wired, hotspot):
Question: which phase of an HTTPS GET to example.com dominates, beyond the others' worst case?
Prediction (written before running): largest phase ____ ; its median > every other phase's max: yes / no
Result: dns ____ ; connect ____ ; tls ____ ; server wait ____ ; transfer ____ ms (medians; ranges ____); raw: work/day0/internet/phases_raw.txt
Surprise:
Prediction score (hit = phase and yes/no both right; near = one right; miss = neither): ____
Next (one change, e.g. the same ten requests over a phone hotspot, or to a server on another continent):
Critique and my response:
```

**Score the prediction** against what you wrote before running.

**Open questions** (one line each):

1. How many round trips does a TLS 1.3 handshake need, and does your measured handshake match about one connect time? [Chapter 27b §27b.2–27b.7](27b_networking_for_ml.md) explains the layers.
2. For an inference server, which phase does a user feel on every token, and which only once? [Chapter 33 §33.3](33_nvidia_ai_frameworks.md) serves a model locally and measures it.
3. What would the same decomposition show for downloading a 500 MB model shard, and how would you check it? [Chapter 39 §39.2](39_data_engineering.md) deals with web-scale data sources.

**Submit for critique.** Render the prompt, replace its `TASK:` line with the Day 0 variant from [critique_prompt.md](../code/research/critique_prompt.md), and ask for a review against [rubric.md](../code/research/rubric.md) dimensions 1 and 5; ask whether your claim matches the timing boundaries:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY="$(sed -n '/^### Day 0: internet/,$p' work/day0/log.md)" ABSTRACT=none RESULTS=none \
  RAW=work/day0/internet/phases.txt > work/day0/internet_critique_prompt.txt
```

Record the critique and a three-line response (agree / disagree with evidence / next step) in the entry. Following [MENTOR.md](../MENTOR.md), you have practised the research loop without the later chapters' larger reporting blocks.

**Done when** this prints `ok` (it fails on a fresh clone):

```bash
test "$(wc -l < work/day0/internet/phases_raw.txt 2>/dev/null)" -ge 10 2>/dev/null \
  && test -s work/day0/internet_critique_prompt.txt \
  && sed -n '/^### Day 0: internet/,/^### /p' work/day0/log.md | grep -Eq '^Prediction score[^:]*: *(hit|near|miss)' && echo ok
```

## 5. When it breaks

| Symptom | Likely layer | Next bounded check or action |
| --- | --- | --- |
| Could not resolve host | Name lookup | Check the quoted name with `getent`; preserve its result before changing anything. |
| Connection refused | Listener/address | Identify client machine; inspect the intended server with `ss -ltnp`. |
| Connection times out | Path or delayed operation | Keep the timeout and URL; distinguish connection setup from response waiting. |
| TLS certificate error | Identity/trust | Check host and time; do not remove certificate verification. |
| JSON parser reports invalid syntax | Redirect/error/body | Inspect status, content type, and saved bytes; use `-L` for the observed Hub redirect. |
| HTTP 401 or 403 | Authentication/permission | Check key presence without printing it; confirm requested resource permission. |
| HTTP 429 | Request allowance | Read server retry/reset headers; stop rapid retries and use a bounded backoff. |
| Server exits or port already occupied | Local lifecycle/cache | Read `cpu-server.log`; stop only your own server; check cached model files. |

Adapted diagnostic method from `prereq/linux/networking/units/10_diagnosis_and_reversible_repair.md`: retain the first failure, list competing explanations, choose an observation that separates them, and change only demonstrated faulty owned state. The imported unit is deeper about routes, firewalls, failed observers, and evidence boundaries.

## 6. Go deeper

| Need | Next reading |
| --- | --- |
| Names, TLS, ports, request paths | [Chapter 27b §§27b.2–27b.4](27b_networking_for_ml.md) (portable overview) |
| Verified transfers and SSH forwards | Chapter 27b §§27b.6–27b.7, in [the same chapter](27b_networking_for_ml.md) |
| Chat serving, streaming, inference products | [Chapter 33 §33.3](33_nvidia_ai_frameworks.md#333-serving-a-model-locally-for-real-run-on-the-spark) |
| Collection rights, cleaning, corpus construction | [Chapter 39 §§39.2–39.4](39_data_engineering.md#392-sources-licenses-and-web-scale-pipelines) |
| Hub files, revisions, caches, sharing | [Chapter 46 §§46.1 and 46.8](46_huggingface_ecosystem.md#461-the-map-repositories-files-revisions-and-cache) |
| Address arithmetic and both route directions | `prereq/linux/networking/units/01_address_bits_and_prefixes.md` and `02_frames_neighbors_and_bidirectional_routes.md` |
| Streams, identity, and forwarding ownership | Imported units 03–05, beginning at [unit 03](../prereq/linux/networking/units/03_sockets_tcp_udp_and_stream_contracts.md) |
| Policy, NAT, container paths, capacity, diagnosis | Imported units 06–10, beginning at [unit 06](../prereq/linux/networking/units/06_kernel_forwarding_and_nftables_policy.md) |

The imported course's [primary-source ledger](../prereq/linux/networking/guides/PRIMARY_SOURCES.md) and [SSH protocol](../prereq/linux/networking/labs/SSH_PROTOCOL.md) distinguish documented behavior, declared exercise predictions, and observed execution. We reuse that distinction; their proposed isolated networking labs are not evidence that this primer changed host routing or firewall settings.

## 7. ✅ Check yourself

1. What did TLS success establish in the curl trace? **Answer:** the client's peer certificate and intended identity checks passed under its trust policy; it did not establish the truth of the page or model answer.
2. Why did the initial Hub body fail JSON parsing? **Answer:** it was redirect text. Following the redirect with `-L` returned the organization-qualified model metadata.
3. Why check fields after `json.loads`? **Answer:** JSON can be syntactically valid while missing the identifier or containing the wrong type. Parsing and schema acceptance are different checks.
4. Does laptop `127.0.0.1:8033` mean Spark port 8033? **Answer:** no. Each machine owns its loopback. Use a forward with explicitly identified listener and destination owners. Adapted from imported unit 05, P1.
5. Can a client timeout prove no remote work occurred? **Answer:** no. Preserve the failed request and investigate remote completion before retrying an operation with effects. Adapted from imported unit 04's translation practice.

## Sources

Accessed 2026-12-08. Entries 1–7, 11–15, 18–19 were re-run that day on the laptop (curl 8.14.1, Wget 1.25.0) into a scratch `work/day0/p0h/`; the transcript is `runs/review_20261208/aud-primers/py_c_net/internet_laptop.txt`. The entries that need the model server on port 8033, `gh`, the Hub library and every `[run on the Spark]` output were not re-run.

**Primary sources**

1. curl man page, the curl project, <https://curl.se/docs/manpage.html>, and the local `man curl` (8.14.1). `-d`, `-f`, `-I`, `-L`, `-o`, `-w` variables (`time_namelookup`, `time_connect`, `time_appconnect`, `time_starttransfer`, `time_total`), `--retry`. Used in section 2 and the 🔬 experiment.
2. RFC 9110, *HTTP Semantics*, IETF, 2022, <https://www.rfc-editor.org/rfc/rfc9110.html>. Methods (§9), idempotent methods (§9.2.2), status code classes and 400/401/403/404 (§15). Used in entries 4, 9 and “Connect the commands to the ideas”.
3. RFC 6585, *Additional HTTP Status Codes*, IETF, 2012, <https://www.rfc-editor.org/rfc/rfc6585.html>. 429 and `Retry-After`. Used in “Connect the commands to the ideas”.
4. RFC 3986, *Uniform Resource Identifier (URI): Generic Syntax*, IETF, 2005, <https://www.rfc-editor.org/rfc/rfc3986.html>. Scheme, authority, path, query, fragment (§3). Used in entry 1.
5. RFC 9293, *Transmission Control Protocol*, IETF, 2022, <https://www.rfc-editor.org/rfc/rfc9293.html>. “A reliable, in-order, byte-stream service.” Used in section 1.
6. RFC 8446, *The Transport Layer Security (TLS) Protocol Version 1.3*, IETF, 2018, <https://www.rfc-editor.org/rfc/rfc8446.html>. Used in section 1 and open question 1.
7. RFC 9114, *HTTP/3*, and RFC 9000, *QUIC*, IETF, <https://www.rfc-editor.org/rfc/rfc9114.html>, <https://www.rfc-editor.org/rfc/rfc9000.html>. Used in section 1.
8. RFC 9309, *Robots Exclusion Protocol*, IETF, 2022, <https://www.rfc-editor.org/rfc/rfc9309.html>. “These rules are not a form of access authorization.” Used in the web-data paragraph.
9. *HTML Living Standard*, §9.2 “Server-sent events”, WHATWG, <https://html.spec.whatwg.org/multipage/server-sent-events.html>. Used in the streaming paragraph.
10. *Rate limits for the REST API*, GitHub Docs, <https://docs.github.com/en/rest/using-the-rest-api/rate-limits-for-the-rest-api>. Used in “Connect the commands to the ideas”.
11. Common Crawl, *Overview*, <https://commoncrawl.org/overview>. Used in the web-data paragraph.
12. Local manual pages `man wget` (`-c`), `man ss` (`-l -t -n -p`), `man getent` (`ahostsv4`). Used in entries 2, 18 and 20.

**Secondary sources to expand with**

- James Kurose and Keith Ross, *Computer Networking: A Top-Down Approach*: DNS, TCP, TLS and HTTP in textbook order.
- Ilya Grigorik, *High Performance Browser Networking* (free online): latency, TLS handshakes, HTTP/2 and HTTP/3.
- Daniel Stenberg, *Everything curl* (free online): the book-length companion to the man page.
- MDN Web Docs, “HTTP”: readable reference pages for methods, headers and status codes.

**Unverified claims**

- The round-trip count of a TLS 1.3 handshake (open question 1) is left for you to check: the RFC 8446 text read for this section shows the message flow in Figure 1 but the sentence was not located. (unverified)
- The OpenAI-compatible chat layout, the `huggingface_hub` behaviour in entry 16, `gh api` in entry 17, WebSockets and gRPC are described from the course's own code and recorded Spark outputs; their upstream documentation was not opened for this section. (unverified)
- Large-file resumption with `wget -c` stays (unverified), as the entry says. A second run of entry 18 on a complete 577-byte file exited 0 and left the file unchanged.
