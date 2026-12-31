"""Day 0 HTTP exercises. Public GETs only; local chat explicitly CPU.

Run from the repository root. No credentials are read by this script.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager
from html.parser import HTMLParser
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work/day0/p0h"
BASE = "http://127.0.0.1:8033"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def fetch_json(url):
    request = Request(url, headers={"User-Agent": "day0-learning", "Accept": "application/json"})
    with urlopen(request, timeout=20) as response:
        return json.loads(response.read())


def rows(documents):
    """Validate only the fields our table needs, not whole provider schemas."""
    github, hub, local = documents
    if not isinstance(github.get("full_name"), str):
        raise ValueError("GitHub full_name must be a string")
    if not isinstance(hub.get("id"), str):
        raise ValueError("Hub id must be a string")
    if not isinstance(local.get("data"), list) or not local["data"]:
        raise ValueError("local data must be a non-empty list")
    model_id = local["data"][0]["id"]
    if not isinstance(model_id, str):
        raise ValueError("local model id must be a string")
    return [("GitHub", github["full_name"]), ("Hub", hub["id"]), ("local", model_id)]


def table():
    OUT.mkdir(parents=True, exist_ok=True)
    urls = ["https://api.github.com/repos/pytorch/pytorch",
            "https://huggingface.co/api/models/gpt2", BASE + "/v1/models"]
    documents = [fetch_json(url) for url in urls]
    for name, doc in zip(("github", "hub", "models"), documents):
        (OUT / (name + ".json")).write_text(json.dumps(doc, indent=2) + "\n")
    print("source  identifier")
    for name, identifier in rows(documents):
        print(f"{name:7} {identifier}")


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_title = False
        self.title = ""
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self.in_title = True
        if tag == "a":
            href = dict(attrs).get("href")
            if href is not None:
                self.links.append(href)

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False

    def handle_data(self, text):
        if self.in_title:
            self.title += text


def html():
    with urlopen("https://example.com", timeout=20) as response:
        page = Page()
        page.feed(response.read().decode("utf-8"))
    print("title:", page.title)
    for link in page.links:
        print("link:", link)


def hub():
    from huggingface_hub import HfApi, hf_hub_download
    files = HfApi().list_repo_files("gpt2")
    print("config.json listed:", "config.json" in files)
    path = hf_hub_download("gpt2", "config.json", cache_dir=str(OUT / "hub-cache"))
    cfg = json.loads(Path(path).read_text())
    print("model_type:", cfg["model_type"])
    print("downloaded bytes:", Path(path).stat().st_size)


def latency(lan=BASE + "/health"):
    OUT.mkdir(parents=True, exist_ok=True)
    data = {}
    for label, url in (("example.com", "https://example.com"), ("LAN health", lan)):
        samples = []
        for _ in range(10):
            start = time.perf_counter()
            with urlopen(url, timeout=20) as response:
                response.read()
            samples.append(1000 * (time.perf_counter() - start))
        data[label] = samples
        print(f"{label}: n={len(samples)} median_ms={statistics.median(samples):.3f} "
              f"min_ms={min(samples):.3f} max_ms={max(samples):.3f}")
    (OUT / "latency.json").write_text(json.dumps(data, indent=2) + "\n")


@contextmanager
def server(host="127.0.0.1"):
    """Own a CPU server, refuse occupied port, collect exactly our child."""
    import socket
    with socket.socket() as probe:
        probe.bind((host, 8033))
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="4", HF_HOME=str(ROOT / "runs/hf_cache"),
               HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    with (OUT / "cpu-server.log").open("w") as log:
        child = subprocess.Popen([sys.executable, str(ROOT / "code/nvidia/serve_hf_model.py"),
                                  "--device", "cpu", "--dtype", "fp32", "--port", "8033", "--host", host],
                                 cwd=ROOT, env=env, stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 50
            while True:
                if child.poll() is not None:
                    raise RuntimeError(f"CPU server exited; inspect {(OUT / 'cpu-server.log').relative_to(ROOT)}")
                try:
                    if fetch_json(BASE + "/health")["status"] == "ok":
                        break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("CPU server not ready in 50 seconds")
                    time.sleep(.2)
            yield
        finally:
            if child.poll() is None:
                child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)


def main():
    global BASE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["table", "html", "hub", "latency", "session"])
    parser.add_argument("--lan-url", default=BASE + "/health")
    parser.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1", "192.0.2.11"])
    args = parser.parse_args()
    if args.task == "session":
        BASE = f"http://{args.host}:8033"
        with server(args.host):
            table()
            subprocess.run([sys.executable, str(ROOT / "code/day0/chat_client.py")], check=True,
                           env=dict(os.environ, DAY0_BASE_URL=BASE))
            latency(args.lan_url)
    elif args.task == "latency":
        latency(args.lan_url)
    else:
        globals()[args.task]()


if __name__ == "__main__":
    main()
