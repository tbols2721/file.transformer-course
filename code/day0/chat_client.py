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
