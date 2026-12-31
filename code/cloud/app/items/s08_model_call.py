"""Section 5: the model call, answered by botocore's Stubber: success, retries, fallback, degraded."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # code/cloud/app, where the package lives
import offline

offline.make_safe()     # dummy keys, empty config files, no metadata lookup: BEFORE boto3 is imported

import json
import random

from botocore.exceptions import ClientError

import harness
from harness import FALLBACK_ID, MODEL_ID, converse_ok
from notesqa import model

passages = [{"title": "Learning rate warmup", "text": harness.SAMPLE_NOTES[1][2]}]
question = "How many warmup steps does the learning rate use?"
cfg = model.ModelConfig(model_id=MODEL_ID, fallback_model_id=FALLBACK_ID)

request = model.build_request(MODEL_ID, question, passages, cfg)
print("the request:")
print(json.dumps({**request, "messages": [{"role": "user", "content": [{"text": "<notes and question>"}]}]}, indent=1))
print("the user text:")
print(request["messages"][0]["content"][0]["text"])

GOOD = converse_ok("The learning rate rises for the first 4000 steps (note 1).", 212, 18)
scenarios = [
    ("model answers at once", [GOOD]),
    ("throttled twice, then answers", ["ThrottlingException", "ThrottlingException", GOOD]),
    ("primary fails 3 times, fallback answers", ["ThrottlingException", "ModelTimeoutException",
                                                 "ServiceUnavailableException", GOOD]),
    ("every call fails", ["ThrottlingException"] * 3 + ["ServiceUnavailableException"]),
]
print()
for label, script in scenarios:
    clock = harness.FakeClock()
    client, stubber = harness.stubbed_bedrock(script, clock)
    result = model.answer(client, question, passages, cfg, sleep=clock.sleep, rng=random.Random(0), clock=clock.now)
    stubber.assert_no_pending_responses()               # every scripted response was used
    print(f"{label}:")
    print(f"   calls={result.attempts} errors={result.errors} waits={[round(s, 3) for s in clock.slept]}")
    print(f"   answered by {result.model_id}, degraded={result.degraded}, tokens={result.usage()}, "
          f"total {result.latency_ms} ms")
    print(f"   text: {result.text[:74]}")

print()
clock = harness.FakeClock()
client, stubber = harness.stubbed_bedrock(["ModelTimeoutException", GOOD])
scripted = client.converse


def hangs_20_seconds(**kwargs):         # the first call waits until its 20-second read timeout
    clock.tick(20.0)
    return scripted(**kwargs)


client.converse = hangs_20_seconds
result = model.answer(client, question, passages, cfg, sleep=clock.sleep, rng=random.Random(0), clock=clock.now)
print("first call hangs 20 s:", f"calls={result.attempts} errors={result.errors} degraded={result.degraded} "
      f"total {result.latency_ms} ms")
print(f"   a second attempt could wait {cfg.attempt_limit_s:.0f} s more; {cfg.budget_s:.0f} s budget: not started")

for seconds_left in (24.9, 1.2):
    client, stubber = harness.stubbed_bedrock([GOOD])
    result = model.answer(client, question, passages, cfg, time_left_ms=lambda: seconds_left * 1000)
    print(f"only {seconds_left} s left:", f"calls={result.attempts} errors={result.errors} degraded={result.degraded}")

client, stubber = harness.stubbed_bedrock(["ValidationException"])
try:
    model.answer(client, question, passages, cfg)
except ClientError as err:
    print("a non-retryable error is raised at once:", err.response["Error"]["Code"])

print("client settings    :", f"connect_timeout={client.meta.config.connect_timeout} "
      f"read_timeout={client.meta.config.read_timeout} retries={client.meta.config.retries}")
