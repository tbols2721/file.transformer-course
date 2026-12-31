"""Section 2: a Lambda handler is a plain Python function. No AWS, no mock."""
import json

INIT_COUNT = 0


def expensive_setup():
    """Stands for the slow work done once: create clients, read configuration, load data."""
    global INIT_COUNT
    INIT_COUNT += 1
    return {"warmup": "The learning rate rises for the first 4000 steps."}


NOTES = expensive_setup()          # module level: runs once per execution environment (the cold start)


def handler(event, context):
    """Lambda calls this once per event. It must return something json.dumps can serialise."""
    if context.get_remaining_time_in_millis() < 500:
        return {"ok": False, "reason": "not enough time left to start"}
    topic = event.get("topic", "")
    return {"ok": topic in NOTES, "answer": NOTES.get(topic, "no note on that topic"),
            "request_id": context.aws_request_id, "init_count": INIT_COUNT}


class FakeContext:
    """Three of the attributes the real context object has, with made-up values."""
    function_name = "notesqa-dev-api"
    memory_limit_in_mb = 512

    def __init__(self, request_id, remaining_ms=29_000):
        self.aws_request_id = request_id
        self._remaining_ms = remaining_ms

    def get_remaining_time_in_millis(self):
        return self._remaining_ms


for n, topic in enumerate(["warmup", "dropout", "warmup"], start=1):
    result = handler({"topic": topic}, FakeContext(f"local-{n:04d}"))
    print(json.dumps(result))

print("setup ran", INIT_COUNT, "time for 3 invocations")
print("almost out of time ->", handler({"topic": "warmup"}, FakeContext("local-0004", remaining_ms=120)))

try:
    json.dumps({"topics": {"warmup", "dropout"}})       # a set is not JSON: Lambda would fail the same way
except TypeError as err:
    print("TypeError:", err)
