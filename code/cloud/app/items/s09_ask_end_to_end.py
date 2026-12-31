"""Section 5: POST /ask from the HTTP event to the response, with the table in moto and the model stubbed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # code/cloud/app, where the package lives
import offline

offline.make_safe()     # dummy keys, empty config files, no metadata lookup: BEFORE boto3 is imported

import json

import harness
from harness import converse_ok

QUESTION = {"question": "How many warmup steps does the learning rate use?"}
script = [converse_ok("The learning rate rises for the first 4000 steps (note 1).", 212, 18),
          converse_ok("Your note says the warmup is 500 steps (note 1).", 198, 16)]

with harness.world(script) as w:
    first = w.call("POST", "/ask", QUESTION, headers={"Idempotency-Key": "k-001"}, request_id="req-0001")
    print("1.", first["statusCode"], json.dumps(w.body(first), indent=1))

    again = w.call("POST", "/ask", QUESTION, headers={"Idempotency-Key": "k-001"}, request_id="req-0002")
    print("2. same key again:", again["statusCode"], "replay header:", again["headers"].get("x-idempotent-replay"),
          "| same body:", again["body"] == first["body"])

    other = w.call("POST", "/ask", QUESTION, user=harness.OTHER_USER, request_id="req-0003")
    print("3. another user  :", other["statusCode"], [s["title"] for s in w.body(other)["sources"]])
    w.stubber.assert_no_pending_responses()
    print("   model calls so far: 2 (the replay in step 2 did not call the model)")

    nobody = w.call("POST", "/ask", QUESTION, user=None, request_id="req-0004")
    print("4. no identity   :", nobody["statusCode"], nobody["body"])

    missing = w.call("GET", "/nothing", request_id="req-0005")
    print("5. unknown route :", missing["statusCode"], missing["body"])

    broken = w.call("POST", "/ask", QUESTION, request_id="req-0006")        # the stub has no answer left
    print("6. internal fault:", broken["statusCode"], broken["body"])
    print("   what the log says:", json.loads(w.deps.lines[-1])["error_code"])
