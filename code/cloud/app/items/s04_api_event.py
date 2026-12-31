"""Section 3: the HTTP API event (payload format 2.0), field by field, and the error shapes."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # code/cloud/app, where the package lives
from notesqa import httpapi

event = httpapi.make_event("POST", "/ask", {"question": "How many warmup steps?"},
                           headers={"Authorization": "Bearer <token>", "Idempotency-Key": "k-001"},
                           claims={"sub": "user-ada", "iss": "https://issuer.example", "aud": "example-app-client-id"})
print(json.dumps(event, indent=1))

req = httpapi.parse_event(event)
print()
print("method      :", req.method)
print("route key   :", req.route_key)
print("header names:", sorted(req.headers))
print("body        :", req.body)
print("user_id     :", req.user_id, "(from requestContext.authorizer.jwt.claims.sub)")
print("request_id  :", req.request_id)

print()
print("what a bad request becomes:")
cases = [
    ("body is not JSON", httpapi.make_event("POST", "/ask", "question=hello"), "question"),
    ("body is a JSON list", httpapi.make_event("POST", "/ask", "[1, 2]"), "question"),
    ("field missing", httpapi.make_event("POST", "/ask", {"q": "hello"}), "question"),
    ("field too long", httpapi.make_event("POST", "/ask", {"question": "x" * 1001}), "question"),
    ("no body at all", httpapi.make_event("POST", "/ask"), "question"),
    ("base64 body, valid", httpapi.make_event("POST", "/ask", {"question": "hello"}, base64_body=True), "question"),
    ("format 1.0 event", {"version": "1.0", "httpMethod": "POST"}, "question"),
]
for label, bad_event, field in cases:
    try:
        parsed = httpapi.parse_event(bad_event)
        value = httpapi.require_text(parsed.body, field, httpapi.MAX_QUESTION_CHARS)
        print(f"  {label:<22} -> accepted: {value!r}")
    except httpapi.ApiError as err:
        out = httpapi.error_response(err, "req-0001")
        print(f"  {label:<22} -> {out['statusCode']} {out['body']}")

print()
print("a success response:", httpapi.response(201, {"note_id": "be77a80277"}, request_id="req-0001"))
