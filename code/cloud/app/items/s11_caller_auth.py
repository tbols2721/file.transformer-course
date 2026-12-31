"""Section 6: what a JWT authorizer checks. A teaching model of the claim checks; no signature is verified."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # code/cloud/app, where the package lives
from notesqa import auth

ISSUER = "https://cognito-idp.us-east-1.amazonaws.com/us-east-1_EXAMPLE"
AUDIENCE = "example-app-client-id"
NOW = 1796724000                                   # 2026-12-08T10:00:00Z, in seconds since 1970

good = {"iss": ISSUER, "aud": AUDIENCE, "sub": "user-ada", "iat": NOW - 60, "nbf": NOW - 60,
        "exp": NOW + 3540, "scope": "notes/read notes/ask"}
token = auth.unsigned_example_token(good)
parts = token.split(".")
print("token parts:", [len(p) for p in parts], "characters")
print("part 1     :", parts[0])
header, payload = auth.decode_unverified(token)
print("header     :", header)
print("payload    :", payload)

cases = [
    ("a good token", good, None),
    ("expired one second ago", {**good, "exp": NOW - 1}, None),
    ("made for another app", {**good, "aud": "some-other-client"}, None),
    ("from another issuer", {**good, "iss": "https://evil.example"}, None),
    ("not valid yet", {**good, "nbf": NOW + 30}, None),
    ("no aud, client_id matches", {k: v for k, v in good.items() if k != "aud"} | {"client_id": AUDIENCE}, None),
    ("route needs notes/admin", good, ["notes/admin"]),
    ("route needs notes/ask", good, ["notes/ask"]),
]
print()
for label, claims, scopes in cases:
    ok, reason = auth.check_claims(claims, issuer=ISSUER, audiences=[AUDIENCE], now=NOW, required_scopes=scopes)
    print(f"{label:<28}{'pass' if ok else 'REFUSE':<8}{reason}")

forged = auth.unsigned_example_token({**good, "sub": "user-bo"})
print()
print("a forged token passes the claim checks too:",
      auth.check_claims(auth.decode_unverified(forged)[1], issuer=ISSUER, audiences=[AUDIENCE], now=NOW)[0])
print("so the signature check, which only the authorizer does here, is what makes the claims trustworthy")
