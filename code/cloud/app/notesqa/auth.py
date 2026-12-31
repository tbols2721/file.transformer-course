"""auth.py -- what a JWT authorizer checks before your function is called.

A JSON Web Token is three base64url parts joined by dots: header.payload.signature.
API Gateway's JWT authorizer verifies the signature against the issuer's public
keys and then checks the claims. This module is a TEACHING MODEL of the claim
checks only. It does NOT verify signatures, so it must never be used to
authenticate anything; the token it builds for the lesson is not signed.

Importing this module has no side effects.
"""
from __future__ import annotations

import base64
import json


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def b64url_decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def unsigned_example_token(claims: dict, kid: str = "lesson-key-1") -> str:
    """A token-shaped string for the lesson. Its third part is NOT a signature."""
    header = {"alg": "RS256", "typ": "JWT", "kid": kid}
    return ".".join([b64url(json.dumps(header).encode()), b64url(json.dumps(claims).encode()),
                     b64url(b"not-a-real-signature")])


def decode_unverified(token: str) -> tuple[dict, dict]:
    """Split a token and decode its header and payload. Proves nothing about who made it."""
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("a JWT has exactly three dot-separated parts")
    return json.loads(b64url_decode(parts[0])), json.loads(b64url_decode(parts[1]))


def check_claims(claims: dict, *, issuer: str, audiences: list[str], now: int,
                 required_scopes: list[str] | None = None) -> tuple[bool, str]:
    """The claim checks, in the order the API Gateway documentation lists them."""
    if claims.get("iss") != issuer:
        return False, f"iss is {claims.get('iss')!r}, expected {issuer!r}"
    aud = claims.get("aud")
    if aud is not None:
        if not set(aud if isinstance(aud, list) else [aud]) & set(audiences):
            return False, f"aud {aud!r} is not one of {audiences}"
    elif claims.get("client_id") not in audiences:        # client_id is used only when aud is absent
        return False, f"no aud, and client_id {claims.get('client_id')!r} is not one of {audiences}"
    if "exp" not in claims or now >= claims["exp"]:
        return False, "exp: the token has expired (or has no exp)"
    if "nbf" in claims and now < claims["nbf"]:
        return False, "nbf: the token is not valid yet"
    if "iat" in claims and now < claims["iat"]:
        return False, "iat: the token claims to be issued in the future"
    if required_scopes:
        granted = (claims.get("scope") or claims.get("scp") or "")
        granted = granted.split() if isinstance(granted, str) else list(granted)
        if not set(granted) & set(required_scopes):
            return False, f"scope: none of {required_scopes} in {granted}"
    return True, "all claim checks pass"
