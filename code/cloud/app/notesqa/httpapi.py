"""httpapi.py -- the API Gateway HTTP API event (payload format 2.0), taken apart.

API Gateway turns one HTTP request into one Python dictionary and calls the
Lambda function with it. This module reads that dictionary, checks the request,
and builds the dictionary that API Gateway turns back into an HTTP response.

Nothing here talks to AWS. Importing this module has no side effects.
"""
from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field

MAX_BODY_BYTES = 64 * 1024          # our own limit, far below API Gateway's
MAX_QUESTION_CHARS = 1000
MAX_NOTE_CHARS = 8000
MAX_TITLE_CHARS = 120


class ApiError(Exception):
    """A problem the caller can fix. It becomes a 4xx response."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


@dataclass
class Request:
    method: str
    path: str
    route_key: str
    headers: dict
    query: dict
    path_parameters: dict
    body: dict | None
    user_id: str | None
    request_id: str
    source_ip: str
    raw: dict = field(repr=False, default_factory=dict)


def make_event(method: str, path: str, body: dict | str | None = None, *, headers: dict | None = None,
               claims: dict | None = None, route_key: str | None = None, path_parameters: dict | None = None,
               request_id: str = "req-0001", base64_body: bool = False) -> dict:
    """Build an event with the field names API Gateway documents for format 2.0.

    The values are invented for the lesson; the names and nesting are the documented ones.
    """
    raw_body = body if isinstance(body, str) or body is None else json.dumps(body)
    if base64_body and raw_body is not None:
        raw_body = base64.b64encode(raw_body.encode()).decode()
    lowered = {k.lower(): v for k, v in (headers or {}).items()}
    lowered.setdefault("content-type", "application/json")
    event = {
        "version": "2.0",
        "routeKey": route_key or f"{method} {path}",
        "rawPath": path,
        "rawQueryString": "",
        "headers": lowered,
        "requestContext": {
            "accountId": "123456789012",
            "apiId": "a1b2c3d4e5",
            "domainName": "a1b2c3d4e5.execute-api.us-east-1.amazonaws.com",
            "domainPrefix": "a1b2c3d4e5",
            "http": {"method": method, "path": path, "protocol": "HTTP/1.1",
                     "sourceIp": "203.0.113.7", "userAgent": "lesson-client/1.0"},
            "requestId": request_id,
            "routeKey": route_key or f"{method} {path}",
            "stage": "$default",
            "time": "08/Dec/2026:10:00:00 +0000",
            "timeEpoch": 1796724000000,
        },
        "isBase64Encoded": base64_body,
    }
    if raw_body is not None:
        event["body"] = raw_body
    if path_parameters:
        event["pathParameters"] = path_parameters
    if claims is not None:
        event["requestContext"]["authorizer"] = {"jwt": {"claims": claims, "scopes": []}}
    return event


def parse_event(event: dict) -> Request:
    """Read a format-2.0 event. Raise ApiError(400, ...) if it is not usable."""
    if event.get("version") != "2.0":
        raise ApiError(400, "unsupported_event", "expected an API Gateway payload format 2.0 event")
    context = event.get("requestContext", {})
    http = context.get("http", {})
    body = None
    raw = event.get("body")
    if raw is not None:
        if event.get("isBase64Encoded"):
            try:
                raw = base64.b64decode(raw, validate=True).decode("utf-8")
            except (ValueError, UnicodeDecodeError):
                raise ApiError(400, "bad_encoding", "body is not valid base64 UTF-8") from None
        if len(raw.encode("utf-8")) > MAX_BODY_BYTES:
            raise ApiError(413, "body_too_large", f"body is larger than {MAX_BODY_BYTES} bytes")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            raise ApiError(400, "bad_json", "body must be JSON") from None
        if not isinstance(body, dict):
            raise ApiError(400, "bad_json", "body must be a JSON object")
    claims = context.get("authorizer", {}).get("jwt", {}).get("claims", {})
    return Request(
        method=http.get("method", ""), path=http.get("path", event.get("rawPath", "")),
        route_key=event.get("routeKey", ""), headers={k.lower(): v for k, v in (event.get("headers") or {}).items()},
        query=event.get("queryStringParameters") or {}, path_parameters=event.get("pathParameters") or {},
        body=body, user_id=claims.get("sub"), request_id=context.get("requestId", ""),
        source_ip=http.get("sourceIp", ""), raw=event)


def require_text(body: dict | None, name: str, max_chars: int) -> str:
    """Return body[name] as a stripped, non-empty string of at most max_chars characters."""
    if body is None:
        raise ApiError(400, "missing_body", "a JSON body is required")
    value = body.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ApiError(400, "invalid_field", f"'{name}' must be a non-empty string")
    if len(value) > max_chars:
        raise ApiError(400, "invalid_field", f"'{name}' is longer than {max_chars} characters")
    return value.strip()


def response(status: int, body: dict, *, request_id: str = "", headers: dict | None = None) -> dict:
    """The dictionary API Gateway turns into an HTTP response (format 2.0)."""
    out_headers = {"content-type": "application/json"}
    if request_id:
        out_headers["x-request-id"] = request_id
    out_headers.update(headers or {})
    return {"statusCode": status, "headers": out_headers, "body": json.dumps(body, sort_keys=True)}


def error_response(err: ApiError, request_id: str = "") -> dict:
    """One error shape for every failure: a code for programs, a message for people."""
    return response(err.status, {"error": {"code": err.code, "message": err.message},
                                 "request_id": request_id}, request_id=request_id)
