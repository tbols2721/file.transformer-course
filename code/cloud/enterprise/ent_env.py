"""ent_env.py -- make every boto3 call in this lesson local and harmless.

Call ``install_dummy_aws_env()`` BEFORE ``import boto3``. It sets fake
credentials, a fixed region, turns off the EC2 instance-metadata lookup and
points the AWS config and credentials files at empty temporary files, so
nothing on this machine (for example ``~/.aws``) is ever read.

``block_network()`` additionally makes any attempt to open a non-local socket
raise, which the tests use to prove that no code path reaches AWS.

Importing this module changes nothing; only calling the functions does.
"""
from __future__ import annotations

import os
import socket
import tempfile
from pathlib import Path

DUMMY_ENV = {
    "AWS_ACCESS_KEY_ID": "testing",
    "AWS_SECRET_ACCESS_KEY": "testing",
    "AWS_SESSION_TOKEN": "testing",
    "AWS_DEFAULT_REGION": "us-east-1",
    "AWS_REGION": "us-east-1",
    "AWS_EC2_METADATA_DISABLED": "true",
}


def install_dummy_aws_env() -> dict[str, str]:
    """Set fake AWS settings in os.environ and return what was set."""
    empty_dir = Path(tempfile.mkdtemp(prefix="ent_aws_"))
    config = empty_dir / "config"
    creds = empty_dir / "credentials"
    config.write_text("")
    creds.write_text("")
    values = dict(DUMMY_ENV)
    values["AWS_CONFIG_FILE"] = str(config)
    values["AWS_SHARED_CREDENTIALS_FILE"] = str(creds)
    os.environ.pop("AWS_PROFILE", None)
    os.environ.update(values)
    return values


class NetworkBlocked(RuntimeError):
    """Raised when code tries to open a connection to a non-local address."""


_LOCAL = ("127.0.0.1", "::1", "localhost")


def block_network(monkeypatch) -> None:
    """Pytest helper: refuse every outbound connection except to localhost."""
    real_connect = socket.socket.connect

    def guarded_connect(self, address):  # pragma: no cover - only hit on a bug
        host = address[0] if isinstance(address, tuple) else address
        if host not in _LOCAL:
            raise NetworkBlocked(f"test tried to reach {address!r}")
        return real_connect(self, address)

    def guarded_create_connection(address, *args, **kwargs):  # pragma: no cover
        raise NetworkBlocked(f"test tried to reach {address!r}")

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "create_connection", guarded_create_connection)
