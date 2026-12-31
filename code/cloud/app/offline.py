"""offline.py -- make every run in this lesson local, and prove it.

``make_safe()`` must be called BEFORE ``import boto3``. It reuses the enterprise
lesson's ``install_dummy_aws_env`` (dummy keys, a fixed Region, no instance
metadata lookup, AWS config and credentials files pointed at empty temporary
files), so ``~/.aws`` is never opened.

``SocketGuard`` replaces Python's network entry points with functions that
count the attempt and raise. The lesson's items run under it in the tests, and
the notebook runs under it from its second cell.

Importing this module changes nothing; only calling the functions does.
"""
from __future__ import annotations

import socket
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENTERPRISE = HERE.parent / "enterprise"


def make_safe() -> dict[str, str]:
    """Set the dummy AWS environment and return what was set."""
    if "boto3" in sys.modules:
        raise RuntimeError("call offline.make_safe() before boto3 is imported")
    if str(ENTERPRISE) not in sys.path:
        sys.path.insert(0, str(ENTERPRISE))
    from ent_env import install_dummy_aws_env
    return install_dummy_aws_env()


class SocketGuard:
    """Count and refuse every attempt to open a network connection."""

    NAMES = (("socket", "connect"), ("socket", "connect_ex"))

    def __init__(self):
        self.attempts: list[str] = []
        self._saved: dict = {}

    def _refuse(self, label):
        def refuse(*args, **kwargs):
            self.attempts.append(f"{label}{args[-1:]!r}")
            raise OSError("network disabled by the lesson's socket guard")
        return refuse

    def install(self) -> "SocketGuard":
        self._saved = {
            "connect": socket.socket.connect,
            "connect_ex": socket.socket.connect_ex,
            "create_connection": socket.create_connection,
            "getaddrinfo": socket.getaddrinfo,
        }
        socket.socket.connect = self._refuse("connect")
        socket.socket.connect_ex = self._refuse("connect_ex")
        socket.create_connection = self._refuse("create_connection")
        socket.getaddrinfo = self._refuse("getaddrinfo")
        return self

    def remove(self) -> None:
        if self._saved:
            socket.socket.connect = self._saved["connect"]
            socket.socket.connect_ex = self._saved["connect_ex"]
            socket.create_connection = self._saved["create_connection"]
            socket.getaddrinfo = self._saved["getaddrinfo"]
            self._saved = {}
