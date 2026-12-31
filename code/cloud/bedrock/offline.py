"""offline.py -- make every Bedrock call in this lesson local, and be able to prove it.

Three tools:

* ``install_dummy_aws_env()`` (re-exported from the enterprise lesson's ``ent_env.py``)
  sets fake credentials, a fixed Region, no instance-metadata lookup, and empty
  temporary config and credentials files. Call it BEFORE ``import boto3``.
* ``offline_client(service)`` builds a boto3 client that needs no file under your
  home folder: its API description comes only from the copy shipped inside
  botocore, so the optional folder ``~/.aws/models`` is not looked at either.
* ``SocketGuard`` and ``HomeAwsGuard`` are context managers that record (and, for
  sockets, refuse) every attempt to open a network connection or to touch a path
  under ``~/.aws``. The tests run whole programs inside both and assert that the
  two lists stay empty.

Importing this module changes nothing; only calling the functions does.
"""
from __future__ import annotations

import builtins
import io
import os
import socket
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENTERPRISE = HERE.parent / "enterprise"
if str(ENTERPRISE) not in sys.path:          # a path entry, not a side effect on AWS state
    sys.path.append(str(ENTERPRISE))

from ent_env import DUMMY_ENV, install_dummy_aws_env  # noqa: E402,F401  (re-exported)

REGION = "us-east-1"


def offline_client(service: str, region: str = REGION):
    """A boto3 client with dummy credentials whose service model comes from botocore itself.

    botocore normally searches two folders for API descriptions: ``~/.aws/models``
    and its own ``data`` folder. This function gives the session a loader that
    knows only the second, so nothing under ``~/.aws`` is opened or listed.
    SDK retries are off (one attempt): this lesson's code does its own retries.
    A call that no ``Stubber`` answers is refused before the SDK opens a connection.
    """
    if os.environ.get("AWS_ACCESS_KEY_ID") != DUMMY_ENV["AWS_ACCESS_KEY_ID"]:
        raise RuntimeError("call install_dummy_aws_env() before offline_client()")
    import boto3
    import botocore.loaders
    import botocore.session
    from botocore.config import Config

    core = botocore.session.Session()
    core.register_component("data_loader", botocore.loaders.Loader(
        extra_search_paths=[botocore.loaders.Loader.BUILTIN_DATA_PATH],
        include_default_search_paths=False))
    session = boto3.Session(botocore_session=core, region_name=region)
    client = session.client(service, region_name=region,
                            config=Config(retries={"total_max_attempts": 1}))
    # Last line of defence. A Stubber answers a call before the SDK reaches its
    # HTTP layer, so this handler runs only for a call that no stub answered --
    # and it refuses that call before any connection is opened.
    client.meta.events.register("before-send", _refuse_unstubbed_send)
    return client


def _refuse_unstubbed_send(request, **kwargs):
    raise NetworkAttempt(f"refused: no stub answered this call, and an offline client never sends "
                         f"({request.method} {request.url})")


class NetworkAttempt(OSError):
    """Raised by SocketGuard instead of opening a connection."""


class SocketGuard:
    """Refuse and record every attempt to resolve a name or open a connection.

    >>> with SocketGuard() as guard:
    ...     pass
    >>> guard.attempts
    []
    """

    def __init__(self):
        self.attempts: list[str] = []
        self._saved: dict[str, object] = {}

    def _refuse_connect(self, sock, address, *args, **kwargs):
        self.attempts.append(f"connect {address!r}"[:80])
        raise NetworkAttempt("network disabled by SocketGuard")

    def _refuse_lookup(self, host=None, *args, **kwargs):
        self.attempts.append(f"lookup {host!r}"[:80])
        raise NetworkAttempt("network disabled by SocketGuard")

    def __enter__(self) -> "SocketGuard":
        self._saved = {"connect": socket.socket.connect, "connect_ex": socket.socket.connect_ex,
                       "create_connection": socket.create_connection, "getaddrinfo": socket.getaddrinfo}
        guard = self
        socket.socket.connect = lambda sock, address, *a, **k: guard._refuse_connect(sock, address)
        socket.socket.connect_ex = lambda sock, address, *a, **k: guard._refuse_connect(sock, address)
        socket.create_connection = self._refuse_lookup
        socket.getaddrinfo = self._refuse_lookup
        return self

    def __exit__(self, *exc) -> None:
        socket.socket.connect = self._saved["connect"]
        socket.socket.connect_ex = self._saved["connect_ex"]
        socket.create_connection = self._saved["create_connection"]
        socket.getaddrinfo = self._saved["getaddrinfo"]


class HomeAwsGuard:
    """Record every open, stat or directory listing of a path under ``~/.aws``.

    It records and then lets the call go ahead, so a touch shows up as a test
    failure with the exact path instead of as a confusing error somewhere else.
    """

    def __init__(self, home_aws: Path | None = None):
        self.root = os.path.realpath(home_aws or os.path.join(os.path.expanduser("~"), ".aws"))
        self.touched: list[str] = []
        self._saved: list[tuple[object, str, object]] = []

    def _note(self, kind: str, path) -> None:
        try:
            text = os.fspath(path)
        except TypeError:
            return                                   # a file descriptor, not a path
        if isinstance(text, bytes):
            text = os.fsdecode(text)
        full = os.path.abspath(text)
        if full == self.root or full.startswith(self.root + os.sep):
            self.touched.append(f"{kind} {full}")

    def _wrap(self, owner, name: str, kind: str) -> None:
        original = getattr(owner, name)
        guard = self

        def wrapper(path=".", *args, **kwargs):
            guard._note(kind, path)
            return original(path, *args, **kwargs)

        self._saved.append((owner, name, original))
        setattr(owner, name, wrapper)

    def __enter__(self) -> "HomeAwsGuard":
        self._wrap(builtins, "open", "open")
        self._wrap(io, "open", "open")
        self._wrap(os, "open", "open")
        self._wrap(os, "stat", "stat")
        self._wrap(os, "lstat", "stat")
        self._wrap(os, "listdir", "list")
        self._wrap(os, "scandir", "list")
        return self

    def __exit__(self, *exc) -> None:
        for owner, name, original in reversed(self._saved):
            setattr(owner, name, original)
        self._saved.clear()
