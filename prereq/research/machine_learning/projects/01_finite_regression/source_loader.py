"""Execute the snapshotted local scientific source bytes, bypassing pyc imports.

Installed standard library/NumPy are recorded runtime dependencies, not covered
by this local-source execution claim. Public checks are workflow guards, not a
security boundary against deliberately modifying interpreter state.
"""
import hashlib
from pathlib import Path
import sys
from types import ModuleType

ORDER = ("data", "risk", "models", "inventory", "workflow", "runner", "preflight", "experiment", "verify", "test_project")
SCIENTIFIC = tuple(name+".py" for name in ORDER) + ("source_loader.py", "PROTOCOL.md")
EXECUTED = {}
SNAPSHOT = {}
MODULES = {}
QR = None


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def checked_current():
    for key, (path, raw) in SNAPSHOT.items():
        if path.read_bytes() != raw:
            raise ValueError("local scientific source drift: "+key)
    return {key: sha256(raw) for key, (_, raw) in SNAPSHOT.items()}


def execute(name, key):
    path, raw = SNAPSHOT[key]
    module = ModuleType(name)
    module.__file__ = str(path)
    module.__checked_source_sha256__ = sha256(raw)
    module.__checked_source_bytes__ = raw
    module.__checked_source_loader__ = sys.modules[__name__]
    module.__package__ = ""
    sys.modules[name] = module
    # The exact raw object represented by the recorded hash reaches compile.
    code = compile(raw, str(path), "exec", dont_inherit=True)
    exec(code, module.__dict__)
    EXECUTED[key] = sha256(raw)
    MODULES[name] = module
    checked_current()
    return module


def bootstrap(entry_path):
    global SNAPSHOT, QR
    here = Path(entry_path).resolve().parent
    root = next(p for p in here.parents if (p/"WORKSPACE_SCOPE.md").is_file())
    paths = {name: here/name for name in SCIENTIFIC}
    paths["accepted_qr/qr.py"] = root/"projects/06_numerical_qr/qr.py"
    # Capture ALL reviewed local dependency bytes before executing ANY backend.
    SNAPSHOT = {key: (path, path.read_bytes()) for key, path in paths.items()}
    loader_bytes = globals().get("__checked_source_bytes__")
    if type(loader_bytes) is not bytes or loader_bytes != SNAPSHOT["source_loader.py"][1]:
        raise ValueError("bootstrap loader was not executed from the snapshotted checked bytes")
    EXECUTED.clear();MODULES.clear()
    EXECUTED["source_loader.py"] = sha256(loader_bytes)
    checked_current()
    # Evict pre-existing modules, including ones from another checkout or
    # arbitrary caller state. A current disk hash cannot bless their objects.
    for name in ORDER:
        sys.modules.pop(name, None)
    sys.modules.pop("accepted_finite_regression_qr", None)
    try:
        QR = execute("accepted_finite_regression_qr", "accepted_qr/qr.py")
        for name in ORDER:
            execute(name, name+".py")
        if MODULES["inventory"].SCIENTIFIC != SCIENTIFIC:
            raise ValueError("scientific inventory and source-loader closure differ")
        checked_current()
        return MODULES
    except Exception:
        # A failed closure must not leave partially initialized modules that a
        # later ordinary import could mistake for accepted initialized state.
        for name in (*ORDER, "accepted_finite_regression_qr"):
            sys.modules.pop(name, None)
        MODULES.clear();EXECUTED.clear();QR = None
        raise


def executed_snapshot():
    checked_current()
    expected = {key: sha256(raw) for key, (_, raw) in SNAPSHOT.items() if key.endswith(".py")}
    if EXECUTED != expected:
        raise ValueError("executed local source namespace is incomplete")
    for name, module in MODULES.items():
        if sys.modules.get(name) is not module or module.__checked_source_sha256__ != EXECUTED[Path(module.__file__).name if name != "accepted_finite_regression_qr" else "accepted_qr/qr.py"]:
            raise ValueError("checked local backend module was replaced: "+name)
    return dict(EXECUTED)
