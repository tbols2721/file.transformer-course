# Entrypoint shim: compile exact loader bytes; never import its pyc cache.
if "__checked_source_loader__" not in globals():
    import hashlib as _hashlib
    from pathlib import Path as _Path
    import sys as _sys
    from types import ModuleType as _ModuleType
    _loader_path = _Path(__file__).resolve().with_name("source_loader.py")
    _loader_bytes = _loader_path.read_bytes()
    _loader = _ModuleType("_finite_regression_checked_loader")
    _loader.__file__ = str(_loader_path)
    _loader.__checked_source_bytes__ = _loader_bytes
    _loader.__checked_source_sha256__ = _hashlib.sha256(_loader_bytes).hexdigest()
    _sys.modules[_loader.__name__] = _loader
    exec(compile(_loader_bytes, str(_loader_path), "exec", dont_inherit=True), _loader.__dict__)
    if _loader_path.read_bytes() != _loader_bytes:
        raise ValueError("checked loader source changed during bootstrap execution")
    _checked_modules = _loader.bootstrap(__file__)
else:
    """Explicit stable scientific inventory, separate from teaching provenance."""
    from pathlib import Path
    from data import digest


    SCIENTIFIC = ("data.py", "risk.py", "models.py", "inventory.py", "workflow.py", "runner.py", "preflight.py", "experiment.py", "verify.py", "test_project.py", "source_loader.py", "PROTOCOL.md")


    def source_hashes():
        import models
        here = Path(__file__).resolve().parent
        result = {name: digest((here/name).read_bytes()) for name in SCIENTIFIC}
        result["accepted_qr/qr.py"] = digest(models.QR_PATH.read_bytes())
        return result


    def teaching_hashes():
        base = Path(__file__).resolve().parents[2]
        names = ("lessons/ml01_supervised_tasks_risk_and_splits.md", "lessons/ml02_linear_regression_with_qr.md", "labs/ml01-02.js", "tests/test_ml01_02.cjs", "preview.html", "preview-sources.js", "AUTHOR_HANDOFF.md")
        return {name: digest((base/name).read_bytes()) for name in names if (base/name).is_file()}
