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
    if __name__ == "__main__":
        raise SystemExit(_checked_modules["experiment"].main())
else:
    """Principal entry point; exact independent receipt and authorization required."""
    import argparse
    import json
    from pathlib import Path
    import sys
    import runner


    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--principal", action="store_true")
        parser.add_argument("--approval", type=Path)
        parser.add_argument("--output", type=Path)
        parser.add_argument("--check", type=Path)
        args = parser.parse_args()
        try:
            if args.check and not (args.principal or args.approval or args.output):
                runner.verify_record(json.loads(args.check.read_text()))
                print("PASS: full stored record replay; no streams generated")
                return 0
            if not args.principal or not args.approval or not args.output or args.check:
                raise ValueError("principal execution is not authorized without exact independent approval and explicit output")
            runner.run_principal(json.loads(args.approval.read_text()), args.output)
            return 0
        except (ValueError, OSError, KeyError, TypeError, json.JSONDecodeError) as error:
            print("BLOCKED/FAILED: "+str(error), file=sys.stderr)
            return 2


    if __name__ == "__main__":
        raise SystemExit(main())
