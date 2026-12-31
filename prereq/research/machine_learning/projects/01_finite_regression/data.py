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
    """Immutable support-valid records; principal generation is guarded by the runner."""
    from dataclasses import dataclass
    import hashlib
    import json
    import math


    def number(value, name):
        if type(value) not in (int, float):
            raise ValueError(f"{name} must be a finite real number, not a coerced value")
        try:
            result = float(value)
        except (OverflowError, ValueError) as error:
            raise ValueError(f"{name} exceeds the finite number contract") from error
        if not math.isfinite(result):
            raise ValueError(f"{name} must be finite")
        return result


    def canonical(value):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


    def digest(blob):
        return hashlib.sha256(blob).hexdigest()


    @dataclass(frozen=True)
    class Row:
        identifier: str
        x: float
        y: float

        def __post_init__(self):
            if type(self.identifier) is not str or not self.identifier:
                raise ValueError("row identifier must be a nonempty string")
            x, y = number(self.x, "x"), number(self.y, "y")
            if x not in (0.0, 1.0, 2.0) or y not in (1.0 + x - 1.0, 1.0 + x + 1.0):
                raise ValueError("role rows must belong to the exact six-point support")
            object.__setattr__(self, "x", x)
            object.__setattr__(self, "y", y)


    @dataclass(frozen=True)
    class Dataset:
        role: str
        rows: tuple
        purpose: str = "development_control"

        def __post_init__(self):
            if self.role not in ("train", "validation", "test") or type(self.role) is not str:
                raise ValueError("role must be train, validation or test")
            if self.purpose not in ("development_control", "principal_study"):
                raise ValueError("dataset purpose must explicitly identify development controls or principal study")
            if type(self.rows) not in (tuple, list) or not self.rows:
                raise ValueError("dataset needs a nonempty owned row collection")
            rows = tuple(self.rows)
            if any(type(row) is not Row or not row.identifier.startswith(self.role + ":") for row in rows):
                raise ValueError("rows must be validated Row values with role-prefixed identities")
            if len({row.identifier for row in rows}) != len(rows):
                raise ValueError("row identities must be unique within a dataset")
            object.__setattr__(self, "rows", rows)

        def record(self):
            return {"role": self.role, "purpose": self.purpose,
                    "rows": [{"identifier": r.identifier, "x": r.x, "y": r.y} for r in self.rows]}

        @property
        def fingerprint(self):
            return digest(canonical(self.record()))


    def dataset(role, pairs):
        """Create only small explicitly supplied control rows; never draws random data."""
        if type(pairs) not in (list, tuple) or not pairs:
            raise ValueError("supply nonempty explicit control pairs")
        rows = []
        for i, pair in enumerate(pairs):
            if type(pair) not in (list, tuple) or len(pair) != 2:
                raise ValueError("control row must be [x,y]")
            rows.append(Row(f"{role}:control-{i}", pair[0], pair[1]))
        return Dataset(role, rows)


    def require_role(value, role):
        if type(value) is not Dataset or value.role != role:
            raise ValueError(f"this operation requires a validated {role}-role dataset")
        return value


    def disjoint(*datasets):
        seen = set()
        for value in datasets:
            if type(value) is not Dataset:
                raise ValueError("disjointness requires validated datasets")
            current = {r.identifier for r in value.rows}
            if seen & current:
                raise ValueError("dataset row identities overlap")
            seen |= current


    def from_record(record):
        if type(record) is not dict or set(record) != {"role", "purpose", "rows"} or type(record["rows"]) is not list:
            raise ValueError("invalid dataset record schema")
        rows = []
        for row in record["rows"]:
            if type(row) is not dict or set(row) != {"identifier", "x", "y"}:
                raise ValueError("invalid row record schema")
            rows.append(Row(**row))
        return Dataset(record["role"], rows, record["purpose"])
