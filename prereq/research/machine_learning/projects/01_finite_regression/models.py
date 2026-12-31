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
    """Owned float64 adapter to accepted project06 QR; no principal data creation."""
    from dataclasses import dataclass, asdict
    import math
    from pathlib import Path
    import numpy as np
    from data import number, digest, require_role
    from risk import bounded_loss


    ROOT = next(p for p in Path(__file__).resolve().parents if (p / "WORKSPACE_SCOPE.md").is_file())
    QR_PATH = ROOT / "projects/06_numerical_qr/qr.py"
    QR = __checked_source_loader__.QR
    QR_LOADED_SHA256 = QR.__checked_source_sha256__


    def solve_design(a, targets, rank_rtol=None):
        """Low-level raw-array HAND audit; does not create population-role records."""
        return QR.least_squares(a, targets, rank_rtol=rank_rtol)


    @dataclass(frozen=True)
    class FittedModel:
        kind: str
        coefficients: tuple
        training_fingerprint: str
        rank_rtol: float | None
        qr_sha256: str
        purpose: str = "development_control"

        def __post_init__(self):
            if self.kind not in ("constant", "affine") or self.purpose not in ("development_control", "principal_study"):
                raise ValueError("invalid model kind/purpose")
            length = 1 if self.kind == "constant" else 2
            if type(self.coefficients) not in (tuple, list) or len(self.coefficients) != length:
                raise ValueError("model has wrong coefficient layout")
            values = tuple(number(v, "coefficient") for v in self.coefficients)
            object.__setattr__(self, "coefficients", values)
            for field in (self.training_fingerprint, self.qr_sha256):
                if type(field) is not str or len(field) != 64 or any(c not in "0123456789abcdef" for c in field):
                    raise ValueError("model fingerprint/hash has wrong representation")
            if self.kind == "constant" and self.rank_rtol is not None:
                raise ValueError("constant model has no QR rank policy")
            if self.kind == "affine" and not 0 <= number(self.rank_rtol, "rank_rtol") < 1:
                raise ValueError("rank_rtol must lie in [0,1)")

        def record(self):
            result = asdict(self); result["coefficients"] = list(self.coefficients)
            return result


    def fit_constant(train):
        train = require_role(train, "train")
        fingerprint, qr_hash = train.fingerprint, digest(QR_PATH.read_bytes())
        constant = number(math.fsum(r.y for r in train.rows) / len(train.rows), "constant mean")
        return FittedModel("constant", (constant,), fingerprint, None, qr_hash, train.purpose)


    def fit_affine(train):
        train = require_role(train, "train")
        fingerprint, qr_hash = train.fingerprint, digest(QR_PATH.read_bytes())
        targets = np.array([r.y for r in train.rows], dtype=np.float64)
        design = np.array([[1.0, r.x] for r in train.rows], dtype=np.float64)
        rank_rtol = max(design.shape) * float(np.finfo(np.float64).eps)
        coefficients = solve_design(design, targets)
        return FittedModel("affine", tuple(float(x) for x in coefficients), fingerprint, rank_rtol, qr_hash, train.purpose)


    def fit_candidates(train):
        return fit_constant(train), fit_affine(train)


    def predict_raw(model, x):
        if type(model) is not FittedModel:
            raise ValueError("prediction requires a validated model")
        x = number(x, "query input")
        if model.kind == "constant":
            return model.coefficients[0]
        a, b = model.coefficients
        return number(a + number(b * x, "weighted input"), "raw affine prediction")


    def evaluate(model, dataset):
        from data import Dataset
        if type(dataset) is not Dataset:
            raise ValueError("evaluation needs a validated support-valid dataset")
        rows = []
        for r in dataset.rows:
            rows.append({"identifier": r.identifier, "x": r.x, **bounded_loss(predict_raw(model, r.x), r.y)})
        mean = math.fsum(r["normalized_loss"] for r in rows) / len(rows)
        return {"role": dataset.role, "fingerprint": dataset.fingerprint, "count": len(rows),
                "mean_clipped_normalized_loss": mean, "predictions": rows}


    def raw_fit_diagnostics(model, dataset):
        rows = [number(r.y - predict_raw(model, r.x), "raw residual") for r in dataset.rows]
        try:
            sse = number(math.fsum(r*r for r in rows), "raw SSE")
        except OverflowError as error:
            raise ValueError("raw fit diagnostics overflow") from error
        return {"observed_minus_fitted_residual": rows, "raw_sse": sse, "raw_mse": sse / len(rows)}


    def from_record(record):
        fields = {"kind", "coefficients", "training_fingerprint", "rank_rtol", "qr_sha256", "purpose"}
        if type(record) is not dict or set(record) != fields:
            raise ValueError("invalid model record schema")
        return FittedModel(**record)
