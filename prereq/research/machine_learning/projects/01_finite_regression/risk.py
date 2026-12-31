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
    """Explicit finite-law arithmetic and a separately bounded prediction loss."""
    import math
    from data import number


    def bounded_loss(raw, target):
        raw, target = number(raw, "raw prediction"), number(target, "target")
        if not 0 <= target <= 4:
            raise ValueError("bounded evaluator target must lie in [0,4]")
        clipped = min(4.0, max(0.0, raw))
        loss = (clipped - target) ** 2 / 16.0
        return {"raw": raw, "clipped": clipped, "target": target, "normalized_loss": loss}


    def finite_law(joint):
        if type(joint) not in (list, tuple) or not joint:
            raise ValueError("finite joint law must be a nonempty collection")
        records, keys = [], set()
        for row in joint:
            if type(row) not in (list, tuple) or len(row) != 3:
                raise ValueError("joint records must be [x,y,mass]")
            x, y, mass = [number(v, name) for v, name in zip(row, ("x", "y", "mass"))]
            if mass < 0 or (x, y) in keys:
                raise ValueError("masses must be nonnegative and joint outcomes unique")
            records.append((x, y, mass)); keys.add((x, y))
        try:
            total = math.fsum(m for _, _, m in records)
        except OverflowError as error:
            raise ValueError("joint mass accumulation exceeds range") from error
        if not math.isfinite(total) or abs(total - 1.0) > 1e-12:
            raise ValueError("joint mass must sum to one within the fixed 1e-12 allowance")
        return {"input_total": total, "normalization": "divide accepted masses by supplied total",
                "joint": [(x, y, m / total) for x, y, m in records]}


    def risk_decomposition(joint, predictions):
        law = finite_law(joint)
        xs = sorted({x for x, _, _ in law["joint"]})
        if type(predictions) is not dict or any(type(k) not in (int, float) for k in predictions) or set(predictions) != set(xs):
            raise ValueError("predictor must supply exactly one finite value for every displayed input")
        values = {x: number(predictions[x], "prediction") for x in xs}
        rows, direct_terms = [], []
        try:
            for x in xs:
                outcomes = [(y, m) for xx, y, m in law["joint"] if xx == x]
                q = math.fsum(m for _, m in outcomes)
                if q == 0:
                    rows.append({"x": x, "mass": 0.0, "mean": 0.0, "variance": 0.0,
                                 "prediction": values[x], "noise": 0.0, "excess": 0.0,
                                 "conditional_defined": False, "convention": "arbitrary zero-mass display zeros"})
                    continue
                mean = math.fsum(y * (m / q) for y, m in outcomes if m)
                variance = math.fsum((y - mean) ** 2 * (m / q) for y, m in outcomes if m)
                noise, excess = q * variance, q * (values[x] - mean) ** 2
                direct_terms.extend(m * (values[x] - y) ** 2 for y, m in outcomes if m)
                rows.append({"x": x, "mass": q, "mean": mean, "variance": variance,
                             "prediction": values[x], "noise": noise, "excess": excess,
                             "conditional_defined": True, "convention": "conditional law defined"})
            direct = math.fsum(direct_terms)
            noise, excess = math.fsum(r["noise"] for r in rows), math.fsum(r["excess"] for r in rows)
        except (OverflowError, ValueError) as error:
            raise ValueError("finite-law squared risk arithmetic exceeds supported range") from error
        for value in [direct, noise, excess] + [r[k] for r in rows for k in ("mean", "variance", "noise", "excess")]:
            number(value, "computed risk quantity")
        return {"input_total": law["input_total"], "normalization": law["normalization"], "rows": rows,
                "direct": direct, "noise": noise, "excess": excess,
                "decomposed": number(noise + excess, "decomposed risk"),
                "discrepancy": number(abs(direct - (noise + excess)), "identity discrepancy")}


    def six_point_law(zero_mass=True):
        records = [(x, 1.0 + x + e, 1.0 / 6.0) for x in (0.0, 1.0, 2.0) for e in (-1.0, 1.0)]
        if zero_mass:
            records.append((3.0, 0.0, 0.0))
        return records


    def hoeffding_interval(average, count, delta=.05):
        average, delta = number(average, "empirical normalized mean"), number(delta, "delta")
        if not 0 <= average <= 1 or not 0 < delta < 1 or type(count) is not int or not 1 <= count <= 2**53:
            raise ValueError("bound needs mean in [0,1], delta in (0,1), integer count 1..2**53")
        radius = math.sqrt((math.log(2.0) - math.log(delta)) / (2.0 * count))
        return {"radius": radius, "lower": max(0.0, average - radius), "upper": min(1.0, average + radius),
                "premise": "one fixed predictor after all fit/selection conditioning; fresh independent iid bounded finite-law test draws"}
