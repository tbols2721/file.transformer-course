"""Bounded complex iterations via the immutable accepted real QR backend.

Observed float64 diagnostics and finite policies, never eigenpair certificates.
No principal collector lives in this module. See the accepted planning closure.
"""
from pathlib import Path
from types import ModuleType
import hashlib
import inspect
import math
import platform
import sys
import numpy as np

BACKEND_SHA256 = "16420c045026df107607f8b10985b84e2d2cc132e0ca6e7ee82e741a368bfd1f"
LOW, HIGH = np.float64(2.0**-100), np.float64(2.0**100)
DEFAULT_TOL = 2.0**-40


class InputContractError(ValueError):
    def __init__(self, reason, detail):
        self.reason, self.detail = reason, detail
        super().__init__(f"{reason}: {detail}")


class DependencyContractError(ValueError):
    def __init__(self, reason, detail):
        self.reason, self.detail = reason, detail
        super().__init__(f"{reason}: {detail}")


class _NumericalFailure(Exception):
    def __init__(self, status, detail):
        self.status, self.detail = status, detail
        super().__init__(detail)


def _owned(value):
    """Clone each occurrence, including repeated arrays in one result."""
    if isinstance(value, np.ndarray):
        return value.copy(order="C")
    if isinstance(value, dict):
        return {k: _owned(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_owned(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_owned(v) for v in value)
    return value


def _band(value):
    parts = (value.real, value.imag) if np.iscomplexobj(value) else (value,)
    return all(np.isfinite(p).all() and
               np.all((p == 0) | ((np.abs(p) >= LOW) & (np.abs(p) <= HIGH)))
               for p in parts)


def _array(value, shape, name, nonzero=False):
    if (type(value) is not np.ndarray or
        value.dtype not in (np.dtype(np.float64), np.dtype(np.complex128)) or
        not value.dtype.isnative):
        raise InputContractError("representation", f"{name}: base native float64/complex128 required")
    if value.shape != shape:
        raise InputContractError("shape", f"{name}: expected {shape}, got {value.shape}")
    if not np.isfinite(value).all():
        raise InputContractError("nonfinite", name)
    if not _band(value):
        raise InputContractError("component_range", name)
    if nonzero and not np.any(value != 0):
        raise InputContractError("zero_vector", name)
    result = np.empty(shape, dtype=np.complex128, order="C")
    result.real[...] = value.real
    result.imag[...] = value.imag if np.iscomplexobj(value) else 0.0
    return result


def _matrix(value):
    if type(value) is not np.ndarray:
        raise InputContractError("representation", "A: base ndarray required")
    if value.ndim != 2 or value.shape[0] != value.shape[1]:
        raise InputContractError("shape", "A: square matrix required")
    n = value.shape[0]
    if not 1 <= n <= 32:
        raise InputContractError("dimension", "A: n must be in 1..32")
    return _array(value, (n, n), "A")


def _scalar(value, name):
    if type(value) not in (float, complex, np.float64, np.complex128):
        raise InputContractError("scalar_representation", name)
    z = np.complex128(value)
    if not np.isfinite(z):
        raise InputContractError("nonfinite", name)
    if not _band(z):
        raise InputContractError("component_range", name)
    return z


def _tol(value, name):
    if type(value) not in (float, np.float64) or not math.isfinite(value) or not 0 <= value < 1:
        raise InputContractError("tolerance", f"{name}: native float in [0,1) required")
    return float(value)


def _cap(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not 0 <= value <= 64:
        raise InputContractError("cap", "max_steps: integer in 0..64 required")
    return int(value)


class _Context:
    def __init__(self, course_root):
        if not isinstance(course_root, (str, Path)) or not Path(course_root).is_absolute():
            raise InputContractError("course_root", "absolute Path or path string required")
        try:
            self.root = Path(course_root).resolve(strict=True)
            path = (self.root / "projects/06_numerical_qr/qr.py").resolve(strict=True)
            source = path.read_bytes()  # One source read per run; execute these same bytes.
        except OSError as error:
            raise DependencyContractError("missing_dependency", str(error)) from error
        digest = hashlib.sha256(source).hexdigest()
        if digest != BACKEND_SHA256:
            raise DependencyContractError("source_hash", f"expected {BACKEND_SHA256}, got {digest}")
        module = ModuleType(f"project10_private_qr_{digest}")
        module.__file__ = str(path)
        exec(compile(source, str(path), "exec"), module.__dict__)
        expected = {"least_squares": ("a", "b", "rank_rtol"),
                    "scaled_norm": ("value",), "ls_metrics": ("a", "b", "x")}
        for name, parameters in expected.items():
            fn = getattr(module, name, None)
            if (not callable(fn) or getattr(fn, "__globals__", None) is not module.__dict__ or
                tuple(inspect.signature(fn).parameters) != parameters):
                raise DependencyContractError("interface", name)
        if inspect.signature(module.least_squares).parameters["rank_rtol"].default is not None:
            raise DependencyContractError("interface", "rank_rtol default must be None")
        self._qr = module
        self.metadata = {"source_path": str(path), "source_sha256": digest,
                         "source_reads": 1, "python": sys.version, "numpy": np.__version__,
                         "platform": platform.platform(), "machine": platform.machine(),
                         "numpy_build": np.show_config(mode="dicts"),
                         "private_underflow": "backend and scaled_norm permit underflow; diagnostics do not certify its absence"}

    def norm(self, value):
        flat = np.ravel(value, order="C")
        paired = np.empty(2 * flat.size, dtype=np.float64)
        paired[:flat.size], paired[flat.size:] = flat.real, flat.imag
        try:
            answer = self._qr.scaled_norm(paired)
        except ValueError as error:
            raise _NumericalFailure("arithmetic_rejected", str(error)) from error
        if not math.isfinite(answer):
            raise _NumericalFailure("arithmetic_rejected", "nonfinite paired norm")
        return np.float64(answer)


def _strict():
    return np.errstate(over="raise", invalid="raise", divide="raise", under="raise")


def _cmul(p, q, u, v):
    return np.float64(p * u - q * v), np.float64(p * v + q * u)


def _mv(a, x):
    y = np.empty(a.shape[0], dtype=np.complex128)
    for i in range(a.shape[0]):
        real, imag = np.float64(0.0), np.float64(0.0)
        for j in range(a.shape[1]):
            rr, ii = _cmul(a[i,j].real, a[i,j].imag, x[j].real, x[j].imag)
            real, imag = np.float64(real + rr), np.float64(imag + ii)
        y.real[i], y.imag[i] = real, imag
    return y


def _ip(x, y):
    real, imag = np.float64(0.0), np.float64(0.0)
    for j in range(x.size):
        p, q, u, v = x[j].real, x[j].imag, y[j].real, y[j].imag
        rr, ii = np.float64(p*u + q*v), np.float64(p*v - q*u)
        real, imag = np.float64(real + rr), np.float64(imag + ii)
    answer = np.empty((), dtype=np.complex128)
    answer.real[...], answer.imag[...] = real, imag
    return answer[()]


def _self_product(x):
    total = np.float64(0.0)
    for j in range(x.size):
        term = np.float64(x[j].real*x[j].real + x[j].imag*x[j].imag)
        total = np.float64(total + term)
    if not np.isfinite(total) or total <= 0:
        raise _NumericalFailure("arithmetic_rejected", "nonpositive/nonfinite self-product")
    return total


def _scale(x, z):
    y = np.empty_like(x, order="C")
    for index in np.ndindex(x.shape):
        y.real[index], y.imag[index] = _cmul(x[index].real, x[index].imag, z.real, z.imag)
    return y


def _divide(x, norm, status="arithmetic_rejected"):
    if not np.isfinite(norm) or norm <= 0:
        raise _NumericalFailure(status, "positive finite norm required")
    y = np.empty_like(x, order="C")
    for index in np.ndindex(x.shape):
        for src, dst in ((x.real, y.real), (x.imag, y.imag)):
            dst[index] = np.float64(src[index] / norm)
            if src[index] != 0 and dst[index] == 0:
                raise _NumericalFailure(status, "nonzero component division became zero")
    return y


def _normalize(ctx, x):
    norm = ctx.norm(x)
    if norm == 0:
        raise _NumericalFailure("normalization_range_rejected", "zero normalization norm")
    try:
        answer = _divide(x, norm, "normalization_range_rejected")
    except FloatingPointError as error:
        raise _NumericalFailure("normalization_range_rejected", str(error)) from error
    if not _band(answer):
        raise _NumericalFailure("normalization_range_rejected", "normalized component outside [2^-100,2^100]")
    return answer


def _minus(x, y):
    answer = np.empty_like(x, order="C")
    answer.real[...], answer.imag[...] = x.real-y.real, x.imag-y.imag
    return answer


def _plus(x, y):
    answer = np.empty_like(x, order="C")
    answer.real[...], answer.imag[...] = x.real+y.real, x.imag+y.imag
    return answer


def _outer(x, y):
    answer = np.empty((x.size, y.size), dtype=np.complex128)
    for i in range(x.size):
        for j in range(y.size):
            answer.real[i,j], answer.imag[i,j] = _cmul(x[i].real,x[i].imag,y[j].real,-y[j].imag)
    return answer


def _reason(status, detail):
    return {"code": status, "detail": detail}


def _numerical_result(out, error):
    status = error.status if isinstance(error, _NumericalFailure) else "arithmetic_rejected"
    out.update(status=status, accepted=False, reason=_reason(status,str(error)))
    return _owned(out)


def _stationarity(ctx, matrix, residual):
    ms = np.max(np.maximum(np.abs(matrix.real),np.abs(matrix.imag)))
    rs = np.max(np.maximum(np.abs(residual.real),np.abs(residual.imag)))
    if ms == 0 or rs == 0:
        return np.float64(0.0)
    mm, rr = _divide(matrix,ms), _divide(residual,rs)
    contraction = _mv(mm.conj().T.copy(),rr)
    return np.float64(ctx.norm(contraction) / ctx.norm(mm) / ctx.norm(rr))


def _solve(ctx, a, b, shift, solve_rtol):
    n = b.size
    out = {"A":a.copy(),"b":b.copy(),"shift":shift,"formed_matrix":None,
           "formed_real":None,"formed_imag":None,"block_matrix":None,
           "paired_rhs":None,"paired_candidate":None,"candidate":None,"diagnostics":{},
           "dependency":ctx.metadata,"settings":{"solve_rtol":solve_rtol,"rank_rtol":None,
           "rank_policy":2*n*2.0**-52,"dimension":n,"component_band":[float(LOW),float(HIGH)]}}
    try:
        with _strict():
            p, q = a.real.copy(), a.imag.copy()
            out.update(formed_real=p,formed_imag=q)
            for j in range(n):
                p[j,j] = np.float64(p[j,j]-shift.real)
                q[j,j] = np.float64(q[j,j]-shift.imag)
            if not _band(p) or not _band(q):
                raise _NumericalFailure("formed_range_rejected","formed shifted component outside band/nonfinite")
            formed = np.empty_like(a); formed.real[...],formed.imag[...] = p,q
            out["formed_matrix"] = formed
            block = np.empty((2*n,2*n),dtype=np.float64)
            block[:n,:n],block[:n,n:],block[n:,:n],block[n:,n:] = p,-q,q,p
            rhs = np.empty(2*n,dtype=np.float64); rhs[:n],rhs[n:] = b.real,b.imag
            out.update(block_matrix=block,paired_rhs=rhs)
            try:
                with np.errstate(over="raise",invalid="raise",divide="raise",under="ignore"):
                    paired = ctx._qr.least_squares(block,rhs,rank_rtol=None)
            except ValueError as error:
                out["backend_exception"] = {"type":type(error).__name__,"message":str(error)}
                raise _NumericalFailure("backend_rejected",str(error)) from error
            if type(paired) is not np.ndarray or paired.dtype != np.dtype(np.float64) or paired.shape != (2*n,):
                raise DependencyContractError("output_interface","least_squares output representation")
            out["paired_candidate"] = paired.copy()
            candidate = np.empty(n,dtype=np.complex128)
            candidate.real[...],candidate.imag[...] = paired[:n],paired[n:]
            out["candidate"] = candidate
            if not _band(candidate):
                raise _NumericalFailure("output_range_rejected","solve output outside component band/nonfinite")
            if np.any(b != 0) and not np.any(candidate != 0):
                raise _NumericalFailure("zero_solution_breakdown","nonzero RHS returned zero vector")
            formed_residual = _minus(b,_mv(formed,candidate))
            original_residual = _plus(_minus(b,_mv(a,candidate)),_scale(candidate,shift))
            d = out["diagnostics"]
            d.update(formed_residual=formed_residual,stored_input_residual=original_residual)
            fn,bn,on = ctx.norm(formed_residual),ctx.norm(b),ctx.norm(original_residual)
            relative = np.float64(fn/bn) if bn else (np.float64(0.0) if fn == 0 else None)
            d.update(formed_residual_norm=fn,stored_input_residual_norm=on,rhs_norm=bn,
                     formed_relative_residual=relative,
                     relative_unavailable_reason=None if relative is not None else "zero RHS with nonzero residual")
            d["complex_fro_stationarity"] = _stationarity(ctx,formed,formed_residual)
            if relative is None or relative > solve_rtol:
                raise _NumericalFailure("solve_residual_rejected","observed formed residual fails declared tolerance")
            out.update(status="solved_observed",accepted=True,reason=_reason("solved_observed","observed formed residual passed; not a certified solve"))
            return _owned(out)
    except (_NumericalFailure,FloatingPointError) as error:
        return _numerical_result(out,error)


def solve_shifted(A,b,shift,*,course_root,solve_rtol=DEFAULT_TOL):
    a = _matrix(A); bb = _array(b,(a.shape[0],),"b")
    sigma, tolerance = _scalar(shift,"shift"),_tol(solve_rtol,"solve_rtol")
    return _solve(_Context(course_root),a,bb,sigma,tolerance)


def _complex(real,imag):
    result = np.empty((),dtype=np.complex128)
    result.real[...],result.imag[...] = real,imag
    return result[()]


def _eigen(ctx,a,x,rho,z=None,repair=False,result=None):
    if z is None:
        z = _mv(a,x)
    residual = _minus(z,_scale(x,rho))
    if result is None:
        result = {}
    result.update(residual=residual,Ax=z)
    rn,xn,an,sn = ctx.norm(residual),ctx.norm(x),ctx.norm(a),ctx.norm(np.array([rho],dtype=np.complex128))
    if xn == 0:
        raise _NumericalFailure("arithmetic_rejected","nonpositive x norm")
    backward = np.float64(rn/xn)
    denominator = np.float64(an+sn)
    stop = np.float64(backward/denominator) if denominator else (np.float64(0.0) if rn == 0 else None)
    result.update(residual_norm=rn,x_norm=xn,A_fro_norm=an,rho_modulus=sn,
                  observed_absolute_backward=backward,observed_stop_scalar=stop,
                  stop_unavailable_reason=None if stop is not None else "zero stop denominator with nonzero residual")
    if repair:
        unit = _normalize(ctx,x)
        repair_matrix = -_outer(_divide(residual,xn),unit)
        constraint = _plus(_mv(repair_matrix,x),residual)
        defect = _minus(repair_matrix,repair_matrix.conj().T.copy())
        result.update(repair=repair_matrix,repair_constraint_residual=constraint,
                      repair_constraint_norm=ctx.norm(constraint),repair_fro_norm=ctx.norm(repair_matrix),
                      repair_hermitian_defect_fro=ctx.norm(defect),
                      repair_scope="observed complex unstructured repair; rounded matrix not certified minimal or structure preserving")
    return result


def eigenpair_diagnostics(A,x,rho,*,course_root):
    a = _matrix(A); xx = _array(x,(a.shape[0],),"x",nonzero=True)
    scalar = _scalar(rho,"rho"); ctx = _Context(course_root)
    out = {"A":a,"x":xx,"rho":scalar,"diagnostics":{},"dependency":ctx.metadata}
    try:
        with _strict():
            _eigen(ctx,a,xx,scalar,repair=True,result=out["diagnostics"])
        out.update(status="diagnostics_observed",accepted=True,
                   reason=_reason("diagnostics_observed","finite observations, no exact eigenpair or forward-distance certification"))
        return _owned(out)
    except (_NumericalFailure,FloatingPointError) as error:
        return _numerical_result(out,error)


def line_distance(x,v,*,course_root):
    if type(x) is not np.ndarray or x.ndim != 1 or not 1 <= x.size <= 32:
        raise InputContractError("shape","x: nonempty vector, length 1..32")
    xx,vv = _array(x,(x.size,),"x",True),_array(v,(x.size,),"v",True)
    ctx = _Context(course_root)
    out = {"x":xx,"v":vv,"dependency":ctx.metadata,"diagnostics":{}}
    try:
        with _strict():
            ux,uv = _normalize(ctx,xx),_normalize(ctx,vv)
            inner = _ip(uv,ux)
            cosine = ctx.norm(np.array([inner],dtype=np.complex128))
            phase = _complex(np.float64(inner.real/cosine),np.float64(inner.imag/cosine)) if cosine else np.complex128(1.0)
            outside = _minus(ux,_scale(uv,inner))
            aligned = _minus(ux,_scale(uv,phase))
            projectors = _minus(_outer(ux,ux),_outer(uv,uv))
            out["diagnostics"] = {"normalized_x":ux,"normalized_v":uv,"inner_v_star_x":inner,
                "raw_cosine":cosine,"outside_vector":outside,"outside_norm":ctx.norm(outside),
                "projector_difference":projectors,"projector_distance_fro":ctx.norm(projectors),
                "phase":phase,"arbitrary_phase_branch":bool(cosine == 0),
                "phase_aligned_distance":ctx.norm(aligned),
                "graphical_angle_only_clipped":math.acos(min(1.0,max(0.0,float(cosine))))}
        out.update(status="geometry_observed",accepted=True,reason=_reason("geometry_observed","line metrics; repeated eigenspaces have no preferred line"))
        return _owned(out)
    except (_NumericalFailure,FloatingPointError) as error:
        return _numerical_result(out,error)


def _stable_line_angle(coordinates, target_indices):
    """Return(angle, reason) under the caller's analytic orthonormal-basis premise.

    Rounded coordinates are observations. Returned zero is never an exact
    original-vector target-membership certificate. No acos overlap subtraction.
    """
    z = [complex(v) for v in coordinates]
    if not 1 <= len(z) <= 32:
        return None, "coordinate dimension outside1..32"
    if any(type(j) is not int or not 0 <= j < len(z) for j in target_indices) or len(set(target_indices)) != len(target_indices):
        return None, "invalid target indices"
    if len(target_indices) != 1:
        return None, "target is not one declared line"
    components = [(v.real, v.imag) for v in z]
    if any(not math.isfinite(v) for pair in components for v in pair):
        return None, "coordinate is nonfinite"
    scale = max(abs(v) for pair in components for v in pair)
    if scale == 0.0:
        return None, "coordinate vector is zero"
    scaled = [(a / scale, b / scale) for a, b in components]
    if any(v != 0.0 and s == 0.0 for pair, small in zip(components, scaled) for v, s in zip(pair, small)):
        return None, "coordinate scaling underflow"
    target = target_indices[0]
    target_norm = math.hypot(*scaled[target])
    outside_norm = math.hypot(*(v for j, pair in enumerate(scaled) if j != target for v in pair))
    return math.atan2(outside_norm, target_norm), None


def normal_reference(x,rho,eigenvalues,basis,target_indices,*,course_root,premise):
    """Separate observed geometry under a caller's analytic normal-basis premise.

    This routine never infers normality or supplies a target to any iteration.
    It does not compute an eigenbasis. Rounded basis columns are observations.
    """
    if not isinstance(premise,str) or not premise:
        raise InputContractError("analytic_premise","nonempty provenance description required")
    bb = _matrix(basis); n=bb.shape[0]
    xx = _array(x,(n,),"x",True); values = _array(eigenvalues,(n,),"eigenvalues")
    scalar = _scalar(rho,"rho")
    if not isinstance(target_indices,(list,tuple)) or any(type(i) is not int or not 0<=i<n for i in target_indices) or len(set(target_indices))!=len(target_indices):
        raise InputContractError("target_indices","distinct Python integers in 0..n-1 required")
    ctx = _Context(course_root)
    excluded = [j for j in range(n) if j not in target_indices]
    out = {"premise":premise,"premise_status":"caller supplied analytic eigenbasis, not certified from measured defects",
           "target_indices":list(target_indices),"excluded_indices":excluded,"dependency":ctx.metadata}
    try:
        with _strict():
            unit = _normalize(ctx,xx); coordinates = _mv(bb.conj().T.copy(),unit)
            distances = [ctx.norm(np.array([values[j]-scalar],dtype=np.complex128)) for j in range(n)]
            if not target_indices:
                outside=np.float64(1.0); kind="empty_target"
            elif not excluded:
                outside=np.float64(0.0); kind="whole_space_target"
            else:
                coefficients = coordinates.copy()
                for j in excluded:
                    coefficients[j]=np.complex128(0.0)
                outside = ctx.norm(_minus(unit,_mv(bb,coefficients)));kind="proper_target"
            separation = min(distances[j] for j in excluded) if excluded else None
            angle, angle_reason = _stable_line_angle(coordinates, target_indices)
            out.update(status="reference_observed",accepted=True,kind=kind,coordinates=coordinates,
                       outside_norm=outside,spectral_distance=min(distances),separation=separation,
                       separation_unavailable_reason="excluded set empty" if not excluded else ("separation is zero" if separation == 0 else None),
                       target_line_angle=angle,
                       target_line_angle_unavailable_reason=angle_reason)
        return _owned(out)
    except (_NumericalFailure,FloatingPointError) as error:
        return _numerical_result(out,error)


def _state(ctx,a,x,k,hermitian):
    z = _mv(a,x); numerator=_ip(x,z); denominator=_self_product(x)
    real,imag = np.float64(numerator.real/denominator),np.float64(numerator.imag/denominator)
    rho = _complex(real,np.float64(0.0) if hermitian else imag)
    return {"index":k,"x":x,"rho":rho,"rayleigh_numerator":numerator,
            "rayleigh_denominator":denominator,"rayleigh_imaginary_roundoff":imag if hermitian else None,
            "diagnostics":_eigen(ctx,a,x,rho,z=z)}


def _iteration(method,A,x0,course_root,max_steps,residual_rtol,solve_rtol,fixed_shift=None):
    a = _matrix(A); x = _array(x0,(a.shape[0],),"x0",True)
    cap = _cap(max_steps); rtol=_tol(residual_rtol,"residual_rtol");stol=_tol(solve_rtol,"solve_rtol")
    shift = _scalar(fixed_shift,"shift") if method=="inverse" else None
    if method=="rayleigh" and not np.array_equal(a,a.conj().T):
        raise InputContractError("hermitian_structure","RQI requires exact stored adjoint equality")
    ctx = _Context(course_root)
    out = {"method":method,"A":a,"x0":x,"candidate":None,"last_state":None,
           "states":[],"attempts":[],"steps_completed":0,"steps_attempted":0,
           "settings":{"max_steps":cap,"residual_rtol":rtol,"solve_rtol":stol,"fixed_shift":shift},
           "dependency":ctx.metadata}
    try:
        with _strict():
            current=_normalize(ctx,x);out["candidate"]=current
            state=_state(ctx,a,current,0,method=="rayleigh")
            out["states"].append(state);out["last_state"]=state
            while True:
                stop=state["diagnostics"]["observed_stop_scalar"]
                if stop is None:
                    raise _NumericalFailure("arithmetic_rejected","unavailable stop scalar")
                if stop<=rtol:
                    out.update(status="observed_residual_gate",accepted=True,
                               reason=_reason("observed_residual_gate","stored-float <= tolerance; no target or exact eigenpair certification"))
                    return _owned(out)
                if out["steps_completed"]==cap:
                    out.update(status="iteration_cap",accepted=False,reason=_reason("iteration_cap","unresolved at declared finite cap"))
                    return _owned(out)
                attempt={"index":out["steps_attempted"]+1,"from_state":state["index"],"shift":None,
                         "provider":None,"raw_candidate":None,"status":"attempt_started"}
                out["attempts"].append(attempt);out["steps_attempted"]+=1
                if method=="power":
                    candidate=state["diagnostics"]["Ax"].copy()
                    attempt["raw_candidate"]=candidate;out["candidate"]=candidate
                    if not np.any(candidate!=0):
                        raise _NumericalFailure("zero_power_product","observed zero product before normalization")
                else:
                    sigma=shift if method=="inverse" else state["rho"]
                    attempt["shift"]=sigma
                    provider=_solve(ctx,a,state["x"],sigma,stol)
                    attempt["provider"]=provider;attempt["status"]=provider["status"]
                    candidate=provider["candidate"]
                    attempt["raw_candidate"]=candidate;out["candidate"]=candidate
                    if provider["status"]!="solved_observed":
                        out.update(status=provider["status"],accepted=False,reason=provider["reason"])
                        return _owned(out)
                normalized=_normalize(ctx,candidate)
                attempt["normalized_candidate"]=normalized
                new=_state(ctx,a,normalized,out["steps_completed"]+1,method=="rayleigh")
                attempt["status"]="update_completed"
                out["steps_completed"]+=1;out["states"].append(new);out["last_state"]=new
                state=new
    except (_NumericalFailure,FloatingPointError) as error:
        if out["attempts"]:
            out["attempts"][-1]["status"]=error.status if isinstance(error,_NumericalFailure) else "arithmetic_rejected"
            out["attempts"][-1]["failure_message"]=str(error)
        return _numerical_result(out,error)


def power_iteration(A,x0,*,course_root,max_steps=32,residual_rtol=DEFAULT_TOL):
    return _iteration("power",A,x0,course_root,max_steps,residual_rtol,DEFAULT_TOL)


def inverse_iteration(A,x0,shift,*,course_root,max_steps=16,residual_rtol=DEFAULT_TOL,solve_rtol=DEFAULT_TOL):
    return _iteration("inverse",A,x0,course_root,max_steps,residual_rtol,solve_rtol,shift)


def rayleigh_iteration(A,x0,*,course_root,max_steps=8,residual_rtol=DEFAULT_TOL,solve_rtol=DEFAULT_TOL):
    return _iteration("rayleigh",A,x0,course_root,max_steps,residual_rtol,solve_rtol)


def encode(value):
    """Strict JSON-ready paired/hex representation with explicit unavailable nulls."""
    if isinstance(value,np.ndarray):
        if not np.isfinite(value).all():
            raise ValueError("nonfinite array cannot be serialized")
        flat=value.ravel(order="C")
        return {"shape":list(value.shape),"dtype":value.dtype.str,
                "sha256":hashlib.sha256(value.tobytes(order="C")).hexdigest(),
                "real_hex":[float(v).hex() for v in flat.real],
                "imag_hex":[float(v).hex() for v in flat.imag] if np.iscomplexobj(value) else None}
    if isinstance(value,(complex,np.complexfloating)):
        if not math.isfinite(value.real) or not math.isfinite(value.imag):
            raise ValueError("nonfinite complex cannot be serialized")
        return {"real_hex":float(value.real).hex(),"imag_hex":float(value.imag).hex()}
    if isinstance(value,(float,np.floating)):
        if not math.isfinite(value):
            raise ValueError("nonfinite scalar cannot be serialized")
        return {"float_hex":float(value).hex()}
    if isinstance(value,(bool,np.bool_)):
        return bool(value)
    if isinstance(value,(int,np.integer)):
        return int(value)
    if isinstance(value,dict):
        return {str(k):encode(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [encode(v) for v in value]
    if value is None or isinstance(value,str):
        return value
    raise TypeError(f"unsupported serialized type: {type(value).__name__}")
