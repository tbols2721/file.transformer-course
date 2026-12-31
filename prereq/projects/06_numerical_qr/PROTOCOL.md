# Numerical QR experiment protocol

Fixed before first experiment execution, 2026-10-04. This is a CPU real
float64 study using the existing course environment. No random seed is needed:
every input below is deterministic. No timing or accelerator claim is made.

## Contract and algorithms

`qr.py` must implement Householder transformations and backward substitution
without calling NumPy QR or least squares. Inputs are nonempty finite float64
base ndarrays (type exactly np.ndarray, excluding subclasses); caller storage
must be unchanged, including read-only/strided arrays.
Thin QR returns Q of shape (m,k) and R of shape (k,n), k=min(m,n), for tall,
square, wide, zero, and dependent inputs. Exact zeros below R's diagonal are
stored after reflection. Least squares accepts m>=n and b.shape=(m,).

Least-squares rejection uses abs(R_ii)/max(abs(R)) <= rank_rtol, default
max(m,n)*float64-epsilon. This unpivoted, scale-sensitive diagonal rule is a
declared heuristic, not a singular-value criterion or universal rank detector.
`rank_rtol` is a finite real scalar in [0,1), excluding bool. A zero matrix is
rejected even with threshold zero. Finite-input checks do not ensure finite
results: intermediate overflow/nonfinite results must fail, and underflow is
allowed. A scale ratio that overflows or underflows to zero is rejected and
may conservatively reject a finite mathematical solution. General subnormal
accuracy is outside the claim. Global scaling can erase a representable tiny
entry when another entry is enormous, and the scaled diagnostic can erase it
too: passing an aggregate metric does not certify every input coordinate.

Classical GS subtracts all projections computed from the original current
column; modified GS computes each projection from the current residual.
Neither comparison performs reorthogonalization or column pivoting. NumPy's
`linalg.qr` and `linalg.lstsq` are independent implementation references used
only in the experiment/tests. They share float64/NumPy, so they are not exact
arithmetic truth or independence of every numerical layer.

## Fixtures and declared gates

1. Hand regression: A=[[1,0],[1,1],[1,2]], b=[1,2,2]. Expected solution
   [7/6,1/2], residual [-1/6,1/3,-1/6], squared residual 1/6. Require maximum
   absolute coefficient/residual error <=1e-14 and normalized stationarity
   <=1e-13. Compare with independent NumPy least squares to <=1e-14.
2. QR shape fixtures: the hand design, square [[3,1],[4,2]], wide
   [[1,2,3],[4,5,7]], dependent [[1,2],[2,4],[3,6]], zero (3,2), and diagonal
   matrices diag(3,4) scaled by 1e-300 and 1e300. Require orthogonality
   Frobenius error <=1e-13 and relative reconstruction Frobenius error
   <=1e-13 for both handwritten Householder and NumPy QR. Zero A uses
   absolute reconstruction as a zero-relative-error convention.
3. Near-axis vectors [1,1e-12] and [-1,1e-12] are QR fixtures too. Stable
   reflector sign must succeed on both. Require the same 1e-13 metrics.
4. Lauchli matrix: first row eight ones, following rows 1e-8 times the
   8-by-8 identity. Record its NumPy singular-value condition estimate;
   do not gate its particular last digits. Run CGS, MGS, Householder and
   NumPy QR. Every reconstruction must be <=1e-13. Householder and NumPy
   orthogonality must be <=1e-13. The fixture must expose CGS orthogonality
   >1e-3 and MGS <1e-6. These are this fixture's observations, not universal
   method orderings. The corresponding target [0,1e-8,-1e-8,0,...,0]
   has exact solution [1,-1,0,...,0]; require Householder solution
   maximum absolute error <=1e-6. Compare NumPy solution to <=1e-6.
5. Reject the explicit dependent-column matrix in least squares at the
   default threshold, and reject a wide least-squares problem. Test tiny
   and huge well-scaled fits using diag(3,4)*scale and b=[3,8]*scale;
   expected x=[1,2], maximum error <=1e-13.
6. Scaling control: norm([3e200,4e200]) must have relative discrepancy
   <=1e-14 from 5e200; norm([3e-300,4e-300]) similarly from 5e-300.

## Deliberate wrong controls

Require four controls to be rejected: (a) CGS Lauchli Q judged acceptable
merely from reconstruction, while its orthogonality fails 1e-13;
(b) reverse Q's column order but retain R on the hand design, which must
fail reconstruction 1e-13; (c) solve the hand fit by treating Q as absent
and using the first n entries of b, which must fail coefficient error
1e-14; (d) naive sum-of-squares norm of [3e200,4e200] becomes nonfinite
while the scaled norm meets the fixed independent value.

## Evidence

Review amendment before the accepted replay: independent adversarial review
found zero scale-ratio underflow on A=diag(1e200,1e190), b=[0,1e-130], whose
second exact coefficient is representable at about 1e-320. Add its rejection
gate, rather than accept the incorrect zero solution. Record the QR limitation
on diag(1e308,1e-100): global scaling erases its second diagonal and the
aggregate reconstruction diagnostic also rounds its discrepancy to zero.
These additions document review-driven scope, and were not selected to alter
the declared Lauchli success thresholds.

Second review amendment before final replay: masked ndarray and matrix
subclasses can change indexing/arithmetic despite passing isinstance checks.
The representation contract now requires type exactly np.ndarray and rejects
subclasses, with masked-array and matrix rejection tests for factorization and
the public norm helper. This is deliberate rejection, not silently discarding
mask meaning or canonicalizing a different mathematical object.

Save all actual metrics, comparisons, gate booleans, rejected controls,
Python/NumPy/platform metadata and SHA256 of qr.py, experiment.py,
test_qr.py, and this protocol. JSON must reject NaN/Infinity. Gate failure
returns nonzero. `--check` recomputes the whole experiment, requires every
gate/control, then compares runtime/source/results with the saved record;
it never silently updates evidence. Unit tests must reject tampered evidence
and verify external-working-directory execution with a zero process status.
Different NumPy/BLAS versions can change final bits; inspect that difference
before recording a new run. The finite fixtures do not prove a universal
backward-error theorem, a justified general rank threshold, eigenvalue/SVD
algorithms, or completion of numerical linear algebra.
