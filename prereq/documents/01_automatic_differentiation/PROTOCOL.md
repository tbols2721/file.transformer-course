# Protocol declared before numerical execution

This is a small, deterministic recreation of the two worked traces identified in [SOURCE.md](SOURCE.md). It is not a recreation of the survey's benchmarks. The following choices were recorded before running the implementation; there is no search over points, directions, tolerances, or finite-difference steps.

## Fixed computation

Use `f(x1,x2)=log(x1)+x1*x2-sin(x2)`, in radians, at `(2,5)`. Preserve seven paper labels in order: `v-1`, `v0`, `v1`, `v2`, `v3`, `v4`, `v5`. They represent the two inputs, logarithm, product, sine, addition, and subtraction. `y` aliases `v5`; it is not an eighth operation.

1. Evaluate functional `(primal,tangent)` pairs with directions `(1,0)`, `(0,1)`, and `(2,-3)`. The third direction is a local extension, with no unit normalization.
2. Build a separate local reverse tape and evaluate seeds `1`, `-0.5`, and `0`. Record every node's final adjoint and every dependency contribution, including the adjoint before and after addition. Each pass starts with fresh adjoints.
3. Compare every primal and tangent with independently written analytical node formulas. Compare every reverse node adjoint with analytical sensitivities. At the inputs the analytical gradient is `(1/x1+x2, x1-cos(x2))`.
4. Calculate two independent coordinate central differences using a plain scalar expression that calls neither AD route. Use nominal step `h=1e-5`, with denominator equal to the actual representable endpoint separation. Record endpoints, half steps, and midpoint shift. The mixed numerical derivative is the dot product of this coordinate gradient with `(2,-3)`, not a separate directional stencil.
5. Compare the two basis tangents with reverse input gradients; compare each forward result with the analytical and numerical gradient dotted with its direction. Check `seed*tangent = dot(reverse_gradient,direction)` for all nine seed/direction pairs.

## Acceptance criteria

Every comparison uses `abs(a-b) <= atol + rtol*max(abs(a),abs(b))`, at every coordinate. Report absolute and scaled errors, and the worst scaled coordinate. Require finite positive allowances. AD/analytical, node, and duality checks use `atol=1e-12`, `rtol=1e-12`. Checks involving finite differences use `atol=1e-8`, `rtol=1e-7`. All these comparisons must pass; displayed source decimals are checked separately at three decimal places and are not high-precision oracles.

The paper's display checks are output `11.652`, first-input derivative `5.500`, and second-input derivative `1.716`. The deliberately incorrect reverse loop replaces accumulation by assignment. At the declared point it must produce `(0.5,2.0)`, and both coordinates must fail the AD/analytical allowance. This is a negative control, never the implementation used for reported correct gradients.

Unit checks additionally cover hand polynomial/elementary-function derivatives; duplicate edges and shared intermediate nodes; negative and zero seeds; fresh backward results; invalid pair shapes, graph records, indices, booleans, nonfinite/overflowing quantities, and logarithm domains. Boundary checks reject finite-difference endpoint collapse, nonfinite spans, and perturbations outside the real domain. No malformed input is silently converted into a passing comparison.

## Evidence and reproduction

The JSON records the protocol, node traces, comparison results, finite-difference stencils, negative control, runtime metadata, and SHA-256 digests of `recreate.py`, `test_recreate.py`, `PROTOCOL.md`, and `SOURCE.md`. Output contains no timestamp or timing, allowing exact repeat checks in the recorded environment. The CLI must also execute from an external working directory.

`recreate.py --check` recomputes the experiment, requires every gate to pass, and compares with the adjacent saved JSON. Runtime and source mismatches are diagnosed before exact artifact equality. This is a same-source, same-recorded-runtime evidence check; another Python/platform/math-library build can require fresh analysis rather than proving a mathematical regression. Do not replace saved evidence merely to suppress a mismatch.

The fixed-point result does not prove arbitrary-input correctness, high-order differentiation, array support, speed, training success, or the paper's wider claims. Both AD routes depend on manually supplied primitive derivatives and the same standard-library elementary functions. The numerical oracle and analytical formulas reduce shared code, but cannot eliminate every shared conceptual error.
