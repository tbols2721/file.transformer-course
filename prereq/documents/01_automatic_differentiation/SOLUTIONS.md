# Worked solutions: automatic differentiation through two modes

These solutions accompany the [exercises](EXERCISES.md). Keep primal values, directional tangents, and output adjoints distinct. Numerical displays below are approximations unless an exact expression is given.

## 1. Domain and primal trace

The real domain is `{(x₁,x₂):x₁>0}`, because ln requires a positive argument. In node order, the values are `2,5,ln 2,10,sin 5,ln 2+10,ln 2+10−sin 5`. The last is approximately 11.652071455223084.

x₁ is used by both log and multiplication; x₂ by multiplication and sine. Since π<5<2π, the angle is below the horizontal axis on the unit circle and sin 5<0. Subtracting that negative contribution increases the output. Replacing it with “minus 0.959” would reverse the sign incorrectly.

## 2. Formal dual algebra

Expansion gives `12+(−3+8)ε−2ε²=12+5ε`. For the inverse, use `1/3−(2/9)ε`. Multiplication with 3+2ε gives constant coefficient one and ε coefficient `−2/3+2/3=0`, so the product is one.

For any pair a+bε, the product ε(a+bε)=aε has constant coefficient zero. It cannot equal one, so ε has no reciprocal. A nonzero real ε would have a reciprocal and could not satisfy ε²=0. The algebra deliberately extends the permitted objects beyond real numbers; ε is not a small real perturbation.

## 3. A new forward composition

The input pair is `(2,−3)`. Squaring it gives `(4,(−3)2+2(−3))=(4,−12)`. Add the constant pair `(1,0)` to obtain `(5,−12)`. Applying the logarithm rule gives `(ln 5,−12/5)`.

Directly, h′(a)=2a/(a²+1), so at two the derivative is 4/5. Multiplying by the seeded direction −3 gives −12/5. This tangent is not h′(2) alone. Since a²+1>0 for every real a, h has domain all ℝ.

## 4. Second coordinate direction

The tangents of v1 through v5 are `0,2,cos 5,2,2−cos 5`. Log's input x₁ is held fixed along this path, so its tangent is dot_x₁/x₁=0/2=0. Its value ln 2 is not zero; a nonzero quantity can remain unchanged under a particular perturbation.

The final result is approximately 1.716337814536774, the second coordinate partial. No second evaluation point was introduced, so this is forward AD rather than a finite difference.

## 5. A mixed direction is not a full gradient

The tangent is `(11/2)2−(2−cos 5)=9+cos 5`, approximately 9.283662185463227. The direction length is √5, so the unit-direction response is `(9+cos 5)/√5`.

One scalar JVP supplies one linear combination of the two unknown partials. In general infinitely many pairs have that same combination. Recovering the two components requires additional independent information, such as two basis-seeded passes or one reverse gradient request for this scalar output.

## 6. Tuple syntax versus pair arithmetic

Ordinary Python tuple addition returns `(2.0,1.0,3.0,0.0)`. A dual-addition helper should return `(5.0,1.0)`. The mathematical slots are not recognized automatically by Python.

For multiplication of `(a,α)` and `(b,β)`, compute the primal multiplication ab, two tangent multiplications αb and aβ, and the addition αb+aβ. These are three scalar multiplications and one scalar addition. Return `(ab,αb+aβ)`; tuple repetition or concatenation does not perform this arithmetic.

## 7. A reversed output request

All unit-seed adjoints scale by −2. The requested values are `bar_v4=−2`, `bar_v3=2`, `bar_v2=−2`, `bar_v1=−2`, `bar_x₁=−11`, and `bar_x₂=−4+2cos 5`.

The primal output remains ln 2+10−sin 5. The seed specifies a sensitivity, not a new forward evaluation. If old adjoints remain in the buffer, their contributions mix with the new request as nodes propagate again. Fresh zero accumulators ensure the result corresponds to exactly the stated seed.

## 8. Zero derivative through cancellation

At (1,0), the value is ln 1+0−sin 0=0. The gradient is `(1/1+0,1−cos 0)=(1,0)`, and its dot product with (1,1) is one.

The product contributes one to the x₂ derivative; the negative sine contributes minus one. Their sum is zero. Deleting either path loses this cancellation and changes the represented function. Deleting x₂ entirely would also fail at other inputs and lose its primal contribution there. A zero derivative at one point does not establish absence of dependence.

## 9. A vector output and the transpose identity

The Jacobian is 2-by-2:

`J_G=[[11/2,2−cos 5],[4,1]]`.

For d=(1,−2), the JVP is `(3/2+2cos 5,2)`. For w=(3,−1), the reverse result is `(25/2,5−3cos 5)`. This is the input gradient of `3G₁−G₂` with the coefficients held fixed.

The output-side dot product is `3(3/2+2cos 5)−2=5/2+6cos 5`. The input-side product is `25/2−2(5−3cos 5)=5/2+6cos 5`. Agreement follows from matrix multiplication and the chain rule; neither computation requires inverting the Jacobian.

## 10. An overwrite bug with repeated arguments

The primals are q=6, s=36, and L=42. The final addition sends one to s and one directly to q. The square sends two contributions of six to q, so `bar_q=1+6+6=13`. The product q=xy then gives the correct input gradient `(13y,13x)=(39,26)`.

Under the specified faulty traversal, q first receives one, then six, then six again by replacement. Its final adjoint is six, giving the wrong input gradient `(18,12)`. The overwrite loses both the independent direct path from q to L and one of the two argument-position contributions in q*q. Equal parent identities do not make repeated derivative occurrences redundant.

## 11. Real domain and representation limits

Reject x₁=0 and x₁=−2: there is no real ln value there. At the positive real number 10⁻³²⁰, ln exists and its real derivative 10³²⁰ is finite as a real number. That derivative exceeds the finite range of ordinary binary64 floats, so a finite-float implementation can reject it as unrepresentable. “Finite real” and “finite in this storage format” are different conditions.

At x₁=10⁻⁶ with h=10⁻⁵, the lower displaced input is −9×10⁻⁶, outside the real domain. The central-difference stencil is invalid even though the center is allowed. A smaller valid step would need positive, distinct, representable displaced points, and its numerical accuracy would still require checking.

## 12. A declared numerical comparison

The first absolute error is `2×10⁻⁷`. Its allowance is `10⁻⁸+10⁻⁷(5.5000002)=5.6000002×10⁻⁷`, so it passes.

Near zero, the absolute error is `4×10⁻⁹`; with both terms the allowance is `10⁻⁸+4×10⁻¹⁶`, so it passes. With atol=0, the allowance falls to 4×10⁻¹⁶ and the comparison fails. Relative tolerance alone gives almost no room when both compared magnitudes are near zero.

These conclusions concern the stated numbers and tolerances. They do not prove that other inputs, operations, branch paths, or derivative rules are correct. A numerical discrepancy can also come from the finite-difference oracle rather than the AD implementation, so failure needs investigation as well as a Boolean result.

## 13. Two branch traps

For P at zero, the selected t² branch gives derivative zero. From the right, the difference quotient is t→0; from the left, P(t)/t=−1. The limits disagree, so P has no derivative at zero.

Q is exactly sin(t) as a real-valued function, because sin 0=0. Its true derivative at zero is cos 0=1. The selected equality branch is constant and would give zero if differentiated in isolation. That branch does not describe the computation at any nonzero nearby input. The failure is in extending a single executed branch's local formula beyond its valid neighborhood, not in the sine derivative.

## 14. A fixed loop is a composition

At x=1, the primal sequence is `u₀=1,u₁=2,u₂=5`. The tangent sequence is `dot_u₀=1,dot_u₁=2u₀ dot_u₀=2,dot_u₂=2u₁ dot_u₁=8`.

Reverse with bar_u₂=1: `bar_u₁=2u₁=4`, then `bar_u₀=bar_u₁(2u₀)=8`. The two modes agree with the derivative of `(x²+1)²+1`, which is `4x(x²+1)` and equals eight at one.

A data-dependent stopping condition can change the number of compositions. Away from any switching boundary, a stable iteration count may permit the ordinary trace argument. At a boundary, the function's continuity or derivative may change, and the derivative of a selected finite trace does not by itself settle the whole program's derivative. It also does not automatically equal a derivative of an ideal converged solution.

## 15. Mode choice with a cost model

For ℝ⁵⁰⁰⁰→ℝ, a straightforward full gradient uses 5000 scalar forward seeds, with work O(5000T), versus one reverse seed and its required primal trace, with work O(T). The constants and practical timings are unspecified. One chosen JVP needs only one forward seed, hence O(T), even with 5000 inputs.

For ℝ²→ℝ⁵⁰⁰, the full Jacobian needs two forward seeds or 500 reverse seeds through the straightforward strategies. Its stored dense answer contains 1000 entries either way. A single reverse seed still supplies only one weighted output combination unless additional structure is used.

A saved scalar reverse tape takes storage proportional to its nodes and dependency occurrences, here O(T), in addition to the relevant program data. Forward mode can sometimes discard old pairs when they cease to be live, but a tutorial retaining every trace entry does not realize that memory saving. A large matrix kernel performs many arithmetic operations and handles large arrays; treating its node count as scalar work would invalidate the cost model.

## 16. Rounded reference values

The local output differs from the displayed value by approximately 0.000071455223084. That exceeds 10⁻¹² but is well within 0.0005, the maximum absolute error from rounding to the nearest three decimal places. The failed overly strict comparison therefore does not demonstrate an incorrect implementation.

Matching three decimal places is a presentation check. It neither verifies all intermediate values nor checks a derivative at all if only the output is compared. Analytical derivatives, seeded traces, domain cases, and negative controls test additional claims that this display cannot establish.

## 17. Independent oracle or shared omission?

AD and finite differences can agree because both differentiate the same wrong scalar objective. Their agreement establishes consistency with that expression, not fidelity to the stated source function.

At (2,5), the omitted output contribution is ln 2 and the omitted first derivative is 1/2. The wrong function has first partial five instead of 11/2. A separately written hand or analytical check against the stated full expression detects those differences. Comparing both methods only with a shared omitted expression does not.

To test accumulation, use a graph such as q=xy,L=q²+q and compare with the expanded derivative, or run the declared overwrite negative control at the source point. These checks target dependency handling directly, without treating training loss as evidence that every gradient contribution was included.

## 18. Finite differences and dual ε are different objects

If both displaced stored inputs collapse to two, their actual separation is zero. The audit must detect that and reject the stencil before division; two identical function arguments cannot supply the proposed secant. Reducing h further keeps or worsens the collapse. A representable step and a suitable accuracy analysis are needed instead.

The formal ε in a dual number has no numerical size and is never added to a float as a tiny perturbation. It names the second slot of an algebra with ε²=0. Forward AD computes with the primal and tangent slots using derivative rules, so changing an external finite-difference step does not change that algebra or its mathematical result. Its own arithmetic remains subject to floating-point rounding and representation limits.

[Exercises](EXERCISES.md) · [Tutorial](TUTORIAL.md) · [Recreation guide](README.md)
