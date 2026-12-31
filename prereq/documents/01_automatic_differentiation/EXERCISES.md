# Exercises: automatic differentiation through two modes

Read the [tutorial](TUTORIAL.md), then work by hand before using the recreation or [solutions](SOLUTIONS.md). Give exact expressions before decimal approximations. Unless stated otherwise, use radians and column input gradients. Problems using the source function refer to `f(x₁,x₂)=ln(x₁)+x₁x₂−sin(x₂)` at (2,5).

1. **Domain and primal trace.** State the real domain of f. Compute the seven primal trace values using the tutorial's node labels. Which two inputs have multiple downstream uses? Explain why subtracting sin 5 increases the output at this point.

2. **Formal dual algebra.** Calculate `(3+2ε)(4−ε)` under ε²=0. Find the inverse of 3+2ε and verify it by multiplication. Explain why ε itself has no inverse and why treating ε as an ordinary nonzero real number would be inconsistent.

3. **A new forward composition.** Evaluate the value/tangent pair for `h(a)=ln(a²+1)` at a=2 with input tangent −3. Show the square, addition, and logarithm pairs. Verify the tangent through a direct derivative and state the function's real domain.

4. **Second coordinate direction.** For the source function, seed direction (0,1). Write every intermediate tangent from v1 through v5. Explain why the logarithm tangent is zero even though the logarithm value is not zero.

5. **A mixed direction is not a full gradient.** Seed the source function with direction (2,−1). Find the final tangent and its unit-direction counterpart. Explain why that single result cannot, on its own, determine both partial derivatives.

6. **Tuple syntax versus pair arithmetic.** A Python programmer evaluates `(2.0,1.0)+(3.0,0.0)` and expects a dual sum. What value does ordinary Python produce? What should a dual-addition helper produce? State the four scalar multiplications or additions required by the dual product rule instead of treating tuple multiplication as that rule.

7. **A reversed output request.** At the source point, seed the reverse pass with −2. Find the final adjoints of v4, v3, v2, v1, x₁, and x₂. Does this change the primal output? Explain why reusing previously populated adjoint buffers would answer a different request.

8. **Zero derivative through cancellation.** Move the source point to (1,0). Calculate the value, gradient, and forward tangent for direction (1,1). Account separately for the two contributions to the x₂ derivative. Does its zero total justify deleting the x₂ leaf or either path from a reusable implementation?

9. **A vector output and the transpose identity.** Let `G(x,y)=(ln x+xy−sin y, x²+y)` for x>0. At (2,5), calculate its Jacobian and shape. Find the JVP for d=(1,−2) and the reverse sensitivity for w=(3,−1). Verify `wᵀ(J_G d)=(J_Gᵀw)ᵀd`. Identify the scalar output combination differentiated by the reverse request.

10. **An overwrite bug with repeated arguments.** Let q=xy, s=q*q, and L=s+q at x=2,y=3. Compute the correct forward values and reverse input gradient. A faulty backward pass uses assignment instead of addition for every contribution. It first processes L, assigning one to s and q, then processes s, assigning `bar_s*q` to q for each of its two parent occurrences, and finally processes q. Calculate its wrong input gradient. Explain the two kinds of shared contribution it loses.

11. **Real domain and representation limits.** Should real-valued log-based AD accept x₁=0 or x₁=−2? A positive float x₁=10⁻³²⁰ can have a finite logarithm but a reciprocal exceeding the largest finite float. Distinguish that failure from an invalid real logarithm domain. At x₁=10⁻⁶, why is a coordinate central-difference step h=10⁻⁵ invalid even though the unperturbed function is defined?

12. **A declared numerical comparison.** Use `atol=10⁻⁸` and `rtol=10⁻⁷`, with allowance `atol+rtol max(|a|,|b|)`. Decide whether analytical a=5.5 and numerical b=5.5000002 pass. Then compare a=0 and b=4×10⁻⁹, first with both terms and then with atol=0. Explain why a comparison passing at these two coordinates is not a proof that a whole AD engine is correct.

13. **Two branch traps.** Program P returns t² for t≥0 and −t otherwise. What derivative does its selected arithmetic branch suggest at zero, and does P actually have a derivative there? Program Q returns zero when t equals zero and sin(t) otherwise. Identify Q's mathematical function and true derivative at zero. Why does blindly differentiating its executed constant branch fail even though Q's function is smooth?

14. **A fixed loop is a composition.** Set u₀=x and perform exactly two updates `u_(k+1)=u_k²+1`. At x=1, compute all primal and tangent values for input tangent one. Independently reverse the two updates. What mathematical issue must be revisited if the program instead stops when u exceeds a threshold, so the iteration count can change with x?

15. **Mode choice with a cost model.** Assume bounded-cost scalar primitives and a trace whose value and dependency count is proportional to T. For a map ℝ⁵⁰⁰⁰→ℝ, compare straightforward scalar-seed work to obtain a full gradient in forward and reverse modes. How much work is needed for just one JVP? Repeat the full-Jacobian seed-count comparison for a map ℝ²→ℝ⁵⁰⁰. State the extra storage cost of recording a reverse tape and why a large matrix kernel cannot be counted as a constant-cost scalar node.

16. **Rounded reference values.** The source's displayed final output is 11.652. A local calculation produces approximately 11.652071455223084. Does failure of an absolute 10⁻¹² comparison show the implementation is wrong? Give the absolute allowance associated with rounding to the nearest three decimal places, and explain why matching that display alone is still a weak derivative test.

17. **Independent oracle or shared omission?** An AD implementation accidentally evaluates `x₁x₂−sin(x₂)`, omitting the logarithm. Its numerical audit uses the same incorrect forward expression. Explain why their derivatives can agree perfectly. At (2,5), find the missing contribution to the output and first partial derivative. Describe one check that detects the wrong objective and one check that detects the overwrite bug without relying on training loss.

18. **Finite differences and dual ε are different objects.** In a real central difference at x₁=2, an extremely small positive h can make both stored values `2+h` and `2−h` equal 2. What must the audit do before dividing by their separation? Would reducing h further repair this? Explain why choosing a different numerical h does not change the formal ε²=0 rule or the forward AD result.

## Advancement check

Explain at least one complete trace without the solutions open. Then change a seed, domain, or sharing relation and predict the consequence before executing anything. You should be able to identify which comparison is a mathematical identity, which checks one implementation, and which only checks rounded presentation.

[Worked solutions](SOLUTIONS.md) · [Tutorial](TUTORIAL.md) · [Recreation guide](README.md)
