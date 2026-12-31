# Math 3A: From a change to a gradient

> **Level:** 101. Assumes substitution, signed arithmetic, fractions and squares from [Arithmetic 1A](00_math_foundations_1a_arithmetic.md). No calculus, eigenvalues or Jacobians required.
> **Goal:** Explain and reconstruct a local rate and one smooth loss update.
> **Code:** [change_to_gradient.py](../code/math/change_to_gradient.py), [tests](../code/math/test_change_to_gradient.py) · notebook: [notebooks/nb00m_3a_change_to_gradient.ipynb](../notebooks/nb00m_3a_change_to_gradient.ipynb).
> **Time:** Several short sittings; stop at each explanation check.

This companion repairs a local prerequisite gap between [NN1A](00_nn_foundations_1a_prediction_and_update.md) and smooth learning. It does not change the whole-course study order. Read each small step until you can explain its calculation, then continue. Run the labelled commands from the repository root with the existing Python environment. They use CPU arithmetic, print only and require no downloads. Rational fractions in the output are exact; decimal equivalents in prose name the same numbers.

Reasoning adapted from preserved [039: derivatives as local linear maps](../prereq/lessons/05_calculus/039_derivatives_as_local_linear_maps.md) and [045: multivariable derivatives and Jacobians](../prereq/lessons/05_calculus/045_multivariable_derivatives_and_jacobians.md). These are deeper return references, not entry prerequisites. We derive a square remainder and a two-input remainder here, without requiring their full linear-algebra machinery.

**Optional visual companion:** [Change Lab](../interactive/change-lab/change-lab.html) connects change and slope to B.2–B.9, held-fixed inputs to B.10–B.11, and a deliberate learning step to B.12. Open `interactive/change-lab/change-lab.html` from your local checkout in a browser. On GitHub, follow the link and use **Download raw file**, then open the saved HTML. It works offline with JavaScript enabled; no server or installation is needed. Use it alongside the calculations and explanation checks below. Its page progress is temporary and does not count toward lesson completion.

## 🔬 Do: record a prediction before reading the results

Question: does a locally downhill move guarantee a lower loss? **Prediction: ____** Write it in your log before continuing. The metric is actual loss after a step. Learning rate is the controlled variable; keep the initial parameters fixed. Variance source: none in these deterministic exact rational checks; approximation error is separate from stochastic variance. A larger resulting loss would falsify the claim that every positive rate succeeds. Record your own result and explanation under `work/day0/math_foundations_3a_change_to_gradient/`. The runnable experiments below test finite examples; they do not prove a general theorem about arbitrary losses. Start by checking the starting outputs, then return to the loss experiment in B.12.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/change_to_gradient.py --unit values
```

```text
old input=2 output= 7
new input=5 output= 13
```

> **Mental model:** A derivative predicts movement near a starting point. You still need the starting output to predict a destination, and you still need a step policy to change parameters.

## B.1 Old and new values

**Goal.** Identify old and new inputs and outputs for one rule.

> **Mental model:** A rule is a machine: an input goes in, its assigned output comes out. Keep the two labels attached.

**Prerequisites.** You can substitute a number into a formula and multiply before adding. Review [Arithmetic 1A](00_math_foundations_1a_arithmetic.md) if substitution or signed arithmetic is unfamiliar.

A function is a rule with allowed inputs and one assigned output for each allowed input. We name the rule $f$. Writing $f(x)$ means apply the rule to the input named $x$; it does not mean multiply $f$ by $x$. Begin with dimensionless numbers, which have no physical units attached. Here the rule is $f(x)=2x+3$. We say “f of x equals two times x plus three.” An old input is the starting value; a new input is the ending value. These names describe the order of our comparison, not the age of the measurements.

**Worked calculation.** At the old input $x=2$, multiply first: $2\times2=4$. Add the fixed term: $4+3=7$. At the new input $x=5$, multiplication gives $2\times5=10$, then addition gives $10+3=13$. The graph points are ordered pairs $(2,7)$ and $(5,13)$. In each pair the input comes first. An output is a value of the rule; it is not yet a change. Keeping the four quantities separate prevents the common mistake of calling thirteen the amount gained. We will subtract the old output from the new output in the next step. Both inputs are allowed here because this polynomial rule is defined for every real number.

**Boundary case.** Using the same input twice gives the same output for this rule. Calling one “new” does not force a numerical difference.

**Runnable check.** Predict the printed quantities first. This calculation checks the worked example. The exercise uses different inputs; its explained solution stays hidden until your attempt.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/change_to_gradient.py --unit values
```

```text
old input=2 output= 7
new input=5 output= 13
```

**Changed-input exercise.** Evaluate this rule at old input -1 and new input 1. Keep input and output labels.

<details><summary>Explained solution — open after an attempt</summary>
Old output: 2(-1)+3=-2+3=1. New output: 2(1)+3=2+3=5. The ordered pairs are (-1,1) and (1,5).
</details>

For terminal reading, reveal the explanation only after your attempt with `OMP_NUM_THREADS=4 .venv/bin/python -B code/math/change_to_gradient.py --solution values`. This prints only; it is an optional manual reveal, outside the reader’s run blocks.

**Ready for the next step?** Explain why (2,7) and (7,2) describe different assignments. A matching printed number alone does not satisfy this check. Reconstruct the steps and state their assumptions from memory.

**Next step.** Continue to B.2.

## B.2 Signed changes

**Goal.** Calculate signed input and output changes in a declared order.

> **Mental model:** A change is a signed journey from a starting value to an ending value. A destination is not a distance travelled.

**Prerequisites.** Use the old and new input/output labels from B.1.

A change is new minus old. Its sign tells us the direction of the comparison. The capital Greek letter $\Delta$, delta, names a finite change. It is not a multiplication factor. Write $\Delta x=x_{\mathrm{new}}-x_{\mathrm{old}}$. We say “delta x equals new x minus old x.” The subscripts are labels: old and new identify which value we mean. Write $\Delta f=f(x_{\mathrm{new}})-f(x_{\mathrm{old}})$. We say “delta f equals the new output minus the old output.”

**Worked calculation.** For the points from B.1, $\Delta x=5-2=3$ and $\Delta f=13-7=6$. The input increases by three and the output increases by six. To reverse the comparison, the old input becomes five and the new input becomes two. Now $\Delta x=2-5=-3$ and $\Delta f=7-13=-6$. Both signs reverse because both subtractions reverse. A negative change does not mean the ending value is negative: the reversed ending output is still seven. We separate position from movement just as a bank balance can remain positive after a withdrawal. We can recover a new value by adding its change to its old value: $7+6=13$. The change records movement; the old value supplies the starting location.

**Boundary case.** Equal old and new values give zero change. A function can also have zero output change with unequal inputs: squaring -1 and 1 gives the same output.

**Runnable check.** Predict the printed quantities first. This calculation checks the worked example. The exercise uses different inputs; its explained solution stays hidden until your attempt.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/change_to_gradient.py --unit changes
```

```text
forward changes= 3 6
reverse changes= -3 -6
```

**Changed-input exercise.** Reverse the practice points from B.1, starting at 1 and ending at -1. Calculate both changes.

<details><summary>Explained solution — open after an attempt</summary>
Input change: -1-1=-2. Output change: 1-5=-4. The negative signs describe a decrease, although the ending output 1 is positive.
</details>

For terminal reading, reveal the explanation only after your attempt with `OMP_NUM_THREADS=4 .venv/bin/python -B code/math/change_to_gradient.py --solution changes`. This prints only; it is an optional manual reveal, outside the reader’s run blocks.

**Ready for the next step?** Explain why an output value and an output change need different names. A matching printed number alone does not satisfy this check. Reconstruct the steps and state their assumptions from memory.

**Next step.** Continue to B.3.

## B.3 Average rate and units

**Goal.** Calculate an average rate and explain its units and permitted denominator.

> **Mental model:** A rate is output movement per unit of input movement. Both movements need the same comparison order.

**Prerequisites.** You can calculate signed changes and divide signed numbers. A denominator is the number below a fraction bar.

An average rate compares an output change with the input change that produced it. Write $r=\Delta f/\Delta x$, with $\Delta x\ne0$. We say “r equals delta f divided by delta x, provided delta x is not zero.” The symbol $\ne$ means “is not equal to.” This rate describes the whole interval between two inputs; it need not describe every smaller interval inside it. Division answers how much output change accompanies one unit of input change on average.

**Worked calculation.** Here $r=6/3=2$. The reversed comparison gives $(-6)/(-3)=2$ as well, because dividing two negative numbers gives a positive number. In general reversing both distinct endpoints negates numerator and denominator, so the quotient stays unchanged. Reversing just one subtraction changes the sign incorrectly. If the input is time in seconds and the output is position in metres, the rate has metres per second units. The coefficient two then carries those units and the constant three carries metres. Multiplying a rate by an input change returns output-change units: two metres per second times three seconds is six metres. Units are part of the statement, not decorations. An average rate can be negative when the output falls as the input rises; nothing in division requires growth.

**Boundary case.** If the endpoints have the same input, the denominator is zero. Even a zero numerator does not define 0/0. Do not invent a rate for that comparison.

**Runnable check.** Predict the printed quantities first. This calculation checks the worked example. The exercise uses different inputs; its explained solution stays hidden until your attempt.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/change_to_gradient.py --unit rate
```

```text
rates= 2.0 2.0
```

**Changed-input exercise.** A position falls from 10 metres to 4 metres while time rises from 1 second to 3 seconds. Calculate and read the rate with units.

<details><summary>Explained solution — open after an attempt</summary>
Output change is 4-10=-6 metres; input change is 3-1=2 seconds. The rate is -6/2=-3 metres per second. Position falls three metres per additional second on average.
</details>

For terminal reading, reveal the explanation only after your attempt with `OMP_NUM_THREADS=4 .venv/bin/python -B code/math/change_to_gradient.py --solution rate`. This prints only; it is an optional manual reveal, outside the reader’s run blocks.

**Ready for the next step?** Explain why reversing both endpoints preserves a rate but zero input change forbids division. A matching printed number alone does not satisfy this check. Reconstruct the steps and state their assumptions from memory.

**Next step.** Continue to B.4.

## B.4 Constant and changing slope

**Goal.** Distinguish constant slope from interval-dependent slope.

> **Mental model:** A line spends the same output change on each equal input step; a square can spend different amounts in different places.

**Prerequisites.** Average rate and substitution are familiar. A square $x^2$ means $x$ multiplied by itself.

A slope is a rate of output change against input change. A constant slope stays the same over every interval of distinct inputs. A changing slope depends on where or how far we move. Write $g(x)=x^2$. We say “g of x equals x squared.” The letter $g$ names a different rule from $f(x)=2x+3$; compare the rules without mixing their outputs.

**Worked calculation.** For the straight-line rule from two to three, the outputs are seven and nine, so the rate is $(9-7)/(3-2)=2/1=2$. From three to four its outputs are nine and eleven, giving $(11-9)/(4-3)=2$. For the square rule from two to three, the outputs are four and nine, giving $(9-4)/(3-2)=5$. From three to four, the outputs are nine and sixteen, giving $(16-9)/(4-3)=7$. Equal input changes can produce different output changes. For a line this is exact for every interval: $[2(a+h)+3]-[2a+3]=2h$, where $a$ is an old input and $h$ its nonzero increment. Dividing by $h$ gives two. The fixed offset cancels. For the square we cannot infer a constant rate from one interval. A local slope will require asking what happens on smaller intervals around one chosen input.

**Boundary case.** The constant rule $c(x)=5$ has rate zero on any two distinct inputs. Zero slope does not mean zero output.

**Runnable check.** Predict the printed quantities first. This calculation checks the worked example. The exercise uses different inputs; its explained solution stays hidden until your attempt.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/change_to_gradient.py --unit slope
```

```text
line rates= 2.0 2.0
square rates= 5.0 7.0
```

**Changed-input exercise.** Find the square rule rates from 0 to 1 and from 1 to 2.

<details><summary>Explained solution — open after an attempt</summary>
Outputs are 0,1,4. The first rate is (1-0)/(1-0)=1; the second is (4-1)/(2-1)=3. The interval location matters even though both widths are one.
</details>

For terminal reading, reveal the explanation only after your attempt with `OMP_NUM_THREADS=4 .venv/bin/python -B code/math/change_to_gradient.py --solution slope`. This prints only; it is an optional manual reveal, outside the reader’s run blocks.

**Ready for the next step?** Explain why a single rate observation cannot establish a constant slope. A matching printed number alone does not satisfy this check. Reconstruct the steps and state their assumptions from memory.

**Next step.** Continue to B.5.

## B.5 Nearby inputs and finite evidence

**Goal.** Compute nearby square-rule rates and state the limits of finite evidence.

> **Mental model:** Smaller comparisons zoom in around one fixed starting input. Zooming on one side alone can miss the other side.

**Prerequisites.** You can form a rate for the square rule. An increment is a signed input change.

From here onward, name the square rule $f(x)=x^2$. This replaces the line rule previously named f; the new name will stay fixed through B.8. We say “f of x equals x squared.” Fix the old input at three. Name its increment $h$, so the new input is $3+h$. We say “three plus h.” Positive $h$ examines the right side of three; negative $h$ examines the left side. Nearby means the magnitude of $h$ is small. Magnitude, written $|h|$, is distance from zero without a sign. We say “absolute value of h.” Both sides matter when the rule permits both.

**Worked calculation.** With $h=1/2$, the new input is $7/2$ and its square is $49/4$. The old output is nine, or $36/4$. The change is $13/4$. Divide by $1/2$, equivalently multiply by two: the quotient is $13/2=6.5$. With $h=1/4$, the new square is $169/16$, minus $144/16$ gives $25/16$; division by $1/4$ gives $25/4=6.25$. With $h=-1/4$, the square is $121/16$, the change is $-23/16$, and division by $-1/4$ gives $23/4=5.75$. These quotients suggest a common value near six, approached from opposite sides. A finite list only checks those increments. It cannot prove what every untested increment does. We need an algebraic identity to control all permitted small increments, rather than naming the smallest sampled increment the derivative.

**Boundary case.** There is no smallest positive real increment: halving any positive one gives another. In floating-point code tiny additions may round back to the old input; exact rational examples avoid that numerical issue here.

**Runnable check.** Predict the printed quantities first. This calculation checks the worked example. The exercise uses different inputs; its explained solution stays hidden until your attempt.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/change_to_gradient.py --unit nearby
```

```text
h= 1/2 quotient= 13/2
h= 1/4 quotient= 25/4
h= -1/4 quotient= 23/4
```

**Changed-input exercise.** At three, use h=1/8 and calculate the square difference quotient.

<details><summary>Explained solution — open after an attempt</summary>
New input 25/8 has square 625/64. Subtract 9=576/64 to get 49/64; divide by 1/8 to get 49/8=6.125. This is another finite observation, not a proof.
</details>

For terminal reading, reveal the explanation only after your attempt with `OMP_NUM_THREADS=4 .venv/bin/python -B code/math/change_to_gradient.py --solution nearby`. This prints only; it is an optional manual reveal, outside the reader’s run blocks.

**Ready for the next step?** Explain what the three samples suggest and what they cannot prove. A matching printed number alone does not satisfy this check. Reconstruct the steps and state their assumptions from memory.

**Next step.** Continue to B.6.

## B.6 What approaching a value means

**Goal.** Explain a limit through permitted inputs, requested accuracy and choice order.

> **Mental model:** A limit is a promise about every sufficiently near permitted input. Samples are spot checks of that promise.

**Prerequisites.** You know a signed increment and its magnitude. You can distinguish a sample from a general claim.

**First: domain.** A domain is the set of inputs a rule permits. Our square rule permits all real inputs. A rule defined only for nonnegative inputs would have a different domain.

**Second: permitted nearby inputs.** With our fixed base three, the new input is three plus h. Both positive and negative small h remain in this domain. Exclude h=0 only when evaluating the quotient; the function itself is defined at the base.

**Third: approaching.** A limit describes a value approached as allowed nonzero increments become small. The notation $h\to0$ means “h approaches zero.” It does not instruct us to divide by zero or require that a finite increment becomes literally zero.

**Worked calculation.** Consider the expression $6+h$. Its distance from six is $|(6+h)-6|=|h|$, because the sixes cancel. So any bound on the input increment's magnitude is also a bound on this expression's error from six.

**Fourth: tolerance.** An error tolerance is a requested positive bound on that distance. It concerns the expression value, not whether the old function output equals zero. Request $1/100$ accuracy from six. For example, h=-1/200 has error 1/200, which is strictly below 1/100.

**Fifth: choice order.** First someone requests the positive tolerance. Then we choose a permitted input-distance bound, also $1/100$ in this example. Every nonzero increment with magnitude strictly below that bound gives error strictly below the tolerance. We say “the limit of six plus h as h approaches zero is six.” The order matters: choose the input bound after the requested output tolerance and before the actual nearby input is supplied. The identity works for any positive tolerance, so it controls every permitted increment in its chosen range, not merely the examples. This is the reasoning that a formal limit definition packages into symbols in Math 3. Here we keep the roles separate before introducing that formal notation.

**Boundary case.** If the domain permits only x>=3, there are no negative increments at three. A right-side limit is then a different statement from a two-sided interior derivative. State permitted inputs first.

**Runnable check.** Predict the printed quantities first. This calculation checks the worked example. The exercise uses different inputs; its explained solution stays hidden until your attempt.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/change_to_gradient.py --unit limit
```

```text
error= 1/200
below tolerance= True
```

**Changed-input exercise.** For tolerance 1/1000, choose an increment bound for 6+h. Is h=-1/2000 allowed by your bound?

<details><summary>Explained solution — open after an attempt</summary>
Choose magnitude bound 1/1000. The increment has magnitude 1/2000, strictly less than 1/1000, so its expression error is 1/2000 and meets the requested tolerance. Equality with the bound would not meet a strict inequality.
</details>

For terminal reading, reveal the explanation only after your attempt with `OMP_NUM_THREADS=4 .venv/bin/python -B code/math/change_to_gradient.py --solution limit`. This prints only; it is an optional manual reveal, outside the reader’s run blocks.

**Ready for the next step?** Explain domain, tolerance and choice order without quoting a definition from memory. A matching printed number alone does not satisfy this check. Reconstruct the steps and state their assumptions from memory.

**Next step.** Continue to B.7.

## B.7 Derive a limiting rate by expansion

**Goal.** Derive the square derivative by exact expansion and a limit.

> **Mental model:** A derivative is the common rate revealed by zooming from both permitted sides. Expansion explains why the rate settles.

**Prerequisites.** Use B.5 rates and B.6 limits. Distributing multiplication over addition is the only algebraic rule needed.

An interior input permits sufficiently small input moves on either side within the domain. A derivative there is a finite common limit of the difference quotient from both sides. Write $f'(a)=\lim_{h\to0}[f(a+h)-f(a)]/h$ for nonzero permitted $h$. We say “f prime at a equals the limit, as h approaches zero, of f of a plus h minus f of a, divided by h.” The letter $a$ names the fixed starting input; the prime names a derivative, not another factor. The word “interior” means sufficiently small inputs on either side are in the domain.

**Worked calculation.** For the square rule at three, $(3+h)^2=(3+h)(3+h)=9+3h+3h+h^2=9+6h+h^2$. Subtract the old output nine to get $6h+h^2$. Since $h\ne0$, division gives $(6h+h^2)/h=6+h$. B.6 proves this tends to six. Thus $f'(3)=6$. At a general real $a$, the same multiplication gives $a^2+ah+ah+h^2=a^2+2ah+h^2$. Subtract $a^2$ and divide by nonzero $h$ to get $2a+h$, whose limit is $2a$. This derives the square derivative without assuming a memorized power rule. The derivative at one input is a number; the derivative function assigns that number at each input where the limit exists. A finite quotient equals the derivative only for special rules or increments, not by definition.

**Boundary case.** At a=0 the square derivative is zero, although finite quotients equal h and are nonzero for h!=0. Do not replace a limiting statement with an exact finite-rate statement.

**Runnable check.** Predict the printed quantities first. This calculation checks the worked example. The exercise uses different inputs; its explained solution stays hidden until your attempt.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/change_to_gradient.py --unit derivative
```

```text
quotient at 3= 25/4
derivative at 3= 6
```

**Changed-input exercise.** Derive the square derivative at a=-2; calculate the quotient for h=1/10.

<details><summary>Explained solution — open after an attempt</summary>
Expansion gives (-2+h)^2=4-4h+h². The quotient is -4+h, so its limit is -4. At 1/10 it equals -39/10, not -4.
</details>

For terminal reading, reveal the explanation only after your attempt with `OMP_NUM_THREADS=4 .venv/bin/python -B code/math/change_to_gradient.py --solution derivative`. This prints only; it is an optional manual reveal, outside the reader’s run blocks.

**Ready for the next step?** Explain the exact place where division needs h nonzero and where the limit enters. A matching printed number alone does not satisfy this check. Reconstruct the steps and state their assumptions from memory.

**Next step.** Continue to B.8.

## B.8 Predict a change, then a new output

**Goal.** Predict an output change, recover the new output and measure error.

> **Mental model:** The slope predicts a short movement. Add that movement to the starting output to predict the destination.

**Prerequisites.** You can derive the square derivative and recover a new value from an old value plus change.

The derivative predicts the leading output change by multiplying the slope by the input increment. Write $p=f'(a)h$. We say “p equals f prime at a times h.” The letter $p$ names a predicted change. Write $\widehat f_{\mathrm{new}}=f(a)+p$. We say “predicted new output equals old output plus predicted change.” The hat marks a prediction. Approximation error, $e$, will mean actual minus predicted, with a sign; it is not rounding error in this exact calculation.

**Worked calculation.** At three the old square output is nine. For $h=1/4$, the predicted change is $6(1/4)=3/2$. The predicted new output is $9+3/2=21/2=168/16$. Actual output is $(13/4)^2=169/16$. Thus $e=169/16-168/16=1/16$. Expansion from B.7 gives the exact output $9+6h+h^2$, whereas prediction is $9+6h$. Subtracting these gives $e=h^2$ for every real increment. This identity establishes the error, instead of merely observing an apparent pattern. Halving the increment quarters this square error, because $(h/2)^2=h^2/4$. Meanwhile predicted change halves. A slope predicts movement, and the old output converts that movement to a destination. Losing the old output would confuse those two objects. Negative increments still have positive square error.

**Boundary case.** At h=1 the prediction is 15 and actual output 16; the error is 1. A local approximation need not be accurate for a large move. At h=0 the output prediction works exactly even though the difference quotient is undefined.

**Runnable check.** Predict the printed quantities first. This calculation checks the worked example. The exercise uses different inputs; its explained solution stays hidden until your attempt.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/change_to_gradient.py --unit prediction
```

```text
predicted change= 3/2 output= 21/2 actual= 169/16 error= 1/16
```

**Changed-input exercise.** At a=-2 and h=1/10, calculate predicted change, predicted output, actual output and error.

<details><summary>Explained solution — open after an attempt</summary>
Slope -4 times 1/10 gives -2/5. Add old output 4 to obtain 18/5=360/100. Actual (-19/10)²=361/100. Error is 1/100=h².
</details>

For terminal reading, reveal the explanation only after your attempt with `OMP_NUM_THREADS=4 .venv/bin/python -B code/math/change_to_gradient.py --solution prediction`. This prints only; it is an optional manual reveal, outside the reader’s run blocks.

**Ready for the next step?** Explain why the predicted change -2/5 is not the predicted output. A matching printed number alone does not satisfy this check. Reconstruct the steps and state their assumptions from memory.

**Next step.** Continue to B.9.

## B.9 A corner and a misleading symmetric check

**Goal.** Explain why a corner defeats an ordinary derivative even when symmetric checks give zero.

> **Mental model:** At a corner, the two sides demand different slopes. A symmetric comparison can cancel the very disagreement we need to see.

**Prerequisites.** Two-sided limits require compatible slopes from both sides; magnitude ignores sign.

Consider $f(x)=|x|$, the distance of input x from zero. It returns x when x is positive and -x when x is negative. We say “f of x equals absolute value of x.” At zero, the old output is zero. The ordinary difference quotient is $|h|/h$ for nonzero h. For positive h it equals one; for negative h it equals minus one. These incompatible limiting values create a corner rather than one derivative.

**Worked calculation.** At h=1/4, output change is 1/4, divided by 1/4 gives one. At h=-1/4, output change is again 1/4, divided by -1/4 gives minus one. Smaller magnitudes do not repair that conflict. A different instrument compares two endpoints around the centre: $s(h)=[f(h)-f(-h)]/(2h)$. We say “s of h equals f of h minus f of minus h, divided by two h.” This is a symmetric finite quotient. Here both endpoint outputs equal |h|. Their difference is zero, so s(h)=0 for every nonzero h. The symmetric instrument hides the corner because equal heights cancel. It is not the ordinary one-point derivative definition. This is why a derivative checker must state which quotient it computes and cannot certify differentiability from finite agreement. The ordinary quotient directly reveals the incompatible sides even when every symmetric sample looks reassuring.

**Boundary case.** Away from zero, sufficiently small changes stay on one side: at x=2 the absolute-value rule is locally x and its slope is one. A corner at one input does not make derivatives fail everywhere.

**Runnable check.** Predict the printed quantities first. This calculation checks the worked example. The exercise uses different inputs; its explained solution stays hidden until your attempt.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/change_to_gradient.py --unit corner
```

```text
h= 1/4 ordinary= 1 symmetric= 0
h= -1/4 ordinary= -1 symmetric= 0
```

**Changed-input exercise.** For f(x)=2|x| at zero and h=±1/8, find both ordinary quotients and the symmetric quotient.

<details><summary>Explained solution — open after an attempt</summary>
Outputs at both endpoints are 1/4. Dividing by 1/8 gives 2; dividing by -1/8 gives -2. Symmetric numerator is zero so the symmetric quotient is zero. No common ordinary derivative exists.
</details>

For terminal reading, reveal the explanation only after your attempt with `OMP_NUM_THREADS=4 .venv/bin/python -B code/math/change_to_gradient.py --solution corner`. This prints only; it is an optional manual reveal, outside the reader’s run blocks.

**Ready for the next step?** Explain how a zero symmetric quotient can coexist with an absent derivative. A matching printed number alone does not satisfy this check. Reconstruct the steps and state their assumptions from memory.

**Next step.** Continue to B.10.

## B.10 Hold one of two inputs fixed

**Goal.** Derive each partial by changing one coordinate and holding the other fixed.

> **Mental model:** Hold one knob still while turning the other. The unchanged knob keeps its original setting.

**Prerequisites.** Use the square expansion, constant slopes and limits. An ordered pair lists an x input first and a y input second.

A two-input function takes an ordered pair and returns one output. Use $f(x,y)=x^2+3y$ with all real pairs permitted. Here both inputs and the output are dimensionless numbers. We say “f of x comma y equals x squared plus three times y.” To isolate x's effect, change x while keeping y at its original value. Holding fixed does not mean replacing it with zero. A partial derivative is the ordinary derivative of this restricted one-input rule. The symbol $\partial$ is read “partial.”

**Worked calculation.** At (2,1), output is $2^2+3(1)=4+3=7$. Hold y=1. At x=2+h the output is $(2+h)^2+3=4+4h+h^2+3=7+4h+h^2$. Subtract seven and divide by nonzero h to get $4+h$, whose limit is four. Write $\partial f/\partial x(2,1)=4$. We say “partial derivative of f with respect to x at two comma one equals four.” Now hold x=2 and move y to 1+k, where k is the y increment. Output becomes $4+3(1+k)=7+3k$. Subtract seven and divide by nonzero k to get three exactly. Thus $\partial f/\partial y(2,1)=3$. We say “partial derivative of f with respect to y equals three.” The rates have output units per respective input unit. They come from two different controlled experiments. We have not yet justified combining simultaneous moves merely by listing these rates.

**Boundary case.** If y is fixed at zero instead of one, the old output becomes four, describing a different experiment. Here the x slope happens to agree; that coincidence does not justify changing what “fixed” means.

**Runnable check.** Predict the printed quantities first. This calculation checks the worked example. The exercise uses different inputs; its explained solution stays hidden until your attempt.

This check uses $h=k=1/10$ in the two separate held-fixed comparisons. The x quotient is $4+1/10=41/10$; the y quotient remains three.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/change_to_gradient.py --unit partials
```

```text
base= 7 x quotient= 41/10 y quotient= 3
```

**Changed-input exercise.** For g(x,y)=x²+5y at (3,2), derive the two partials and old output.

<details><summary>Explained solution — open after an attempt</summary>
Output 9+10=19. Holding y=2 gives change 6h+h², quotient 6+h, limit 6. Holding x=3 gives change 5k, quotient 5, limit 5.
</details>

For terminal reading, reveal the explanation only after your attempt with `OMP_NUM_THREADS=4 .venv/bin/python -B code/math/change_to_gradient.py --solution partials`. This prints only; it is an optional manual reveal, outside the reader’s run blocks.

**Ready for the next step?** Explain why each partial changes one coordinate and leaves the other at its original value. A matching printed number alone does not satisfy this check. Reconstruct the steps and state their assumptions from memory.

**Next step.** Continue to B.11.

## B.11 Collect rates and predict a joint change

**Goal.** Collect rates in coordinate order and justify one joint prediction by expansion.

> **Mental model:** Put each knob’s rate in its declared slot. Then pair each slot with its own proposed movement; check the combined move by expansion.

**Prerequisites.** You can derive both partials. An ordered list keeps quantities in a declared coordinate order.

A scalar output is one number. A gradient collects that output's partial derivatives in coordinate order. Here the order is (x,y). Write $\nabla f(2,1)=(4,3)$. We say “gradient of f at two comma one is the ordered pair four comma three.” Nabla, $\nabla$, names the gradient. It is a list of rates, not new parameter values. Name the simultaneous increments h for x and k for y. The candidate change prediction is $p=4h+3k$. We say “predicted change equals four h plus three k.” Pair each rate with its own coordinate increment; reversed order changes the calculation.

**Worked calculation.** First make the prediction. Take h=0.1=1/10 and k=-0.2=-1/5. The two predicted contributions are 4/10=0.4 and -3/5=-0.6. Adding gives p=-1/5=-0.2.

**Then justify simultaneous changes.** Expansion independently checks the joint claim: $f(2+h,1+k)=(2+h)^2+3(1+k)=7+4h+3k+h^2$. Therefore actual change is p+h²=-20/100+1/100=-19/100=-0.19.

**Finally recover the output.** Predicted new output is 7-0.2=6.8; actual output is 6.81; error is 0.01. This exact identity holds for every real h,k, so we did not assume that partials alone prove a reliable joint approximation. When both increments approach zero, the error h² approaches zero faster than the magnitude of h: for nonzero h, h²/|h|=|h|. If h is zero, the remainder is already zero for any k. The exact expansion verifies this particular joint prediction across all permitted increments. It does not establish that every function with partials has a joint model. More precise error-relative-to-joint-distance definitions belong to source 045.

**Boundary case.** Partials can exist without a valid joint model. For q=xy/(x²+y²), defined as zero at (0,0), either axis gives zero, but x=y!=0 gives 1/2. Moving together along x=y keeps the output at 1/2 however close we get to the origin, instead of approaching the origin output zero. Thus axis checks miss the failure to approach the base value; see source 045 for deeper reasoning.

**Runnable check.** Predict the printed quantities first. This calculation checks the worked example. The exercise uses different inputs; its explained solution stays hidden until your attempt.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/change_to_gradient.py --unit gradient
```

```text
predicted change= -1/5 actual change= -19/100 new output= 681/100 error= 1/100
```

**Changed-input exercise.** Use the same base but h=-1/10, k=1/5. Find predicted and actual changes and new output.

<details><summary>Explained solution — open after an attempt</summary>
Prediction -4/10+3/5=1/5. Actual change is 1/5+1/100=21/100; actual output is 721/100=7.21. The error remains 1/100.
</details>

For terminal reading, reveal the explanation only after your attempt with `OMP_NUM_THREADS=4 .venv/bin/python -B code/math/change_to_gradient.py --solution gradient`. This prints only; it is an optional manual reveal, outside the reader’s run blocks.

**Ready for the next step?** Explain why expansion establishes more than separately checking the axes. A matching printed number alone does not satisfy this check. Reconstruct the steps and state their assumptions from memory.

**Next step.** Continue to B.12.

## B.12 A smooth loss step and overshoot

**Goal.** Derive and apply a smooth loss step, then explain why overshoot can raise loss.

> **Mental model:** A gradient is a local slope list. The learning rate chooses how far to step, so a promising local direction can still carry us too far.

**Prerequisites.** You can expand a square, derive partials and distinguish rates from parameter values. A loss is a scalar penalty that we choose to reduce.

Use the smooth loss $L(x,y)=(x^2+y^2)/2$. Smooth here means the partial derivatives exist, and their values approach their base values whenever the inputs approach a base pair. For this polynomial, the rates below are simply the inputs themselves; there are no rate jumps. We say “L of x comma y equals x squared plus y squared, divided by two.” The inputs are dimensionless adjustable parameters. Holding y fixed and expanding x+h gives output change xh+h²/2; division by nonzero h tends to x. The y calculation similarly tends to y. Hence $\nabla L(x,y)=(x,y)$ by direct expansion, not a rule assumed without explanation.

**Worked calculation.** A gradient descent step subtracts a positive scaled gradient: $x_{new}=x-\eta x$, $y_{new}=y-\eta y$. We say “new x equals x minus eta times x, and new y equals y minus eta times y.” Eta, $\eta$, is the chosen learning rate. At (3,4), old loss is (9+16)/2=25/2=12.5. Gradient is (3,4). With eta=1/4, x becomes 3-3/4=9/4=2.25; y becomes 4-1=3. New loss is $[(9/4)^2+3^2]/2=(81/16+144/16)/2=225/32=7.03125$. With eta=3, x becomes 3-9=-6; y becomes 4-12=-8. Loss becomes (36+64)/2=50. A locally downhill prescription can overshoot.

Both new parameters equal their old values times (1-eta). Substitution gives new loss $(1-\eta)^2L$. For nonzero parameters it decreases precisely when 0<eta<2; eta=2 preserves it. This threshold belongs to this quadratic, not all losses. NN1A's threshold mistake rule instead uses a discrete wrong-category signal. It neither takes these smooth derivatives nor inherits this step-size condition.

**Boundary case.** Zero gradient alone is no minimum certificate: -L also has zero gradient at (0,0), where it has a maximum. For this chosen L, nonnegative squares supply the separate minimum proof.

**Runnable check.** Predict the printed quantities first. This calculation checks the worked example. The exercise uses different inputs; its explained solution stays hidden until your attempt.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/math/change_to_gradient.py --unit descent
```

```text
start= 3 4 loss= 25/2
rate= 1/4 new= 9/4 3 loss= 225/32
rate= 3 new= -6 -8 loss= 50
```

**Changed-input exercise.** Start at (2,-1), use eta=1/2 and then eta=3. Calculate old and both new losses.

<details><summary>Explained solution — open after an attempt</summary>
Old loss (4+1)/2=5/2. Half-rate gives (1,-1/2), loss (1+1/4)/2=5/8. Rate three gives (-4,2), loss (16+4)/2=10.
</details>

For terminal reading, reveal the explanation only after your attempt with `OMP_NUM_THREADS=4 .venv/bin/python -B code/math/change_to_gradient.py --solution descent`. This prints only; it is an optional manual reveal, outside the reader’s run blocks.

**Ready for the next step?** Explain why a gradient and a learning rate are different objects, and why this smooth update differs from NN1A. A matching printed number alone does not satisfy this check. Reconstruct the steps and state their assumptions from memory.

**Next step.** Follow the return routes below.

## 📓 Act: explain the scope of your evidence

In `work/day0/math_foundations_3a_change_to_gradient/log.md`, record date, question, prediction, setup, result, surprise and next step. Score your prediction as hit, near or miss and explain why. Retain exercise attempts before opening solutions. Explain which conclusions came from finite observations and which came from identities valid for every permitted increment. Submit for critique using [critique_prompt.md](../code/research/critique_prompt.md) and [rubric.md](../code/research/rubric.md). Ask for separate checks of prerequisite closure, symbol readings, error reasoning and transfer to changed inputs. Save the critique and your response: agree, disagree with evidence, next step.

Open questions: when do derivatives exist beyond these polynomials, and how do we calculate a chain of smooth rules?

## Return routes

Continue with [Math 3's derivative unit](00_math_foundations_3_calculus_optimization.md#derivative) for local remainder notation, [partials](00_math_foundations_3_calculus_optimization.md#partials) for held-fixed quantities, or [descent](00_math_foundations_3_calculus_optimization.md#descent) for step-size conditions. Its [limits opening](00_math_foundations_3_calculus_optimization.md#limits) develops formal rigor once you can explain domain, permitted nearby inputs and tolerance order. Its original units retain their own prerequisites. For neural learning, return to [NN1 losses and gradients](00_nn_foundations_1_from_neuron_to_deep_mlp.md#losses) after that section's other prerequisites; NN1A's discrete threshold rule remains a different update. Return to [Chapter 2 §2.10](02_math_from_zero.md#210-derivatives-how-a-change-in-input-changes-the-output) to connect the notation to the compact overview.

## Sources

All URLs were opened on 2026-12-08. The evidence table, with the supporting phrase from each page, is sources_checked_3a_change_to_gradient.md (local/historical artifact omitted). Every derivative in this lesson is derived by expansion in the text and checked with exact fractions by `code/math/test_change_to_gradient.py`; the sources below give the standard statements of the definitions the lesson builds toward.

**Primary sources**

1. OpenStax, *Calculus Volume 1*. [§2.5 The Precise Definition of a Limit](https://openstax.org/books/calculus-volume-1/pages/2-5-the-precise-definition-of-a-limit): “for every ε>0, there exists a δ>0, such that if 0<|x−a|<δ, then |f(x)−L|<ε” (B.6). [§3.2 The Derivative as a Function](https://openstax.org/books/calculus-volume-1/pages/3-2-the-derivative-as-a-function): the derivative as the limit of the difference quotient; the absolute-value rule “is continuous everywhere; however, f′(0) is undefined” (B.7, B.9). Accessed 2026-12-08.
2. OpenStax, *Calculus Volume 3*. [§4.3 Partial Derivatives](https://openstax.org/books/calculus-volume-3/pages/4-3-partial-derivatives): the limit definition of a partial derivative with the other variables treated as constants (B.10). [§4.4 Tangent Planes and Linear Approximations](https://openstax.org/books/calculus-volume-3/pages/4-4-tangent-planes-and-linear-approximations): differentiability with an error term that shrinks faster than the distance; the example xy/(x²+y²), whose partial derivatives at the origin are both zero although it is not differentiable there (B.11). [§4.6 Directional Derivatives and the Gradient](https://openstax.org/books/calculus-volume-3/pages/4-6-directional-derivatives-and-the-gradient): the gradient as the vector of partial derivatives (B.11). Accessed 2026-12-08.

**Secondary sources to expand with**

- Gabriel Goh, “Why Momentum Really Works”, *Distill*, 2017, <https://distill.pub/2017/momentum/>: gradient descent on a quadratic converges for step sizes with 0 < αλ < 2 when there is no momentum, which is the 0 < η < 2 condition of B.12 with λ = 1; the article then shows what momentum changes.
- Stephen Boyd and Lieven Vandenberghe, *Convex Optimization* (Cambridge University Press, 2004), free PDF at <https://web.stanford.edu/~boyd/cvxbook/>: descent methods and step-size choice with proofs (B.12).
- Atılım Güneş Baydin, Barak A. Pearlmutter, Alexey Andreyevich Radul and Jeffrey Mark Siskind, “Automatic Differentiation in Machine Learning: a Survey”, *Journal of Machine Learning Research* 18(153), 2018, <https://jmlr.org/papers/v18/17-468.html>: how a chain of smooth rules is differentiated by program, the lesson's last open question.
- [Math 3](00_math_foundations_3_calculus_optimization.md), items 1, 2, 16, 17 and 23: the same ideas with full proofs.

**Unverified claims**

- The xy/(x²+y²) function is not continuous at the origin (B.11): the lesson's own calculation (the value stays 1/2 along x = y) settles it, and the test file asserts it with exact fractions. The OpenStax page was read through a text extraction that garbled its formulas, and its sentence about continuity at the origin could not be matched to this function with confidence, so the page is cited only for the partial derivatives and the failure of differentiability.
- The symmetric quotient as a named checking instrument (B.9): the zero result is derived in the text; no outside page was opened for the name “symmetric difference quotient”.
