R04: a small angle lost by an overlap computation
=================================================

Read the floating-point distinctions in lesson063 and the normal spectral
geometry in lesson075 first. Lesson076 explains the separate Rayleigh quotient
iteration step. This additive example describes the immutable saved R04 input;
it does not replace its capture or change the iteration.

The matrix is A=diag(1,3), the declared target line is span(e1), and the retained
vector is x=(1,t), with t=2^-30. A line ignores nonzero scaling of its vector.
The acute angle theta to e1 therefore satisfies tan(theta)=t: the perpendicular
component has length t and the parallel component has length1. Here theta is
measured in radians. Since 0<t<1, integrating1/(1+s^2) from0 to t gives
t/2<atan(t)<t. Thus theta>2^-31 and is strictly positive. This conclusion uses
the exact represented dyadic vector, not a computed basis or residual threshold.

The saved report instead has target_line_angle=0 and no unavailable reason.
It still retains outside_norm=2^-30 and a positive residual/separation ratio.
The unchanged allowed scalar error is a=2^-42+2^-32*|theta|. Because theta<t,
a<2^-42+2^-62<2^-41. Reporting zero incurs error theta>2^-31, over1024 times
this allowance. A zero reported angle cannot justify exact target membership.

Why did the small angle disappear?
---------------------------------

For an exactly normalized vector, its overlap with e1 is
c=1/sqrt(1+t^2). This differs from1 by about t^2/2=2^-61. In binary64, adjacent
numbers just below1 differ by2^-53. The small deficit is below half that gap,
so a rounded overlap can become exactly1. In this saved evaluation, the norm
also rounds to1, and the retained target coordinate is exactly1. The old report
then computes acos(1)=0. Clipping the overlap into[0,1] makes acos defined but
does not recover the angle that rounding removed.

The geometry is well behaved in t: d(atan(t))/dt=1/(1+t^2), close to1 here.
The overlap representation is poorly suited to a small angle:
d(acos(c))/dc=-1/sqrt(1-c^2), whose magnitude grows as c approaches1.
This is instability of the chosen evaluation near its endpoint. It does not
mean the exact line geometry is undefined or that every small residual implies
zero angle. Separate the mathematical quantity, its representation and the
algorithm used to evaluate that representation.

The proposed evaluation
-----------------------

Under the caller's analytic orthonormal-basis premise, let a be the norm of
the target coordinate and b the norm of all excluded coordinates. Orthogonality
gives two perpendicular lengths, so theta=atan2(b,a). A common positive scaling
of every real and imaginary coordinate leaves the angle unchanged. Scaling
before hypot keeps the lengths finite; atan2 uses the small perpendicular
component directly instead of subtracting a near-one overlap.

The isolated proposed function records unavailable cases for a zero/nonfinite
coordinate vector, invalid target/dimension or detected scaling underflow. A
multi-index target is a subspace and does not acquire a one-line angle. A
one-dimensional whole-space line legitimately has no excluded component.
Rounded basis coordinates remain observations: the caller's analytic premise
does not make their stored bytes exactly unitary. A returned float zero is not
an exact original-vector membership certificate. Focused accuracy evidence for
the selected platform functions is required; the source proposal promises no
universal libm error bound.

Why the primary rank rejection remains correct
----------------------------------------------

The exact Rayleigh quotient is rho=(1+3t^2)/(1+t^2)>1. Its increment over1 is
2t^2/(1+t^2), approximately2^-59, which can round away at binary64 precision.
The saved primary shift is exactly1. Its formed matrix A-I=diag(0,2) is
singular, and the retained right-hand side has a nonzero first component.
That formed equation cannot be solved. The primary rejection concerns this
represented shifted equation; correcting a separate angle report does not
rescue the solve, alter the shift, create an iterate or certify an eigenpair.

Check your understanding
------------------------

1. Which value is lost first: the perpendicular component or the small deficit
   of the near-one overlap? Here the saved perpendicular component survives;
   the overlap deficit is rounded away.
2. Would a more generous tolerance repair the angle algorithm? It would change
   the acceptance question. The proposal retains the original allowance and
   changes the evaluation.
3. Does a newly derived positive angle make the old raw report disappear? No.
   The original zero stays visible as a documented unreliable observation;
   any new derived angle is an additive, separately scoped result.

All26 primaries,336 post values and369 original raw files remain unchanged.
The original unreliable angle fields are excluded from accepted angle-accuracy
claims. This worked example adds no study, provider call or runtime release.


Read back and compare the existing visualization
-----------------------------------------------

Open 076: exact iteration models (not included in public edition). In its Analytic model view, the displayed line angle uses `atan2(sqrt(q),sqrt(p))`, where p and q come from designed exact-family weights. The corresponding exact symbolic expression can still contain acos. The 076 panel source (not included in public edition) lines 100–105 separates that exact expression from its stable rounded display. Read 063 on floating-point rounding (not included in public edition) before comparing these representations.

Predict first: in a supported diagonal power pair with a strict modulus gap and a present target component, as the requested analytic index grows, will the displayed outside norm and line angle shrink together? Apply two supported indices, compare their exact expressions and rounded values, and return here with browser Back. Explain why a stable rounded display can use atan2 even when the symbolic exact angle is written as acos. This existing designed exact family is a separate fixture from R04's actual saved Python coordinates; viewing it does not execute the project or reproduce the 26 run.

The separately recorded R04 coordinate-angle observation is `0x1.0000000000000p-30`, with saved scalar error `2.6926452231543869610707350385070932605623145757802544670427368E-28`, below its unchanged allowance. The global i-phase control records the same finite result. The original raw angle zero remains excluded from accuracy acceptance. The new value describes selected represented coordinate geometry; it does not rescue R04's rejected formed equation or certify original-vector membership. The full corrected eigen file remains source-only and was not used by the old 26 run.

Read [the code guide](CODE_GUIDE.md) for the exact source boundary and return from it to this worked example. Read the report (not included in public edition) for all 26 non-angle dispositions and the separate 13 rows; return to [the project guide](README.md) for the learning route. Main's dated 2026-10-05 qualification is additive to the preserved original finding and raw fields.
