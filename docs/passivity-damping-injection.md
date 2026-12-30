# Matched storage-gradient passivity-based damping injection

This continuous-time **pointwise** helper evaluates a supplied, simple matched
energy-shaping input and adds diagonal collocated damping. Example models are
educational passive circuits and a mass-spring-damper. It is not a general
interconnection-and-damping assignment passivity-based control (IDA-PBC)
matching-PDE solver, a numerical optimizer, or a certified trajectory controller.

## Mathematical scope

The caller supplies at the current state

- the finite exactly skew-symmetric interconnection \(J=-J^T\);
- a finite nonnegative state damping diagonal \(r\), with \(R=\operatorname{diag}(r)\);
- finite input map \(G\);
- plant storage gradient \(g=\nabla H\) and a desired storage gradient
  \(g_d=\nabla H_d\);
- an explicitly supplied shaping input \(u_s\) and nonnegative diagonal
  port damping \(D=\operatorname{diag}(d)\).

The stated model is
\[
  \dot x = (J-R)g + G u.
\]
The unchanged structure \(J-R\) defines this method's narrow matching
equation
\[
  E=(J-R)(g-g_d)+G u_s=0.
\]
When it holds, the exact ideal damping injection
\[
  y_d=G^T g_d,\qquad u^*=u_s-Dy_d
\]
gives
\[
  \dot H_d=-g_d^T Rg_d-y_d^TDy_d\leq0
\]
at the supplied state, assuming \(g_d\) really is the gradient of a
time-independent storage function and the physical model is as supplied.

A caller may design \(u_s\) externally, for example by an analytical
matching equation in a simple circuit/spring model. The routine verifies
the supplied match, not its existence at other states. It permits zero
damping in unassigned coordinates and zero input ports. Strict damping
of every nonzero state or convergence to a desired equilibrium does not
follow from nonpositive energy rate. Full dense PSD damping and general
interconnection assignment are intentionally outside this API.

## Represented arithmetic and result meaning

The public overload `evaluate_passivity_damping_injection(J,r,G,g,gd,u_s,d,options)`
uses the supplied gradient and shaping input. The convenience overload
`evaluate_passivity_damping_injection(J,r,G,g,d)` is classical damping
injection: \(g_d=g,u_s=0\). There is no state/history or hidden clamp.

Every returned component is a single nearest-even binary64 rounding of
the exact represented-term sum
\[
  u_j=\operatorname{RN}\left(u_{s,j}-\sum_i d_j G_{ij}g_{d,i}\right).
\]
The intermediate \(y_d\), damping product and shape-plus-damping sum are
not separately rounded. Cancellation can therefore recover a finite
command even when a separately formed port output or damping term would
overflow. A true command magnitude exceeding finite binary64 (even if
rounded to maximum), or a nonzero command that rounds all the way to
zero, is conservatively refused. Exact zero is allowed.

Define \(E_i\) with the **original terms**, not a rounded gradient
difference or a rounded \((J-R)\) product. The matching test uses
\[
  |E_i|\le a+\rho\sum_k |e_{ik}|,
\]
where \(e_{ik}\) are the separate represented products in
\(Jg-Jg_d-Rg+Rg_d+Gu_s\), \(a\ge0\), \(0\le \rho<1\). This accepts equality
and uses exact signed inequalities before rounded diagnostics. The
absolute-term-sum definition intentionally permits cancellation to enlarge
the relative scale; set both allowances to zero for exact matching.

The energy sign is **separately** certified on the actual returned
represented command, by summing the original triple products for
\[
  p=g_d^T[(J-R)g+G u].
\]
No rounded matrix product or reconstructed display decides its sign.
Matching within tolerance is not enough by itself: a tolerable nonzero
matching error can inject energy. In fact the exact identity for the
represented command is
\[
  p=g_d^TE-g_d^TRg_d+y_d^T(u-u_s).
\]
If matching is exactly zero and \(R,D\) are the specified nonnegative
diagonals, nearest-even final rounding is monotone about the represented
\(u_s\). Hence every \(y_{d,j}(u_j-u_{s,j})\le0\), including when a small
damping increment rounds away. Exact match plus representable command
therefore implies \(p\le0\), but strict decrease can disappear. The
implementation checks the original represented derivative anyway.

An exact-bit accumulator retains all finite represented products (at most
three factors per term). For dense matrices the work is proportional to
\(n^2+nm\); the accumulator has room for the finite index ranges, and the
private implementation bounds every nonzero product to binary64 factors.
No dense auxiliary state-space factorization, numerical PSD eigenvalue
threshold, or quartic rounded-rate approximation is needed.

The two `PassivityScaledValue` diagnostics have a signed rounded mantissa
and binary exponent. Their signs and zero classifications are exact for the
represented sums; their magnitudes are **rounded**. Converting back to a
plain double can underflow to zero or overflow; neither the reconstructed
number nor the rounded residual magnitude controls acceptance.

- `has_candidate`: all command components finite with the range policy.
- `exact_shaping_match`: every original matching defect exactly zero.
- `shaping_matched`: every original defect satisfies the requested bound.
- `nonincreasing_energy` / `strictly_decreasing_energy`: exact sign of
  \(p\) for the returned represented command, independent of match status.
- `complete()`: both requested match and nonpositive represented
  instantaneous rate, regardless of strictness.
- `tolerance_not_met`: finite candidate, but matching and/or sign test
  failed; **not a certified command**.
- `numerical_failure`: no command to apply. Includes detected unsupported
  floating environment and true command-range failure. Diagnostics/flags
  are unset if there is no candidate; do not infer energy behavior.
- Invalid dimensions, nonfinite values, nonexact-skew J, negative damping
  or invalid options throw in supported arithmetic.

Requires binary64, nearest-even arithmetic, gradual subnormals and non-stop
(masked) floating exceptions. The detector checks actual arithmetic, not
just the reported CRT mode, and restores the standard flags from its
probe. It is not an exhaustive floating-environment validator. Ordinary
supported evaluation is not specified to preserve all exception flags.
Fast-math is not supported. The code is deterministic dense educational
numerical software, not an allocation-free, hard-real-time guarantee.

## Worked educational point

For a passive scalar capacitor model with \(J=0,R=1,G=1,g=2\), use the
classical damping overload with \(d=3\). The returned command is \(-6\)
and instantaneous energy derivative is \(-16\).

For a normalized spring-mass example use
\[
 J=\begin{bmatrix}0&1\\-1&0\end{bmatrix},\quad
 R=\operatorname{diag}(0,1/4),\quad G=\begin{bmatrix}0\\1\end{bmatrix}.
\]
At a point choose \(g=(2,2)^T,g_d=(5,2)^T\), with explicitly matched
\(u_s=-3\), \(d=1/2\). The method returns \(u=-4\), with exact matching
and exact instantaneous rate \(-3\).
~~~cpp
#include <control_library/passivity_damping_injection.hpp>
using namespace control_library;
Matrix J(2,2),G(2,1); J<<0.,1.,-1.,0.; G<<0.,1.;
Vector r(2),g(2),gd(2),u_shape(1),d(1);
r<<0.,.25; g<<2.,2.; gd<<5.,2.; u_shape<<-3.; d<<.5;
auto candidate=evaluate_passivity_damping_injection(J,r,G,g,gd,u_shape,d);
if(candidate.complete()) { /* inspect the pointwise result in simulation */ }
~~~

## Important non-guarantees and counterexamples

- **Sampling/ZOH:** The ideal scalar capacitor \(\dot x=u\),
  \(H=x^2/2,u=-x\) has \(\dot H=-x^2\). With a held command at \(x=1\)
  for a normalized sample interval 3, \(x^+=-2\). Energy increases from
  \(1/2\) to \(2\), despite the initially negative derivative.
- **Clamp:** Clamping the analytical shaping command can break matching.
  With the same skew spring interconnection, \(R=0,g=(2,1)^T,
  g_d=(10,1)^T, G=(0,1)^T, u_s=-8,d=1\), the returned \(u=-9\) has
  rate \(-1\). Replacing it by a clamped \(u=-2\) gives rate \(6\).
  The helper does not clamp; the rate must be recertified for any different
  action, and a pointwise check still gives no sampled guarantee.
- **Gradient integrability:** The supplied field \((-x_2,x_1)^T\) has unequal
  mixed partials and is not a storage gradient on a neighborhood.
  A pointwise sign check cannot establish a valid storage function.
- **Stability:** Positive definiteness of \(H_d\), a strict/local minimum,
  invariance/detectability of zero-dissipation sets, model accuracy and
  disturbances need separate analysis. Time-varying storage additionally
  requires its explicit time derivative. This helper does not certify
  constraints, robust stability, global convergence, or safe operation.

The independent Fraction reference covers continuous mathematical
educational fixture models and representational corner cases only; native
verification and package registration are separate.
