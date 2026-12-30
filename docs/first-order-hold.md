# Exact first-order hold

The discretize_foh function converts a continuous linear plant to exact sampled state dynamics for linearly interpolated input knots. It preserves the original state coordinates:

\[
x_{k+1}=\Phi x_k+G_0u_k+G_1u_{k+1},\qquad y_k=Cx_k+Du_k.
\]

For a positive interval \(T\), write \(u(t)=u_k+(t/T)(u_{k+1}-u_k)\), \(0\le t\le T\). With reversed time \(s=T-t\), the two input matrices are

\[
G_0=\int_0^T e^{As}B(s/T)\,ds,\qquad
G_1=\int_0^T e^{As}B(1-s/T)\,ds,\qquad \Phi=e^{AT}.
\]

Both endpoints are required: this is a physical-state model for prescribed ramps or optimization over input knots, not an ordinary one-input causal zero-order-hold state-space realization. If \(u_{k+1}=u_k\), their sum is the zero-order-hold input matrix. Point observations use the original \(C,D\).

~~~cpp
#include <control_library/first_order_hold.hpp>
using namespace control_library;

ContinuousStateSpace integrator{Matrix::Zero(1, 1), Matrix::Ones(1, 1),
                                Matrix::Ones(1, 1), Matrix::Zero(1, 1)};
const auto plant = discretize_foh(integrator, 0.2);
Vector x = Vector::Zero(1), u0 = Vector::Zero(1), u1 = Vector::Constant(1, 3.0);
x = plant.A*x + plant.B_start*u0 + plant.B_end*u1; // x = 0.3
~~~

## Numerical method

For diagonal dynamics the scalar factors for \(a=A_{ii}\) and \(z=aT\) are
\[
G_{0,ij}=B_{ij}\frac{1+e^z(z-1)}{a^2T},\qquad
G_{1,ij}=B_{ij}\frac{e^z-1-z}{a^2T}.
\]
The continuous limits at \(a=0\) are \(B_{ij}T/2\) for each. Near zero, independent Taylor series avoid subtracting nearly equal values. Away from zero, the formulas are rearranged and evaluated with binary mantissas and exponents; the start moment is never found by subtracting an end moment from a ZOH input matrix.

Exactly independent dynamical state blocks are treated separately, even if they share input columns. A coupled block uses the dyadic short-interval strategy: pick \(h=T/2^j\) with \(\|Ah\|_\infty\le 1/2\), compute its transition and the two moments by the short Taylor expansions
\[
G_0(h)/h=\sum_{\ell=0}^\infty \frac{(Ah)^\ell B}{\ell!(\ell+2)},\qquad
G_1(h)/h=\sum_{\ell=0}^\infty \frac{(Ah)^\ell B}{\ell!(\ell+1)(\ell+2)}.
\]
At least the first state-dimension Krylov terms are retained unless the sequence vanishes. Compose two half intervals exactly, with midpoint input \((u_0+u_1)/2\):
\[
\begin{aligned}
\Phi(2h)&=\Phi(h)^2,\\
G_0(2h)&=\Phi(h)[G_0(h)+G_1(h)/2]+G_0(h)/2,\\
G_1(2h)&=\Phi(h)G_1(h)/2+G_0(h)/2+G_1(h).
\end{aligned}
\]
The implementation stores interval-averaged moments with separate binary column exponents until the final physical coefficients are restored. This permits finite start and end weights even when intermediate gains or elapsed-time products lie outside the normal binary64 range. If the initial normalization of an input column would discard any represented entry, that column is evaluated as disjoint exponent bands in the same coupled block. Linearity in B permits recombination of the interval-scaled moment mantissas using a signed binary product sum before rounding the original input-port coefficients. Ordinary input columns require no band expansion.

The FOH identity is exact in real arithmetic; the implementation evaluates it with finite-precision products, a truncated Taylor series and a matrix exponential. It remains a dense offline discretizer: errors depend on the conditioning of the model, matrix exponential, and semigroup products. For severe coupled nonnormal dynamics or widely disparate physical scales, intermediate matrix arithmetic may exceed range or lose precision. Input-column banding does not repair subsequent transition or moment scaling failures: detected losses and unsupported extreme band exponents still reject rather than silently accepting erased entries. No approximate small couplings are dropped. Unrepresentable final matrices or detected scaling failures throw std::overflow_error.

The test_first_order_hold test uses analytical scalar and double-integrator ramp moments, a deep nilpotent chain, a rotated stiff MIMO modal reference, unequal-subinterval consistency, independent blocks, extreme finite stable scalar/Jordan systems, wide signed input columns with analytically known nilpotent moments, subnormal input weights, zero inputs and validation.
