# Square-root information recursive least squares

The square-root information estimator is an alternative to the existing covariance-form
`RecursiveLeastSquares` in the [optimization guide](optimization.md). It updates a *factor*
of the discounted information instead of a covariance. This is useful for sequential
identification with unequal observation uncertainties, weakly excited directions or
mixed parameter scales. It does not impose a numerical rank truncation, but a proper
positive-definite prior is required and poor identifiability is not resolved by the
algorithm itself.

For scalar observations \(y_k=\phi_k^T\theta+\varepsilon_k\), independent errors with
known standard deviations \(\sigma_k>0\), prior mean \(\theta_0\), prior covariance
\(P_0\), and forgetting factor \(0<\lambda\leq1\), the estimate after \(k\) accepted
measurements minimizes

\[
 \lambda^k\|R_0(\theta-\theta_0)\|_2^2+
 \sum_{i=1}^{k}\lambda^{k-i}
      \left(\frac{\phi_i^T\theta-y_i}{\sigma_i}\right)^2,
 \quad R_0^TR_0=P_0^{-1}.
\]

The information root \(R_k\) is upper triangular with positive diagonal. Together
with the transformed right-hand side \(z_k\), it represents the criterion as
\(\|R_k\theta-z_k\|_2^2\) plus an irrelevant constant. The new whitened row is
appended to \([\sqrt{\lambda}R_{k-1},\sqrt{\lambda}z_{k-1}]\). Givens rotations
eliminate the appended row and the estimate follows by back substitution, without
forming \(\Phi^T W\Phi\). Each scalar update costs \(O(n^2)\) arithmetic and
\(O(n^2)\) storage for \(n\) parameters. The covariance root can be obtained on
demand as \(S_k=R_k^{-1}\), so \(P_k=S_kS_k^T\), in worst-case \(O(n^3)\) work.
For \(\lambda<1\), this is inverse discounted information, not an unconditional
frequentist sampling-covariance claim for an arbitrary time-varying parameter model.

## Usage

```cpp
#include <control_library/square_root_recursive_least_squares.hpp>
using namespace control_library;

// Conventional prior covariance.
auto estimate = SquareRootRecursiveLeastSquares::from_covariance(
    Vector::Zero(2), 100.0 * Matrix::Identity(2, 2), 0.995);

Vector phi(2);
phi << 1.0, 0.5;
const auto status = estimate.update(phi, 2.5, 0.1); // std. dev., NOT variance
if (status == NumericalStatus::success) {
    const Vector theta = estimate.parameters();
    const Matrix R = estimate.information_factor(); // R.transpose()*R = precision
    const Matrix S = estimate.covariance_factor();  // S*S.transpose() = covariance
}
```

The constructor also accepts an upper triangular *information* factor with a
strictly positive diagonal. For independent prior standard deviations
\(\tau_i\), use \(R_0=\operatorname{diag}(1/\tau_i)\) (not the covariance root).
`from_covariance()` factors a covariance in correlation units before converting
to the triangular information form; the covariance is not explicitly inverted. A rounded
positive correlation factor alone can be misleading: for example `[[2,4],[4,8]]`
is exactly singular, although individually rounded standard deviations can
make the normalized correlation slightly below one. This constructor now
certifies the exact represented leading Sylvester minors for exactly symmetric
coupled priors of two or three coordinates after successful LLT. Singular or
indefinite original priors throw `std::invalid_argument`; diagonal positive
priors need no additional determinant proof. A successful strict-positive
prior uses its existing factor and update arithmetic unchanged, and an
unresolved numerical factor is not reconstructed. Tolerated asymmetry and
higher dimensions retain their existing behavior. This is a one-time prior
validation, not a change to the recursive update or a general dense SPD
certificate.

For a zero regressor, an accepted sample discounts the retained information but
does not change the estimate. The observation contributes only a constant to the
objective. Invalid dimensions, nonfinite supplied measurements or nonpositive
standard deviations throw `std::invalid_argument`. An unrepresentable
transformed initial right-hand side or covariance root throws `std::runtime_error`;
an update that cannot represent the whitened observation, positive information
diagonal, intermediate rotation or solution returns `numerical_failure` and
commits nothing. Forgetting is applied only to accepted updates. A finite square
root can remain useful when explicitly squaring it to form precision or covariance
would overflow or underflow; callers are responsible for checking such derived
products. As with other floating-point QR methods, an ill-conditioned inverse
problem can still amplify roundoff and extreme arithmetic outside representable
coordinates can fail.

The [calibration example](../examples/square_root_recursive_least_squares.cpp)
uses unequal sensor uncertainties; the focused regression `tests/test_square_root_recursive_least_squares.cpp`
compares all weighted updates with independently refitted batch Householder QR,
analytical scalar/mixed-scale and weak-excitation cases, and failed-update replay.
The optional benchmark `benchmarks/square_root_recursive_least_squares.cpp`
checks an independent weighted batch reference at every reported dimension before
printing its median timing. It does not assert that this estimator is faster than
the covariance-form implementation for every workload.

### Square-root RLS transformed right-hand-side accuracy

When the prior mean exactly minimizes every accepted nonzero-design sample,
rotating its *absolute* coordinates can nonetheless introduce parameter drift
(for example opposite large coefficients with a small observed sum). Until the
first accepted row that is not exactly consistent, the estimator now retains the
initial center without a triangular solve. Exact signed-product checks must
certify the observation in both supplied and represented whitened coordinates;
a rounded-zero residual is insufficient. The information factor still receives
every Givens update and discount. The absolute transformed RHS is refreshed from
the unchanged center, with the original absolute range checks; the first other
accepted row transitions to the ordinary absolute-coordinate update with all
retained discounted information. Zero-design updates retain their original
discount and irrelevant-observation behavior. A failed trial changes neither
representation nor state. Exact products and sums with a representable FMA
remainder and zero error-free addition tails can be certified without full
raw-product replay. The ordinary absolute RHS rotations can be omitted for an
exact center only when conservative finite-range bounds guarantee that their
intermediate results cannot overflow; otherwise they run unchanged. The final
transformed RHS is still checked. This is a fixed-point guarantee for an exactly
consistent *initial* history, not a general post-update convergence guarantee or
a new exact-arithmetic factorization. The private RHS vector uses one extra
entry while this representation is active; layout and public signatures are
unchanged. Do not mix live estimator objects across old/new library binaries.


The scalar Givens corrections of the transformed right-hand side and the observation residual retain the ordinary rotation coefficients/products when well resolved. Near severe cancellation, subnormal loss or overflow, the represented signed raw-product numerator is accumulated before exponent-scaled division by the same stored Givens norm. This preserves a representable small contribution and the chronology of subsequent right-hand-side rotations, including weighted observations and forgetting. A genuinely unrepresentable result still causes transactional failure. For the upper triangular information-factor update, zero, subnormal and nonfinite computed rotation components now receive a range-boundary replay: the exact represented signed-product numerator is divided by the same stored Givens norm and rounded by adjacent midpoint comparisons. This can recover a normal contribution from a falsely rounded zero and correctly aggregate subnormal products, including the eliminated row's influence on subsequent covariance-root uncertainty. The ordinary **normal finite nonzero** factor rotation path, rotation order and public API/ABI are unchanged. Cancellation that produces an inaccurate but normal nonzero factor component remains a separate open issue; broader corrective trials were held because they materially slowed ordinary dense workloads. No general dense speedup or complete extreme-range accuracy is claimed.
