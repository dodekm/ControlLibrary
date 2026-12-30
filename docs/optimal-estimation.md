# Optimal control and estimation

`dlqr` minimizes the infinite sum of `x'Qx + 2 x'N u + u'Ru` for
`x[k+1]=Ax[k]+Bu[k]`; it returns `K` in the convention `u=-Kx`. The
implementation completes the square for `N` and uses a dense, structure-
preserving doubling iteration on the resulting DARE. The iteration updates
the state transition, input weighting, and value matrix together, rather than
forming a symplectic pencil or relying on forward value iteration. Its
stopping test is the scaled DARE equation residual, and its status also checks
the closed-loop poles. The positive definite input weight and stabilizability
are required; detectability of the transformed state-cost pair is required
for the finite stabilizing solution. PBH checks reject uncontrollable unstable
modes. A common positive multiplier of `Q`, `R` and `N` leaves the gain
unchanged. For exceptional cost units the DARE solver may first normalize all
weights by a single reversible binary power, avoiding otherwise overflowing
inverse weights, doubling quantities or the gain Hessian. The returned value
matrix is restored to the original units; if rounding changes its entries,
the actual represented value is rechecked in normalized units using the same
algebraic residual and stability criteria. Unrepresentable values and failed
verification do not become successful designs. Non-reversible scaling retains
the original-unit solve. The option `maximum_iterations` bounds total doubling
steps, including any original-unit fallback; an exhausted budget returns
`max_iterations` with the current iterate and diagnostic. On a remaining
range/conditioning failure, exactly reversible dyadic state/input coordinates
may be tried, with positive diagonal costs brought to moderate units. With
`x'=Sx*x`, `u'=Su*u`, the transformed dynamics are `Sx*A*Sx^-1`,
`Sx*B*Su^-1`, and the weights are transformed by the corresponding inverse
congruences. This is the same objective and feedback problem, not another
controller objective. The stability, PBH, residual and iteration checks remain
in force. The returned `P=Sx^T*P'*Sx` and `K=Su^-1*K'*Sx` must map reversibly
and remain finite in physical coordinates; otherwise the fallback fails.
The equation residual for this fallback is evaluated in the equivalent solved
coordinates (not a coordinate-invariant norm), so it certifies the mapped
value and gain without materializing out-of-range intermediate products.
Closed-loop poles within `1e-10` of the unit circle are reported as not
stabilizing, which also flags numerically marginal solutions. The method is a
dense small-to-moderate-size solver, not a generalized-Schur pencil method.
The doubling construction follows the discrete-time Riccati algorithms of
Chu, Fan, Lin, and Wang, “Structure-Preserving Algorithms for Periodic
Discrete-Time Algebraic Riccati Equations,” *International Journal of
Control*, 77(8), 2004, 767–788. For the alternative generalized-Schur
approach, see A. J. Laub, “A Schur Method for Solving Algebraic Riccati
Equations,” IEEE Transactions on Automatic Control, 24(6), 1979, 913–921,
DOI: 10.1109/TAC.1979.1102178.

`care` solves the continuous infinite-horizon problem using the Hamiltonian
stable invariant subspace. With `Abar=A-B R^-1 N'`, `Qbar=Q-N R^-1 N'`, and
`G=B R^-1 B'`, it forms `H=[Abar,-G;-Qbar,-Abar']` and computes its stable
subspace from Eigen's complex eigensolver. It rejects a subspace unless it has
exactly `n` stable eigenvalues separated from the imaginary axis and is a
well-conditioned graph over the state coordinates; it then checks the CARE
residual and continuous closed-loop poles. A common positive rescaling of
`Q`, `R` and `N` leaves the optimal gain invariant, but otherwise changes the
reciprocal Hamiltonian block magnitudes. CARE may first normalize all cost
entries by one exactly reversible power of two based on the input cost
(or state cost for a system with no inputs). The value matrix is restored in
original cost units, and any rounding introduced by restoration is checked
using the actual returned value. `LqrResult.separation` is the minimum
absolute Hamiltonian eigenvalue real part divided by `max(1,||H||)`, in the
cost units of the Hamiltonian actually solved. The relative numerical equation residual is evaluated in those same units,
normalized by the equation-term magnitudes rather than an absolute floor. If
a scalar stable graph loses accuracy, a cancellation-free scalar Riccati root
is tried and still must pass the same residual and stabilizing-pole checks. If normalization cannot help, the original
solve is attempted. This does not relax the stability or separation screen
for a genuinely near-marginal system. The dense method suits small to moderate
systems with a clear Hamiltonian spectral gap; it is not a fully balanced
generalized-Schur method.

`finite_horizon_dlqr` uses the same stage cost and terminal cost `x[N]'Qf x[N]`.
It returns gains ordered from time zero to `N-1` and value matrices from time
zero through terminal time. Empty `N` means zero cross-cost.

Exceptional one-state/one-input stages use a signed binary product accumulator
for the effective Hessian `R+B^2*P` and gain numerator `B*P*A+N`, keeping the
Hessian mantissa and exponent separate until the quotient. Positive scalar
Hessians that individually exceed the double range or are smaller than one
subnormal quantum can therefore still give represented gains. The value is
computed from the minimizing policy with the actual represented gain and
closed-loop coefficient. Affine tracking similarly evaluates the scaled
feedforward quotient and policy form of the linear value gradient. Ordinary scalar stages use direct division and the same minimizing-policy
recursion, while general matrix stages retain the existing LLT recursion. A
nonpositive Hessian or a scalar gain, closed-loop/affine coefficient, value or
tracking gradient outside resolvable physical range explicitly fails; this is
not a general matrix-range guarantee.

`finite_horizon_tracking_lqr` accepts time-varying stage matrices and affine
dynamics `x[k+1]=A[k]x[k]+B[k]u[k]+affine[k]`. Its stage cost is quadratic in
deviations from the supplied state and input references, including the cross
term `N[k]`. The terminal cost is quadratic around
`terminal_state_reference`. Each omitted optional vector or matrix sequence
means zero. `FiniteHorizonLqrResult::feedforward` contains the affine policy
offset, so the returned policy is `u[k]=-K[k]x[k]-feedforward[k]`. A
reference trajectory need not satisfy the affine dynamics; in that case the
feedforward term accounts for its defect in the finite-horizon optimum.

A time-varying tracking horizon may include autonomous stages with no input
coordinate. These stages use B of shape n-by-0, R of shape 0-by-0, optional N
of shape n-by-0, and an empty input reference for the stage. They substitute
`x_next = A*x + c` into the subsequent quadratic value: `P_k = Q_k + A'P_next A`
and `s_k = -Q_k*x_ref + A'(P_next*c + s_next)`, where the value's linear term
is `s_k'*x`. This retains the affine reference information for preceding
actuated stages without factoring an empty input Hessian. The gain is 0-by-n
and feedforward has zero entries. Nonempty input stages retain the existing
Riccati step, and unrepresentable autonomous value/gradient terms fail.


`finite_horizon_clqr` solves the autonomous continuous-time Riccati differential
equation backward from terminal cost `Qf` at `T` to time zero. It uses fixed
step classical RK4 with `steps` uniform intervals and returns P and K at all
`steps+1` grid points. The state feedback is `u(t)=-K(t)x(t)`. This is a
fourth-order time-discretization of the exact Riccati flow, not an exact
continuous-time solution; users should check grid refinement for their data.
For independent scalar/diagonal channels, the represented completed-cost RHS
`Qbar + 2*Abar*P - (P*norm)^2` may be finite even when its separate terms
overflow. A nonfinite ordinary RHS is retried using exact signed product sums
when `P*norm` has a finite rounded high part and exactly representable FMA
residual (or a structural zero). Squaring this two-term expansion retains
both product parts before cancellation. The ordinary finite RHS, dense
coupled path, RK4 grid and policy calculation are unchanged. Genuine
unrepresentable RHS values still fail; this is not a general scaled or dense
Riccati range guarantee.

`KalmanFilter` models additive, independent white process and measurement
noise with covariances `Q` and `R`. Call `predict(u[k])`, then
`correct(y[k+1],u[k])`, preserving the same held input for feedthrough `D`.
Correction uses the Joseph covariance form. `DiscreteObserver` applies the
observer gain to the innovation at time `k`, namely
`xhat[k+1]=A xhat[k]+B u[k]+L(y[k]-C xhat[k]-D u[k])`.

For partially observed **static** Gaussian vectors with a supplied known mean and SPD covariance, see [conditional Gaussian imputation](gaussian-imputation.md). Explicit observation masks, observed-first square-root conditioning, observed marginal likelihood and repeated-mask caching are provided without assuming an unknown or ignorable missingness mechanism.

For empirical covariance estimation with explicitly chosen variable units, see [OAS and fixed covariance shrinkage](covariance-shrinkage.md). The full Gaussian finite-dimension formula distinguishes known and estimated mean degrees of freedom, computes nonnegative anisotropy, retains a strict small positive complement at near-cap ties, and reports original physical range and optional numerical SPD root separately. Zero centered variance does not acquire an artificial floor, and the estimator is not a universal model/noise adequacy guarantee.

For paired multivariate sample blocks, see [rank-aware canonical correlation analysis](canonical-correlation.md). Separate scaled centering, screened full-rank QR and direct thin SVD fallbacks yield canonical correlations from cross-subspace principal angles, with verified physical/normalized score maps and explicit rank/cluster/forced-intersection diagnostics. Perfect sample correlations in high-dimensional shared subspaces are not population significance, causal or identifiability evidence.

The linear filter and observer evaluate the innovation from all three terms,
with an exact binary product-sum fallback for rows at risk of severe
cancellation, underflow, or an intermediate overflow. For example, take
the scalar values y = u = 2^54, C = D = 1 and x = 1. The innovation is -1;
subtracting x directly from y in binary64 can lose that unit before subtracting
the known feedthrough. With prior variance P = 1 and measurement variance
R = 1, the Kalman gain is 1/2 and the corrected state and variance are both
1/2, not state 1 with variance 1/2. This calculation treats the supplied
binary64 data as exact values. Actual sensor resolution and uncertainty still
belong in the measurement model. Outside the explicitly guarded paths, state and covariance operations
remain ordinary floating-point linear algebra; the fallback is not a bound
on errors for an entire filter. An unrepresentable innovation returns a
numerical failure without changing the prior estimate.

`ExtendedKalmanFilter` has the same predict/correct chronology for callbacks
`g(x,u)` and `h(x,u)`, with explicit Jacobian callbacks. It propagates the
first-order covariance `P+=F P F' + Q` and applies a Joseph-form correction
using `H`. This is the standard local first-order EKF approximation; it does
not provide a global error bound or guarantee Gaussianity after nonlinear
transforms. The filtering formulation follows R. E. Kalman, “A New Approach
to Linear Filtering and Prediction Problems,” Journal of Basic Engineering,
82(1), 1960, pp. 35–45, DOI 10.1115/1.3662552.

For discrete Kalman and extended Kalman predictions, an exactly diagonal
transition or Jacobian reduces covariance propagation from cubic to quadratic
time in the state dimension. The identity case only adds process noise.
Neither the prior nor the process noise has to be diagonal. No threshold
discards small couplings; a nonzero off-diagonal entry selects the general
matrix product. The EKF checks the current Jacobian at each prediction.

The discrete linear Kalman state prediction `A*x+B*u` uses the ordinary
Eigen reduction, guarded by the same conservative signed-product row replay
used for the linear measurement innovation. Detected severe cancellation,
subnormal loss or nonfinite intermediate state sums are reduced from the
original represented inputs before rounding the final state coordinate.
For example `1e16 + 1 - 1e16` gives one rather than zero. A truly
unrepresentable state still returns a retained estimate with numerical
failure. The exactly diagonal transition without active inputs needs only
one product per coordinate and bypasses the state-sum replay. Diagonal
covariance classification is tested once; covariance propagation, timing,
observer state update and nonlinear EKF prediction are otherwise unchanged.

### Independent linear and extended Kalman correction

When the prior covariance, square measurement Jacobian and measurement covariance are **exactly diagonal**, the discrete Kalman filter, discrete EKF and continuous-discrete EKF compute independent scalar updates without a dense Cholesky solve or rank correction. No tolerance is used to discard a nonzero coupling. For each channel with prior variance p, measurement derivative h, positive noise variance r and innovation e, S = p h² + r, the posterior is x + (p h / S)e and p r / S. The latter avoids cancellation in the covariance of very precisely observed modes. When a product, gain or noise proportion falls outside normal floating-point range, binary-exponent scaling preserves representable final scalar results without first materializing the problematic quantity. Zero-prior and unobserved scalar channels are unchanged. Timed corrections retain their innovation covariance, normalized squared innovation and likelihood diagnostics; unrepresentable S or nonfinite requested diagnostics still cause transactional failure with the entire previous estimate retained. The general coupled covariance correction and its persistent nonlinear workspace are unchanged. This branch is not a guarantee of correct rounding for every extreme finite input or for unrelated dense ill-conditioning.

For a coupled discrete linear Kalman filter with exactly one measured output,
a finite displayed innovation can have lost a small represented-data
remainder which determines a cancelling complete state correction. A
nonfinite proposed state, a small proposed state relative to its nonzero
prior and the existing ordinary innovation allowance propagated by the
represented gain, a nonzero subnormal displayed innovation, or a zero displayed
innovation with a represented gain at least one in magnitude triggers an original-data replay with the existing
represented gain. The raw measurement, state products and known feedthrough
products remain separate; exact represented innovations permit fused
updates, otherwise the complete signed state expression is reduced before
rounding once. This can recover a finite state despite an overflowing
intermediate gain product or amplify a hidden small innovation. Existing
nonfinite innovation rejection, covariance and gain arithmetic, independent
channels, multiple measurement outputs, nonlinear filters, and observer are
unchanged. This is not a general exact posterior or rounding guarantee for
zero displayed innovations with smaller gains or uncaught cancellation cases.

For the discrete linear `KalmanFilter` with structurally independent scalar
measurement channels, a severe finite posterior-mean cancellation can erase
information even after the residual has been evaluated: when the gain rounds
to the inverse sensor coefficient, the small measurement may be lost from the
prior-plus-correction form. The guarded cold replay evaluates the same exact
information mean `(R*x + P*H*(y-D*u))/(R+P*H^2)` from the represented raw scalar
values and original known input products, rounding the final certified
quotient. A bounded exact FMA pair decomposition of `P*H` in magnitude
`[2^-510,2^510]` admits the original four-factor feedthrough terms. An
otherwise finite proposed mean no larger than `2^-26` times the magnitude
of its nonzero prior triggers replay; exceptional scales outside that guard retain
the existing scalar path, as does an unresolved midpoint search. This only
changes detected severe cancellation in independent **linear** scalar means;
posterior covariance, innovation arithmetic, generic coupled, nonlinear and
timed estimator diagnostic behavior are unchanged.

Cost matrices must be symmetric and input cost `R` positive definite. The
Hamiltonian implementation also requires a stabilizable pair and a separated
stable subspace. DARE value iteration is most reliable under the usual
stabilizability and detectability conditions.

DARE unit-scale regressions compare independent scalar and diagonal cross-cost
solutions at common factors `2^-1024` and `2^1023`, retain nonuniform costs
when normalization would erase entries, and reject unrepresentable or too-coarse
physical values while preserving the explicit iteration cap.

Coordinate-unit regressions include an analytically dominant scalar control
channel, diagonal cross costs with distinct units, a coupled exact dyadic
similarity, and explicit refusal of a nonreversible value or input coupling.
