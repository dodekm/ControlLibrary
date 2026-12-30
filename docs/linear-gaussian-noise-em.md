# Diagonal noise covariance estimation by EM

`fit_linear_gaussian_noise_em` estimates process and measurement noise
variances for a known discrete linear Gaussian model. It is an offline batch
identification method, not adaptive filtering, a full model identification
algorithm or a deployment certificate. The state transition, observation,
known input model, and initial distribution remain fixed. You can fit either
or both diagonal noise blocks; the other block, if fixed, can be a full
covariance. No data-dependent tuning of the prior or model matrices is done.

## Model and sample convention

The model is

\[
x_{k+1}=A x_k+B u_k+w_k,\qquad y_k=C x_k+D u_k+v_k,
\quad x_0\sim\mathcal N(\mu_0,P_0),\quad
w_k\sim\mathcal N(0,Q),\quad v_k\sim\mathcal N(0,R).
\]

Noises and initial state are mutually independent, and each sequence is
white Gaussian. There are `N` sample nodes and `N-1` process intervals. Input
column k is held over k→k+1 and present at measurement k. The last column
has no successor transition but can affect the final output through D.
This differs from the preceding-interval convention of `SampledExperiment`.
Measurements are p×N (columns are nodes); inputs m×N, with 0×0 also accepted
for an unforced model. The Boolean mask is empty for all observed nodes or
length N. False indicates a completely missing observation column. Its
contents are never read by the method, so NaN/junk placeholders are allowed.
Partial-channel missingness is not supported. At least one node must be
observed; fitting Q requires at least two nodes. All declared inputs remain
finite, including inputs at missing nodes.

Both fitted covariance blocks must start exactly diagonal and at or above explicit
strictly positive physical variance floors. Covariance inputs are exactly
symmetric and validated by the existing estimator's numerical PSD/SPD rules.
The fixed process covariance may be singular, the fixed measurement covariance
must be SPD, and the known prior may be PSD. For a full fixed measurement
covariance of size two or three, exact represented leading principal-minor
signs are checked after symmetry and covariance validity. Larger full fixed
measurement blocks require a reversible normalized Cholesky factor with
numerically well-resolved pivots (not a general exact determinant test).
Singular or unresolved inputs are rejected rather than interpreting a rounded
raw positive pivot as proof. The underlying KF raw SPD check remains required:
a mathematically SPD input with extreme or mixed units can still be rejected
when that check cannot resolve it. No change to public KF/RTS correction. Fixed blocks are returned unchanged
and have no floor or computed M-step statistic. A fixed singular Q is a fixed
latent probability measure; R-only EM never evaluates a singular Q density.
The existing RTS requires numerically positive definite forecasts; unresolved
forecasts are failures, not silently regularized.

Variance units are physical squared state or measurement units. Q is the
discrete process-increment covariance per model sample interval and R the
measurement-noise covariance per observation node; floors and moments use
the same squared units. There is no implicit continuous noise spectral-density
conversion or extra sample-time multiplier. Exact diagonal model-coordinate unit
rescaling transforms the respective covariances and floors by squared units
and preserves the diagonal model class. General coordinate mixing does not
necessarily preserve this covariance constraint. Invertible output-coordinate
scaling T also shifts the observed log likelihood by
`-N_observed*log(abs(det(T)))`; hence the relative likelihood stopping rule
can depend on measurement units even though the exact likelihood maximizer
transforms appropriately. No claim is made of identical finite-precision
convergence counts across physical unit conventions.

## Example

```cpp
#include <control_library/linear_gaussian_noise_em.hpp>
using namespace control_library;

DiscreteStateSpace model{Matrix::Constant(1,1,0.5), Matrix(1,0),
                         Matrix::Ones(1,1), Matrix(1,0), 1.0};
Matrix measurements(1,2);
measurements << 1.0, 2.0;
LinearGaussianNoiseEmOptions options;
options.process_variance_floor = Vector::Constant(1, 0.01);
options.measurement_variance_floor = Vector::Constant(1, 0.01);
options.maximum_iterations = 1;
options.maximum_e_steps = 2;
const auto fit = fit_linear_gaussian_noise_em(
    model, Matrix(), measurements, {}, Vector::Zero(1), Matrix::Ones(1,1),
    Matrix::Ones(1,1), Matrix::Ones(1,1), options);
if (fit.verified_estimate) {
    // One verified EM update gives Q=349/289 and R=15/17, within numerical roundoff.
    // fit.complete() is normally false here because the update budget is one.
}
```

## Expectation and maximization

At each E step, the linear Kalman filter predicts across every process
interval and corrects only at observed nodes. The observed log likelihood is
computed independently from the represented predicted state and covariance,
using the innovation `nu=y-C*mu_pred-D*u` and `S=C*P_pred*C^T+R`:

\[
\ell=-\frac12\sum_{k\in\mathrm{obs}}\left[p\log(2\pi)+\log\det S_k+
\nu_k^T S_k^{-1}\nu_k\right].
\]

No covariance inverse is formed. A checked Cholesky triangular solve and
factor log diagonals score the density. A reversible binary congruence can
retry a failed/unresolved factor. For represented innovation covariance
diagonals outside [2^-969, 2^969], use reversible binary congruence *before*
scoring; subnormal Schur products otherwise can disappear even when the raw
rounded pivots look resolved. The original covariance entries must round-trip
under this change of units, and the normalized factor must resolve the pivots.
A score with unresolved range or factorization fails closed. Suspect innovation entries are recomputed
from original represented signed product sums. The likelihood uses a signed
accumulator rather than materializing an overflowing squared norm. These are
numerical safeguards, not interval certificates; an unresolved factor,
nonfinite result or internal filter failure rejects the E step. The extra
likelihood factorization is deliberately separate from the public KF correction
(no change to existing KF/RTS API).

The RTS smoother returns means `mu[k]`, covariances `P[k]` and lag-one
covariances `M[k]=Cov(x[k],x[k+1] | observed data)`. The process residual mean
is `e=mu[k+1]-A*mu[k]-B*u[k]`, and measurement residual mean is
`r=y[k]-C*mu[k]-D*u[k]`. The diagonal conditional second moments follow from

\[
\begin{aligned}
E[ww^T\mid Y] &=ee^T+P_{k+1}+A P_k A^T-A M_k-M_k^T A^T,\\
E[vv^T\mid Y] &=rr^T+C P_k C^T.
\end{aligned}
\]

The cross term is `A*M[k]`, not `A*M[k]^T`. Since only diagonal variances
are fitted, the method computes the needed diagonal quadratic products and
lag terms; the full residual covariance matrix is not needed. It checks
suspect negative, cancellation-prone or nonfinite covariance moments by
exact represented signed product reduction. A negative unresolved covariance
part is not clamped to zero. Squared represented residuals and covariance
parts are accumulated across the correct counts before dividing, rather than
materializing each potentially overflowing square. An unresolved average is
numerical failure. The reported moment is in physical binary64 coordinates
(not a claim of exact real posterior arithmetic).

For an estimated diagonal variance `q>0`, the expected complete-data negative
log-density has coordinate-dependent part `log(q)+m/q` where `m` is the
average conditional second moment. Its derivative is `(q-m)/(q*q)`; the
constraint `q>=floor>0` gives the exact coordinate minimizer `max(floor,m)`.
For Q average over N−1 process intervals, including missing-observation
intervals; for R average only over actual observed nodes. Fixed full blocks
stay unchanged. This is a true constrained M step, not covariance clipping
after unconstrained estimation. In exact arithmetic EM gives a nondecreasing
observed-data likelihood; finite filter/smoother arithmetic does not itself
guarantee that theorem numerically, so a proposal is validated by another
actual E step before publication.

## Numerical stopping, rollback and work

A complete successful initial E step creates the first verified estimate. The
result's covariance and moment fields always refer to the same last verified
pair, never to an untested proposal. Accepted likelihood history contains the
initial score and each numerically nondecreasing accepted update. Failure to
score a candidate or compute valid moments retains the preceding pair; a
computed likelihood decrease returns `tolerance_not_met`. When even the
initial E step fails, the covariance/second-moment fields and likelihood
history are empty and `verified_estimate` is false. Some finite declared data
can have unrepresentable transition offsets/predictions; failures may occur
before or during the initial E step. Node/interval indices are zero-based.
Invalid caller inputs and workspace/counter length errors throw explicitly.

An exact represented constrained M-step fixed point can stop without another
filter pass (with positive update budget). Otherwise success requires a
verified accepted pair whose next constrained step has per-coordinate maximum
relative change `abs(new-old)/max(new,old)` within the parameter tolerance,
and the observed likelihood change is within the stated relative tolerance
using `max(1,abs(old),abs(new))` as its denominator. A likelihood plateau
alone is not sufficient. An exact represented zero constrained gap can also
stop immediately after a verified update, regardless of the preceding
likelihood change (the next pair would be unchanged). Tolerances are strictly
positive finite and affect stopping only, never permission to decrease the
observed score. At least one estimate flag and `maximum_e_steps>=1` are required.
`maximum_iterations` bounds accepted updates,
`maximum_e_steps` bounds attempted passes including initial, rejected and
failed passes. Zero-update budget still evaluates the initial pair and returns
`max_iterations`. Calls to prediction, correction, likelihood factorization,
RTS and cold moment/likelihood replays are counted as actually attempted.
A prefilter affine-offset failure counts no E step. `complete()` is not a
statement of global optimality, statistical recovery or identifiability.

Nonidentifiability example: A=0, C=1, initial observation missing and y1=-1,
y2=1. The observations depend on Q+R only. Q=.25,R=.75 versus Q=.75,R=.25
are distinct exact EM fixed points and have identical observed likelihood.

Timing example: scalar random walk A=C=1, prior variance1, only y2=1.5
observed, y0/y1 missing. Both (Q,R)=(1/4,3/4) and (1/2,1/4) give
`Var(y2)=1+2Q+R=9/4`. Here y2²=Var(y2), so each conditional independent
latent noise second moment equals its prior variance: both pairs are exact
EM fixed points under positive floors below1/4. Add an observed y1=0. The
joint covariance of (y1,y2) has diagonal (1+Q+R,9/4) and off-diagonal
1+Q. Its determinants for these pairs are 47/16 and 27/16 respectively;
the population joint covariance law distinguishes these two parameter choices.
This illustrates how observation timing affects information, not a claim that
one finite realization identifies the true covariance pair.

Each ordinary E step uses sequential KF+RTS, dense small-to-moderate model
work and O(N n²) history (plus model/input/output-dimension workspaces).
Likelihood score and posterior moments use reusable scratch. The existing
RTS interval API owns transition/noise matrices, so interval storage includes
A,Q and offsets once per interval, updated in place for Q trials. Filtered
history and smoother output coexist during the backward pass; the latter owns
its smoothed and lagged posterior. The filtered records are cleared after
smoothing and neither full trajectory is retained in the result. The
preflight `maximum_workspace_entries` cap conservatively counts the two
state/covariance histories, interval and lag matrices, model/scratch and
summary allowance, exact accumulators and bounded likelihood history. It
also checks reportable counter products before allocation. The cap is a
tracked numeric-entry budget, not actual process RSS, allocator metadata or
an exact bound on opaque Eigen allocations. Cold exact signed-product work
can be more expensive than ordinary matrix reductions. No full joint Gaussian
matrix is constructed by EM; exact small-model joint Gaussian references are
used only to independently validate the mathematical update in tests.
