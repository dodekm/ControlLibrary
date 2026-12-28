# Unscented Kalman filter

`UnscentedKalmanFilter` estimates a discrete Euclidean state from a nonlinear transition and a nonlinear measurement map supplied by `NonlinearDiscreteSystem`. Each update uses deterministic evaluations of the corresponding map. The model over one sampling interval is

\[
x_{k+1}=g(x_k,u_k)+w_k,\qquad y_{k+1}=h(x_{k+1},u_k)+v_{k+1}.
\]

The zero-mean Gaussian noises are white, mutually independent, and independent of the initial state. The constructor takes their discrete covariances \(Q\) and \(R\). An entry of \(Q\) has the units of the product of its two state coordinates, and an entry of \(R\) has the units of the product of its two measurement coordinates. Pass the held input to both `predict(u_k)` and `correct(y_next, u_k)` when the measurement is sampled before the controller applies the next input. When the sensor samples after an input change, pass the input present at that measurement to `correct`. Each operation acts on the current estimate, so a caller can skip a correction when a sample is unavailable. Use continuous angle coordinates only over a region where ordinary vector means and differences apply.

## Scaled transform

For state dimension \(n\), choose \(c=\alpha^2(n+\kappa)\) and generate the central point \(\hat x\) and paired points \(\hat x\pm\sqrt c\,L_i\), where \(L_i\) is the \(i\)-th column of a root satisfying \(LL^\mathsf{T}=P\). The outer weights are \(1/(2c)\). The central mean weight is \(1-n/c\), and the central covariance weight adds \(1-\alpha^2+\beta\) to that mean weight. The defaults are \(\alpha=1\), \(\beta=2\), and \(\kappa=0\). With these settings the central mean weight is zero. Smaller values of \(\alpha\) sample more locally and increase the magnitude of the weights. [Julier and Uhlmann, *Unscented Filtering and Nonlinear Estimation*, Section V and Appendix V](https://doi.org/10.1109/JPROC.2003.823141), [van der Merwe and Wan, *Sigma-Point Kalman Filters for Integrated Navigation*, Appendix A](https://automatica.dei.unipd.it/old/tl_files/utenti/lucaschenato/Classes/PSC10_11/Sigma-Point-Kalman-Filter_UKF.pdf).

Prediction transforms the points through \(g\) and adds \(Q\) to the transformed covariance. Correction generates new points from the predicted covariance, so process noise contributes to both the innovation covariance and the state–measurement cross covariance. The innovation covariance \(S\) includes \(R\), and a Cholesky solve gives \(K=P_{xy}S^{-1}\). The posterior covariance is computed from the transformed deviations of \(x-Kh(x,u)\) plus \(KRK^\mathsf{T}\). This gives \(P-KSK^\mathsf{T}\) in exact arithmetic and preserves small posterior variances when the two terms in that difference are close. Mean and covariance calculations take differences from the central transformed point to limit cancellation from the signed weights.

The initial, process, and measurement covariances may be positive semidefinite. Validation divides each coordinate by its standard deviation before applying the symmetry and eigenvalue tolerance of \(10^{-10}\). An exactly zero diagonal requires a zero row and column. The state covariance root uses a Cholesky factor of this normalized matrix, or a spectral factor if rank deficient, then restores each coordinate’s units. The spectral fallback clips tolerated negative eigenvalues to zero. A change of square root can change the sigma-point directions for rank-deficient priors and thus affect nonlinear transforms.

If the largest sigma-point displacement in a nonconstant coordinate rounds back to its center on either side, the operation returns numerical failure without changing the estimate. Recenter that coordinate or review the spread parameter rather than interpreting the collapsed points as zero variance. This check is not a bound on rounding errors inside the supplied map.

A correction requires a positive definite innovation covariance. Invalid arguments and invalid callback dimensions or values raise `std::invalid_argument`. A failed numerical update returns `NumericalStatus::numerical_failure` and the current estimate. Numerical failure can occur when the innovation factorization fails or the resulting estimate is nonfinite or has an invalid covariance. A zero-output model accepts an empty measurement and performs a no-op correction.

## Range measurement for a linear axis

The state comprises the carriage position and velocity. The held input is an acceleration command, and the range sensor is offset by 0.4 m perpendicular to the axis. The variance values illustrate how to supply the noise model.

```cpp
#include <control_library/unscented_kalman_filter.hpp>
#include <cmath>

int main() {
    using namespace control_library;
    constexpr double sampling_period = 0.05;
    const NonlinearDiscreteSystem axis{
        2, 1, 1, sampling_period,
        [](const Vector& x, const Vector& u) -> Vector {
            Vector next(2);
            next << x(0) + sampling_period * x(1) + 0.5 * sampling_period * sampling_period * u(0),
                    x(1) + sampling_period * u(0);
            return next;
        },
        [](const Vector& x, const Vector&) -> Vector {
            return Vector::Constant(1, std::hypot(x(0), 0.4));
        }};
    const Vector initial = (Vector(2) << 0.6, 0.0).finished();
    UnscentedKalmanFilter filter(axis, 1e-4 * Matrix::Identity(2, 2),
                                 Matrix::Constant(1, 1, 4e-4), initial,
                                 0.01 * Matrix::Identity(2, 2));
    const Vector acceleration = Vector::Constant(1, 0.4);
    const Vector range = Vector::Constant(1, 0.73);
    if (!filter.predict(acceleration).complete()) {
        return 1;
    }
    return filter.correct(range, acceleration).complete() ? 0 : 1;
}
```

The tests compare each update with the linear Kalman filter under the same affine dynamics, direct feedthrough, and noise covariances. A scalar quadratic map supplies analytic Gaussian mean, variance, and cross covariance for both phases. Separate cases exercise rank-deficient state covariance, a small positive posterior variance, and the estimate returned after a failed update.
