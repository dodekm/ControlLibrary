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
modes. The option `maximum_iterations` bounds doubling steps, so an exhausted
budget returns `max_iterations` with the current iterate and diagnostic.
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
residual and continuous closed-loop poles. `LqrResult.separation` is the
minimum absolute Hamiltonian eigenvalue real part divided by `max(1,||H||)`.
This dense method suits small to moderate systems with a clear Hamiltonian
spectral gap; it is not a balanced generalized-Schur method.

`finite_horizon_dlqr` uses the same stage cost and terminal cost `x[N]'Qf x[N]`.
It returns gains ordered from time zero to `N-1` and value matrices from time
zero through terminal time. Empty `N` means zero cross-cost.

`finite_horizon_tracking_lqr` accepts time-varying stage matrices and affine
dynamics `x[k+1]=A[k]x[k]+B[k]u[k]+affine[k]`. Its stage cost is quadratic in
deviations from the supplied state and input references, including the cross
term `N[k]`. The terminal cost is quadratic around
`terminal_state_reference`. Each omitted optional vector or matrix sequence
means zero. `FiniteHorizonLqrResult::feedforward` contains the affine policy
offset, so the returned policy is `u[k]=-K[k]x[k]-feedforward[k]`. A
reference trajectory need not satisfy the affine dynamics; in that case the
feedforward term accounts for its defect in the finite-horizon optimum.

`finite_horizon_clqr` solves the autonomous continuous-time Riccati differential
equation backward from terminal cost `Qf` at `T` to time zero. It uses fixed
step classical RK4 with `steps` uniform intervals and returns P and K at all
`steps+1` grid points. The state feedback is `u(t)=-K(t)x(t)`. This is a
fourth-order time-discretization of the exact Riccati flow, not an exact
continuous-time solution; users should check grid refinement for their data.

`KalmanFilter` models additive, independent white process and measurement
noise with covariances `Q` and `R`. Call `predict(u[k])`, then
`correct(y[k+1],u[k])`, preserving the same held input for feedthrough `D`.
Correction uses the Joseph covariance form. `DiscreteObserver` applies the
observer gain to the innovation at time `k`, namely
`xhat[k+1]=A xhat[k]+B u[k]+L(y[k]-C xhat[k]-D u[k])`.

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

Cost matrices must be symmetric and input cost `R` positive definite. The
Hamiltonian implementation also requires a stabilizable pair and a separated
stable subspace. DARE value iteration is most reliable under the usual
stabilizability and detectability conditions.
