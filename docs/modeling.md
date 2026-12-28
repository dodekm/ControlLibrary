# Modeling and analysis methods

## Conventions

Continuous plants use `xdot=f(x,u)` and `y=h(x,u)` with a constant input over each integration interval. Discrete plants use `x[k+1]=g(x[k],u[k])`, with `sample_time` in seconds. Callback dimensions are declared by the owning system and checked at every evaluation. Invalid dimensions, nonfinite callback values, or invalid tolerances throw `std::invalid_argument`. Integration that cannot finish within its step budget returns an `ODEIntegrationResult` carrying the partial state, reached time and status.

`linearize` computes central-difference Jacobians at `(x0,u0)`. Its model is a perturbation model: `delta_x_dot=A delta_x+B delta_u`, and `delta_y=C delta_x+D delta_u`; the separately returned `state_drift=f(x0,u0)` and `output_offset=h(x0,u0)` preserve the non-equilibrium offsets. Step size per component is `finite_difference_step*max(1,abs(component))`.

`discretize_zoh` computes the exact zero-order-hold transition for the linear model by exponentiating the augmented block matrix `[A B; 0 0] Ts`. It therefore does not require `A` to be invertible. `C` and `D` are retained; this describes point-sampled output and does not model an interval-average measurement.

The adaptive integrator is the explicit Fehlberg embedded Runge-Kutta 4(5) pair. Its scalar error estimate is `||y5-y4|| / (atol + rtol*max(||x||,||y5||))`; the controller uses exponent `-1/5`, safety factor 0.9 and growth limits [0.1,5]. It offers no dense output, stiffness handling, or event localization. It supports forward or backward integration with held input. The fixed method is classical fourth-order Runge-Kutta, clipped on the final interval.

Controllability and observability use the finite-dimensional Kalman matrices `[B AB ... A^(n-1)B]` and `[C; CA; ...; CA^(n-1)]`. Rank is determined from singular values; default threshold is `eps*max(rows,columns)*sigma_max`, and a supplied nonnegative relative threshold multiplies `sigma_max`. Frequency response uses angular frequency in rad/s: `C(jwI-A)^-1B+D` continuously and `C(exp(jwTs)I-A)^-1B+D` discretely. Singular evaluation points throw `std::runtime_error`.

## Method sources

- E. Fehlberg, *Low-Order Classical Runge-Kutta Formulas with Stepsize Control and Their Application to Some Heat Transfer Problems*, NASA Technical Report R-315, 1969, equations for the embedded fourth- and fifth-order formulas (the coefficients are the Fehlberg 4(5) pair).
- C. F. Van Loan, “Computing Integrals Involving the Matrix Exponential,” *IEEE Transactions on Automatic Control*, 23(3), 395–404, 1978, doi:10.1109/TAC.1978.1101743. The augmented exponential block identity is applied to the ZOH state transition and input integral.
- T. Kailath, *Linear Systems*, Prentice-Hall, 1980, Chapters 6–7, for state-space realizations, Kalman controllability/observability matrices and transfer/frequency response.
- Å. Björck, *Numerical Methods for Least Squares Problems*, SIAM, 1996, Chapter 2, for singular-value rank decisions and their tolerance dependence.

Verification uses independent closed-form references: the scalar integrator gives `Ad=1`, `Bd=Ts`; `xdot=x` gives `x(1)=e`; the nonlinear fixture has analytic Jacobians; and diagonal stable state matrices give directly computable zero-frequency responses. `tests/test_modeling.cpp` collects these cases.
