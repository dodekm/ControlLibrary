# Classical and adaptive controllers

## SISO pole placement

`pole_place_siso(A, B, poles)` accepts a dense, finite (n\times n) state matrix and a single input column. It returns `K` under the convention (u=-Kx), for either continuous- or discrete-time state matrices. The desired multiset must be closed under complex conjugation. The routine reports the controllability rank, a singular-value condition estimate for the controllability matrix, the achieved eigenvalues, and the maximum nearest-pole error. A deficient rank is reported as `NumericalStatus::infeasible`; malformed dimensions or a non-real polynomial request throw `std::invalid_argument`.

For exactly conjugate pole multisets the coefficients of the real monic polynomial are formed from real linear factors and real quadratics \(z^2-2\operatorname{Re}(p)z+|p|^2\), in a fixed order. This avoids rejecting a valid pole multiset because of cancellation errors in large imaginary coefficients. The existing approximate-conjugacy validation is unchanged. The implementation evaluates the desired characteristic polynomial \,\(p_d(A)\) by Horner's rule and applies Ackermann's SISO formula through a linear solve. For the achieved eigenvalues, it applies bounded radix-two diagonal similarities to the actual matrix \(A-BK\), only when each scaling is reversible in binary64, reducing avoidable errors in the eigensolver on poorly scaled closed-loop coordinates. If any proposed scaling is not reversible, use the original unbalanced matrix. This dense formula can be ill-conditioned as the state dimension grows; the returned condition estimate and pole error should be reviewed before using the gain. It does not impose actuator limits or provide a robust multi-input pole assignment.

## Sampled PID

`SampledPid` uses the parallel law (u=K_p e+K_i I-K_d D_y), where (e=r-y) and (D_y) is a first-order low-pass filtered backward difference of the measurement. The error integral uses trapezoidal integration. If the preceding unclamped command exceeded a limit, conditional integration checks the sign of the proposed change in command, `Ki * Ts * (e_previous + e_current) / 2`. It rejects an increment toward the same limit and accepts one toward the interior. An error sign change by itself does not determine the increment direction. The returned command is clamped to the limits; exact equality does not latch saturation. `reset` clears the derivative history and sets the integral state. The first call initializes the measurement history, so a setpoint step at initialization does not produce derivative kick.

Ordinary representable PID updates retain their original arithmetic. If halving the sample period or evaluating the trapezoid would lose range, including subnormal intermediate increments, an exact binary-product sum evaluates the integral update including prior memory; an outward increment inhibited by conditional integration need not be representable. If intermediate P/I/D products overflow or a near-zero result includes subnormal/underflowed products, the exceptional command calculation sums the underlying finite-factor products before applying limits, including cancellation of opposite terms. An actually oversized unsaturated command may still clamp to a finite output limit and preserve the saturation latch. An error, retained integral/derivative state or limited command that cannot be represented causes `std::overflow_error`; no previous sample, state, initialization or anti-windup memory is advanced by a failed call. This is a numerical-range check, not a closed-loop stability or physical safety certificate; the derivative filter retains its existing numerical approximation.

## Scalar direct MRAC

`FirstOrderMrac` is for the plant

\[
\dot x=ax+bu,\qquad \dot x_m=a_mx_m+b_mr,\qquad a_m<0,
\]

with unknown constant (a,b), measured plant state (x), and known 
\(\operatorname{sign}(b)\). The control is (u=\theta_xx+\theta_rr). The direct gradient laws are

\[
\dot\theta_x=-\gamma_x\operatorname{sign}(b)(x-x_m)x,
\qquad
\dot\theta_r=-\gamma_r\operatorname{sign}(b)(x-x_m)r.
\]

For continuously updated, unsaturated control and exact matching, the standard quadratic Lyapunov argument cancels the parameter-error terms in \(\dot V\). This sampled implementation uses forward Euler for parameter adaptation and exact zero-order-hold propagation of the reference model. It does not promise a discrete-time stability result, parameter convergence without persistent excitation, or robustness to saturation and unmodeled dynamics.

## First-order sliding surface

`first_order_sliding_mode` controls the acceleration-input model \(\ddot x=u+d\), with known reference position, velocity, and acceleration. It forms

\[
s=(\dot x-\dot x_r)+\lambda(x-x_r),\qquad
u=\ddot x_r-\lambda(\dot x-\dot x_r)-k\operatorname{sign}(s).
\]

If the matched disturbance satisfies \(|d|<k\), then outside (s=0), \(s\dot s\le-(k-|d|)|s|\). A positive boundary-layer width replaces `sign` with `sat(s/width)`, reducing switching at the cost of exact convergence to the surface. The formula is continuous-time; sampled use must account for the sampling period, actuator limits, and chattering.

## References

- J. Ackermann, “Der Entwurf linearer Regelungssysteme im Zustandsraum,” *Regelungstechnik*, vol. 20, no. 7, pp. 297–300, 1972. [Original paper](https://elib.dlr.de/96054/1/Ackermann_Der%20Entwurf%20linearer%20Regelungssysteme%20im%20Zustandsraum_Regelungstechnik_1972.pdf).
- K. J. Åström and T. Hägglund, *Advanced PID Control*, ISA, 2006, sections on derivative filtering and integrator windup. [Publisher contents](https://www.isa.org/getmedia/f56c5f3e-4202-48e5-a496-52bd7366ba6a/Advanced-PID-Control_AstromHagglund_TOC.pdf).
- P. A. Ioannou and J. Sun, *Robust Adaptive Control*, Prentice Hall, 1996, Chapter 6, direct MRAC and Lyapunov design. [Authors' PDF](https://flyingv.ucsd.edu/krstic/teaching/282/ioannousun.pdf).
- V. I. Utkin, “Variable structure systems with sliding modes,” *IEEE Transactions on Automatic Control*, vol. 22, no. 2, pp. 212–222, 1977, doi: [10.1109/TAC.1977.1101446](https://doi.org/10.1109/TAC.1977.1101446).
