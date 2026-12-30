# Model-based IMC/direct-synthesis and SIMC PI/PID tuning

`tune_pid_time_delay()` is a deterministic calculation from an already identified stable, real-pole first/second-order time-delay model. It does not excite a physical plant, fit a model, search gains, or claim closed-loop robustness. Use an independently verified model and test any settings in simulation before commissioning a real process.

## Model and conventions

For an input `u`, output `y`, gain `k` (output/input), and consistent time unit (normally seconds), the supported transfer function is

\[
G(s)=\frac{k e^{-\theta s}}{(1+\tau_1 s)(1+\tau_2 s)},\qquad
k\ne 0,\ \tau_1>0,\ 0\le \tau_2\le\tau_1,\ \theta\ge0.
\]

`tau2=0` is FOPDT and yields PI. Positive secondary lag gives SOPDT and yields PID. Both lags are stable real poles; `tau2=tau1` is allowed. Gain can have either sign; with error `r-y`, a negative plant gain requires signed negative controller gains. Integrating plants, pure delays with no stable lag, unstable poles, oscillatory or nonminimum-phase models and automatic model-order reduction are intentionally excluded from this initial API. For a known higher-order plant, a suitable model-reduction method is a separate step.

## Analytic tuning rules

Pick a finite strictly positive response time `tau_c`. Define `q = tau_c + theta`. The direct-synthesis approximation follows a delay-consistent first-order target and approximates the exponential to first order in the controller denominator. The original controller rules (Skogestad 2003, Eq. 19 and Eqs. 23-25) are:

\[
K_c=\frac{\tau_1}{kq},\qquad
T_I=\begin{cases}\tau_1&\text{IMC/direct synthesis}\\
\min(\tau_1,4q)&\text{SIMC},\end{cases}\qquad T_D=\tau_2.
\]

`imc_direct_synthesis` here denotes the simple direct-synthesis/IMC setting in Skogestad's derivation, not every IMC tuning formula in the literature. SIMC shortens an overly slow integral time to improve load-disturbance behavior; the proportional controller gain and derivative time are otherwise the same. For nonzero dead time, `tau_c=theta` is a commonly suggested initial tradeoff. This API never silently chooses it: users always supply `tau_c`, and for zero delay choose a strictly positive value. The analytic method does not certify performance for a user-selected aggressive response time or noisy plant. When the second lag is small relative to delay, a lower-order PI design with an appropriate reduced model may be preferable; no automatic reduction/switch is performed.

The returned continuous series feedback controller is

\[
C(s)=K_c\left(1+\frac{1}{T_I s}\right)(1+T_D s).
\]

Expanding this expression gives the unfiltered parallel feedback gains:

\[
k_p=K_c(1+T_D/T_I),\qquad k_i=K_c/T_I,\qquad k_d=K_cT_D.
\]

Dimensions are input/output, input/(output*time), and input*time/output respectively. Scaling all time quantities by a common factor preserves `Kc,kp`, multiplies `Ti,Td,kd` by that factor and divides `ki` by it. The gain sign follows `k`. For zero delay and the uncapped integral time, exact real-pole cancellation yields the ideal continuous feedback target `1/(1+tau_c*s)` algebraically. For nonzero delay, the synthesis is approximate.

### Using existing sampled PID

This conversion concerns the **unfiltered feedback** transfer function. `SampledPid` uses error proportional/integral action, derivative on filtered measurement, discrete integration, sample period and saturation. A series-to-parallel feedback conversion does not automatically reproduce the setpoint transfer (proportional weighting and derivative-on-measurement matter), derivative filter or sampled behavior. Choose these separately and verify a simulated loop with realistic sampling/noise/limits; the tuning routine never assigns them. A dedicated two-degree-of-freedom PID implementation or tuning of setpoint weights is separate future functionality. Existing `SampledPid` is unchanged.

```cpp
#include <control_library/pid_tuning.hpp>
#include <control_library/controllers.hpp>
using namespace control_library;

// Hypothetical simulated thermal chamber, gain 2 K/unit input.
PidTimeDelayModel thermal{2.0,20.0,0.0,2.0};
auto fit=tune_pid_time_delay(thermal,2.0);  // original SIMC
if (fit.complete()) {
    // These are illustrative simulation choices, not automatic commissioning.
    PidOptions opt;
    opt.kp=fit.kp; opt.ki=fit.ki; opt.kd=fit.kd;
    opt.sample_time=0.1;
    SampledPid simulated_controller(opt);
}
```

The analytic thermal example has Kc=2.5, Ti=16 s, Td=0, kp=2.5, ki=0.15625/s, kd=0. The direct-synthesis rule instead has Ti=20 s and ki=0.125/s.

## Numerical contract

All supplied values must meet the finite domains above; invalid arguments throw `invalid_argument`. The source uses normalized positive mantissas and separate exponents for same-sign time sums and products/ratios. Thus intermediate `q` or `|k|*q` can exceed ordinary binary64 even when the requested series and parallel gains remain finite. It does not claim correctly rounded analytic output at every last-bit range boundary or arbitrary directed-rounding correctness. Required mathematically nonzero gains must produce finite nonzero computed binary64 values (subnormal values are permitted); unsupported range returns `numerical_failure` with no partial coefficients. A mathematically zero derivative is represented as zero only for FOPDT. Both series and parallel representations are required on success, not just one. No plant stability, filter dynamics, sample time or actuator limit is inferred from a finite result.

The series and parallel fields are evaluated and materialized independently from the analytic rules. Recomputing one form from the already rounded other form is not generally equivalent, particularly for subnormal values: with `k=1`, `tau1=minsub`, `tau2=theta=0`, `tau_c=1.5`, the analytic `Kc=(2/3)*minsub` rounds to `minsub`, `Ti=minsub`, but `ki` remains approximately `2/3`, not the quotient `1` of the rounded series fields. Use the respective returned form and verify a suitably scaled model if such range effects matter. This is a materialization limitation, not an exact floating-point series/parallel identity.

## Sources

- S. Skogestad, "Simple analytic rules for model reduction and PID controller tuning", *Journal of Process Control* 13 (2003), 291-309. Eqs. (18)-(19), (23)-(25), and (35)-(36), especially sections 3.1, 3.3, 3.4 and 6.3. DOI [10.1016/S0959-1524(02)00062-8](https://doi.org/10.1016/S0959-1524(02)00062-8); [author-hosted publication](https://www.nt.ntnu.no/users/skoge/publications/2003/tuningPID/finalpaper.pdf).
- S. Skogestad, subsequent author corrections/comments on the paper, [author publication index](https://skoge.folk.ntnu.no/publications/2003/tuningPID/), and [corrections article](https://www.sciencedirect.com/science/article/abs/pii/S0959152403000957), which discusses actual derivative filtering and detuning. This implementation deliberately does not choose derivative filtering.
