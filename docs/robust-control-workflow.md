# Robust control synthesis and loop analysis

## Dynamic output feedback

Use `HInfinityOutputFeedbackPlant` when the controller uses the measurement $y$ to attenuate the effect of a disturbance $w$ on the weighted performance output $z$. The generalized plant takes inputs $(w,u)$ and produces outputs $(z,y)$.

\[
\dot x=Ax+B_w w+B_u u,\qquad
z=C_z x+D_{zw}w+D_{zu}u,\qquad
y=C_y x+D_{yw}w.
\]

The control-to-measurement feedthrough is zero. The library uses the full-order change of variables of Scherer, Gahinet, and Chilali. The feasibility problem uses a bounded search for a point satisfying the transformed LMIs. Recovery produces a controller `u = K(s)y` and a state-space model from $w$ to $z$. The solver rechecks the bounded-real inequality in the stacked plant and controller coordinates before it accepts the result. The returned controller carries the feedback sign. For the negative-feedback analysis, use $L=-PK$, where $P$ is the plant response and $K$ is the returned controller. [Scherer, Gahinet, and Chilali](https://doi.org/10.1109/9.599969), [Gahinet and Apkarian](https://doi.org/10.1002/rnc.4590040403)

Call `design_continuous_h_infinity_output_feedback(plant, gamma)` to check a specified strict bound. Use `search_continuous_h_infinity_output_feedback(plant, upper_gamma)` to tighten a feasible bound. `lower_bound` comes from invariant direct feedthrough. `search_floor` records the lower endpoint of the numerical search. The finite decision box can exclude feasible points, so an unsuccessful test can advance the numerical endpoint while feasibility at that bound remains unresolved. A budget exit can retain an independently certified controller.

## Mixed H2/H-infinity state feedback

Use `MixedH2HInfinityVertex` to minimize a bound on the H2 norm of one channel subject to an H-infinity gain limit on another. Model separate disturbances and performance outputs for each channel and use the same plant and control input matrices. The H2 channel has zero disturbance-to-output feedthrough. The H-infinity channel permits direct feedthrough.

The decisions $X=P^{-1}$ and $Y=-KX$ are common across the objectives and plant vertices. The H2 inequalities bound the controllability Gramian by $X$ and the output energy by a trace epigraph. The bounded-real inequality imposes the fixed H-infinity bound with the same storage $P$. The gain uses `u = -K*x`. The library recovers this gain and verifies the two inequalities using the closed-loop matrices. The common certificate is sufficient and can increase the achievable H2 bound. It certifies the H2 bound for each fixed convex plant mixture. The H-infinity certificate applies to the induced gain with zero initial state. [Scherer, Gahinet, and Chilali](https://doi.org/10.1109/9.599969)

The default overload searches for a strict initial point. A supplied `FeedbackCertificateSeed` provides the gain and storage when you already have both inequalities. If Phase I cannot find such a point, inspect the initialization diagnostic. An invariant feedthrough entry at or above the strict H-infinity limit proves that limit infeasible. The H2 output matrices are scaled by a common power of two for the SDP. The `h2_bound` uses physical units. `h2_output_scale_exponent` records the conversion from the normalized SDP norm and gap.

## Frequency-domain robustness

Use `analyze_frequency_robustness` for a continuous or discrete square loop, or pass its response matrices after composing the plant and controller at the desired signal break. The result reports sampled singular-value extrema for the return difference $I+L$, sensitivity $S=(I+L)^{-1}$, and complementary sensitivity $T=L(I+L)^{-1}$. Scalar crossover estimates use magnitudes and locally unwrapped phase between adjacent samples, expressed directly relative to the negative real axis to retain very small signed phase margins. For an axis crossing with subnormal angular distances, the interpolation uses the scaled small-angle ratios rather than snapping to zero. If both samples lie in the negative-real half-plane with opposite nonzero imaginary signs, the shortest local arc strictly crosses the negative real axis. A fraction that rounds to zero, one or a subnormal is then recovered using the smaller angular weight in binary units, applied at the nearer sample before frequency or magnitude interpolation loses that weight. A strict crossing can have a frequency that rounds to an endpoint; it remains a crossing, with the established equal-represented-frequency deduplication. Ordinary interior interpolation, actual axis and flat samples, and the gain-crossing rule are unchanged. Near unit magnitude, a rounded complex hypot of one is not an exact unity level: the signed dyadic square sum $|L|^2-1$ determines the represented sample side. The level gap is recovered as $|(|L|^2-1)|/(|L|+1)$ in separate binary units. For a strict bracket with a nonaxial endpoint close to one, both level gaps are recovered to avoid amplifying the subtraction's rounding error; the magnitude-interpolation fraction can then be applied to a wide frequency interval before it underflows. This removes phantom gain crossings and recovers strict brackets hidden by equal rounded magnitudes, without moving actual unity samples or changing the sampled phase-axis and all-frequency diagnostics. The return-difference rank criterion remains relative to $1+\|L\|_F$; if that denominator overflows, the MIMO solve and comparison use scaled units and restore the representable singular values. For exactly diagonal MIMO loop matrices the singular values and sensitivity gains are evaluated independently in each scalar channel, without a common SVD scale or explicit inverse. This preserves representable weak return differences with very different channel magnitudes. The same relative rank criterion is applied; any nonzero off-diagonal coupling uses the general MIMO path. For a real SISO sample, the exact represented inequality $|1+L|\leq t(1+|L|)$ determines ambiguous numerical ties; a nonnegative real loop has relative difference exactly one. This can prevent a rounded quotient from spuriously equaling the tolerance (for example $L=-1/2$ and the binary64 value nearest $1/3$); true equality remains singular. Complex and MIMO numerical comparisons and the separate all-frequency certificates are unchanged. Discrete frequencies are in rad/s up to $\pi/T_s$. Refine the grid around resonances and crossings. A finite grid can miss an extremum and does not establish internal stability. The singular values use the channel coordinates supplied to the function. [Doyle and Stein](https://doi.org/10.1109/TAC.1981.1102555)

For an all-frequency claim, `certify_loop_robustness` checks a supplied storage on the nominal negative-feedback realization. It tests a strict continuous or discrete bounded-real inequality for $S$ under additive loop uncertainty, or for $T$ under output-multiplicative uncertainty. A successful result implies stability for stable perturbations with induced norm strictly below the returned radius. The states of interconnected components must be part of the realization for the check to cover their internal dynamics. [Boyd and coauthors](https://people.eecs.berkeley.edu/~elghaoui/pubs_lmi_book.html)

Severe cancellation in the negative-feedback state matrix is checked in the represented original coordinates before issuing a radius. The exceptional path requires the return difference and its solves to satisfy exact binary residuals and the corrected state matrix to be representable. If the rounded closure changes, the normalized input/output maps and storage product must also be exactly representable; symmetric dissipation entries are then formed with a single rounding. If these conditions cannot be established, the function returns `numerical_failure` and zero radius, rather than certifying an approximate cancellation. The ordinary well-posedness and strict slack tolerances are unchanged. This check is not a general interval-arithmetic certificate.

## Example and benchmark

Run `example_robust_servo_design` to design output feedback for an unstable servo mode with load disturbance and sensor noise. The program reports sampled loop sensitivity and solves a mixed design on a separate full-state mode.

```sh
cmake --build build --config Release --target example_robust_servo_design benchmark_robust_control_workflow
ctest --test-dir build -C Release -R example_robust_servo_design --output-on-failure
```

Run `benchmark_robust_control_workflow` from the build directory or its `Release` subdirectory. Timings depend on the fixture dimensions, conditioning, and solver tolerances.

The table gives p50 and p95 in milliseconds from 20 repetitions after two warm-ups. Each timed call includes the reference check. The Windows x64 Release runs were unpinned.

| Workload | GCC p50 / p95 | MSVC p50 / p95 |
| --- | ---: | ---: |
| Fixed-bound dynamic output feedback | 1.760 / 3.153 | 1.883 / 2.042 |
| Three-step output-feedback gain search | 12.742 / 14.130 | 20.326 / 26.626 |
| Seeded mixed state feedback | 0.825 / 0.952 | 1.348 / 1.459 |
| Continuous and discrete all-frequency certificate checks | 0.0047 / 0.0048 | 0.0096 / 0.0101 |
| 101-point continuous MIMO grid | 0.106 / 0.110 | 0.173 / 0.181 |
| Two 101-point SISO grids, continuous and discrete | 0.125 / 0.149 | 0.143 / 0.155 |

## Numerical verification

The native Release suites passed 62/62 tests on GCC and 61/61 on MSVC. The output-feedback checks include a double integrator stabilized by a full-order controller using position measurements. An independent MIMO driver reconstructs the closed-loop matrices with nonzero disturbance, actuator and measurement feedthrough. The minimum storage eigenvalue was 0.01772 and the maximum eigenvalue of the physical dissipation matrix was −0.11592 for the prescribed gain bound 2.

The scalar mixed fixture has an active H-infinity constraint. The common-storage optimum has gain 1 and squared H2 bound $15/44$. The independent replay recovered gain 1.000011 and a squared bound of 0.3409141. A separate two-state fixture with direct H-infinity feedthrough attained a squared bound of 0.618041 against the analytical optimum 0.618034. Tests also vary H2 output units by a factor $2^{350}$ and distinguish unresolved initialization, proved feedthrough infeasibility, and iteration exhaustion.

Frequency tests check continuous and discrete scalar responses, nonnormal multivariable loops, isolated and multiple crossings, singular return difference, and known all-frequency bounds. A realization with an unstable hidden state fails the storage check even when its sampled loop response is zero.

All 561 prior SciPy comparisons passed. Driver dependency checks preserved the reference configuration where possible, and 17 of the 22 drivers were relinked against the new archive. All comparison logs matched the previous revision. Run the public C++ synthesis and frequency checks with the following CTest selection.

```sh
ctest --test-dir build -C Release -R 'robust_state_feedback|robust_output_feedback|frequency_robustness' --output-on-failure
```
