# ControlLibrary AVR Experimental ? one Arduino ZIP

Private installable-source candidate, native verification in progress.
Use a single ZIP and a single main include (no manual compiler flags, no
separate Eigen/AVRSTL dependency). Do not combine with another ControlLibrary,
ArduinoEigen, AVRSTL, or V4 provider variant in the same sketch library search.
Desktop ControlLibrary and existing V4/modern provider remain separate and
unchanged.

    #include <ControlLibrary.h>

After the root's actual package compile/validation and delivery, Arduino IDE:
Sketch > Include Library > Add .ZIP Library; select the single package.
File > Examples > ControlLibrary AVR Experimental. Select a compatible stock
AVR board. No hardware upload performed in this work.

## Current API surface in this candidate

- Real Eigen 3.4.1 raw original files, fixed Core/LU and small numerical types,
  accessible immediately; fixed finite-max Matrix/validated caller-owned Map.
- Portable SampledPid/PID and hysteresis relay, clamp/dead zone/slew limiter,
  first-order lowpass, fixed moving average, running moments and scalar
  Kalman. Corrected tiny covariance gain/Joseph calculation included as a
  separate exact source candidate; tiny+ordinary actual AVR regression is
  required before delivery, not inferred from source math.
- FixedDiscreteStateSpace, fixed_discrete_step/output, fixed_state_feedback,
  FixedDiscreteObserver (Luenberger), finite-horizon Gramians, Krylov matrices
  and numerical pivot rank, a genuine Eigen finite-horizon LQR backward step
  with fixed-size Cholesky decomposition. No replacement matrix library or
  arbitrary architecture-based algorithm blacklist. Templates and documented
  represented size limits, actual SRAM/stack/temporary cost, and compiler
  capability determine availability.

One main include makes all these source APIs visible. Examples are separate to
avoid instantiating all heavy algorithms in one tiny AVR image. An exposed API
is not automatically a certified runtime method. Exact provider-only default
Arduino Uno CLI compile/link has actual small Fixed Core/LU, bounded Map and
two-TU profile proof; original-file earlier bare AVR simulations exercised
fixed small Core/LU, bounded storage and small LLT/LDLT, with distinct adapter
generations. This combined package is a fresh source candidate requiring
actual Arduino auto-discovery, compile/link, size and offline known-answer
execution for the chosen examples. No runtime or physical timing or universal
heap claim.

## Examples

- FixedCoreLUSmoke, BoundedCoreSmoke, TwoTUProfile
- HeaterPid, HysteresisTemperature, PortableControlSmoke
- ScalarSignalEstimation, PortableV2FloatSmoke, PortableV2DoubleSmoke,
  ScalarKalmanTinyCovarianceSmoke
- FixedStateSpaceObserver, IndependentFixedStateSpaceSmoke
- FixedFiniteHorizonGramians, IndependentFixedGramiansSmoke
- FixedKrylovRank, IndependentFixedKrylovSmoke, FixedLqrStep

All are simulated or offline/debugger-visible exercises, no physical actuator
control. Use an active profile_consistent() check in every application C++ TU
through the main header, as examples do. See provider notes and method guides.

## Exact support and limitations

Stock AVR-GCC 7.3 / avr-libc 2.0.0, binary32 float/double/long double, 16-bit
native pointers/size_t/int/default Eigen Index. Do not mix other providers,
unsupported EIGEN macros, assertions-disabled or alternate exception/backend
profiles. Source files are byte-pristine 530-file genuine Eigen, but the
external private assertion/BF16/sentinel/log2/nested_eval and AVRSTL/limits
adapters change preprocessing semantics. Genuine selected AVRSTL raw headers
are not the complete compiled STL runtime; no new/delete replacement is
introduced. Other upstream Half/cache/unrelated width and unbounded dynamic
memory hazards remain. More boards and algorithms can be added after actual
proof, not artificially capped. Board memory and stack availability measured
per sketch; compile/link resource figures exclude actual worst-case runtime
stack. No blanket Sparse/QR/SVD/Eigenvalues/general complex/half or any
physical-system deployment claim.

Original Eigen and AVRSTL license/author notices retained; package is not
relicensed MIT-only. No publication or installation by this source recipe.
