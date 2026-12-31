# Portable embedded ControlLibrary foundation

`control_library/embedded.hpp` is a header-only C++11 facade, independent of Eigen, desktop exception-based APIs, dynamic allocation, standard-library containers, virtual dispatch, RTTI, and Arduino itself. Use `control_library::embedded` explicitly. The existing desktop `control_library::SampledPid` and all desktop methods remain unchanged.

The portable subset is a capability choice, not an Arduino-architecture prohibition. Every portable template can be instantiated wherever its scalar arithmetic, compiler dialect, flash and RAM footprint are supported. The AVR ATmega328P normally uses binary32 `float` and `double`; ESP32 and STM32 variants may provide binary64 `double`. The templates default to `float` on every target, and accept explicit `double`. Do not substitute binary32 for a desktop method whose proof requires binary64. A particular small board's actual available RAM, flash, stack and runtime must be measured for the chosen sketch and instantiated algorithms. No dynamic allocation, automatic hardware actions or blanket restriction to PID is imposed by this interface.

## Sampled P, PI, PD and PID

Construct `SampledPid<Real>` (default unconfigured) and supply `PidOptions<Real>` to `configure`. Convenience aliases `Pid` and `PidSettings` explicitly use `float`. Set unused gains to zero to select P/PI/PD without a separate implementation. The sample period is a finite positive duration and output limits must be finite and strictly ordered (`minimum_output < maximum_output`). Default limits are native finite machine bounds; select meaningful physical bounds for the application. Gains and derivative time constant are finite; filter time constant is nonnegative. Negative proportional/integral/derivative gains are supported, including reverse plant gain. Configuration and reset return `Status` and are transactional on failure. An enabled integral requires a positive represented `Ts/2`; if that cached coefficient rounds to zero, configuration refuses it. An enabled derivative requires a finite strictly positive cached `1/(Ts+tau)`; configuration refuses an unrepresentable or zero reciprocal.

```cpp
#include <ControlLibrary.h> // separate Arduino distribution's forwarding header
using namespace control_library::embedded;
Pid regulator;
PidSettings settings;
settings.kp = 0.6f;
settings.ki = 0.25f;
settings.kd = 0.05f;
settings.sample_time = 0.1f;
settings.derivative_filter_time_constant = 0.2f;
settings.minimum_output = 0.0f;
settings.maximum_output = 1.0f;
const Status configured = regulator.configure(settings);
float command = 0.0f;
if (succeeded(configured)) {
    const Status step = regulator.step(25.0f, 20.0f, command);
    if (!succeeded(step)) {
        command = 0.0f; // caller policy, not an automatic safety claim
    }
}
```

Call `step(r,y,output)` once per intended fixed interval. It computes the parallel recurrence

```
e = r - y
I_candidate = I_previous + Ts*(e + e_previous)/2
D = tau/(tau+Ts)*D_previous + (y-y_previous)/(tau+Ts)
u_raw = kp*e + ki*I - kd*D
u = clamp(u_raw, minimum_output, maximum_output)
```

The first successful sample seeds previous error and measurement from itself; the first integral increment is `Ts*e`, and the derivative is zero. Derivative-on-measurement avoids a direct setpoint derivative kick. After strict preceding upper/lower clipping, reject an integral increment whose command contribution `ki * deltaI` would move further into the same clipping limit; accept an inward increment. Exact comparison of the sign of the represented error sum avoids manufacturing an opposite direction at an overflow. Negative `ki` reverses the increment direction. Equality to a command limit is not clipping. `saturation()` and `integration_blocked()` report the last successful sample. `reset(I,y)` clears derivative and clipping history; its next sample seeds fresh history. Ordinary copies are independent fixed-memory controller values.

The recurrence and chronology match the existing desktop PID's ordinary mathematical policy, but this is explicitly a native-precision portable backend, not a byte-identical replacement for its range-certified binary64 implementation. The portable backend caches the measurement slope `1/(Ts+tau)` and decay at configuration and bypasses disabled integral/derivative updates. Desktop computes a related derivative expression in a different floating operation order and retains disabled diagnostic memory. For nonzero gains and ordinary scales, the same represented sequence should agree to appropriate target rounding; tests check desktop parity and explicit binary32 cases. The embedded integral memory remains at the configured/reset value when ki is zero; the disabled derivative memory remains zero. No desktop algorithm, exact accumulator, feature, or ABI is removed or silently replaced.

A small regrouping rescues an overflowing error-sum or measurement difference when individually scaled terms produce a finite result. Other unresolved nonfinite native intermediates return `Status::numerical_failure` before state/output publication. This includes a genuinely overflowing unclamped command even if the configured finite bounds would have hidden it. An underflowed finite zero is ordinary native precision, not an exactness guarantee. The portable arithmetic assumes the target default ordinary format with gradual underflow where it is supported; if a platform uses flush-to-zero, native finite coefficient/state underflow can instead be refused or lose tiny terms. No FENV capability or universal gradual-underflow proof is assumed. Use a sensible numeric scale and the target default round-to-nearest, ordinary nontrapping settings. This portable code does not require, query, or force a floating-environment API on AVR. Fast-math/finite-only assumptions are rejected at compile time because they invalidate finite-result checks. A failed `step` leaves the output reference, configuration, state, saturation and diagnostic memory unchanged; the caller must explicitly choose a policy and timing for failure recovery. This is a control primitive, not a real-time scheduler, physical limiter or validated safety controller.

## Hysteretic on/off decision

`HysteresisRelay<Real>` (aliases `Relay`, `RelaySettings`) is a separate small portable method. Configure finite `low_output < high_output`, nonnegative `half_width`, direction (`high_when_below` for a heater or `high_when_above` for a cooler), and initial logical state. It uses represented `e=r-y`. In high-when-below mode choose high for `e > half_width`, low for `e < -half_width`, and retain state in between, including exact threshold equality. The reverse direction inverts those comparisons. Zero half-width is allowed; equality still preserves the previous state. No hardware I/O or fault/safety classification occurs. Failed configure/reset/step preserve state/output.

Both example sketches simulate a small thermal plant and print values over Serial. They access no actuator pins. Their unsigned `millis()` difference is wrap-safe for this bounded interval, but timing/jitter and missed samples are the caller's responsibility in a physical application.

## Build and resource scope

The canonical portable headers are `include/control_library/embedded.hpp` and `include/control_library/embedded/`. The Arduino installable distribution must include these same bytes under `src/control_library/`; its small `src/ControlLibrary.h` forwards to the portable facade. Do not copy all desktop `.cpp` files into the Arduino library `src` hierarchy: Arduino's recursive compilation would pull unsupported and unused desktop dependencies into minimal sketches. Advanced optional desktop-based methods may be packaged separately when the selected target actually supports the toolchain, dependencies, numeric format, and memory. This is not a blanket AVR method limit.

PID retained storage consists of fourteen native scalars and a byte of status bits, plus target-dependent padding. Relay retains three scalars, an enumerated direction, initial/current state and validity booleans. There is no growing history and all computation is bounded per call. Configuration performs divisions once; a successful ordinary sample uses scalar operations without division or dynamic storage. These are source/storage bounds, not a measured baud rate, Flash/RAM, stack size or runtime guarantee. The portable test checks sizes conservatively; the actual board builder must report its exact linked program and global memory/storage usage.

Source verification includes native-precision rational test construction, disabled state behavior, transactional failure, sign-aware previous-saturation logic, derivative filtering, fixed-memory relay threshold/equality, AVR-compatible C++11 syntax and include discipline, plus a desktop parity client that leaves the real desktop class untouched. Actual compiler, board core/toolchain, binary size and hardware tests are separate gates; the source-only prototype itself claims none.