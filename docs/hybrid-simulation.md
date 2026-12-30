# Timed hybrid simulation

`simulate_hybrid_system` simulates a finite list of modes in increasing or decreasing time. Each mode has a timed ODE right-hand side and ordered scalar guards. A guard specifies an `ODEEventDirection`, target mode, and reset map. The existing Dormand–Prince terminal-event integrator is called once per continuous mode segment with the mode's guards in declaration order. It localizes the earliest reported terminal guard; exact simultaneous roots follow the ODE event ordering, with guard declaration order as the deterministic priority. Direction uses the underlying ODE solver's physical-time convention.

Each reset record includes its event time, guard index, source and destination modes, and left/right states. The output sample sequence stores both states at the same timestamp. `initial_guard_policy` explicitly selects whether an initial state within `guard_value_tolerance` of a guard fires immediately or is ignored. Initial firing explicitly ignores the guard direction; subsequent immediate
surface checks do not. After a reset, exact zero guards in the newly active
mode are checked immediately. An any-direction guard can fire on the surface.
For a rising or falling guard, a small local flow probe must show a strictly
positive or negative change respectively in increasing physical time. A flat
probe does not show a directed crossing and is not grounds for another reset.
An unrepresentable probe time or state gives a numerical failure rather than
calling a guard with nonfinite arguments. Immediate surface chains are resolved
by lowest eligible guard index.

A clamp/hold mode illustrates why this distinction matters: when a reset puts
a state exactly at a threshold and the new mode holds it there, a directed
threshold guard must not cause another reset simply because its value is
still zero. The following example switches at 0.5 s, resets the scalar state
to zero, and completes at 1 s with exactly one reset.

```cpp
#include <control_library/hybrid_simulation.hpp>

int main() {
    using namespace control_library;
    HybridMode heating, hold;
    heating.dynamics = [](double, const Vector&) { return Vector::Ones(1); };
    heating.guards = {{[](double t, const Vector&) { return t - 0.5; },
                       ODEEventDirection::rising, 1,
                       [](double, const Vector&) { return Vector::Zero(1); }}};
    hold.dynamics = [](double, const Vector&) { return Vector::Zero(1); };
    hold.guards = {{[](double, const Vector& x) { return x[0]; },
                    ODEEventDirection::rising, 1,
                    [](double, const Vector& x) { return x; }}};
    HybridSimulationOptions options;
    options.ode.initial_step = 0.5;
    options.maximum_resets = 4;
    const auto result =
        simulate_hybrid_system({{heating, hold}}, 0, Vector::Zero(1), 0.0, 1.0, options);
    return result.complete() && result.resets == 1 && result.mode == 1 &&
           result.reached_time == 1.0 && result.state.isZero(0.0) ? 0 : 1;
}
```

For backward simulation, provide the desired reverse transitions and reset
maps yourself; reversing the time interval does not invert the graph or resets.
Use a local elapsed-time perturbation `sqrt(epsilon)` seconds rather than scaling the step by the absolute clock origin. If this would leave the floating-point time unchanged, move to its nearest representable neighbor in the integration direction. Use the actual elapsed time between the two supplied clock values for the linearized state probe, and reuse the exact same flow probe for all simultaneous directed zero guards. A fused multiply-add fallback preserves a finite linearized state when its intermediate product alone overflows. Truly nonrepresentable probe arguments still report numerical failure without calling the guard. On coarse clock grids a single ULP may itself be large; the probe remains a numerical observation, not a proof of local direction or completeness for tangential/multiple roots. Reset order, physical-time sign convention and callback counts are unchanged.

`maximum_resets` bounds transitions. Reaching it returns `NumericalStatus::max_iterations` at the unresolved left state and explains that progression stopped. ODE work and failures propagate through the result, including a non-success status when time could not advance or event progression was not resolved. Callback outputs must be finite and retain the initial state dimension.

This composes finite-mode flows and reset maps with terminal event localization. It does not provide Zeno detection, proof of completeness for tangential or multiple roots, invariant-set reasoning, or guarantees for ill-conditioned reset chains. Reset limits are the explicit protection against unbounded immediate transitions. For broader hybrid-system theory, see Goebel, Sanfelice, and Teel, *Hybrid Dynamical Systems: Modeling, Stability, and Robustness*, Princeton University Press, 2012. Numerical flow and event localization inherit the limitations documented for the Dormand–Prince integrator.
