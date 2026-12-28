# Sampled-data LQR and discrete LQI

The two functions in `tracking_design.hpp` reuse the library's existing
stable DARE solver. Check `result.controller.complete()` before using its
gain.

- `design_sampled_lqr` discretizes both the plant and the continuous
  running cost under zero-order hold, then supplies all three discrete
  blocks to the cross-weight DARE. In general the resulting state-input
  cross term is nonzero even if the continuous cross term was zero. This
  corresponds to the design task of MATLAB's [lqrd](https://www.mathworks.com/help/control/ref/lqrd.html),
  with the library's own validation and API. For x'=u and Q=R=1 at Ts=0.5,
  the exact blocks are (0.5, 0.125, 13/24). With x=1 and held input -2
  the interval cost is 13/6, not 2.5. This is a linear unconstrained
  design, not a sampled nonlinear controller.
- `design_dlqi` integrates every output error of a discrete model. State
  order is [x; z] with z[k+1] = z[k] + Ts*(r[k]-Cx[k]-Du[k]). The returned
  augmented model describes the feedback plant, and `reference_input`
  adds the reference term to its update. The law is u[k]=-K[x[k];z[k]].
  A nonzero D contributes to the integrator's input dynamics; omitting it
  would change the design. This is the standard discrete tracking setup
  documented under [lqi](https://www.mathworks.com/help/control/ref/ss.lqi.html).
  The caller chooses reference data and initialization and handles
  saturation, anti-windup and estimation. In particular integral action
  alone does not make an unreachable reference feasible.

Tests check the exact scalar cost and Riccati solution and use a separate
plant loop to check tracking with nonzero feedthrough. They also reject a
negative integral penalty and do not accept an unreachable augmented
mode.
