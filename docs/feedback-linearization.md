# Pointwise input-output feedback linearization

**API:** control_library/feedback_linearization.hpp, InputAffineSisoModel, input_output_feedback_linearize(), feedback_linearization_track().

This method evaluates the continuous-time input-output feedback linearizing law of a smooth SISO (single-input, single-output) input-affine model

    xdot=f(x)+g(x)u,   y=h(x).

The state may have dimension greater than one or two. The input and measured output are scalar. Supply finite analytic f, g, h and the column gradient of h. For relative degree two also supply the analytic gradient of L_f h=grad(h)^T f. These callbacks must describe the same mathematical model; this routine does not derive or verify their consistency by finite differencing. Required callbacks are evaluated once at the supplied state, with no numerical actuation, plant simulation, or hidden state.

## Relative degree and derivatives

For relative degree one:

    L_f h=grad(h)^T f,   L_g h=grad(h)^T g,
    a=L_f h,           b=L_g h,
    ydot=a+b*u.

For relative degree two, the caller must establish the structural condition L_g h=0 identically on the applicable neighborhood or trajectory region and nonzero L_g L_f h there. At an evaluated state the method requires exact represented L_g h=0 before it evaluates the gradient of L_f h. Then:

    a=L_f(L_f h)=grad(L_f h)^T f,
    b=L_g(L_f h)=grad(L_f h)^T g,
    yddot=a+b*u.

The **pointwise zero check is necessary in this implementation, not a proof of structural relative degree two**. For example, f=(x2,0), g=(x2,1), h=x1 at (0,0) gives L_g h=0 and L_g L_f h=1 at that point. A formal degree-two evaluation with v=1 gives u=1, but the original dynamics have ydot=x2*(1+u), so with constant u=1 the actual second output derivative there is 2. Away from the point L_g h is not identically zero. The caller must establish the structural assumption independently; the method does not identify a relative degree from a single zero.

The nonzero decoupling threshold is exact on the represented analytic operands: |b| must be strictly greater than minimum_decoupling_gain. The default zero still excludes an exactly zero decoupling gain. Choose a meaningful positive threshold in the caller's derivative/input units when small gains are unsuitable. A diagnostic b rounded to zero or to the threshold does not replace the exact comparison.

## Virtual input and reference tracking

For a desired scalar virtual output derivative v, input_output_feedback_linearize requests the ideal unconstrained input

    u=(v-a)/b.

The tracking wrapper lets the caller supply reference r, rdot, rddot and positive gains. With e=y-r, degree one requests

    v=rdot-k*e.

Under the ideal structural model and exact cancellation, e_dot=-k*e. Degree two requests

    v=rddot-k_p*e-k_d*(L_f h-rdot).

Under the same assumptions, e_ddot+k_d*e_dot+k_p*e=0. Positive active gains define Hurwitz continuous ideal output error dynamics. The method is a pointwise calculation, not automatic tuning, an integrator, or a sampled control stability result.

A finite accepted represented input must lie within the configured input interval. Out-of-limit ideal inputs are rejected rather than silently saturated; saturation generally destroys exact cancellation. The optional maximum_virtual_residual is an exact absolute residual tolerance in virtual derivative units. Positive infinity (default) requests residual diagnostics only. For a useful quantitative bound choose a finite tolerance appropriate to the model and units.

The accepted input is available only when complete() is true. Unconstrained input and Lie diagnostics can still help explain rejection. The reported residual is the rounded magnitude |a+b*u-v|; check residual_exact_zero and the configured finite tolerance if exact cancellation matters. An exact nonzero residual can round to zero. A rounded diagnostic a, b or v can also overflow while a finite ratio is recoverable.

## Numerical range and rounding

The Lie products, virtual request, numerator and residual comparisons accumulate exact signed dyadic products of the represented callback values and gains. The tracking wrapper expands reference errors and L_f h terms directly, avoiding premature rounding or overflow in contributions that cancel. The unconstrained ratio starts with an extended-exponent numerical estimate. Exact lower/upper midpoints then check the nearest-even rounding cell using the original numerator and decoupling dot product, including subnormal and overflow boundaries. At most eight candidate checks are attempted; failure to establish the rounded result fails closed. This is a represented-input algebraic rounding result, not a guarantee of correct model derivatives or exact real continuous trajectories.

The exact residual is a **net virtual derivative residual**, not a ratio to potentially huge cancelling contributors. For instance, a=M+1, b=M, v=0 with M the largest finite binary64 value gives rounded ideal u=-1; rounded a and b both appear M, yet exact net residual is 1. A finite residual tolerance below 1 rejects it.

The supported environment is ordinary IEEE binary64 nearest-even with gradual underflow. Runtime probes reject detected unsupported environments without forcing a rounding mode; each required analytic callback is followed by a supported-environment recheck before further callbacks or exact arithmetic. Callback side effects, including changed flags or mode, are not rolled back; a detected unsupported mode yields no input. Nonstandard unmasked traps and undetected inconsistent hardware controls are outside the supported domain. The numerical method may set normal floating-point exception flags. This dense pointwise controller makes no hard real-time performance claim.

## Internal dynamics and physical scope

Output error dynamics do not imply internal state stability. If the relative degree is below the state dimension, unobservable/internal zero dynamics must be analyzed separately. For example, x1dot=u, x2dot=x2, y=x1, u=-k*x1 drives the output error toward zero in the ideal model while x2 grows. Even when dimensions coincide, structural regularity, model validity and the relevant operating domain are separate assumptions.

No conclusion is made about robust stability, changing model parameters, sensor noise, sampled/held-input behavior, actuator feasibility beyond the configured numerical interval, or physical safety. A sampled implementation requires its own sampling/control design and validation. The routine neither sends commands to hardware nor implicitly clips or integrates a continuous law.

## Scalar laboratory example

    InputAffineSisoModel model;
    model.state_dimension=1;
    model.drift=[](const Vector& x){return Vector::Constant(1,-x(0)*x(0));};
    model.input_field=[](const Vector& x){return Vector::Constant(1,x(0));};
    model.output=[](const Vector& x){return x(0);};
    model.output_gradient=[](const Vector&){return Vector::Ones(1);};
    FeedbackLinearizationReference reference;
    reference.output=1.;
    auto result=feedback_linearization_track(model,Vector::Constant(1,2.),reference);
    // At x=2: a=-4, b=2, v=-1, u=1.5. At x=0: b=0, no input accepted.

This is a normalized academic example only, not a hardware model or general commissioning recommendation.
