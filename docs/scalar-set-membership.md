# Streaming scalar bounded-error set-membership estimation

`ScalarSetMembershipEstimator` in `control_library/scalar_set_membership.hpp` is a deterministic estimator for one unknown **constant real scalar** and closed affine measurement strips. It complements least-squares, stochastic covariance, estimability, and reference-governor methods: it intersects the supplied hard data constraints instead of fitting a point estimate or selecting a reference move from an already feasible anchor.

## Model and exact intersection

Supply a finite closed prior `[pL,pU]` and observations

```
l_i <= a_i*theta + b_i <= u_i.
```

All six prior/row endpoints and coefficients must be finite, and every lower observation endpoint must be no greater than its upper endpoint. The observation intervals are inputs, not computed from a probabilistic standard deviation. For `a_i>0`, the corresponding exact real parameter interval is `[(l_i-b_i)/a_i,(u_i-b_i)/a_i]`. A negative coefficient reverses the endpoints; a zero coefficient either imposes no parameter restriction (its intercept is in the observed interval) or contradicts all parameters. The observations need not be equally spaced or have timestamps.

The intersection has real lower endpoint `L=max(pL, every row lower)` and upper endpoint `U=min(pU,every row upper)`. Each is retained as its original terms `(first-second)/positive_denominator`. The update compares two such rational numbers using the exact sign of `firstA*denB - secondA*denB - firstB*denA + secondB*denA`. It does not first round a difference, product or ratio. A strictly tighter bound replaces the old one; an exact tie retains the prior or earliest supplying observation. Real inconsistency is either an impossible zero-coefficient observation or the exact comparison `L>U`.

This works because the intersection of real closed scalar intervals is again one interval or empty. Retaining only both extrema loses no future intersection information; a later observation cannot restore an empty intersection. The object counts valid observations, including those received after its first real contradiction, but the first contradiction and active bound-pair sources remain available until `reset`. It does not reject gross observations as outliers, forget old constraints or silently relax bounds. Invalid observations and resets throw before committing state.

## Represented endpoint enclosures and real consistency

`snapshot()` reports the original exact-real intersection separately from what finite binary64 parameter values can satisfy:

- If the real set is empty, both real endpoint enclosures and `represented` are absent. `conflict` distinguishes a constant-observation contradiction from opposing exact bounds, and `first_conflicting_observation` records the first such observation. The active lower/upper source observations are a witness pair for incompatible bounds; for a constant-observation conflict they are the last active bounds.
- If the real set is nonempty, `lower` and `upper` each give its endpoint's adjacent finite binary64 `floor` and `ceiling`. When equal, the real endpoint is exactly represented. Otherwise it lies strictly between those two consecutive numerical values. Both zero signs are represented by canonical `+0` in the output.
- The entire represented feasible set is the binary64 lattice interval `[lower.ceiling,upper.floor]` if these inward endpoints are ordered. `represented` is absent if this interval is empty, even when `real_feasible()` is true. Do not use outward enclosure endpoints as admissible point estimates.

The lattice search brackets each exact bound within the original finite prior, uses exact original-term signs at each midpoint and closes on identical or adjacent values. It maps negative and positive binary64 encodings to a monotone unsigned integer key with only one numerical zero. Each endpoint needs at most 64 midpoint comparisons. Adjacent endpoint inequalities are checked, and the reported inward extrema are independently checked against both exact active bounds. Because these are the maximum lower and minimum upper bounds of all accumulated observations, every earlier observation is satisfied by every represented value between the inward endpoints. The operation retains only two active bound records and fixed-size exact-accumulator scratch; there are no per-observation growing matrices, allocation-dependent histories, or unbounded searches. Observe is constant work in the number of earlier samples; a query has two fixed bounded lattice work budgets. These are algorithmic bounds, not measured execution times.

For example, `3*theta=1` has the exact real singleton `theta=1/3` but no binary64 parameter that satisfies equality exactly. Its two endpoint enclosures are the same adjacent bracket and `represented` is absent. Treating a rounded `1/3` as exactly feasible would be wrong. Similarly, a lower bound `1+2^-1074` and upper bound `1` are genuinely incompatible despite both nearest rounded values being `1`. Large finite offsets can overflow an ordinary numerator, e.g. `M*theta-M=M` with the largest finite positive binary64 `M` has the exact feasible solution `theta=2` when inside the prior.

## Example: scalar gain calibration

```cpp
#include <control_library/scalar_set_membership.hpp>
using namespace control_library;

ScalarSetMembershipEstimator gain(0.,10.);
(void)gain.observe({2.,1.,4.,6.});   // theta in [1.5, 2.5]
(void)gain.observe({-4.,3.,-5.,-3.}); // theta in [1.5, 2]
const auto bounds=gain.snapshot();
if(bounds.represented) {
    // All represented admissible gains are between 1.5 and 2, inclusive.
    const double lo=bounds.represented->lower;
    const double hi=bounds.represented->upper;
    (void)lo; (void)hi;
}
```

A supplied interval should conservatively cover the actual measurement and model error, including rounding of externally calculated limits. The supplied coefficients `a_i` and intercepts `b_i` are treated as exact; when they are measured or uncertain, the observation interval/model-error bound must conservatively cover their uncertainty throughout the relevant parameter prior, or a method explicitly designed for errors-in-variables or uncertain-regressor set membership should be used. The method cannot establish that the real parameter is constant, the model is affine and correct, the prior contains the true parameter, or the observation errors obey their asserted bounds. Inconsistent intervals identify a conflict among the supplied assumptions/data, not the faulty sensor or cause. A small intersection is not a probability, confidence interval, uncertainty covariance, multidimensional identifiability proof, robustness or physical stability certificate. Changing parameter values or intentional forgetting requires a different model and algorithm. This scalar method does not estimate multiple coupled unknowns.

## Arithmetic and verification

The supported environment is ordinary, nontrapping IEC 559 binary64 with strict compiler floating-point semantics, FE_TONEAREST and detected gradual underflow. The method refuses detected unsupported arithmetic and never forces the caller's rounding/flush mode. Probe standard exception flags are restored on successful flag handling; ordinary evaluation may raise flags. A caller must not asynchronously alter its floating environment while an operation is executing. Uniform finite ranges, exact-zero tests, and an exact signed product-sum accumulator are used; a bounded fixed number of products is sufficient, including subnormal products and products outside standalone binary64 range. The API returns no approximate result on a search-consistency failure.

The focused test contains frozen exact rational fixture sequences, extreme and adjacent representable boundaries, real-but-unrepresentable singletons and intervals, exact tie attribution, incompatible rounded aliases, signed zero, constant rows, rollback, reset/copy independence, and standard floating-mode refusals. The independent reference uses exact rational full-prefix intersections and directed enclosures rather than the streaming C++ bound recurrence or C++ lattice coding.
