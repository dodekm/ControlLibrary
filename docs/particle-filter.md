# Bootstrap particle filter

`ParticleFilter` implements a discrete-time bootstrap (sampling-importance-resampling, SIR) filter. Its particle matrix stores particles by row, and its constructor assigns uniform weights. At each update, the callback propagates each previous particle through the transition using the supplied held input, then the observation callback returns the log likelihood of the observation at the end of that interval. Thus the timing is `x[k] --propagate(u[k])--> x[k+1] --weight(y[k+1])--> posterior`.

Weights are normalized by subtracting their maximum log weight before exponentiation.
Between resampling operations, the filter retains these relative log weights separately
from the reported normalized linear weights. Consequently a finite likelihood can reduce
a displayed weight to zero by rounding without irrevocably removing that particle:
later observations can restore its support. A genuinely impossible observation
(negative-infinite log likelihood) removes support instead. If a finite relative log score has no finite binary64 high part, the update
reports numerical failure rather than silently treating it as impossible. In the
extreme-score regime a compensated residual retains small evidence differences;
both stored parts still have finite precision.
The moments additionally retain contributions from finite supported log masses
whose linear values are subnormal or round to zero: multiplying a tiny probability
by a large state or centered state product before rounding can leave a representable
mean or covariance contribution. The ordinary group's center/covariance and scaled
rare corrections retain the weighted **population** covariance (not an unbiased
sample covariance). Reported linear weights and effective sample size still use
binary64 display weights; multiplying those displayed weights by the particles
alone need not reconstruct all retained moments. Unrepresentable final moments
fail the update without commit. The returned state and covariance are the weighted posterior mean and population covariance, computed before any resampling. Effective sample size is `1/sum(w_i^2)`. When it falls below the configured fraction of the particle count, systematic or stratified resampling replaces the internal particles and resets their weights to uniform. Set the method to `ParticleResampling::none` to retain weighted particles. The random engine is caller-owned (`std::mt19937_64`), allowing deterministic seeded runs.

The standard propagator has signature `Vector(previous_state, held_input, random_engine&)`; it can add process noise or implement a deterministic model. For models that can write into caller-provided storage, `update_in_place()` accepts an `InPlacePropagator` with signature `void(previous_state, held_input, random_engine&, Eigen::Ref<Vector> next_state)`. The filter sizes this view to the state dimension and reuses its storage. The callback must write every coordinate and must not retain the view after it returns. This avoids allocating a returned dynamic vector for every particle; the measured speedup depends on particle count, state dimension, and callback cost.

The log-likelihood callback has signature `double(next_state, measurement)`, so non-Gaussian and multimodal observation models are supported. Callback output dimensions and propagated states must be valid and finite. Negative infinity is allowed for impossible particles; NaN, positive infinity, or all-impossible observations fail the update. A failed update returns `NumericalStatus::numerical_failure` and preserves the filter's prior particles and both linear and log weights. Consumed random numbers are not restored.

This implementation follows the bootstrap filter introduced by Gordon, Salmond, and Smith, “Novel approach to nonlinear/non-Gaussian Bayesian state estimation,” IEE Proceedings F, 140(2), 1993, pp. 107–113. Systematic and stratified resampling are standard low-variance alternatives; see Douc and Cappé, “Comparison of resampling schemes for particle filtering,” ISPA 2005, pp. 64–69. The implementation uses no code copied from these sources.

### ESS at the resampling boundary

The effective sample size is `(sum(w))^2/sum(w^2)`, equivalent to the usual
reciprocal squared-weight sum for exactly normalized weights, but invariant to
a common rounding scale in the displayed weights. Equal finite relative log
masses have exactly one effective sample per supported particle, and impossible
log masses do not count as support. The returned ESS stays between one and the
finite support count. The resampling trigger is still strictly below the
configured fraction times the original particle count: equality does not
resample or consume resampling random numbers. This does not impose a tolerance
on ordinary nonuniform posteriors or change the resampling CDF tie convention.

### Ordinary weights and subnormal covariance products

Even a normally representable linear probability may produce an underflowed
square-root-weighted state coordinate. The ordinary block Gram update is
retained for regular variances. Very small variance coordinates and nonzero
subnormal cross entries are repaired from the original weighted centered state
products, summing before rounding. Equal displayed nonzero masses can be
represented as unit masses with the support count as denominator. For
subnormal quotients, the exact accumulated value is checked against the
rounding midpoint to avoid double rounding during normalization. The product
of the centered first moments accounts for the fact that a displayed subnormal
mean may not equal the unrounded mean. A representable cross covariance can
coexist with a diagonal variance that rounds to zero; such an extreme rounded
covariance need not retain the exact matrix's positive-semidefinite property.
The algorithm does not fabricate a variance floor or discard that cross moment.

### Compensated relative scores in the extreme log range

Finite log support alone is not sufficient when two disfavored particles share
an extreme rounded relative score. For example, after log scores of `-2^54`,
a further unit of evidence can disappear in the rounded score even though it
changes the later likelihood ratio by `exp(1)`. The guarded extreme-score path
keeps a binary64 high part plus the residual of an exact signed log-score
reduction, compares both parts to choose the reference, and carries the residual
through subsequent updates. The rare probability/moment reduction also includes
the residual. The ordinary vectorized score path remains in use when scores are
not extremely displaced and there is no retained residual. This is compensated
two-component arithmetic, not unbounded-precision filtering; even the low part
can eventually round, and a relative score with an unrepresentable high part
still fails without committing. Genuinely negative-infinite support remains
removed, and resampling resets both high and low parts together.
