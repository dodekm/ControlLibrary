# Greedy A-optimal scalar measurement selection

Measurement selection under a fixed experimental budget can have
different objectives. D-optimality rewards log-determinant information
gain; A-optimality instead reduces a sum of regularized posterior
variance components. The `select_a_optimal_measurements` method
provides the latter objective for a finite set of distinct scalar
measurement candidates, with an optional metric on the parameter
contrasts of interest.

## Measure variance in the intended coordinates

Use positive physical parameter scales in a diagonal matrix D, so
that a small physical parameter perturbation is D times a scaled
coordinate perturbation. For a candidate physical sensitivity row
j_i and positive independent noise standard deviation sigma_i, form
the scaled, noise-whitened column

```text
 a_i = D j_i^T / sigma_i .
```

A positive-definite prior information matrix F0 is supplied via an
upper triangular root R0. It is the identity by default. Allowing
an explicit shared binary exponent e0, the actual root is 2^e0 R0 and

```text
 F_S = (2^e0 R0)^T (2^e0 R0) + sum_(i in S) a_i a_i^T ,
 P_S = F_S^(-1) .
```

A-optimality minimizes trace(P_S) in these **scaled** parameter
coordinates. More generally, the optional matrix C represents a
collection of linear contrasts in the scaled coordinates and replaces
that criterion with

```text
 J(S) = trace(C P_S C^T) .
```

For physical linear contrasts represented by rows of H, supply C=H D.
Multiplying contrast rows by chosen weights changes their contribution
to the sum of variances. This is not a full covariance-loss metric or
a guarantee on each individual variance. An all-zero contrast matrix
has zero objective; an absent matrix selects identity.

The rank-one inverse adjustment of Sherman and Morrison
([Annals of Mathematical Statistics, 1950](https://doi.org/10.1214/aoms/1177729893))
gives

```text
 P_new = P - (P a)(P a)^T/(1 + a^T P a) .
```

Hence the nonnegative marginal reduction in the weighted trace is

```text
 Delta J = ||C P a||_2^2 / (1 + a^T P a) .
```

The implementation computes this expression directly. It does not
subtract two almost equal posterior traces to rank the candidates,
and accumulates accepted reductions separately from the reported
prior and final traces.

## A is not D, and greedy is not global

At each step choose the remaining candidate with the largest
represented trace-reduction score, and include it once. Ties are
anchored to the largest represented score using the specified
relative tolerance; choose the smallest original row index in that
band. Different rows with the same sensitivity are distinct
candidates, but no row index is included twice.

For example, let the prior information root be diag(1,2), giving
P0=diag(1,1/4), and let the two candidate rows be (1,0) and (0,3)
with unit noise and parameter scales. Their D-optimal quadratic
scores are 1 and 9/4, so D-selects the second. The A-optimal trace
reductions are 1/2 and 9/52, so A-selects the first. If only the
second parameter contrast matters (C=(0,1)), the weighted A-optimal
design instead selects the second. The choice of metric matters.

A fixed positive prior and independent additive measurements make the
exact trace objective non-increasing. Nevertheless this is a
**greedy** cardinality-limited procedure, not an exhaustive optimizer
or a general guarantee of submodularity, globally optimal subset, or
statistical recovery. With prior identity and candidate rows (3,3),
(3,0), (0,3), the first has the largest initial trace reduction.
The greedy two-row design has posterior trace 29/109; selecting the
last two instead has the smaller trace 1/5. This example is included
in the independent exhaustive two-row regression.

## Coupled factorization and candidate scores

In the general coupled case the solver retains an upper information
root rather than repeatedly forming posterior covariance matrices.
Two triangular solves supply R^(-T) a then R^(-1) R^(-T) a in
appropriate numerical units. The first determines the positive
quadratic denominator, and the second determines the contrast
numerator. Orthogonal Givens row insertion updates the information
root after an accepted measurement.

The default evaluates all remaining candidate solves as a matrix of
right-hand sides. Set `batch_scores=false` to use a separate pair of
triangular solves for each candidate, which remains a useful numerical
reference route. Both calculate the same marginal formula and the
same stated tie rule. The represented arithmetic of distinct
factorization routes may differ slightly near a numerical score tie.

Information, measurement and contrast factors first receive reversible
common binary scales; an additional independent power of two for each
candidate and current root keeps ordinary triangular solves away from
absolute exponent limits. The contrast numerator uses a precomputed
row-norm Cauchy-Schwarz screen on projected values to avoid treating
a small cancellation as reliable. Ambiguous signed products are reduced
directly from the represented contrast and solved candidate vectors.
The scaled numerator is retained even if it is below binary64 range
before the physical contrast/root exponent restores it. The triangular
solutions and divisions are still numerical approximations; this is
not exact rational covariance arithmetic for arbitrary coupled priors.

The coupled route uses a conservative Frobenius root/inverse condition
estimate and requires an acceptable proposed positive-diagonal root.
Each proposed update verifies its original normwise information
reconstruction and the independently evaluated posterior trace plus
marginal reduction against the previous trace scale. These are
numerical relative checks, not a componentwise error certificate for
every covariance entry or tiny marginal. The final accepted root is
also checked against the original prior and all accepted normalized
candidate outer products. A prior or proposed metric failing the
condition/range/verification screens is incomplete rather than
silently accepted. A stronger physical-information prior can be
specified if it is appropriate for the intended problem; it should
not be added merely to obtain a successful status.

## Independent axes

When the prior information root is diagonal and every nonzero
whitened candidate has at most one nonzero coordinate, the exact
mathematical updates are independent scalar information sums. Let
f_j be the current positive scalar information on axis j, and let
w_j=||C[:,j]||^2. A candidate of amplitude a on that axis has
marginal reduction

```text
 w_j * (1/f_j) * (a^2/(f_j+a^2)) .
```

Store these positive sums in exponent-separated units with a
compensated update. This diagonal route can preserve scores and
trace values well above or below physical binary64 range. Exact in
the route name refers to the independent scalar structure and the
signed-product contrast-weight calculation, not to simultaneous
symbolic exact division and rounding of every score. A positive
tiny gain can remain visible even if the displayed prior and final
trace are equal. A zero information row has zero score and does not
consume a nonzero factor update.

By default, only remaining candidates on the last changed axis need
new scores. Other independently scaled scores are unchanged.
`reuse_disjoint_scores=false` forces the eager scalar evaluation of
all remaining rows instead. In either mode, each actually scored row's
rounded squared sensitivity is retained in its own existing candidate slot.
The represented prior and contrast/prior term are reused on an axis until its
information changes. This repeats the same scalar formula and preserves the
actual score count, row order and work limits; no square is prepared before a
budgeted score. A common binary64 information root may
not be reversibly representable if its axes span extreme exponents;
the trace/gain quantities and log diagonals can still be returned
while `information_root_available=false`. Do not reuse a root unless
that availability flag is set.

## Work, result and limitations

Every reported gain or trace has a normalized fraction, binary
exponent, rounded physical value and natural log. This distinguishes
a nonzero tiny magnitude from an exactly zero objective even when
both displayed doubles are zero. `trace_available` is false if a
coupled prior metric could not be established; default trace fields
are then not computed zero traces.

The actual counters report score evaluations (including zero scores),
coupled full score refreshes, triangular pair solves (one per batch
or one per candidate), accepted nonzero factor updates, root condition
checks and original-information checks. A score budget preflights a
whole coupled refresh; the independent-axis path counts actual scalar
evaluations. A zero requested count does not perform candidate score
evaluation. A factor-update budget can stop a nonzero proposed update
but does not exclude zero information rows. The preflight workspace
setting bounds tracked dense array entries, not process RSS or every
private allocator workspace. Any required work or numerical limit
returns an incomplete status with the accepted distinct prefix where
available; a rejected proposed posterior is not published as part of
the prefix.

A reused information root is expressed in the same scaled parameter
coordinates as before, with its separate exponent. Changing physical
parameter units requires the corresponding transformation of the
information factor and contrast metric. An unobservable parameter
direction can have finite uncertainty solely because of the supplied
positive prior; prior regularization does not establish likelihood
identifiability.

This is a fixed local linearized design for fixed independent scalar
measurement noise and equal candidate costs. Correlated candidates,
parameter-dependent noise, nonlinear responses far from the
linearization, or unequal costs require different formulations.
Trace reduction is not validation of the underlying sensitivity
model or a guarantee of prediction performance.

## Example

```cpp
#include <control_library/a_optimal_measurements.hpp>
using namespace control_library;

Matrix A(2,2);
A << 1.,0.,
     0.,3.;
AOptimalMeasurementOptions options;
options.measurement_count = 1;
options.prior_information_root = Matrix::Zero(2,2);
options.prior_information_root.diagonal() << 1.,2.;
const auto design = select_a_optimal_measurements(A, options);
if (!design.complete()) {
    // Inspect the status and the accepted prefix.
    return;
}
// A-optimal: select row 0, reduce the scaled posterior trace by 1/2.
```

## Validation and benchmark

The deterministic test compares against fresh independent LDLT
posterior trace computations for every candidate in 120 coupled
cases, rather than only testing the implemented marginal formula.
It contains rational contrasts and prior cases, a D-versus-A
criterion witness, exhaustive pairs showing the greedy limitation,
unit/noise and global exponent invariance, extreme independent axes,
tiny score accumulation, exact hidden contrast cancellation and
below-range normalized numerators, coupled conditioning/range
rejection with rollback and zero/budget conditions. Batched and
scalar routes are compared at the same tolerance and accepted counts.

The optional `benchmark_a_optimal_measurements` target times batched
and scalar coupled solves of the same method and an independent
ordinary LLT candidate-wise scorer on matched designs. It also
compares cached versus eager diagonal score evaluations with matched
scores. The independent ordinary scorer does not perform all
information-root/condition/range checks. Report actual solve and
score counts separately from local elapsed timings and disclose
paired variation.

An illustrative local GCC 14.2/Eigen 3.4.1 optimized build with 768
coupled candidates, 24 parameters, 12 contrast rows and 24 selected
measurements used 18,156 candidate scores in both routes but only
24 triangular-pair batch calls versus 18,156 candidate-wise solve
pairs. The independent ordinary LLT scorer and both implemented routes
matched the complete design. Maximum relative marginal discrepancy
was 2.45e-15, trace discrepancy 1.19e-16, and relative information
reconstruction discrepancy 4.32e-16. Seven alternating pairs gave
median 12.012 ms batched, 29.944 ms scalar, and 14.427 ms independent
ordinary LLT (2.49× and 1.20× relative to batched). The independent
ordinary timing ratios ranged from approximately 0.99× to 1.57×;
there is no universal speed claim.

On a separate 4096-candidate, 64-coordinate diagonal fixture with
64 selected measurements, affected-axis caching required 8065
score evaluations versus 260,128 eager evaluations and produced the
same represented gains and design. Local medians were 2.343 ms
cached versus 10.847 ms eager, a 4.63× improvement on that fixture.
