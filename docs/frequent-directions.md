# Streaming Frequent Directions covariance sketch

Frequent Directions constructs a small deterministic row sketch of a
finite matrix as rows arrive. It does not store a dense covariance,
does not retain all original rows, and neither centers the data nor
infers an underlying generative model. See Ghashami, Liberty, Phillips,
and Woodruff, *Frequent Directions: Simple and Deterministic Matrix
Sketching*, SIAM Journal on Computing 45(5), 2016,
[doi:10.1137/15M1009718](https://doi.org/10.1137/15M1009718).

## Exact arithmetic construction and inequality

For a target sketch length ell, hold at most 2 ell rows. When the
buffer F fills, compute its thin SVD, F = U diag(s) V^T, and set
delta = s_(ell+1)^2, or zero when no discarded singular magnitude is
present. Replace the buffer by the first ell right singular rows scaled
by sqrt(max(s_i^2 - delta,0)). The same compression finalizes a partly
filled buffer with more than ell rows. All-zero rows count in the
original prefix but do not consume buffer rows or SVD attempts.

If these operations were exact, a single compression removes a positive
semidefinite covariance contribution whose spectral norm is at most
delta. Thus for any unit vector x and sum of all thresholds Delta,

    0 <= ||A x||^2 - ||B x||^2 <= Delta.

Each compression also removes at least ell delta from squared Frobenius
energy. In exact arithmetic, for any k < ell, summing over the best k
right singular directions of A gives

    (ell-k) Delta <= ||A - A_k||_F^2.

These are mathematical inequalities for the exact algorithm. The
implementation's numerical diagnostics and allowances are separate
from that theorem; it does not pretend that floating SVD and rounding
are exact. In particular tiny signed covariance errors can occur.

## Scaling and stream contract

The sketch and all norms use a fixed exact common binary exponent e:
incoming represented physical rows are scaled by 2^-e and the result
approximates the uncentered Gram matrix of the normalized rows, with
no division by their count and no mean subtraction. For `N > 0` accepted
rows, the sketched approximation to the physical empirical uncentered
second moment is `2^(2e) * B^T B / N`; this does not imply that the Gram
or physical scale can always be formed in binary64. Each normalized
entry must have
magnitude at most one and survive the common scale exactly. A streaming
accumulator defaults to exponent zero; supply an exponent in the
supported range `[-2048, 2048]` that bounds the incoming rows when units
require this. The default sketch length is eight, so set `sketch_rows`
explicitly for fewer than eight columns. The batch convenience infers
an exponent when none is supplied. The inferred exponent can be
conservative: when the largest input magnitude is exactly `2^k`, the batch
helper chooses `k+1`. If that choice rejects tiny represented entries,
explicitly supplying `data_exponent=k` can preserve them, provided every
normalized input is exactly reversible and has magnitude at most one.
This alternative is not guaranteed to exist or to make later numerical
compression succeed. It still processes rows as a stream rather than
allocating another full normalized data matrix. Physical covariance scaling is 2^(2e), which
need not be representable as a binary64 number.

The row buffer and tracked SVD workspaces depend on the sketch length
and column count, not the number of streamed rows. The append operation
validates a batch's dimensions and finite values before accepting any
row, then accepts rows in their specified order. A scale, work, or
numerical failure returns the number accepted; the earlier prefix is
retained. Check the returned append result's `complete()` and
`accepted_rows` (this batch), with `total_rows` identifying the
cumulative accepted prefix. The compression budget
accounts for actual SVD attempts, including failed attempts after local
normalization and the final one; `svd_factorizations` counts these
attempts, whereas `compressions` counts successfully committed buffer
compressions. `peak_buffer_rows` includes a candidate temporarily staged
in the buffer, even if its compression fails and the row is rejected.
The budget reserves space for a bounded final prefix when possible.
A failed attempted compression can consume the final available SVD slot;
an earlier prefix with too many buffered rows may then have no verified
final sketch, despite the accepted-row count remaining intact. Finishing
is explicit and idempotent. `finish().complete()` means that
the accepted prefix was successfully finalized, even if an earlier
append was incomplete. A failed finalization exposes no verified sketch,
but retains the accepted prefix count. The batch helper preserves an
incomplete append status even if that prefix can be represented by a
verified final sketch. When both append and finalization fail, the batch
result keeps the actual finalization status and reports both failure reasons
in its message. No more rows may be appended after finish; both
append and finish on a moved-from accumulator throw `std::logic_error`.
Deterministic chunk-boundary equivalence assumes the same fixed scale,
row order, options and arithmetic/runtime settings.

## Numerical diagnostics

Each compression first uses an exact local binary normalization of the
represented row buffer. A direct thin SVD is checked by its original
buffer reconstruction and singular basis orthogonality. Shrinkage is
evaluated without subtracting nearly equal rounded squared values.
The actual represented output is converted back to the fixed data
units; the relative conversion defect is checked before accepting the
compression. The result reports the accumulated computed shrink
threshold and a separately computed numerical covariance allowance.
`shrinkage_root` is a rounded diagnostic root of the computed cumulative
threshold energy; its square may round below or above that energy. The
ideal mathematical inequality uses the exact accumulated Delta, not a
squared rounded diagnostic root.

The numerical allowance combines the observed reconstruction defect,
basis nonorthogonality, represented shrink conversion defect, and a
dimension-dependent floating arithmetic margin. The resulting
computed covariance upper and negative-side allowances
(`covariance_error_upper_root` and `covariance_negative_allowance_root`)
are reported as separate roots of the corresponding squared-unit
numerical estimates. They are not formal interval certificates. Computing the exact
global covariance discrepancy would require retaining or revisiting
all input rows and defeats the streaming purpose; the included tests
compare the sketch and these estimates against independent direct
Gram/eigenvalue calculations.

Original normalized input energy and represented final sketch energy
are separately reduced by signed exact binary sums. The signed
energy-loss fraction and root of either loss or gain are reported,
together with the root/fraction of cumulative shrink thresholds.
A tiny energy loss remains observable as a root even when its square
rounds below binary64 range. The numerical trace consistency check
uses the computed roundoff allowance, rather than silently dropping a
small apparent energy gain.

No confidence interval, physical source identification, predictive
validity, or global low-rank equality follows from the sketch. Choose
ell and the common units according to the numerical problem.

## Example

```cpp
#include <control_library/control_library.hpp>
using namespace control_library;
FrequentDirectionsOptions options;
options.sketch_rows=2;
options.data_exponent=3;
FrequentDirectionsAccumulator sketch(4,options);
Matrix a=Matrix::Zero(4,4);
a.diagonal()<<4.,3.,2.,1.;
auto first=sketch.append(a.topRows(2));
auto second=sketch.append(a.bottomRows(2));
auto result=sketch.finish();
// result.sketch has at most two rows and is in units 2^-3.
// Inspect accepted prefix, work and verification status.
```

The benchmark `benchmark_frequent_directions` compares the verified
buffered route with an ordinary implementation using the same buffer,
a one-row-at-a-time shrink implementation, and exact dense covariance.
The one-row sketch and dense covariance are different approximations
or representations, not equivalent numerical outputs; the benchmark
reports measured covariance errors as well as work and time. Separate
`stream` and `dense` runs (or `stream-large` and `dense-large` for
a larger stress fixture) can measure process memory including the
different input-retention requirements. These are not matched routine
timings; the streaming mode generates one row at a time rather than
retaining a full input matrix. No timing is universal.
