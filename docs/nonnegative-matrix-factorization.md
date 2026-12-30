# Nonnegative matrix factorization

Nonnegative matrix factorization (NMF) approximates a finite nonnegative
matrix A as the product of nonnegative factors W and H. It is a useful
local numerical method for exploratory additive representations of
generic mathematical data. The factorization problem is nonconvex in the
pair of factors. Even a stationary feasible factorization can be poor,
and the factors need not be unique or correspond to identifiable physical
sources.

The method uses alternating hierarchical least squares (HALS) component
updates. See Cichocki and Phan, *Fast Local Algorithms for Large Scale
Nonnegative Matrix and Tensor Factorizations*, IEICE Transactions on
Fundamentals E92-A(3), 708–721, 2009,
[doi:10.1587/transfun.E92.A.708](https://doi.org/10.1587/transfun.E92.A.708).

## Objective and initialization

Supply nonempty finite A >= 0, W0 >= 0 and H0 >= 0 with matching
dimensions. The component count is the common inner dimension r;
initialization is supplied by the caller and is not changed by a hidden
random restart. The objective is the Frobenius least-squares residual

    minimize || A - W H ||_F^2 / 2   subject to W >= 0, H >= 0.

A common binary exponent e normalizes A for numerical range, retaining
its represented values exactly under that scaling or returning an
incomplete result if any positive entry would be lost or rounded by the
common scale. The solver reports a left factor with nonzero columns
normalized to maximum one and a scaled right factor:

    A ~= 2^e * left * scaled_right.

Initial physical factor pairs are converted to these represented units.
A separate physical right factor is supplied only when all computed
positive entries survive finite binary64 conversion. The scale of a
nonzero component can be moved between its factors, so a change of
individual factor magnitude does not by itself imply improved fit.

## Local component updates and monotone acceptance

Holding all other components fixed, minimize each right row over the
nonnegative orthant. Writing R = 2^-e A - WH in the represented scaled
units, its update for component l is

    H_l = max(0, H_l + W_l^T R / ||W_l||^2).

The left column update is analogous. Before the left block update the
right direction is normalized to maximum one; the optimized nonnegative
amplitude is subsequently split back into a unit-maximum left column
and scaled right row. A zero direction is not divided by zero. A
nonzero opposite factor may revive a one-sided zero component. A
component with both sides zero may remain zero.

Ordinary sweeps maintain the residual by rank-one corrections, with
original residual rebuilds after each half sweep. The direct comparator
rebuilds after every component block. A finite history bound on the
normalized rank-one components permits skipping repeated whole-residual
finiteness scans only when even the sum of all cached block corrections
stays safely inside the binary64 range; exceptional ranges keep the scan
and rebuild path. Potentially cancelled block
numerators are independently reduced from the original represented
data and other factors, rather than forming an update by subtracting
almost equal huge corrections. Ambiguous original residual entries and
near-threshold projected derivatives use guarded signed reductions.

A whole trial sweep must not increase the recomputed **represented
residual energy**. Near a rounding tie, compare the signed sum of the
original represented residual squares exactly instead of comparing two
separately rounded norms. If such a sweep would increase the residual,
one subsequent whole-sweep retry can use exact original block numerators,
provided both work budgets permit it. The retry consumes its actual
sweep/block budget. A rejected or numerically unresolved trial does not
replace the last accepted factors. These are monotonicity checks on the
recomputed represented residual, not an exact real-arithmetic proof
for every original product.

## Projected KKT checks

For each right variable, compute the score W_l^T R, normalizing the
direction by its Euclidean norm and the target column by the larger
maximum absolute value of the corresponding data or fitted column.
For a positive right variable use the absolute normalized score; for
a zero variable only its positive part violates stationarity. The left
check is the analogous normalized score with the corresponding right
direction and target row. Zero directions have no division and no
first-order violation. Original residual and factors, not the stale
cached residual alone, are used for acceptance/termination. Numerical
checks are tolerance-based and report both maximum defects separately.
When a zero datum and rounded-zero fitted entry hide a representable
nonzero original product sum, the recovered residual magnitude also
supplies the fitted-entry scale. Such a target is not treated as an
identically zero row or column by the projected checks. Existing range
refusals for nonzero residuals that cannot be represented still apply.

This scale convention avoids using an unrelated strong target column or
row as the sole stopping scale for a weak nonzero one. It does not imply
a globally optimal solution. The all-zero pair is an example of a
stationary non-minimizing factorization for nonzero A; zero components
are exposed explicitly. Verify that the initialization and factorization
quality are suitable for the intended scientific analysis rather than
accepting stationarity alone.

The maximum sweep count and component-block attempts are explicit;
a complete sweep needs 2r block attempts. No partial sweep is accepted
merely because the block budget was exhausted. A zero budget still
checks the initialized factorization. The tracked dense workspace cap
is not a process memory or RSS limit. The result gives accepted factors
on work exhaustion or a rejected trial, but is complete only when both
projected stationarity checks pass.

## Example

```cpp
#include <control_library/control_library.hpp>
using namespace control_library;
Matrix w(3,1),h(1,4);
w << .25,1,.5;
h << 2.,0.,4.,.75;
Matrix a=w*h;
auto fit=fit_nonnegative_matrix_factorization(a,w,Matrix::Ones(1,4));
// fit.left and fit.scaled_right describe the accepted factorization.
// Inspect fit.complete(), fit.relative_residual, both stationarity
// diagnostics, and any zero components.
```

The benchmark `benchmark_nonnegative_matrix_factorization` compares the
cached residual and original rebuilt residual routes on the same number
of accepted sweeps, with matched factors, fit error and stationarity.
An independent conventional cached HALS comparator computes the final
residual and KKT diagnostics but does not check every accepted sweep or
perform the same numerical error guards. All timings and iteration outcomes
depend on the data, initialization, tolerance, and platform.
