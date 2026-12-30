# Snapshot proper orthogonal decomposition and PCA

The `fit_snapshot_pod` method extracts a finite-data low-dimensional
orthonormal subspace from a matrix of observations or simulation
snapshots. This is useful for describing large measured data sets,
building compact coordinate representations for subsequent identification,
or constructing a candidate reduced observation/state basis. It is
different from a dynamical realization or balanced truncation: it does
not use system matrices, controllability/observability Gramians, or
temporal evolution.

Let the snapshot rows be x_i^T and choose a diagonal matrix D of
strictly positive physical variable scales. The three origin modes are

- `sample_mean`: the estimated sample mean, giving ordinary centered PCA;
- `fixed_origin`: the supplied physical vector, for example a prescribed
  equilibrium or reference;
- `uncentered`: physical zero.

For a chosen origin mu, form the normalized row matrix

```text
 Z[i,:] = (D^(-1) (x_i-mu))^T .
```

With a retained basis V having orthonormal columns, snapshot POD minimizes
the squared normalized Frobenius error ||Z-Z V V^T||_F^2 over such
rank-limited orthogonal projections. Right singular vectors of Z give
the corresponding modes. The singular values sigma_j are reported (not
squared or divided by the observation count). For sample-centered PCA,
the unbiased covariance eigenvalues in these normalized units are
sigma_j^2/(N-1) when N>1. A fixed-origin or uncentered scatter instead
describes deviations about the chosen reference, not necessarily
sample covariance.

The usual smaller left-Gram approach in wide snapshot problems is
related to L. Sirovich,
[Turbulence and the Dynamics of Coherent Structures I: Coherent
Structures](https://doi.org/10.1090/qam/910462), Quarterly of Applied
Mathematics 45 (1987), pp. 561–571.

## Center, units and exponent-separated spectrum

The chosen variable scales are part of the mathematical norm. A
non-uniform change of D changes which subspaces best preserve the
weighted data. The method does not standardize the variables by
estimated standard deviations automatically, assign observation weights
or infer a physical energy metric. Choose the scales according to the
scientific meaning of the variables.

To avoid subtracting a rounded physical mean without preserving a
sub-ULP center displacement, the fit retains an affine origin pair:

```text
 mu = center + diag(variable_scales) * 2^snapshot_exponent
              * scaled_center_offset .
```

The `center` is the high physical part; on ordinary nondegenerate
columns the sample mean and its residual correction use compensated
summation, with signed original reductions for severe center
cancellation, nearly constant large offsets or exceptional exponent
ranges. An exact two-component addition reduction can compress an
original column sum before the signed accumulator when every discarded
addition residual is preserved exactly; any third component or overflowing
partial sum causes a replay of the original column. This optimization does
not change the exact-branch mean or its reported tail. Exact-branch physical
means use remainder and midpoint checks
at the physical rounding boundary. The tail represents the remaining
mean displacement in scaled normalized units; its fractional division
is still numerical. A fixed or zero origin has no tail.

A common power of two 2^snapshot_exponent scales the normalized snapshot
differences before factorization. The `scaled_singular_values` vector
contains the descending spectrum in these units. The corresponding
`singular_values` vector applies that exponent and can contain zero or
infinity for values outside binary64 absolute range. Rank and relative
errors refer to the distinct scaled spectrum, not to that display.
Nonzero differences which disappear when represented in the common
factorization units are counted and cause an incomplete fit rather
than a silently reduced rank. The exponent separation preserves a
large common scale but does not permit arbitrary within-matrix
condition numbers or claim forward accuracy of unresolved directions.

For sample-mean centering with N snapshots, use N−1 orthogonal contrasts
rather than explicitly forming an additional structural zero left
singular direction. In exact arithmetic, a Householder map sends
ones/sqrt(N) to the first coordinate direction. With y_i the normalized
scaled deviations from the physical high part rather than from the full
mean, and delta the normalized scaled mean tail, its rows after the
first are

```text
 B_i = y_i - (N delta + sqrt(N) y_0)/(N + sqrt(N)),  i=1,...,N-1 .
```

The first transformed row is deliberately omitted. The remaining
rows have the same normalized scatter, right singular modes and
projection error as the usual centered matrix in exact arithmetic.
This permits use of a smaller full-rank snapshot Gram when the only
row dependency was the removed mean direction. A single centered
snapshot or constant centered data has exact zero scatter.

## Guarded smaller-Gram route and direct SVD

For rectangular working matrices (aspect ratio at least two, smaller
dimension at most 512), the default attempts the smaller Gram
eigendecomposition: B^T B for a tall matrix, or B B^T for a wide matrix.
For a tall working matrix with at least eight columns and exactly disjoint
represented column supports, B^T B is diagonal. The implementation checks
every nonzero support and constructs just the diagonal squared norms,
avoiding unnecessary cross-products while keeping the same eigensolver,
roundoff screens, verification, actual route counters and direct fallback.
Any shared support retains the original full Gram product.
For a resolved positive left-Gram eigenpair (u,lambda), a candidate
right mode is B^T u/sqrt(lambda). This avoids a full rectangular SVD
when the spectrum is sufficiently well conditioned and the requested
cutoff and rank decisions are separated.

Squaring singular values can obscure weak directions. The implementation
does not blindly use the Gram eigensolver to decide their rank.
It screens the actual computed Gram eigensystem using a conservative
floating-point perturbation estimate delta, including a product
roundoff allowance proportional to the squared Frobenius norm of B,
the computed eigensystem residual and its orthogonality defect. The
smallest eigenvalue needs a strictly positive margin above delta;
delta/(lambda_min-delta) must meet the specified
`gram_relative_spectrum_tolerance`. Rank comparisons are separated
from both sides of the numerical relative cutoff. A retained/discarded
Gram gap g also needs a positive margin beyond 2 delta and the
quantity delta/(g-2 delta) must meet `gram_subspace_tolerance`.
These are conservative **numerical screens** for the represented thin
snapshot decomposition, not formal interval certificates for the
original real-arithmetic data or a bound on an individual eigenvector
inside a repeated eigenvalue cluster.

If a Gram screen or subsequent mode check is unresolved, use direct
thin SVD of B; `prefer_gram=false` selects that route outright. The
`gram_factorizations`, `direct_svd_factorizations`, `used_gram` and
error estimates record the actual route, including fallback work.
No unsupported positive singular value is inserted into a zero spectrum.
There is a narrow exception with independent evidence: after rectangular
direct SVD on exactly disjoint represented column supports, very tiny
*discarded* singular magnitudes below the normal square range may be
restored from the original prepared column norms. Both spectra must agree
on the extreme-tail boundary and ordinary prefix; the retained spectrum,
rank, cluster decision, basis and actual route counters stay unchanged.
A nonzero tiny column maximum is required before any of this extra
structural work, so ordinary genuinely zero discarded directions remain
unchanged. This does not reconstruct missing retained directions or
repair general overlapping-data SVD. The effective numerical rank threshold is the larger of the caller's
relative cutoff and the reported dense floating-point floor (eight
machine epsilons times the larger original dimension plus one, with a
cap below one). Exact product-remainder comparison resolves a rounded
tie at a represented singular-value cutoff.

The order option is a requested retained dimension; zero retains the
resolved numerical rank. A positive dimension cannot exceed that
rank. A cutoff splitting an equal or unresolved neighboring
singular-value cluster is reported as incomplete even after direct
SVD. The cluster tolerance is a gap relative to the leading
singular value. Entire repeated clusters can be retained; the
resulting subspace is the meaningful object, not unique individual
vectors or their signs. Orthogonality, projected singular-mode norms,
singular equation residuals, and actual versus spectral projection
error are checked. If a represented residual block's squared norm or
spectral tail's squared energy is subnormal or zero, a binary-scaled
positive-energy reduction retains its exponent until the relative norm
is formed. This preserves representable tiny relative errors without
squaring them away; it does not recover errors already lost during the
computed projection or SVD. Ordinary normal energy reduction is
unchanged. Actual reconstruction residual is reduced in row
blocks rather than by subtracting nearly equal total and retained
energies. `explained_energy_fraction` is the retained normalized
projection energy divided by total, with zero used for zero-energy
data. The reported error refers to the normalized training snapshots,
not an arbitrary unweighted physical RMSE or held-out prediction error.

## Project and reconstruct new physical observations

```cpp
#include <control_library/snapshot_pod.hpp>
using namespace control_library;

Matrix x(4,2);
x <<  2.,0.,
     -2.,0.,
      0.,1.,
      0.,-1.;
SnapshotPODOptions options;
options.order = 1;
const auto fit = fit_snapshot_pod(x, options);
if (!fit.complete()) {
    // Inspect the status, rank, cluster and range diagnostics.
    return;
}
Vector snapshot(2);
snapshot << 3.,5.;
const Vector coordinates = project_snapshot_pod(fit, snapshot);
const Vector reconstructed = reconstruct_snapshot_pod(fit, coordinates);
// reconstructed is approximately (3,0).
// The retained normalized energy fraction is 0.8.
```

The project function returns coordinates in the same common scaled
normalized units as the factorization. Actual normalized scores are
2^snapshot_exponent times these coordinates. To lift coordinates,
use the supplied reconstruction function; in exact arithmetic it is

```text
 x_hat = center + diag(variable_scales) * 2^snapshot_exponent
                   * (scaled_center_offset + basis * coordinates) .
```

Ordinary projection uses a screened dot product. If opposing normalized
components or a physical origin correction could cancel, use signed
product reductions, expanding the exact original physical differences
before dividing their parts by the variable scales. This preserves
small represented terms such as a unit observation between two
opposing very large variables, including a nonzero affine origin.
The variable-scale divisions themselves are rounded; this is not
exact rational arithmetic over arbitrary scales. The ordinary lift uses a vectorized normalized basis
product and a guarded fused physical scale-and-add. In cancellation,
exceptional physical units or subnormal boundaries it instead reduces
the represented original center, basis/coordinate/scale products and
their exponents together, with direct physical rounding where possible. Unresolved exponent span or unrepresentable projected
coordinates raises an error rather than publishing an invalid result.
Incomplete fitted bases have no usable projection. The zero-order
completed model projects to an empty coordinate vector and reconstructs
its fitted origin.

## Interpretation and computational validation

POD/PCA describes the variation and the normalized geometric
approximation in the supplied finite training snapshots. High retained
energy does not establish observability, a causal relation, stability
of a downstream reduced dynamical model, or generalization to
different experiments. A small-energy variable can be important for
a prediction objective or physical constraint. Use a separate
validation set and a suitable dynamical identification/control
method if those properties matter.

The tracked workspace setting bounds the preflighted work-array entry
count, including a direct fallback basis, and is not a process-wide
memory cap or a claim about Eigen's internal allocator. The deterministic
test compares both smaller Gram sides and direct SVD against independent
conventional explicitly centered SVD, comparing subspace projectors
rather than arbitrary signed individual modes. It checks normalized
energy, affine lift/projection, rank/cluster fallback, exact sample
mean cancellation and tails, exponent-separated extremes, loss of a
nonzero normalized component, and actual cancellation failures in
held-out projection and physical lift.

Build `benchmark_snapshot_pod` to compare matched tall and wide
snapshots using the guarded default, verified direct snapshot SVD,
and an independent conventional centered SVD with reconstructed
residual. The independent comparator does not perform the same
Gram screening or original-range verification. Its selected subspace,
spectrum and projection error are checked independently. The executable
also has `--single gram tall`, `--single direct tall`,
`--single independent tall` (and corresponding `wide` modes) for
separate process peak-resident-memory measurements. On Linux the
single-mode executable reports its process peak RSS; larger
`large-tall` and `large-wide` variants exercise 8192-by-64 and
64-by-8192 cases. Report actual route and matched accuracy and not
just the theoretical number of factorizations; results depend on shape,
spectrum, rank and hardware.

An illustrative local GCC 14.2/Eigen 3.4.1 optimized build with 12
retained modes had the following seven-pair medians:

| Centered snapshots | Guarded Gram | Verified direct | Independent ordinary SVD |
| --- | ---: | ---: | ---: |
| 2048 × 48 (rank 48) | 2.042 ms | 3.763 ms | 3.617 ms |
| 48 × 2048 (rank 47) | 2.438 ms | 21.000 ms | 17.363 ms |

Both default paths used one accepted Gram decomposition and no direct
factorization for these well-separated fixtures. The maximum relative
spectrum difference across those paired references was 3.91e-14,
retained subspace residual 3.95e-14, and relative reconstruction
diagnostic discrepancy 1.67e-15. The default fit was 1.84× and 8.61×
faster than the same method forced direct; relative to the independent
ordinary SVD comparator it was 1.77× and 7.12× in these two cases, not a
general bound. For 128 repeated ordinary projection-plus-lift operations
on the same fitted affine map, the guarded transforms and independent
unguarded formula matched the reported coordinates and reconstructed
vectors bit for bit on this fixture. Local medians for the guarded
versus unguarded transforms were 0.233/0.032 ms (48 variables) and
8.812/2.496 ms (2048 variables): the guards have a measurable cost.

Separately launched single-mode peak RSS (KiB, including the input
fixture and process runtime) was 3820/5368/5852 for Gram/verified
direct/independent SVD on the 2048-by-48 case and 4848/7808/7660
on the 48-by-2048 case. The larger single-mode memory fixtures returned
the expected completed routes and matching printed checksums; observed
RSS was 11264/19432/23156 for 8192-by-64 and
16232/32204/32300 for 64-by-8192. These are local process measurements,
not an allocator bound or guaranteed memory reduction.
