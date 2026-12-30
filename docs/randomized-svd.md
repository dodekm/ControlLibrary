# Seeded randomized low-rank SVD

For large abstract finite matrices, a truncated direct SVD can be more
expensive than approximating the dominant range first. This interface
uses a Gaussian sketch with optional oversampling and orthonormalized
power iterations, followed by direct thin SVD of the compressed matrix.
It is an approximation method, not a substitute for exact optimal-rank
or probabilistic performance guarantees. See Halko, Martinsson, and
Tropp, *Finding Structure with Randomness: Probabilistic Algorithms for
Constructing Approximate Matrix Decompositions*, SIAM Review 53(2),
217–288, 2011, [doi:10.1137/090771806](https://doi.org/10.1137/090771806).

## Numerical method and scaling

For an m-by-n represented finite matrix A, first normalize with an exact
common binary exponent e so B = 2^-e A. A nonzero entry that would be lost
or rounded by that common binary scale is not silently discarded.
The working matrix may be transposed to sample its longer side; returned
factors always follow the original matrix orientation.

For requested order k and oversampling p, the sketch width is capped by
min(m,n). Generate a seeded Gaussian matrix Omega, and compute a
numerically rank-aware QR basis Q of B Omega. For each requested power
pair, form a QR basis of B^T Q and then a new QR basis of B times that
basis. This orthonormalization avoids explicitly forming powers of
normal matrices. Compress C = Q^T B and compute its direct thin SVD.
Retain at most k numerically resolved singular directions:

    A ~= 2^e U diag(s) V^T,    U = Q U_C.

The result exposes the input exponent, scaled nonnegative singular
magnitudes, and the original-oriented left and right columns. Physical
singular values are supplied only if all positive computed magnitudes
survive finite binary64 conversion. A positive computed magnitude outside
binary64 range is unavailable even when a directed rounding mode saturates
its conversion at the finite maximum. They are rounded convenience values
and may lose significant bits in the subnormal range; retain the scaled
spectrum and data exponent as the authoritative representation of the
returned approximation in extreme units. Apply a binary exponent per
element where needed rather than first materializing a possibly
unrepresentable power-of-two factor. Sketch and compressed rank
estimates depend on the reported relative cutoff and dense roundoff
floor; they are not proofs of the full exact matrix rank. A rank-deficient
matrix can have fewer retained directions than requested. Individual
directions in an unresolved spectral cluster need not be unique.

The integer seed and explicit Box-Muller sketch mapping are repeatable
for the same input, options and numerical stack, including the floating
point environment and Eigen runtime settings. Identical bits across
different compilers, transcendental libraries or arithmetic settings
are not promised.

## Actual residual, error envelope and diagnostics

The method verifies both retained basis orthogonality defects and the
original forward and adjoint singular relations. In the sampled
orientation the compressed-side relation is required to meet numerical
verification tolerance. In original input orientation this is the
adjoint relation for a tall or square matrix, and the forward relation
for a wide (transposed-working) matrix. The other relation describes
the approximate outside-range component and need not be an exact
singular-vector relation.

It then directly evaluates residual blocks of the represented original
normalized matrix and the returned factors:

    R = B - U diag(s) V^T.

This does not infer a small residual by subtracting two nearly equal
total energies. Ordinary residual arithmetic uses a conservative
absolute product envelope; potentially cancelled entries reduce original
represented triple products by exact signed summation. Scaled residual
norm evaluation retains subnormal magnitudes rather than squaring them
to zero. A positive residual that rounds through the smallest binary64
magnitude still contributes a positive computed upper estimate.

The reported error measures include the directly evaluated relative
Frobenius residual, a computed upper estimate that includes ordinary
product/reduction rounding envelopes, and the corresponding absolute
scaled estimate. The Frobenius norm is a spectral-norm upper bound in
exact arithmetic. The numerical estimates here are not formal
interval-arithmetic proofs, and neither a random failure probability nor
a global optimal-rank certificate is returned. The direct residual and
retained squared singular energy are also checked for consistency with
the orthogonal projection identity. Accuracy is judged on the supplied
matrix, not on unseen data.

Success requires the numerical checks and the caller's requested
relative Frobenius error budget to pass the computed upper estimate.
If a verified approximation misses that budget, it is still returned
with explicit `tolerance_not_met` status and
`verified_approximation=true`. If work or verification is unresolved,
no unverified candidate is exposed. Zero data gives the exact
zero-dimensional approximation without sampling.

## Work budget

Counted passes over the full normalized matrix are the sketch,
two products per power pair, compression, two verification products, and
the direct residual scan: a completed nonzero approximation using `p`
power pairs consumes `5 + 2*p` counted passes. The initial normalization
and input norm calculation are not included. QR and compressed SVD
attempts and completed power pairs are reported independently. These
counts describe the algorithm's matrix operations rather than all
physical memory accesses or I/O. The checked workspace entry cap is a
shape-based preflight for tracked work arrays, applied even before the
zero-matrix shortcut; it is not process RSS or every private Eigen
allocation.

A finite seed, width and iteration count can fail to capture important
directions. Oversampling and power passes may improve the observed
approximation, but not universally for every matrix and realization.
Use the actual reported error to decide whether to increase the budget
or use a direct method.

## Example

```cpp
#include <control_library/control_library.hpp>
using namespace control_library;
Matrix a = Matrix::Zero(7,4);
a(0,0)=8.; a(1,1)=4.; a(2,2)=2.; a(3,3)=1.;
RandomizedSVDOptions options;
options.order=2;
options.oversampling=2;
options.power_iterations=0;
options.maximum_relative_frobenius_error=.25;
auto fit=randomized_svd(a,options);
// The measured error is approximately sqrt(5/85).
// Inspect fit.complete(), fit.relative_frobenius_error_upper, and
// the retained factors, rather than expecting exact leading directions.
```

The benchmark `benchmark_randomized_svd` compares the directly measured
approximation and performance with a conventional direct thin SVD on a
known separated-spectrum matrix, using the same retained dimension.
The conventional comparator does not perform equivalent original-scale
guard or upper-estimate checks. Individual memory peaks can be measured
by running each benchmark route separately (`randomized` or `direct`).
Timings and memory use depend on the matrix, rank, tolerances, work budget,
and platform.
