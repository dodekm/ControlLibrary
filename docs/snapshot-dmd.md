# Projected snapshot dynamic mode decomposition

The **projected reduced operator** in dynamic mode decomposition (DMD) is a
linear least-squares description of paired snapshots in a common retained
subspace. This API computes that operator for finite abstract mathematical
data; it does not compute dynamic eigenmodes or extrapolate trajectories.
See Tu, Rowley, Luchtenburg, Brunton, and Kutz, *On dynamic mode decomposition:
Theory and applications*, Journal of Computational Dynamics 1(2), 2014,
391–421, [doi:10.3934/jcd.2014.1.391](https://doi.org/10.3934/jcd.2014.1.391).

## Coordinates and objective

Given X and Y with corresponding snapshots in rows and the same variables
in columns, specify a common physical origin o (zero by default) and
positive variable scales D = diag(d). Let Bx and By be the corresponding
normalized differences, with separate reported binary exponents ex and ey:

    Bx = (X - 1 o^T) D^-1 2^-ex
    By = (Y - 1 o^T) D^-1 2^-ey

The library fits a verified right-singular POD basis V from Bx, using
[Snapshot POD](snapshot-pod.md). With retained dimension k it solves

    min_K || By V - Bx V K^T ||_F^2.

The **column-coordinate convention** is explicit: the returned scaled
transition K maps a retained input column of Bx to a retained output
column of By. For both coordinates in the same units as Bx, the reduced
operator is A = 2^(ey-ex) K. The result always separates K and the binary
exponent, and only supplies A in `transition` when every computed nonzero
entry survives finite binary64 conversion.

The normalization is common in physical origin and variable scales:
there is no independently moved output origin, no learned intercept, and
no unreported extra sample centering. If a nonzero supplied fixed origin
is used, it is the assumed common center of this homogeneous fit. A
sample-mean-centered POD option is rejected because a separately trained
offset would change the objective. Variable scaling specifies the norm
in which the subspace and errors are measured; it is not inferred.

## Numerical paths and diagnostics

The retained POD directions have singular values s. Dividing the input
scores columnwise by s produces approximately orthonormal scores Q. The
fast solve checks that property and computes the normalized cross
product, then converts the coefficients back to the original retained
score units. Each projected output column is separately normalized for
the solve and its stationarity check, so a strong unrelated output
coordinate does not swamp that check.

If the fast route is unavailable, the algorithm uses one column-pivoted
QR of the normalized scores and checks its numerical rank. A potentially
cancelled projected row is recomputed by the existing guarded POD
projection. Potentially cancelled score cross products are accumulated
from original represented score products before division by the singular
value. When this exceptional RHS is used with the QR route, the
singular-normalized score Gram defect must be at most 0.1, so the exact
represented Gram condition estimate is roughly bounded by 1.1/0.9,
subject to the finite arithmetic of the defect evaluation.
The triangular factors solve the guarded normal RHS rather than
recomputing a possibly cancelled transformed target. This bounded
repair is not used for ill-conditioned arbitrary normal equations.

The original represented-score residual and independently formed normal
RHS defects are both checked after converting the coefficients into the
published K. All checks are numerical and tolerance-based, not an
exact-arithmetic proof about all possible physical input data. Input
normalization, score formation, and transitions with unresolved range
are not silently certified. Incomplete results have no operator.

Diagnostics separate three different errors:

- projected fit: ||By V - Bx V K^T|| / ||By V||;
- output-subspace error: ||By - (By V) V^T|| / ||By||;
- full one-step error: ||By - (Bx V K^T) V^T|| / ||By||.

Norms are Frobenius norms in the normalized output metric. A ratio with
exactly zero target and zero fit is zero. The first denominator differs
from the other two. Thus a perfect projected fit may still lose an
important component of Y outside the retained space. A zero-dimensional
basis gives the explicit common-origin baseline, with full relative
error one for nonzero output differences. Requested rank beyond the
resolved input rank, or a cutoff that splits an unresolved singular
cluster, is not accepted. The POD basis itself remains subject to its
documented rank/gap convention and tolerance.

These are finite-pair, in-sample approximation diagnostics, not
evidence of causal identification, a validated time interval, predictive
accuracy, a dynamic stability certificate, or a full-state realization.
The pairing and physical metric must be appropriate to the scientific
question. The API does not infer a sampling interval, compute
eigenvalues/eigenvectors of A, or perform multi-step prediction.

## Example

```cpp
#include <control_library/control_library.hpp>
using namespace control_library;
Matrix x(4,2);
x << 2,0, -2,0, 0,1, 0,-1;
Matrix a(2,2);
a << .5,.25, -.75,1.25;
Matrix y = x*a.transpose();
SnapshotDMDOptions options;
options.pod.order=2;
auto fit=fit_snapshot_dmd(x,y,options);
// fit.input_pod.basis gives the shared coordinate basis.
// fit.transition is in that basis when fit.transition_available.
```

The input POD and actual score factorization counts, exceptional
projection/cross-product counts, and tracked dense workspace entry
budget are exposed. The workspace cap is a checked algorithm-specific
entry count, not a process memory or RSS limit. The benchmark
`benchmark_snapshot_dmd` compares the guarded orthogonal score route with
the same verified Gram basis plus QR, with verified direct POD plus QR,
and a separate SVD/QR reference in matched ordinary-range units; timings
are fixture- and platform-dependent.
