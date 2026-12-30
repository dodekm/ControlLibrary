# Eigensystem realization from Markov parameters

The eigensystem realization algorithm (ERA, closely related to Ho-Kalman
realization) identifies a finite-dimensional discrete state-space model from an
input-output impulse response. It is also useful after nonparametric impulse
response identification, when a state-space representation is needed for
simulation, estimation, or optimization.

Supply Markov matrices G[k] in order, with G[0] = D (direct feedthrough) and
G[k] = C A^(k-1) B for k >= 1 under the discrete convention
x[k+1] = A x[k] + B u[k], y[k] = C x[k] + D u[k].
For a system with p outputs and m inputs, each block is p by m. Measured or
estimated impulse responses are permitted; ERA does not assume the observations
are noise-free or establish a statistically optimal model order.

With r block rows and c block columns, build the shifted block Hankels

- H0(i,j) = G[i+j+1]
- H1(i,j) = G[i+j+2]

for zero-based i=0,...,r-1 and j=0,...,c-1. Thus G[0] through G[r+c]
are needed. The remaining supplied lags are held out of the fit and can
evaluate impulse-response reconstruction independently.

Let H0 = U Sigma V' be a thin SVD and retain n resolved singular directions.
ERA constructs the balanced-coordinate realization

- A = Sigma^(-1/2) U' H1 V Sigma^(-1/2)
- B = the first m columns of Sigma^(1/2) V'
- C = the first p rows of U Sigma^(1/2)
- D = G[0].

All factors in these formulas are truncated to the selected order. No
normal equations or explicit inverses of a Hankel matrix are formed. Both
Hankels are normalized by one common power of two before the SVD and shifted
product, then the physical scale is restored to the input/output factors.
The algorithm rejects a common scaling that would lose a nonzero entry.

Call eigensystem_realization(markov, sample_time, options) with EraOptions.
Specify block_rows and block_columns explicitly to reserve holdout data;
when both are zero, the available dynamic lags are split to maximize the
smaller scalar Hankel dimension `min(p*r,m*c)`, hence the possible numerical
rank. Ties prefer the nearest legacy equal-block split, which is retained for
equal input/output dimensions. Rectangular measurement records can therefore
use a different automatic shape and resolve more modes without additional
Hankel entries or samples. The larger smaller dimension can nevertheless
increase SVD work and runtime; specify block counts explicitly when speed or
a fixed previous realization is more important. This is a rank-ceiling
optimization, not a guarantee of actual rank, better conditioning, faster
execution or improved accuracy on noisy data. If only one count is
omitted, the remaining available lags determine it. A default entry budget limits each dense Hankel matrix to 4,194,304
scalar entries (SVD workspace is additional); larger problems can set an
explicit budget or use smaller block dimensions.

An order of zero automatically keeps all computed singular values strictly
above the relative rank cutoff. If a represented singular value ties the
rounded tolerance-times-largest product, an exponent-scaled fused comparison
distinguishes the exact represented threshold from true equality, including
subnormal cutoffs. This does not change the tolerance or certify the underlying
computed singular spectrum; a positive order selects a truncated realization and must not
exceed that resolved rank. When H0 is exactly zero and the order is automatic,
the result uses one dummy zero state with zero input/output state mappings to
represent the static feedthrough and reports retained dynamic order zero.
Numerical Hankel rank is not proof of the physical system order or
identifiability, especially with limited excitation, noise or short records.

The result includes the singular values in original Markov units, numerical
Hankel rank, retained order, relative discarded Hankel singular-value norm,
and optional relative Frobenius reconstruction errors. The fitting error uses
lags 1 through r+c; the validation error uses additional supplied lags.
The errors are absent when no relevant validation data are supplied, a
relative error cannot be represented, a reference norm is zero but the error
is nonzero, or that segment is incomplete. An all-zero reference with zero
error has error zero. If propagation of a finite model over the supplied
sequence overflows, reconstructed_lags reports the successfully reconstructed
prefix; the incomplete segment does not report a misleading partial error.

ERA does not impose Schur stability, validate a noise model, or guarantee a
small future impulse-response error. Inspect the singular spectrum, chosen
order, and independent held-out error and verify stability separately if the
application requires it.
