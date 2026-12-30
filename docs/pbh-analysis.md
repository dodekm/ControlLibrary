# Modal PBH analysis

For a linear state-space model, the Popov-Belevitch-Hautus rank test characterizes controllability and observability at every eigenvalue lambda of A. The relevant matrices are `[lambda I - A, B]` and `[lambda I - A; C]`. Full rank n at all eigenvalues is the controllability or observability criterion. Stabilizability and detectability require full rank only outside the **strict** stability region (including its boundary): the open left half-plane for continuous time, the open unit disk for discrete time. Stable hidden modes are allowed.

~~~cpp
#include <control_library/pbh_analysis.hpp>
using namespace control_library;

ContinuousStateSpace model;
model.A = (Matrix(2,2) << -2.0, 0.0, 0.0, 1.0).finished();
model.B = (Matrix(2,1) << 0.0, 1.0).finished();
model.C = (Matrix(1,2) << 0.0, 1.0).finished();
model.D = Matrix::Zero(1,1);
const auto diagnosis = analyze_pbh(model);
// Not fully controllable/observable, but the hidden state decays.
// stabilization and detection conclusions are both satisfied numerically.
~~~

The modal test uses the unitary complex Schur reduction and SVD of the PBH matrices in the resulting state basis, without forming long matrix powers or relying on a numerically resolved eigenvector basis. Exactly triangular A needs no Schur factorization. The separate A, B, C blocks are scaled by exact invertible powers of two to avoid units-based underflow or overflow; if represented entries would be lost during normalization the general method reports an error. A and each eigenvalue use the same state scale. Exact repeated Schur diagonal values share the rank calculation. For n distinct modes the dense method costs approximately O(n^4) for a fixed number of input/output channels and O(n^2) working storage, and reports all n modes including multiplicity. It is intended for modal diagnosis of moderate-sized models, not as a replacement for a structured large sparse rank algorithm.

There is an analytic special case for exactly diagonal A when every input
column of B and every output row of C supports at most one state (several
distinct ports may support the same state). The normalized PBH rows and
dual observability rows are mutually orthogonal. For mode lambda, their
singular magnitudes are the hypotenuses of the separately scaled diagonal
distances |lambda - a_i| and corresponding port row/column norms. The
calculation retains wide binary exponents, so overflow of a norm or loss of
a nonzero direction under a concrete common scale is not necessary in this
case. The strict relative rank comparison precedes conversion of the
smallest/largest diagnostic to binary64; a positive diagnostic below its
representable range may display zero without implying deficient rank at
zero tolerance. The separate subspace check is the selection of coordinate
axes by the initial port-norm cutoff, since diagonal A leaves those axes
invariant; the resulting hidden coordinate poles require no projection
roundoff screen. For n distinct modes the structured path takes
O(n^2 + n(m+p)) work. Unsupported shared-port or nondiagonal structures
retain the general Schur/SVD checks and reversible scaling requirement.

The default relative singular-value cutoff is 64 times machine epsilon times the larger PBH dimension, applied to each PBH matrix's largest singular value. An explicit tolerance in [0,1) selects a different numerical rank resolution (zero removes truncation and is susceptible to roundoff). The reported normalized smallest singular-value ratio helps diagnose proximity to the cutoff. These are structural checks, not measures of weak actuator gain, physical sensor noise, or numerical conditioning in other state coordinate choices.

Dense computed modes within a Schur backward-error and roundoff screen of the stability boundary are classed `unresolved`. If any such mode is numerically rank deficient without a definite non-stable deficiency already present, the corresponding stabilizability or detectability conclusion is `inconclusive`. Full rank at every unresolved mode does satisfy the numerical modal test. Exact real triangular poles can be classified directly, including zero continuous-time poles and unit-modulus discrete-time poles. The Schur screen is not a rigorous eigenvalue perturbation bound for highly nonnormal or nearly defective matrices.

To detect false full rank caused by roundoff splitting defective eigenvalues, an independent real orthogonal staircase estimates the reachable subspace and its dual observable subspace. The initial input/output range is built by SVD; new columns are generated only into the orthogonal complement by the state dynamics, screened relative to its Frobenius norm. The complement is rotated with full orthogonal factors, then its invariance and orthogonality are checked. The modes of the unreachable/unobservable complement are evaluated with the projection error included in the stability screen. Both dimensions are returned, together with the modal and subspace conclusions separately. `controllable` and `observable` require full numerical rank in both checks. Contradictory numerical stabilization/detection conclusions are reported as `inconclusive`, rather than having a spurious full modal rank mask a hidden unstable subspace. A definite violation is retained when the other check is merely unresolved. All rank and stability results are numerical, not interval certificates.

The regression suite includes continuous and discrete hidden stable state examples, unstable and marginal modes, repeated defective real eigenvalues, a rotated complex pair, time- and input/output-unit changes by powers of two, near-threshold modes, a dense rotated defective four-state Jordan block with an invariant unreachable/hidden subspace, and malformed/extreme data. Separated diagonal regressions include an
unrepresentable smallest/largest diagnostic at zero tolerance, strict
positive cutoffs, opposite extreme poles, out-of-range explicit norms,
stable versus unstable hidden tiny poles, and rejection of unsupported
irreversible scaling.

For a dense real 2-by-2 state matrix, if both computed poles are reported strictly stable but the exact original Hurwitz signs (continuous) or strict Jury signs (sampled) contradict that global conclusion, neither numerical pole is assigned the unsupported stable label. Their computed values, ranks and singular ratios are retained, but their stability attribution is unresolved. Completely unreachable or unobservable original dynamics with this exact contradiction violate the hidden-stability test. For a partially hidden complement a satisfied result cannot be inferred from the contradicted spectrum; numerical violation or inconclusive evidence is retained. A full numerical port rank still satisfies the relevant PBH condition. This consistency screen does not promote uncertain stable cases, change tolerances or classify individual nonnormal modes exactly, and makes no higher-dimensional spectrum certificate.
