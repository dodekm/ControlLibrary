# Deterministic input/output subspace realization

`deterministic_subspace_realization` identifies a finite-record sampled
state-space model of a requested order from known inputs and observed
outputs. It uses a MOESP-style deterministic output-Hankel projection,
observability shift, and a separate rank-checked full-record linear fit of
input, feedthrough and initial-state coefficients. It does not require
measured states or Markov parameters estimated beforehand. ERA, FIR, ARX
and paired-state DMD are different methods.

## Data convention and numerical units

Inputs U are m-by-N and outputs Y p-by-N, with columns in time-node order.
The model convention is

    x[k+1] = A x[k] + B u[k]
    y[k]   = C x[k] + D u[k].

Input k is present at measurement k and over the following transition;
the last input only serves direct feedthrough. Supply the positive sample
period, requested positive dynamic order n and future block horizon h>=2.
The returned initial state is in the identified model's arbitrary state
gauge, not a reconstruction of a known physical coordinate state.

If m=0, supply a 0-by-N or default empty 0-by-0 input. This naturally gives
an autonomous deterministic output-Hankel route, with B n-by-0 and D
p-by-0. Its record must still excite all requested state directions via
the initial state; it is not stochastic output-only identification.
Missing/nonfinite observations or inputs are invalid; there is no hidden
interpolation or changing sample spacing.

Every input/output channel has a reported integer binary exponent, chosen
from its largest represented sample magnitude. Exact reversible scaling
is required before computation. Those channel scales are repeated at
all lags; numerical rank and fit errors use explicit normalized units.
An approximate noisy record is therefore not a fit in a hidden unweighted
physical metric. After realization in normalized coordinates, physical
B, C and D are mapped back through the appropriate exponents, requiring
reversible finite represented coefficients. The state gauge and A remain
unchanged. Loss of nonzero samples or coefficients is a failure, even
if the normalized problem alone were solvable.

## Subspace and model checks

Let J=N-h+1. The future block Hankels satisfy the exact deterministic
model identity

    Y_h = O_h X + T_h U_h,
    O_h = [C; C A; ...; C A^(h-1)].

Here T_h is the causal block input-output map. For full-row-rank U_h and
full-row-rank n state coordinates after projecting off the input row
space, the projected output column-space equals col(O_h), assuming O_h
also has rank n. These conditions concern the particular experiment. Full
input row rank alone does not ensure the state-excitation condition.

The method uses pivoted QR of U_h^T and applies its implicit Householder
transform to Y_h^T, retaining the trailing coordinates. It checks input
rank and the original input trailing-coordinate residual. There is no
J-by-J projector or full null-space materialization. A thin SVD of the
trailing projected output obtains the observable-state basis. Its rank
cutoff includes a conservative absolute roundoff floor from the original
normalized output Hankel, so a projection that is only roundoff does not
become a fabricated state direction purely through a tiny relative spectrum.
The method checks the actual projected reconstruction tail and basis Gram
defect, not just singular-value count.

Default deterministic order requires resolved rank equal to n. Explicit
`allow_approximate_order` may retain a separated leading n-dimensional
subspace only if all actual tail, shift and original-record residual
checks pass. No automatic order/stability selection or pole projection
is performed. QR pivot and singular cutoffs include numerical dimension
floors; these are finite numerical checks rather than exact statistical
identifiability certificates.

Use the first p basis rows as normalized C and solve O_top A approximately
O_bottom with a full-rank SVD. The independently checked shift error uses
the Frobenius norm of the whole retained basis as scale. To fit B, D and
x0 for the fixed A,C, propagate the coefficient map for all n+nm+pm
unknowns, including the direct-feedthrough contribution at each node.
Solve the full-record column-equilibrated parameter design by rank-checked
SVD, not normal equations. Check actual fit residual and normalized LS
stationarity. Finally verify both the original normalized-record recurrence
and the physically mapped model's recurrence, using guarded represented
signed-product reductions for exceptional affine sums. Small exceptional
reductions use two bounded 256-bit signed magnitudes when at most 16 nonzero
binary64 products and their exact exponent span (including carry headroom)
fit. Count admission precedes factor splitting, and exact exponent/carry
admission precedes products. Products, alignment, cancellation and
guard/sticky rounding are exact. Otherwise the unchanged full accumulator
replays the original terms (or their complete exact factor cache) in order,
without using any partial compact result. The ordinary arithmetic gate, represented output, exact
replay count and natural rounded-to-zero count are unchanged. A naturally decaying
computed affine intermediate may round once to zero below binary64 range;
nonzero exact reductions which round to zero are separately counted. This
does not relax reversible original data/coefficient scaling or the final
rank/residual tests, and is not formal interval certification. A nonrepresentable
physical direct-feedthrough coefficient cannot be repaired by an arbitrary
change of state basis.

The result includes rank/actual residual diagnostics and factorization
attempt counts. Incomplete results expose no partial physical model or
initial state. The workspace cap conservatively counts tracked dense
buffers, including the full-record parameter design and factors; it is
not a process RSS guarantee. Factorization limits are checked before
actual attempts. Ordinary input-output route uses one QR and three SVDs;
autonomous route uses three SVDs. Infeasible dimensions/order/horizon are
invalid input, while data rank loss, unresolved range or tolerance failure
is reported explicitly.

This is a deterministic finite-record construction. A successful numerical
result does not establish a unique physical state basis, global joint
optimality for noisy data, stochastic consistency, stability, predictive
validity on arbitrary future inputs, or recovery of true latent dynamics.
For new records with different initial state, estimate/supply that state
separately before evaluating predictions. Held synthetic examples compare
responses restarted from the same initial state in their respective gauges.

## Example

```cpp
#include <control_library/control_library.hpp>
using namespace control_library;
Matrix u(1,8),y(1,8);
u << 1.,0.,2.,-1.,0.,1.,-2.,1.;
y << 5./4.,5./2.,7./4.,35./8.,5./16.,13./32.,101./64.,-347./128.;
DeterministicSubspaceOptions settings;
settings.order=1;
settings.block_rows=2;
auto fit=deterministic_subspace_realization(u,y,.25,settings);
if (fit.complete()) {
    // Transfer invariants for this exact synthetic record:
    // A=1/2, CB=2, D=1/4, in an arbitrary identified state gauge.
}
```
