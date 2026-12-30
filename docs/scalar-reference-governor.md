# Scalar reference governor

Use `control_library/scalar_reference_governor.hpp` to compute the scalar online admissibility update when a previously accepted reference is still feasible at the current state and a caller supplies a polytope in state/reference coordinates.

This method is distinct from constrained steady-state target selection: it does not solve a plant equilibrium optimization. It is also not a predictive controller or a construction of a maximal output admissible set. It computes the largest permitted **represented** move toward a requested scalar reference for a supplied, already established constraint set.

## Problem and exact scope

For represented finite binary64 data, the caller supplies inequalities

```
H*x + b*v <= h
```

where `x` is the current state, `v` the scalar reference, each row of `H` has one coefficient per state component, and `b` and `h` contain one scalar per row. All inequalities are inclusive. Empty rows describe an unconstrained set; empty state columns describe purely scalar half-spaces. Let `p` be the previous finite reference and `d` the requested finite reference. The established segment is

```
S = {p + alpha*(d-p) : 0 <= alpha <= 1}.
```

This is the mathematical segment, not a numerically rounded computation of `d-p` or `alpha`. The accepted answer is the farthest finite binary64 numerical value in `S` toward `d` satisfying every original represented inequality in exact arithmetic on the supplied operands. The implementation uses no tolerance to relax a row, and does not compute a rounded convex-combination fraction that could move beyond the bound. If `d` satisfies every row, it is returned exactly as supplied. If a valid anchor has no numerically distinct feasible step toward the request, returning the unchanged reference is a successful constrained result. Signed zeros are numerically equal.

If `p` is not feasible at the supplied `x`, the segment anchor assumption is broken. The method reports `previous_reference_infeasible` with the first failed row; `reference` remains NaN. It does **not** assert all alternative references are infeasible, and it does not silently choose another anchor. It is up to the caller to choose and independently verify an appropriate feasible recovery. This refusal is especially relevant if model/state assumptions or measured operating conditions change.

The polytope must already encode any desired predictions, output/actuator constraints, margins, uncertainty assumptions, hold semantics and invariant/terminal set properties. One exact pointwise admissibility result says nothing by itself about the real plant, the next state, recursive feasibility, stability, tracking performance, sampled/hardware timing, or model uncertainty. The function does not implement a plant controller, safety certification, set synthesis, or automatic fallback.

## Algorithm and bounded work

Define the exact row offset `o_i = sum_j H_ij*x_j - h_i`. Verify `o_i + b_i*p <= 0`, and identify all rows where `o_i + b_i*d > 0`. Signed integer-limb accumulation of represented products retains even tiny nonzero signs and cancellation between individual products outside ordinary binary64 range. Merely computing a dot product and comparing its rounded value can falsely admit a violating row.

For movement to a larger reference, every blocking row must have `b_i > 0` and bounds `v <= q_i = -o_i/b_i`. For movement to a smaller reference, every blocking row has `b_i < 0` and bounds `v >= q_i`. Since the anchor is feasible and all inequalities are affine, a row that admits both segment endpoints admits the entire segment. Among blocking rows choose the smallest exact-real `q_i` for upward movement or the largest for downward movement. A ratio need not be explicitly rounded or representable. For two blocking rows `i,j`, their coefficients have the same nonzero sign, and

```
q_i - q_j = (o_j*b_i - o_i*b_j)/(b_i*b_j),  b_i*b_j > 0.
```

The numerator is evaluated as an exact signed sum of the **original** products of at most three represented operands. This compares the exact rational boundaries without rounded row offsets, rounded ratios, or range-prone cross-products. Exact ties retain the earliest row, deterministically.

For finite IEC 559 binary64 values, a monotonic unsigned encoding is obtained by complementing all bits of negative representations and flipping the sign bit of nonnegative representations. The code restricts the integer interval to the two finite endpoints, so no infinity or NaN lies inside it. Negative zero and positive zero have adjacent encodings but the same real value. Track one feasible and one infeasible endpoint, and bisect only the selected half-space. After every iteration, integer bracket width shrinks to at most its previous ceiling-halved width. The initial width is below `2^64`, so no more than 64 midpoint checks are needed. No iteration bound depends on the real magnitudes, their ratio, or a numerical root tolerance.

Finally verify the selected candidate on every original half-space, using exact represented products again. Use `nextafter` toward the request to verify that the next numerically distinct finite reference violates the original selected row. Because that row has strict monotone violation along the segment, this excludes every farther represented reference. Consequently the accepted candidate is genuinely maximal in the stated represented-feasibility problem, not an approximate projection or an optimizer tolerance claim. The diagnostic `next_reference_infeasible_verified` is true on such a constrained success; it is false when the desired endpoint itself is admissible.

For `m` constraints and `n` state components, the exact row offset and rational boundary selection use a fixed number of passes over the `m*n` matrix entries and at most `m-1` cross-boundary comparisons. Once a limiting row is selected, the 64 midpoint checks reuse its exact offset; no full matrix traversal occurs at each midpoint. A final full independent original-row check and a next-value witness complete the constrained result. Scratch storage remains fixed with respect to the problem dimensions (fixed-width accumulators and scalar counters). The API holds the supplied matrices/vectors by const reference and never allocates a dense trial array. The size caps bound constraints, state dimension and matrix entries, not all CPU cycles or elapsed time. No benchmark or hard real-time claim is made by this mathematical work bound.

## API example (deterministic academic thermal process)

```cpp
#include <control_library/scalar_reference_governor.hpp>
using namespace control_library;

// Normalized sampled teaching model x_next=(x+v)/2.
// Admissible set: 0<=x,v<=1, abs(x_next-x)<=1/4.
ScalarReferencePolytope P;
P.state_coefficients.resize(6,1);
P.state_coefficients << 1., -1., 0., 0., -.5, .5;
P.reference_coefficients.resize(6);
P.reference_coefficients << 0., 0., 1., -1., .5, -.5;
P.upper_bounds.resize(6);
P.upper_bounds << 1., 0., 1., 0., .25, .25;
Vector x(1); x << 0.;
auto result = govern_scalar_reference(P,x,0.,1.);
// Verified represented reference is 0.5, not 1.0; otherwise inspect status.
```

For this particular exact scalar arithmetic example, repeated calls with the updated state yield the references `0.5, 0.75, 1, 1, 1`. The exact predicted state sequence is `0.25, 0.5, 0.75, 0.875, 0.9375`. These examples illustrate how a fixed supplied set constrains a step, not a validation of another plant. If the measured state is replaced with `0` while the previous reference is `1`, the same set rejects that anchor, even though requesting `0` may be feasible.

## Diagnostics and arithmetic

- `complete()` is the only success test. A noncomplete result contains NaN for the actionable reference.
- `reached_requested_reference` distinguishes an admissible full move from a constrained move. `changed` distinguishes a nonzero numerical move from a normal constrained hold.
- `limiting_row` uses the caller's row order and is zero-based; `-1` represents no selected blocking row. `violated_previous_row` reports the first observed infeasible anchor inequality.
- `previous_rows_checked`, `requested_rows_checked`, `blocking_rows`, `limiting_comparisons`, `lattice_checks`, and `accepted_rows_verified` expose the actual work. Earlier counters/limiting rows are partial diagnostics on a failed anchor check, not a feasible update. On an unrestricted success, existing exact request checks are reused as accepted-row checks.
- Input row/dimension/matrix element caps are checked before scanning large coefficient arrays. Shape/endpoint validity is checked before size caps. Nonfinite coefficient or state data in admitted shapes throws `std::invalid_argument`.
- The supported numerical domain is ordinary strict, nontrapping IEEE binary64 arithmetic with detected nearest rounding, gradual underflow and the expected bit representation. A guarded probe tests denormal input, exact/inexact tiny output, a positive midpoint tie and nearby rounding. Probe results are materialized before restoring standard exception flags. Unsupported detected arithmetic/layout returns no reference rather than forcing a caller's rounding control. This is not universal detection for arbitrary implementation-specific environments. Ordinary numerical work may set flags. Allocation outside this method or during result/string construction can fail normally even with size caps.
- Exact feasibility is relative to the **represented** original matrix, vector and state values. A row computed by caller-side model reduction or prediction may already contain modeling/rounding error; experiment-specific certified margins or interval analysis must account for that separately.

## Verification

Focused cases cover exact rational bounds for ordinary and widely scaled operands, signed zero, feasible anchors, empty constraints, ties and multiscaling, a hidden subnormal sign, overflow-canceling coefficients, a hidden one-unit violation behind a rounded dot product, exact maximum finite segment, no-motion boundary, infeasible anchor and explicit input caps. The expected values are generated independently by exact rational interval endpoint evaluation and directional representable rounding. Tests also check exception and termination behavior and a small exact thermal example. Actual supported toolchain/CI verification remains separate from the mathematical source-reference evidence.
