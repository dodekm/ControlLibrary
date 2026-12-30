# Weighted isotonic regression

`solve_isotonic_regression` estimates a monotonic response along an
already-ordered sequence. It minimizes weighted squared fitting error
without prescribing a parametric response shape. It can be useful for
monotone calibration curves or ordered experimental measurements, when
the scientific assumption that the response is monotone is appropriate.
It does not infer a predictor order, group repeated predictor values,
estimate uncertainty or establish causality. If several observations
at the same predictor must share a fitted value, aggregate them using
the appropriate weights before supplying the ordered sequence.

```cpp
#include <control_library/isotonic_regression.hpp>

using namespace control_library;
Vector y(4); y << 3., 1., 2., 4.;
Vector w(4); w << 1., 3., 1., 2.;
IsotonicRegressionOptions options;
options.lower_bound = 1.75;
options.upper_bound = 3.;
const auto fit = solve_isotonic_regression(y,w,options);
if (fit.complete()) {
    // fit.fitted = (1.75, 1.75, 2, 3).
}
```

All input observations must be finite; an empty weight vector selects
unit weights. Supplied weights must be finite, strictly positive, and
dimensionally compatible. These are quadratic objective weights (for
example inverse variances when known), **not** standard deviations.
No zero-weight/missing observation convention is implicit. Common lower
and upper limits may be infinite in their respective directions; the
same finite bound for both fixes all fitted values.

## Mathematical method and exact feasibility

For the increasing case, the strictly convex problem is

```text
minimize (1/2) sum_i w_i (x_i-y_i)^2
subject to L <= x_0 <= x_1 <= ... <= x_(n-1) <= U.
```

The unique unconstrained-range monotone solution can be characterized by

```text
x_i = max_(a<=i) min_(b>=i)
      (sum_(j=a)^b w_j y_j)/(sum_(j=a)^b w_j).
```

The pool-adjacent-violators algorithm (PAVA) maintains an ordered stack of
contiguous constant blocks. Initially each observation is a singleton.
If the previous block's level exceeds the next block's level, the
two blocks merge and use their combined weighted mean. Repeat until
adjacent levels are ordered. Each observation enters the stack once,
and each merge reduces the stack size by one, so there are at most
n-1 merges. Clipping the resulting monotone levels to a common range
[L,U] gives the range-constrained solution. The nonincreasing case
uses sign-reversed observations and bounds. The represented output
must obey the original monotonic inequalities and common bounds exactly;
no epsilon relaxes a monotonic constraint. Equal represented levels
form maximal constant blocks in the reported partition.

The ordinary pool path accumulates moments using binary significands
and exponents rather than overflowing raw products or weight sums.
A cancellation or ambiguous adjacent-level ordering guard retries
pooling with exact weighted moments, not a perturbed ordering.
The exact path uses mergeable signed binary accumulation for the
weighted numerator and positive weight sum before converting their
quotient to binary64. Each exact block merge adds fixed-size word arrays
with checked carry; a failed overflow leaves the merged accumulator
unchanged. Singletons need no exact state allocation. All final pooled
means are recomputed from exact moments and corrected using original-data
weighted residuals where the correction is representable. If refined
neighbouring levels reverse order by rounding, the solver retries using
exact block sums or retains the ordered exact-pooled levels for
certification. `force_exact_block_sums=true` skips the ordinary path.

Both PAVA paths use O(n) stack operations and memory (binary64
accumulator storage is fixed). The exact route has a higher per-block
memory/work constant and is not universally faster. There is no
n-by-n normal matrix or general-purpose quadratic solver. The usual
certificate scans the data linearly; near-tied physical tolerance
inequalities may exceptionally require recomputing individual tested
prefixes/suffixes, so the complete verification cost need not be
strictly linear in a deliberately adversarial near-threshold workload.

## Original-data directional KKT certificate

Let `g_i = w_i(x_i-y_i)`. For each maximal constant block in the
increasing fit, the exact directional KKT conditions are:

- At an interior level, every prefix has sum of gradients <= 0 and
  every suffix has sum of gradients >= 0. This includes the full block
  in both directions and hence its total gradient is zero.
- At the lower bound (with distinct upper bound), use only suffixes:
  these are the feasible directions increasing a suffix.
- At the upper bound, use only prefixes: these are the feasible
  directions decreasing a prefix.
- At a fixed common bound, there is no nonzero feasible direction.

These sign conditions generate the feasible cone at the represented
monotone fit. The exact conditions are necessary and sufficient for
this convex problem. The implementation uses a user-set numerical
tolerance in observation units: for a tested prefix or suffix I, a
positive directional violation must be at most

```text
(absolute_tolerance + relative_tolerance *
 max(abs(block_level), max_(i in I) abs(y_i))) * sum_(i in I) w_i.
```

The default relative tolerance is 64 binary64 machine epsilons;
the default absolute tolerance is zero. Both can be set to zero to
request the exact represented sign conditions, which may be
unattainable when a mathematical block mean is not representable.
The relative tolerance must be in [0,1). Gradient sums preserve the
original physical represented products and differences, rather than a
rounded weighted mean or normal equation. A finite represented difference
is used directly in the exact weighted residual sum only when a zero
operand or the same-sign factor-two bound guarantees that the subtraction
is exact (including gradual underflow); otherwise the original signed
product expansion is retained. An ambiguous threshold
comparison recomputes the signed inequality from exact binary terms.
The reported maximum directional violation is a rounded diagnostic,
not the acceptance criterion. Positive tolerance is a numerical KKT
certificate, not a zero-error real-arithmetic or statistical guarantee.

`complete()` requires a finite monotonic/range-feasible vector and the
original-data directional certificate. If the certificate still fails
after the exact route, the status is `tolerance_not_met`: the candidate
can aid diagnosis but should not be described as a certified fit.
A computational range failure is not proof of mathematical infeasibility.
The weighted residual Euclidean norm is computed from exact weighted
squares of certified exact represented differences, or from the original
signed expanded products when that difference is not certified exact.
The square root is taken in normalized units before conversion. A truly out-of-range norm may be infinite without invalidating
a finite certified fit; it is a separate diagnostic.

## Verification and paired performance

The dedicated test exercises bounded increasing/decreasing fits, exact
ties and fixed bounds, invalid weights and options, huge cancelling
products, overflowing SSE with representable norm, subnormal products,
and exact zero tolerance. It checks 128 planted dyadic block solutions
and 192 independent max-min references against both guarded and forced
exact paths. The 192 reference fixtures agreed exactly in fitted
coordinates and objective in the isolated GCC run; the largest
original directional violation was 2.91259e-16. The private exact
accumulator merge is independently tested on 20,000 terms against
serial accumulation and permutation/tree merges, a huge cancellation
retaining a subnormal tail, and artificially repeated positive and
negative self-merges through the checked overflow boundary.

An optional independently implemented Python Fraction oracle has no
third-party Python dependencies:

```sh
python tests/isotonic_exact_reference.py build/test_isotonic_regression
```

Use the executable path for the relevant build configuration. This
oracle tests exact rational max-min solutions and physical directional
inequalities on 896 deterministic random/adversarial dyadic sequences,
including products hundreds of exponents apart, exact opposite-sign
cancellation and near-ULP level comparisons. Both guarded and forced
exact routes returned 26,344 of 26,368 fitted coordinates exactly equal
to the independently rounded rational result, with all others within
one ULP; 381 guarded cases retried exact pooling. No false successful
certificate or missed certifiable oracle fit was observed. This is
finite empirical verification, not a proof over all floating-point inputs.

Build the optional paired benchmark using
`cmake --build build --config Release --target benchmark_isotonic_regression`.
It compares guarded and forced-exact PAVA (both fully certified) against
the independent direct O(n^2) max-min interval formula on the same
8,192 ordered weighted observations and common bounds. It checks fitted
coefficients and objective against the direct formula before and during
the timing. Three isolated GCC 14.2/Eigen 3.4.1 optimized run medians
(seven alternating batches of three solves) were 8.004/8.056/8.234 ms
for guarded PAVA, 12.927/12.230/12.277 ms for exact PAVA and
253.023/231.088/253.842 ms for the direct reference. Median run medians
give about 31.4-fold lower elapsed time than the direct interval
formula and 1.52-fold lower than forced-exact pooling on this fixture.
All routes produced identical represented coefficients and objective
(sum of weighted squared errors 1346.17446344); the two PAVA paths each
used 7,965 merges and produced 217 maximal fitted blocks, with maximum
directional violation 4.411e-16. The guarded path did not retry on this
fixture. The reference formula is a verification baseline, not a
claim that other optimized isotonic implementations are equally slow.
Timings depend on data, tolerances, compiler, hardware and concurrent
load; these ratios are fixture-specific.
