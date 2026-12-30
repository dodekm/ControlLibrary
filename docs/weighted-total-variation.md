# Weighted one-dimensional total variation denoising

For finite scalar observations $y_i$ in their supplied order, fit a jump-penalized signal (typically with constant plateaus) by solving

$$
\min_x\ \frac{1}{2}\sum_{i=1}^{n} w_i(x_i-y_i)^2
    + \sum_{i=1}^{n-1}a_i|x_{i+1}-x_i|.
$$

Here $w_i>0$ are objective weights (not standard deviations), and $a_i\ge0$ are direct adjacent-edge costs. A zero cost splits the sequence into independent problems; an invalid dimension, negative cost or nonpositive weight is rejected. Strict convexity gives a unique minimizer in real arithmetic. No ordering by predictor or sample time is performed. Choose edge costs for the actual application rather than implicitly treating them as time increments.

```cpp
Vector observations(4), costs(3);
observations << 0., 4., 9., 13.;
costs << 1., 0., 1.;  // Known reset between the middle observations.
auto fit = solve_weighted_total_variation(observations, costs);
if (fit.complete()) {
    // fitted = [1, 3, 10, 12], edge_dual = [1, 0, 1].
}
```

This is an offline fit using all supplied observations within each independent run. It is not a causal estimate and must not be used to claim detection latency. A penalty can shrink or erase genuine jumps, and a known reset should be split or assigned a zero edge cost. Unlike isotonic regression it does not enforce monotonicity. Unlike a natural cubic smoothing spline it does not require continuous derivatives. No uncertainty estimate, automatic penalty selection, or physical/clinical decision is implied.

## Method and arithmetic

Write the prefix objective minimized over all previous coordinates for a given last coordinate $t$ as $F_i(t)$. Its derivative $g_i$ satisfies

$$g_i(t)=w_i(t-y_i)+\operatorname{clip}\bigl(g_{i-1}(t),-a_{i-1},a_{i-1}\bigr).$$

This follows by scalar minimization of $F_{i-1}(z)+a_{i-1}|t-z|$. The derivative is continuous, strictly increasing, piecewise affine in exact arithmetic. Save the two roots of $g_i(t)=\pm a_i$, solve $g_n(t)=0$, then recover earlier values by clamping each successor into the saved bracket. Clipping discards outer pieces and inserts at most two new affine tails. Each retained piece has slope and affine moment from a suffix of the observations plus a fixed signed edge term. No approximate subtraction of two rounded cumulative slopes is needed.

This implementation uses the existing fixed-width exact binary accumulator for weights, products and prefix differences. To limit memory, reverse-signed prefixes are stored only every 32 samples and at most 31 individual terms are added for each query. A narrow, same-sign run is centered at a data value. Root locations use a scaled significand/exponent representation even beyond the finite binary64 range. Quotients and comparisons are approximate, not formally outward rounded. Equal rounded knots may collapse; the data hull bounds candidate conversion and a block-moment correction may be tried. The search is not itself a numerical certificate.

Under the named fixed-width binary64 arithmetic and checkpoint stride, the number of root computations and discarded pieces is linear in the sample count: each piece is inserted at most once and removed at most once. Storage is linear with the sample count. This is a work-count property, not a measured runtime improvement or a bit-complexity claim. The workspace cap conservatively counts named dynamic vector payloads (including the largest run), not allocator overhead, stack use, or process RSS. The cap does not guarantee that allocations succeed; an allocation failure may propagate.

## Success criterion

Set $u_0=u_n=0$. The represented edge duals lie exactly in $[-a_i,a_i]$ and equal the appropriate signed cost on every nonzero represented fitted edge. When adjacent fitted values coincide, a feasible rounded dual is chosen from the exact prefix residual. The implementation then uses exact binary accumulation to check both signs of the original-coordinate residual inequality

$$
\left|w_i(x_i-y_i)+u_{i-1}-u_i\right|
\le w_i\left(\text{atol}+\text{rtol}\max(|x_i|,|y_i|)\right).
$$

If all inequalities pass, the feasible dual and complementarity imply that the returned vector is the unique real minimizer for some perturbed observations $y_i+\delta_i$, with $|\delta_i|$ bounded by the stated right-hand observation tolerance. This is a backward-error certificate for the represented input data; at zero tolerances it is an exact KKT certificate. Nonzero tolerances do not assert exact stationarity for the unperturbed data, nor correctly rounded fitted values. The relative tolerance is relative to absolute observation levels (not to the amplitude about a baseline); use an appropriate absolute tolerance or centered/scaled application data if small variations about a large offset matter. The reported maximum perturbation is only a rounded diagnostic and can be infinite. At a positive penalty, the exact minimizer or dual may be nonrepresentable even when every input is finite. Such a case can legitimately fail a strict certificate: a noncomplete result is not success. The workspace cap may also prevent completion.

A finite candidate and feasible dual can be returned with tolerance_not_met; no claim of satisfactory optimality is made. A failed root construction or workspace guard instead returns numerical_failure, possibly with an empty fit. Check complete() before relying on an optimum.

The exact accumulation path assumes IEC 559 binary64, round-to-nearest, gradual underflow and compilation without unsafe floating-point transformations. The solver rejects detected unsupported arithmetic (including non-nearest rounding or flush-to-zero/denormals-are-zero behavior) before reading input values and sets unsupported_floating_environment. The arithmetic probe restores the standard C++ floating exception flags and does not change rounding or force hardware modes. The solver's subsequent ordinary arithmetic may raise flags of its own. Nonstandard unmasked floating exceptions/traps or implementation-defined extended status flags are outside the portable preservation guarantee.

## Independent references

The focused test contains a fixed collection of actual binary64 inputs and rounded exact references derived by independently enumerating constant-block and signed-edge faces using rational arithmetic; the reference verifies the original-data KKT conditions. The fixtures include zero-cost resets, adjacent threshold floats, high offsets, extreme weight ratios, subnormal and overflowing-intermediate regimes and an unrepresentable-dual failure case. The suite also contains strict KKT controls, floating-environment rejection controls and deterministic 4,096-sample cases. The standalone consumer exercises the zero-cost reset example.
