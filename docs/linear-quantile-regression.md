# Weighted linear quantile regression and least absolute deviations

The `linear_quantile_regression` API evaluates an ordered grid of
quantile levels \(0<\tau<1\). For a finite original regressor \(A\),
observation vector \(b\), and nonnegative observation weights \(w_i\),
it solves the convex piecewise-linear check-loss fitting problem

\[
 \min_x \sum_i w_i\,\rho_\tau(b_i-A_i x),\qquad
 \rho_\tau(r)=\begin{cases}\tau r,&r\ge0,\\
 (\tau-1)r,&r<0.\end{cases}
\]

At \(\tau=1/2\) this objective is half the weighted sum of absolute
deviations, with the same minimizers as weighted LAD. Unlike squared
or Huber loss, positive and negative residuals can have different linear
costs. A coefficient fit can be nonunique even with full column rank.
Zero-weight rows do not enter the fit. Positive-weight exactly zero-design
rows contribute a constant to the reported objective but are excluded
from variable fitting, range scales and stopping tolerances, so a huge
constant cannot falsely certify a variable estimate.

## Fitted-space splitting with one reusable factor

For the variable rows, exact reversible powers of two equilibrate each
nonzero design column, the observation vector and the weights. Write

\[
 B=A D^{-1},\quad y=b/2^{e_y},\quad
 \widetilde w=w/2^{e_w},\quad x=2^{e_y}D^{-1}z.
\]

Here \(D\) is the binary column-unit diagonal. Every nonzero represented
entry must round trip during materialization. A direct thin SVD of \(B\)
defines a retained left singular basis \(U\), right basis \(V\) and
singular values \(s_i\) from a declared relative cutoff. The comparison
uses the sign of the represented singular-value/product difference;
no dense normal equations are formed. The resulting fitted value lies
in \(\mathcal R(U)\), and a given fitted vector is mapped back using
\(z=V\operatorname{diag}(1/s_i)U^Tf\). This picks a minimum-norm
representation in the retained, binary-equilibrated coordinates for
that fitted vector. It is not necessarily a minimum norm in the physical
coefficient units or a unique minimizer across all fitted vectors.

The alternating direction method of multipliers (ADMM) splits the
constraint \(f+r=y\) into an orthogonal fitted-space projection and an
asymmetric residual shrinkage. With positive penalty \(\varrho\), signed
dual \(u\), relaxation \(1\le\alpha<2\), and scaled dual box
\([l_i,h_i]=[-(1-\tau)\widetilde w_i,\tau\widetilde w_i]\), a step is

\[
 \begin{split}
 f^+&=UU^T(y-r+u/\varrho),\\
 \bar f&=\alpha f^++(1-\alpha)(y-r),\\
 t&=y-\bar f+u/\varrho,\\
 u^+&=\operatorname{clip}(\varrho t,l,h),\\
 r^+&=t-u^+/\varrho.
 \end{split}
\]

The last two equations are the asymmetric soft-thresholding proximal
operation for the check loss. The actual iteration budget covers all
steps. Optional residual-balance penalty changes preserve the signed dual and
are confined to a finite initial adaptation window. Afterwards the
requested initial penalty is restored and held fixed, rather than
allowing repeated adaptive changes to oscillate indefinitely. Repeated
quantiles reuse the factorization; the previous completed state may
initialize a later grid point, with the dual clipped to its new feasible
box, but **the penalty is reset** for the new quantile. Carrying a very
small previously adapted penalty into a neighboring quantile can severely
delay active-set identification. A cold-path option is available. Warm
starts can help or hinder depending on changes in active residuals.

### Bounded active-vertex polishing

A piecewise-linear optimum often has enough zero residuals to identify
an affine vertex in the fitted space. At a bounded number of intervals (initial spacing doubles after every
fourth attempt, allowing later attempts during long solves) the
implementation orders near-zero residual rows, greedily selects
independent rows, and solves their small fitted-space system. It proposes
a dual using fixed endpoint signs on nonselected rows and a linear
solve for selected dual coordinates, clipped to their inward box. Tied
or nearly zero nonselected residuals can retain their current dual
candidate. The vertex may be wrong, rank deficient, or not globally
optimal: **every** proposal must pass the same actual physical
KKT checks as an ordinary ADMM candidate. Failed proposals are
discarded. This does not enumerate vertices or certify convergence
from an auxiliary active set alone. The maximum number of attempts,
actual attempts and accepted polished points are reported separately
from splitting iterations. Setting the polish count or interval to
zero enables an otherwise identical unpolished comparison.

## Exact scalar finite-sample quantiles

For a single physical coefficient and nonzero row \(a_i\), the breakpoint
is \(t_i=b_i/a_i\). Its derivative jump has magnitude
\(c_i=w_i|a_i|\); the left slope contribution is
\(-c_i\tau_i\), where \(\tau_i=\tau\) when \(a_i>0\) and
\(\tau_i=1-\tau\) when \(a_i<0\). The optimum is the first ordered
breakpoint where the cumulative jump reaches the initial slope magnitude
\(\sum_i c_i\tau_i\).

The implementation uses signs of exact cross-product differences to
order original represented breakpoints, grouping exact equal ratios
before testing the cumulative slope. When all nonzero variable-row
design and response magnitudes are between 2^-400 and 2^400, the
two signed cross products are finite normal (or exactly zero).
Strictly unequal rounded products determine the exact sign by
monotonicity of rounding; rounded equality, including true ratio ties
and distinct ratios with rounded-equal products, still takes the
unchanged exact signed binary-product comparison. Outside this
ordinary range the original exact comparison is always used. No new
workspace or change to stable sorting, point budgets or logical
work counters is required. The slope comparison uses signed
binary products of the original weights, design entries and quantile
level, rather than a rounded sum of weights. If the cumulative slope is
exactly zero, the entire interval until the next distinct breakpoint
is optimal; this API deliberately selects the **lower endpoint**. The
breakpoint order is reused for every quantile with zero splitting
iterations and no SVD. In scalar paths with 16–65536 variable rows and at
least four potentially attempted/retained points, visited exact tie-group
boundaries are also reused lazily: the first visit compares the same
original group head with subsequent ordered rows, and subsequent points
reuse that prefix only. No unseen groups are compared in advance. The
requested cache is at most 65536 `size_t` entries; dense, small, oversized,
single and tightly budgeted paths allocate no group-boundary table. Each
point still evaluates its original signed slope, dual endpoints and
certificate with unchanged arithmetic and logical work diagnostics. The active tied rows supply subgradient freedom
to reduce the original score inside the feasible dual box. The actual
represented coefficient and dual still undergo numerical certification.
An unrepresentable physical breakpoint or unresolved endpoint range
is not treated as a completed fit.

## Physical residual, dual and complementarity certificate

For positive-weight variable rows, the supplied normalized dual
candidate must lie in an inward-rounded representation of the exact
check-loss slope box. For example, an upward-rounded positive endpoint
is moved inward if its exact original represented product is smaller.
A nonzero endpoint that cannot be resolved in the normalized range
fails that quantile rather than becoming an implicit zero weight.

For an actual represented coefficient vector \(x\), compute its
original-data residual, with signed binary residual products for
exceptional cancellation/range cases, and convert it to the observation
units used above. The normalized dual box guarantees the exact
per-row Fenchel slack is nonnegative:

\[
 G_{\rm F}
 =\sum_i \left(\widetilde w_i\rho_\tau(r_i)-u_i r_i\right)
 =\sum_i |r_i|\begin{cases}
 \tau\widetilde w_i-u_i,&r_i\ge0,\\
 u_i+(1-\tau)\widetilde w_i,&r_i<0.
 \end{cases}
\]

The difference in slope products is evaluated directly rather than
subtracting two potentially huge objectives. The candidate must satisfy
both retained-space and original binary-equilibrated score checks:

\[
 \begin{split}
 |U^Tu|&\le \epsilon_a+\epsilon_r |U|^T\widetilde w,\\
 |B^Tu|&\le \epsilon_a+\epsilon_r |B|^T\widetilde w,
 \end{split}
\]

componentwise, and
\(G_{\rm F}\le\epsilon_a+\epsilon_r L_{\rm variable}\), where
\(L_{\rm variable}\) is the normalized variable-row check loss.
The tolerances operate in the declared binary units. The code reports
the original weighted variable and total loss, Fenchel gap and actual
dual scores; normalized variable dual coordinates correspond to the
returned original row indices and binary weight exponent.

If \(A^Tu=0\) **exactly** and the dual box is feasible, the Fenchel
gap is the primal-dual objective gap; otherwise the approximate score
criterion is not a rigorous lower bound on the original LP optimum.
These are finite-tolerance numerical stationarity/complementarity
checks, not a symbolic global certificate, rank/uniqueness claim or
bound on coefficient error for an ill-conditioned design. A truncated
numerical subspace is also not a claim about exact algebraic rank.
No nonzero physical coefficient is silently rounded to zero.

Scaled loss/gap quantities retain a binary fraction/exponent, even
when their rounded display values are zero or infinite. Positive-weight
constant rows can therefore contribute a very large loss without
altering the variable fit or its convergence test. Zero design rows
in the dual can independently choose their appropriate sign endpoint;
the normalized variable-dual output excludes them.

## Example

```cpp
#include <control_library/control_library.hpp>
using namespace control_library;

Matrix A = Matrix::Ones(4,1);
Vector b(4);
b << 0., 1., 2., 3.;

const auto result = linear_quantile_regression(A,b,{0.25,0.5,0.75});
if (result.complete()) {
    // At median level the lower endpoint of the optimum interval [1,2]
    // is selected, so the coefficient is 1.
    const auto& median = result.points.at(1);
    const double coefficient = median.coefficients(0);
    (void)coefficient;
}
```

Actual attempted quantiles, per-point and total iterations, retained
coefficient/dual entries, maximum grid metadata and dense matrix
workspace are bounded. Budget exhaustion or numerical range failure
leaves an incomplete result, even if a candidate can be returned.
Path points remain in the caller's order. No automatic monotonicity
constraint couples independently fitted quantile lines: fitted
conditional quantiles can cross. Appropriate sampling/model assumptions,
dependent observations, and held-out validation must be considered
before interpreting them as calibrated conditional distributions.
The method is a numerical fitting tool, not a statistical confidence
interval or model adequacy test.

The focused suite compares weighted scalar finite-sample optima and
exact ties, opposite signs and column exponents, rank-deficient fits,
constant/zero-weight rows, endpoint range and work limits. Dense
small full-rank fixtures are checked against independent exhaustive
LP vertex enumeration and the returned dual certificate. It includes
otherwise identical polished/unpolished paths. A fixed binary64 stress
fixture (96 observations, five coefficients) previously failed to
complete a warm path near quantile 0.6 when an inherited small penalty
and continuing adaptation stagnated, even at a larger iteration cap.
The finite adaptation safeguard and late bounded polishing are tested
against a separately solved primal/dual LP vertex, including cold,
warm and repeated quantile requests; the certificate tolerances are
unchanged. This is a regression for that failure, not a guarantee of
convergence for every data set. The optional target
`benchmark_linear_quantile_regression` measures actual iteration and
polish counts, matched certified objective values and paired elapsed
times with/without polishing and warm starts. Performance and warm-start
effects are specific to the measured problem, not universal promises.
