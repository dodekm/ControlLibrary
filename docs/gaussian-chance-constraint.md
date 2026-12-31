# One-sided Gaussian chance-constraint mean tightening

Given an assumed scalar Gaussian output Y with finite represented mean mu, variance v>0, closed upper limit b and supplied finite nonnegative standardized quantile k, the target probability Phi(k) corresponds to the deterministic inequality

    mu + k*sqrt(v) <= b.

NIST's [normal distribution standardization](https://www.itl.nist.gov/div898/handbook/pmc/section5/pmc51.htm) explains the scalar transformation; the Gaussian linear chance-constraint derivation also appears in [Boyd and Vandenberghe, Convex Optimization (2004), p. 158](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf#page=172). When v=0 the scalar output is deterministic and is within the closed bound iff mu<=b. When k=0 (nondegenerate distribution), the requested confidence is one half. Only k>=0 is supported.

This is a numerical scalar building block for a chance-constrained specification: it accepts the already supplied moments and quantile; it neither computes a normal quantile or probability nor estimates a Gaussian model. The user must choose k conservatively if it originates from an approximate numerical confidence conversion. In particular, if the supplied moments and model are themselves approximate, the represented inequality does not establish a bound for the underlying real system. There is no multi-stage/joint risk allocation, covariance propagation, optimization, or claim of physical safety or reliability.

## Exact margin test

For nonnegative k and v, first require mu<=b. Squaring both nonnegative sides then gives the equivalent criterion

    b*b - 2*b*mu + mu*mu - k*k*v >= 0.

The function gaussian_upper_chance_feasible(mu,b,v,k) compares the exact signed sum of these represented original terms. A signed exact superaccumulator avoids forming a rounded or overflowing difference, square, product or root. The nonnegative-difference sign test is essential: a mean above b cannot be made admissible by squaring. Zero variance or zero quantile is handled explicitly. The exact sign applies to the supplied represented finite values, not errors in their prior estimation.

## Largest finite represented mean

The function gaussian_upper_chance_mean_bound(b,v,k) returns the greatest finite binary64 mean satisfying the represented margin. For v,k>0 the feasible interval is monotone and strictly ends below b. If -DBL_MAX fails the exact test, no finite represented mean satisfies it; this does not declare the real half-line empty. Otherwise a binary search orders all finite binary64 values, treating +0 and -0 as one numeric value. At most 64 finite-lattice midpoints are examined; the result and immediate larger finite neighbor are independently compared. At the final finite lattice boundary the neighbor necessarily violates the original condition. The result marks an exact equality when the real bound itself is representable. Zero variance or quantile returns b directly (canonical +0 for either signed zero).

For an illustrative normalized process, b=80, v=4 and a prescribed k=2 imply the exact maximum mean 76. The next finite binary64 value above 76 violates the inequality. A more demanding underflow example is b=0, v=eta and k=eta, where eta=2^-1074 is the smallest positive binary64 value. The positive exact margin sqrt(eta)*eta is smaller than eta; the exact real bound is strictly negative. The greatest represented admissible mean is therefore -eta, not zero. At an extreme range, b=MAX, v=4, k=MAX gives -MAX exactly, despite the individually overflowing margin 2*MAX.

Ordinary nontrapping nearest-even IEC 559 binary64 with gradual underflow and strict compiler arithmetic are required. The implementation refuses detected unsupported modes; successful probe flags are restored but actual calculations may raise flags. No general arithmetic-mode detection claim. All exact comparison factors have at most three represented operands. A maximum of 64 midpoint comparisons and 67 total comparisons bounds the search; functions are stateless and allocate no dynamic memory on successful execution. These are source properties, not timing measurements. No deployment or application-safety guarantee follows.
