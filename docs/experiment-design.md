# Local parameter information

For stacked output sensitivities `J` and Gaussian observation errors with covariance `R`, the local Fisher information is `F = JᵀR⁻¹J`. The routine whitens with a Cholesky solve, applies positive parameter scales to columns, and uses an SVD of the whitened sensitivities to report numerical rank and weak right singular directions. With `parameter_scales = s`, the analyzed sensitivities are `J diag(s)`; directions are expressed in those scaled coordinates. The default covariance is identity. A supplied covariance must be symmetric positive definite.
 The rounded square-root correlation normalization alone cannot establish strict positive definiteness when a Cholesky pivot is near numerical resolution. In that case the covariance is checked again by a reversible power-of-two congruence in original represented units. For two or three observations, exact signed-product leading principal determinants distinguish singular or indefinite covariance from a strictly positive small pivot, and expanded conditional sensitivity numerators with exponent-separated determinant square roots preserve the small SPD whitening direction. Larger covariances with unresolved pivots are rejected as numerically unresolved rather than labeled mathematically singular or used to produce spurious information. Well-resolved correlated whitening retains its ordinary path. Exactly diagonal covariance uses one row-scaling pass instead of dense Cholesky; every nonzero off-diagonal entry still uses the correlated-noise path in normalized units.

The SVD rank threshold defaults to machine epsilon times `max(rows, columns)` times the largest singular value. A positive `relative_rank_tolerance` replaces that relative factor. The log determinant is reported only at full column rank and is negative infinity otherwise; this avoids presenting a pseudo-determinant as D-optimality. Invalid dimensions, nonfinite data, nonpositive scales, and non-SPD covariance throw `std::invalid_argument`.

The local Fisher information formulation is standard in nonlinear parameter estimation and experimental design; see Brun, Reichert, and Künsch, “Practical identifiability analysis of large environmental simulation models,” *Water Resources Research* 37(4), 2001, doi:10.1029/2000WR900350; and Walter and Pronzato, *Identification of Parametric Models from Experimental Data*, Springer, 1997.

## Use

```cpp
ParameterInformationOptions options;
options.observation_covariance = noise_covariance;
options.parameter_scales = characteristic_parameter_changes;
auto info = analyze_parameter_information(stacked_output_jacobian, options);
```

Inspect `rank`, `singular_values`, and `weak_directions` before using `log_determinant` to compare locally identifiable designs.

For input-only lagged record analysis, see [finite-window persistent excitation](persistent-excitation.md). It tests the RMS singular spectrum and weakest lag direction in complete input windows. A finite input excitation result complements, but does not replace, model-specific Fisher information or identifiability analysis.

For local coordinate/contrast estimability, known-noise uncertainty and conditional rank-size subset reconstruction, see [parameter estimability](parameter-estimability.md). The selected subset and individually estimable physical functionals are distinct diagnostics; neither proves nonlinear or global identifiability.

For selecting a fixed count of distinct independent scalar measurements from a supplied local sensitivity table, see [greedy D-optimal measurement selection](d-optimal-measurements.md). It maximizes marginal regularized log-determinant gain with a positive-definite prior information root; the selected design is greedy and local, not a global optimum or identifiability proof.

For a continuous fractional budget among repeatable independent scalar measurement types, see [continuous D-optimal allocation](d-optimal-allocation.md). Regularized log determinant is concave in simplex weights and has an exact-arithmetic global gap; the method uses exact represented feasibility and a guarded numerical gap estimate, not a rigorous floating interval certificate or discrete subset claim.

For the distinct criterion of reducing a sum of regularized posterior parameter or contrast variances, see [greedy A-optimal measurement selection](a-optimal-measurements.md). Batched triangular solves compute nonnegative marginal weighted trace reductions without subtracting large displayed traces; transactional information checks and independent-axis score caching retain explicit scale and work diagnostics. This is a fixed local independent-noise greedy design, not a global subset optimum or general submodularity claim.
