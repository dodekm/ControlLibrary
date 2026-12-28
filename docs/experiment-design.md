# Local parameter information

For stacked output sensitivities `J` and Gaussian observation errors with covariance `R`, the local Fisher information is `F = JᵀR⁻¹J`. The routine whitens with a Cholesky solve, applies positive parameter scales to columns, and uses an SVD of the whitened sensitivities to report numerical rank and weak right singular directions. With `parameter_scales = s`, the analyzed sensitivities are `J diag(s)`; directions are expressed in those scaled coordinates. The default covariance is identity. A supplied covariance must be symmetric positive definite. Exactly diagonal covariance uses one row-scaling pass instead of dense Cholesky; every nonzero off-diagonal entry still uses the correlated-noise path in normalized units.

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
