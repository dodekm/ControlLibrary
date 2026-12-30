# Process-noise and quadratic-cost discretization

## Process-noise covariance

The continuous stochastic model is interpreted as `dx=A x dt + dw` with constant, input-independent white-noise spectral density `S`, so `E[dw dw^T]=S dt`. Over a positive sample interval `T`, the sampled state noise covariance is

`Qd = integral_0^T exp(A t) S exp(A^T t) dt`.

`discretize_process_noise_covariance` computes it with the Van Loan block exponential

`exp(T * [A, S; 0, -A^T]) = [Phi, E12; 0, E22]`,

with the covariance given by the symmetric part of `E12 Phi^T`. Supply the spectral density in state coordinates. For noise entering through a known matrix, use the spectral density transformed into those coordinates.

## Held-input running cost

For `xdot=A x+B u` with `u` constant through the interval, the continuous running cost is `x^T Q x + 2 x^T N u + u^T R u`. Set `z=[x;u]`, `F=[A B;0 0]`, and `W=[Q N;N^T R]`, so `zdot=Fz`. The equivalent sampled running cost is

`z(0)^T Wd z(0)`, where `Wd=integral_0^T exp(F^T t) W exp(F t) dt`.

One Van Loan exponential `exp(T * [-F^T, W; 0, F])` yields this integral from its upper-right block after left multiplication by `exp(F^T T)`. The returned `DiscreteQuadraticCost` partitions `Wd` into `Qd, Nd, Rd`. In particular `Nd` contains terms caused by `B` even when the continuous cross-cost `N` is zero. No matrix inverse is used, and singular `A` is supported.

Both functions require finite positive sample time and finite matrices with exact declared dimensions. The process spectral density and the assembled block running cost must be symmetric and positive semidefinite. Validation applies a diagonal congruence to put each positive diagonal entry at one, then checks symmetry and eigenvalues with tolerance `1e-10`. A zero diagonal entry requires a zero row and column. The general Van Loan path uses the largest absolute entry of each independent component as its weight scale. An exact zero weight produces an exact zero integral.

For exactly diagonal dynamics (including the held-input cost when A is diagonal and B is zero), the integral separates into independent scalar terms. With r = F(i,i) + F(j,j), the symmetric entry is W(i,j) times expm1(r T) / r; at r = 0 its factor is T. Compute the factors in each entry's original units and separate powers of two to avoid losing small entries or overflowing products. If W is also diagonal, finite nonnegative variances establish PSD directly. Together these exact structure checks and dense output require quadratic work and storage, rather than a cubic matrix exponential. A dense W still requires the usual PSD validation. Nonzero couplings, however small, retain the general algorithm.

For general dynamics, first partition the problem into exactly independent components, using the structural nonzeros of both F and W (in either direction). A common permutation then makes both matrices block diagonal. Each component has its own integration scale and timestep subdivisions; their results are assembled in the original coordinates. This avoids rounding away slow modes or small weights merely because another *independent* component has a much faster time constant or different physical units. A nonzero coupling or noise/cost correlation of any magnitude joins the corresponding components; the method does not drop small entries. Dense connected problems retain the original algorithm, except for the following independent decomposition of the weight.

When a coupled component has a diagonal nonnegative weight spanning more than 512 binary exponents, exploiting linearity of the integral permits additive weight bands. Each band has only the original diagonal entries within its range and remains positive semidefinite; the connected dynamics are unchanged in every integral. Integrate each band with its own weight scale, then sum the represented physical coefficients with an exact signed binary accumulator. This preserves a small variance or cross moment that global normalization by a different weight could erase, including held-input costs and their joint ZOH transition. The transition is requested only once. Correlated weights are not split, because separating their entries could invalidate positive semidefiniteness.

Within each component the implementation applies the block exponential on a short dyadic subinterval. Each doubling combines the previous integral with its propagated copy. For covariance this gives `Q(2h)=Q(h)+Phi Q(h) Phi^T`. For cost it gives `W(2h)=W(h)+Phi^T W(h) Phi`. Working with averages prevents growth proportional to the time interval before restoring physical units. The short interval keeps the artificial unstable block bounded, avoiding the cancellation caused by using a single long exponential for stiff stable systems.

The construction is exact in real arithmetic. Errors in double precision depend on the conditioning of the model, the exponential, and the propagated integrals. In a coupled problem with a correlated weight, an extreme ratio of entries can still underflow in global normalization. The diagonal-band recovery also retains the numerical limitations of each constituent exponential integral and the rounding of its physical outputs. Rescale state and input units where necessary. Nonfinite intermediate or final results on the general path, or a nonfinite final integral in the scalar path, raise `std::overflow_error`. Strongly unstable or nonnormal dynamics can exceed the representable range.

## Source and verification

The construction follows C. F. Van Loan, “Computing Integrals Involving the Matrix Exponential,” *IEEE Transactions on Automatic Control*, 23(3), 395–404, 1978, doi:10.1109/TAC.1978.1101743. The paper defines the covariance-like integral in Eq. (1.2), the cost cross integral in Eq. (1.3), and the input cost integral in Eq. (1.4); Theorem 1 and Eqs. (2.1)–(2.4) derive them from block-triangular exponentials. The process-noise computation uses the dual/transposed form of Eq. (2.2). The held-input cost uses the same integral identity on the augmented dynamics `F`, which packages all three cost blocks into one matrix integral. The [original paper](https://www.olemartin.no/artikler/vanloan.pdf) contains the derivation.

`tests/test_discretization.cpp` checks scalar integrator moments analytically (`Qd_noise=S T`, `Qd_cost=Q T`, `Nd_cost=N T+Q T^2/2`, `Rd_cost=R T+N T^2+Q T^3/3`), the stable scalar reference `A=-2, B=3, T=0.25, S=2, Q=4, N=1, R=3`, stable diagonal process-noise integrals in closed form, and a non-diagonal two-state system against independent composite-Simpson integration. The stiff eigenbasis reference checks rates −1 and −99 in rotated coordinates. Tests also cover small variance scales, dimensions, symmetry, PSD and time validation and use runtime checks that remain active with `NDEBUG`.
