# Linear state-space interconnections

The interconnection functions preserve the component state coordinates. A composed state is ordered as the first component's state followed by the second component's state. All model matrices are validated before connection, and incompatible signal dimensions throw `std::invalid_argument`.

## Cascade

`cascade(first, second)` connects the first output directly to the second input. If the component equations are

\[
\dot x_1=A_1x_1+B_1u,\quad y_1=C_1x_1+D_1u,
\qquad
\dot x_2=A_2x_2+B_2y_1,\quad y=C_2x_2+D_2y_1,
\]

the result has

\[
A=\begin{bmatrix}A_1&0\\B_2C_1&A_2\end{bmatrix},\quad
B=\begin{bmatrix}B_1\\B_2D_1\end{bmatrix},\quad
C=\begin{bmatrix}D_2C_1&C_2\end{bmatrix},\quad D=D_2D_1.
\]

This is the state-space realization of the product $G_2G_1$. The discrete form uses the same matrix construction and requires equal sample times. Ordinary block products use the Eigen matrix multiplication path. A range/cancellation check recomputes only suspect multi-term coefficients from their original signed binary products before rounding. This retains a representable aggregate after opposite overflowing products, collectively representable subnormal terms, and severe finite cancellation. When both sufficiently wide operands have at most two exactly nonzero coefficients per row, the implementation enumerates their at most four actual multiplication paths per output row instead of multiplying dense structural zeros. The same signed-product recovery applies to overlapping paths, and no small nonzero coefficient is dropped. Exactly zero or single-support products keep their ordinary evaluation; a genuinely out-of-range final coefficient still raises the same invalid-model error. These are targeted numerical recovery checks, not a proof of correctly rounded dense products in every case.

## Parallel sum

`parallel_sum(first, second)` applies the same input to both models and adds their outputs. The input and output dimensions must match. The composed state matrix is block diagonal, the input matrix stacks the component input matrices, the output matrix concatenates their output matrices, and $D=D_1+D_2$. The realization represents $G_1+G_2$.

## Negative unity feedback

`negative_feedback(plant, controller)` implements

\[
u=r-v,\qquad v=C_cx_c+D_cy,\qquad y=C_px_p+D_pu.
\]

The plant maps $m$ inputs to $p$ outputs; the controller maps those $p$ outputs to $m$ control inputs. The external reference $r$ therefore has dimension $m$, and the closed-loop output has dimension $p$. Either signal dimension may be zero when the model matrices have the corresponding valid shapes. This convention gives the transfer relation $G_{cl}=P(I+KP)^{-1}$.

With nonzero direct feedthrough, the instantaneous input satisfies

\[
(I+D_cD_p)u=r-C_cx_c-D_cC_px_p.
\]

For multiple ports, the implementation factors $I+D_cD_p$ once and solves for the reference and state terms together; it does not explicitly form the inverse. For one input and one output, compute the scalar denominator with a fused multiply-add to preserve a nonzero difference even near $D_cD_p=-1$. The scalar state/input/output coefficients are assembled directly from the two closed signal equations in mantissa/exponent form. An intermediate gain or signal coefficient may be outside the binary64 range while the final state coupling remains representable. This does not certify robustness of an almost singular physical connection. When either feedthrough matrix is identically zero (including empty signal dimensions), the algebraic loop is the identity and no factorization is needed. The controller terms are evaluated from the already closed plant output blocks, avoiding an intermediate product that can overflow before the loop gain reduces its magnitude. A singular or numerically rank-deficient nonempty loop matrix throws `std::runtime_error`. Discrete-time feedback requires the plant and controller to have equal sample times within floating-point roundoff.

When both feedthrough matrices are square and exactly diagonal, each instantaneous feedback channel is independent, even when the plant and controller state dynamics are densely coupled. For ordinary-range signal gains and input/output coefficients, compute each `delta_i = fma(Dp_ii,Dc_ii,1)` independently and directly assemble the closed blocks, without a dense algebraic-loop factorization or cancellation-prone reconstruction of the plant output. A zero denominator still throws. Nonsingular independent channels are not rejected solely because their gain scales differ. The optimized path requires all nonzero direct gains, denominators and B/C entries to lie in `[2^-128,2^128]` in magnitude; otherwise the established general multi-port path remains. No nonzero off-diagonal coupling is discarded, and the general rank rejection policy is unchanged for coupled or rectangular systems. Acceptance is not a robustness certificate for an almost singular physical loop.

## References and checks

The conventions follow the series, parallel, and negative-feedback definitions in MathWorks Control System Toolbox documentation: [series](https://www.mathworks.com/help/control/ref/inputoutputmodel.series.html), [parallel](https://www.mathworks.com/help/control/ref/inputoutputmodel.parallel.html), and [feedback](https://www.mathworks.com/help/control/ref/inputoutputmodel.feedback.html). The feedback reference identifies nonsingularity of $I+D_1D_2$ as the negative-feedback condition. The tests independently check composed matrices for direct-feedthrough examples and compare the continuous and discrete closed-loop frequency responses with $P(I+KP)^{-1}$, including a rectangular MIMO case.
