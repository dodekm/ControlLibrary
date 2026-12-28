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

This is the state-space realization of the product $G_2G_1$. The discrete form uses the same matrix construction and requires equal sample times.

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

The implementation factors $I+D_cD_p$ once and solves for the reference and state terms together; it does not explicitly form the inverse. When either feedthrough matrix is identically zero (including empty signal dimensions), the algebraic loop is the identity and no factorization is needed. The controller terms are evaluated from the already closed plant output blocks, avoiding an intermediate product that can overflow before the loop gain reduces its magnitude. A singular or numerically rank-deficient nonempty loop matrix throws `std::runtime_error`. Discrete-time feedback requires the plant and controller to have equal sample times within floating-point roundoff.

## References and checks

The conventions follow the series, parallel, and negative-feedback definitions in MathWorks Control System Toolbox documentation: [series](https://www.mathworks.com/help/control/ref/inputoutputmodel.series.html), [parallel](https://www.mathworks.com/help/control/ref/inputoutputmodel.parallel.html), and [feedback](https://www.mathworks.com/help/control/ref/inputoutputmodel.feedback.html). The feedback reference identifies nonsingularity of $I+D_1D_2$ as the negative-feedback condition. The tests independently check composed matrices for direct-feedthrough examples and compare the continuous and discrete closed-loop frequency responses with $P(I+KP)^{-1}$, including a rectangular MIMO case.
