# Sampled contractive nonlinear tube MPC

`TubeNonlinearMpc` plans inside tightened state and input boxes for a sampled nonlinear model. Let (z) be the nominal center, (v) the planned input, (x) the measured state, and (K) the ancillary gain. The applied input is (v-K(x-z)). The supplied certificate must cover the relevant times, parameters, and state and input pairs with

\[
\|g(t,x,v-K(x-z),p)-g(t,z,v,p)\|_\infty\le\rho\|x-z\|_\infty,
\qquad 0\le\rho<1.
\]

With additive disturbance bounded by (\bar w) in the infinity norm, a tube with radius at least (\bar w/(1-\rho)) is invariant under the sampled error recurrence. The state bounds are tightened by that radius, and input row (i) is tightened by the radius times the absolute row sum of (K). For a model of the form (Ax+Bu+h(x)), `affine_input_contraction_bound` combines the matrix norm of (A-BK) with the supplied infinity-norm Lipschitz bound for (h) over the relevant domain. The model and domain must satisfy the certificate assumptions. [Köhler and coauthors, computationally efficient robust nonlinear MPC](https://arxiv.org/abs/1910.12081)

The prepared controller checks the inferred disturbance, verifies its nominal rollout using the plant transition, and checks the applied input and sampled boxes before committing the next nominal center and warm start. The result exposes the verified rollout separately from the optimizer's candidate. These checks cover sampled times for the modeled additive disturbance. Continue from the same time after a failed call, or reset when the plant has advanced. Recursive feasibility requires an additional argument for the particular terminal ingredients and initial feasible set.
