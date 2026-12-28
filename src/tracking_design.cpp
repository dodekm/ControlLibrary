#include <control_library/tracking_design.hpp>

#include "discretization_internal.hpp"
#include "positive_semidefinite.hpp"
#include <Eigen/Cholesky>
#include <limits>
#include <stdexcept>
#include <utility>

namespace control_library {

SampledLqrDesign design_sampled_lqr(const ContinuousStateSpace& model,
                                   const ContinuousQuadraticCost& cost,
                                   double sample_time, const RiccatiOptions& options) {
    auto sampled = detail::discretize_zoh_and_cost(model, cost, sample_time);
    auto controller = dlqr(sampled.model, sampled.cost.Q, sampled.cost.R, sampled.cost.N, options);
    return {std::move(sampled.model), std::move(sampled.cost), std::move(controller)};
}

DiscreteLqiDesign design_dlqi(const DiscreteStateSpace& model, const Matrix& Qx,
                              const Matrix& Qi, const Matrix& R,
                              const RiccatiOptions& options) {
    validate(model);
    const auto n = model.A.rows(), p = model.C.rows(), m = model.B.cols();
    if (p <= 0 || m <= 0 || n > std::numeric_limits<Eigen::Index>::max() - p ||
        Qx.rows() != n || Qx.cols() != n || Qi.rows() != p || Qi.cols() != p ||
        R.rows() != m || R.cols() != m)
        throw std::invalid_argument("LQI requires valid state, output and input weights");
    detail::validate_positive_semidefinite(Qx, "plant state weight");
    detail::validate_positive_semidefinite(Qi, "integral state weight");
    detail::validate_positive_semidefinite(R, "control weight");
    if (Eigen::LLT<Matrix>(R).info() != Eigen::Success)
        throw std::invalid_argument("LQI control weight must be positive definite");

    const double ts = model.sample_time;
    DiscreteStateSpace augmented{Matrix::Zero(n+p,n+p), Matrix(n+p,m),
                                 Matrix::Zero(p,n+p), model.D, ts};
    augmented.A.topLeftCorner(n,n) = model.A;
    augmented.A.bottomLeftCorner(p,n) = -ts * model.C;
    augmented.A.bottomRightCorner(p,p).setIdentity();
    augmented.B.topRows(n) = model.B;
    augmented.B.bottomRows(p) = -ts * model.D;
    augmented.C.leftCols(n) = model.C;
    Matrix reference = Matrix::Zero(n+p,p);
    reference.bottomRows(p).diagonal().setConstant(ts);
    Matrix Q = Matrix::Zero(n+p,n+p);
    Q.topLeftCorner(n,n) = Qx;
    Q.bottomRightCorner(p,p) = Qi;
    auto controller = dlqr(augmented, Q, R, Matrix(), options);
    return {std::move(augmented), std::move(reference), std::move(controller)};
}

} // namespace control_library
