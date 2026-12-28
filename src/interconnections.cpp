#include <control_library/interconnections.hpp>

#include <Eigen/LU>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

namespace control_library {
namespace {

void validate_pair(const ContinuousStateSpace& first, const ContinuousStateSpace& second) {
    validate(first);
    validate(second);
}

void validate_pair(const DiscreteStateSpace& first, const DiscreteStateSpace& second) {
    validate(first);
    validate(second);
    const double scale = std::max(first.sample_time, second.sample_time);
    const double tolerance = 64.0 * std::numeric_limits<double>::epsilon() * scale;
    if (std::abs(first.sample_time - second.sample_time) > tolerance)
        throw std::invalid_argument("discrete interconnection requires equal sample times");
}

ContinuousStateSpace result_like(const ContinuousStateSpace&) {
    return {};
}

DiscreteStateSpace result_like(const DiscreteStateSpace& first) {
    DiscreteStateSpace result;
    result.sample_time = first.sample_time;
    return result;
}

template <class Derived>
void require_finite(const Eigen::MatrixBase<Derived>& block, const char* message) {
    if (!block.allFinite())
        throw std::invalid_argument(message);
}

template <class System> System cascade_impl(const System& first, const System& second) {
    validate_pair(first, second);
    if (first.C.rows() != second.B.cols())
        throw std::invalid_argument(
            "cascade requires first output dimension to match second input dimension");
    const Eigen::Index n1 = first.A.rows(), n2 = second.A.rows();
    System result = result_like(first);
    result.A.resize(n1 + n2, n1 + n2);
    result.A.topLeftCorner(n1, n1) = first.A;
    result.A.topRightCorner(n1, n2).setZero();
    result.A.bottomLeftCorner(n2, n1).noalias() = second.B * first.C;
    result.A.bottomRightCorner(n2, n2) = second.A;
    result.B.resize(n1 + n2, first.B.cols());
    result.B.topRows(n1) = first.B;
    result.B.bottomRows(n2).noalias() = second.B * first.D;
    result.C.resize(second.C.rows(), n1 + n2);
    result.C.leftCols(n1).noalias() = second.D * first.C;
    result.C.rightCols(n2) = second.C;
    result.D.noalias() = second.D * first.D;

    // The assembled dimensions follow from validate_pair and the port check.
    // Only the computed blocks can introduce nonfinite coefficients.
    require_finite(result.A.bottomLeftCorner(n2, n1), "A contains non-finite values");
    require_finite(result.B.bottomRows(n2), "B contains non-finite values");
    require_finite(result.C.leftCols(n1), "C contains non-finite values");
    require_finite(result.D, "D contains non-finite values");
    return result;
}

template <class System> System parallel_impl(const System& first, const System& second) {
    validate_pair(first, second);
    if (first.B.cols() != second.B.cols() || first.C.rows() != second.C.rows())
        throw std::invalid_argument("parallel sum requires matching input and output dimensions");
    const Eigen::Index n1 = first.A.rows(), n2 = second.A.rows();
    System result = result_like(first);
    result.A.resize(n1 + n2, n1 + n2);
    result.A.topLeftCorner(n1, n1) = first.A;
    result.A.topRightCorner(n1, n2).setZero();
    result.A.bottomLeftCorner(n2, n1).setZero();
    result.A.bottomRightCorner(n2, n2) = second.A;
    result.B.resize(n1 + n2, first.B.cols());
    result.B.topRows(n1) = first.B;
    result.B.bottomRows(n2) = second.B;
    result.C.resize(first.C.rows(), n1 + n2);
    result.C.leftCols(n1) = first.C;
    result.C.rightCols(n2) = second.C;
    result.D = first.D + second.D;
    require_finite(result.D, "D contains non-finite values");
    return result;
}

// Measure Y + Dp*(Dc*Y) = Cp one column at a time in the original coordinates.
// The denominator includes absolute terms from both dot products and an
// absolute allowance for underflow propagated through Dp.
std::optional<double> output_residual_in_roundoff(
    const Matrix& Dp, const Matrix& Dc, const Matrix& abs_Dp, const Matrix& abs_Dc,
    const Vector& underflow, double roundoff, Eigen::Ref<const Vector> source,
    Eigen::Ref<const Vector> output) {
    const Vector inner = Dc * output;
    const Vector inner_scale = abs_Dc * output.cwiseAbs();
    if (!inner.allFinite() || !inner_scale.allFinite())
        return std::nullopt;
    const Vector loop_term = Dp * inner;
    const Vector loop_scale = abs_Dp * inner_scale;
    if (!loop_term.allFinite() || !loop_scale.allFinite())
        return std::nullopt;

    double worst = 0.0;
    for (Eigen::Index row = 0; row < source.size(); ++row) {
        const double scale = std::max({std::abs(source(row)), std::abs(output(row)),
                                       loop_scale(row), std::abs(loop_term(row))});
        if (scale == 0.0)
            continue;
        const double rhs = source(row) / scale;
        const double value = output(row) / scale;
        const double term = loop_term(row) / scale;
        const double allowance = roundoff * (std::abs(rhs) + std::abs(value) +
                                              std::max(std::abs(term), loop_scale(row) / scale)) +
                                 underflow(row) / scale;
        if (!(allowance > 0.0) || !std::isfinite(allowance))
            return std::nullopt;
        const double ratio = std::abs((rhs - term) - value) / allowance;
        if (!std::isfinite(ratio))
            return std::nullopt;
        worst = std::max(worst, ratio);
    }
    return worst;
}

void refine_attenuated_output(const Matrix& Dp, const Matrix& Dc, const Matrix& Cp, const Matrix& Bc,
                              Eigen::Ref<Matrix> output, Eigen::Ref<Matrix> state_coupling) {
    const double epsilon = std::numeric_limits<double>::epsilon();
    const double cancellation = std::sqrt(epsilon);
    const double roundoff = 8.0 * epsilon * static_cast<double>(Dp.cols() + Dc.cols() + 6);
    Matrix abs_Dp, abs_Dc;
    Vector underflow, row_scale;
    Eigen::FullPivLU<Matrix> factor;
    for (Eigen::Index col = 0; col < output.cols(); ++col) {
        const auto source = Cp.col(col);
        const auto previous = output.col(col);
        if (!((source.array() != 0.0) &&
              (previous.array().abs() <= cancellation * source.array().abs())).any())
            continue;

        if (underflow.size() == 0) {
            abs_Dp = Dp.cwiseAbs();
            abs_Dc = Dc.cwiseAbs();
            const double tiny = std::numeric_limits<double>::min();
            underflow = (tiny * static_cast<double>(abs_Dc.cols() + 2)) *
                            abs_Dp.rowwise().sum().array() +
                        tiny * static_cast<double>(abs_Dp.cols() + 4);
            if (!underflow.allFinite())
                return;
        }
        const auto old_error = output_residual_in_roundoff(
            Dp, Dc, abs_Dp, abs_Dc, underflow, roundoff, source, previous);
        if (!old_error || *old_error <= 8.0)
            continue;

        if (row_scale.size() == 0) {
            Matrix output_loop = Dp * Dc;
            output_loop.diagonal().array() += 1.0;
            if (!output_loop.allFinite())
                return;
            row_scale = output_loop.cwiseAbs().rowwise().maxCoeff();
            if ((row_scale.array() == 0.0).any())
                return;
            for (Eigen::Index row = 0; row < output_loop.rows(); ++row)
                output_loop.row(row).array() /= row_scale(row);
            factor.compute(output_loop);
            if (!factor.matrixLU().allFinite() || !factor.isInvertible())
                return;
            const double rcond = factor.rcond();
            if (!std::isfinite(rcond) || rcond < cancellation)
                return;
            // Screen for cancellation in the formation of the row-scaled loop.
            const Vector row_mass = abs_Dp * abs_Dc.rowwise().sum();
            const Vector estimated_error = (roundoff * (1.0 + row_mass.array()) /
                                            row_scale.array()).matrix();
            if (!estimated_error.allFinite() || estimated_error.maxCoeff() > cancellation * rcond)
                return;
        }

        const Vector scaled_source = source.cwiseQuotient(row_scale);
        if (!scaled_source.allFinite())
            continue;
        Vector candidate = factor.solve(scaled_source);
        if (!candidate.allFinite())
            continue;
        const auto new_error = output_residual_in_roundoff(
            Dp, Dc, abs_Dp, abs_Dc, underflow, roundoff, source, candidate);
        if (!new_error || *new_error > 1.0)
            continue;
        // Keep the explicit identity term in the residual, even if it
        // rounded away when forming a much larger diagonal of the loop.
        const Vector residual = (source - Dp * (Dc * candidate)) - candidate;
        const Vector scaled_residual = residual.cwiseQuotient(row_scale);
        if (scaled_residual.allFinite()) {
            const Vector corrected = candidate + factor.solve(scaled_residual);
            if (corrected.allFinite()) {
                const auto corrected_error = output_residual_in_roundoff(
                    Dp, Dc, abs_Dp, abs_Dc, underflow, roundoff, source, corrected);
                if (corrected_error && *corrected_error <= 1.0)
                    candidate = corrected;
            }
        }
        const Vector candidate_coupling = Bc * candidate;
        if (candidate_coupling.allFinite()) {
            output.col(col) = candidate;
            state_coupling.col(col) = candidate_coupling;
        }
    }
}

template <class System> System feedback_impl(const System& plant, const System& controller) {
    validate_pair(plant, controller);
    const Eigen::Index np = plant.A.rows(), nc = controller.A.rows();
    const Eigen::Index m = plant.B.cols(), p = plant.C.rows();
    if (m != controller.C.rows() || p != controller.B.cols())
        throw std::invalid_argument("negative feedback dimensions are incompatible: controller "
                                    "must map plant outputs to plant inputs");

    System result = result_like(plant);
    result.A.resize(np + nc, np + nc);
    result.B.resize(np + nc, m);
    result.C.resize(p, np + nc);
    result.A.topLeftCorner(np, np) = plant.A;
    result.A.bottomRightCorner(nc, nc) = controller.A;
    result.C.leftCols(np) = plant.C;

    const bool plant_feedthrough = m > 0 && p > 0 && !plant.D.isZero(0);
    const bool controller_feedthrough = m > 0 && p > 0 && !controller.D.isZero(0);
    Matrix alternate_feedthrough;
    if (plant_feedthrough && controller_feedthrough) {
        Matrix loop = controller.D * plant.D;
        loop.diagonal().array() += 1.0;
        if (!loop.allFinite())
            throw std::runtime_error(
                "negative feedback direct-feedthrough loop contains non-finite values");
        Eigen::FullPivLU<Matrix> factor(loop);
        factor.setThreshold(64.0 * std::numeric_limits<double>::epsilon() * static_cast<double>(m));
        if (!factor.isInvertible())
            throw std::runtime_error("negative feedback direct-feedthrough loop is singular or "
                                     "numerically rank deficient");

        const bool scalar_loop = m == 1 && p == 1;
        Matrix solved;
        if (scalar_loop) {
            const double denominator = loop(0, 0);
            const double feedthrough = controller.D(0, 0);
            const double magnitude = std::abs(denominator);
            solved.resize(1, 1 + np + nc);
            solved(0, 0) = 1.0 / denominator;
            // Either ordering can overflow before the final term is formed.
            if (magnitude >= 1.0 ||
                std::abs(feedthrough) < std::numeric_limits<double>::max() * magnitude)
                solved.middleCols(1, np) = (-feedthrough / denominator) * plant.C;
            else
                solved.middleCols(1, np) = (-feedthrough * plant.C.array() / denominator).matrix();
            solved.rightCols(nc) = (-controller.C.array() / denominator).matrix();
        } else {
            Matrix rhs(m, m + np + nc);
            rhs.leftCols(m).setIdentity();
            rhs.middleCols(m, np).noalias() = -controller.D * plant.C;
            rhs.rightCols(nc) = -controller.C;
            solved = factor.solve(rhs);
        }
        if (!solved.allFinite())
            throw std::runtime_error(
                "negative feedback algebraic-loop solve produced non-finite values");

        result.A.topLeftCorner(np, np).noalias() += plant.B * solved.middleCols(m, np);
        result.A.topRightCorner(np, nc).noalias() = plant.B * solved.rightCols(nc);
        result.B.topRows(np).noalias() = plant.B * solved.leftCols(m);
        if (scalar_loop) {
            // Solve for the plant output directly to preserve a small closed-loop gain.
            result.C.leftCols(np) = (plant.C.array() / loop(0, 0)).matrix();
        } else {
            result.C.leftCols(np).noalias() += plant.D * solved.middleCols(m, np);
        }
        result.C.rightCols(nc).noalias() = plant.D * solved.rightCols(nc);
        result.D.noalias() = plant.D * solved.leftCols(m);
        if (!scalar_loop && m == p && controller.D.isDiagonal(0.0) &&
            (controller.D.diagonal().array() != 0.0).all() &&
            solved.leftCols(m).cwiseAbs().maxCoeff() <
                std::sqrt(std::numeric_limits<double>::epsilon())) {
            // Dc*Dclosed = I - inverse(I + Dc*Dp). The off-diagonal
            // entries then need no cancellation-prone matrix product.
            alternate_feedthrough = -solved.leftCols(m);
            alternate_feedthrough.diagonal().array() += 1.0;
            for (Eigen::Index row = 0; row < m; ++row)
                alternate_feedthrough.row(row).array() /= controller.D(row, row);
        }
    } else {
        // If either block is strictly proper, u=r-Cc*xc-Dc*Cp*xp.
        // Do not construct or factor an m-by-m identity in this common case.
        if (controller_feedthrough) {
            const Matrix input_from_state = controller.D * plant.C;
            result.A.topLeftCorner(np, np).noalias() -= plant.B * input_from_state;
        }
        result.A.topRightCorner(np, nc).noalias() = -plant.B * controller.C;
        result.B.topRows(np) = plant.B;
        if (plant_feedthrough)
            result.C.rightCols(nc).noalias() = -plant.D * controller.C;
        else
            result.C.rightCols(nc).setZero();
        result.D = plant.D;
    }

    // Use the already closed plant output blocks. This avoids repeating its
    // products and avoids overflowing Bc*Dp before a small loop gain is applied.
    result.A.bottomLeftCorner(nc, np).noalias() = controller.B * result.C.leftCols(np);
    if (plant_feedthrough) {
        result.A.bottomRightCorner(nc, nc).noalias() += controller.B * result.C.rightCols(nc);
        result.B.bottomRows(nc).noalias() = controller.B * result.D;
    } else {
        result.B.bottomRows(nc).setZero();
    }
    validate(result);
    if (alternate_feedthrough.size() != 0 && alternate_feedthrough.allFinite()) {
        const Matrix candidate_coupling = controller.B * alternate_feedthrough;
        if (candidate_coupling.allFinite()) {
            result.D.swap(alternate_feedthrough);
            result.B.bottomRows(nc) = candidate_coupling;
        }
    }
    if (plant_feedthrough && controller_feedthrough && (m != 1 || p != 1))
        refine_attenuated_output(plant.D, controller.D, plant.C, controller.B, result.C.leftCols(np),
                                 result.A.bottomLeftCorner(nc, np));
    return result;
}

} // namespace

ContinuousStateSpace cascade(const ContinuousStateSpace& first,
                             const ContinuousStateSpace& second) {
    return cascade_impl(first, second);
}

DiscreteStateSpace cascade(const DiscreteStateSpace& first, const DiscreteStateSpace& second) {
    return cascade_impl(first, second);
}

ContinuousStateSpace parallel_sum(const ContinuousStateSpace& first,
                                  const ContinuousStateSpace& second) {
    return parallel_impl(first, second);
}

DiscreteStateSpace parallel_sum(const DiscreteStateSpace& first, const DiscreteStateSpace& second) {
    return parallel_impl(first, second);
}

ContinuousStateSpace negative_feedback(const ContinuousStateSpace& plant,
                                       const ContinuousStateSpace& controller) {
    return feedback_impl(plant, controller);
}

DiscreteStateSpace negative_feedback(const DiscreteStateSpace& plant,
                                     const DiscreteStateSpace& controller) {
    return feedback_impl(plant, controller);
}

} // namespace control_library
