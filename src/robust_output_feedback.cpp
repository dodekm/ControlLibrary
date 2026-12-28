#include <control_library/robust_output_feedback.hpp>

#include <Eigen/Eigenvalues>
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {

using Eigen::Index;

Matrix symmetric_part(const Matrix& a) {
    return 0.5 * a + 0.5 * a.transpose();
}

void validate_problem(const HInfinityOutputFeedbackPlant& p, double gamma,
                      const HInfinityOutputFeedbackOptions& options) {
    const Index n = p.A.rows();
    const Index m = p.B_control.cols();
    const Index w = p.B_disturbance.cols();
    const Index z = p.C_performance.rows();
    const Index y = p.C_measurement.rows();
    const auto shape = [](const Matrix& a, Index rows, Index cols) {
        return a.rows() == rows && a.cols() == cols && a.allFinite();
    };
    if (std::min({n, m, w, z, y}) <= 0 || !shape(p.A, n, n) ||
        !shape(p.B_control, n, m) || !shape(p.B_disturbance, n, w) ||
        !shape(p.C_performance, z, n) || !shape(p.C_measurement, y, n) ||
        !shape(p.D_control, z, m) || !shape(p.D_disturbance, z, w) ||
        !shape(p.D_measurement, y, w)) {
        throw std::invalid_argument("Invalid generalized plant matrices");
    }
    const auto positive = [](double value) { return std::isfinite(value) && value > 0.; };
    const auto& sdp = options.sdp;
    if (!positive(gamma) || !positive(options.decision_radius) ||
        !positive(options.certificate_tolerance) || options.certificate_tolerance >= 1. ||
        !positive(options.relative_gain_tolerance) || options.relative_gain_tolerance >= 1. ||
        options.max_search_iterations < 0 ||
        !positive(sdp.initial_barrier_parameter) || !positive(sdp.barrier_growth) ||
        sdp.barrier_growth <= 1. || !positive(sdp.duality_gap_tolerance) ||
        !positive(sdp.newton_decrement_tolerance) ||
        sdp.max_newton_iterations <= 0 || sdp.max_outer_iterations <= 0) {
        throw std::invalid_argument("Invalid H-infinity gain or synthesis settings");
    }
}

// Rows with no actuator feedthrough and columns with no measurement feedthrough
// give invariant submatrices of D11 + D12*Dk*D21 for every controller.
double direct_lower_bound(const HInfinityOutputFeedbackPlant& p) {
    Matrix rows = p.D_disturbance;
    Matrix cols = p.D_disturbance;
    for (Index i = 0; i < rows.rows(); ++i) {
        if ((p.D_control.row(i).array() != 0.).any()) {
            rows.row(i).setZero();
        }
    }
    for (Index i = 0; i < cols.cols(); ++i) {
        if ((p.D_measurement.col(i).array() != 0.).any()) {
            cols.col(i).setZero();
        }
    }
    return std::max(Eigen::JacobiSVD<Matrix>(rows).singularValues()(0),
                    Eigen::JacobiSVD<Matrix>(cols).singularValues()(0));
}

struct TransformedController {
    Matrix X, Y, A, B, C, D;
};

TransformedController unpack(const HInfinityOutputFeedbackPlant& p, const Vector& decision) {
    const Index n = p.A.rows();
    Matrix x(n, n), y(n, n);
    Index k = 0;
    for (Matrix* a : {&x, &y}) {
        for (Index j = 0; j < n; ++j) {
            for (Index i = j; i < n; ++i) {
                (*a)(i, j) = (*a)(j, i) = decision(k++);
            }
        }
    }
    const Index m = p.B_control.cols();
    const Index q = p.C_measurement.rows();
    const Eigen::Map<const Matrix> controller(decision.data() + k, n + m, n + q);
    return {std::move(x), std::move(y), controller.topLeftCorner(n, n),
            controller.topRightCorner(n, q), controller.bottomLeftCorner(m, n),
            controller.bottomRightCorner(m, q)};
}

Matrix coupling(const TransformedController& k, bool constant) {
    const Index n = k.X.rows();
    Matrix block = Matrix::Zero(2 * n, 2 * n);
    block.topLeftCorner(n, n) = k.X;
    block.bottomRightCorner(n, n) = k.Y;
    if (constant) {
        block.topRightCorner(n, n).setIdentity();
        block.bottomLeftCorner(n, n).setIdentity();
    }
    return block;
}

// Negative of the bounded-real LMI after congruence by diag(Pi1, I, I),
// with Pi1 = [X I; M' 0] and Pi2 = [I Y; 0 N'], and P*Pi1 = Pi2.
// Scherer, Gahinet, Chilali, IEEE TAC 42(7), 1997, Sec. IV-B/C, equations (34)-(40).
Matrix synthesis_slack(const HInfinityOutputFeedbackPlant& p, const TransformedController& k,
                       double gamma, bool constant) {
    const Index n = p.A.rows();
    const Index w = p.B_disturbance.cols();
    const Index z = p.C_performance.rows();
    const Index disturbance = 2 * n;
    const Index performance = disturbance + w;
    Matrix block = Matrix::Zero(performance + z, performance + z);
    if (constant) {
        block.block(0, n, n, n) = p.A.transpose();
        block.block(0, disturbance, n, w) = p.B_disturbance;
        block.block(n, performance, n, z) = p.C_performance.transpose();
        block.block(disturbance, performance, w, z) = p.D_disturbance.transpose();
        block.bottomRightCorner(w + z, w + z).diagonal().setConstant(-gamma);
    } else {
        const Matrix ax = p.A * k.X + p.B_control * k.C;
        const Matrix ya = k.Y * p.A + k.B * p.C_measurement;
        block.topLeftCorner(n, n) = ax + ax.transpose();
        block.block(n, n, n, n) = ya + ya.transpose();
        block.block(0, n, n, n) = k.A.transpose() + p.B_control * k.D * p.C_measurement;
        block.block(0, disturbance, n, w) = p.B_control * k.D * p.D_measurement;
        block.block(n, disturbance, n, w) = k.Y * p.B_disturbance + k.B * p.D_measurement;
        block.block(0, performance, n, z) =
            (p.C_performance * k.X + p.D_control * k.C).transpose();
        block.block(n, performance, n, z) = (p.D_control * k.D * p.C_measurement).transpose();
        block.block(disturbance, performance, w, z) =
            (p.D_control * k.D * p.D_measurement).transpose();
    }
    return -Matrix(block.selfadjointView<Eigen::Upper>());
}

double scaled_minimum_eigenvalue(const Matrix& a) {
    if (!a.allFinite() || (a.diagonal().array() <= 0.).any()) {
        return -std::numeric_limits<double>::infinity();
    }
    // Equilibrate by the diagonal to make the check insensitive to the units
    // of the stacked state, disturbance and performance channels.
    const Vector scale = a.diagonal().array().sqrt();
    Matrix equilibrated = a.array().colwise() / scale.array();
    equilibrated.array().rowwise() /= scale.transpose().array();
    if (!equilibrated.allFinite()) {
        return -std::numeric_limits<double>::infinity();
    }
    Eigen::SelfAdjointEigenSolver<Matrix> eig(symmetric_part(equilibrated),
                                             Eigen::EigenvaluesOnly);
    return eig.info() == Eigen::Success ? eig.eigenvalues()(0)
                                        : -std::numeric_limits<double>::infinity();
}

ContinuousStateSpace close_loop(const HInfinityOutputFeedbackPlant& p,
                                const ContinuousStateSpace& k) {
    const Index n = p.A.rows();
    const Index w = p.B_disturbance.cols();
    const Index z = p.C_performance.rows();
    ContinuousStateSpace loop{Matrix(2 * n, 2 * n), Matrix(2 * n, w), Matrix(z, 2 * n),
                              p.D_disturbance + p.D_control * k.D * p.D_measurement};
    loop.A.topLeftCorner(n, n) = p.A + p.B_control * k.D * p.C_measurement;
    loop.A.topRightCorner(n, n) = p.B_control * k.C;
    loop.A.bottomLeftCorner(n, n) = k.B * p.C_measurement;
    loop.A.bottomRightCorner(n, n) = k.A;
    loop.B.topRows(n) = p.B_disturbance + p.B_control * k.D * p.D_measurement;
    loop.B.bottomRows(n) = k.B * p.D_measurement;
    loop.C.leftCols(n) = p.C_performance + p.D_control * k.D * p.C_measurement;
    loop.C.rightCols(n) = p.D_control * k.C;
    return loop;
}

double physical_margin(const ContinuousStateSpace& loop, const Matrix& storage, double gamma) {
    const Index n = loop.A.rows();
    const Index w = loop.B.cols();
    const Index z = loop.C.rows();
    const Matrix scaled_storage = storage / gamma;
    const Matrix pa = scaled_storage * loop.A;
    Matrix slack = gamma * Matrix::Identity(n + w + z, n + w + z);
    slack.topLeftCorner(n, n) = -2. * symmetric_part(pa);
    slack.block(0, n, n, w) = -scaled_storage * loop.B;
    slack.topRightCorner(n, z) = -loop.C.transpose();
    slack.block(n, n + w, w, z) = -loop.D.transpose();
    return std::min(scaled_minimum_eigenvalue(storage),
                    scaled_minimum_eigenvalue(slack.selfadjointView<Eigen::Upper>()));
}

bool recover(const HInfinityOutputFeedbackPlant& p, const TransformedController& k,
             double gamma, double tolerance, HInfinityOutputFeedbackResult& result) {
    const Index n = p.A.rows();
    const Matrix product = Matrix::Identity(n, n) - k.X * k.Y;
    if (!product.allFinite()) {
        return false;
    }
    const Eigen::JacobiSVD<Matrix> svd(product, Eigen::ComputeFullU | Eigen::ComputeFullV);
    if (svd.info() != Eigen::Success || svd.singularValues().minCoeff() <=
            tolerance * std::max(1., svd.singularValues().maxCoeff())) {
        return false;
    }
    // Balanced factors M*N' = I-X*Y limit the coordinate scaling of the controller.
    const Vector root = svd.singularValues().array().sqrt();
    const Matrix inv_n = root.cwiseInverse().asDiagonal() * svd.matrixV().transpose();
    const Matrix inv_mt = svd.matrixU() * root.cwiseInverse().asDiagonal();
    ContinuousStateSpace controller;
    controller.D = k.D;
    const Matrix bc = k.B - k.Y * p.B_control * k.D;
    const Matrix cm = k.C - k.D * p.C_measurement * k.X;
    controller.B = inv_n * bc;
    controller.C = cm * inv_mt;
    controller.A = inv_n *
        (k.A - k.Y * (p.A + p.B_control * k.D * p.C_measurement) * k.X -
         bc * p.C_measurement * k.X - k.Y * p.B_control * cm) * inv_mt;

    Matrix pi2 = Matrix::Zero(2 * n, 2 * n);
    pi2.topLeftCorner(n, n).setIdentity();
    pi2.topRightCorner(n, n) = k.Y;
    const Matrix nt = root.asDiagonal() * svd.matrixV().transpose();
    pi2.bottomRightCorner(n, n) = nt;
    // Pi1^{-1} = [0 M^{-T}; I -X*M^{-T}].
    Matrix inverse_pi1 = Matrix::Zero(2 * n, 2 * n);
    inverse_pi1.topRightCorner(n, n) = inv_mt;
    inverse_pi1.bottomLeftCorner(n, n).setIdentity();
    inverse_pi1.bottomRightCorner(n, n) = -k.X * inv_mt;
    Matrix storage = symmetric_part(pi2 * inverse_pi1) * gamma;
    ContinuousStateSpace loop = close_loop(p, controller);
    const double margin = physical_margin(loop, storage, gamma);
    if (!controller.A.allFinite() || !controller.B.allFinite() ||
        !controller.C.allFinite() || !controller.D.allFinite() ||
        !loop.A.allFinite() || !loop.B.allFinite() || !loop.C.allFinite() || !loop.D.allFinite() ||
        !(margin > tolerance)) {
        return false;
    }
    result.controller = std::move(controller);
    result.closed_loop = std::move(loop);
    result.storage = std::move(storage);
    result.minimum_certificate_eigenvalue = margin;
    return true;
}

SemidefiniteBlock scalar_block(Index size, double constant, Index coordinate, double slope) {
    SemidefiniteBlock block{Matrix::Constant(1, 1, constant),
                            std::vector<Matrix>(static_cast<std::size_t>(size), Matrix::Zero(1, 1))};
    block.coefficients[coordinate](0, 0) = slope;
    return block;
}

HInfinityOutputFeedbackResult design(const HInfinityOutputFeedbackPlant& p, double gamma,
                                    double lower_bound,
                                    const HInfinityOutputFeedbackOptions& options) {
    HInfinityOutputFeedbackResult result;
    result.lower_bound = result.search_floor = lower_bound;
    // A strict comparison separated by a roundoff guard avoids declaring
    // infeasibility from an SVD rounded upward at an equality boundary.
    if (gamma < lower_bound * (1. - 32. * std::numeric_limits<double>::epsilon())) {
        result.status = NumericalStatus::infeasible;
        result.message = "Gain is below the invariant feedthrough lower bound";
        return result;
    }

    const Index n = p.A.rows();
    const Index size = n * (n + 1) + (n + p.B_control.cols()) * (n + p.C_measurement.rows());
    Vector direction = Vector::Zero(size);
    const auto zero = unpack(p, direction);
    SemidefiniteProgram phase{
        Vector::Unit(size + 1, size),
        {{coupling(zero, true), {}}, {synthesis_slack(p, zero, gamma, true), {}}}};
    for (Index j = 0; j < size; ++j) {
        direction(j) = 1.;
        const auto basis = unpack(p, direction);
        direction(j) = 0.;
        phase.blocks[0].coefficients.push_back(coupling(basis, false));
        phase.blocks[1].coefficients.push_back(synthesis_slack(p, basis, 0., false));
        if (!phase.blocks[1].coefficients.back().allFinite()) {
            result.message = "Transformed LMI coefficients exceed the floating-point range";
            return result;
        }
    }
    double lift = 1.;
    for (auto& block : phase.blocks) {
        // Scale both the matrix and its shift to keep the initial lifted blocks comparable.
        const double scale = std::max(1., block.constant.cwiseAbs().maxCoeff());
        block.constant /= scale;
        for (auto& coefficient : block.coefficients) {
            coefficient /= scale;
        }
        lift = std::max(lift, 2. * block.constant.cwiseAbs().rowwise().sum().maxCoeff());
        block.coefficients.push_back(Matrix::Identity(block.constant.rows(), block.constant.cols()));
    }
    // A lower bound on the auxiliary shift and a finite box make Phase I bounded.
    phase.blocks.push_back(scalar_block(size + 1, 1., size, 1.));
    for (Index j = 0; j < size; ++j) {
        phase.blocks.push_back(scalar_block(size + 1, options.decision_radius, j, -1.));
        phase.blocks.push_back(scalar_block(size + 1, options.decision_radius, j, 1.));
    }
    Vector start = Vector::Zero(size + 1);
    start(size) = lift;
    const auto& fit = result.initialization.emplace(solve_semidefinite_program(phase, start, options.sdp));
    if (fit.solution.size() != start.size() || !fit.solution.allFinite()) {
        result.message = "Strict feasibility search produced no finite decision";
        return result;
    }

    const auto k = unpack(p, fit.solution);
    const Matrix a = coupling(k, true);
    const Matrix b = synthesis_slack(p, k, 0., false) +
                     synthesis_slack(p, zero, gamma, true);
    if (!(scaled_minimum_eigenvalue(a) > options.certificate_tolerance) ||
        !(scaled_minimum_eigenvalue(b) > options.certificate_tolerance)) {
        result.status = fit.complete() ? NumericalStatus::tolerance_not_met : fit.status;
        result.message = "No strictly feasible design was verified in the numerical search";
        return result;
    }
    if (!recover(p, k, gamma, options.certificate_tolerance, result)) {
        result.message = "Recovered controller did not pass the physical bounded-real check";
        return result;
    }
    result.performance_bound = gamma;
    result.certified = true;
    result.status = NumericalStatus::success;
    result.message = "The recovered closed loop satisfies the strict bounded-real inequality";
    return result;
}

} // namespace

HInfinityOutputFeedbackResult design_continuous_h_infinity_output_feedback(
    const HInfinityOutputFeedbackPlant& plant, double gamma,
    const HInfinityOutputFeedbackOptions& options) {
    validate_problem(plant, gamma, options);
    return design(plant, gamma, direct_lower_bound(plant), options);
}

HInfinityOutputFeedbackResult search_continuous_h_infinity_output_feedback(
    const HInfinityOutputFeedbackPlant& plant, double upper_gamma,
    const HInfinityOutputFeedbackOptions& options) {
    validate_problem(plant, upper_gamma, options);
    const double lower_bound = direct_lower_bound(plant);
    auto best = design(plant, upper_gamma, lower_bound, options);
    if (!best.certified) {
        return best;
    }
    double floor = lower_bound;
    double ceiling = upper_gamma;
    int iterations = 0;
    while (ceiling - floor > options.relative_gain_tolerance * ceiling &&
           iterations < options.max_search_iterations) {
        const double trial = floor + 0.5 * (ceiling - floor);
        if (!(floor < trial && trial < ceiling)) {
            break;
        }
        ++iterations;
        auto candidate = design(plant, trial, lower_bound, options);
        if (candidate.certified) {
            ceiling = trial;
            best = std::move(candidate);
        } else {
            floor = trial;
        }
    }
    best.search_floor = floor;
    best.search_iterations = iterations;
    if (ceiling - floor > options.relative_gain_tolerance * ceiling) {
        best.status = NumericalStatus::max_iterations;
        best.message = "Gain search stopped before reaching the requested interval width";
    } else {
        best.message = "Gain search reached the requested numerical interval width";
    }
    return best;
}

} // namespace control_library
