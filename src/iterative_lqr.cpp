#include <control_library/iterative_lqr.hpp>

#include "differentiable_models_internal.hpp"
#include <Eigen/Cholesky>
#include <Eigen/SparseCore>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {

struct Trajectory {
    Matrix states;
    Matrix controls;
    std::vector<IterativeLqrStageEvaluation> stages;
    IterativeLqrTerminalEvaluation terminal;
    double objective{0.0};
};

struct Direction {
    Matrix feedforward;
    std::vector<Matrix> feedback;
    double slope{0.0};
};

bool positive_finite(double value) {
    return value > 0.0 && std::isfinite(value);
}

void symmetrize(Matrix& matrix) {
    for (Eigen::Index j = 0; j < matrix.cols(); ++j) {
        for (Eigen::Index i = 0; i < j; ++i) {
            const double a = matrix(i, j), b = matrix(j, i);
            if (a != b) {
                matrix(i, j) = matrix(j, i) = 0.5 * a + 0.5 * b;
            }
        }
    }
}

bool symmetric(const Matrix& matrix) {
    const double scale = matrix.cwiseAbs().maxCoeff();
    const double roundoff =
        std::numeric_limits<double>::epsilon() * static_cast<double>(matrix.rows()) * 8.0;
    return (matrix - matrix.transpose()).cwiseAbs().maxCoeff() <= roundoff * scale;
}

double node_time(const IterativeLqrProblem& problem, Eigen::Index k) {
    return problem.initial_time + static_cast<double>(k) * problem.system.sample_time;
}

void validate(const IterativeLqrProblem& problem, const Matrix& controls,
              const IterativeLqrOptions& options) {
    problem.system.validate();
    const auto& system = problem.system;
    if (system.input_dimension <= 0 || problem.horizon <= 0 ||
        problem.horizon == std::numeric_limits<Eigen::Index>::max() ||
        !std::isfinite(problem.initial_time) ||
        !std::isfinite(node_time(problem, problem.horizon)) ||
        problem.initial_state.size() != system.state_dimension ||
        !problem.initial_state.allFinite() ||
        problem.parameters.size() != system.parameter_dimension ||
        !problem.parameters.allFinite() || !problem.stage_cost || !problem.terminal_cost) {
        throw std::invalid_argument("Invalid iterative LQR problem");
    }
    if (controls.size() != 0 && (controls.rows() != system.input_dimension ||
                                 controls.cols() != problem.horizon || !controls.allFinite())) {
        throw std::invalid_argument("Invalid iterative LQR initial controls");
    }
    if (options.maximum_iterations <= 0 || options.maximum_backtracking_steps <= 0 ||
        !positive_finite(options.gradient_tolerance) ||
        !std::isfinite(options.initial_regularization) || options.initial_regularization < 0.0 ||
        !positive_finite(options.maximum_regularization) ||
        options.maximum_regularization < options.initial_regularization ||
        !(options.armijo_constant > 0.0 && options.armijo_constant < 1.0)) {
        throw std::invalid_argument("Invalid iterative LQR options");
    }
}

bool valid_stage(const IterativeLqrStageEvaluation& stage, Eigen::Index n, Eigen::Index m) {
    if (stage.state_gradient.size() != n || stage.input_gradient.size() != m ||
        stage.state_hessian.rows() != n || stage.state_hessian.cols() != n ||
        stage.input_hessian.rows() != m || stage.input_hessian.cols() != m ||
        stage.input_state_hessian.rows() != m || stage.input_state_hessian.cols() != n) {
        throw std::invalid_argument("Invalid iterative LQR stage derivative dimensions");
    }
    if (!std::isfinite(stage.value) || !stage.state_gradient.allFinite() ||
        !stage.input_gradient.allFinite() || !stage.state_hessian.allFinite() ||
        !stage.input_hessian.allFinite() || !stage.input_state_hessian.allFinite()) {
        return false;
    }
    if (!symmetric(stage.state_hessian) || !symmetric(stage.input_hessian)) {
        throw std::invalid_argument("Iterative LQR stage Hessians must be symmetric");
    }
    return true;
}

// A nominal rollout uses the supplied commands directly. Trial commands use
// the feedback about the nominal trajectory evaluated at the new state.
std::optional<Trajectory> rollout(const IterativeLqrProblem& problem, const Matrix& controls,
                                  const Trajectory* nominal = nullptr,
                                  const Direction* direction = nullptr, double step = 0.0) {
    const Eigen::Index n = problem.system.state_dimension;
    const Eigen::Index m = problem.system.input_dimension;
    const Eigen::Index horizon = problem.horizon;
    Trajectory trial{Matrix(n, horizon + 1), Matrix(m, horizon), {}, {}, 0.0};
    trial.stages.reserve(static_cast<std::size_t>(horizon));
    trial.states.col(0) = problem.initial_state;
    // Reuse callback vectors to avoid allocating state and input copies at every stage.
    Vector state(n);
    Vector input(m);
    for (Eigen::Index k = 0; k < horizon; ++k) {
        const auto i = static_cast<std::size_t>(k);
        const double time = node_time(problem, k);
        // A finite terminal time does not guarantee distinct intermediate nodes.
        // The time grid is independent of the controls; check it only once.
        if (!nominal && !(node_time(problem, k + 1) > time)) {
            throw std::invalid_argument("Iterative LQR grid must advance in representable time");
        }
        state = trial.states.col(k);
        input = controls.col(k);
        if (direction) {
            input.noalias() += step * direction->feedforward.col(k) +
                               direction->feedback[i] * (state - nominal->states.col(k));
        }
        if (!input.allFinite()) {
            return std::nullopt;
        }
        trial.controls.col(k) = input;
        auto stage = problem.stage_cost(time, state, input);
        if (!valid_stage(stage, n, m)) {
            return std::nullopt;
        }
        trial.objective += stage.value;
        trial.stages.push_back(std::move(stage));
        const Vector next = problem.system.transition.value(time, state, input, problem.parameters);
        if (next.size() != n) {
            throw std::invalid_argument("Iterative LQR transition dimension must match the state");
        }
        if (!next.allFinite()) {
            return std::nullopt;
        }
        trial.states.col(k + 1) = next;
    }

    auto terminal = problem.terminal_cost(node_time(problem, horizon), trial.states.col(horizon));
    if (terminal.gradient.size() != n || terminal.hessian.rows() != n ||
        terminal.hessian.cols() != n) {
        throw std::invalid_argument("Invalid iterative LQR terminal derivative dimensions");
    }
    trial.objective += terminal.value;
    if (!std::isfinite(trial.objective) || !terminal.gradient.allFinite() ||
        !terminal.hessian.allFinite()) {
        return std::nullopt;
    }
    if (!symmetric(terminal.hessian)) {
        throw std::invalid_argument("Iterative LQR terminal Hessian must be symmetric");
    }
    trial.terminal = std::move(terminal);
    return trial;
}

struct Linearization {
    Matrix A;
    Matrix B;
};

struct Derivatives {
    std::vector<Linearization> dynamics;
    Matrix gradient;
};

std::optional<Derivatives> differentiate(const IterativeLqrProblem& problem,
                                         const Trajectory& nominal) {
    Derivatives derivatives{{}, Matrix(problem.system.input_dimension, problem.horizon)};
    derivatives.dynamics.reserve(static_cast<std::size_t>(problem.horizon));
    TimedOperatingPoint point{problem.initial_time, Vector(problem.system.state_dimension),
                              Vector(problem.system.input_dimension), problem.parameters};
    for (Eigen::Index k = 0; k < problem.horizon; ++k) {
        try {
            point.time = node_time(problem, k);
            point.state = nominal.states.col(k);
            point.input = nominal.controls.col(k);
            auto jacobian = detail::jacobian_at_known_value(problem.system.transition, point,
                                                          problem.system.state_dimension);
            derivatives.dynamics.push_back({std::move(jacobian.state), std::move(jacobian.input)});
        } catch (const std::invalid_argument&) {
            // The common differentiator raises invalid_argument on unusable
            // Jacobian blocks or nonfinite perturbed model values.
            return std::nullopt;
        }
    }
    Vector adjoint = nominal.terminal.gradient;
    Vector previous(adjoint.size());
    for (Eigen::Index k = problem.horizon; k-- > 0;) {
        const auto i = static_cast<std::size_t>(k);
        const auto& stage = nominal.stages[i];
        const auto& [A, B] = derivatives.dynamics[i];
        derivatives.gradient.col(k) = stage.input_gradient + B.transpose() * adjoint;
        if (k != 0) {
            previous = stage.state_gradient;
            previous.noalias() += A.transpose() * adjoint;
            adjoint.swap(previous);
        }
    }
    if (!derivatives.gradient.allFinite()) {
        return std::nullopt;
    }
    return derivatives;
}

using SparseState = Eigen::SparseMatrix<double, Eigen::ColMajor, Eigen::Index>;

std::vector<SparseState> sparse_transitions(const Derivatives& derivatives, Eigen::Index n) {
    std::vector<SparseState> sparse;
    if (n < 48) {
        return sparse;
    }
    for (std::size_t k = 0; k < derivatives.dynamics.size(); ++k) {
        const auto& a = derivatives.dynamics[k].A;
        const auto limit = a.size() / 5;
        Eigen::Index entries = 0;
        for (Eigen::Index j = 0; j < a.cols() && entries <= limit; ++j) {
            entries += (a.col(j).array() != 0.0).count();
        }
        if (entries <= limit) {
            if (sparse.empty()) {
                sparse.resize(derivatives.dynamics.size());
            }
            // The cutoff selects arithmetic, without dropping any coefficient.
            sparse[k] = a.sparseView(0.0, 0.0);
        }
    }
    return sparse;
}

template <bool SparseSweep>
std::optional<Direction> backward_pass(const Trajectory& nominal, const Derivatives& derivatives,
                                       double regularization,
                                       const std::vector<SparseState>& sparse_states) {
    const Eigen::Index horizon = nominal.controls.cols();
    const Eigen::Index n = nominal.states.rows(), m = nominal.controls.rows();
    Direction direction{Matrix(m, horizon),
                        std::vector<Matrix>(static_cast<std::size_t>(horizon))};
    Vector value_x = nominal.terminal.gradient;
    Matrix value_xx = nominal.terminal.hessian;
    symmetrize(value_xx);
    Matrix next_x(n, n), next_u(n, m), q_ux(m, n), q_uu(m, m), next_curvature(n, n);
    Matrix transposed_propagation;
    Vector q_u(m), next_gradient(n);
    Eigen::LLT<Matrix> factorization;
    for (Eigen::Index k = horizon; k-- > 0;) {
        const auto i = static_cast<std::size_t>(k);
        const auto& stage = nominal.stages[i];
        const auto& [A, B] = derivatives.dynamics[i];
        bool use_sparse = false;
        if constexpr (SparseSweep) {
            // Skipping explicit zeros would change nonfinite propagation.
            if (sparse_states[i].rows() != 0 && value_xx.allFinite()) {
                next_x.noalias() = value_xx * sparse_states[i];
                use_sparse = next_x.allFinite();
            }
        }
        if (!use_sparse) {
            next_x.noalias() = value_xx * A;
        }
        next_u.noalias() = value_xx * B;
        q_u = stage.input_gradient;
        q_u.noalias() += B.transpose() * value_x;
        q_ux = stage.input_state_hessian;
        q_ux.noalias() += B.transpose() * next_x;
        q_uu = stage.input_hessian;
        q_uu.noalias() += B.transpose() * next_u;
        symmetrize(q_uu);
        q_uu.diagonal().array() += regularization;
        if (!q_uu.allFinite() || !q_u.allFinite() || !q_ux.allFinite()) {
            return std::nullopt;
        }
        factorization.compute(q_uu);
        if (factorization.info() != Eigen::Success) {
            return std::nullopt;
        }
        auto feedforward = direction.feedforward.col(k);
        Matrix& feedback = direction.feedback[i];
        feedforward = -q_u;
        feedback = -q_ux;
        factorization.solveInPlace(feedforward);
        factorization.solveInPlace(feedback);
        if (!feedforward.allFinite() || !feedback.allFinite()) {
            return std::nullopt;
        }
        // The value-gradient recursion is the adjoint along the feedback
        // policy. Its first variation telescopes to these stage terms.
        direction.slope += q_u.dot(feedforward);
        if (k != 0) {
            next_gradient = stage.state_gradient;
            next_gradient.noalias() += A.transpose() * value_x;
            next_gradient.noalias() += q_ux.transpose() * feedforward;
            value_x.swap(next_gradient);
            next_curvature = stage.state_hessian;
            symmetrize(next_curvature);
            // Both curvature increments are symmetric in exact arithmetic.
            // Accumulate one triangle and reflect it for the next stage.
            auto lower = next_curvature.triangularView<Eigen::Lower>();
            if constexpr (SparseSweep) {
                if (use_sparse) {
                    // V is symmetric, so (V A)^T A = A^T V A. Accumulate
                    // the required column tails with contiguous accesses.
                    transposed_propagation = next_x.transpose();
                    for (Eigen::Index j = 0; j < n; ++j) {
                        auto column = next_curvature.col(j).tail(n - j);
                        for (SparseState::InnerIterator entry(sparse_states[i], j); entry; ++entry) {
                            column.noalias() += entry.value() *
                                transposed_propagation.col(entry.row()).tail(n - j);
                        }
                    }
                }
            }
            if (!use_sparse) {
                lower += A.transpose() * next_x;
            }
            lower += q_ux.transpose() * feedback;
            for (Eigen::Index j = 1; j < n; ++j)
                next_curvature.col(j).head(j) = next_curvature.row(j).head(j).transpose();
            value_xx.swap(next_curvature);
        }
    }
    return direction;
}

void record_nominal(IterativeLqrResult& result, const Trajectory& nominal,
                    const Derivatives* derivatives) {
    result.objective = nominal.objective;
    result.objective_history.push_back(nominal.objective);
    if (derivatives) {
        result.gradient_norm = derivatives->gradient.cwiseAbs().maxCoeff();
    }
}

} // namespace

std::optional<Vector> IterativeLqrResult::first_input() const {
    if (!complete() || controls.cols() == 0) {
        return std::nullopt;
    }
    return Vector(controls.col(0));
}

IterativeLqrResult solve_iterative_lqr(const IterativeLqrProblem& problem,
                                       const Matrix& initial_controls,
                                       const IterativeLqrOptions& options) {
    validate(problem, initial_controls, options);
    const Matrix initial =
        initial_controls.size() == 0
            ? Matrix::Zero(problem.system.input_dimension, problem.horizon).eval()
            : initial_controls;
    IterativeLqrResult result;
    auto nominal = rollout(problem, initial);
    if (!nominal) {
        return result;
    }
    auto derivatives = differentiate(problem, *nominal);
    const auto finish = [&] {
        result.states = std::move(nominal->states);
        result.controls = std::move(nominal->controls);
        if (derivatives) {
            result.control_gradient = std::move(derivatives->gradient);
        }
        return std::move(result);
    };
    record_nominal(result, *nominal, derivatives ? &*derivatives : nullptr);
    if (!derivatives) {
        return finish();
    }

    double regularization = options.initial_regularization;
    std::vector<SparseState> sparse_states;
    bool prepare_sparse = true;
    while (result.gradient_norm > options.gradient_tolerance &&
           result.iterations < options.maximum_iterations) {
        ++result.iterations;
        if (prepare_sparse) {
            sparse_states = sparse_transitions(*derivatives, problem.system.state_dimension);
            prepare_sparse = false;
        }
        const auto direction = sparse_states.empty()
            ? backward_pass<false>(*nominal, *derivatives, regularization, sparse_states)
            : backward_pass<true>(*nominal, *derivatives, regularization, sparse_states);
        bool accepted = false;
        if (direction) {
            const double slope = direction->slope;
            if (std::isfinite(slope) && slope < 0.0) {
                double step = 1.0;
                for (Eigen::Index line = 0; line < options.maximum_backtracking_steps && step > 0.0;
                     ++line, step *= 0.5) {
                    auto trial = rollout(problem, nominal->controls, &*nominal, &*direction, step);
                    if (!trial || !(trial->objective < nominal->objective) ||
                        !(trial->objective <=
                          nominal->objective + options.armijo_constant * step * slope)) {
                        continue;
                    }
                    auto updated = differentiate(problem, *trial);
                    if (updated) {
                        nominal = std::move(trial);
                        derivatives = std::move(updated);
                        prepare_sparse = true;
                        record_nominal(result, *nominal, &*derivatives);
                        regularization *= 0.1;
                        accepted = true;
                        break;
                    }
                }
            }
        }
        if (!accepted) {
            if (regularization >= options.maximum_regularization) {
                result.status = NumericalStatus::tolerance_not_met;
                return finish();
            }
            const double seed = std::max(options.initial_regularization, 1e-8);
            regularization = std::min(options.maximum_regularization,
                                      regularization == 0.0 ? seed : 10.0 * regularization);
        }
    }
    result.status = result.gradient_norm <= options.gradient_tolerance
                        ? NumericalStatus::success
                        : NumericalStatus::max_iterations;
    return finish();
}

} // namespace control_library
