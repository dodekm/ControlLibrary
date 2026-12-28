#include <control_library/optimal.hpp>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <unsupported/Eigen/MatrixFunctions>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void benchmark_finite_horizon_riccati(Eigen::Index states, Eigen::Index inputs,
                                      Eigen::Index horizon) {
    Matrix A = Matrix::Zero(states, states);
    Matrix B(states, inputs);
    Matrix Q = Matrix::Zero(states, states);
    Matrix R = Matrix::Zero(inputs, inputs);
    Vector initial_state(states);
    for (Eigen::Index i = 0; i < states; ++i) {
        A(i, i) = 0.72 + 0.002 * static_cast<double>(i % 7);
        initial_state[i] = 0.35 * std::sin(0.21 * static_cast<double>(i + 1));
        Q(i, i) = 0.8 + 0.01 * static_cast<double>(i % 5);
        for (Eigen::Index j = 0; j < states; ++j) {
            if (i != j) {
                A(i, j) = 0.035 * std::sin(0.13 * static_cast<double>((i + 1) * (j + 2))) /
                          static_cast<double>(states);
                Q(i, j) = 0.02 * std::cos(0.09 * static_cast<double>((i + 1) * (j + 1))) /
                          static_cast<double>(states);
            }
        }
        for (Eigen::Index j = 0; j < inputs; ++j) {
            B(i, j) = 0.08 * std::cos(0.17 * static_cast<double>((i + 1) * (j + 1))) /
                      std::sqrt(static_cast<double>(inputs));
        }
    }
    for (Eigen::Index i = 0; i < inputs; ++i) {
        R(i, i) = 0.35 + 0.01 * static_cast<double>(i % 3);
        for (Eigen::Index j = 0; j < inputs; ++j) {
            if (i != j) {
                R(i, j) = 0.01 * std::sin(0.2 * static_cast<double>((i + 1) * (j + 2))) /
                          static_cast<double>(inputs);
            }
        }
    }
    Q = (0.5 * (Q + Q.transpose())).eval();
    R = (0.5 * (R + R.transpose())).eval();
    const Matrix terminal = 2.0 * Q;
    const DiscreteStateSpace model{A, B, Matrix(0, states), Matrix(0, inputs), 0.05};

    const Eigen::Index decision_dimension = inputs * horizon;
    const Eigen::Index stacked_state_dimension = states * (horizon + 1);
    Matrix sensitivity = Matrix::Zero(stacked_state_dimension, decision_dimension);
    Vector free_trajectory(stacked_state_dimension);
    free_trajectory.head(states) = initial_state;
    for (Eigen::Index stage = 0; stage < horizon; ++stage) {
        const Eigen::Index current_row = stage * states;
        const Eigen::Index next_row = (stage + 1) * states;
        free_trajectory.segment(next_row, states) = A * free_trajectory.segment(current_row, states);
        sensitivity.block(next_row, 0, states, decision_dimension).noalias() =
            A * sensitivity.block(current_row, 0, states, decision_dimension);
        sensitivity.block(next_row, stage * inputs, states, inputs) += B;
    }

    Matrix hessian = Matrix::Zero(decision_dimension, decision_dimension);
    Vector gradient = Vector::Zero(decision_dimension);
    double constant_cost = 0.0;
    for (Eigen::Index stage = 0; stage <= horizon; ++stage) {
        const Eigen::Index state_row = stage * states;
        const Matrix& weight = stage == horizon ? terminal : Q;
        const auto mapping = sensitivity.block(state_row, 0, states, decision_dimension);
        const auto free_state = free_trajectory.segment(state_row, states);
        hessian.noalias() += mapping.transpose() * weight * mapping;
        gradient.noalias() += mapping.transpose() * weight * free_state;
        constant_cost += 0.5 * free_state.dot(weight * free_state);
    }
    for (Eigen::Index stage = 0; stage < horizon; ++stage) {
        hessian.block(stage * inputs, stage * inputs, inputs, inputs) += R;
    }
    hessian = 0.5 * (hessian + hessian.transpose()).eval();
    const Eigen::LLT<Matrix> factor(hessian);
    if (factor.info() != Eigen::Success) {
        throw std::runtime_error("Condensed finite-horizon LQ reference is not positive definite");
    }
    const Vector reference_controls = factor.solve(-gradient);
    const double kkt_error = (hessian * reference_controls + gradient).stableNorm();
    const double kkt_scale = std::max(
        1.0, hessian.stableNorm() * reference_controls.stableNorm() + gradient.stableNorm());
    if (!reference_controls.allFinite() || kkt_error / kkt_scale > 1e-11) {
        throw std::runtime_error("Condensed finite-horizon LQ reference failed its KKT check");
    }
    const double reference_objective =
        constant_cost + gradient.dot(reference_controls) +
        0.5 * reference_controls.dot(hessian * reference_controls);
    Matrix reference_states(states, horizon + 1);
    reference_states.col(0) = initial_state;
    for (Eigen::Index stage = 0; stage < horizon; ++stage) {
        reference_states.col(stage + 1) =
            A * reference_states.col(stage) + B * reference_controls.segment(stage * inputs, inputs);
    }

    const auto validate = [&](const FiniteHorizonLqrResult& result) {
        if (result.K.size() != static_cast<std::size_t>(horizon) ||
            result.P.size() != static_cast<std::size_t>(horizon + 1) ||
            (!result.feedforward.empty() &&
             result.feedforward.size() != static_cast<std::size_t>(horizon))) {
            throw std::runtime_error("Finite-horizon Riccati returned incorrect sequence sizes");
        }
        for (Eigen::Index stage = 0; stage < horizon; ++stage) {
            const auto& gain = result.K[static_cast<std::size_t>(stage)];
            if (gain.rows() != inputs || gain.cols() != states || !gain.allFinite() ||
                (!result.feedforward.empty() &&
                 (result.feedforward[static_cast<std::size_t>(stage)].size() != inputs ||
                  !result.feedforward[static_cast<std::size_t>(stage)].allFinite()))) {
                throw std::runtime_error("Finite-horizon Riccati returned invalid gain data");
            }
        }
        for (const auto& value : result.P) {
            const double scale = std::max(1.0, value.stableNorm());
            if (value.rows() != states || value.cols() != states || !value.allFinite() ||
                (value - value.transpose()).stableNorm() > 1e-10 * scale) {
                throw std::runtime_error("Finite-horizon Riccati returned invalid value matrix");
            }
        }
        Matrix states_result(states, horizon + 1);
        Matrix controls_result(inputs, horizon);
        states_result.col(0) = initial_state;
        for (Eigen::Index stage = 0; stage < horizon; ++stage) {
            const Vector feedforward = result.feedforward.empty()
                                           ? Vector::Zero(inputs)
                                           : result.feedforward[static_cast<std::size_t>(stage)];
            if (feedforward.size() != inputs || !feedforward.allFinite()) {
                throw std::runtime_error("Finite-horizon Riccati returned invalid tracking offsets");
            }
            controls_result.col(stage) =
                -result.K[static_cast<std::size_t>(stage)] * states_result.col(stage) - feedforward;
            states_result.col(stage + 1) =
                A * states_result.col(stage) + B * controls_result.col(stage);
        }
        const Vector control_difference =
            Eigen::Map<const Vector>(controls_result.data(), decision_dimension) - reference_controls;
        const double control_error = control_difference.stableNorm() /
                                     std::max(1.0, reference_controls.stableNorm());
        const double state_error = (states_result - reference_states).stableNorm() /
                                   std::max(1.0, reference_states.stableNorm());
        double objective = 0.0;
        for (Eigen::Index stage = 0; stage < horizon; ++stage) {
            objective += 0.5 * states_result.col(stage).dot(Q * states_result.col(stage)) +
                         0.5 * controls_result.col(stage).dot(R * controls_result.col(stage));
        }
        objective += 0.5 * states_result.col(horizon).dot(terminal * states_result.col(horizon));
        const double objective_error =
            std::abs(objective - reference_objective) / std::max(1.0, std::abs(reference_objective));
        if (!states_result.allFinite() || !controls_result.allFinite() || control_error > 2e-8 ||
            state_error > 2e-8 || objective_error > 2e-8) {
            throw std::runtime_error("Finite-horizon Riccati solution differs from condensed KKT reference");
        }
        return std::array<double, 3>{control_error, state_error, objective_error};
    };

    FiniteHorizonTrackingProblem tracking_problem;
    tracking_problem.A.assign(static_cast<std::size_t>(horizon), A);
    tracking_problem.B.assign(static_cast<std::size_t>(horizon), B);
    tracking_problem.Q.assign(static_cast<std::size_t>(horizon), Q);
    tracking_problem.R.assign(static_cast<std::size_t>(horizon), R);
    tracking_problem.terminal_cost = terminal;

    constexpr int repetitions = 9;
    std::vector<double> regulation_timings;
    std::vector<double> tracking_timings;
    regulation_timings.reserve(repetitions);
    tracking_timings.reserve(repetitions);
    std::array<double, 3> maximum_regulation_errors{};
    std::array<double, 3> maximum_tracking_errors{};
    for (int warmup = 0; warmup < 2; ++warmup) {
        (void)validate(finite_horizon_dlqr(model, Q, R, terminal, horizon));
        (void)validate(finite_horizon_tracking_lqr(tracking_problem));
    }
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto run_regulation = [&] {
            const auto start = Clock::now();
            auto result = finite_horizon_dlqr(model, Q, R, terminal, horizon);
            const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            return std::pair<double, FiniteHorizonLqrResult>(elapsed, std::move(result));
        };
        const auto run_tracking = [&] {
            const auto start = Clock::now();
            auto result = finite_horizon_tracking_lqr(tracking_problem);
            const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            return std::pair<double, FiniteHorizonLqrResult>(elapsed, std::move(result));
        };
        std::pair<double, FiniteHorizonLqrResult> regulation;
        std::pair<double, FiniteHorizonLqrResult> tracking;
        if (repetition % 2 == 0) {
            regulation = run_regulation();
            tracking = run_tracking();
        } else {
            tracking = run_tracking();
            regulation = run_regulation();
        }
        regulation_timings.push_back(regulation.first);
        tracking_timings.push_back(tracking.first);
        const auto regulation_errors = validate(regulation.second);
        const auto tracking_errors = validate(tracking.second);
        for (Eigen::Index component = 0; component < 3; ++component) {
            maximum_regulation_errors[static_cast<std::size_t>(component)] =
                std::max(maximum_regulation_errors[static_cast<std::size_t>(component)],
                         regulation_errors[static_cast<std::size_t>(component)]);
            maximum_tracking_errors[static_cast<std::size_t>(component)] =
                std::max(maximum_tracking_errors[static_cast<std::size_t>(component)],
                         tracking_errors[static_cast<std::size_t>(component)]);
        }
    }
    std::cout << "Finite-horizon Riccati, states/inputs/horizon=" << states << '/' << inputs << '/'
              << horizon << ", median of 9 solves after two warmups\n"
              << std::setprecision(10) << "Regulation median " << median(regulation_timings)
              << " ms, range " << *std::min_element(regulation_timings.begin(), regulation_timings.end())
              << " to " << *std::max_element(regulation_timings.begin(), regulation_timings.end())
              << " ms; tracking median " << median(tracking_timings) << " ms, range "
              << *std::min_element(tracking_timings.begin(), tracking_timings.end()) << " to "
              << *std::max_element(tracking_timings.begin(), tracking_timings.end())
              << " ms; tracking/regulation ratio " << median(tracking_timings) /
                     median(regulation_timings) << '\n'
              << "Maximum relative regulation control/state/objective differences "
              << maximum_regulation_errors[0] << ' ' << maximum_regulation_errors[1] << ' '
              << maximum_regulation_errors[2] << '\n'
              << "Maximum relative tracking control/state/objective differences "
              << maximum_tracking_errors[0] << ' ' << maximum_tracking_errors[1] << ' '
              << maximum_tracking_errors[2] << '\n';
}

void benchmark_discrete_riccati(Eigen::Index states) {
    const Eigen::Index inputs = std::max<Eigen::Index>(1, states / 4);
    Matrix A = Matrix::Zero(states, states);
    Matrix B(states, inputs);
    Matrix Q = Matrix::Zero(states, states);
    Matrix R = Matrix::Zero(inputs, inputs);
    for (Eigen::Index i = 0; i < states; ++i) {
        A(i, i) = 0.58 + 0.002 * static_cast<double>(i % 5);
        Q(i, i) = 1.0 + 0.01 * static_cast<double>(i % 7);
        for (Eigen::Index j = 0; j < states; ++j) {
            if (i != j) {
                A(i, j) = 0.025 * std::sin(0.13 * static_cast<double>((i + 1) * (j + 2))) /
                          static_cast<double>(states);
                Q(i, j) = 0.04 * std::cos(0.09 * static_cast<double>((i + 1) * (j + 1))) /
                          static_cast<double>(states);
            }
        }
        for (Eigen::Index j = 0; j < inputs; ++j) {
            B(i, j) = 0.08 * std::sin(0.17 * static_cast<double>((i + 1) * (j + 1))) /
                      std::sqrt(static_cast<double>(inputs));
        }
    }
    for (Eigen::Index i = 0; i < inputs; ++i) {
        R(i, i) = 0.7 + 0.02 * static_cast<double>(i % 3);
        for (Eigen::Index j = 0; j < inputs; ++j) {
            if (i != j) {
                R(i, j) = 0.015 * std::sin(0.19 * static_cast<double>((i + 1) * (j + 2))) /
                          static_cast<double>(inputs);
            }
        }
    }
    Q = (0.5 * (Q + Q.transpose())).eval();
    R = (0.5 * (R + R.transpose())).eval();
    const DiscreteStateSpace model{A, B, Matrix(0, states), Matrix(0, inputs), 0.05};

    Matrix reference_P = Q;
    Matrix reference_K(inputs, states);
    Eigen::Index reference_iterations = 0;
    for (; reference_iterations < 10000; ++reference_iterations) {
        const Matrix H = R + B.transpose() * reference_P * B;
        const Eigen::LLT<Matrix> factor(H);
        if (factor.info() != Eigen::Success) {
            throw std::runtime_error("Fixed-point DARE reference factorization failed");
        }
        reference_K = factor.solve(B.transpose() * reference_P * A);
        Matrix next = Q + A.transpose() * reference_P * A -
                      (A.transpose() * reference_P * B) * reference_K;
        next = (0.5 * (next + next.transpose())).eval();
        const double change = (next - reference_P).stableNorm() /
                              std::max(1.0, std::max(next.stableNorm(), reference_P.stableNorm()));
        reference_P = std::move(next);
        if (change < 1e-13) {
            ++reference_iterations;
            break;
        }
    }
    if (reference_iterations >= 10000 || !reference_P.allFinite() || !reference_K.allFinite()) {
        throw std::runtime_error("Independent fixed-point DARE reference did not converge");
    }
    const auto validate = [&](const LqrResult& result) {
        if (!result.complete() || result.P.rows() != states || result.P.cols() != states ||
            result.K.rows() != inputs || result.K.cols() != states || !result.P.allFinite() ||
            !result.K.allFinite()) {
            throw std::runtime_error("Structure-preserving DARE benchmark failed");
        }
        const double P_error =
            (result.P - reference_P).stableNorm() / std::max(1.0, reference_P.stableNorm());
        const double K_error =
            (result.K - reference_K).stableNorm() / std::max(1.0, reference_K.stableNorm());
        Eigen::EigenSolver<Matrix> closed(A - B * result.K, false);
        if (closed.info() != Eigen::Success) {
            throw std::runtime_error("DARE benchmark closed-loop eigensolve failed");
        }
        const double spectral_radius = closed.eigenvalues().cwiseAbs().maxCoeff();
        if (P_error > 2e-8 || K_error > 2e-8 || result.residual > 2e-8 ||
            !(spectral_radius < 1.0)) {
            throw std::runtime_error("DARE result differs from the independent fixed-point reference");
        }
        return std::array<double, 3>{P_error, K_error, spectral_radius};
    };

    constexpr int repetitions = 9;
    std::vector<double> timings;
    timings.reserve(repetitions);
    std::array<double, 3> maximum_metrics{};
    Eigen::Index doubling_iterations = 0;
    for (int warmup = 0; warmup < 2; ++warmup) {
        (void)validate(dlqr(model, Q, R));
    }
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        const auto result = dlqr(model, Q, R);
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        const auto metrics = validate(result);
        if (repetition == 0) {
            doubling_iterations = result.iterations;
        } else if (result.iterations != doubling_iterations) {
            throw std::runtime_error("DARE doubling iteration count changed across repeats");
        }
        for (Eigen::Index i = 0; i < 3; ++i) {
            maximum_metrics[static_cast<std::size_t>(i)] =
                std::max(maximum_metrics[static_cast<std::size_t>(i)],
                         metrics[static_cast<std::size_t>(i)]);
        }
    }
    std::cout << "Discrete algebraic Riccati equation, n=" << states << ", m=" << inputs
              << ", median of 9 solves after two warmups\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Doubling/fixed-point iterations " << doubling_iterations << '/'
              << reference_iterations << ", max relative P/K errors " << maximum_metrics[0]
              << ' ' << maximum_metrics[1] << ", closed-loop spectral radius "
              << maximum_metrics[2] << '\n';
}

void benchmark_care(Eigen::Index states, bool coupled = false) {
    Matrix A = Matrix::Zero(states, states);
    const Eigen::Index inputs = coupled ? states / 2 : states;
    Matrix B = Matrix::Zero(states, inputs);
    Matrix Q = Matrix::Zero(states, states);
    Matrix R = Matrix::Zero(inputs, inputs);
    Matrix N = Matrix::Zero(states, inputs);
    Matrix reference_P = Matrix::Zero(states, states);
    Matrix reference_K = Matrix::Zero(inputs, states);
    double expected_abscissa;
    if (coupled) {
        Matrix closed = Matrix::Zero(states, states);
        Matrix basis(states, states);
        const double width = static_cast<double>(states);
        constexpr double pi = 3.14159265358979323846;
        for (Eigen::Index i = 0; i < states; ++i) {
            basis(i, 0) = 1.0 / std::sqrt(width);
            for (Eigen::Index j = 1; j < states; ++j)
                basis(i, j) = std::sqrt(2.0 / width) * std::cos(
                    pi * (static_cast<double>(i) + 0.5) * static_cast<double>(j) / width);
            closed(i, i) = -0.8 - 0.015 * static_cast<double>(i);
        }
        for (Eigen::Index i = 2; i + 1 < states; i += 4) {
            const double frequency = 0.45 + 0.01 * static_cast<double>(i);
            closed(i, i + 1) = frequency;
            closed(i + 1, i) = -frequency;
            closed(i + 1, i + 1) = closed(i, i);
        }
        expected_abscissa = closed(0, 0);
        closed = (basis * closed * basis.transpose()).eval();
        B = 0.2 * basis.rightCols(inputs);
        N = 0.075 * basis.leftCols(inputs);
        R.setIdentity();
        R *= 1.25;
        reference_P.setIdentity();
        reference_P.array() += 0.06 / width;
        reference_K = (B.transpose() * reference_P + N.transpose()) / 1.25;
        A = closed + B * reference_K;
        Q = -A.transpose() * reference_P - reference_P * A + 1.25 * reference_K.transpose() * reference_K;
        Q = (0.5 * Q + 0.5 * Q.transpose()).eval();
    } else {
        expected_abscissa = -std::numeric_limits<double>::infinity();
        for (Eigen::Index i = 0; i < states; ++i) {
            A(i, i) = -0.42 - 0.012 * static_cast<double>(i % 9);
            B(i, i) = 0.65 + 0.015 * static_cast<double>(i % 7);
            Q(i, i) = 0.9 + 0.02 * static_cast<double>(i % 5);
            R(i, i) = 0.6 + 0.025 * static_cast<double>(i % 4);
            const double g = B(i, i) * B(i, i) / R(i, i);
            const double decay = std::sqrt(A(i, i) * A(i, i) + g * Q(i, i));
            reference_P(i, i) = (A(i, i) + decay) / g;
            reference_K(i, i) = B(i, i) * reference_P(i, i) / R(i, i);
            expected_abscissa = std::max(expected_abscissa, -decay);
        }
    }
    const ContinuousStateSpace model{A, B, Matrix(0, states), Matrix(0, inputs)};
    const Matrix abar = A - B * R.llt().solve(N.transpose());
    const Matrix qbar = Q - N * R.llt().solve(N.transpose());
    const Matrix g = B * R.llt().solve(B.transpose());
    const double separation = -expected_abscissa /
        std::max(1.0, std::sqrt(2.0 * abar.squaredNorm() + qbar.squaredNorm() + g.squaredNorm()));
    const auto validate = [&](const LqrResult& result) {
        if (!result.complete() || result.P.rows() != states || result.P.cols() != states ||
            result.K.rows() != inputs || result.K.cols() != states || !result.P.allFinite() ||
            !result.K.allFinite() || std::abs(result.separation / separation - 1.0) > 2e-8 ||
            result.residual > 1e-10) {
            throw std::runtime_error("Hamiltonian CARE benchmark failed its diagnostics");
        }
        const double maximum_P_error = (result.P - reference_P).norm() / reference_P.norm();
        const double maximum_K_error = (result.K - reference_K).norm() / reference_K.norm();
        Eigen::EigenSolver<Matrix> closed(A - B * result.K, false);
        if (closed.info() != Eigen::Success ||
            std::abs(closed.eigenvalues().real().maxCoeff() - expected_abscissa) > 2e-8 ||
            maximum_P_error > 2e-8 || maximum_K_error > 2e-8) {
            throw std::runtime_error("CARE result differs from the analytic reference");
        }
        return std::array<double, 2>{maximum_P_error, maximum_K_error};
    };

    constexpr int repetitions = 9;
    std::vector<double> timings;
    timings.reserve(repetitions);
    std::array<double, 2> maximum_errors{};
    for (int warmup = 0; warmup < 2; ++warmup) {
        (void)validate(care(model, Q, R, N));
    }
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        const auto result = care(model, Q, R, N);
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        const auto errors = validate(result);
        maximum_errors[0] = std::max(maximum_errors[0], errors[0]);
        maximum_errors[1] = std::max(maximum_errors[1], errors[1]);
    }
    std::cout << (coupled ? "Coupled continuous" : "Continuous") << " algebraic Riccati equation, n=" << states
              << ", median of 9 solves after two warmups\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Maximum relative P/K errors " << std::scientific << maximum_errors[0] << ' '
              << maximum_errors[1] << std::fixed << '\n';
}

double scalar_riccati_value(double state_rate, double input_gain, double state_weight,
                            double input_weight, double terminal_weight, double time_to_go) {
    const double g = input_gain * input_gain / input_weight;
    const double root = std::sqrt(state_rate * state_rate + g * state_weight);
    const double positive_root = (state_rate + root) / g;
    const double negative_root = (state_rate - root) / g;
    const double initial_ratio =
        (terminal_weight - positive_root) / (terminal_weight - negative_root);
    const double ratio = initial_ratio * std::exp(-2.0 * root * time_to_go);
    return (positive_root - ratio * negative_root) / (1.0 - ratio);
}

void benchmark_continuous_finite_horizon(Eigen::Index states, Eigen::Index steps) {
    constexpr double terminal_time = 2.0;
    Vector rates(states), input_gains(states), state_weights(states), input_weights(states),
        terminal_weights(states);
    Matrix A = Matrix::Zero(states, states);
    Matrix B = Matrix::Zero(states, states);
    Matrix Q = Matrix::Zero(states, states);
    Matrix R = Matrix::Zero(states, states);
    Matrix terminal = Matrix::Zero(states, states);
    for (Eigen::Index i = 0; i < states; ++i) {
        rates[i] = -0.12 - 0.015 * static_cast<double>(i % 7);
        input_gains[i] = 0.55 + 0.02 * static_cast<double>(i % 5);
        state_weights[i] = 0.8 + 0.03 * static_cast<double>(i % 4);
        input_weights[i] = 0.45 + 0.02 * static_cast<double>(i % 3);
        terminal_weights[i] = 1.7 * state_weights[i];
        A(i, i) = rates[i];
        B(i, i) = input_gains[i];
        Q(i, i) = state_weights[i];
        R(i, i) = input_weights[i];
        terminal(i, i) = terminal_weights[i];
    }
    const ContinuousStateSpace model{A, B, Matrix(0, states), Matrix(0, states)};
    const auto validate = [&](const ContinuousFiniteHorizonLqrResult& result) {
        if (result.P.size() != static_cast<std::size_t>(steps + 1) ||
            result.K.size() != static_cast<std::size_t>(steps + 1) ||
            result.step_size != terminal_time / static_cast<double>(steps)) {
            throw std::runtime_error("Continuous finite-horizon Riccati returned invalid indexing");
        }
        double maximum_P_error = 0.0;
        double maximum_K_error = 0.0;
        for (Eigen::Index stage = 0; stage <= steps; ++stage) {
            const double time_to_go =
                static_cast<double>(steps - stage) * result.step_size;
            const auto& P = result.P[static_cast<std::size_t>(stage)];
            const auto& K = result.K[static_cast<std::size_t>(stage)];
            if (P.rows() != states || P.cols() != states || K.rows() != states ||
                K.cols() != states || !P.allFinite() || !K.allFinite() ||
                (P - P.transpose()).stableNorm() > 1e-12) {
                throw std::runtime_error("Continuous finite-horizon Riccati returned invalid matrices");
            }
            for (Eigen::Index i = 0; i < states; ++i) {
                const double expected_P = scalar_riccati_value(
                    rates[i], input_gains[i], state_weights[i], input_weights[i],
                    terminal_weights[i], time_to_go);
                const double expected_K = input_gains[i] * expected_P / input_weights[i];
                maximum_P_error = std::max(
                    maximum_P_error,
                    std::abs(P(i, i) - expected_P) / std::max(1.0, std::abs(expected_P)));
                maximum_K_error = std::max(
                    maximum_K_error,
                    std::abs(K(i, i) - expected_K) / std::max(1.0, std::abs(expected_K)));
            }
            if (!P.isDiagonal(1e-12) || !K.isDiagonal(1e-12)) {
                throw std::runtime_error("Independent Riccati channels acquired cross coupling");
            }
        }
        if (maximum_P_error > 2e-7 || maximum_K_error > 2e-7) {
            throw std::runtime_error("Continuous finite-horizon Riccati differs from exact scalar solutions");
        }
        return std::array<double, 2>{maximum_P_error, maximum_K_error};
    };

    constexpr int repetitions = 9;
    std::vector<double> timings;
    timings.reserve(repetitions);
    std::array<double, 2> maximum_errors{};
    for (int warmup = 0; warmup < 2; ++warmup) {
        (void)validate(finite_horizon_clqr(model, Q, R, terminal, terminal_time, steps));
    }
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        const auto result = finite_horizon_clqr(model, Q, R, terminal, terminal_time, steps);
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        const auto errors = validate(result);
        maximum_errors[0] = std::max(maximum_errors[0], errors[0]);
        maximum_errors[1] = std::max(maximum_errors[1], errors[1]);
    }
    std::cout << "Continuous finite-horizon Riccati, states/steps=" << states << '/' << steps
              << ", median of 9 solves after two warmups\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Maximum relative P/K errors " << std::scientific << maximum_errors[0] << ' '
              << maximum_errors[1] << std::fixed << '\n';
}

void benchmark_coupled_clqr(Eigen::Index n, Eigen::Index p, Eigen::Index steps) {
    Matrix A(n, n), B(n, p), N(n, p);
    for (Eigen::Index j = 0; j < n; ++j) {
        for (Eigen::Index i = 0; i < n; ++i)
            A(i, j) = 0.2 * std::sin(0.7 * static_cast<double>((i + 1) * (j + 2))) / n;
        A(j, j) -= 0.35 + 0.013 * static_cast<double>(j);
    }
    for (Eigen::Index j = 0; j < p; ++j) {
        for (Eigen::Index i = 0; i < n; ++i) {
            B(i, j) = 0.2 * std::sin(0.31 * static_cast<double>((i + 1) * (j + 1)));
            N(i, j) = 0.025 * std::cos(0.53 * static_cast<double>((i + 1) * (j + 2)));
        }
    }
    Matrix Q = Matrix::Identity(n, n);
    Q.array() += 0.12 / n;
    Matrix Qf = 1.65 * Matrix::Identity(n, n);
    Qf.array() += 0.18 / n;
    Matrix R = 0.85 * Matrix::Identity(p, p);
    R.array() += 0.35 / p;
    const ContinuousStateSpace model{A, B, Matrix(0, n), Matrix(0, p)};
    constexpr double duration = 0.8;
    const double h = duration / static_cast<double>(steps);

    // Independent linear Hamiltonian flow in time to go. Its graph gives
    // the exact nonlinear Riccati evolution up to matrix exponential error.
    const Eigen::LLT<Matrix> factor(R);
    const Matrix abar = A - B * factor.solve(N.transpose());
    Matrix hamiltonian(2 * n, 2 * n);
    hamiltonian.topLeftCorner(n, n) = -abar;
    hamiltonian.topRightCorner(n, n) = B * factor.solve(B.transpose());
    hamiltonian.bottomLeftCorner(n, n) = Q - N * factor.solve(N.transpose());
    hamiltonian.bottomRightCorner(n, n) = abar.transpose();
    const Matrix step_map = (h * hamiltonian).exp();
    Matrix graph(2 * n, n);
    graph.topRows(n).setIdentity();
    graph.bottomRows(n) = Qf;
    std::vector<Matrix> reference_P(static_cast<std::size_t>(steps + 1));
    std::vector<Matrix> reference_K(static_cast<std::size_t>(steps + 1));
    for (Eigen::Index j = steps; j >= 0; --j) {
        auto& value = reference_P[static_cast<std::size_t>(j)];
        value = graph.topRows(n).transpose().partialPivLu()
                    .solve(graph.bottomRows(n).transpose()).transpose();
        reference_K[static_cast<std::size_t>(j)] = factor.solve(B.transpose() * value + N.transpose());
        if (j > 0) {
            graph = (step_map * graph).eval();
        }
    }
    const auto validate = [&](const ContinuousFiniteHorizonLqrResult& result) {
        if (result.P.size() != reference_P.size() || result.K.size() != reference_K.size() ||
            result.step_size != h || !result.P.back().isApprox(Qf, 0.0)) {
            throw std::runtime_error("Coupled continuous Riccati returned an invalid grid or terminal value");
        }
        std::array<double, 2> error{};
        for (std::size_t j = 0; j < reference_P.size(); ++j) {
            const auto& P = result.P[j];
            const auto& K = result.K[j];
            if (!P.allFinite() || !K.allFinite() || !P.isApprox(P.transpose(), 0.0))
                throw std::runtime_error("Coupled continuous Riccati returned nonfinite or asymmetric matrices");
            error[0] = std::max(error[0], (P - reference_P[j]).norm() / reference_P[j].norm());
            error[1] = std::max(error[1], (K - reference_K[j]).norm() / reference_K[j].norm());
        }
        if (std::max(error[0], error[1]) > 2e-7)
            throw std::runtime_error("Coupled continuous Riccati differs from the Hamiltonian flow");
        return error;
    };
    const auto solve = [&] { return finite_horizon_clqr(model, Q, R, Qf, duration, steps, N); };
    for (int warmup = 0; warmup < 2; ++warmup)
        validate(solve());
    std::array<double, 2> maximum_errors{};
    std::vector<double> timings;
    for (int repetition = 0; repetition < 9; ++repetition) {
        const auto start = Clock::now();
        const auto result = solve();
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        const auto error = validate(result);
        maximum_errors[0] = std::max(maximum_errors[0], error[0]);
        maximum_errors[1] = std::max(maximum_errors[1], error[1]);
    }
    std::cout << "Coupled continuous finite-horizon Riccati, states/inputs/steps=" << n << '/' << p
              << '/' << steps << ", median of 9 solves after two warmups\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Maximum relative P/K errors " << std::scientific << maximum_errors[0] << ' '
              << maximum_errors[1] << std::fixed << '\n';
}

} // namespace

int main(int argc, char** argv) {
    std::cout << std::fixed;
    if (argc > 1 && std::string(argv[1]) == "--dare") {
        benchmark_discrete_riccati(4);
        benchmark_discrete_riccati(8);
        benchmark_discrete_riccati(16);
        benchmark_discrete_riccati(32);
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--care") {
        for (Eigen::Index n : {4, 8, 16, 32, 64}) {
            benchmark_care(n);
            benchmark_care(n, true);
        }
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--finite-horizon") {
        benchmark_finite_horizon_riccati(4, 2, 20);
        benchmark_finite_horizon_riccati(8, 4, 40);
        benchmark_finite_horizon_riccati(16, 8, 80);
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--continuous-finite-horizon") {
        benchmark_continuous_finite_horizon(4, 64);
        benchmark_continuous_finite_horizon(8, 128);
        benchmark_continuous_finite_horizon(16, 256);
        benchmark_coupled_clqr(8, 2, 64);
        benchmark_coupled_clqr(16, 3, 96);
        benchmark_coupled_clqr(16, 32, 96);
        benchmark_coupled_clqr(32, 4, 96);
        benchmark_coupled_clqr(64, 6, 128);
        return 0;
    }
    benchmark_finite_horizon_riccati(4, 2, 20);
    benchmark_finite_horizon_riccati(8, 4, 40);
    benchmark_finite_horizon_riccati(16, 8, 80);
    benchmark_discrete_riccati(4);
    benchmark_discrete_riccati(8);
    benchmark_discrete_riccati(16);
    benchmark_discrete_riccati(32);
    benchmark_care(4);
    benchmark_care(8);
    benchmark_care(16);
    benchmark_care(32);
}
