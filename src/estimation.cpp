#include <control_library/continuous_discrete_ekf.hpp>

#include "differentiable_models_internal.hpp"
#include "ode_internal.hpp"
#include "positive_semidefinite.hpp"
#include <Eigen/Cholesky>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace control_library {
namespace {
void check_covariance(const Matrix& covariance, Eigen::Index n, const char* label) {
    if (covariance.rows() != n || covariance.cols() != n) {
        throw std::invalid_argument(std::string(label) + " must match the declared dimensions");
    }
    detail::validate_positive_semidefinite(covariance, label);
}

void check_measurement_covariance(const Matrix& covariance, Eigen::Index n) {
    check_covariance(covariance, n, "Measurement covariance");
    if (n > 0 && Eigen::LLT<Matrix>(covariance).info() != Eigen::Success) {
        throw std::invalid_argument("Measurement covariance must be positive definite");
    }
}

Matrix symm(const Matrix& value) {
    return 0.5 * value + 0.5 * value.transpose();
}

constexpr Eigen::Index persistent_correction_workspace_min_state_dimension = 64;

void symmetrize_in_place(Matrix& value, Vector& workspace) {
    for (Eigen::Index column = 0; column < value.cols(); ++column) {
        workspace.head(column).noalias() =
            0.5 * value.col(column).head(column) +
            0.5 * value.row(column).head(column).transpose();
        value.col(column).head(column) = workspace.head(column);
        value.row(column).head(column) = workspace.head(column).transpose();
    }
}

Matrix predict_covariance(const Matrix& transition, const Matrix& covariance, const Matrix& noise) {
    // Test exactly: even a tiny coupling can be important in mixed physical units.
    if (!transition.isDiagonal(0.0)) {
        Matrix predicted = transition * covariance * transition.transpose();
        predicted += noise;
        // Symmetrize in place: the off-diagonal entries can differ by roundoff.
        for (Eigen::Index j = 0; j < predicted.cols(); ++j) {
            for (Eigen::Index i = 0; i < j; ++i) {
                const double mean = 0.5 * predicted(i, j) + 0.5 * predicted(j, i);
                predicted(i, j) = predicted(j, i) = mean;
            }
        }
        return predicted;
    }

    // Random walks and independent modes retain all cross-covariances. Compute
    // each symmetric pair once in quadratic time, without a dense product.
    const auto diagonal = transition.diagonal();
    if ((diagonal.array() == 1.0).all()) {
        return covariance + noise;
    }
    const Eigen::Index n = diagonal.size();
    Matrix predicted(n, n);
    for (Eigen::Index j = 0; j < n; ++j) {
        for (Eigen::Index i = 0; i <= j; ++i) {
            // Apply the larger multiplier first. Otherwise a small intermediate
            // can underflow on just one side of the symmetric product.
            const double a = diagonal(i), b = diagonal(j);
            const double value = covariance(i, j);
            const double scaled = std::abs(a) > std::abs(b) ? (value * a) * b : (value * b) * a;
            predicted(i, j) = predicted(j, i) = scaled + noise(i, j);
        }
    }
    return predicted;
}

EstimatorResult correct_estimate(Vector& state, Matrix& covariance, const Matrix& output,
                                 const Matrix& noise, const Vector& innovation,
                                 std::optional<KalmanInnovation>* diagnostics = nullptr) {
    if (!innovation.size()) {
        return {state, covariance, NumericalStatus::success, {}};
    }
    const Matrix pht = covariance * output.transpose();
    const Matrix innovation_covariance = symm(output * pht + noise);
    if (!innovation_covariance.allFinite() || !innovation.allFinite()) {
        return {state, covariance, NumericalStatus::numerical_failure,
                "Nonfinite measurement innovation"};
    }
    const Eigen::LLT<Matrix> factorization(innovation_covariance);
    if (factorization.info() != Eigen::Success) {
        return {state, covariance, NumericalStatus::numerical_failure,
                "Invalid innovation covariance"};
    }
    const Matrix gain = factorization.solve(pht.transpose()).transpose();
    Vector corrected_state = state + gain * innovation;
    const Matrix left = covariance - gain * pht.transpose();
    const Matrix adjustment = gain * noise - left * output.transpose();
    Matrix corrected_covariance = symm(left + adjustment * gain.transpose());
    if (!corrected_state.allFinite() || !corrected_covariance.allFinite() ||
        (corrected_covariance.diagonal().array() < 0).any()) {
        return {state, covariance, NumericalStatus::numerical_failure,
                "Invalid corrected estimate"};
    }
    if (diagnostics) {
        const Vector whitened = factorization.matrixL().solve(innovation);
        const double nis = whitened.squaredNorm();
        const double logdet = 2 * factorization.matrixLLT().diagonal().array().log().sum();
        const double dimension = static_cast<double>(innovation.size());
        const double log_likelihood =
            -0.5 * (dimension * std::log(2 * std::acos(-1.0)) + logdet + nis);
        if (!std::isfinite(nis) || !std::isfinite(log_likelihood)) {
            return {state, covariance, NumericalStatus::numerical_failure,
                    "Nonfinite measurement diagnostics"};
        }
        *diagnostics = KalmanInnovation{innovation, innovation_covariance, nis, log_likelihood};
    }
    state = std::move(corrected_state);
    covariance = std::move(corrected_covariance);
    return {state, covariance, NumericalStatus::success, {}};
}

EstimatorResult correct_estimate_with_workspace(
    Vector& state, Matrix& covariance, const Matrix& output, const Matrix& noise,
    const Vector& innovation, std::optional<KalmanInnovation>* diagnostics,
    detail::EstimatorCorrectionWorkspace& storage) {
    if (!innovation.size())
        return {state, covariance, NumericalStatus::success, {}};
    storage.symmetry_workspace.resize(std::max(state.size(), innovation.size()));
    storage.pht = covariance * output.transpose();
    storage.innovation_covariance = output * storage.pht + noise;
    symmetrize_in_place(storage.innovation_covariance, storage.symmetry_workspace);
    if (!storage.innovation_covariance.allFinite() || !innovation.allFinite()) {
        return {state, covariance, NumericalStatus::numerical_failure,
                "Nonfinite measurement innovation"};
    }
    storage.factorization.compute(storage.innovation_covariance);
    if (storage.factorization.info() != Eigen::Success) {
        return {state, covariance, NumericalStatus::numerical_failure,
                "Invalid innovation covariance"};
    }
    storage.gain = storage.factorization.solve(storage.pht.transpose()).transpose();
    storage.corrected_state = state + storage.gain * innovation;
    // Left factor of the Joseph update. Apply both rank-p factors without
    // building or multiplying a dense identity-minus-gain matrix.
    storage.left = covariance - storage.gain * storage.pht.transpose();
    // PHT is no longer needed after forming the left factor; reuse its n-by-m
    // storage for the Joseph adjustment instead of retaining another matrix.
    storage.pht = storage.gain * noise - storage.left * output.transpose();
    storage.left.noalias() += storage.pht * storage.gain.transpose();
    symmetrize_in_place(storage.left, storage.symmetry_workspace);
    if (!storage.corrected_state.allFinite() || !storage.left.allFinite() ||
        (storage.left.diagonal().array() < 0).any()) {
        return {state, covariance, NumericalStatus::numerical_failure,
                "Invalid corrected estimate"};
    }
    if (diagnostics) {
        storage.whitened_innovation = storage.factorization.matrixL().solve(innovation);
        const double nis = storage.whitened_innovation.squaredNorm();
        const double logdet =
            2 * storage.factorization.matrixLLT().diagonal().array().log().sum();
        const double dimension = static_cast<double>(innovation.size());
        const double log_likelihood =
            -0.5 * (dimension * std::log(2 * std::acos(-1.0)) + logdet + nis);
        if (!std::isfinite(nis) || !std::isfinite(log_likelihood)) {
            return {state, covariance, NumericalStatus::numerical_failure,
                    "Nonfinite measurement diagnostics"};
        }
        *diagnostics =
            KalmanInnovation{innovation, storage.innovation_covariance, nis, log_likelihood};
    }
    std::swap(state, storage.corrected_state);
    std::swap(covariance, storage.left);
    return {state, covariance, NumericalStatus::success, {}};
}

} // namespace
DiscreteObserver::DiscreteObserver(DiscreteStateSpace m, Matrix gain, Vector x)
    : model_(std::move(m)), gain_(std::move(gain)), state_(std::move(x)) {
    validate(model_);
    if (gain_.rows() != model_.A.rows() || gain_.cols() != model_.C.rows() || !gain_.allFinite())
        throw std::invalid_argument("observer gain dimension or values invalid");
    if (state_.size() != model_.A.rows() || !state_.allFinite())
        throw std::invalid_argument("observer initial state dimension or values invalid");
}
EstimatorResult DiscreteObserver::step(const Vector& u, const Vector& y) {
    if (u.size() != model_.B.cols() || !u.allFinite() || y.size() != model_.C.rows() ||
        !y.allFinite())
        throw std::invalid_argument("observer input or measurement dimension or values invalid");
    Vector x = model_.A * state_ + model_.B * u + gain_ * (y - model_.C * state_ - model_.D * u);
    if (!x.allFinite())
        return {state_, Matrix(), NumericalStatus::numerical_failure,
                "nonfinite observer state; estimate unchanged"};
    state_ = std::move(x);
    return {state_, Matrix(), NumericalStatus::success, {}};
}
void DiscreteObserver::reset(Vector x) {
    if (x.size() != model_.A.rows() || !x.allFinite())
        throw std::invalid_argument("observer reset state invalid");
    state_ = std::move(x);
}

KalmanFilter::KalmanFilter(DiscreteStateSpace m, Matrix q, Matrix r, Vector x, Matrix p)
    : model_(std::move(m)), Q_(std::move(q)), R_(std::move(r)), state_(std::move(x)),
      covariance_(std::move(p)) {
    validate(model_);
    if (state_.size() != model_.A.rows() || !state_.allFinite())
        throw std::invalid_argument("initial state dimension or values invalid");
    check_covariance(covariance_, state_.size(), "initial covariance");
    check_covariance(Q_, state_.size(), "process covariance");
    check_measurement_covariance(R_, model_.C.rows());
    Q_ = symm(Q_);
    R_ = symm(R_);
    covariance_ = symm(covariance_);
}
EstimatorResult KalmanFilter::predict(const Vector& u) {
    if (u.size() != model_.B.cols() || !u.allFinite())
        throw std::invalid_argument("input dimension or values invalid");
    Vector x = model_.A * state_ + model_.B * u;
    Matrix p = predict_covariance(model_.A, covariance_, Q_);
    if (!x.allFinite() || !p.allFinite())
        return {state_, covariance_, NumericalStatus::numerical_failure,
                "nonfinite predicted estimate"};
    state_ = std::move(x);
    covariance_ = std::move(p);
    return {state_, covariance_, NumericalStatus::success, {}};
}
EstimatorResult KalmanFilter::correct(const Vector& y) {
    if ((model_.D.array() != 0).any())
        throw std::invalid_argument(
            "correct(y) requires zero direct feedthrough; use correct(y,u)");
    return correct(y, Vector::Zero(model_.B.cols()));
}
EstimatorResult KalmanFilter::correct(const Vector& y, const Vector& u) {
    if (y.size() != model_.C.rows() || !y.allFinite())
        throw std::invalid_argument("measurement dimension or values invalid");
    if (u.size() != model_.B.cols() || !u.allFinite())
        throw std::invalid_argument("input dimension or values invalid");
    return correct_estimate(state_, covariance_, model_.C, R_,
                            y - model_.C * state_ - model_.D * u);
}
void KalmanFilter::reset(Vector x, Matrix p) {
    if (x.size() != model_.A.rows() || !x.allFinite())
        throw std::invalid_argument("reset state dimension or values invalid");
    check_covariance(p, x.size(), "reset covariance");
    state_ = std::move(x);
    covariance_ = symm(p);
}
ExtendedKalmanFilter::ExtendedKalmanFilter(NonlinearDiscreteSystem system, Jacobian fj, Jacobian hj,
                                           Matrix q, Matrix r, Vector x, Matrix p)
    : system_(std::move(system)), transition_jacobian_(std::move(fj)),
      output_jacobian_(std::move(hj)), Q_(std::move(q)), R_(std::move(r)), state_(std::move(x)),
      covariance_(std::move(p)) {
    system_.validate();
    if (!transition_jacobian_ || (system_.output_dimension && !output_jacobian_))
        throw std::invalid_argument("EKF requires transition and output Jacobian callbacks");
    if (state_.size() != system_.state_dimension || !state_.allFinite())
        throw std::invalid_argument("EKF initial state dimension or values invalid");
    check_covariance(covariance_, state_.size(), "initial covariance");
    check_covariance(Q_, state_.size(), "process covariance");
    check_measurement_covariance(R_, system_.output_dimension);
    Q_ = symm(Q_);
    R_ = symm(R_);
    covariance_ = symm(covariance_);
}
EstimatorResult ExtendedKalmanFilter::predict(const Vector& u) {
    if (u.size() != system_.input_dimension || !u.allFinite())
        throw std::invalid_argument("EKF input dimension or values invalid");
    Vector x = system_.g(state_, u);
    Matrix F = transition_jacobian_(state_, u);
    if (x.size() != system_.state_dimension || !x.allFinite() || F.rows() != state_.size() ||
        F.cols() != state_.size() || !F.allFinite())
        throw std::invalid_argument(
            "transition or Jacobian callback returned invalid shape or values");
    Matrix p = predict_covariance(F, covariance_, Q_);
    if (!p.allFinite())
        return {state_, covariance_, NumericalStatus::numerical_failure,
                "nonfinite EKF prediction; estimate unchanged"};
    state_ = std::move(x);
    covariance_ = std::move(p);
    return {state_, covariance_, NumericalStatus::success, {}};
}
EstimatorResult ExtendedKalmanFilter::correct(const Vector& y, const Vector& u) {
    if (y.size() != system_.output_dimension || !y.allFinite())
        throw std::invalid_argument("EKF measurement dimension or values invalid");
    if (u.size() != system_.input_dimension || !u.allFinite())
        throw std::invalid_argument("EKF input dimension or values invalid");
    if (!y.size()) {
        return {state_, covariance_, NumericalStatus::success, {}};
    }
    Vector yhat = system_.h(state_, u);
    Matrix H = output_jacobian_(state_, u);
    if (yhat.size() != system_.output_dimension || !yhat.allFinite() ||
        H.rows() != system_.output_dimension || H.cols() != state_.size() || !H.allFinite())
        throw std::invalid_argument("output or Jacobian callback returned invalid shape or values");
    return correct_estimate(state_, covariance_, H, R_, y - yhat);
}
void ExtendedKalmanFilter::reset(Vector x, Matrix p) {
    if (x.size() != system_.state_dimension || !x.allFinite())
        throw std::invalid_argument("EKF reset state invalid");
    check_covariance(p, x.size(), "reset covariance");
    state_ = std::move(x);
    covariance_ = symm(p);
}
ContinuousDiscreteEkf::ContinuousDiscreteEkf(TimedContinuousSystem model,
                                             Matrix process_spectral_density,
                                             Matrix measurement_covariance, double initial_time,
                                             Vector initial_state, Matrix initial_covariance,
                                             Vector parameters)
    : model_(std::move(model)), spectral_density_(std::move(process_spectral_density)),
      measurement_covariance_(std::move(measurement_covariance)), time_(initial_time),
      state_(std::move(initial_state)), covariance_(std::move(initial_covariance)),
      parameters_(std::move(parameters)) {
    model_.validate();
    if (!std::isfinite(time_) || state_.size() != model_.state_dimension ||
        parameters_.size() != model_.parameter_dimension || !state_.allFinite() ||
        !parameters_.allFinite()) {
        throw std::invalid_argument(
            "Invalid initial continuous-discrete EKF state, time or parameters");
    }
    check_covariance(covariance_, state_.size(), "Initial covariance");
    check_covariance(spectral_density_, state_.size(), "Process spectral density");
    check_measurement_covariance(measurement_covariance_, model_.output_dimension);
    covariance_ = symm(covariance_);
    spectral_density_ = symm(spectral_density_);
    measurement_covariance_ = symm(measurement_covariance_);
}

TimedEkfResult ContinuousDiscreteEkf::predict_to(double time, const Vector& held_input,
                                                 const TimedOdeOptions& options) {
    if (held_input.size() != model_.input_dimension || !held_input.allFinite()) {
        throw std::invalid_argument("Invalid held input for EKF prediction");
    }
    const auto input = [&held_input](double) -> const Vector& { return held_input; };
    return predict_to_impl(time, input, options);
}

TimedEkfResult ContinuousDiscreteEkf::predict_to(double time, const TimedInput& input,
                                                 const TimedOdeOptions& options) {
    if (!std::isfinite(time) || time < time_ || !input) {
        throw std::invalid_argument("Prediction requires a finite nondecreasing time and input");
    }
    Vector evaluated_input;
    const auto input_reference = [&input, &evaluated_input](double stage_time) -> const Vector& {
        evaluated_input = input(stage_time);
        return evaluated_input;
    };
    return predict_to_impl(time, input_reference, options);
}

TimedEkfResult ContinuousDiscreteEkf::predict_to_impl(
    double time, const std::function<const Vector&(double)>& input,
    const TimedOdeOptions& options) {
    if (!std::isfinite(time) || time < time_ || !input) {
        throw std::invalid_argument("Prediction requires a finite nondecreasing time and input");
    }
    if (time == time_) {
        return {time_, {state_, covariance_, NumericalStatus::success, {}}, {}};
    }
    const Eigen::Index n = state_.size();
    Vector augmented(n + n * n);
    augmented.head(n) = state_;
    Eigen::Map<Matrix>(augmented.data() + n, n, n) = covariance_;
    TimedOperatingPoint point{time_, Vector(n), Vector(model_.input_dimension), parameters_};
    Matrix ap(n, n);
    const auto rhs = [&](double t, const Vector& q) {
        const Vector& control = input(t);
        if (control.size() != model_.input_dimension || !control.allFinite()) {
            throw std::invalid_argument("Invalid input callback value for EKF prediction");
        }
        point.time = t;
        point.state = q.head(n);
        point.input = control;
        const auto evaluated = detail::evaluate_model_state_jacobian(model_.dynamics, point);
        if (evaluated.value.size() != n) {
            throw std::invalid_argument("EKF dynamics dimension differs from estimate");
        }
        const Eigen::Map<const Matrix> p(q.data() + n, n, n);
        ap.noalias() = evaluated.state_jacobian * p;
        Vector derivative(q.size());
        derivative.head(n) = evaluated.value;
        Eigen::Map<Matrix>(derivative.data() + n, n, n) = ap + ap.transpose() + spectral_density_;
        return derivative;
    };
    const auto integrated =
        detail::integrate_dormand_prince_endpoint(rhs, augmented, time_, time, options);
    if (!integrated.complete() || integrated.reached_time != time) {
        const auto status =
            integrated.complete() ? NumericalStatus::tolerance_not_met : integrated.status;
        const auto message = integrated.complete()
                                 ? "Prediction stopped before the measurement time"
                                 : integrated.message;
        return {time_,
                {state_, covariance_, status, message},
                {},
                integrated.accepted_steps,
                integrated.rejected_steps};
    }
    Matrix predicted_covariance = symm(Eigen::Map<const Matrix>(integrated.state.data() + n, n, n));
    try {
        check_covariance(predicted_covariance, n, "Predicted covariance");
    } catch (const std::invalid_argument&) {
        return {time_,
                {state_, covariance_, NumericalStatus::numerical_failure,
                 "Integration returned an invalid predicted covariance"},
                {},
                integrated.accepted_steps,
                integrated.rejected_steps};
    }
    time_ = time;
    state_ = integrated.state.head(n);
    covariance_ = std::move(predicted_covariance);
    return {time_,
            {state_, covariance_, NumericalStatus::success, {}},
            {},
            integrated.accepted_steps,
            integrated.rejected_steps};
}

TimedEkfResult ContinuousDiscreteEkf::correct(double time, const Vector& measurement,
                                              const Vector& input) {
    if (!std::isfinite(time) || time != time_ || input.size() != model_.input_dimension ||
        !input.allFinite() || measurement.size() != model_.output_dimension ||
        !measurement.allFinite()) {
        throw std::invalid_argument(
            "Measurement must match the predicted time and model dimensions");
    }
    if (!measurement.size()) {
        return {time_, {state_, covariance_, NumericalStatus::success, {}}, {}};
    }
    const auto output = evaluate_model_jacobian(model_.output, {time_, state_, input, parameters_});
    if (output.value.size() != measurement.size()) {
        throw std::invalid_argument("Measurement callback does not match model output dimension");
    }
    std::optional<KalmanInnovation> diagnostics;
    // Repeated dense corrections benefit from persistent scratch at larger
    // state sizes. Small filters use a local workspace to avoid retained buffers.
    detail::EstimatorCorrectionWorkspace* correction_workspace =
        state_.size() >= persistent_correction_workspace_min_state_dimension
            ? &correction_workspace_
            : nullptr;
    auto update = correction_workspace
                      ? correct_estimate_with_workspace(
                            state_, covariance_, output.jacobian.state, measurement_covariance_,
                            measurement - output.value, &diagnostics, *correction_workspace)
                      : correct_estimate(state_, covariance_, output.jacobian.state,
                                         measurement_covariance_, measurement - output.value,
                                         &diagnostics);
    return {time_, std::move(update), std::move(diagnostics)};
}
} // namespace control_library
