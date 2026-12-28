#include <control_library/discretization.hpp>

#include "discretization_internal.hpp"
#include "positive_semidefinite.hpp"

#include <Eigen/Cholesky>
#include <unsupported/Eigen/MatrixFunctions>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace control_library {
namespace {

void validate_time(double sample_time) {
    if (!std::isfinite(sample_time) || sample_time <= 0) {
        throw std::invalid_argument("Sample time must be finite and positive");
    }
}

void restore_units(Matrix& average, double weight_scale, double interval) {
    int weight_exponent = 0;
    int interval_exponent = 0;
    const double weight_fraction = std::frexp(weight_scale, &weight_exponent);
    const double interval_fraction = std::frexp(interval, &interval_exponent);
    const double factor = weight_fraction * interval_fraction;
    for (Eigen::Index i = 0; i < average.size(); ++i) {
        const double value = average.data()[i];
        int value_exponent = 0;
        const double value_fraction = std::frexp(value, &value_exponent);
        average.data()[i] = std::ldexp(factor * value_fraction,
                                       weight_exponent + interval_exponent + value_exponent);
    }
}

// If F is exactly diagonal, each integral is independent. Compute
// w * expm1((a+b)*T)/(a+b) in its own units, without dividing a small
// covariance by an unrelated, potentially much larger variance.
double integrate_entry(double weight, double a, double b, double interval) {
    if (weight == 0.0)
        return 0.0;

    double rate = a + b;
    const bool doubled = !std::isfinite(rate);
    if (doubled)
        rate = 0.5 * a + 0.5 * b;
    const double exponent = (rate * interval) * (doubled ? 2.0 : 1.0);
    if (std::abs(exponent) <= std::numeric_limits<double>::epsilon())
        return weight * interval;

    // Separate the powers of two to avoid overflow in the intermediate
    // gain or product even when the final answer is finite.
    int ew = 0, er = 0, eg = 0;
    const double w = std::frexp(weight, &ew);
    const double r = std::frexp(rate, &er);
    double gain;
    if (exponent > 700.0) {
        // Here subtracting one cannot affect any significant bit. Four
        // factors cover the entire range recoverable with binary64 weights.
        const double root = std::exp(0.25 * exponent);
        if (!std::isfinite(root))
            throw std::overflow_error("Discretization integral is nonfinite");
        const double f = std::frexp(root, &eg);
        gain = (f * f) * (f * f);
        eg *= 4;
    } else {
        gain = std::frexp(std::expm1(exponent), &eg);
    }
    return std::ldexp(w * gain / r, ew + eg - er - static_cast<int>(doubled));
}

Matrix diagonal_integral(const Matrix& dynamics, const Matrix& weight, double interval,
                         const char* weight_name) {
    const Eigen::Index n = dynamics.rows();
    const bool diagonal = weight.isDiagonal(0.0);
    // For diagonal W, a finite, nonnegative diagonal is the complete PSD
    // test; no eigendecomposition is necessary. Validate coupled W as usual.
    if (!diagonal || !weight.diagonal().allFinite() || (weight.diagonal().array() < 0).any())
        detail::validate_positive_semidefinite(weight, weight_name);
    Matrix result = Matrix::Zero(n, n);
    for (Eigen::Index j = 0; j < n; ++j) {
        result(j, j) = integrate_entry(weight(j, j), dynamics(j, j), dynamics(j, j), interval);
        if (diagonal)
            continue;
        for (Eigen::Index i = 0; i < j; ++i) {
            const double a = weight(i, j), b = weight(j, i);
            const double mean = a == b ? a : 0.5 * a + 0.5 * b;
            result(i, j) = result(j, i) =
                integrate_entry(mean, dynamics(i, i), dynamics(j, j), interval);
        }
    }
    if (!result.allFinite())
        throw std::overflow_error("Discretization integral is nonfinite");
    return result;
}

// Integrate exp(F^T*s) W exp(F*s) over 0 <= s <= 1. For symmetric T,
// F^T*T + T*F needs just one matrix product. The term bound is
// ||W||max * (2*||F||1)^k / (k+1)!.
Matrix short_lyapunov_average(const Matrix& dynamics, const Matrix& weight) {
    const double bound = 2.0 * dynamics.cwiseAbs().colwise().sum().maxCoeff();
    constexpr double tolerance = std::numeric_limits<double>::epsilon() / 16.0;
    Matrix average = weight;
    Matrix term = weight;
    Matrix product(weight.rows(), weight.cols());
    double term_bound = bound / 2.0;
    for (int k = 1; term_bound > tolerance; ++k) {
        product.noalias() = (1.0 / (k + 1.0)) * (term * dynamics);
        term = product + product.transpose();
        average += term;
        term_bound *= bound / (k + 2.0);
    }
    return average;
}

bool supports_short_series(const Matrix& weight) {
    // The series has a normwise truncation bound. Require a spectral margin
    // in the globally normalized weight before relying on that bound.
    constexpr double margin = 1.0 / 64.0;
    if (weight.diagonal().minCoeff() <= margin) {
        return false;
    }
    const double lower_bound =
        (2.0 * weight.diagonal() - weight.cwiseAbs().colwise().sum().transpose()).minCoeff();
    if (lower_bound > margin) {
        return true;
    }
    Matrix shifted = weight;
    shifted.diagonal().array() -= margin;
    return Eigen::LLT<Matrix>(shifted).info() == Eigen::Success;
}

// Evaluate the integral on a short dimensionless interval, then double the
// interval with the semigroup law. This avoids exponentiating a long interval
// of the artificial unstable block -F^T in Van Loan's formulation.
Matrix exponential_integral(const Matrix& dynamics, const Matrix& weight, const char* weight_name,
                            double sample_time, Matrix* transition_out = nullptr) {
    const Eigen::Index n = dynamics.rows();
    if (dynamics.isDiagonal(0.0)) {
        if (transition_out) {
            transition_out->setZero(n, n);
            for (Eigen::Index i = 0; i < n; ++i) {
                const double value = std::exp(dynamics(i, i) * sample_time);
                if (!std::isfinite(value)) {
                    throw std::overflow_error("Discrete transition is nonfinite");
                }
                (*transition_out)(i, i) = value;
            }
        }
        return diagonal_integral(dynamics, weight, sample_time, weight_name);
    }
    const double weight_scale = detail::validate_positive_semidefinite(weight, weight_name);
    if (weight_scale == 0) {
        if (transition_out) {
            *transition_out = (dynamics * sample_time).exp();
            if (!transition_out->allFinite()) {
                throw std::overflow_error("Discrete transition is nonfinite");
            }
        }
        return Matrix::Zero(n, n);
    }
    const Matrix normalized_weight = weight / weight_scale;
    const Matrix symmetric_weight = 0.5 * normalized_weight + 0.5 * normalized_weight.transpose();
    const double largest = dynamics.cwiseAbs().maxCoeff();
    const double column_factor =
        dynamics.cwiseAbs().unaryExpr([largest](double value) { return value / largest; })
            .colwise().sum().maxCoeff();
    const double limit = 0.5 / column_factor;
    double short_time = sample_time;
    int doublings = 0;
    while (largest > limit / short_time) {
        short_time *= 0.5;
        ++doublings;
    }
    const Matrix scaled_dynamics = dynamics * short_time;
    Matrix transition;
    Matrix average;
    if (supports_short_series(symmetric_weight)) {
        average = short_lyapunov_average(scaled_dynamics, symmetric_weight);
        if (doublings > 0 || transition_out) {
            transition = scaled_dynamics.exp();
        }
    } else {
        Matrix block = Matrix::Zero(2 * n, 2 * n);
        block.topLeftCorner(n, n) = -scaled_dynamics.transpose();
        block.topRightCorner(n, n) = symmetric_weight;
        block.bottomRightCorner(n, n) = scaled_dynamics;
        const Matrix exponential = block.exp();
        if (!exponential.allFinite()) {
            throw std::overflow_error("Short-interval matrix exponential is nonfinite");
        }
        transition = exponential.bottomRightCorner(n, n);
        average.noalias() = transition.transpose() * exponential.topRightCorner(n, n);
    }
    if (!transition.allFinite() || !average.allFinite()) {
        throw std::overflow_error("Short-interval discretization is nonfinite");
    }
    for (int step = 0; step < doublings; ++step) {
        average = (0.5 * average + 0.5 * transition.transpose() * average * transition).eval();
        if (!average.allFinite()) {
            throw std::overflow_error("Discretization integral is nonfinite");
        }
        if (step + 1 < doublings || transition_out) {
            transition = (transition * transition).eval();
            if (!transition.allFinite()) {
                throw std::overflow_error("Intermediate transition is nonfinite");
            }
        }
    }
    if (transition_out) {
        *transition_out = std::move(transition);
    }
    average = (0.5 * average + 0.5 * average.transpose()).eval();
    restore_units(average, weight_scale, sample_time);
    if (!average.allFinite()) {
        throw std::overflow_error("Discretization integral is nonfinite after rescaling");
    }
    return average;
}

} // namespace

namespace detail {

SampledLqrData discretize_zoh_and_cost(const ContinuousStateSpace& model,
                                       const ContinuousQuadraticCost& cost, double sample_time) {
    validate(model);
    validate_time(sample_time);
    const Eigen::Index states = model.A.rows();
    const Eigen::Index inputs = model.B.cols();
    if (cost.Q.rows() != states || cost.Q.cols() != states || cost.N.rows() != states ||
        cost.N.cols() != inputs || cost.R.rows() != inputs || cost.R.cols() != inputs) {
        throw std::invalid_argument("Invalid quadratic running-cost dimensions");
    }
    Matrix running_cost(states + inputs, states + inputs);
    running_cost.topLeftCorner(states, states) = cost.Q;
    running_cost.topRightCorner(states, inputs) = cost.N;
    running_cost.bottomLeftCorner(inputs, states) = cost.N.transpose();
    running_cost.bottomRightCorner(inputs, inputs) = cost.R;

    Matrix held_dynamics = Matrix::Zero(states + inputs, states + inputs);
    held_dynamics.topLeftCorner(states, states) = model.A;
    held_dynamics.topRightCorner(states, inputs) = model.B;
    Matrix transition;
    const Matrix integrated = exponential_integral(held_dynamics, running_cost,
                                                   "Quadratic running cost", sample_time,
                                                   &transition);
    DiscreteStateSpace sampled{transition.topLeftCorner(states, states),
                               transition.topRightCorner(states, inputs), model.C, model.D,
                               sample_time};
    validate(sampled);
    DiscreteQuadraticCost discrete_cost{integrated.topLeftCorner(states, states),
                                        integrated.topRightCorner(states, inputs),
                                        integrated.bottomRightCorner(inputs, inputs)};
    return {std::move(sampled), std::move(discrete_cost)};
}

} // namespace detail

Matrix discretize_process_noise_covariance(const ContinuousStateSpace& model,
                                           const Matrix& spectral_density, double sample_time) {
    validate(model);
    validate_time(sample_time);
    if (spectral_density.rows() != model.A.rows() || spectral_density.cols() != model.A.cols()) {
        throw std::invalid_argument("Noise spectral density must have the state dimensions");
    }
    return exponential_integral(model.A.transpose(), spectral_density, "Noise spectral density",
                                sample_time);
}

DiscreteQuadraticCost discretize_quadratic_cost(const ContinuousStateSpace& model,
                                                const ContinuousQuadraticCost& cost,
                                                double sample_time) {
    validate(model);
    validate_time(sample_time);
    const Eigen::Index n = model.A.rows();
    const Eigen::Index m = model.B.cols();
    if (cost.Q.rows() != n || cost.Q.cols() != n || cost.N.rows() != n || cost.N.cols() != m ||
        cost.R.rows() != m || cost.R.cols() != m) {
        throw std::invalid_argument("Invalid quadratic running-cost dimensions");
    }
    Matrix running_cost(n + m, n + m);
    running_cost.topLeftCorner(n, n) = cost.Q;
    running_cost.topRightCorner(n, m) = cost.N;
    running_cost.bottomLeftCorner(m, n) = cost.N.transpose();
    running_cost.bottomRightCorner(m, m) = cost.R;

    Matrix held_dynamics = Matrix::Zero(n + m, n + m);
    held_dynamics.topLeftCorner(n, n) = model.A;
    held_dynamics.topRightCorner(n, m) = model.B;
    const Matrix integrated =
        exponential_integral(held_dynamics, running_cost, "Quadratic running cost", sample_time);

    return {integrated.topLeftCorner(n, n), integrated.topRightCorner(n, m),
            integrated.bottomRightCorner(m, m)};
}

} // namespace control_library
