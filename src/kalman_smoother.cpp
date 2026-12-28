#include <control_library/kalman_smoother.hpp>

#include "positive_semidefinite.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>

#include <limits>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {

void check_covariance(const Matrix& covariance, Eigen::Index n, const std::string& label) {
    if (covariance.rows() != n || covariance.cols() != n) {
        throw std::invalid_argument(label + " has the wrong dimensions");
    }
    detail::validate_positive_semidefinite(covariance, label.c_str());
}

void validate_record(const std::vector<EstimatorResult>& filtered,
                     const std::vector<RtsInterval>& intervals) {
    if (filtered.empty() || intervals.size() != filtered.size() - 1) {
        throw std::invalid_argument("RTS requires T >= 1 estimates and T-1 intervals");
    }
    const Eigen::Index n = filtered.front().state.size();
    for (std::size_t k = 0; k < filtered.size(); ++k) {
        const auto& estimate = filtered[k];
        const std::string label = "RTS filtered node " + std::to_string(k);
        if (!estimate.complete() || n == 0 || estimate.state.size() != n ||
            !estimate.state.allFinite()) {
            throw std::invalid_argument(label + " needs a successful, finite state");
        }
        check_covariance(estimate.covariance, n, label + " covariance");
    }
    for (std::size_t k = 0; k < intervals.size(); ++k) {
        const auto& link = intervals[k];
        const std::string label = "RTS interval " + std::to_string(k);
        if (link.transition.rows() != n || link.transition.cols() != n ||
            !link.transition.allFinite() ||
            (link.offset.size() != 0 && link.offset.size() != n) || !link.offset.allFinite()) {
            throw std::invalid_argument(label + " has an invalid transition or offset");
        }
        check_covariance(link.process_covariance, n, label + " process covariance");
    }
}

void symmetrize(Matrix& value) {
    for (Eigen::Index j = 0; j < value.cols(); ++j) {
        for (Eigen::Index i = 0; i < j; ++i) {
            if (value(i, j) != value(j, i)) {
                const double mean = 0.5 * value(i, j) + 0.5 * value(j, i);
                value(i, j) = value(j, i) = mean;
            }
        }
    }
}

RtsResult failure(std::size_t k, const char* message) {
    return {{}, {}, NumericalStatus::numerical_failure,
            "RTS interval " + std::to_string(k) + ": " + message, k};
}

// Standard linear Gaussian corrections cannot increase uncertainty in any
// direction. Check this in forecast units, not against one global variance.
bool consistent_update(const Matrix& normalized, const Matrix& posterior, const Vector& scale) {
    const Matrix decrease = normalized - scale.asDiagonal() * posterior * scale.asDiagonal();
    if (!decrease.allFinite()) {
        return false;
    }
    const Eigen::SelfAdjointEigenSolver<Matrix> eig(decrease, Eigen::EigenvaluesOnly);
    return eig.info() == Eigen::Success && eig.eigenvalues().allFinite() &&
           eig.eigenvalues().minCoeff() >= -1e-10;
}

} // namespace

RtsResult smooth_rts(const std::vector<EstimatorResult>& filtered,
                     const std::vector<RtsInterval>& intervals) {
    validate_record(filtered, intervals);
    RtsResult result;
    result.smoothed = filtered;
    for (auto& estimate : result.smoothed) {
        symmetrize(estimate.covariance);
    }
    result.lag_one_covariances.resize(intervals.size());

    const Eigen::Index n = filtered.front().state.size();
    for (std::size_t end = intervals.size(); end > 0; --end) {
        const std::size_t k = end - 1;
        const auto& link = intervals[k];
        auto& current = result.smoothed[k]; // Still the filtered estimate.
        const auto& next = result.smoothed[end];
        const Matrix& f = link.transition;
        Matrix q = link.process_covariance;
        symmetrize(q);

        if (f.isDiagonal(0.0) && current.covariance.isDiagonal(0.0) && q.isDiagonal(0.0) &&
            filtered[end].covariance.isDiagonal(0.0) && next.covariance.isDiagonal(0.0)) {
            const bool zero_noise = (q.diagonal().array() == 0.0).all();
            Vector smoothed_state(n);
            Matrix covariance = Matrix::Zero(n, n);
            Matrix lag = Matrix::Zero(n, n);
            for (Eigen::Index i = 0; i < n; ++i) {
                const double a = f(i, i);
                const double prior = current.covariance(i, i);
                const double noise = q(i, i);
                const double offset = link.offset.size() == 0 ? 0.0 : link.offset(i);
                const double prediction = a * current.state(i) + offset;
                const double transition_covariance = a * prior;
                const double forecast = transition_covariance * a + noise;
                if (!std::isfinite(prediction) || !std::isfinite(forecast) || forecast <= 0.0) {
                    return failure(k, "nonfinite prediction or nonpositive forecast variance");
                }
                const double scale = 1.0 / std::sqrt(forecast);
                const double normalized_forecast = (scale * forecast) * scale;
                const double normalized_filtered = (scale * filtered[end].covariance(i, i)) * scale;
                if (!std::isfinite(normalized_forecast) || !std::isfinite(normalized_filtered) ||
                    normalized_forecast - normalized_filtered < -1e-10) {
                    return failure(k, "filtered covariance exceeds forecast");
                }
                const double gain = transition_covariance / forecast;
                const double cross_covariance = gain * next.covariance(i, i);
                double smoothed_variance = cross_covariance * gain;
                if (!zero_noise) {
                    const double left = 1.0 - gain * a;
                    smoothed_variance += left * prior * left + gain * noise * gain;
                }
                smoothed_state(i) = current.state(i) + gain * (next.state(i) - prediction);
                covariance(i, i) = smoothed_variance;
                lag(i, i) = cross_covariance;
                if (!std::isfinite(gain) || !std::isfinite(smoothed_variance) ||
                    smoothed_variance < 0.0 || !std::isfinite(cross_covariance)) {
                    return failure(k, "nonfinite smoothed state or cross-covariance");
                }
            }
            if (!smoothed_state.allFinite()) {
                return failure(k, "nonfinite smoothed state or cross-covariance");
            }
            current.state = std::move(smoothed_state);
            current.covariance = std::move(covariance);
            result.lag_one_covariances[k] = std::move(lag);
            continue;
        }

        Vector prediction = f * current.state;
        if (link.offset.size() != 0) {
            prediction += link.offset;
        }
        const Matrix fp = f * current.covariance;
        Matrix forecast = fp * f.transpose() + q;
        symmetrize(forecast);
        if (!prediction.allFinite() || !forecast.allFinite() ||
            (forecast.diagonal().array() <= 0.0).any()) {
            return failure(k, "nonfinite prediction or nonpositive forecast variance");
        }

        // If D scales each forecast standard deviation to one, solve
        // (D P_pred D) Z = D F P_filtered, then G = Z' D. No explicit inverse.
        const Vector scale = forecast.diagonal().cwiseSqrt().cwiseInverse();
        Matrix normalized = scale.asDiagonal() * forecast * scale.asDiagonal();
        symmetrize(normalized);
        if (!normalized.allFinite()) {
            return failure(k, "nonfinite scaled forecast");
        }
        Matrix gain(n, n);
        if (forecast.isDiagonal(0.0)) {
            // Direct division avoids squaring a rounded square root, in
            // particular for independent random walks with very small noise.
            for (Eigen::Index j = 0; j < n; ++j) {
                gain.col(j) = fp.row(j).transpose() / forecast(j, j);
            }
        } else {
            const Eigen::LLT<Matrix> factor(normalized);
            const double pivot_floor =
                64.0 * std::numeric_limits<double>::epsilon() * static_cast<double>(n);
            if (factor.info() != Eigen::Success ||
                factor.matrixLLT().diagonal().array().square().minCoeff() <= pivot_floor) {
                return failure(k, "singular or ill-conditioned forecast");
            }
            gain = factor.solve(scale.asDiagonal() * fp).transpose() * scale.asDiagonal();
        }
        if (!gain.allFinite()) {
            return failure(k, "nonfinite smoothing gain");
        }
        if (!consistent_update(normalized, filtered[end].covariance, scale)) {
            return failure(k, "filtered covariance exceeds forecast");
        }

        // Form the conditional covariance in Joseph form. Subtracting nearly
        // equal covariances loses information after a precise measurement.
        Matrix& lag = result.lag_one_covariances[k];
        lag.noalias() = gain * next.covariance;
        Matrix covariance = lag * gain.transpose();
        // If Q is exactly zero and the forecast is positive definite, F is
        // invertible. The conditional covariance is exactly zero; evaluating
        // (I-GF) P (I-GF)' would add a spurious variance of order eps^2 P.
        if (!q.isZero(0.0)) {
            const Matrix left = Matrix::Identity(n, n) - gain * f;
            covariance.noalias() += left * current.covariance * left.transpose();
            covariance.noalias() += gain * q * gain.transpose();
        }
        symmetrize(covariance);
        current.state.noalias() += gain * (next.state - prediction);
        if (!current.state.allFinite() || !lag.allFinite()) {
            return failure(k, "nonfinite smoothed state or cross-covariance");
        }
        try {
            detail::validate_positive_semidefinite(covariance, "RTS smoothed covariance");
        } catch (const std::invalid_argument&) {
            return failure(k, "invalid smoothed covariance");
        }
        current.covariance = std::move(covariance);
    }
    return result;
}

} // namespace control_library
