#include <control_library/frequency_robustness.hpp>

#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace control_library {
namespace {
constexpr double pi = 3.14159265358979323846;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

void validate_grid(const Vector& grid) {
    require(grid.size() > 0 && grid.allFinite() && grid(0) >= 0,
            "Frequency grid must be nonempty, finite and nonnegative");
    for (Eigen::Index k = 1; k < grid.size(); ++k) {
        require(grid(k) > grid(k - 1), "Frequency grid must be strictly increasing");
    }
}

double gain_margin(double magnitude) {
    const double margin = 1 / magnitude;
    if (!std::isfinite(margin)) {
        throw std::overflow_error("Gain margin is out of range");
    }
    return margin;
}

double margin_phase(double phase) {
    return std::remainder(phase + pi, 2 * pi);
}

void append_crossing(std::vector<FrequencyCrossover>& crossings, double frequency, double margin) {
    if (crossings.empty() || crossings.back().angular_frequency != frequency) {
        crossings.push_back({frequency, margin});
    }
}

// Interpolate magnitude and the shortest local phase arc. A sampled zero has
// no defined phase, so it cannot delimit a phase interpolation interval.
void siso_crossings(const Vector& grid, const std::vector<ComplexMatrix>& loop,
                    FrequencyRobustnessResult& result) {
    for (Eigen::Index k = 0; k < grid.size(); ++k) {
        const Complex a = loop[static_cast<std::size_t>(k)](0, 0);
        const double ma = std::abs(a);
        if (!std::isfinite(ma)) {
            throw std::overflow_error("Loop magnitude is out of range");
        }
        if (ma == 1) {
            const bool flat_before = k > 0 && std::abs(loop[static_cast<std::size_t>(k - 1)](0, 0)) == 1;
            const bool flat_after = k + 1 < grid.size() &&
                                    std::abs(loop[static_cast<std::size_t>(k + 1)](0, 0)) == 1;
            if (!flat_before && !flat_after) {
                append_crossing(result.gain_crossovers, grid(k), margin_phase(std::arg(a)));
            }
        }
        if (a.imag() == 0 && a.real() < 0) {
            const auto on_axis = [&](Eigen::Index i) {
                const Complex z = loop[static_cast<std::size_t>(i)](0, 0);
                return z.imag() == 0 && z.real() < 0;
            };
            if (!(k > 0 && on_axis(k - 1)) && !(k + 1 < grid.size() && on_axis(k + 1))) {
                append_crossing(result.phase_crossovers, grid(k), gain_margin(ma));
            }
        }
        if (k + 1 == grid.size()) {
            continue;
        }
        const Complex b = loop[static_cast<std::size_t>(k + 1)](0, 0);
        const double mb = std::abs(b);
        if (!std::isfinite(mb)) {
            throw std::overflow_error("Loop magnitude is out of range");
        }
        if (ma == 0 || mb == 0) {
            continue;
        }
        const double pa = std::arg(a);
        const double dp = std::remainder(std::arg(b) - pa, 2 * pi);
        if ((ma < 1 && mb > 1) || (ma > 1 && mb < 1)) {
            const double t = (1 - ma) / (mb - ma);
            append_crossing(result.gain_crossovers, grid(k) + t * (grid(k + 1) - grid(k)),
                            margin_phase(pa + t * dp));
        }
        // Endpoints on the negative real axis are handled above.
        if (dp != 0 && !(a.imag() == 0 && a.real() < 0) &&
            !(b.imag() == 0 && b.real() < 0)) {
            const double low = std::min(pa, pa + dp);
            const double target = pi + 2 * pi * std::ceil((low - pi) / (2 * pi));
            const double t = (target - pa) / dp;
            if (t > 0 && t < 1) {
                const double magnitude = (1 - t) * ma + t * mb;
                append_crossing(result.phase_crossovers, grid(k) + t * (grid(k + 1) - grid(k)),
                                gain_margin(magnitude));
            }
        }
    }
}

double scaled_slack(const Matrix& supply, const Matrix& dynamics, const Matrix& output) {
    const double scale = std::max({supply.cwiseAbs().maxCoeff(), dynamics.cwiseAbs().maxCoeff(),
                                   output.cwiseAbs().maxCoeff()});
    if (!(scale > 0.0) || !supply.allFinite() || !dynamics.allFinite() || !output.allFinite()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const Matrix defect = supply / scale - dynamics / scale - output / scale;
    const Eigen::SelfAdjointEigenSolver<Matrix> eig(defect, Eigen::EigenvaluesOnly);
    if (eig.info() != Eigen::Success || !eig.eigenvalues().allFinite()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return eig.eigenvalues().minCoeff();
}

template <typename Model>
LoopRobustnessCertificate certify(const Model& loop, const Matrix& storage, double gain_bound,
                                  LoopPerturbation perturbation, bool discrete) {
    validate(loop);
    const Eigen::Index n = loop.A.rows(), m = loop.B.cols();
    require(m > 0 && loop.C.rows() == m, "Loop model must be nonempty and square");
    require(storage.rows() == n && storage.cols() == n && storage.allFinite() &&
                storage.isApprox(storage.transpose(), 1e-13),
            "Storage must be finite and symmetric with the loop state dimensions");
    require(gain_bound > 0.0 && std::isfinite(gain_bound), "Gain bound must be positive and finite");
    require(perturbation == LoopPerturbation::additive ||
                perturbation == LoopPerturbation::output_multiplicative,
            "Invalid loop perturbation type");

    LoopRobustnessCertificate result;
    const Matrix identity = Matrix::Identity(m, m);
    const Matrix direct = identity + loop.D;
    const Eigen::FullPivLU<Matrix> factor(direct);
    if (!factor.isInvertible()) {
        return result;
    }
    const Matrix inverse = factor.solve(identity);
    const Matrix solved_output = factor.solve(loop.C);
    const double tolerance = 64.0 * std::numeric_limits<double>::epsilon() * (n + m);
    if (!inverse.allFinite() || !solved_output.allFinite() ||
        !(factor.rcond() > tolerance) ||
        !((direct * inverse - identity).cwiseAbs().maxCoeff() <= tolerance)) {
        result.status = NumericalStatus::numerical_failure;
        return result;
    }
    const Matrix physical_storage = (0.5 * storage + 0.5 * storage.transpose()).eval();
    const Matrix zero = Matrix::Zero(n, n);
    const double storage_margin = scaled_slack(physical_storage, zero, zero);
    if (!std::isfinite(storage_margin)) {
        result.status = NumericalStatus::numerical_failure;
        return result;
    }
    result.minimum_scaled_eigenvalue = storage_margin;
    if (storage_margin <= tolerance) {
        return result;
    }

    // Scale the exogenous input by the reciprocal gain before forming the supply rate.
    const auto normalize = [gain_bound](double value) { return value / gain_bound; };
    const Matrix input_to_state = loop.B * inverse;
    Matrix equations(n, n + m), performance(m, n + m);
    equations << loop.A - loop.B * solved_output, input_to_state.unaryExpr(normalize);
    if (perturbation == LoopPerturbation::additive) {
        performance << -solved_output, inverse.unaryExpr(normalize);
    } else {
        performance << solved_output, (identity - inverse).unaryExpr(normalize);
    }
    Matrix supply = Matrix::Zero(n + m, n + m);
    supply.diagonal().tail(m).setOnes();
    Matrix dynamics;
    if (discrete) {
        supply.topLeftCorner(n, n) = physical_storage;
        dynamics = equations.transpose() * physical_storage * equations;
    } else {
        Matrix rate = Matrix::Zero(n + m, n + m);
        rate.topRows(n).noalias() = physical_storage * equations;
        dynamics = rate + rate.transpose();
    }
    const double dissipation_margin = scaled_slack(supply, dynamics, performance.transpose() * performance);
    if (!std::isfinite(dissipation_margin)) {
        result.status = NumericalStatus::numerical_failure;
        return result;
    }
    result.minimum_scaled_eigenvalue = std::min(storage_margin, dissipation_margin);
    if (dissipation_margin > tolerance) {
        result.status = NumericalStatus::success;
        result.perturbation_radius = std::nextafter(1.0 / gain_bound, 0.0);
    }
    return result;
}
} // namespace

FrequencyRobustnessResult analyze_frequency_robustness(
    const Vector& angular_frequencies, const std::vector<ComplexMatrix>& loop_response,
    double relative_singular_tolerance) {
    validate_grid(angular_frequencies);
    require(std::isfinite(relative_singular_tolerance), "Singular tolerance must be finite");
    require(loop_response.size() == static_cast<std::size_t>(angular_frequencies.size()),
            "One loop matrix is required per frequency");
    const Eigen::Index n = loop_response.front().rows();
    require(n > 0 && loop_response.front().cols() == n, "Loop matrices must be nonempty and square");
    const double tolerance = relative_singular_tolerance < 0
                                 ? std::numeric_limits<double>::epsilon() * n
                                 : relative_singular_tolerance;
    FrequencyRobustnessResult result;
    result.points.reserve(loop_response.size());
    const ComplexMatrix identity = ComplexMatrix::Identity(n, n);
    for (Eigen::Index k = 0; k < angular_frequencies.size(); ++k) {
        const ComplexMatrix& loop = loop_response[static_cast<std::size_t>(k)];
        require(loop.rows() == n && loop.cols() == n && loop.allFinite(),
                "Loop matrices must have consistent square dimensions and finite entries");
        const ComplexMatrix difference = identity + loop;
        const double scale = 1 + loop.stableNorm();
        if (!difference.allFinite() || !std::isfinite(scale)) {
            throw std::overflow_error("Return difference scale is out of range");
        }
        FrequencyRobustnessPoint point;
        point.angular_frequency = angular_frequencies(k);
        Eigen::JacobiSVD<ComplexMatrix> svd;
        if (n == 1) {
            point.return_difference_min = point.return_difference_max = std::abs(difference(0, 0));
        } else {
            svd.compute(difference, Eigen::ComputeFullU | Eigen::ComputeFullV);
            if (svd.info() != Eigen::Success) {
                throw std::overflow_error("Return difference SVD failed");
            }
            point.return_difference_min = svd.singularValues()(n - 1);
            point.return_difference_max = svd.singularValues()(0);
        }
        if (!std::isfinite(point.return_difference_min) ||
            !std::isfinite(point.return_difference_max)) {
            throw std::overflow_error("Return difference singular values are out of range");
        }
        point.singular = tolerance == 0.0 ? point.return_difference_min == 0.0
                                          : point.return_difference_min / scale <= tolerance;
        if (!point.singular) {
            point.sensitivity_max = 1.0 / point.return_difference_min;
            if (n == 1) {
                point.complementary_sensitivity_max = std::abs(loop(0, 0)) / point.return_difference_min;
            } else {
                // Avoid multiplying a large nonnormal L by S. For small L, use L*S to
                // preserve the small complementary sensitivity without subtracting from I.
                const ComplexMatrix sensitivity = svd.matrixV() *
                    svd.singularValues().cwiseInverse().asDiagonal() * svd.matrixU().adjoint();
                ComplexMatrix complementary;
                if (scale >= 2.0) {
                    complementary = identity - sensitivity;
                } else {
                    complementary.noalias() = loop * sensitivity;
                }
                if (!complementary.allFinite()) {
                    throw std::overflow_error("Complementary sensitivity is out of range");
                }
                const Eigen::JacobiSVD<ComplexMatrix> t_svd(complementary);
                if (t_svd.info() != Eigen::Success) {
                    throw std::overflow_error("Complementary sensitivity SVD failed");
                }
                point.complementary_sensitivity_max = t_svd.singularValues()(0);
            }
            if (!std::isfinite(point.sensitivity_max) ||
                !std::isfinite(point.complementary_sensitivity_max)) {
                throw std::overflow_error("Sensitivity singular values are out of range");
            }
        }
        result.peak_sensitivity = std::max(result.peak_sensitivity, point.sensitivity_max);
        result.peak_complementary_sensitivity =
            std::max(result.peak_complementary_sensitivity, point.complementary_sensitivity_max);
        result.minimum_return_difference =
            std::min(result.minimum_return_difference, point.return_difference_min);
        result.points.push_back(point);
    }
    if (n == 1) {
        siso_crossings(angular_frequencies, loop_response, result);
    }
    return result;
}

FrequencyRobustnessResult analyze_frequency_robustness(
    const ContinuousStateSpace& loop, const Vector& angular_frequencies,
    double relative_singular_tolerance) {
    validate_grid(angular_frequencies);
    validate(loop);
    require(loop.C.rows() == loop.B.cols(), "Loop model must be square");
    return analyze_frequency_robustness(angular_frequencies, frequency_response(loop, angular_frequencies),
                                        relative_singular_tolerance);
}

FrequencyRobustnessResult analyze_frequency_robustness(
    const DiscreteStateSpace& loop, const Vector& angular_frequencies,
    double relative_singular_tolerance) {
    validate_grid(angular_frequencies);
    validate(loop);
    require(loop.C.rows() == loop.B.cols(), "Loop model must be square");
    require(angular_frequencies(angular_frequencies.size() - 1) <= pi / loop.sample_time,
            "Discrete frequencies must lie in the Nyquist interval");
    return analyze_frequency_robustness(angular_frequencies, frequency_response(loop, angular_frequencies),
                                        relative_singular_tolerance);
}

LoopRobustnessCertificate certify_loop_robustness(
    const ContinuousStateSpace& loop, const Matrix& storage, double gain_bound,
    LoopPerturbation perturbation) {
    return certify(loop, storage, gain_bound, perturbation, false);
}

LoopRobustnessCertificate certify_loop_robustness(
    const DiscreteStateSpace& loop, const Matrix& storage, double gain_bound,
    LoopPerturbation perturbation) {
    return certify(loop, storage, gain_bound, perturbation, true);
}

} // namespace control_library

