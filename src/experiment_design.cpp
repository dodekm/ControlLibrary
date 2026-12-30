#include <control_library/experiment_design.hpp>

#include "quadratic_cost_accumulator.hpp"
#include "covariance_boundary.hpp"

#include <Eigen/Cholesky>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {

namespace {

// Multiply by a parameter scale and divide by a standard deviation without
// rounding the intermediate product to zero or infinity.
double scaled_sensitivity(double value, double scale, double deviation) {
    int value_exponent = 0, scale_exponent = 0, deviation_exponent = 0;
    const double value_fraction = std::frexp(value, &value_exponent);
    const double scale_fraction = std::frexp(scale, &scale_exponent);
    const double deviation_fraction = std::frexp(deviation, &deviation_exponent);
    return std::scalbn(value_fraction * scale_fraction / deviation_fraction,
                       value_exponent + scale_exponent - deviation_exponent);
}

void standardize_sensitivities(Matrix& whitened, const Matrix& output_jacobian,
                               const Vector& scales, const Vector& deviations) {
    constexpr double normal_min = std::numeric_limits<double>::min();
    for (Eigen::Index j = 0; j < whitened.cols(); ++j) {
        auto column = whitened.col(j);
        if (column.allFinite() &&
            !((column.array().abs() < normal_min) &&
              (output_jacobian.col(j).array() != 0.0)).any()) {
            column.array() /= deviations.array();
            continue;
        }
        for (Eigen::Index i = 0; i < column.size(); ++i) {
            if (output_jacobian(i, j) != 0.0 &&
                (!std::isfinite(column(i)) || std::abs(column(i)) < normal_min)) {
                column(i) = scaled_sensitivity(output_jacobian(i, j), scales(j), deviations(i));
            } else {
                column(i) /= deviations(i);
            }
        }
    }
}

namespace covariance_boundary=detail::covariance_boundary;

void guarded_covariance_whitening(const Matrix& covariance,const Matrix& jacobian,
                                  const Vector& scales,Matrix& rhs) {
    if (covariance!=covariance.transpose())
        throw std::invalid_argument("Near-singular observation covariance symmetry is numerically unresolved");
    auto binary=covariance_boundary::reversible_covariance_units(covariance);
    if(!binary)
        throw std::invalid_argument("Observation covariance positive definiteness is numerically unresolved");
    const auto& normalized=binary->normalized;
    const auto& units=binary->units;
    const auto m=normalized.rows();
    // Redo sensitivity scaling using the same exact power-of-two units.
    rhs=jacobian*scales.asDiagonal();
    standardize_sensitivities(rhs,jacobian,scales,units);
    if (m<=3) {
        covariance_boundary::exact_small_covariance_whitening(normalized,rhs);
        return;
    }
    // For larger covariances a rounded near-zero Cholesky pivot is not a
    // proof of strict positive definiteness or of mathematical singularity.
    Eigen::LLT<Matrix> factor(normalized);
    if (!covariance_boundary::resolved_covariance_pivots(factor,normalized.diagonal()))
        throw std::invalid_argument("Observation covariance positive definiteness is numerically unresolved");
    if (!rhs.allFinite())
        throw std::overflow_error("Near-singular whitened sensitivities are not representable");
    factor.matrixL().solveInPlace(rhs);
}

// An ordinary binary64 dot product can lose tiny products during accumulation.
// Recompute the affected small Gram entries from exact binary products, so a
// representable sum of individually-underflowing products is not lost.
void recover_small_information(const Matrix& whitened, Matrix& information) {
    constexpr double smallest_normal_product_root = 0x1p-511;
    constexpr double normal_min = std::numeric_limits<double>::min();
    std::vector<bool> small_columns;
    for (Eigen::Index j = 0; j < whitened.cols(); ++j) {
        const auto magnitude = whitened.col(j).array().abs();
        if (((magnitude > 0.0) && (magnitude < smallest_normal_product_root)).any()) {
            if (small_columns.empty()) {
                small_columns.resize(static_cast<std::size_t>(whitened.cols()), false);
            }
            small_columns[static_cast<std::size_t>(j)] = true;
        }
    }
    if (small_columns.empty()) {
        return;
    }
    for (Eigen::Index j = 0; j < whitened.cols(); ++j) {
        for (Eigen::Index k = 0; k <= j; ++k) {
            if ((!small_columns[static_cast<std::size_t>(j)] &&
                 !small_columns[static_cast<std::size_t>(k)]) ||
                (std::abs(information(j, k)) >= normal_min &&
                 std::abs(information(k, j)) >= normal_min)) {
                continue;
            }
            detail::QuadraticCostAccumulator sum;
            for (Eigen::Index i = 0; i < whitened.rows(); ++i) {
                if (whitened(i, j) != 0.0 && whitened(i, k) != 0.0) {
                    sum.add(detail::QuadraticCostAccumulator::split(whitened(i, j)),
                            detail::QuadraticCostAccumulator::split(whitened(i, k)), 1.0, false);
                }
            }
            information(j, k) = information(k, j) = sum.finish();
        }
    }
}

struct EquilibratedTallFactor {
    Matrix upper;
    std::vector<Eigen::Index> original_columns;
};

std::optional<EquilibratedTallFactor> equilibrated_tall_factor(const Matrix& whitened) {
    const Eigen::Index n = whitened.cols();
    if (whitened.rows() <= n || n < 2) {
        return std::nullopt;
    }
    double largest = 0.0;
    double smallest = std::numeric_limits<double>::infinity();
    for (Eigen::Index j = 0; j < n; ++j) {
        const double magnitude = whitened.col(j).cwiseAbs().maxCoeff();
        if (magnitude > 0.0) {
            largest = std::max(largest, magnitude);
            smallest = std::min(smallest, magnitude);
        }
    }
    // A globally scaled QR can lose the squared norms of such small columns.
    // Normal-range or square/wide SVDs keep their existing evaluation path.
    if (largest == 0.0 || smallest / largest >= 0x1p-511) {
        return std::nullopt;
    }

    std::vector<Eigen::Index> order(static_cast<std::size_t>(n));
    std::iota(order.begin(), order.end(), Eigen::Index{0});
    const Vector maxima = whitened.cwiseAbs().colwise().maxCoeff().transpose();
    std::stable_sort(order.begin(), order.end(),
                     [&](Eigen::Index a, Eigen::Index b) { return maxima(a) > maxima(b); });
    std::vector<int> exponents(static_cast<std::size_t>(n), 0);
    Matrix normalized(whitened.rows(), n);
    for (Eigen::Index j = 0; j < n; ++j) {
        const auto index = static_cast<std::size_t>(j);
        const Eigen::Index original = order[index];
        const double magnitude = maxima(original);
        const int exponent = magnitude > 0.0 ? std::ilogb(magnitude) : 0;
        exponents[index] = exponent;
        for (Eigen::Index i = 0; i < whitened.rows(); ++i) {
            const double value = whitened(i, original);
            const double scaled = std::scalbn(value, -exponent);
            if (std::scalbn(scaled, exponent) != value) {
                return std::nullopt;
            }
            normalized(i, j) = scaled;
        }
    }

    // With A*P = B*D and B = Q*R, A*P = Q*(R*D). Undo the column scaling
    // on the triangular factor, not on its singular values. Q is orthogonal,
    // so the restored square factor has A's singular values.
    const Eigen::HouseholderQR<Matrix> qr(normalized);
    Matrix upper = qr.matrixQR().topLeftCorner(n, n).triangularView<Eigen::Upper>();
    for (Eigen::Index j = 0; j < n; ++j) {
        const int exponent = exponents[static_cast<std::size_t>(j)];
        for (Eigen::Index i = 0; i <= j; ++i) {
            const double value = upper(i, j);
            const double restored = std::scalbn(value, exponent);
            if (!std::isfinite(restored) || std::scalbn(restored, -exponent) != value) {
                return std::nullopt;
            }
            upper(i, j) = restored;
        }
    }
    return EquilibratedTallFactor{std::move(upper), std::move(order)};
}

} // namespace

ParameterInformation analyze_parameter_information(const Matrix& output_jacobian,
                                                   const ParameterInformationOptions& options) {
    const auto m = output_jacobian.rows();
    const auto n = output_jacobian.cols();
    if (m <= 0 || n <= 0 || !output_jacobian.allFinite())
        throw std::invalid_argument("output_jacobian must be nonempty and finite");
    if (options.relative_rank_tolerance != -1.0 &&
        (!std::isfinite(options.relative_rank_tolerance) || options.relative_rank_tolerance <= 0.0))
        throw std::invalid_argument("relative_rank_tolerance must be -1 or positive");
    Vector scales =
        options.parameter_scales.size() == 0 ? Vector::Ones(n) : options.parameter_scales;
    if (scales.size() != n || !scales.allFinite() || (scales.array() <= 0.0).any())
        throw std::invalid_argument("parameter_scales must contain n finite positive values");
    Matrix whitened = output_jacobian * scales.asDiagonal();
    if (options.observation_covariance.size() != 0) {
        const auto& covariance = options.observation_covariance;
        if (covariance.rows() != m || covariance.cols() != m || !covariance.allFinite())
            throw std::invalid_argument("observation_covariance must be finite and m by m");
        if ((covariance.diagonal().array() <= 0.0).any())
            throw std::invalid_argument("observation_covariance must be positive definite");

        const Vector deviations = covariance.diagonal().cwiseSqrt();
        standardize_sensitivities(whitened, output_jacobian, scales, deviations);
        // Independent observation noise needs only row scaling. Use an
        // exact structural test so no nonzero correlation is discarded.
        if (!covariance.isDiagonal(0.0)) {
            Matrix correlation = covariance;
            correlation.array().colwise() /= deviations.array();
            correlation.array().rowwise() /= deviations.transpose().array();
            if (!correlation.allFinite() ||
                (correlation - correlation.transpose()).cwiseAbs().maxCoeff() > 1e-12)
                throw std::invalid_argument(
                    "observation_covariance must admit a finite symmetric correlation");
            const Vector diagonal=correlation.diagonal();
            Eigen::LLT<Eigen::Ref<Matrix>> factor(correlation);
            if (covariance_boundary::resolved_covariance_pivots(factor,diagonal))
                factor.matrixL().solveInPlace(whitened);
            else
                guarded_covariance_whitening(covariance,output_jacobian,scales,whitened);
        }
    }
    if (!whitened.allFinite()) {
        throw std::overflow_error("Whitened parameter sensitivities are not representable");
    }
    Eigen::JacobiSVD<Matrix> svd;
    auto factor = equilibrated_tall_factor(whitened);
    if (factor) {
        svd.compute(factor->upper, Eigen::ComputeFullV);
        if (svd.info() != Eigen::Success || !svd.singularValues().allFinite()) {
            factor.reset();
        }
    }
    if (!factor) {
        svd.compute(whitened, Eigen::ComputeFullV);
    }
    if (svd.info() != Eigen::Success) {
        throw std::runtime_error("Parameter sensitivity singular value decomposition failed");
    }
    const Vector singular = svd.singularValues();
    const double default_tol =
        std::numeric_limits<double>::epsilon() * static_cast<double>(std::max(m, n));
    const double tol =
        (options.relative_rank_tolerance < 0.0 ? default_tol : options.relative_rank_tolerance) *
        (singular.size() ? singular[0] : 0.0);
    Eigen::Index rank = 0;
    for (Eigen::Index i = 0; i < singular.size(); ++i)
        if (singular[i] > tol)
            ++rank;
    ParameterInformation result;
    result.fisher_information = whitened.transpose() * whitened;
    recover_small_information(whitened, result.fisher_information);
    if (!result.fisher_information.allFinite()) {
        throw std::overflow_error("Parameter information matrix is not representable");
    }
    result.singular_values = singular;
    result.rank = rank;
    result.rank_tolerance = tol;
    if (factor) {
        result.weak_directions.resize(n, n - rank);
        // Return right singular directions in the caller's column order.
        for (Eigen::Index j = 0; j < n; ++j) {
            result.weak_directions.row(factor->original_columns[static_cast<std::size_t>(j)]) =
                svd.matrixV().row(j).rightCols(n - rank);
        }
    } else {
        result.weak_directions = svd.matrixV().rightCols(n - rank);
    }
    if (rank == n) {
        result.log_determinant = 0.0;
        for (Eigen::Index i = 0; i < n; ++i)
            result.log_determinant += 2.0 * std::log(singular[i]);
    }
    return result;
}

} // namespace control_library
