#include <control_library/experiment_design.hpp>

#include <Eigen/Cholesky>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace control_library {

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
        whitened.array().colwise() /= deviations.array();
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
            Eigen::LLT<Eigen::Ref<Matrix>> factor(correlation);
            if (factor.info() != Eigen::Success)
                throw std::invalid_argument("observation_covariance must be positive definite");
            factor.matrixL().solveInPlace(whitened);
        }
    }
    if (!whitened.allFinite()) {
        throw std::overflow_error("Whitened parameter sensitivities are not representable");
    }
    Eigen::JacobiSVD<Matrix> svd(whitened, Eigen::ComputeFullV);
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
    if (!result.fisher_information.allFinite()) {
        throw std::overflow_error("Parameter information matrix is not representable");
    }
    result.singular_values = singular;
    result.rank = rank;
    result.rank_tolerance = tol;
    result.weak_directions = svd.matrixV().rightCols(n - rank);
    if (rank == n) {
        result.log_determinant = 0.0;
        for (Eigen::Index i = 0; i < n; ++i)
            result.log_determinant += 2.0 * std::log(singular[i]);
    }
    return result;
}

} // namespace control_library
