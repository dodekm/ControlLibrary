#include <control_library/regression.hpp>

#include <Eigen/Cholesky>
#include <Eigen/SVD>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace control_library {
namespace {

bool exactly_diagonal(const Matrix& covariance) {
    for (Eigen::Index col = 0; col < covariance.cols(); ++col) {
        const auto entries = covariance.col(col).array();
        if ((entries.head(col) != 0.0).any() ||
            (entries.tail(covariance.rows() - col - 1) != 0.0).any()) {
            return false;
        }
    }
    return true;
}

Matrix checked_lower_factor(const Matrix& covariance, const Vector& deviations, const char* name) {

    // Factor in correlation units: one high-variance channel must neither erase
    // a small positive variance nor hide asymmetry in the remaining channels.
    Matrix lower = covariance;
    lower.array().colwise() /= deviations.array();
    lower.array().rowwise() /= deviations.transpose().array();
    if (!lower.allFinite() || (lower - lower.transpose()).cwiseAbs().maxCoeff() > 1e-12)
        throw std::invalid_argument(std::string(name) + " must be symmetric positive definite");

    Eigen::LLT<Eigen::Ref<Matrix>> llt(lower);
    if (llt.info() != Eigen::Success ||
        (lower.diagonal().array().square() <= std::numeric_limits<double>::epsilon()).any())
        throw std::invalid_argument(std::string(name) + " must be numerically positive definite");
    lower.triangularView<Eigen::StrictlyUpper>().setZero();
    lower.array().colwise() *= deviations.array();
    if (!lower.allFinite() || (lower.diagonal().array() <= 0.0).any())
        throw std::invalid_argument(std::string(name) + " cannot be stably factored");
    return lower;
}

void whiten(Eigen::Ref<Matrix> design, Eigen::Ref<Vector> observations,
            const Matrix& covariance, const char* name) {
    if (covariance.rows() != design.rows() || covariance.cols() != design.rows()) {
        throw std::invalid_argument(std::string(name) + " dimensions do not match the data");
    }
    if (!covariance.diagonal().allFinite() || (covariance.diagonal().array() <= 0.0).any()) {
        throw std::invalid_argument(std::string(name) + " must have finite positive variances");
    }
    const Vector deviations = covariance.diagonal().cwiseSqrt();
    // Test both triangles exactly. Tiny raw off-diagonal entries can be
    // substantial correlations in small measurement units.
    if (exactly_diagonal(covariance)) {
        design.array().colwise() /= deviations.array();
        observations.array() /= deviations.array();
    } else {
        const Matrix lower = checked_lower_factor(covariance, deviations, name);
        lower.triangularView<Eigen::Lower>().solveInPlace(design);
        lower.triangularView<Eigen::Lower>().solveInPlace(observations);
    }
    if (!design.allFinite() || !observations.allFinite()) {
        throw std::invalid_argument("Whitening overflowed");
    }
}

void validate_data(const Matrix& x, const Vector& y, double tolerance) {
    if (x.rows() < 1 || x.cols() < 1 || y.size() != x.rows() || !x.allFinite() || !y.allFinite())
        throw std::invalid_argument(
            "Design and observations must be finite and dimensionally valid");
    if (!std::isfinite(tolerance) || tolerance < 0.0 || tolerance >= 1.0)
        throw std::invalid_argument("Relative rank tolerance must be in [0,1)");
}

LinearRegressionResult solve_svd(const Matrix& a, const Vector& b, double tolerance,
                                 const Matrix& design, const Vector& observations) {
    Eigen::JacobiSVD<Matrix> svd(a, Eigen::ComputeThinU | Eigen::ComputeThinV);
    if (svd.info() != Eigen::Success || !svd.singularValues().allFinite())
        throw std::runtime_error("Regression SVD failed");
    svd.setThreshold(tolerance);
    LinearRegressionResult result;
    result.rank = svd.rank();
    result.coefficients = svd.solve(b);
    // Report observation errors in the caller's units, without the prior block.
    result.residual = observations - design * result.coefficients;
    const Eigen::Index n = a.cols();
    if (result.rank == n) {
        const Matrix scaled_v =
            svd.matrixV() * svd.singularValues().head(n).cwiseInverse().asDiagonal();
        result.coefficient_covariance.noalias() = scaled_v * scaled_v.transpose();
        if (!result.coefficient_covariance.allFinite() ||
            (result.coefficient_covariance.diagonal().array() <= 0.0).any()) {
            result.status = NumericalStatus::numerical_failure;
            result.message = "Coefficient covariance is not representable";
        }
    } else {
        result.status = NumericalStatus::numerical_failure;
        result.message = "Design matrix is rank deficient; covariance is unavailable";
    }
    if (!result.complete())
        result.coefficient_covariance.setConstant(n, n, std::numeric_limits<double>::quiet_NaN());
    if (!result.coefficients.allFinite() || !result.residual.allFinite())
        throw std::runtime_error("Regression result is nonfinite");
    return result;
}

} // namespace

LinearRegressionResult generalized_least_squares(const Matrix& design, const Vector& observations,
                                                 const Matrix& observation_covariance,
                                                 double relative_rank_tolerance) {
    validate_data(design, observations, relative_rank_tolerance);
    Matrix whitened_design = design;
    Vector whitened_observations = observations;
    whiten(whitened_design, whitened_observations, observation_covariance,
           "Observation covariance");
    return solve_svd(whitened_design, whitened_observations, relative_rank_tolerance, design,
                     observations);
}

LinearRegressionResult bayesian_linear_regression(const Matrix& design, const Vector& observations,
                                                  const Matrix& observation_covariance,
                                                  const Vector& prior_mean,
                                                  const Matrix& prior_covariance,
                                                  double relative_rank_tolerance) {
    validate_data(design, observations, relative_rank_tolerance);
    const Eigen::Index n = design.cols();
    if (prior_mean.size() != n || !prior_mean.allFinite())
        throw std::invalid_argument("Prior mean must be finite and match parameter dimension");
    const Eigen::Index m = design.rows();
    Matrix augmented(m + n, n);
    augmented.topRows(m) = design;
    augmented.bottomRows(n).setIdentity();
    Vector rhs(m + n);
    rhs.head(m) = observations;
    rhs.tail(n) = prior_mean;
    whiten(augmented.topRows(m), rhs.head(m), observation_covariance, "Observation covariance");
    whiten(augmented.bottomRows(n), rhs.tail(n), prior_covariance, "Prior covariance");
    return solve_svd(augmented, rhs, relative_rank_tolerance, design, observations);
}

} // namespace control_library
