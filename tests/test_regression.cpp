#include <control_library/regression.hpp>

#include <cmath>
#include <stdexcept>

using namespace control_library;

namespace {
void check(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
void near(double actual, double expected, double tolerance, const char* message) {
    check(std::isfinite(actual) && std::abs(actual - expected) <= tolerance, message);
}

void test_diagonal_covariance() {
    constexpr double small = 1e-100, large = 1e100;
    Matrix x(2, 1);
    x << small, large;
    const Eigen::Vector2d y(small, 3. * large);
    const Matrix noise = Eigen::Vector2d(small * small, 4. * large * large).asDiagonal();
    const auto gls = generalized_least_squares(x, y, noise);
    check(gls.complete() && gls.rank == 1, "Diagonal GLS accepts mixed measurement units");
    // The whitened design is [1, 1/2] and the whitened observation is [1, 3/2].
    near(gls.coefficients(0), 7. / 5., 1e-13, "Mixed-scale diagonal GLS coefficient");
    near(gls.coefficient_covariance(0, 0), 4. / 5., 1e-13, "Mixed-scale diagonal GLS variance");
    near(gls.residual(0) / small, -2. / 5., 1e-13, "Small-unit diagonal GLS residual");
    near(gls.residual(1) / large, 8. / 5., 1e-13, "Large-unit diagonal GLS residual");

    const auto bayes = bayesian_linear_regression(
        x, y, noise, Vector::Constant(1, -1.), Matrix::Constant(1, 1, 2.));
    check(bayes.complete() && bayes.rank == 1, "Diagonal Bayesian regression completes");
    near(bayes.coefficients(0), 5. / 7., 1e-13, "Mixed-scale diagonal Bayesian mean");
    near(bayes.coefficient_covariance(0, 0), 4. / 7., 1e-13, "Mixed-scale diagonal Bayesian variance");
    near(bayes.residual(0) / small, 2. / 7., 1e-13, "Small-unit diagonal Bayesian residual");
    near(bayes.residual(1) / large, 16. / 7., 1e-13, "Large-unit diagonal Bayesian residual");

    // Tiny entries in observation units still encode a correlation of 1/2.
    // Direct application of the inverse normalized covariance gives mean 0
    // and variance 1/4. Ignoring the correlation would give mean 1/5.
    Matrix correlated(2, 2);
    correlated << 1., 0.5, 0.5, 1.;
    correlated *= small * small;
    x << small, 2. * small;
    const auto tiny_correlation =
        generalized_least_squares(x, Eigen::Vector2d(small, 0.), correlated);
    check(tiny_correlation.complete(), "Tiny nonzero covariance entries remain correlated");
    near(tiny_correlation.coefficients(0), 0., 1e-13, "Tiny covariance GLS coefficient");
    near(tiny_correlation.coefficient_covariance(0, 0), 1. / 4., 1e-13,
         "Tiny covariance GLS variance");
}
} // namespace

int main() {
    test_diagonal_covariance();
    Matrix x(2, 1);
    x << 1, 1;
    Vector y(2);
    y << 1, 3;
    Matrix r(2, 2);
    r << 2, 1, 1, 2;
    const auto gls = generalized_least_squares(x, y, r);
    check(gls.complete() && gls.rank == 1, "GLS full rank status");
    near(gls.coefficients(0), 2.0, 1e-13, "Correlated GLS hand solution");
    near(gls.coefficient_covariance(0, 0), 1.5, 1e-13, "GLS covariance");
    // Whitening happens to preserve the norm here, but changes both entries.
    check(gls.residual.size() == y.size(), "One GLS residual per observation");
    near(gls.residual(0), -1.0, 1e-13, "First GLS residual in observation units");
    near(gls.residual(1), 1.0, 1e-13, "Second GLS residual in observation units");

    Matrix rank_deficient(3, 2);
    rank_deficient << 1, 2, 2, 4, 3, 6;
    Vector yr(3);
    yr << 1, 2, 3;
    Matrix identity = Matrix::Identity(3, 3);
    const auto deficient = generalized_least_squares(rank_deficient, yr, identity);
    check(!deficient.complete() && deficient.rank == 1 &&
              !deficient.coefficient_covariance.allFinite(),
          "Rank deficiency reported explicitly");

    // Independent Gaussian conditioning: prior N(0,4), measurement mean 2,
    // noise variance 1.5 (the covariance of the correlated sample mean).
    Vector prior_mean(1);
    prior_mean << 0;
    Matrix prior_cov(1, 1);
    prior_cov << 4;
    const auto bayes = bayesian_linear_regression(x, y, r, prior_mean, prior_cov);
    const double posterior_variance = 1.0 / (0.25 + 2.0 / 3.0);
    const double posterior_mean = posterior_variance * (4.0 / 3.0);
    check(bayes.complete() && bayes.rank == 1, "Bayesian regression status");
    near(bayes.coefficients(0), posterior_mean, 1e-13, "Gaussian conditional posterior mean");
    near(bayes.coefficient_covariance(0, 0), posterior_variance, 1e-13,
         "Gaussian conditional posterior variance");

    check(bayes.residual.size() == y.size(), "Bayesian residual excludes the prior block");
    near(bayes.residual(0), 1.0 - posterior_mean, 1e-13, "First raw Bayesian residual");
    near(bayes.residual(1), 3.0 - posterior_mean, 1e-13, "Second raw Bayesian residual");

    Matrix tight_prior(1, 1);
    tight_prior << 0.01;
    const auto stronger_prior = bayesian_linear_regression(x, y, r, prior_mean, tight_prior);
    check(std::abs(stronger_prior.coefficients(0)) < std::abs(bayes.coefficients(0)),
          "Stronger prior pulls posterior toward prior mean");

    // Two different units for the same fit. A single global covariance scale
    // would round the smaller variance to zero before factorization.
    Matrix units = Matrix::Zero(2, 2);
    units.diagonal() << 1e-100, 1e100;
    const Matrix mixed = units * r * units;
    const auto rescaled = generalized_least_squares(units * x, units * y, mixed);
    check(rescaled.complete(), "Mixed-scale covariance is positive definite");
    near(rescaled.coefficients(0), 2.0, 1e-13, "GLS coefficient unaffected by units");
    near(rescaled.coefficient_covariance(0, 0), 1.5, 1e-13, "GLS variance unaffected by units");
    near(rescaled.residual(0) / units(0, 0), -1.0, 1e-13, "Small-unit GLS residual");
    near(rescaled.residual(1) / units(1, 1), 1.0, 1e-13, "Large-unit GLS residual");

    for (double scale : {1e-180, 1e180}) {
        const auto unrepresentable =
            generalized_least_squares(scale * x, scale * y, Matrix::Identity(2, 2));
        check(unrepresentable.status == NumericalStatus::numerical_failure &&
                  unrepresentable.rank == 1 &&
                  std::isnan(unrepresentable.coefficient_covariance(0, 0)),
              "Variance overflow or underflow cannot be reported as success");
        near(unrepresentable.coefficients(0), 2.0, 1e-13, "Retain finite point estimate");
    }

    Matrix wide(1, 3);
    wide << 1, 0, 1;
    const auto minimum_norm =
        generalized_least_squares(wide, Vector::Constant(1, 4), Matrix::Identity(1, 1));
    check(!minimum_norm.complete() && minimum_norm.rank == 1 &&
              minimum_norm.coefficients.isApprox((Vector(3) << 2, 0, 2).finished(), 1e-13),
          "Underdetermined GLS returns the minimum-norm coefficients");

    Matrix bad_cov(2, 2);
    bad_cov << 1, 2, 2, 1;
    bool rejected = false;
    try {
        (void)generalized_least_squares(x, y, bad_cov);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "Indefinite observation covariance rejected");

    Matrix asymmetric = Matrix::Identity(3, 3);
    asymmetric(0, 1) = 0.5;
    asymmetric(2, 2) = 1e200;
    rejected = false;
    try {
        (void)generalized_least_squares(rank_deficient, yr, asymmetric);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "An unrelated large variance cannot mask a nonsymmetric block");
}
