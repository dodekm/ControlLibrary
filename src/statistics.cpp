#include <control_library/statistics.hpp>

#include <Eigen/Cholesky>
#include <unsupported/Eigen/FFT>
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <vector>

namespace control_library {
namespace {

double gamma_q(double a, double x) {
    if (!(a > 0.0) || !std::isfinite(a) || x < 0.0 || !std::isfinite(x))
        throw std::invalid_argument("regularized gamma arguments are out of range");
    if (x == 0.0)
        return 1.0;
    if (a >= 1e7) {
        // Uniform large-shape expansion of Q(a,x), retaining the erfc term
        // and the leading correction c_0(eta)/sqrt(2*pi*a) (DLMF 8.12.3-9).
        const double lambda = x / a;
        const double mu = lambda - 1.0;
        double delta = 0.0;
        if (std::abs(mu) < 0.05) {
            double power = mu * mu;
            for (int order = 2; order <= 14; ++order) {
                const double sign = order % 2 == 0 ? 1.0 : -1.0;
                delta += sign * power / static_cast<double>(order);
                power *= mu;
            }
        } else {
            delta = mu - std::log1p(mu);
        }
        const double eta = mu == 0.0 ? 0.0 : std::copysign(std::sqrt(2.0 * delta), mu);
        double coefficient;
        if (std::abs(eta) < 0.1) {
            const double eta2 = eta * eta;
            coefficient = -1.0 / 3.0 + eta / 12.0 - 2.0 * eta2 / 135.0 + eta2 * eta / 864.0 +
                          eta2 * eta2 / 2835.0;
        } else {
            coefficient = 1.0 / mu - 1.0 / eta;
        }
        const double scaled_eta = eta * std::sqrt(a / 2.0);
        const double correction =
            std::exp(-scaled_eta * scaled_eta) * coefficient / std::sqrt(2.0 * std::acos(-1.0) * a);
        return std::clamp(0.5 * std::erfc(scaled_eta) + correction, 0.0, 1.0);
    }
    const double gln = std::lgamma(a);
    constexpr double eps = 2.0e-15;
    constexpr double tiny = std::numeric_limits<double>::min() / eps;
    const double factor = std::exp(-x + a * std::log(x) - gln);
    if (x < a + 1.0) {
        double ap = a, term = 1.0 / a, sum = term;
        bool converged = false;
        for (int i = 0; i < 10000; ++i) {
            term *= x / ++ap;
            sum += term;
            if (std::abs(term) <= std::abs(sum) * eps) {
                converged = true;
                break;
            }
        }
        if (!converged || !std::isfinite(sum))
            throw std::runtime_error("chi-square probability series did not converge");
        return std::clamp(1.0 - factor * sum, 0.0, 1.0);
    }
    double b = x + 1.0 - a, c = 1.0 / tiny, d = 1.0 / b, h = d;
    bool converged = false;
    for (int i = 1; i <= 10000; ++i) {
        const double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
        b += 2.0;
        d = an * d + b;
        if (std::abs(d) < tiny)
            d = tiny;
        c = b + an / c;
        if (std::abs(c) < tiny)
            c = tiny;
        d = 1.0 / d;
        const double delta = d * c;
        h *= delta;
        if (std::abs(delta - 1.0) <= eps) {
            converged = true;
            break;
        }
    }
    if (!converged || !std::isfinite(h))
        throw std::runtime_error("chi-square probability continued fraction did not converge");
    return std::clamp(factor * h, 0.0, 1.0);
}

struct ScaledCovariance {
    Vector scale;
    Eigen::LLT<Matrix> llt;
};

ScaledCovariance factor_covariance(const Matrix& covariance, Eigen::Index n) {
    if (n <= 0 || covariance.rows() != n || covariance.cols() != n || !covariance.allFinite())
        throw std::invalid_argument("Covariance must be finite and match residual dimension");
    Vector scale(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        if (!(covariance(i, i) > 0.0))
            throw std::invalid_argument("Covariance must have a positive diagonal");
        scale(i) = std::sqrt(covariance(i, i));
    }
    Matrix correlation(n, n);
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < n; ++j) {
            const double cij = (covariance(i, j) / scale(i)) / scale(j);
            if (!std::isfinite(cij) || std::abs(cij) > 1.0 + 1e-12)
                throw std::invalid_argument(
                    "Covariance scaling is not representable or violates covariance bounds");
            correlation(i, j) = cij;
        }
    }
    const double asymmetry = (correlation - correlation.transpose()).norm();
    if (asymmetry > 1e-12 * std::max(1.0, correlation.norm()))
        throw std::invalid_argument("Covariance must be symmetric");
    correlation = 0.5 * (correlation + correlation.transpose()).eval();
    Eigen::LLT<Matrix> llt(correlation);
    if (llt.info() != Eigen::Success)
        throw std::invalid_argument("Covariance must be positive definite");
    return {std::move(scale), std::move(llt)};
}

void validate_residual(const Vector& residual) {
    if (residual.size() == 0 || !residual.allFinite())
        throw std::invalid_argument("Residual must be finite and nonempty");
}

Vector scaled_whiten(const Vector& residual, const ScaledCovariance& factor) {
    Vector scaled = residual.cwiseQuotient(factor.scale);
    if (!scaled.allFinite())
        throw std::overflow_error("Scaled residual is not representable");
    Vector whitened = factor.llt.matrixL().solve(scaled);
    if (!whitened.allFinite())
        throw std::overflow_error("Whitened residual is not representable");
    return whitened;
}

} // namespace

SampleStatistics sample_statistics(const Matrix& samples) {
    if (samples.rows() == 0 || samples.cols() == 0 || !samples.allFinite())
        throw std::invalid_argument("Samples must be finite and nonempty");
    Vector mean = sample_mean(samples);
    Matrix covariance = Matrix::Zero(samples.cols(), samples.cols());
    if (samples.rows() > 1) {
        std::vector<int> exponents(static_cast<std::size_t>(samples.cols()));
        Matrix centered(samples.rows(), samples.cols());
        for (Eigen::Index column = 0; column < samples.cols(); ++column) {
            const double peak = samples.col(column).cwiseAbs().maxCoeff();
            const int exponent = peak == 0.0 ? 0 : std::ilogb(peak);
            exponents[static_cast<std::size_t>(column)] = exponent;
            for (Eigen::Index row = 0; row < samples.rows(); ++row) {
                centered(row, column) = std::scalbn(samples(row, column), -exponent);
            }
            const double origin = centered(0, column);
            centered.col(column).array() -= origin;
        }
        const Vector mean_offset = sample_mean(centered);
        centered.rowwise() -= mean_offset.transpose();
        Matrix scaled_covariance = Matrix::Zero(samples.cols(), samples.cols());
        scaled_covariance.noalias() = centered.transpose() * centered;
        scaled_covariance /= static_cast<double>(samples.rows() - 1);
        scaled_covariance = (0.5 * (scaled_covariance + scaled_covariance.transpose())).eval();
        if (!scaled_covariance.allFinite())
            throw std::overflow_error("Batch covariance is not representable");
        for (Eigen::Index row = 0; row < samples.cols(); ++row) {
            for (Eigen::Index column = 0; column < samples.cols(); ++column) {
                const int exponent = exponents[static_cast<std::size_t>(row)] +
                                     exponents[static_cast<std::size_t>(column)];
                covariance(row, column) = std::scalbn(scaled_covariance(row, column), exponent);
            }
        }
        if (!covariance.allFinite())
            throw std::overflow_error("Batch covariance is not representable");
    }
    return {samples.rows(), std::move(mean), std::move(covariance)};
}

Vector sample_mean(const Matrix& samples) {
    if (samples.rows() == 0 || samples.cols() == 0 || !samples.allFinite())
        throw std::invalid_argument("Samples must be finite and nonempty");
    Vector mean(samples.cols());
    const double n = static_cast<double>(samples.rows());
    for (Eigen::Index j = 0; j < samples.cols(); ++j) {
        const auto column = samples.col(j);
        const double peak = column.cwiseAbs().maxCoeff();
        // Scale only where a sum could overflow. A power of two preserves
        // close differences while giving all partial sums headroom.
        const int shift = peak > std::numeric_limits<double>::max() / (2.0 * n)
                              ? std::ilogb(n) + 2
                              : 0;
        const double scale = std::scalbn(1.0, -shift);
        double sum = 0.0, correction = 0.0;
        for (Eigen::Index i = 0; i < samples.rows(); ++i) {
            const double term = column(i) * scale;
            const double next = sum + term;
            correction += std::abs(sum) >= std::abs(term) ? (sum - next) + term
                                                        : (term - next) + sum;
            sum = next;
        }
        // The exact mean is bounded by the data. A final scale-up may round
        // past the end of the finite range for data near the largest double.
        mean(j) = std::clamp(std::scalbn((sum + correction) / n, shift), -peak, peak);
    }
    return mean;
}

Matrix sample_covariance(const Matrix& samples) {
    if (samples.rows() < 2)
        throw std::invalid_argument("At least two samples required for sample covariance");
    return sample_statistics(samples).covariance;
}

RunningStatistics::RunningStatistics(Eigen::Index dimension) {
    if (dimension < 1)
        throw std::invalid_argument("Dimension must be positive");
    mean_ = Vector::Zero(dimension);
    scatter_ = Matrix::Zero(dimension, dimension);
}

void RunningStatistics::update(const Vector& observation) {
    if (observation.size() != mean_.size() || !observation.allFinite())
        throw std::invalid_argument("Invalid observation");
    if (count_ == std::numeric_limits<Eigen::Index>::max())
        throw std::overflow_error("Observation count overflow");
    if (count_ == 0) {
        mean_ = observation;
        count_ = 1;
        return;
    }
    const Eigen::Index next_count = count_ + 1;
    const double n = static_cast<double>(next_count);
    const Vector delta = observation - mean_;
    const Vector next_mean = mean_ + delta / n;
    if (!delta.allFinite() || !next_mean.allFinite())
        throw std::overflow_error("Statistics update is not representable");
    // Merge with one observation. Do not recover the correction by
    // subtracting the rounded updated mean from the observation.
    Matrix next_scatter = scatter_;
    next_scatter.selfadjointView<Eigen::Lower>().rankUpdate(delta, static_cast<double>(count_) / n);
    if (!next_scatter.allFinite())
        throw std::overflow_error("Statistics update is not representable");
    mean_ = next_mean;
    scatter_.swap(next_scatter);
    count_ = next_count;
}

void RunningStatistics::merge(const RunningStatistics& other) {
    if (other.mean_.size() != mean_.size())
        throw std::invalid_argument("Accumulator dimensions differ");
    if (other.count_ == 0)
        return;
    if (count_ == 0) {
        *this = other;
        return;
    }
    if (other.count_ > std::numeric_limits<Eigen::Index>::max() - count_)
        throw std::overflow_error("Merged observation count overflow");
    const double n = static_cast<double>(count_), m = static_cast<double>(other.count_);
    const double total = n + m;
    const Vector delta = other.mean_ - mean_;
    const Vector next_mean = mean_ + delta * (m / total);
    if (!delta.allFinite() || !next_mean.allFinite())
        throw std::overflow_error("Statistics merge is not representable");
    Matrix next_scatter = scatter_ + other.scatter_;
    next_scatter.selfadjointView<Eigen::Lower>().rankUpdate(delta, n * (m / total));
    if (!next_scatter.allFinite())
        throw std::overflow_error("Statistics merge is not representable");
    mean_ = next_mean;
    scatter_.swap(next_scatter);
    count_ += other.count_;
}

Matrix RunningStatistics::population_covariance() const {
    if (count_ == 0)
        throw std::domain_error("No observations");
    return Matrix(scatter_.selfadjointView<Eigen::Lower>()) / static_cast<double>(count_);
}

Matrix RunningStatistics::sample_covariance() const {
    if (count_ < 2)
        throw std::domain_error("At least two observations required");
    return Matrix(scatter_.selfadjointView<Eigen::Lower>()) / static_cast<double>(count_ - 1);
}

Vector whiten_residual(const Vector& residual, const Matrix& covariance) {
    validate_residual(residual);
    auto factor = factor_covariance(covariance, residual.size());
    return scaled_whiten(residual, factor);
}

double gaussian_log_likelihood(const Vector& observation, const Vector& mean,
                               const Matrix& covariance) {
    if (observation.size() == 0 || observation.size() != mean.size() || !observation.allFinite() ||
        !mean.allFinite())
        throw std::invalid_argument("Invalid Gaussian observation or mean");
    auto factor = factor_covariance(covariance, observation.size());
    const Vector whitened = scaled_whiten(observation - mean, factor);
    const double logdet = 2.0 * factor.scale.array().log().sum() +
                          2.0 * factor.llt.matrixLLT().diagonal().array().log().sum();
    const double result =
        -0.5 * (static_cast<double>(observation.size()) * std::log(2.0 * std::acos(-1.0)) + logdet +
                whitened.squaredNorm());
    if (!std::isfinite(result))
        throw std::overflow_error("Gaussian log likelihood is not representable");
    return result;
}

Vector residual_autocorrelation(const Vector& residual, Eigen::Index max_lag) {
    validate_residual(residual);
    if (max_lag < 0 || max_lag >= residual.size())
        throw std::invalid_argument("max_lag must be in [0,N)");
    Vector rho = Vector::Zero(max_lag + 1);
    rho(0) = 1.0;
    const double peak = residual.cwiseAbs().maxCoeff();
    if (max_lag == 0 || peak == 0.0)
        return rho;
    // The ratio is scale invariant. Rescale by an exact power of two
    // before centering so neither summing nor squaring washes out the signal.
    const int exponent = std::clamp(std::ilogb(peak), -1022, 1022);
    Vector centered = residual * std::scalbn(1.0, -exponent);
    const double origin = centered(0);
    centered.array() -= origin;
    centered.array() -= centered.mean();
    const double denominator = centered.squaredNorm();
    if (denominator == 0.0)
        return rho;
    if (residual.size() >= 2048 && max_lag >= residual.size() / 4) {
        const Eigen::Index largest_index = std::numeric_limits<Eigen::Index>::max();
        if (max_lag > largest_index - residual.size())
            throw std::length_error("Residual is too long for zero-padded autocorrelation");
        // The circular term at lag k uses linear lag fft_length - k.
        // At fft_length >= N + max_lag that term lies outside the record.
        const Eigen::Index required_length = residual.size() + max_lag;
        Eigen::Index fft_length = 1;
        while (fft_length < required_length) {
            if (fft_length > largest_index / 2)
                throw std::length_error("Residual is too long for zero-padded autocorrelation");
            fft_length *= 2;
        }
        if (fft_length > std::numeric_limits<int>::max())
            throw std::length_error("Residual is too long for Eigen's FFT backend");
        Vector padded = Vector::Zero(fft_length);
        padded.head(centered.size()) = centered;
        Eigen::FFT<double> fft;
        fft.SetFlag(Eigen::FFT<double>::HalfSpectrum);
        Eigen::VectorXcd spectrum;
        fft.fwd(spectrum, padded);
        for (Eigen::Index bin = 0; bin < spectrum.size(); ++bin)
            spectrum(bin) = std::norm(spectrum(bin));
        fft.inv(padded, spectrum, fft_length);
        if (!padded.allFinite())
            throw std::overflow_error("Residual autocorrelation is not representable");
        rho.tail(max_lag) = padded.segment(1, max_lag) / denominator;
        if (!rho.allFinite())
            throw std::overflow_error("Residual autocorrelation is not representable");
        return rho;
    }
    for (Eigen::Index lag = 1; lag <= max_lag; ++lag)
        rho(lag) = centered.head(centered.size() - lag).dot(centered.tail(centered.size() - lag)) /
                   denominator;
    if (!rho.allFinite())
        throw std::overflow_error("Residual autocorrelation is not representable");
    return rho;
}

double ljung_box_statistic(const Vector& residual, Eigen::Index max_lag) {
    const Vector rho = residual_autocorrelation(residual, max_lag);
    const double n = static_cast<double>(residual.size());
    double sum = 0.0;
    for (Eigen::Index lag = 1; lag <= max_lag; ++lag)
        sum += rho(lag) * rho(lag) / (n - static_cast<double>(lag));
    const double statistic = n * (n + 2.0) * sum;
    if (!std::isfinite(statistic))
        throw std::overflow_error("Ljung-Box statistic is not representable");
    return statistic;
}

double ljung_box_p_value(const Vector& residual, Eigen::Index max_lag, Eigen::Index fit_dof) {
    if (fit_dof < 0 || max_lag <= fit_dof)
        throw std::invalid_argument("Need max_lag greater than nonnegative fit_dof");
    return chi_square_survival_probability(ljung_box_statistic(residual, max_lag),
                                           max_lag - fit_dof);
}

double normalized_innovation_squared(const Vector& residual, const Matrix& covariance) {
    const Vector whitened = whiten_residual(residual, covariance);
    const double statistic = whitened.squaredNorm();
    if (!std::isfinite(statistic))
        throw std::overflow_error("Normalized innovation squared is not representable");
    return statistic;
}

double chi_square_survival_probability(double statistic, Eigen::Index degrees_of_freedom) {
    if (!(statistic >= 0.0) || !std::isfinite(statistic) || degrees_of_freedom <= 0)
        throw std::invalid_argument(
            "Chi-square statistic must be finite and nonnegative with positive degrees of freedom");
    return gamma_q(0.5 * static_cast<double>(degrees_of_freedom), 0.5 * statistic);
}

ChiSquareConsistency innovation_consistency(const Vector& residual, const Matrix& covariance,
                                            Eigen::Index degrees_of_freedom) {
    if (degrees_of_freedom == 0)
        degrees_of_freedom = residual.size();
    if (degrees_of_freedom <= 0)
        throw std::invalid_argument("Degrees of freedom must be positive");
    const double statistic = normalized_innovation_squared(residual, covariance);
    return {statistic, degrees_of_freedom,
            chi_square_survival_probability(statistic, degrees_of_freedom)};
}

ChiSquareConsistency
aggregate_independent_consistency(const std::vector<ChiSquareConsistency>& runs) {
    if (runs.empty())
        throw std::invalid_argument("At least one run diagnostic is required");
    double statistic = 0.0;
    Eigen::Index dof = 0;
    for (const auto& run : runs) {
        if (!(run.statistic >= 0.0) || !std::isfinite(run.statistic) ||
            run.degrees_of_freedom <= 0 ||
            !(run.upper_tail_probability >= 0.0 && run.upper_tail_probability <= 1.0) ||
            !std::isfinite(run.upper_tail_probability))
            throw std::invalid_argument("Run diagnostics must have finite nonnegative statistics "
                                        "and positive degrees of freedom");
        if (run.degrees_of_freedom > std::numeric_limits<Eigen::Index>::max() - dof)
            throw std::overflow_error("Aggregated degrees of freedom overflow");
        statistic += run.statistic;
        dof += run.degrees_of_freedom;
    }
    if (!std::isfinite(statistic))
        throw std::overflow_error("Aggregated statistic is not representable");
    return {statistic, dof, chi_square_survival_probability(statistic, dof)};
}

} // namespace control_library
