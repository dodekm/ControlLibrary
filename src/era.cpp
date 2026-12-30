#include <control_library/era.hpp>

#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {

// With r block rows and L-r block columns, the rank ceiling is
// min(p*r,m*(L-r)). The former term increases and the latter decreases.
// Locate their crossing without multiplying potentially overflowing sizes;
// only its two neighboring integral splits can maximize the ceiling.
// Equal-capacity ties prefer the split closest to the established default.
Eigen::Index automatic_block_rows(Eigen::Index p, Eigen::Index m, Eigen::Index lags) {
    const Eigen::Index legacy = lags / 2;
    if (p == m) {
        return legacy;
    }
    const auto maximum = std::numeric_limits<Eigen::Index>::max();
    const auto capped_product = [maximum](Eigen::Index dimension, Eigen::Index blocks) {
        return blocks > maximum / dimension ? maximum : dimension * blocks;
    };
    const auto capacity = [&](Eigen::Index rows) {
        return std::min(capped_product(p, rows), capped_product(m, lags - rows));
    };
    Eigen::Index low = 1, high = lags - 1;
    while (low < high) {
        const Eigen::Index mid = low + (high - low) / 2;
        if (capped_product(p, mid) < capped_product(m, lags - mid)) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    Eigen::Index best = legacy;
    Eigen::Index best_capacity = capacity(best);
    const auto distance = [legacy](Eigen::Index rows) {
        return rows > legacy ? rows - legacy : legacy - rows;
    };
    const auto consider = [&](Eigen::Index rows) {
        const Eigen::Index candidate = capacity(rows);
        if (candidate > best_capacity ||
            (candidate == best_capacity && distance(rows) < distance(best))) {
            best = rows;
            best_capacity = candidate;
        }
    };
    consider(low);
    if (low > 1) {
        consider(low - 1);
    }
    // A fixed total number of blocks makes the legacy half split the
    // maximum of r*(L-r), so this shape never increases Hankel storage.
    // The existing dimension/entry checks still reject excessive sizes.
    return best;
}

// Keep the norm in exponent-separated units. This also accommodates a
// difference of opposite-sign finite values when their subtraction overflows.
class ScaledNorm {
  public:
    void add(double value, int shift = 0) {
        if (value == 0.0) {
            return;
        }
        int exponent = 0;
        const double fraction = std::frexp(std::abs(value), &exponent);
        exponent += shift;
        if (sum_ == 0.0) {
            exponent_ = exponent;
            sum_ = fraction * fraction;
        } else if (exponent > exponent_) {
            sum_ = std::scalbn(sum_, 2 * (exponent_ - exponent)) + fraction * fraction;
            exponent_ = exponent;
        } else {
            const double scaled = std::scalbn(fraction, exponent - exponent_);
            sum_ += scaled * scaled;
        }
    }

    std::optional<double> relative_to(const ScaledNorm& denominator) const {
        if (sum_ == 0.0) {
            return 0.0;
        }
        if (denominator.sum_ == 0.0) {
            return std::nullopt;
        }
        const double ratio = std::scalbn(std::sqrt(sum_ / denominator.sum_),
                                         exponent_ - denominator.exponent_);
        return std::isfinite(ratio) ? std::optional<double>(ratio) : std::nullopt;
    }

  private:
    double sum_{0.0};
    int exponent_{0};
};

struct ReconstructionError {
    ScaledNorm reference;
    ScaledNorm difference;

    void add(const Matrix& expected, const Matrix& actual) {
        for (Eigen::Index i = 0; i < expected.size(); ++i) {
            const double a = actual.data()[i], b = expected.data()[i];
            reference.add(b);
            const double delta = a - b;
            if (std::isfinite(delta)) {
                difference.add(delta);
            } else {
                difference.add(0.5 * a - 0.5 * b, 1);
            }
        }
    }
};

void normalize_hankel(Matrix& hankel, int exponent) {
    for (Eigen::Index i = 0; i < hankel.size(); ++i) {
        const double raw = hankel.data()[i];
        const double scaled = std::scalbn(raw, -exponent);
        if (!std::isfinite(scaled) || std::scalbn(scaled, exponent) != raw) {
            throw std::runtime_error("Hankel matrices exceed a common binary64 scale");
        }
        hankel.data()[i] = scaled;
    }
}

void reconstruction_diagnostics(EraResult& result, const std::vector<Matrix>& markov) {
    const Eigen::Index fitted_lags = result.block_rows + result.block_columns;
    const Eigen::Index total_lags = static_cast<Eigen::Index>(markov.size()) - 1;
    ReconstructionError fitting, validation;
    Matrix reach = result.model.B;
    for (Eigen::Index k = 1; k <= total_lags; ++k) {
        const Matrix prediction = result.model.C * reach;
        if (!prediction.allFinite()) {
            break;
        }
        auto& error = k <= fitted_lags ? fitting : validation;
        error.add(markov[static_cast<std::size_t>(k)], prediction);
        ++result.reconstructed_lags;
        if (k < total_lags) {
            Matrix next = result.model.A * reach;
            if (!next.allFinite()) {
                break;
            }
            reach = std::move(next);
        }
    }
    if (result.reconstructed_lags >= fitted_lags) {
        result.relative_fitting_error = fitting.difference.relative_to(fitting.reference);
    }
    if (total_lags > fitted_lags && result.reconstructed_lags == total_lags) {
        result.relative_validation_error = validation.difference.relative_to(validation.reference);
    }
}

} // namespace

EraResult eigensystem_realization(const std::vector<Matrix>& markov_parameters,
                                  double sample_time, const EraOptions& options) {
    if (markov_parameters.size() < 3 || !std::isfinite(sample_time) || sample_time <= 0.0 ||
        options.block_rows < 0 || options.block_columns < 0 || options.order < 0 ||
        !std::isfinite(options.relative_rank_tolerance) ||
        options.relative_rank_tolerance < 0.0 || options.relative_rank_tolerance >= 1.0 ||
        options.max_hankel_entries == 0) {
        throw std::invalid_argument("Invalid ERA data, sample time or options");
    }
    const auto index_max = std::numeric_limits<Eigen::Index>::max();
    if (markov_parameters.size() > static_cast<std::size_t>(index_max)) {
        throw std::length_error("Too many ERA Markov parameters");
    }
    const Eigen::Index p = markov_parameters.front().rows();
    const Eigen::Index m = markov_parameters.front().cols();
    if (p <= 0 || m <= 0) {
        throw std::invalid_argument("ERA requires positive input and output dimensions");
    }
    for (const auto& block : markov_parameters) {
        if (block.rows() != p || block.cols() != m || !block.allFinite()) {
            throw std::invalid_argument("ERA Markov matrices must be finite with identical shapes");
        }
    }

    const Eigen::Index available_lags = static_cast<Eigen::Index>(markov_parameters.size()) - 1;
    EraResult result;
    result.block_rows = options.block_rows;
    result.block_columns = options.block_columns;
    if (result.block_rows == 0 && result.block_columns == 0) {
        result.block_rows = automatic_block_rows(p, m, available_lags);
        result.block_columns = available_lags - result.block_rows;
    } else if (result.block_rows == 0) {
        result.block_rows = available_lags - result.block_columns;
    } else if (result.block_columns == 0) {
        result.block_columns = available_lags - result.block_rows;
    }
    if (result.block_rows <= 0 || result.block_columns <= 0 ||
        result.block_rows > available_lags ||
        result.block_columns > available_lags - result.block_rows) {
        throw std::invalid_argument("ERA needs sufficient Markov lags for both shifted Hankel matrices");
    }
    if (result.block_rows > index_max / p || result.block_columns > index_max / m) {
        throw std::length_error("ERA Hankel dimensions are too large");
    }
    const Eigen::Index rows = result.block_rows * p;
    const Eigen::Index columns = result.block_columns * m;
    const std::size_t entry_limit = std::min(options.max_hankel_entries,
                                            std::numeric_limits<std::size_t>::max() / sizeof(double));
    if (rows > index_max / columns ||
        static_cast<std::size_t>(rows) > entry_limit / static_cast<std::size_t>(columns)) {
        throw std::length_error("ERA Hankel entry budget exceeded");
    }
    if (options.order > std::min(rows, columns)) {
        throw std::invalid_argument("ERA order exceeds the Hankel matrix dimensions");
    }

    Matrix h0(rows, columns), h1(rows, columns);
    for (Eigen::Index i = 0; i < result.block_rows; ++i) {
        for (Eigen::Index j = 0; j < result.block_columns; ++j) {
            h0.block(i * p, j * m, p, m) = markov_parameters[static_cast<std::size_t>(i + j + 1)];
            h1.block(i * p, j * m, p, m) = markov_parameters[static_cast<std::size_t>(i + j + 2)];
        }
    }
    const double peak = h0.cwiseAbs().maxCoeff();
    if (peak == 0.0) {
        if (options.order > 0) {
            throw std::invalid_argument("ERA order exceeds the resolved zero Hankel rank");
        }
        result.hankel_singular_values = Vector::Zero(std::min(rows, columns));
        result.model = {Matrix::Zero(1, 1), Matrix::Zero(1, m), Matrix::Zero(p, 1),
                        markov_parameters.front(), sample_time};
        reconstruction_diagnostics(result, markov_parameters);
        return result;
    }

    // Normalize both Hankel matrices by the SAME power of two. This avoids
    // extreme-unit SVD/shift products without changing their relative scale.
    const int exponent = std::ilogb(peak);
    normalize_hankel(h0, exponent);
    normalize_hankel(h1, exponent);
    const Eigen::JacobiSVD<Matrix> svd(h0, Eigen::ComputeThinU | Eigen::ComputeThinV);
    if (svd.info() != Eigen::Success || !svd.singularValues().allFinite()) {
        throw std::runtime_error("ERA Hankel SVD failed");
    }
    const Vector& singular = svd.singularValues();
    const double cutoff = options.relative_rank_tolerance * singular(0);
    result.numerical_rank = (singular.array() > cutoff).count();
    // A strict comparison against a rounded product is exact except where
    // a represented singular value ties that product. Distinguish those
    // positive ties from true equality using normalized significands. Even
    // for a subnormal cutoff the scaled FMA retains the exact sign: its
    // finite terms are of comparable normal magnitude.
    if (cutoff > 0.0 && result.numerical_rank < singular.size() &&
        singular(result.numerical_rank) == cutoff) {
        int value_exponent = 0, tolerance_exponent = 0, leading_exponent = 0;
        const double value_fraction = std::frexp(cutoff, &value_exponent);
        const double tolerance_fraction = std::frexp(options.relative_rank_tolerance,
                                                     &tolerance_exponent);
        const double leading_fraction = std::frexp(singular(0), &leading_exponent);
        const double value = std::scalbn(value_fraction,
                                         value_exponent - tolerance_exponent - leading_exponent);
        if (std::fma(-tolerance_fraction, leading_fraction, value) > 0.0) {
            // Singular values are sorted; every equal entry has the same
            // strict ordering against the unrounded requested threshold.
            while (result.numerical_rank < singular.size() &&
                   singular(result.numerical_rank) == cutoff) {
                ++result.numerical_rank;
            }
        }
    }
    result.retained_order = options.order > 0 ? options.order : result.numerical_rank;
    if (result.retained_order <= 0 || result.retained_order > result.numerical_rank) {
        throw std::invalid_argument("ERA order exceeds the resolved Hankel rank");
    }
    const Eigen::Index order = result.retained_order;
    result.hankel_singular_values =
        singular.unaryExpr([exponent](double value) { return std::scalbn(value, exponent); });
    if (!result.hankel_singular_values.allFinite() ||
        (result.hankel_singular_values.head(order).array() <= 0.0).any()) {
        throw std::runtime_error("Retained ERA Hankel singular values are not representable");
    }
    result.relative_hankel_truncation_error =
        order < singular.size()
            ? singular.tail(singular.size() - order).stableNorm() / singular.stableNorm()
            : 0.0;

    const auto u = svd.matrixU().leftCols(order);
    const auto v = svd.matrixV().leftCols(order);
    const Vector normalized_root = singular.head(order).cwiseSqrt();
    const Vector inverse_root = normalized_root.cwiseInverse();
    const Vector physical_root = std::sqrt(std::scalbn(1.0, exponent)) * normalized_root;
    const Matrix shift = u.transpose() * h1 * v;
    result.model.A = inverse_root.asDiagonal() * shift * inverse_root.asDiagonal();
    result.model.B = physical_root.asDiagonal() * v.topRows(m).transpose();
    result.model.C = u.topRows(p) * physical_root.asDiagonal();
    result.model.D = markov_parameters.front();
    result.model.sample_time = sample_time;
    if (!result.model.A.allFinite() || !result.model.B.allFinite() || !result.model.C.allFinite() ||
        !std::isfinite(result.relative_hankel_truncation_error)) {
        throw std::runtime_error("ERA realization is not representable");
    }
    reconstruction_diagnostics(result, markov_parameters);
    return result;
}

} // namespace control_library
