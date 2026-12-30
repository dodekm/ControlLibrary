#include <control_library/first_order_hold.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <unsupported/Eigen/MatrixFunctions>
#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {

using Eigen::Index;

struct HoldBlocks {
    Matrix transition, start, end;
};

void require_finite(const Matrix& value) {
    if (!value.allFinite())
        throw std::overflow_error("First-order-hold discretization exceeded numerical range");
}

// Multiply/divide quantities without forming an out-of-range intermediate
// in physical units. All denominator factors are finite and nonzero.
double scaled_ratio(std::initializer_list<double> numerators,
                    std::initializer_list<double> denominators = {}) {
    double fraction = 1.0;
    int exponent = 0;
    for (double value : numerators) {
        if (value == 0.0)
            return 0.0;
        int e = 0;
        fraction *= std::frexp(value, &e);
        exponent += e;
    }
    for (double value : denominators) {
        int e = 0;
        fraction /= std::frexp(value, &e);
        exponent -= e;
    }
    return std::scalbn(fraction, exponent);
}

HoldBlocks diagonal_hold(const Matrix& dynamics, const Matrix& input, double interval) {
    const Index n = dynamics.rows(), m = input.cols();
    HoldBlocks result{Matrix::Zero(n, n), Matrix(n, m), Matrix(n, m)};
    for (Index i = 0; i < n; ++i) {
        const double a = dynamics(i, i);
        const double x = a * interval;
        const double phi = std::exp(x);
        if (!std::isfinite(phi))
            throw std::overflow_error("First-order-hold transition exceeded numerical range");
        result.transition(i, i) = phi;
        if (std::abs(x) <= 0.5) {
            // In reversed time, the start/end weights are s and 1-s.
            // These series stay accurate even at x=0 and avoid cancellation.
            double term = 1.0, s0 = 0.5, s1 = 0.5;
            for (int k = 1; k <= 32; ++k) {
                term *= x / k;
                s0 += term / (k + 2.0);
                s1 += term / ((k + 1.0) * (k + 2.0));
            }
            for (Index j = 0; j < m; ++j) {
                result.start(i, j) = scaled_ratio({input(i, j), interval, s0});
                result.end(i, j) = scaled_ratio({input(i, j), interval, s1});
            }
        } else if (x < 0.0) {
            // The start coefficient is B*(1+exp(x)*(x-1))/(a^2*T).
            // Preserve a small start weight at very stiff decay, including
            // when a*T itself overflows negatively.
            const double numerator = std::isfinite(x) ? std::fma(phi, x - 1.0, 1.0) : 1.0;
            const double end_factor = 1.0 - std::expm1(x) / x;
            for (Index j = 0; j < m; ++j) {
                result.start(i, j) = scaled_ratio({input(i, j), numerator}, {a, a, interval});
                result.end(i, j) = scaled_ratio({-input(i, j), end_factor}, {a});
            }
        } else {
            // Positive x: avoid multiplying exp(x) by x, which can overflow
            // even while the state transition and individual weights fit.
            const double start_factor = std::fma(phi, 1.0 - 1.0 / x, 1.0 / x);
            const double end_factor = std::expm1(x) / x - 1.0;
            for (Index j = 0; j < m; ++j) {
                result.start(i, j) = scaled_ratio({input(i, j), start_factor}, {a});
                result.end(i, j) = scaled_ratio({input(i, j), end_factor}, {a});
            }
        }
    }
    require_finite(result.start);
    require_finite(result.end);
    return result;
}

// A column represents physical values as mantissa * 2^exponent. Independent
// columns and the two moments maintain separate exponents throughout.
struct ScaledColumns {
    Matrix mantissa;
    std::vector<int> exponent;
};

void normalize(ScaledColumns& columns) {
    require_finite(columns.mantissa);
    for (Index j = 0; j < columns.mantissa.cols(); ++j) {
        const double largest = columns.mantissa.col(j).cwiseAbs().maxCoeff();
        if (largest == 0.0) {
            columns.exponent[j] = 0;
            continue;
        }
        int adjustment = 0;
        std::frexp(largest, &adjustment);
        if (adjustment == 0)
            continue;
        for (Index i = 0; i < columns.mantissa.rows(); ++i) {
            const double value = columns.mantissa(i, j);
            const double scaled = std::scalbn(value, -adjustment);
            if (std::scalbn(scaled, adjustment) != value)
                throw std::overflow_error("First-order-hold column scaling would lose entries");
            columns.mantissa(i, j) = scaled;
        }
        columns.exponent[j] += adjustment;
    }
}

ScaledColumns combine(Matrix left, const std::vector<int>& left_exp,
                      const Matrix& right, const std::vector<int>& right_exp) {
    require_finite(left);
    require_finite(right);
    ScaledColumns result{std::move(left), left_exp};
    for (Index j = 0; j < result.mantissa.cols(); ++j) {
        const bool left_zero = result.mantissa.col(j).isZero(0.0);
        const bool right_zero = right.col(j).isZero(0.0);
        if (right_zero)
            continue;
        if (left_zero) {
            result.mantissa.col(j) = right.col(j);
            result.exponent[j] = right_exp[j];
            continue;
        }
        const int exponent = std::max(left_exp[j], right_exp[j]);
        result.exponent[j] = exponent;
        for (Index i = 0; i < result.mantissa.rows(); ++i) {
            const double a = result.mantissa(i, j), b = right(i, j);
            const double sa = std::scalbn(a, left_exp[j] - exponent);
            const double sb = std::scalbn(b, right_exp[j] - exponent);
            if (sa == 0.0 && sb == 0.0 && (a != 0.0 || b != 0.0))
                throw std::overflow_error("First-order-hold moment scaling would lose entries");
            result.mantissa(i, j) = sa + sb;
        }
    }
    normalize(result);
    return result;
}

Matrix restore(ScaledColumns columns, double interval) {
    int exponent = 0;
    const double fraction = std::frexp(interval, &exponent);
    for (Index j = 0; j < columns.mantissa.cols(); ++j) {
        for (Index i = 0; i < columns.mantissa.rows(); ++i) {
            // Normalize an individual coefficient first, so multiplying by
            // the interval fraction cannot round away a subnormal mantissa.
            int entry_exponent = 0;
            const double entry = std::frexp(columns.mantissa(i, j), &entry_exponent);
            columns.mantissa(i, j) =
                std::scalbn(entry * fraction, columns.exponent[j] + exponent + entry_exponent);
        }
    }
    require_finite(columns.mantissa);
    return std::move(columns.mantissa);
}

// Only when normalizing an original input column would lose information,
// use several disjoint exponent bands for that same input. FOH moments are
// linear in B; these are numerical work columns, not new physical ports.
constexpr int input_band_width = 512;
constexpr int first_input_exponent =
    std::numeric_limits<double>::min_exponent - std::numeric_limits<double>::digits + 1;
constexpr std::size_t input_band_count =
    (std::numeric_limits<double>::max_exponent - first_input_exponent) / input_band_width + 1;
using InputBandMap = std::vector<std::array<Index, input_band_count>>;

std::size_t input_band(double value) {
    int exponent = 0;
    std::frexp(value, &exponent);
    return static_cast<std::size_t>((exponent - first_input_exponent) / input_band_width);
}

#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
ScaledColumns split_input_bands(const Matrix& input, InputBandMap& mapping) {
    mapping.resize(static_cast<std::size_t>(input.cols()));
    Index columns = 0;
    for (Index j = 0; j < input.cols(); ++j) {
        auto& bands = mapping[static_cast<std::size_t>(j)];
        bands.fill(-1);
        for (Index i = 0; i < input.rows(); ++i) {
            if (input(i, j) == 0.0) continue;
            auto& target = bands[input_band(input(i, j))];
            if (target < 0) {
                if (columns == std::numeric_limits<Index>::max())
                    throw std::overflow_error("Too many first-order-hold input bands");
                target = columns++;
            }
        }
    }
    if (input.rows() > 0 && columns > std::numeric_limits<Index>::max() / input.rows())
        throw std::overflow_error("First-order-hold input band dimensions exceed range");
    ScaledColumns result{Matrix::Zero(input.rows(), columns),
                         std::vector<int>(static_cast<std::size_t>(columns), 0)};
    for (Index j = 0; j < input.cols(); ++j) {
        for (Index i = 0; i < input.rows(); ++i) {
            const double value = input(i, j);
            if (value != 0.0)
                result.mantissa(i, mapping[static_cast<std::size_t>(j)][input_band(value)]) = value;
        }
    }
    normalize(result);
    return result;
}

#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
Matrix restore_input_bands(const ScaledColumns& columns, const InputBandMap& mapping,
                           double interval) {
    using Sum = detail::QuadraticCostAccumulator;
    int time_exp = 0;
    const auto time_fraction = Sum::split(std::frexp(interval, &time_exp));
    Matrix result = Matrix::Zero(columns.mantissa.rows(), static_cast<Index>(mapping.size()));
    for (Index j = 0; j < result.cols(); ++j) {
        const auto& groups = mapping[static_cast<std::size_t>(j)];
        for (Index i = 0; i < result.rows(); ++i) {
            Sum sum;
            for (Index k : groups) {
                if (k < 0 || columns.mantissa(i, k) == 0.0) continue;
                auto factor = Sum::split(columns.mantissa(i, k));
                const int shift = columns.exponent[k] + time_exp;
                // Keep the adjusted factor comfortably inside the exact
                // three-binary64-product accumulator range. Extreme moments
                // outside this conservative replay domain remain errors,
                // rather than being silently rounded away.
                const int physical_exponent =
                    factor.exponent + std::numeric_limits<double>::digits + shift;
                constexpr int safe_limit = 3 * std::numeric_limits<double>::max_exponent;
                if (physical_exponent < -safe_limit || physical_exponent > safe_limit)
                    throw std::overflow_error("First-order-hold input band exponent exceeds range");
                factor.exponent += shift;
                // Accumulate the represented moment mantissas and physical
                // interval before rounding each returned coefficient.
                sum.add(factor, time_fraction, 1.0, false);
            }
            result(i, j) = sum.finish();
        }
    }
    require_finite(result);
    return result;
}

HoldBlocks coupled_hold(const Matrix& dynamics, const Matrix& input, double interval) {
    const Index n = dynamics.rows();
    const double largest = dynamics.cwiseAbs().maxCoeff();
    const double row_factor =
        dynamics.cwiseAbs().unaryExpr([largest](double v) { return v / largest; })
            .rowwise().sum().maxCoeff();
    int a_exp = 0, t_exp = 0, row_exp = 0, adjustment = 0;
    const double a_fraction = std::frexp(largest, &a_exp);
    const double t_fraction = std::frexp(interval, &t_exp);
    const double row_fraction = std::frexp(row_factor, &row_exp);
    const double norm_fraction =
        std::frexp(a_fraction * row_fraction * t_fraction, &adjustment);
    // Choose a dyadic time subdivision without overflowing A*T or rounding
    // a tiny physical substep to zero. The infinity norm is at most 1/2.
    const int subdivisions = std::max(0, a_exp + t_exp + row_exp + adjustment +
                                           static_cast<int>(norm_fraction > 0.5));
    Matrix f(n, n);
    for (Index i = 0; i < dynamics.size(); ++i) {
        int entry_exp = 0;
        const double entry = std::frexp(dynamics.data()[i], &entry_exp);
        f.data()[i] = std::scalbn(entry * t_fraction, entry_exp + t_exp - subdivisions);
        if (subdivisions > 0 && dynamics.data()[i] != 0.0 && f.data()[i] == 0.0)
            throw std::overflow_error("First-order-hold short dynamics would lose entries");
    }
    Matrix phi = f.exp();
    require_finite(phi);

    ScaledColumns normalized{input, std::vector<int>(static_cast<std::size_t>(input.cols()), 0)};
    InputBandMap input_bands;
    // The original input was validated as finite. Catch only this initial
    // normalization failure, not failures of dynamics or moment propagation.
    try {
        normalize(normalized);
    } catch (const std::overflow_error&) {
        normalized = split_input_bands(input, input_bands);
    }
    const Index m = normalized.mantissa.cols();
    Matrix term = normalized.mantissa;
    // Initially keep twice each average in the mantissa. The exponent is
    // reduced once after the sum, avoiding an early rounding of tiny entries.
    Matrix average_start = term, average_end = term;
    if (m > 0) {
        // Sum the two independent Taylor moments on a short interval, where
        // ||f||_infinity <= 1/2. Keep the first n Krylov terms unless the
        // sequence vanishes; otherwise a delayed input direction could be lost.
        double bound = 1.0;
        const double norm = f.cwiseAbs().rowwise().sum().maxCoeff();
        constexpr double tolerance = std::numeric_limits<double>::epsilon() / 32.0;
        for (int k = 1; k <= 256; ++k) {
            term = ((f * term) / static_cast<double>(k)).eval();
            average_start += (2.0 / (k + 2.0)) * term;
            average_end += (2.0 / ((k + 1.0) * (k + 2.0))) * term;
            bound *= norm / k;
            if (term.isZero(0.0) || (k >= n - 1 && bound <= tolerance))
                break;
            if (k == 256)
                throw std::runtime_error("First-order-hold Taylor series did not resolve");
        }
    }
    for (int& exponent : normalized.exponent)
        --exponent;
    ScaledColumns start{std::move(average_start), normalized.exponent},
        end{std::move(average_end), normalized.exponent};
    normalize(start);
    normalize(end);

    const auto offset = [](std::vector<int> exponents, int shift) {
        for (auto& exponent : exponents)
            exponent += shift;
        return exponents;
    };
    for (int step = 0; step < subdivisions; ++step) {
        // Compose two linearly interpolated half intervals using the midpoint
        // input (u0+u1)/2. Work with moments divided by their interval lengths,
        // so doubling the interval itself cannot overflow either moment.
        if (m > 0) {
            Matrix scaled_phi = phi;
            int phi_exp = 0;
            std::frexp(phi.cwiseAbs().maxCoeff(), &phi_exp);
            // Normalize an extremely large/small transition before applying it
            // to a moment. Shaped exponents retain the physical product.
            if (std::abs(phi_exp) > 128) {
                for (Index i = 0; i < phi.size(); ++i) {
                    const double original = phi.data()[i];
                    scaled_phi.data()[i] = std::scalbn(original, -phi_exp);
                    if (std::scalbn(scaled_phi.data()[i], phi_exp) != original)
                        throw std::overflow_error("First-order-hold transition scaling would lose entries");
                }
            } else {
                phi_exp = 0;
            }
            const Matrix ps = scaled_phi * start.mantissa, pe = scaled_phi * end.mantissa;
            auto next_start = combine(ps, offset(start.exponent, phi_exp - 1),
                                       start.mantissa, offset(start.exponent, -2));
            next_start = combine(std::move(next_start.mantissa), next_start.exponent,
                                 pe, offset(end.exponent, phi_exp - 2));
            auto next_end = combine(pe, offset(end.exponent, phi_exp - 2),
                                     end.mantissa, offset(end.exponent, -1));
            next_end = combine(std::move(next_end.mantissa), next_end.exponent,
                               start.mantissa, offset(start.exponent, -2));
            start = std::move(next_start);
            end = std::move(next_end);
        }
        phi = (phi * phi).eval();
        require_finite(phi);
    }
    if (!input_bands.empty()) {
        return {std::move(phi), restore_input_bands(start, input_bands, interval),
                restore_input_bands(end, input_bands, interval)};
    }
    return {std::move(phi), restore(std::move(start), interval),
            restore(std::move(end), interval)};
}

// Separate exactly independent state dynamics before choosing time scales.
// Shared input columns are allowed: they are held functions, not couplings.
std::vector<std::vector<Index>> independent_blocks(const Matrix& a) {
    const Index n = a.rows();
    std::vector<std::vector<Index>> blocks;
    std::vector<bool> visited(static_cast<std::size_t>(n), false);
    Index remaining = n;
    for (Index i = 0; i < n; ++i) {
        if (visited[i])
            continue;
        auto& block = blocks.emplace_back();
        block.push_back(i);
        visited[i] = true;
        --remaining;
        for (std::size_t k = 0; k < block.size() && remaining; ++k) {
            const Index row = block[k];
            for (Index col = 0; col < n; ++col) {
                if (!visited[col] && (a(row, col) != 0.0 || a(col, row) != 0.0)) {
                    block.push_back(col);
                    visited[col] = true;
                    --remaining;
                }
            }
        }
        if (block.size() == static_cast<std::size_t>(n))
            return {};
    }
    return blocks;
}

HoldBlocks hold_blocks(const Matrix& dynamics, const Matrix& input, double interval) {
    if (dynamics.isDiagonal(0.0))
        return diagonal_hold(dynamics, input, interval);
    const auto blocks = independent_blocks(dynamics);
    if (blocks.empty())
        return coupled_hold(dynamics, input, interval);
    const Index n = dynamics.rows(), m = input.cols();
    HoldBlocks result{Matrix::Zero(n, n), Matrix(n, m), Matrix(n, m)};
    for (const auto& indices : blocks) {
        const Index size = static_cast<Index>(indices.size());
        Matrix a(size, size), b(size, m);
        for (Index i = 0; i < size; ++i) {
            b.row(i) = input.row(indices[i]);
            for (Index j = 0; j < size; ++j)
                a(i, j) = dynamics(indices[i], indices[j]);
        }
        const auto block = size == 1 ? diagonal_hold(a, b, interval)
                                     : coupled_hold(a, b, interval);
        for (Index i = 0; i < size; ++i) {
            result.start.row(indices[i]) = block.start.row(i);
            result.end.row(indices[i]) = block.end.row(i);
            for (Index j = 0; j < size; ++j)
                result.transition(indices[i], indices[j]) = block.transition(i, j);
        }
    }
    return result;
}

} // namespace

FirstOrderHoldStateSpace discretize_foh(const ContinuousStateSpace& model, double sample_time) {
    validate(model);
    if (!std::isfinite(sample_time) || sample_time <= 0.0)
        throw std::invalid_argument("First-order-hold sample time must be finite and positive");
    auto result = hold_blocks(model.A, model.B, sample_time);
    return {std::move(result.transition), std::move(result.start), std::move(result.end),
            model.C, model.D, sample_time};
}

} // namespace control_library
