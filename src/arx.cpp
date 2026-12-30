#include <control_library/arx.hpp>

#include "projected_svd.hpp"
#include "quadratic_cost_accumulator.hpp"

#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <optional>
#include <limits>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {

using Index = Eigen::Index;

struct Layout {
    Index history;
    Index terms;
    Index channels;
};

Layout layout(const ArxStructure& structure) {
    constexpr Index limit = std::numeric_limits<Index>::max();
    if (structure.output_order < 0 || structure.inputs.empty() ||
        structure.inputs.size() > static_cast<std::size_t>(limit) ||
        !std::isfinite(structure.sample_time) || structure.sample_time <= 0.0)
        throw std::invalid_argument("Invalid ARX output order, channel count or sample time");

    Layout size{structure.output_order, structure.output_order,
                static_cast<Index>(structure.inputs.size())};
    for (const auto& channel : structure.inputs) {
        if (channel.taps <= 0 || channel.delay < 0 || channel.taps > limit - size.terms ||
            channel.taps - 1 > limit - channel.delay)
            throw std::invalid_argument("Invalid or unrepresentable ARX tap count or delay");
        size.terms += channel.taps;
        size.history = std::max(size.history, channel.delay + (channel.taps - 1));
    }
    return size;
}

Layout checked_model(const ArxModel& model) {
    const auto size = layout(model.structure);
    if (model.coefficients.size() != size.terms || !model.coefficients.allFinite())
        throw std::invalid_argument("Invalid ARX model coefficients");
    return size;
}

void check_record(const Layout& size, const Matrix& inputs, const Vector& outputs, bool free_run) {
    if (inputs.rows() != size.channels || inputs.cols() <= size.history ||
        outputs.size() != (free_run ? size.history : inputs.cols()) || !inputs.allFinite() ||
        !outputs.allFinite())
        throw std::invalid_argument("Invalid ARX record, insufficient samples or wrong history");
}

void check_dense_size(Index rows, Index cols) {
    if (rows > std::numeric_limits<Index>::max() / cols ||
        static_cast<std::size_t>(rows) > std::numeric_limits<std::size_t>::max() /
                                             sizeof(double) / static_cast<std::size_t>(cols))
        throw std::invalid_argument("ARX dense allocation size is not representable");
}

// Keep the sample convention identical for fitting and both forecast modes.
template <class OutputAt, class Emit>
void features(const ArxStructure& structure, const Matrix& inputs, Index k, OutputAt output_at,
              Emit emit) {
    Index term = 0;
    for (Index i = 0; i < structure.output_order; ++i)
        emit(term++, output_at(k - 1 - i));
    for (Index j = 0; j < inputs.rows(); ++j) {
        const auto& channel = structure.inputs[static_cast<std::size_t>(j)];
        for (Index i = 0; i < channel.taps; ++i)
            emit(term++, inputs(j, k - channel.delay - i));
    }
}

// Retain the ordered binary64 reduction for ordinary samples. Replay only
// when intermediate range or a small result relative to the products threatens
// the answer. The fixed-size signed binary accumulator sums the exact products
// before rounding once (including representable subnormal results).
template <class Terms>
double guarded_arx_dot(const Terms& terms, double cancellation_ratio) {
    double prediction = 0.0;
    double peak = 0.0;
    bool tiny_product = false;
    terms([&](double coefficient, double value) {
        const double product = coefficient * value;
        prediction += product;
        const double magnitude = std::abs(product);
        peak = std::max(peak, magnitude);
        if (magnitude < std::numeric_limits<double>::min() && coefficient != 0.0 && value != 0.0)
            tiny_product = true;
    });
    const double range_limit = 0.5 * std::numeric_limits<double>::max();
    if (!(std::abs(prediction) < range_limit) || tiny_product || peak >= range_limit ||
        (peak != 0.0 && std::abs(prediction) <= cancellation_ratio * peak)) {
        detail::QuadraticCostAccumulator exact;
        terms([&](double coefficient, double value) {
            if (coefficient != 0.0 && value != 0.0)
                exact.add(detail::QuadraticCostAccumulator::split(coefficient),
                          detail::QuadraticCostAccumulator::split(value), 1.0, false);
        });
        prediction = exact.finish();
    }
    if (!std::isfinite(prediction))
        throw std::runtime_error("ARX prediction is not representable");
    return prediction;
}

// A record confined to a conservative binade window cannot have a product
// overflow or underflow. Its global coefficient/value bound is no smaller
// than the actual largest product, so it can also screen for cancellation
// without adding a max/underflow check to every tap of an ordinary sample.
struct ForecastRange {
    bool ordinary{true};
    double coefficient_peak{};
    double value_peak{};

    void observe(double value, double& peak) {
        const double magnitude = std::abs(value);
        if (magnitude != 0.0 && (magnitude < 0x1p-500 || magnitude > 0x1p500))
            ordinary = false;
        peak = std::max(peak, magnitude);
    }
};

Vector forecast_validated(const ArxModel& model, const Layout& size, const Matrix& inputs,
                          const Vector& outputs, bool free_run) {
    Vector predictions(inputs.cols() - size.history);
    const auto output_at = [&](Index t) {
        return free_run && t >= size.history ? predictions(t - size.history) : outputs(t);
    };
    const double cancellation_ratio = std::sqrt(std::numeric_limits<double>::epsilon()) *
                                      static_cast<double>(size.terms);
    ForecastRange range;
    // Inputs and outputs were already validated; these are finite-value bounds.
    for (Index i = 0; i < model.coefficients.size() && range.ordinary; ++i)
        range.observe(model.coefficients(i), range.coefficient_peak);
    for (Index i = 0; i < inputs.size() && range.ordinary; ++i)
        range.observe(inputs.data()[i], range.value_peak);
    for (Index i = 0; i < outputs.size() && range.ordinary; ++i)
        range.observe(outputs(i), range.value_peak);
    double threshold = range.ordinary ? cancellation_ratio * (range.coefficient_peak * range.value_peak) : 0.0;
    for (Index k = size.history; k < inputs.cols(); ++k) {
        const auto terms = [&](const auto& emit) {
            features(model.structure, inputs, k, output_at,
                     [&](Index i, double value) { emit(model.coefficients(i), value); });
        };
        double prediction = 0.0;
        if (range.ordinary) {
            terms([&](double coefficient, double value) { prediction += coefficient * value; });
            // A conservative bound avoids false negatives; a suspicious sample
            // is then checked with its actual tap magnitudes and exact fallback.
            const double magnitude = std::abs(prediction);
            if (!(magnitude < 0.5 * std::numeric_limits<double>::max()) ||
                (threshold != 0.0 && magnitude <= threshold))
                prediction = guarded_arx_dot(terms, cancellation_ratio);
        } else {
            prediction = guarded_arx_dot(terms, cancellation_ratio);
        }
        if (free_run && range.ordinary) {
            const double previous_peak = range.value_peak;
            range.observe(prediction, range.value_peak);
            if (range.ordinary && range.value_peak > previous_peak)
                threshold = cancellation_ratio * (range.coefficient_peak * range.value_peak);
        }
        predictions(k - size.history) = prediction;
    }
    return predictions;
}

Vector forecast(const ArxModel& model, const Matrix& inputs, const Vector& outputs, bool free_run) {
    const auto size = checked_model(model);
    check_record(size, inputs, outputs, free_run);
    return forecast_validated(model, size, inputs, outputs, free_run);
}

// Evaluate p*s/(s*s+lambda) without squaring an unscaled singular value or
// forming a potentially unrepresentable intermediate reciprocal.
double ridge_component(double p, double s, double lambda) {
    if (s == 0.0 || p == 0.0)
        return 0.0;
    int ep, es, scale;
    const double mp = std::frexp(p, &ep);
    const double ms = std::frexp(s, &es);
    std::frexp(std::max(s, std::sqrt(lambda)), &scale);
    const double scaled = std::ldexp(s, -scale);
    const double denominator = scaled * scaled + std::ldexp(lambda, -2 * scale);
    return std::ldexp(mp * ms / denominator, ep + es - 2 * scale);
}

// Only replay a severely separated, exactly row-disjoint lag design.
// In that case the columns are orthogonal in original physical units and the
// objective splits into independent scalar terms. This avoids changing the
// meaning of ridge by normalizing the columns or discarding weak directions.
using ExactSum = detail::QuadraticCostAccumulator;

bool odd_ratio_significand(double value) {
    const double magnitude = std::abs(value);
    if (magnitude < std::numeric_limits<double>::min())
        return (static_cast<std::uint64_t>(magnitude / std::numeric_limits<double>::denorm_min()) & 1U) != 0;
    int exponent = 0;
    const double fraction = std::frexp(magnitude, &exponent);
    return (static_cast<std::uint64_t>(std::scalbn(fraction, std::numeric_limits<double>::digits)) & 1U) != 0;
}

double disjoint_component(const Matrix& design, Index col, const ExactSum& numerator,
                          ExactSum::Scaled denominator, double ridge) {
    auto response_sum = numerator;
    const auto response = response_sum.finish_scaled();
    if (response.fraction == 0.0) return 0.0;
    const double inf = std::numeric_limits<double>::infinity();
    const double maximum = std::numeric_limits<double>::max();
    const double end_gap = std::scalbn(1.0, std::numeric_limits<double>::max_exponent -
                                           std::numeric_limits<double>::digits);
    double q = std::scalbn(response.fraction / denominator.fraction,
                           response.exponent - denominator.exponent);
    if (!std::isfinite(q)) q = std::copysign(maximum, q);
    const auto ridge_factor = ExactSum::split(ridge);
    const auto one = ExactSum::split(1.0);
    // Certify rounding of the independent coefficient using neighboring
    // midpoints. The raw denominator can be below the smallest double, and a
    // ridge-dominated numerator can be subnormal or above the finite range.
    for (int attempt = 0; attempt < 8; ++attempt) {
        const double up = std::nextafter(q, inf), down = std::nextafter(q, -inf);
        const auto compare = [&](double gap) {
            auto difference = numerator;
            for (Index i = 0; i < design.rows(); ++i) {
                const double x = design(i, col);
                if (x == 0.0) continue;
                const auto f = ExactSum::split(x);
                if (q != 0.0) difference.add(f, f, -q, false);
                if (gap != 0.0) difference.add(f, f, -gap, true);
            }
            if (ridge != 0.0) {
                if (q != 0.0) difference.add(ridge_factor, one, -q, false);
                if (gap != 0.0) difference.add(ridge_factor, one, -gap, true);
            }
            return difference.finish_scaled().fraction;
        };
        const bool odd = odd_ratio_significand(q);
        const double above = compare(std::isfinite(up) ? up - q : end_gap);
        if (above > 0.0 || (above == 0.0 && odd)) {
            if (!std::isfinite(up)) throw std::runtime_error("ARX fit is not representable");
            q = up;
            continue;
        }
        const double below = compare(std::isfinite(down) ? down - q : -end_gap);
        if (below < 0.0 || (below == 0.0 && odd)) {
            if (!std::isfinite(down)) throw std::runtime_error("ARX fit is not representable");
            q = down;
            continue;
        }
        return q;
    }
    throw std::runtime_error("ARX independent coefficient could not be rounded");
}

// Certify the represented column norm without squaring a floating-point
// approximation. The midpoint square is q^2 + q*gap + gap^2/4, also valid
// for the neighboring subnormal and finite/infinite rounding boundaries.
double disjoint_singular(const ExactSum& square_sum) {
    auto copy = square_sum;
    auto square = copy.finish_scaled();
    if (square.fraction == 0.0) return 0.0;
    if (square.exponent % 2 != 0) {
        square.fraction *= 2.0;
        --square.exponent;
    }
    const double inf = std::numeric_limits<double>::infinity();
    const double maximum = std::numeric_limits<double>::max();
    const double end_gap = std::scalbn(1.0, std::numeric_limits<double>::max_exponent -
                                           std::numeric_limits<double>::digits);
    double q = std::scalbn(std::sqrt(square.fraction), square.exponent / 2);
    if (!std::isfinite(q)) q = maximum;
    for (int attempt = 0; attempt < 8; ++attempt) {
        const double up = std::nextafter(q, inf), down = std::nextafter(q, 0.0);
        const auto z = ExactSum::split(q);
        const auto compare = [&](double gap) {
            const auto g = ExactSum::split(gap);
            auto difference = square_sum;
            if (q != 0.0) difference.add(z, z, -1.0, false);
            if (gap != 0.0) {
                difference.add(z, g, -1.0, false);
                difference.add(g, g, -0.25, false);
            }
            return difference.finish_scaled().fraction;
        };
        const bool odd = odd_ratio_significand(q);
        const double above = compare(std::isfinite(up) ? up - q : end_gap);
        if (above > 0.0 || (above == 0.0 && odd)) {
            if (!std::isfinite(up)) throw std::runtime_error("ARX singular value is not representable");
            q = up;
            continue;
        }
        const double below = compare(down - q);
        if (below < 0.0 || (below == 0.0 && odd)) {
            q = down;
            continue;
        }
        return q;
    }
    throw std::runtime_error("ARX independent singular value could not be rounded");
}

struct DisjointFit {
    Vector singular_values;
    Vector coefficients;
    Index rank{};
};

#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold,gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
std::optional<DisjointFit> replay_disjoint_design(const Matrix& design,
        const Eigen::Ref<const Vector>& observations, const ArxFitOptions& options) {
    // A small computed singular value alone does not establish an independent
    // direction. Require two actual nonzero column magnitudes separated by
    // the square-underflow range, then verify every represented row exactly.
    double peak = 0.0, smallest = std::numeric_limits<double>::infinity();
    for (Index j = 0; j < design.cols(); ++j) {
        const double magnitude = design.col(j).cwiseAbs().maxCoeff();
        peak = std::max(peak, magnitude);
        if (magnitude != 0.0) smallest = std::min(smallest, magnitude);
    }
    if (!(peak > 0.0 && smallest / peak < 0x1p-511)) return std::nullopt;
    for (Index i = 0; i < design.rows(); ++i) {
        bool occupied = false;
        for (Index j = 0; j < design.cols(); ++j) {
            if (design(i, j) == 0.0) continue;
            if (occupied) return std::nullopt;
            occupied = true;
        }
    }

    auto squared_norm = [&](Index j) {
        ExactSum square;
        for (Index i = 0; i < design.rows(); ++i) {
            if (design(i, j) == 0.0) continue;
            const auto x = ExactSum::split(design(i, j));
            square.add(x, x, 1.0, false);
        }
        return square;
    };
    DisjointFit result{Vector(design.cols()), Vector::Zero(design.cols()), 0};
    for (Index j = 0; j < design.cols(); ++j)
        result.singular_values(j) = disjoint_singular(squared_norm(j));
    // Preserve the established strict comparison against the represented raw
    // cutoff; positive ridge includes every nonzero independent direction.
    const double cutoff = options.relative_rank_tolerance * result.singular_values.maxCoeff();
    for (Index j = 0; j < design.cols(); ++j) {
        const double singular = result.singular_values(j);
        if (singular > cutoff) ++result.rank;
        if (singular == 0.0 || (options.ridge == 0.0 && singular <= cutoff)) continue;
        auto denominator_sum = squared_norm(j);
        if (options.ridge != 0.0)
            denominator_sum.add(ExactSum::split(options.ridge), ExactSum::split(1.0), 1.0, false);
        const auto denominator = denominator_sum.finish_scaled();
        ExactSum numerator;
        for (Index i = 0; i < design.rows(); ++i) {
            if (design(i, j) != 0.0 && observations(i) != 0.0)
                numerator.add(ExactSum::split(design(i, j)), ExactSum::split(observations(i)), 1.0, false);
        }
        result.coefficients(j) = disjoint_component(design, j, numerator, denominator, options.ridge);
    }
    std::sort(result.singular_values.data(), result.singular_values.data() + result.singular_values.size(),
              std::greater<double>());
    return result;
}

detail::ProjectedSvd decompose_design(const Matrix& design,
                                      const Eigen::Ref<const Vector>& observations) {
    if (auto tall = detail::decompose_tall_design(design, observations))
        return std::move(*tall);
    const Eigen::JacobiSVD<Matrix> svd(design, Eigen::ComputeThinU | Eigen::ComputeThinV);
    if (svd.info() != Eigen::Success || !svd.singularValues().allFinite())
        throw std::runtime_error("ARX singular value decomposition failed");
    // A row of exactly zero regressors contributes an additive constant to
    // the objective. Like the tall QR path, exclude its observed value from
    // the projection: even the direct SVD's computed left vectors can have
    // rounded nonzero entries on these rows. Keep original data for residuals.
    // Allocate a copy only if an actual nonzero constant observation exists.
    Vector informative;
    for (Index i = 0; i < design.rows(); ++i) {
        if (observations(i) != 0.0 && design(i, 0) == 0.0 &&
            (design.row(i).array() == 0.0).all()) {
            if (informative.size() == 0) informative = observations;
            informative(i) = 0.0;
        }
    }
    if (informative.size() != 0)
        return {svd.singularValues(), svd.matrixU().transpose() * informative, svd.matrixV()};
    return {svd.singularValues(), svd.matrixU().transpose() * observations, svd.matrixV()};
}

} // namespace

ArxFitResult fit_arx(const ArxStructure& structure, const Matrix& inputs, const Vector& outputs,
                     const ArxFitOptions& options) {
    const auto size = layout(structure);
    check_record(size, inputs, outputs, false);
    if (!std::isfinite(options.ridge) || options.ridge < 0.0 ||
        !std::isfinite(options.relative_rank_tolerance) || options.relative_rank_tolerance < 0.0 ||
        options.relative_rank_tolerance >= 1.0)
        throw std::invalid_argument("Invalid ARX regularization or rank tolerance");

    const Index rows = inputs.cols() - size.history;
    check_dense_size(rows, size.terms);
    Matrix design(rows, size.terms);
    // Fill each lag column in its contiguous storage order. The segment
    // offsets are exactly the features() convention used for prediction.
    Index term = 0;
    for (Index i = 0; i < structure.output_order; ++i)
        design.col(term++) = outputs.segment(size.history - 1 - i, rows);
    for (Index j = 0; j < size.channels; ++j) {
        const auto& channel = structure.inputs[static_cast<std::size_t>(j)];
        for (Index i = 0; i < channel.taps; ++i)
            design.col(term++) = inputs.row(j).segment(size.history - channel.delay - i, rows).transpose();
    }
    auto decomposition = decompose_design(design, outputs.tail(rows));

    ArxFitResult result;
    result.history = size.history;
    result.model.structure = structure;
    std::optional<DisjointFit> independent;
    const auto& singular = decomposition.singular_values;
    if (rows >= size.terms && size.terms > 1 && singular(0) > 0.0 &&
        singular(singular.size() - 1) / singular(0) < 0x1p-511)
        independent = replay_disjoint_design(design, outputs.tail(rows), options);
    if (independent) {
        result.singular_values = std::move(independent->singular_values);
        result.rank = independent->rank;
        result.model.coefficients = std::move(independent->coefficients);
    } else {
        result.singular_values = std::move(decomposition.singular_values);
        const double cutoff = options.relative_rank_tolerance * result.singular_values(0);
        Vector& components = decomposition.projected_observations;
        if (!components.allFinite())
            throw std::runtime_error("ARX projected observations are not representable");
        for (Index i = 0; i < components.size(); ++i) {
            const double s = result.singular_values(i);
            if (s > cutoff)
                ++result.rank;
            if (options.ridge > 0.0)
                components(i) = ridge_component(components(i), s, options.ridge);
            else
                components(i) = s > cutoff ? components(i) / s : 0.0;
        }
        result.model.coefficients.noalias() = decomposition.right_vectors * components;
    }
    if (!result.model.coefficients.allFinite())
        throw std::runtime_error("ARX fit is not representable");
    // Use the identical measured-history reduction as public one-step prediction
    // so the diagnostic does not contradict a later forecast at difficult scales.
    result.residual = forecast_validated(result.model, size, inputs, outputs, false);
    result.residual = outputs.tail(rows) - result.residual;
    if (!result.residual.allFinite())
        throw std::runtime_error("ARX fit is not representable");
    if (!result.full_column_rank()) {
        result.message = "ARX design is rank deficient; data do not determine all coefficients";
        if (options.ridge == 0.0)
            result.status = NumericalStatus::numerical_failure;
    }
    return result;
}

Vector predict_arx_one_step(const ArxModel& model, const Matrix& inputs, const Vector& outputs) {
    return forecast(model, inputs, outputs, false);
}

Vector simulate_arx(const ArxModel& model, const Matrix& inputs, const Vector& output_prefix) {
    return forecast(model, inputs, output_prefix, true);
}

DiscreteStateSpace arx_state_space(const ArxModel& model, Index max_states) {
    const auto size = checked_model(model);
    const Index n = std::max<Index>(1, size.history);
    if (n > max_states)
        throw std::invalid_argument("ARX realization exceeds the state budget");
    check_dense_size(n, n);
    check_dense_size(n, size.channels);
    DiscreteStateSpace system{Matrix::Zero(n, n), Matrix::Zero(n, size.channels),
                              Matrix::Zero(1, n), Matrix::Zero(1, size.channels),
                              model.structure.sample_time};

    // Transposed companion: y = x0 + D*u and
    // x_i(next) = x_(i+1) + a_(i+1)*y + sum_j b_(j,i+1)*u_j.
    system.C(0, 0) = 1.0;
    if (n > 1)
        system.A.diagonal(1).setOnes();
    Index term = model.structure.output_order;
    system.A.col(0).head(term) = model.coefficients.head(term);
    for (Index j = 0; j < size.channels; ++j) {
        const auto& channel = model.structure.inputs[static_cast<std::size_t>(j)];
        for (Index i = 0; i < channel.taps; ++i) {
            const Index lag = channel.delay + i;
            if (lag == 0)
                system.D(0, j) = model.coefficients(term++);
            else
                system.B(lag - 1, j) = model.coefficients(term++);
        }
        // Combine the direct term and lag coefficient before rounding. A
        // separately formed product can overflow even when this entry is finite.
        const double direct = system.D(0, j);
        if (direct != 0.0) {
            for (Index i = 0; i < model.structure.output_order; ++i)
                system.B(i, j) = std::fma(system.A(i, 0), direct, system.B(i, j));
        }
    }
    if (!system.B.allFinite())
        throw std::runtime_error("ARX state-space realization is not representable");
    return system;
}

} // namespace control_library
