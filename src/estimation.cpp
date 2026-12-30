#include <control_library/continuous_discrete_ekf.hpp>

#include "differentiable_models_internal.hpp"
#include "ode_internal.hpp"
#include "positive_semidefinite.hpp"
#include "quadratic_cost_accumulator.hpp"
#include <Eigen/Cholesky>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace control_library {
namespace {
void check_covariance(const Matrix& covariance, Eigen::Index n, const char* label) {
    if (covariance.rows() != n || covariance.cols() != n) {
        throw std::invalid_argument(std::string(label) + " must match the declared dimensions");
    }
    detail::validate_positive_semidefinite(covariance, label);
}

void check_measurement_covariance(const Matrix& covariance, Eigen::Index n) {
    check_covariance(covariance, n, "Measurement covariance");
    if (n > 0 && Eigen::LLT<Matrix>(covariance).info() != Eigen::Success) {
        throw std::invalid_argument("Measurement covariance must be positive definite");
    }
}

constexpr double tiny_average_cutoff = 2.0 * std::numeric_limits<double>::min();

bool needs_tiny_average(double value) {
    return value != 0.0 && std::abs(value) < tiny_average_cutoff;
}

double covariance_pair_mean(double a, double b) {
    // When either nonzero half could become subnormal, add first. The
    // other operand can be at most a finite double, and the tiny addend
    // cannot cause overflow. For large values keep the overflow-safe halves.
    if (needs_tiny_average(a) || needs_tiny_average(b)) {
        return 0.5 * (a + b);
    }
    return 0.5 * a + 0.5 * b;
}

bool contains_tiny_average(const Matrix& value) {
    return ((value.array().abs() < tiny_average_cutoff) && (value.array() != 0.0)).any();
}

Matrix symm(const Matrix& value) {
    Matrix result = 0.5 * value + 0.5 * value.transpose();
    // A diagonal entry is already symmetric, even at the smallest subnormal.
    result.diagonal() = value.diagonal();
    if (contains_tiny_average(value)) {
        for (Eigen::Index j = 0; j < value.cols(); ++j) {
            for (Eigen::Index i = 0; i < j; ++i) {
                result(i, j) = result(j, i) = covariance_pair_mean(value(i, j), value(j, i));
            }
        }
    }
    return result;
}

constexpr Eigen::Index persistent_correction_workspace_min_state_dimension = 64;

void symmetrize_in_place(Matrix& value, Vector& workspace) {
    const bool tiny_entries = contains_tiny_average(value);
    for (Eigen::Index column = 0; column < value.cols(); ++column) {
        workspace.head(column).noalias() =
            0.5 * value.col(column).head(column) +
            0.5 * value.row(column).head(column).transpose();
        if (tiny_entries) {
            for (Eigen::Index i = 0; i < column; ++i) {
                workspace(i) = covariance_pair_mean(value(i, column), value(column, i));
            }
        }
        value.col(column).head(column) = workspace.head(column);
        value.row(column).head(column) = workspace.head(column).transpose();
    }
}

Matrix predict_covariance(const Matrix& transition, const Matrix& covariance, const Matrix& noise,
                          bool* diagonal_result = nullptr) {
    // Test exactly: even a tiny coupling can be important in mixed physical units.
    const bool diagonal_transition = transition.isDiagonal(0.0);
    if (diagonal_result) *diagonal_result = diagonal_transition;
    if (!diagonal_transition) {
        Matrix predicted = transition * covariance * transition.transpose();
        predicted += noise;
        // Symmetrize in place: the off-diagonal entries can differ by roundoff.
        for (Eigen::Index j = 0; j < predicted.cols(); ++j) {
            for (Eigen::Index i = 0; i < j; ++i) {
                const double mean = covariance_pair_mean(predicted(i, j), predicted(j, i));
                predicted(i, j) = predicted(j, i) = mean;
            }
        }
        return predicted;
    }

    // Random walks and independent modes retain all cross-covariances. Compute
    // each symmetric pair once in quadratic time, without a dense product.
    const auto diagonal = transition.diagonal();
    if ((diagonal.array() == 1.0).all()) {
        return covariance + noise;
    }
    const Eigen::Index n = diagonal.size();
    Matrix predicted(n, n);
    for (Eigen::Index j = 0; j < n; ++j) {
        for (Eigen::Index i = 0; i <= j; ++i) {
            // Apply the larger multiplier first. Otherwise a small intermediate
            // can underflow on just one side of the symmetric product.
            const double a = diagonal(i), b = diagonal(j);
            const double value = covariance(i, j);
            const double scaled = std::abs(a) > std::abs(b) ? (value * a) * b : (value * b) * a;
            predicted(i, j) = predicted(j, i) = scaled + noise(i, j);
        }
    }
    return predicted;
}

// Keep the caller's ordinary Eigen reduction order. A common conservative
// screen and exact signed-product row replay protects both the innovation
// (y-C*x-D*u) and linear state prediction (A*x+B*u). The template retains
// the existing innovation's sign, terms and coefficient bounds. For a
// structurally diagonal prediction, avoid scanning unrelated matrix entries.
template <bool Innovation>
Vector guarded_linear_rows(Vector result, const Matrix& first, const Vector& state,
                           const Matrix& second, const Vector& input,
                           const Vector* measurement, bool diagonal_first = false,
                           double* ordinary_allowance = nullptr) {
    // The optional scalar-output caller receives the existing ordinary
    // error screen, not a second innovation evaluation. Exact replay or
    // structural measurement retains zero extra ordinary allowance.
    if constexpr(Innovation)if(ordinary_allowance)*ordinary_allowance=0.0;
    if (result.size() == 0) return result;
    const double state_peak = state.size() ? state.cwiseAbs().maxCoeff() : 0.0;
    const double input_peak = input.size() ? input.cwiseAbs().maxCoeff() : 0.0;
    double first_peak = 0.0;
    if (state_peak != 0.0 && first.size()) {
        if constexpr (Innovation) first_peak = first.cwiseAbs().maxCoeff();
        else first_peak = diagonal_first ? first.diagonal().cwiseAbs().maxCoeff()
                                         : first.cwiseAbs().maxCoeff();
    }
    const double second_peak = input_peak != 0.0 && second.size()
                                   ? second.cwiseAbs().maxCoeff() : 0.0;
    if constexpr (!Innovation) {
        // Each row is only one rounded multiplication: no multiple-product
        // cancellation to recover. A nonfinite result still fails upstream.
        if (diagonal_first && second_peak == 0.0) return result;
    }
    if (first_peak == 0.0 && second_peak == 0.0) {
        if constexpr (Innovation) return *measurement;
        else return result;
    }
    const double terms = 1.0 + static_cast<double>(!Innovation && diagonal_first ? 1 : state.size()) +
                         static_cast<double>(input.size());
    const double factor = 8.0 * std::numeric_limits<double>::epsilon() * terms * terms;
    const double floor = 8.0 * terms * std::numeric_limits<double>::denorm_min();
    const auto cutoff = [factor, floor](double scale) { return factor * scale + floor; };
    const auto base = [&](Eigen::Index i) {
        if constexpr (Innovation) return (*measurement)(i);
        else return 0.0;
    };
    double base_peak = 0.0;
    if constexpr (Innovation) base_peak = measurement->cwiseAbs().maxCoeff();
    const double global_scale =
        std::max({base_peak, first_peak * state_peak, second_peak * input_peak});
    const double global_cutoff = cutoff(global_scale);
    if (result.allFinite() && result.cwiseAbs().minCoeff() > global_cutoff) {
        if constexpr(Innovation)if(ordinary_allowance)*ordinary_allowance=global_cutoff;
        return result;
    }
    for (Eigen::Index i = 0; i < result.size(); ++i) {
        if (std::isfinite(result(i)) && std::abs(result(i)) > global_cutoff) {
            if constexpr(Innovation)if(ordinary_allowance)*ordinary_allowance=global_cutoff;
            continue;
        }
        double first_row = 0.0;
        if (first_peak != 0.0) {
            if constexpr (Innovation) first_row = first.row(i).cwiseAbs().maxCoeff();
            else first_row = diagonal_first ? std::abs(first(i, i)) : first.row(i).cwiseAbs().maxCoeff();
        }
        const double second_row = second_peak != 0.0 ? second.row(i).cwiseAbs().maxCoeff() : 0.0;
        if (first_row == 0.0 && second_row == 0.0) {
            if constexpr (Innovation) result(i) = base(i);
            else if (!std::isfinite(result(i))) result(i) = 0.0;
            continue;
        }
        const double row_scale = std::max({std::abs(base(i)), first_row * state_peak, second_row * input_peak});
        const double row_cutoff=cutoff(row_scale);
        if (std::isfinite(result(i)) && std::abs(result(i)) > row_cutoff) {
            if constexpr(Innovation)if(ordinary_allowance)*ordinary_allowance=row_cutoff;
            continue;
        }

        // Exact represented two-factor products are accumulated before any
        // rounding of the sum. A genuinely out-of-range final row is still
        // nonfinite, and the caller must retain the previous estimate.
        using Sum = detail::QuadraticCostAccumulator;
        Sum sum;
        if constexpr (Innovation) {
            if (base(i) != 0.0) sum.add(Sum::split(base(i)), Sum::split(1.0), 1.0, false);
        }
        constexpr double sign = Innovation ? -1.0 : 1.0;
        const auto add_first = [&](Eigen::Index j) {
            if (first(i, j) != 0.0 && state(j) != 0.0)
                sum.add(Sum::split(first(i, j)), Sum::split(state(j)), sign, false);
        };
        if constexpr (Innovation) {
            for (Eigen::Index j = 0; j < state.size(); ++j) add_first(j);
        } else {
            if (diagonal_first) add_first(i);
            else for (Eigen::Index j = 0; j < state.size(); ++j) add_first(j);
        }
        for (Eigen::Index j = 0; j < input.size(); ++j) {
            if (second(i, j) != 0.0 && input(j) != 0.0)
                sum.add(Sum::split(second(i, j)), Sum::split(input(j)), sign, false);
        }
        result(i) = sum.finish();
    }
    return result;
}

Vector linear_innovation(const DiscreteStateSpace& model, const Vector& state,
                         const Vector& input, const Vector& measurement,
                         double* ordinary_allowance = nullptr) {
    Vector innovation = measurement - model.C * state - model.D * input;
    return guarded_linear_rows<true>(std::move(innovation), model.C, state,
                                     model.D, input, &measurement, false, ordinary_allowance);
}

// A scalar prediction needs only one A product and the actual B input
// products for its conservative bound. Avoid the matrix/column scans and
// temporary reduction on the common finite, clearly separated scalar path.
bool scalar_prediction_needs_replay(const DiscreteStateSpace& model, double state,
                                    const Vector& input, double prediction) {
    if (!std::isfinite(prediction)) return true;
    double peak = std::abs(model.A(0, 0) * state);
    for (Eigen::Index j = 0; j < input.size(); ++j)
        peak = std::max(peak, std::abs(model.B(0, j) * input(j)));
    const double terms = 2.0 + static_cast<double>(input.size());
    const double cutoff = 8.0 * std::numeric_limits<double>::epsilon() * terms * terms * peak +
                          8.0 * terms * std::numeric_limits<double>::denorm_min();
    return std::abs(prediction) <= cutoff;
}

// Exactly independent measurements have independent scalar posteriors. Do not
// classify coupling by relative tolerance: a tiny entry can be significant in
// another state unit. The dense factorization and Joseph update remain intact.
bool independent_measurement(const Matrix& covariance, const Matrix& output,
                             const Matrix& noise) {
    return output.rows() == output.cols() && output.isDiagonal(0.0) &&
           covariance.isDiagonal(0.0) && noise.isDiagonal(0.0);
}

struct ScalarCorrection {
    double state, variance, innovation_variance, whitened, log_variance;
};

ScalarCorrection scalar_correction(double x, double p, double h, double r,
                                   double innovation, bool diagnostics) {
    const double cross = p * h;
    const double signal = cross * h;
    const double s = signal + r;
    const double gain = cross / s;
    const double variance_ratio = r / s;
    constexpr double normal_min = std::numeric_limits<double>::min();
    // Ordinary scalar formula eliminates cancellation in the rank-one Joseph
    // expression. The conditional covariance P*R/S is nonnegative without
    // subtracting nearly equal large quantities, even for a precise sensor.
    if (p == 0.0 || h == 0.0) {
        return {x, p, r, diagnostics ? innovation / std::sqrt(r) : 0.0,
                diagnostics ? std::log(r) : 0.0};
    }
    if (std::isfinite(s) && std::abs(cross) >= normal_min && signal >= normal_min &&
        std::isfinite(gain) && std::abs(gain) >= normal_min && variance_ratio >= normal_min) {
        return {std::fma(gain, innovation, x), p * variance_ratio, s,
                diagnostics ? innovation / std::sqrt(s) : 0.0,
                diagnostics ? std::log(s) : 0.0};
    }

    // A cross-covariance, gain or noise proportion can under/overflow even
    // when the final state and posterior are representable. Work in exponent
    // form for S=P*H^2+R and each scalar quotient. S itself must still fit in
    // the public innovation-covariance range, including non-timed filters.
    int pe, he, re, ve, xe;
    const double pf = std::frexp(p, &pe), hf = std::frexp(h, &he);
    const double rf = std::frexp(r, &re), vf = std::frexp(innovation, &ve);
    const double xf = std::frexp(x, &xe);
    const int scale = std::max(pe + 2 * he, re);
    int shift;
    const double sf = std::frexp(std::scalbn(pf * hf * hf, pe + 2 * he - scale) +
                                  std::scalbn(rf, re - scale), &shift);
    const int se = scale + shift;
    const double restored_s = std::scalbn(sf, se);
    const double posterior = std::scalbn((pf * rf) / sf, pe + re - se);

    // Combine the scaled state displacement before rounding it to physical
    // units, so a gain that cannot itself fit is not a reason to lose a finite
    // correction. Alignment can drop only a term insignificant beside the
    // larger one (or round an unrepresentably tiny final result to zero).
    double corrected = x;
    if (innovation != 0.0) {
        int delta_shift;
        const double delta = std::frexp((pf * hf / sf) * vf, &delta_shift);
        const int de = pe + he + ve - se + delta_shift;
        if (x == 0.0) {
            corrected = std::scalbn(delta, de);
        } else {
            const int common = std::max(xe, de);
            corrected = std::scalbn(std::scalbn(xf, xe - common) +
                                        std::scalbn(delta, de - common), common);
        }
    }
    double whitened = 0.0, log_variance = 0.0;
    if (diagnostics) {
        // Round S only for its public matrix. NIS and the log determinant use
        // the unrounded exponent-scaled variance, including subnormal S.
        const int half_exponent = se / 2;
        const int remainder = se - 2 * half_exponent;
        whitened = std::scalbn(vf / std::sqrt(std::scalbn(sf, remainder)),
                               ve - half_exponent);
        log_variance = std::log(sf) + se * std::log(2.0);
    }
    return {corrected, posterior, restored_s, whitened, log_variance};
}

struct LinearCorrectionData {
    const Vector& measurement;
    const Matrix& feedthrough;
    const Vector& input;
    double ordinary_innovation_allowance{};
};

bool odd_kalman_significand(double value) {
    const double magnitude = std::abs(value);
    if (magnitude < std::numeric_limits<double>::min())
        return (static_cast<std::uint64_t>(magnitude / std::numeric_limits<double>::denorm_min()) & 1U) != 0;
    int exponent = 0;
    const double fraction = std::frexp(magnitude, &exponent);
    return (static_cast<std::uint64_t>(std::scalbn(fraction, std::numeric_limits<double>::digits)) & 1U) != 0;
}

// A strong linear scalar measurement may round K to 1/H and the innovation
// to -H*x, erasing a small measured value before they cancel the prior.
// In the exact independent linear model the equivalent information mean is
// (R*x + P*H*(y-D*u))/(R+P*H^2). Replay only a detected state cancellation,
// including the original known input products. Guard the FMA decomposition
// of P*H so its rounding residual is itself exactly representable. It turns
// every four-factor term (including denominator times a midpoint) into two
// exactly accumulated products of at most three represented factors.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
std::optional<double> replay_linear_kalman_mean(double x, double p, double h, double r,
                                                const LinearCorrectionData& data, Eigen::Index i) {
    if (!(p > 0.0) || h == 0.0) return std::nullopt;
    const double ph = p * h;
    if (!(std::abs(ph) >= 0x1p-510 && std::abs(ph) <= 0x1p510)) return std::nullopt;
    const double ph_error = std::fma(p, h, -ph);
    using Sum = detail::QuadraticCostAccumulator;
    const auto one = Sum::split(1.0), measurement_noise = Sum::split(r), sensor = Sum::split(h);
    const auto add_denominator = [&](Sum& sum, double weight, bool half) {
        sum.add(measurement_noise, one, weight, half);
        sum.add(Sum::split(ph), sensor, weight, half);
        if (ph_error != 0.0) sum.add(Sum::split(ph_error), sensor, weight, half);
    };
    Sum mass, numerator;
    add_denominator(mass, 1.0, false);
    if (x != 0.0) numerator.add(measurement_noise, Sum::split(x), 1.0, false);
    const double y = data.measurement(i);
    for (double cross : {ph, ph_error}) {
        if (cross == 0.0) continue;
        const auto factor = Sum::split(cross);
        if (y != 0.0) numerator.add(factor, Sum::split(y), 1.0, false);
        for (Eigen::Index j = 0; j < data.input.size(); ++j) {
            if (data.feedthrough(i, j) != 0.0 && data.input(j) != 0.0)
                numerator.add(factor, Sum::split(data.feedthrough(i, j)), -data.input(j), false);
        }
    }
    const auto denominator = mass.finish_scaled();
    if (!(denominator.fraction > 0.0)) return std::nullopt;
    auto copy = numerator;
    const auto value = copy.finish_scaled();
    if (value.fraction == 0.0) return 0.0;
    const double inf = std::numeric_limits<double>::infinity(), max = std::numeric_limits<double>::max();
    const double end_gap = std::scalbn(1.0, std::numeric_limits<double>::max_exponent -
                                           std::numeric_limits<double>::digits);
    double q = std::scalbn(value.fraction / denominator.fraction,
                           value.exponent - denominator.exponent);
    if (!std::isfinite(q)) q = std::copysign(max, value.fraction);
    // Certify the adjacent binary64 midpoint against the exact numerator
    // and denominator, bounded work even at subnormal/overflow boundaries.
    for (int attempt = 0; attempt < 8; ++attempt) {
        const double up = std::nextafter(q, inf), down = std::nextafter(q, -inf);
        const bool odd = odd_kalman_significand(q);
        const auto compare = [&](double gap) {
            auto difference = numerator;
            if (q != 0.0) add_denominator(difference, -q, false);
            add_denominator(difference, -gap, true);
            return difference.finish_scaled().fraction;
        };
        const double above = compare(std::isfinite(up) ? up - q : end_gap);
        if (above > 0.0 || (above == 0.0 && odd)) {
            if (!std::isfinite(up)) return up;
            q = up;
            continue;
        }
        const double below = compare(std::isfinite(down) ? down - q : -end_gap);
        if (below < 0.0 || (below == 0.0 && odd)) {
            if (!std::isfinite(down)) return down;
            q = down;
            continue;
        }
        return q;
    }
    return std::nullopt;
}

EstimatorResult correct_independent(Vector& state, Matrix& covariance, const Matrix& output,
                                    const Matrix& noise, const Vector& innovation,
                                    std::optional<KalmanInnovation>* diagnostics,
                                    const LinearCorrectionData* linear = nullptr) {
    if (!innovation.allFinite()) {
        return {state, covariance, NumericalStatus::numerical_failure,
                "Nonfinite measurement innovation"};
    }
    Vector corrected(state.size()), posterior(state.size()), whitened, variances;
    if (diagnostics) {
        whitened.resize(state.size());
        variances.resize(state.size());
    }
    double logdet = 0.0;
    for (Eigen::Index i = 0; i < state.size(); ++i) {
        auto update = scalar_correction(state(i), covariance(i, i), output(i, i),
                                        noise(i, i), innovation(i), diagnostics != nullptr);
        // Retain existing scalar covariance/innovation arithmetic and all
        // nonlinear/timed estimator semantics. Only a finite candidate
        // severely cancelling a nonzero prior linear state is replayed.
        if (linear && state(i) != 0.0 && std::isfinite(update.state) &&
            std::abs(update.state) <= 0x1p-26 * std::abs(state(i))) {
            if (const auto mean = replay_linear_kalman_mean(state(i), covariance(i, i),
                                                             output(i, i), noise(i, i), *linear, i))
                update.state = *mean;
        }
        if (!std::isfinite(update.innovation_variance) || update.innovation_variance <= 0.0 ||
            !std::isfinite(update.state) || !std::isfinite(update.variance) || update.variance < 0.0) {
            return {state, covariance, NumericalStatus::numerical_failure,
                    "Invalid independent measurement correction"};
        }
        corrected(i) = update.state;
        posterior(i) = update.variance;
        if (diagnostics) {
            variances(i) = update.innovation_variance;
            whitened(i) = update.whitened;
            logdet += update.log_variance;
        }
    }
    if (diagnostics) {
        const double nis = whitened.squaredNorm();
        const double dimension = static_cast<double>(innovation.size());
        const double log_likelihood =
            -0.5 * (dimension * std::log(2 * std::acos(-1.0)) + logdet + nis);
        if (!std::isfinite(nis) || !std::isfinite(log_likelihood)) {
            return {state, covariance, NumericalStatus::numerical_failure,
                    "Nonfinite measurement diagnostics"};
        }
        *diagnostics = KalmanInnovation{innovation, variances.asDiagonal(), nis, log_likelihood};
    }
    // No mutation until every independent channel and requested diagnostic has
    // been checked. The existing exact-zero off-diagonal storage is retained.
    state = std::move(corrected);
    covariance.diagonal() = posterior;
    return {state, covariance, NumericalStatus::success, {}};
}

// Preserve the represented coupled gain while recovering the original
// single-output linear innovation before it loses a low part. This is a
// state update guard only, not a new covariance or full-information solve.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold,gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
bool replay_single_linear_correction(const Vector& state,const Matrix& output,
        const LinearCorrectionData& data,const Matrix& gain,Vector& corrected){
    if(!gain.allFinite())return false;
    using Sum=detail::QuadraticCostAccumulator;
    const auto one=Sum::split(1.0);
    const double y=data.measurement(0);
    Sum residual;
    if(y!=0.0)residual.add(Sum::split(y),one,1.0,false);
    for(Eigen::Index j=0;j<state.size();++j)
        if(output(0,j)!=0.0&&state(j)!=0.0)
            residual.add(Sum::split(output(0,j)),Sum::split(state(j)),-1.0,false);
    for(Eigen::Index j=0;j<data.input.size();++j)
        if(data.feedthrough(0,j)!=0.0&&data.input(j)!=0.0)
            residual.add(Sum::split(data.feedthrough(0,j)),Sum::split(data.input(j)),-1.0,false);
    auto rounded=residual;
    const double innovation=rounded.finish();
    // Linear KF already requires a representable finite innovation.
    if(!std::isfinite(innovation))return false;
    auto difference=residual;
    if(innovation!=0.0)difference.add(Sum::split(innovation),one,-1.0,false);
    if(difference.finish_scaled().fraction==0.0){
        if(innovation==0.0)corrected=state;
        else for(Eigen::Index i=0;i<state.size();++i)
            corrected(i)=std::fma(gain(i,0),innovation,state(i));
        return corrected.allFinite();
    }
    // A nonrepresentable low part of a finite innovation may determine
    // a cancellation-sensitive state. Expand the complete expression
    // using original measurement, state and known feedthrough terms.
    for(Eigen::Index i=0;i<state.size();++i){
        if(gain(i,0)==0.0){corrected(i)=state(i);continue;}
        const auto g=Sum::split(gain(i,0));
        Sum sum;
        if(state(i)!=0.0)sum.add(Sum::split(state(i)),one,1.0,false);
        if(y!=0.0)sum.add(g,Sum::split(y),1.0,false);
        for(Eigen::Index j=0;j<state.size();++j)
            if(output(0,j)!=0.0&&state(j)!=0.0)
                sum.add(g,Sum::split(output(0,j)),-state(j),false);
        for(Eigen::Index j=0;j<data.input.size();++j)
            if(data.feedthrough(0,j)!=0.0&&data.input(j)!=0.0)
                sum.add(g,Sum::split(data.feedthrough(0,j)),-data.input(j),false);
        corrected(i)=sum.finish();
        if(!std::isfinite(corrected(i)))return false;
    }
    return true;
}

EstimatorResult correct_estimate(Vector& state, Matrix& covariance, const Matrix& output,
                                 const Matrix& noise, const Vector& innovation,
                                 std::optional<KalmanInnovation>* diagnostics = nullptr,
                                 const LinearCorrectionData* linear = nullptr) {
    if (!innovation.size()) {
        return {state, covariance, NumericalStatus::success, {}};
    }
    if (independent_measurement(covariance, output, noise)) {
        return correct_independent(state, covariance, output, noise, innovation, diagnostics, linear);
    }
    const Matrix pht = covariance * output.transpose();
    const Matrix innovation_covariance = symm(output * pht + noise);
    if (!innovation_covariance.allFinite() || !innovation.allFinite()) {
        return {state, covariance, NumericalStatus::numerical_failure,
                "Nonfinite measurement innovation"};
    }
    const Eigen::LLT<Matrix> factorization(innovation_covariance);
    if (factorization.info() != Eigen::Success) {
        return {state, covariance, NumericalStatus::numerical_failure,
                "Invalid innovation covariance"};
    }
    const Matrix gain = factorization.solve(pht.transpose()).transpose();
    Vector corrected_state = state + gain * innovation;
    bool corrected_finite=corrected_state.allFinite();
    if(linear&&innovation.size()==1){
        // Restrict the raw replay to a coupled scalar-output linear filter.
        // Reuse the existing ordinary innovation screen as a state-error
        // allowance via the represented gain, without repeating C/D scans.
        // Nonzero subnormal innovations can double-round even with a
        // small gain. Zero displayed innovations use the large-gain
        // amplification screen.
        const bool replay= !corrected_finite||
            ((state.array()!=0.0)&&(gain.col(0).array()!=0.0)&&
             (corrected_state.array().abs()<=0x1p-26*state.array().abs()+
                linear->ordinary_innovation_allowance*gain.col(0).array().abs())).any()||
            (std::abs(innovation(0))<std::numeric_limits<double>::min()&&
             (innovation(0)!=0.0||gain.col(0).cwiseAbs().maxCoeff()>=1.0));
        if(replay)corrected_finite=replay_single_linear_correction(state,output,*linear,gain,corrected_state);
    }
    const Matrix left = covariance - gain * pht.transpose();
    const Matrix adjustment = gain * noise - left * output.transpose();
    Matrix corrected_covariance = symm(left + adjustment * gain.transpose());
    if (!corrected_finite || !corrected_covariance.allFinite() ||
        (corrected_covariance.diagonal().array() < 0).any()) {
        return {state, covariance, NumericalStatus::numerical_failure,
                "Invalid corrected estimate"};
    }
    if (diagnostics) {
        const Vector whitened = factorization.matrixL().solve(innovation);
        const double nis = whitened.squaredNorm();
        const double logdet = 2 * factorization.matrixLLT().diagonal().array().log().sum();
        const double dimension = static_cast<double>(innovation.size());
        const double log_likelihood =
            -0.5 * (dimension * std::log(2 * std::acos(-1.0)) + logdet + nis);
        if (!std::isfinite(nis) || !std::isfinite(log_likelihood)) {
            return {state, covariance, NumericalStatus::numerical_failure,
                    "Nonfinite measurement diagnostics"};
        }
        *diagnostics = KalmanInnovation{innovation, innovation_covariance, nis, log_likelihood};
    }
    state = std::move(corrected_state);
    covariance = std::move(corrected_covariance);
    return {state, covariance, NumericalStatus::success, {}};
}

EstimatorResult correct_estimate_with_workspace(
    Vector& state, Matrix& covariance, const Matrix& output, const Matrix& noise,
    const Vector& innovation, std::optional<KalmanInnovation>* diagnostics,
    detail::EstimatorCorrectionWorkspace& storage) {
    if (!innovation.size())
        return {state, covariance, NumericalStatus::success, {}};
    if (independent_measurement(covariance, output, noise)) {
        return correct_independent(state, covariance, output, noise, innovation, diagnostics);
    }
    storage.symmetry_workspace.resize(std::max(state.size(), innovation.size()));
    storage.pht = covariance * output.transpose();
    storage.innovation_covariance = output * storage.pht + noise;
    symmetrize_in_place(storage.innovation_covariance, storage.symmetry_workspace);
    if (!storage.innovation_covariance.allFinite() || !innovation.allFinite()) {
        return {state, covariance, NumericalStatus::numerical_failure,
                "Nonfinite measurement innovation"};
    }
    storage.factorization.compute(storage.innovation_covariance);
    if (storage.factorization.info() != Eigen::Success) {
        return {state, covariance, NumericalStatus::numerical_failure,
                "Invalid innovation covariance"};
    }
    storage.gain = storage.factorization.solve(storage.pht.transpose()).transpose();
    storage.corrected_state = state + storage.gain * innovation;
    // Left factor of the Joseph update. Apply both rank-p factors without
    // building or multiplying a dense identity-minus-gain matrix.
    storage.left = covariance - storage.gain * storage.pht.transpose();
    // PHT is no longer needed after forming the left factor; reuse its n-by-m
    // storage for the Joseph adjustment instead of retaining another matrix.
    storage.pht = storage.gain * noise - storage.left * output.transpose();
    storage.left.noalias() += storage.pht * storage.gain.transpose();
    symmetrize_in_place(storage.left, storage.symmetry_workspace);
    if (!storage.corrected_state.allFinite() || !storage.left.allFinite() ||
        (storage.left.diagonal().array() < 0).any()) {
        return {state, covariance, NumericalStatus::numerical_failure,
                "Invalid corrected estimate"};
    }
    if (diagnostics) {
        storage.whitened_innovation = storage.factorization.matrixL().solve(innovation);
        const double nis = storage.whitened_innovation.squaredNorm();
        const double logdet =
            2 * storage.factorization.matrixLLT().diagonal().array().log().sum();
        const double dimension = static_cast<double>(innovation.size());
        const double log_likelihood =
            -0.5 * (dimension * std::log(2 * std::acos(-1.0)) + logdet + nis);
        if (!std::isfinite(nis) || !std::isfinite(log_likelihood)) {
            return {state, covariance, NumericalStatus::numerical_failure,
                    "Nonfinite measurement diagnostics"};
        }
        *diagnostics =
            KalmanInnovation{innovation, storage.innovation_covariance, nis, log_likelihood};
    }
    std::swap(state, storage.corrected_state);
    std::swap(covariance, storage.left);
    return {state, covariance, NumericalStatus::success, {}};
}

} // namespace
DiscreteObserver::DiscreteObserver(DiscreteStateSpace m, Matrix gain, Vector x)
    : model_(std::move(m)), gain_(std::move(gain)), state_(std::move(x)) {
    validate(model_);
    if (gain_.rows() != model_.A.rows() || gain_.cols() != model_.C.rows() || !gain_.allFinite())
        throw std::invalid_argument("observer gain dimension or values invalid");
    if (state_.size() != model_.A.rows() || !state_.allFinite())
        throw std::invalid_argument("observer initial state dimension or values invalid");
}
EstimatorResult DiscreteObserver::step(const Vector& u, const Vector& y) {
    if (u.size() != model_.B.cols() || !u.allFinite() || y.size() != model_.C.rows() ||
        !y.allFinite())
        throw std::invalid_argument("observer input or measurement dimension or values invalid");
    const Vector innovation = linear_innovation(model_, state_, u, y);
    if (!innovation.allFinite()) {
        return {state_, Matrix(), NumericalStatus::numerical_failure,
                "Nonfinite observer innovation; estimate unchanged"};
    }
    Vector x = model_.A * state_ + model_.B * u + gain_ * innovation;
    if (!x.allFinite())
        return {state_, Matrix(), NumericalStatus::numerical_failure,
                "nonfinite observer state; estimate unchanged"};
    state_ = std::move(x);
    return {state_, Matrix(), NumericalStatus::success, {}};
}
void DiscreteObserver::reset(Vector x) {
    if (x.size() != model_.A.rows() || !x.allFinite())
        throw std::invalid_argument("observer reset state invalid");
    state_ = std::move(x);
}

KalmanFilter::KalmanFilter(DiscreteStateSpace m, Matrix q, Matrix r, Vector x, Matrix p)
    : model_(std::move(m)), Q_(std::move(q)), R_(std::move(r)), state_(std::move(x)),
      covariance_(std::move(p)) {
    validate(model_);
    if (state_.size() != model_.A.rows() || !state_.allFinite())
        throw std::invalid_argument("initial state dimension or values invalid");
    check_covariance(covariance_, state_.size(), "initial covariance");
    check_covariance(Q_, state_.size(), "process covariance");
    check_measurement_covariance(R_, model_.C.rows());
    Q_ = symm(Q_);
    R_ = symm(R_);
    covariance_ = symm(covariance_);
}
EstimatorResult KalmanFilter::predict(const Vector& u) {
    if (u.size() != model_.B.cols() || !u.allFinite())
        throw std::invalid_argument("input dimension or values invalid");
    Vector x = model_.A * state_ + model_.B * u;
    bool diagonal_transition = false;
    Matrix p = predict_covariance(model_.A, covariance_, Q_, &diagonal_transition);
    if (!(diagonal_transition && (u.size() == 0 || (u.array() == 0.0).all())) &&
        (state_.size() != 1 || scalar_prediction_needs_replay(model_, state_(0), u, x(0)))) {
        x = guarded_linear_rows<false>(std::move(x), model_.A, state_, model_.B, u,
                                        nullptr, diagonal_transition);
    }
    if (!x.allFinite() || !p.allFinite())
        return {state_, covariance_, NumericalStatus::numerical_failure,
                "nonfinite predicted estimate"};
    state_ = std::move(x);
    covariance_ = std::move(p);
    return {state_, covariance_, NumericalStatus::success, {}};
}
EstimatorResult KalmanFilter::correct(const Vector& y) {
    if ((model_.D.array() != 0).any())
        throw std::invalid_argument(
            "correct(y) requires zero direct feedthrough; use correct(y,u)");
    return correct(y, Vector::Zero(model_.B.cols()));
}
EstimatorResult KalmanFilter::correct(const Vector& y, const Vector& u) {
    if (y.size() != model_.C.rows() || !y.allFinite())
        throw std::invalid_argument("measurement dimension or values invalid");
    if (u.size() != model_.B.cols() || !u.allFinite())
        throw std::invalid_argument("input dimension or values invalid");
    double ordinary_allowance=0.0;
    const Vector innovation=linear_innovation(model_,state_,u,y,
        y.size()==1&&state_.size()>1?&ordinary_allowance:nullptr);
    const LinearCorrectionData linear{y, model_.D, u, ordinary_allowance};
    return correct_estimate(state_, covariance_, model_.C, R_,innovation,nullptr,&linear);
}
void KalmanFilter::reset(Vector x, Matrix p) {
    if (x.size() != model_.A.rows() || !x.allFinite())
        throw std::invalid_argument("reset state dimension or values invalid");
    check_covariance(p, x.size(), "reset covariance");
    state_ = std::move(x);
    covariance_ = symm(p);
}
ExtendedKalmanFilter::ExtendedKalmanFilter(NonlinearDiscreteSystem system, Jacobian fj, Jacobian hj,
                                           Matrix q, Matrix r, Vector x, Matrix p)
    : system_(std::move(system)), transition_jacobian_(std::move(fj)),
      output_jacobian_(std::move(hj)), Q_(std::move(q)), R_(std::move(r)), state_(std::move(x)),
      covariance_(std::move(p)) {
    system_.validate();
    if (!transition_jacobian_ || (system_.output_dimension && !output_jacobian_))
        throw std::invalid_argument("EKF requires transition and output Jacobian callbacks");
    if (state_.size() != system_.state_dimension || !state_.allFinite())
        throw std::invalid_argument("EKF initial state dimension or values invalid");
    check_covariance(covariance_, state_.size(), "initial covariance");
    check_covariance(Q_, state_.size(), "process covariance");
    check_measurement_covariance(R_, system_.output_dimension);
    Q_ = symm(Q_);
    R_ = symm(R_);
    covariance_ = symm(covariance_);
}
EstimatorResult ExtendedKalmanFilter::predict(const Vector& u) {
    if (u.size() != system_.input_dimension || !u.allFinite())
        throw std::invalid_argument("EKF input dimension or values invalid");
    Vector x = system_.g(state_, u);
    Matrix F = transition_jacobian_(state_, u);
    if (x.size() != system_.state_dimension || !x.allFinite() || F.rows() != state_.size() ||
        F.cols() != state_.size() || !F.allFinite())
        throw std::invalid_argument(
            "transition or Jacobian callback returned invalid shape or values");
    Matrix p = predict_covariance(F, covariance_, Q_);
    if (!p.allFinite())
        return {state_, covariance_, NumericalStatus::numerical_failure,
                "nonfinite EKF prediction; estimate unchanged"};
    state_ = std::move(x);
    covariance_ = std::move(p);
    return {state_, covariance_, NumericalStatus::success, {}};
}
EstimatorResult ExtendedKalmanFilter::correct(const Vector& y, const Vector& u) {
    if (y.size() != system_.output_dimension || !y.allFinite())
        throw std::invalid_argument("EKF measurement dimension or values invalid");
    if (u.size() != system_.input_dimension || !u.allFinite())
        throw std::invalid_argument("EKF input dimension or values invalid");
    if (!y.size()) {
        return {state_, covariance_, NumericalStatus::success, {}};
    }
    Vector yhat = system_.h(state_, u);
    Matrix H = output_jacobian_(state_, u);
    if (yhat.size() != system_.output_dimension || !yhat.allFinite() ||
        H.rows() != system_.output_dimension || H.cols() != state_.size() || !H.allFinite())
        throw std::invalid_argument("output or Jacobian callback returned invalid shape or values");
    return correct_estimate(state_, covariance_, H, R_, y - yhat);
}
void ExtendedKalmanFilter::reset(Vector x, Matrix p) {
    if (x.size() != system_.state_dimension || !x.allFinite())
        throw std::invalid_argument("EKF reset state invalid");
    check_covariance(p, x.size(), "reset covariance");
    state_ = std::move(x);
    covariance_ = symm(p);
}
ContinuousDiscreteEkf::ContinuousDiscreteEkf(TimedContinuousSystem model,
                                             Matrix process_spectral_density,
                                             Matrix measurement_covariance, double initial_time,
                                             Vector initial_state, Matrix initial_covariance,
                                             Vector parameters)
    : model_(std::move(model)), spectral_density_(std::move(process_spectral_density)),
      measurement_covariance_(std::move(measurement_covariance)), time_(initial_time),
      state_(std::move(initial_state)), covariance_(std::move(initial_covariance)),
      parameters_(std::move(parameters)) {
    model_.validate();
    if (!std::isfinite(time_) || state_.size() != model_.state_dimension ||
        parameters_.size() != model_.parameter_dimension || !state_.allFinite() ||
        !parameters_.allFinite()) {
        throw std::invalid_argument(
            "Invalid initial continuous-discrete EKF state, time or parameters");
    }
    check_covariance(covariance_, state_.size(), "Initial covariance");
    check_covariance(spectral_density_, state_.size(), "Process spectral density");
    check_measurement_covariance(measurement_covariance_, model_.output_dimension);
    covariance_ = symm(covariance_);
    spectral_density_ = symm(spectral_density_);
    measurement_covariance_ = symm(measurement_covariance_);
}

TimedEkfResult ContinuousDiscreteEkf::predict_to(double time, const Vector& held_input,
                                                 const TimedOdeOptions& options) {
    if (held_input.size() != model_.input_dimension || !held_input.allFinite()) {
        throw std::invalid_argument("Invalid held input for EKF prediction");
    }
    const auto input = [&held_input](double) -> const Vector& { return held_input; };
    return predict_to_impl(time, input, options);
}

TimedEkfResult ContinuousDiscreteEkf::predict_to(double time, const TimedInput& input,
                                                 const TimedOdeOptions& options) {
    if (!std::isfinite(time) || time < time_ || !input) {
        throw std::invalid_argument("Prediction requires a finite nondecreasing time and input");
    }
    Vector evaluated_input;
    const auto input_reference = [&input, &evaluated_input](double stage_time) -> const Vector& {
        evaluated_input = input(stage_time);
        return evaluated_input;
    };
    return predict_to_impl(time, input_reference, options);
}

TimedEkfResult ContinuousDiscreteEkf::predict_to_impl(
    double time, const std::function<const Vector&(double)>& input,
    const TimedOdeOptions& options) {
    if (!std::isfinite(time) || time < time_ || !input) {
        throw std::invalid_argument("Prediction requires a finite nondecreasing time and input");
    }
    if (time == time_) {
        return {time_, {state_, covariance_, NumericalStatus::success, {}}, {}};
    }
    const Eigen::Index n = state_.size();
    Vector augmented(n + n * n);
    augmented.head(n) = state_;
    Eigen::Map<Matrix>(augmented.data() + n, n, n) = covariance_;
    TimedOperatingPoint point{time_, Vector(n), Vector(model_.input_dimension), parameters_};
    Matrix ap(n, n);
    const auto rhs = [&](double t, const Vector& q) {
        const Vector& control = input(t);
        if (control.size() != model_.input_dimension || !control.allFinite()) {
            throw std::invalid_argument("Invalid input callback value for EKF prediction");
        }
        point.time = t;
        point.state = q.head(n);
        point.input = control;
        const auto evaluated = detail::evaluate_model_state_jacobian(model_.dynamics, point);
        if (evaluated.value.size() != n) {
            throw std::invalid_argument("EKF dynamics dimension differs from estimate");
        }
        const Eigen::Map<const Matrix> p(q.data() + n, n, n);
        ap.noalias() = evaluated.state_jacobian * p;
        Vector derivative(q.size());
        derivative.head(n) = evaluated.value;
        Eigen::Map<Matrix>(derivative.data() + n, n, n) = ap + ap.transpose() + spectral_density_;
        return derivative;
    };
    const auto integrated =
        detail::integrate_dormand_prince_endpoint(rhs, augmented, time_, time, options);
    if (!integrated.complete() || integrated.reached_time != time) {
        const auto status =
            integrated.complete() ? NumericalStatus::tolerance_not_met : integrated.status;
        const auto message = integrated.complete()
                                 ? "Prediction stopped before the measurement time"
                                 : integrated.message;
        return {time_,
                {state_, covariance_, status, message},
                {},
                integrated.accepted_steps,
                integrated.rejected_steps};
    }
    Matrix predicted_covariance = symm(Eigen::Map<const Matrix>(integrated.state.data() + n, n, n));
    try {
        check_covariance(predicted_covariance, n, "Predicted covariance");
    } catch (const std::invalid_argument&) {
        return {time_,
                {state_, covariance_, NumericalStatus::numerical_failure,
                 "Integration returned an invalid predicted covariance"},
                {},
                integrated.accepted_steps,
                integrated.rejected_steps};
    }
    time_ = time;
    state_ = integrated.state.head(n);
    covariance_ = std::move(predicted_covariance);
    return {time_,
            {state_, covariance_, NumericalStatus::success, {}},
            {},
            integrated.accepted_steps,
            integrated.rejected_steps};
}

TimedEkfResult ContinuousDiscreteEkf::correct(double time, const Vector& measurement,
                                              const Vector& input) {
    if (!std::isfinite(time) || time != time_ || input.size() != model_.input_dimension ||
        !input.allFinite() || measurement.size() != model_.output_dimension ||
        !measurement.allFinite()) {
        throw std::invalid_argument(
            "Measurement must match the predicted time and model dimensions");
    }
    if (!measurement.size()) {
        return {time_, {state_, covariance_, NumericalStatus::success, {}}, {}};
    }
    // The correction estimates the state; the held input and model parameters
    // are known even when either is at a physical domain boundary.
    const auto output =
        detail::evaluate_model_state_jacobian(model_.output, {time_, state_, input, parameters_});
    if (output.value.size() != measurement.size()) {
        throw std::invalid_argument("Measurement callback does not match model output dimension");
    }
    std::optional<KalmanInnovation> diagnostics;
    // Repeated dense corrections benefit from persistent scratch at larger
    // state sizes. Small filters use a local workspace to avoid retained buffers.
    detail::EstimatorCorrectionWorkspace* correction_workspace =
        state_.size() >= persistent_correction_workspace_min_state_dimension
            ? &correction_workspace_
            : nullptr;
    auto update = correction_workspace
                      ? correct_estimate_with_workspace(
                            state_, covariance_, output.state_jacobian, measurement_covariance_,
                            measurement - output.value, &diagnostics, *correction_workspace)
                      : correct_estimate(state_, covariance_, output.state_jacobian,
                                         measurement_covariance_, measurement - output.value,
                                         &diagnostics);
    return {time_, std::move(update), std::move(diagnostics)};
}
} // namespace control_library
