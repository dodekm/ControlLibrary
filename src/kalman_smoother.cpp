#include <control_library/kalman_smoother.hpp>

#include "positive_semidefinite.hpp"
#include "quadratic_cost_accumulator.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {

void check_covariance(const Matrix& covariance, Eigen::Index n, const std::string& label) {
    if (covariance.rows() != n || covariance.cols() != n) {
        throw std::invalid_argument(label + " has the wrong dimensions");
    }
    detail::validate_positive_semidefinite(covariance, label.c_str());
}

void validate_record(const std::vector<EstimatorResult>& filtered,
                     const std::vector<RtsInterval>& intervals) {
    if (filtered.empty() || intervals.size() != filtered.size() - 1) {
        throw std::invalid_argument("RTS requires T >= 1 estimates and T-1 intervals");
    }
    const Eigen::Index n = filtered.front().state.size();
    for (std::size_t k = 0; k < filtered.size(); ++k) {
        const auto& estimate = filtered[k];
        const std::string label = "RTS filtered node " + std::to_string(k);
        if (!estimate.complete() || n == 0 || estimate.state.size() != n ||
            !estimate.state.allFinite()) {
            throw std::invalid_argument(label + " needs a successful, finite state");
        }
        check_covariance(estimate.covariance, n, label + " covariance");
    }
    for (std::size_t k = 0; k < intervals.size(); ++k) {
        const auto& link = intervals[k];
        const std::string label = "RTS interval " + std::to_string(k);
        if (link.transition.rows() != n || link.transition.cols() != n ||
            !link.transition.allFinite() ||
            (link.offset.size() != 0 && link.offset.size() != n) || !link.offset.allFinite()) {
            throw std::invalid_argument(label + " has an invalid transition or offset");
        }
        check_covariance(link.process_covariance, n, label + " process covariance");
    }
}

void symmetrize(Matrix& value) {
    for (Eigen::Index j = 0; j < value.cols(); ++j) {
        for (Eigen::Index i = 0; i < j; ++i) {
            if (value(i, j) != value(j, i)) {
                const double mean = 0.5 * value(i, j) + 0.5 * value(j, i);
                value(i, j) = value(j, i) = mean;
            }
        }
    }
}

using ExactSum = detail::QuadraticCostAccumulator;
using ScaledValue = ExactSum::Scaled;

ScaledValue normalized(double fraction, int exponent) {
    int shift = 0;
    const double value = std::frexp(fraction, &shift);
    return {value, value == 0.0 ? 0 : exponent + shift};
}
ScaledValue split_scaled(double value) {
    int exponent = 0;
    const double fraction = std::frexp(value, &exponent);
    return {fraction, exponent};
}
ScaledValue multiply_scaled(ScaledValue a, ScaledValue b) {
    return normalized(a.fraction * b.fraction, a.exponent + b.exponent);
}
ScaledValue divide_scaled(ScaledValue a, ScaledValue b) {
    return normalized(a.fraction / b.fraction, a.exponent - b.exponent);
}
ScaledValue add_nonnegative(ScaledValue a, ScaledValue b) {
    if (a.fraction == 0.0) return b;
    if (b.fraction == 0.0) return a;
    if (a.exponent < b.exponent) std::swap(a, b);
    return normalized(a.fraction + std::scalbn(b.fraction, b.exponent - a.exponent), a.exponent);
}
double materialize(ScaledValue value) {
    return std::scalbn(value.fraction, value.exponent);
}

struct PreciseForecast {
    double rounded{};
    ScaledValue scaled;
};
PreciseForecast exact_diagonal_forecast(double a, double prior, double noise) {
    ExactSum sum;
    const auto transition = ExactSum::split(a);
    sum.add(transition, transition, prior, false);
    sum.add(ExactSum::split(noise), ExactSum::split(1.0), 1.0, false);
    auto rounded_sum = sum;
    return {rounded_sum.finish(), sum.finish_scaled()};
}

double scaled_quotient(ExactSum::Scaled numerator, ExactSum::Scaled denominator) {
    if (numerator.fraction == 0.0) return 0.0;
    return std::scalbn(numerator.fraction / denominator.fraction,
                      numerator.exponent - denominator.exponent);
}

// A deterministic independent mode satisfies x_next = a*x + offset. Its
// smoothed mean is the inverse affine map of the smoothed next mean, not
// a large filtered mean plus a nearly cancelling innovation.
double deterministic_smoothed_state(double next, double offset, double a) {
    const double difference = next - offset;
    if (std::isfinite(difference)) return difference / a;
    // Opposite finite extremes can overflow the unscaled difference even
    // though inversion of the transition gives a finite state.
    ExactSum sum;
    const auto one = ExactSum::split(1.0);
    sum.add(ExactSum::split(next), one, 1.0, false);
    sum.add(ExactSum::split(offset), one, -1.0, false);
    int exponent = 0;
    const double fraction = std::frexp(a, &exponent);
    return scaled_quotient(sum.finish_scaled(), {fraction, exponent});
}

// Round a represented triangular row's exact signed-product numerator
// divided by its represented diagonal. Scaled division supplies the first
// candidate; adjacent midpoint tests avoid double rounding at subnormal or
// overflow boundaries. This helper is cold, not a change to dense gains.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
double exact_triangular_quotient(const ExactSum& numerator, double divisor) {
    auto copy = numerator;
    const auto value = copy.finish_scaled();
    if (value.fraction == 0.) return 0.;
    double q = scaled_quotient(value, split_scaled(divisor));
    const double inf = std::numeric_limits<double>::infinity();
    const double max = std::numeric_limits<double>::max();
    const double end_gap = std::scalbn(1.,std::numeric_limits<double>::max_exponent-
                                         std::numeric_limits<double>::digits);
    if (!std::isfinite(q)) q = std::copysign(max,value.fraction/divisor);
    const auto d = ExactSum::split(divisor);
    const auto odd = [](double x) {
        x=std::abs(x);
        if(x<std::numeric_limits<double>::min())
            return (static_cast<std::uint64_t>(x/std::numeric_limits<double>::denorm_min())&1U)!=0;
        int e=0;const double f=std::frexp(x,&e);
        return (static_cast<std::uint64_t>(std::scalbn(f,std::numeric_limits<double>::digits))&1U)!=0;
    };
    for(int attempt=0;attempt<8;++attempt) {
        const double up=std::nextafter(q,inf),down=std::nextafter(q,-inf);
        const auto sign=[&](double gap) {
            auto difference=numerator;
            if(q!=0.)difference.add(d,ExactSum::split(q),-1.,false);
            difference.add(d,ExactSum::split(gap),-1.,true);
            const double remainder=difference.finish_scaled().fraction;
            return divisor<0.?-remainder:remainder;
        };
        const bool tie_up=odd(q);
        const double above=sign(std::isfinite(up)?up-q:end_gap);
        if(above>0.||(above==0.&&tie_up)) {
            if(!std::isfinite(up))return up;
            q=up;continue;
        }
        const double below=sign(std::isfinite(down)?down-q:-end_gap);
        if(below<0.||(below==0.&&tie_up)) {
            if(!std::isfinite(down))return down;
            q=down;continue;
        }
        return q;
    }
    return std::numeric_limits<double>::quiet_NaN();
}

// With exactly zero process noise and nonsingular triangular F, the
// conditional mean satisfies the deterministic affine relation F*x=next-b.
// Direct substitution avoids cancellation of the old filtered prior and
// numerical error in a separately rounded covariance-derived inverse gain.
// Each row uses the previously represented solved coordinates, and only
// suspicious sums or quotients require the original signed-product replay.
bool deterministic_triangular_mean(const Matrix& f,const Vector& next,const Vector& offset,
                                   bool upper,Vector& state) {
    const Eigen::Index n=f.rows();
    constexpr double normal_min=std::numeric_limits<double>::min();
    const auto one=ExactSum::split(1.);
    for(Eigen::Index k=0;k<n;++k) {
        const Eigen::Index i=upper?n-1-k:k;
        const Eigen::Index first=upper?i+1:0,last=upper?n:i;
        const double b=offset.size()==0?0.:offset(i),diag=f(i,i);
        if(diag==0.)return false;
        double rhs=next(i)-b,peak=std::max(std::abs(next(i)),std::abs(b));
        bool unusual=false;
        for(Eigen::Index j=first;j<last;++j) {
            const double a=f(i,j),x=state(j),term=a*x;
            rhs-=term;peak=std::max(peak,std::abs(term));
            unusual=unusual||(a!=0.&&x!=0.&&std::abs(term)<normal_min);
        }
        const double len=static_cast<double>(last-first+2);
        const double cutoff=8.*std::numeric_limits<double>::epsilon()*len*len*peak;
        const double ordinary=rhs/diag;
        if(!unusual&&std::isfinite(rhs)&&(peak==0.||std::abs(rhs)>cutoff)&&
           ((std::abs(ordinary)>=2.*normal_min&&std::abs(ordinary)<.5*std::numeric_limits<double>::max())||
            (ordinary==0.&&rhs==0.))) {
            state(i)=ordinary;continue;
        }
        ExactSum exact;
        if(next(i)!=0.)exact.add(ExactSum::split(next(i)),one,1.,false);
        if(b!=0.)exact.add(ExactSum::split(b),one,-1.,false);
        for(Eigen::Index j=first;j<last;++j)
            if(f(i,j)!=0.&&state(j)!=0.)exact.add(ExactSum::split(f(i,j)),ExactSum::split(state(j)),-1.,false);
        state(i)=exact_triangular_quotient(exact,diag);
        if(!std::isfinite(state(i)))return false;
    }
    return true;
}

// Conditional scalar mean = (Q*x + a*P*(next-offset)) / (a*a*P+Q).
// This retains the prior's small but important conditional contribution,
// which is erased by x + G*(next-(a*x+offset)) when G*a rounds to one.
double stochastic_smoothed_state(double x, double next, double offset, double a,
                                 double prior, double noise, double forecast,
                                 double gain, double proportion, double transition_covariance) {
    if (a == 0.0 || prior == 0.0) return x;
    constexpr double normal_min = std::numeric_limits<double>::min();
    const double future = next - offset;
    const double prior_part = proportion * x;
    const double future_part = gain * future;
    const double ordinary = prior_part + future_part;
    const double peak = std::max(std::abs(prior_part), std::abs(future_part));
    const bool tiny_prior = x != 0.0 && (proportion < normal_min || std::abs(prior_part) < normal_min);
    const bool tiny_future = future != 0.0 && (std::abs(gain) < normal_min || std::abs(future_part) < normal_min);
    if (std::isfinite(ordinary) && std::abs(ordinary) < 0.5 * std::numeric_limits<double>::max() &&
        forecast >= normal_min && std::abs(transition_covariance) >= normal_min &&
        !tiny_prior && !tiny_future &&
        (peak == 0.0 || std::abs(ordinary) > std::sqrt(std::numeric_limits<double>::epsilon()) * peak))
        return ordinary;

    // Reconstruct numerator and denominator directly from actual binary64
    // inputs. A subnormal ratio, overflowing product or opposite affine terms
    // need not be rounded in isolation. Keep scaled sums until the quotient.
    ExactSum numerator, denominator;
    const auto one = ExactSum::split(1.0);
    const auto transition = ExactSum::split(a);
    const auto variance = ExactSum::split(prior);
    numerator.add(ExactSum::split(noise), ExactSum::split(x), 1.0, false);
    numerator.add(transition, variance, next, false);
    numerator.add(transition, variance, -offset, false);
    denominator.add(transition, transition, prior, false);
    denominator.add(ExactSum::split(noise), one, 1.0, false);
    return scaled_quotient(numerator.finish_scaled(), denominator.finish_scaled());
}

RtsResult failure(std::size_t k, const char* message) {
    return {{}, {}, NumericalStatus::numerical_failure,
            "RTS interval " + std::to_string(k) + ": " + message, k};
}

// Standard linear Gaussian corrections cannot increase uncertainty in any
// direction. Check this in forecast units, not against one global variance.
bool consistent_update(const Matrix& normalized, const Matrix& posterior, const Vector& scale,
                       Matrix& decrease, Eigen::SelfAdjointEigenSolver<Matrix>& eig) {
    decrease = normalized - scale.asDiagonal() * posterior * scale.asDiagonal();
    if (!decrease.allFinite()) {
        return false;
    }
    eig.compute(decrease, Eigen::EigenvaluesOnly);
    return eig.info() == Eigen::Success && eig.eigenvalues().allFinite() &&
           eig.eigenvalues().minCoeff() >= -1e-10;
}

// The represented forecast, gain and endpoint means are finite. The
// innovation or an intermediate correction can nevertheless exceed range
// before cancellation. Re-evaluate only nonfinite ordinary output rows.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
bool repair_dense_smoothed_mean(const Vector& prior, const Vector& next,
                                const Vector& prediction, const Matrix& gain,
                                Vector& smoothed) {
    const auto one = ExactSum::split(1.0);
    for (Eigen::Index i = 0; i < smoothed.size(); ++i) {
        if (std::isfinite(smoothed(i))) continue;
        ExactSum sum;
        if (prior(i) != 0.0) sum.add(ExactSum::split(prior(i)), one, 1.0, false);
        for (Eigen::Index j = 0; j < next.size(); ++j) {
            if (gain(i, j) == 0.0) continue;
            const auto g = ExactSum::split(gain(i, j));
            if (next(j) != 0.0) sum.add(g, ExactSum::split(next(j)), 1.0, false);
            if (prediction(j) != 0.0) sum.add(g, ExactSum::split(prediction(j)), -1.0, false);
        }
        smoothed(i) = sum.finish();
        if (!std::isfinite(smoothed(i))) return false;
    }
    return true;
}

// Only a failed deterministic covariance product needs a signed dot-product
// replay. All operand entries have already been checked finite. Preserve
// ordinary finite output entries and round each recovered represented dot
// once; never saturate an unrepresentable result.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
bool repair_dense_moment_product(const Matrix& left, const Matrix& right,
                                 bool transpose_right, Matrix& product) {
    for (Eigen::Index j = 0; j < product.cols(); ++j) {
        for (Eigen::Index i = 0; i < product.rows(); ++i) {
            if (std::isfinite(product(i, j))) continue;
            ExactSum sum;
            for (Eigen::Index k = 0; k < left.cols(); ++k) {
                const double a = left(i, k);
                const double b = transpose_right ? right(j, k) : right(k, j);
                if (a != 0.0 && b != 0.0) {
                    sum.add(ExactSum::split(a), ExactSum::split(b), 1.0, false);
                }
            }
            product(i, j) = sum.finish();
            if (!std::isfinite(product(i, j))) return false;
        }
    }
    return true;
}

} // namespace

RtsResult smooth_rts(const std::vector<EstimatorResult>& filtered,
                     const std::vector<RtsInterval>& intervals) {
    validate_record(filtered, intervals);
    RtsResult result;
    result.smoothed = filtered;
    for (auto& estimate : result.smoothed) {
        symmetrize(estimate.covariance);
    }
    result.lag_one_covariances.resize(intervals.size());

    const Eigen::Index n = filtered.front().state.size();
    // All intervals share the same dimensions. Workspaces are call-local and
    // lazily resized on first use, including a dense-only factorization path.
    Vector prediction, scale, prior_variances;
    Matrix q_buffer, fp, forecast, normalized, gain, decrease, covariance, left;
    Eigen::LLT<Matrix> factor;
    Eigen::SelfAdjointEigenSolver<Matrix> consistency_eig;
    for (std::size_t end = intervals.size(); end > 0; --end) {
        const std::size_t k = end - 1;
        const auto& link = intervals[k];
        auto& current = result.smoothed[k]; // Still the filtered estimate.
        const auto& next = result.smoothed[end];
        const Matrix& f = link.transition;
        // An exactly diagonal process covariance needs neither a copy nor
        // symmetrization; keep the original averaging path for all others.
        const bool diagonal_noise = link.process_covariance.isDiagonal(0.0);
        if (!diagonal_noise) {
            q_buffer = link.process_covariance;
            symmetrize(q_buffer);
        }
        const Matrix& q = diagonal_noise ? link.process_covariance : q_buffer;

        if (f.isDiagonal(0.0) && current.covariance.isDiagonal(0.0) &&
            (diagonal_noise || q.isDiagonal(0.0)) &&
            filtered[end].covariance.isDiagonal(0.0) && next.covariance.isDiagonal(0.0)) {
            // The result already owns state/covariance copies. Independent
            // coordinates can be updated directly; failure discards the entire
            // local result. Preserve the canonical zero off-diagonal entries.
            prior_variances = current.covariance.diagonal();
            current.covariance.setZero();
            Matrix& lag = result.lag_one_covariances[k];
            lag.setZero(n, n);
            for (Eigen::Index i = 0; i < n; ++i) {
                const double a = f(i, i);
                const double prior = prior_variances(i);
                const double noise = q(i, i);
                const double offset = link.offset.size() == 0 ? 0.0 : link.offset(i);
                double prediction = a * current.state(i) + offset;
                if (!std::isfinite(prediction) ||
                    std::abs(prediction) >= 0.5 * std::numeric_limits<double>::max())
                    prediction = std::fma(a, current.state(i), offset);
                const double transition_covariance = a * prior;
                const double forecast_term = transition_covariance * a;
                double forecast = forecast_term + noise;
                constexpr double normal_min = std::numeric_limits<double>::min();
                constexpr double high_range = 0.5 * std::numeric_limits<double>::max();
                const bool informative_transition = a != 0.0 && prior != 0.0;
                bool precise = !std::isfinite(forecast) || forecast < normal_min || forecast >= high_range ||
                    (informative_transition && (std::abs(transition_covariance) < normal_min ||
                                                forecast_term < normal_min));
                PreciseForecast exact_forecast;
                if (precise) {
                    exact_forecast = exact_diagonal_forecast(a, prior, noise);
                    forecast = exact_forecast.rounded;
                }
                if (!std::isfinite(prediction) || !std::isfinite(forecast) || forecast <= 0.0) {
                    return failure(k, "nonfinite prediction or nonpositive forecast variance");
                }
                const double scale = 1.0 / std::sqrt(forecast);
                const double normalized_forecast = (scale * forecast) * scale;
                const double normalized_filtered = (scale * filtered[end].covariance(i, i)) * scale;
                if (!std::isfinite(normalized_forecast) || !std::isfinite(normalized_filtered) ||
                    normalized_forecast - normalized_filtered < -1e-10) {
                    return failure(k, "filtered covariance exceeds forecast");
                }
                // In a deterministic scalar channel, G=1/a exactly in
                // real arithmetic, irrespective of how a^2 P rounds. An
                // unrelated stochastic channel must not change this result.
                double gain = noise == 0.0 ? 1.0 / a : transition_covariance / forecast;
                double proportion = noise == 0.0 ? 0.0 : noise / forecast;
                const double next_variance = next.covariance(i, i);
                double cross_covariance = gain * next_variance;
                double future_variance = cross_covariance * gain;
                double conditional = prior * proportion;
                double smoothed_variance = future_variance + conditional;
                // The ordinary recurrence is unchanged for well-scaled terms.
                // Replay unusual range cases with an exponent-separated gain
                // and lag: either can underflow/overflow alone even when the
                // final covariance and lag entries are finite.
                const bool tiny_gain = (noise == 0.0 || informative_transition) && std::abs(gain) < normal_min;
                const bool tiny_cross = gain != 0.0 && next_variance != 0.0 &&
                                        std::abs(cross_covariance) < normal_min;
                const bool tiny_future = cross_covariance != 0.0 && gain != 0.0 && future_variance < normal_min;
                const bool tiny_conditional = noise != 0.0 && prior != 0.0 &&
                                              (proportion < normal_min || conditional < normal_min);
                if (precise || !std::isfinite(gain) || !std::isfinite(cross_covariance) ||
                    !std::isfinite(smoothed_variance) || smoothed_variance >= high_range ||
                    tiny_gain || tiny_cross || tiny_future || tiny_conditional) {
                    if (!precise) {
                        exact_forecast = exact_diagonal_forecast(a, prior, noise);
                        precise = true;
                    }
                    const ScaledValue transition = split_scaled(a);
                    const ScaledValue prior_scaled = split_scaled(prior);
                    const ScaledValue noise_scaled = split_scaled(noise);
                    const ScaledValue next_scaled = split_scaled(next_variance);
                    const ScaledValue gain_scaled = noise == 0.0
                        ? divide_scaled(split_scaled(1.0), transition)
                        : divide_scaled(multiply_scaled(transition, prior_scaled), exact_forecast.scaled);
                    const ScaledValue proportion_scaled = noise == 0.0 ? ScaledValue{}
                        : divide_scaled(noise_scaled, exact_forecast.scaled);
                    const ScaledValue lag_scaled = multiply_scaled(gain_scaled, next_scaled);
                    const ScaledValue future_scaled = multiply_scaled(lag_scaled, gain_scaled);
                    const ScaledValue conditional_scaled = multiply_scaled(prior_scaled, proportion_scaled);
                    cross_covariance = materialize(lag_scaled);
                    smoothed_variance = materialize(add_nonnegative(future_scaled, conditional_scaled));
                    // State arithmetic has its own exact fallback if these
                    // rounded ratios fall outside binary64.
                    gain = materialize(gain_scaled);
                    proportion = materialize(proportion_scaled);
                }
                current.state(i) = noise == 0.0
                    ? deterministic_smoothed_state(next.state(i), offset, a)
                    : stochastic_smoothed_state(current.state(i), next.state(i), offset, a, prior,
                                               noise, forecast, gain, proportion, transition_covariance);
                current.covariance(i, i) = smoothed_variance;
                lag(i, i) = cross_covariance;
                if (!std::isfinite(smoothed_variance) ||
                    smoothed_variance < 0.0 || !std::isfinite(cross_covariance)) {
                    return failure(k, "nonfinite smoothed state or cross-covariance");
                }
            }
            if (!current.state.allFinite()) {
                return failure(k, "nonfinite smoothed state or cross-covariance");
            }
            continue;
        }

        prediction.noalias() = f * current.state;
        if (link.offset.size() != 0) {
            prediction += link.offset;
        }
        fp.noalias() = f * current.covariance;
        forecast = fp * f.transpose() + q;
        symmetrize(forecast);
        if (!prediction.allFinite() || !forecast.allFinite() ||
            (forecast.diagonal().array() <= 0.0).any()) {
            return failure(k, "nonfinite prediction or nonpositive forecast variance");
        }

        // If D scales each forecast standard deviation to one, solve
        // (D P_pred D) Z = D F P_filtered, then G = Z' D. No explicit inverse.
        scale = forecast.diagonal().cwiseSqrt().cwiseInverse();
        normalized = scale.asDiagonal() * forecast * scale.asDiagonal();
        symmetrize(normalized);
        if (!normalized.allFinite()) {
            return failure(k, "nonfinite scaled forecast");
        }
        gain.resize(n, n);
        if (forecast.isDiagonal(0.0)) {
            // Direct division avoids squaring a rounded square root, in
            // particular for independent random walks with very small noise.
            for (Eigen::Index j = 0; j < n; ++j) {
                gain.col(j) = fp.row(j).transpose() / forecast(j, j);
            }
        } else {
            factor.compute(normalized);
            const double pivot_floor =
                64.0 * std::numeric_limits<double>::epsilon() * static_cast<double>(n);
            if (factor.info() != Eigen::Success ||
                factor.matrixLLT().diagonal().array().square().minCoeff() <= pivot_floor) {
                return failure(k, "singular or ill-conditioned forecast");
            }
            gain = factor.solve(scale.asDiagonal() * fp).transpose() * scale.asDiagonal();
        }
        if (!gain.allFinite()) {
            return failure(k, "nonfinite smoothing gain");
        }
        if (!consistent_update(normalized, filtered[end].covariance, scale, decrease,
                               consistency_eig)) {
            return failure(k, "filtered covariance exceeds forecast");
        }

        // Form the conditional covariance in Joseph form. Subtracting nearly
        // equal covariances loses information after a precise measurement.
        Matrix& lag = result.lag_one_covariances[k];
        lag.noalias() = gain * next.covariance;
        covariance.noalias() = lag * gain.transpose();
        // If Q is exactly zero and the forecast is positive definite, F is
        // invertible. The conditional covariance is exactly zero; evaluating
        // (I-GF) P (I-GF)' would add a spurious variance of order eps^2 P.
        const bool deterministic=q.isZero(0.0);
        if (!deterministic) {
            left = Matrix::Identity(n, n) - gain * f;
            covariance.noalias() += left * current.covariance * left.transpose();
            covariance.noalias() += gain * q * gain.transpose();
        }
        symmetrize(covariance);
        const bool upper=deterministic&&f.isUpperTriangular(0.);
        const bool lower=deterministic&&!upper&&f.isLowerTriangular(0.);
        bool state_ok;
        if(upper||lower) {
            state_ok=deterministic_triangular_mean(f,next.state,link.offset,upper,current.state);
        }else{
            current.state.noalias() += gain * (next.state - prediction);
            state_ok=current.state.allFinite()||repair_dense_smoothed_mean(
                filtered[k].state,next.state,prediction,gain,current.state);
        }
        if (!state_ok) {
            return failure(k, "nonfinite smoothed state or cross-covariance");
        }
        if (!lag.allFinite()) {
            if (!deterministic || !repair_dense_moment_product(gain, next.covariance, false, lag)) {
                return failure(k, "nonfinite smoothed state or cross-covariance");
            }
            // Q is zero, so the covariance is only this future term.
            // The original product may have consumed the failed lag.
            covariance.noalias() = lag * gain.transpose();
            symmetrize(covariance);
        }
        try {
            detail::validate_positive_semidefinite(covariance, "RTS smoothed covariance");
        } catch (const std::invalid_argument&) {
            // Nonfinite products can arise even when their signed sums are
            // representable. Do not repair a finite matrix that failed the
            // original PSD check or change the stochastic Joseph path.
            if (!deterministic || covariance.allFinite() ||
                !repair_dense_moment_product(lag, gain, true, covariance)) {
                return failure(k, "invalid smoothed covariance");
            }
            symmetrize(covariance);
            try {
                detail::validate_positive_semidefinite(covariance, "RTS smoothed covariance");
            } catch (const std::invalid_argument&) {
                return failure(k, "invalid smoothed covariance");
            }
        }
        // The previous filtered covariance is no longer needed. Recycle its
        // storage as the next posterior workspace instead of disposing of it.
        std::swap(current.covariance, covariance);
    }
    return result;
}

} // namespace control_library
