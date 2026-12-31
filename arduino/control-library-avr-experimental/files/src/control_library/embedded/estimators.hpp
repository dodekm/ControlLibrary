/// @file
/// @brief Allocation-free scalar streaming moments and discrete Kalman estimation.
#pragma once
#include <control_library/embedded/core.hpp>
namespace control_library { namespace embedded {

/// @brief Scalar Welford running mean and unnormalized centered second moment.
/// Exact uint32_t count; native scalar mean/M2, no growing history. Refuse
/// count exhaustion or unresolved range before updating. This is the ordinary
/// scalar recurrence, not a correctly-rounded arbitrary-offset covariance.
/// The count conversion may round at large counts under binary32.
/// @tparam Real Native float or double scalar.
template <class Real = float> class RunningMoments {
  public:
    /// @brief Initialize an empty scalar record.
    RunningMoments() noexcept : count_(0),mean_(Real(0)),moment_(Real(0)) {}
    /// @brief Clear count, mean and centered moment.
    void reset() noexcept {count_=0;mean_=moment_=Real(0);}
    /// @brief Consume one finite scalar observation transactionally.
    /// @param x New finite raw observation.
    /// @return Success, invalid input, or count/range failure.
    Status update(Real x) noexcept {
        if (!detail::finite(x))return Status::invalid_input;
        if (count_==static_cast<uint32_t>(-1))return Status::numerical_failure;
        if (count_==0) {mean_=x;moment_=Real(0);count_=1;return Status::ok;}
        const uint32_t n=count_+uint32_t(1);
        Real increment,new_mean;
        if (!detail::scaled_difference(Real(1)/static_cast<Real>(n),x,mean_,increment) ||
            !detail::checked_sum(mean_,increment,new_mean))return Status::numerical_failure;
        const Real lo=mean_<x?mean_:x,hi=mean_>x?mean_:x;
        new_mean=detail::command_limit(new_mean,lo,hi);
        const Real d1=x-mean_,d2=x-new_mean;
        Real term,next_moment;
        if (!detail::finite(d1) || !detail::finite(d2) ||
            !detail::checked_product(d1,d2,term) || term<Real(0) ||
            !detail::checked_sum(moment_,term,next_moment))return Status::numerical_failure;
        mean_=new_mean;moment_=next_moment;count_=n;return Status::ok;
    }
    /// @return Exact retained unsigned observation count.
    uint32_t count() const noexcept {return count_;}
    /// @brief Read the current numerical mean.
    /// @param output Mean written only when at least one observation exists.
    /// @return Success or invalid input (empty record).
    Status mean(Real& output) const noexcept {
        if (!count_)return Status::invalid_input;
        output=mean_;return Status::ok;
    }
    /// @brief Read numerical population variance (M2/count).
    /// @param output Variance written only for nonempty record.
    /// @return Success or invalid input.
    Status population_variance(Real& output) const noexcept {
        if (!count_)return Status::invalid_input;
        output=moment_/static_cast<Real>(count_);return Status::ok;
    }
    /// @brief Read numerical sample variance (M2/(count-1)).
    /// @param output Variance written only for at least two observations.
    /// @return Success or invalid input.
    Status sample_variance(Real& output) const noexcept {
        if (count_<2)return Status::invalid_input;
        output=moment_/static_cast<Real>(count_-1);return Status::ok;
    }
  private:
    uint32_t count_;
    Real mean_,moment_;
};

/// @brief Scalar discrete linear model x_next=a*x+b*u+w, measurement y=h*x+v.
/// q>=0 and r>0 are the assumed independent noise variances in native units.
/// @tparam Real Native float or double scalar.
template <class Real = float> struct ScalarKalmanOptions {
    Real a; ///< Discrete state-transition coefficient.
    Real b; ///< Discrete known-input coefficient.
    Real h; ///< Scalar measurement coefficient.
    Real q; ///< Finite nonnegative assumed process variance.
    Real r; ///< Finite strictly positive assumed measurement variance.
    /// @brief Initialize a unit random-walk model with unit measurement variance.
    ScalarKalmanOptions() noexcept : a(Real(1)),b(Real(0)),h(Real(1)),q(Real(0)),r(Real(1)) {}
};
/// @brief Successful scalar correction diagnostics in native units.
/// @tparam Real Native float or double scalar.
template <class Real = float> struct ScalarKalmanUpdate {
    Real estimate; ///< Corrected scalar state estimate.
    Real variance; ///< Corrected represented nonnegative covariance.
    Real innovation; ///< Measured minus predicted scalar output.
    Real innovation_variance; ///< Computed finite positive innovation variance.
    Real gain; ///< Scalar correction gain.
    /// @brief Initialize diagnostic fields to zero (not a success sentinel).
    ScalarKalmanUpdate() noexcept : estimate(Real(0)),variance(Real(0)),innovation(Real(0)),innovation_variance(Real(0)),gain(Real(0)) {}
};

/// @brief Fixed-memory scalar Kalman filter, no heap or matrix dependency.
/// Predict with a held discrete input, then correct from the new measurement;
/// separate calls commit individually, or step(u,y,update) commits both
/// atomically. Covariance correction uses the scalar Joseph form, retaining
/// nonnegative represented variances. If both positive covariance terms are
/// at or below minimum normal, a supported tiny-product correction can use
/// their common power-of-two scale for gain and Joseph covariance before
/// restoring the physical innovation variance and corrected covariance.
/// Ordinary and unsupported-scale arithmetic retain the original recurrence.
/// This is native precision, not an identifiability/actual uncertainty certificate.
/// @tparam Real Native float or double scalar.
template <class Real = float> class ScalarKalmanFilter {
  public:
    /// @brief Initialize an unconfigured scalar estimator.
    ScalarKalmanFilter() noexcept : options_(),estimate_(Real(0)),variance_(Real(0)),configured_(false) {}
    /// @brief Install a discrete scalar model and valid initial state.
    /// @param options Fixed transition, measurement and noise settings.
    /// @param estimate Finite initial scalar estimate.
    /// @param variance Finite nonnegative initial variance.
    /// @return Success, invalid configuration, or invalid input.
    Status configure(const ScalarKalmanOptions<Real>& options, Real estimate, Real variance) noexcept {
        if (!detail::finite(options.a)||!detail::finite(options.b)||!detail::finite(options.h)||
            !detail::finite(options.q)||!detail::finite(options.r)||options.q<Real(0)||!(options.r>Real(0)))
            return Status::invalid_configuration;
        if (!detail::finite(estimate)||!detail::finite(variance)||variance<Real(0))return Status::invalid_input;
        options_=options;estimate_=estimate;variance_=variance;configured_=true;return Status::ok;
    }
    /// @brief Replace state and variance, preserving fixed model.
    /// @param estimate Finite replacement state.
    /// @param variance Finite nonnegative replacement variance.
    /// @return Success, not configured, or invalid input.
    Status reset(Real estimate,Real variance) noexcept {
        if (!configured_)return Status::not_configured;
        if (!detail::finite(estimate)||!detail::finite(variance)||variance<Real(0))return Status::invalid_input;
        estimate_=estimate;variance_=variance;return Status::ok;
    }
    /// @brief Predict one discrete transition, committing on success.
    /// @param input Finite known scalar input over the previous interval.
    /// @return Success, not configured, invalid input, or numerical failure.
    Status predict(Real input) noexcept {
        if (!configured_)return Status::not_configured;
        if (!detail::finite(input))return Status::invalid_input;
        Real ax,bu,x,ap,apa,p;
        if (!detail::checked_product(options_.a,estimate_,ax)||!detail::checked_product(options_.b,input,bu)||
            !detail::checked_sum(ax,bu,x)||!detail::checked_product(options_.a,variance_,ap)||
            !detail::checked_product(ap,options_.a,apa)||!detail::checked_sum(apa,options_.q,p)||p<Real(0))
            return Status::numerical_failure;
        estimate_=x;variance_=p;return Status::ok;
    }
    /// @brief Correct the current predicted state with one measurement.
    /// @param measurement Finite scalar measurement at current state time.
    /// @param output Correction diagnostics written only on success.
    /// @return Success, not configured, invalid input, or numerical failure.
    Status correct(Real measurement,ScalarKalmanUpdate<Real>& output) noexcept {
        if (!configured_)return Status::not_configured;
        if (!detail::finite(measurement))return Status::invalid_input;
        Real predicted,hp,hph,s;
        if (!detail::checked_product(options_.h,estimate_,predicted)||
            !detail::checked_product(options_.h,variance_,hp)||
            !detail::checked_product(hp,options_.h,hph)||!detail::checked_sum(hph,options_.r,s)||!(s>Real(0)))
            return Status::numerical_failure;
        const Real innovation=measurement-predicted;
        Real gain=hp/s;
        Real covariance_p=variance_,covariance_r=options_.r;
        bool normalized_covariance=false;
        const Real minimum_normal=detail::ScalarLimits<Real>::smallest_normal();
        // Both covariance terms divided by the same represented power of two
        // are exact normal values under gradual binary32/64. A tiny P*h may
        // have rounded to zero although its ratio with tiny S is order one.
        // Reuse that common scale for Joseph, avoiding two separate tiny
        // product roundings before their sum. Keep ordinary and unresolved
        // ranges on the established native path.
        if (variance_>Real(0) && variance_<=minimum_normal && options_.r<=minimum_normal &&
            options_.h!=Real(0) && (detail::magnitude(hp)<minimum_normal ||
                                    hph<minimum_normal || s<minimum_normal)) {
            const Real pn=variance_/minimum_normal,rn=options_.r/minimum_normal;
            Real hn,hhn,sn,restored_s;
            if (detail::finite(pn) && pn>=minimum_normal && detail::finite(rn) && rn>=minimum_normal &&
                detail::checked_product(options_.h,pn,hn) && detail::magnitude(hn)>=minimum_normal &&
                detail::checked_product(hn,options_.h,hhn) && hhn>=minimum_normal &&
                detail::checked_sum(hhn,rn,sn) && sn>Real(0) &&
                detail::checked_product(minimum_normal,sn,restored_s) && restored_s>Real(0)) {
                const Real normalized_gain=hn/sn;
                if (detail::finite(normalized_gain) && detail::magnitude(normalized_gain)>=minimum_normal) {
                    gain=normalized_gain;s=restored_s;covariance_p=pn;covariance_r=rn;
                    normalized_covariance=true;
                }
            }
        }
        if (!detail::finite(innovation)||!detail::finite(gain))return Status::numerical_failure;
        Real move,new_estimate,kh;
        if (!detail::checked_product(gain,innovation,move)||!detail::checked_sum(estimate_,move,new_estimate)||
            !detail::checked_product(gain,options_.h,kh))return Status::numerical_failure;
        const Real c=Real(1)-kh;
        if (!detail::finite(c))return Status::numerical_failure;
        Real cp,cpc,kr,krk,p;
        // (1-Kh)^2 P + K^2 R, scaled by the variance before squaring.
        if (!detail::checked_product(c,covariance_p,cp)||!detail::checked_product(cp,c,cpc)||
            !detail::checked_product(gain,covariance_r,kr)||!detail::checked_product(kr,gain,krk)||
            !detail::checked_sum(cpc,krk,p)||p<Real(0))return Status::numerical_failure;
        if (normalized_covariance && !detail::checked_product(minimum_normal,p,p))
            return Status::numerical_failure;
        ScalarKalmanUpdate<Real> result;result.estimate=new_estimate;result.variance=p;
        result.innovation=innovation;result.innovation_variance=s;result.gain=gain;
        estimate_=new_estimate;variance_=p;output=result;return Status::ok;
    }
    /// @brief Predict then correct as one atomic state transition.
    /// @param input Finite known previous-interval input.
    /// @param measurement Finite new-time scalar measurement.
    /// @param output Correction diagnostics written only when both phases succeed.
    /// @return Success, not configured, invalid input, or numerical failure.
    Status step(Real input,Real measurement,ScalarKalmanUpdate<Real>& output) noexcept {
        ScalarKalmanFilter trial=*this;ScalarKalmanUpdate<Real> result;
        Status status=trial.predict(input);if (!succeeded(status))return status;
        status=trial.correct(measurement,result);if (!succeeded(status))return status;
        *this=trial;output=result;return Status::ok;
    }
    /// @return True when valid model settings and initial state were installed.
    bool configured() const noexcept {return configured_;}
    /// @return Current predicted or corrected scalar estimate.
    Real estimate() const noexcept {return estimate_;}
    /// @return Current represented nonnegative state variance.
    Real variance() const noexcept {return variance_;}
  private:
    ScalarKalmanOptions<Real> options_;
    Real estimate_,variance_;
    bool configured_;
};

} } // namespace control_library::embedded