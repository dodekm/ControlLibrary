/// @file
/// @brief Electrical and mechanical equations for an ideal geared DC motor.
/// @ingroup cl_robotics

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <utility>
#include <stdexcept>
#include <type_traits>

namespace control_library {

/// @brief Positive finite motor constants in SI units.
struct DcMotorParameters {
    /// @brief Winding resistance in ohms.
    double resistance;
    /// @brief Winding inductance in henries.
    double inductance;
    /// @brief Motor shaft torque per ampere in N·m/A.
    double torque_constant;
    /// @brief Induced voltage per motor shaft angular velocity in V·s/rad.
    double back_emf_constant;
    /// @brief Positive ratio of motor speed to joint speed.
    double gear_ratio{1};
};

/// @brief Ideal geared DC motor with a single winding current state.
///
/// The ideal gear multiplies joint speed to obtain motor speed and multiplies motor torque to
/// obtain joint torque.
class DcMotor {
    // Integral samples still have fractional physical outputs. Keep AD results owning.
    template <typename Scalar>
    using ResultScalar = std::conditional_t<std::is_integral_v<Scalar>, double, Scalar>;

  public:
    /// @brief Construct a motor and copy its parameter values.
    /// @param parameters Physical constants of the motor and gear.
    /// @throws std::invalid_argument If any parameter is nonfinite or nonpositive.
    explicit DcMotor(DcMotorParameters parameters) : parameters_(parameters) {
        const auto positive = [](double v) { return std::isfinite(v) && v > 0; };
        if (!positive(parameters.resistance) || !positive(parameters.inductance) ||
            !positive(parameters.torque_constant) || !positive(parameters.back_emf_constant) ||
            !positive(parameters.gear_ratio)) {
            throw std::invalid_argument("DC motor parameters must be finite and positive");
        }
    }

    /// @brief Compute the derivative of winding current.
    /// @tparam Scalar Arithmetic or automatic differentiation scalar.
    /// @param voltage Applied terminal voltage in V.
    /// @param current Winding current in A.
    /// @param joint_velocity Joint angular velocity in rad/s.
    /// @return Current derivative in A/s after winding voltage drop and reflected back EMF.
    /// Integral samples produce a double; floating-point and AD samples retain their type.
    /// Finite binary64 samples retry unresolved cancellation/range using
    /// exponent-separated product expansions, then a numerical quotient.
    template <typename Scalar>
    ResultScalar<Scalar> current_derivative(const Scalar& voltage, const Scalar& current,
                                            const Scalar& joint_velocity) const {
        if constexpr (std::is_same_v<Scalar,double>) {
            return current_derivative_double(voltage,current,joint_velocity);
        } else {
            return (voltage - parameters_.resistance * current -
                    (parameters_.back_emf_constant * parameters_.gear_ratio) * joint_velocity) /
                   parameters_.inductance;
        }
    }

    /// @brief Map winding current to joint torque.
    /// @tparam Scalar Arithmetic or automatic differentiation scalar.
    /// @param current Winding current in A.
    /// @return Joint torque in N·m under the ideal gear model. Integral samples produce a double;
    /// floating-point and AD samples retain their type.
    /// Finite binary64 samples retry exceptional intermediate product ranges.
    template <typename Scalar> ResultScalar<Scalar> joint_torque(const Scalar& current) const {
        if constexpr (std::is_same_v<Scalar,double>) {
            const double gain=parameters_.torque_constant*parameters_.gear_ratio;
            const double ordinary=gain*current;
            if ((std::isnormal(gain) && (std::isnormal(ordinary) || current==0.0)) || !std::isfinite(current)) [[likely]]
                return ordinary;
            return joint_torque_fallback(current);
        } else {
            return (parameters_.torque_constant * parameters_.gear_ratio) * current;
        }
    }

    /// @brief Access the motor constants.
    /// @return Stored parameters by reference, valid during this object’s lifetime.
    const DcMotorParameters& parameters() const noexcept {
        return parameters_;
    }

  private:
    // These few exponent-separated terms are needed only for a binary64
    // evaluation whose ordinary expression cancels or loses product range.
    // Retain header-only use and the existing arithmetic/AD scalar path.
    struct Binary {double fraction{};int exponent{};};
    static Binary split(double value,int exponent=0) {
        int e=0;const double f=std::frexp(value,&e);
        return f==0.0?Binary{}:Binary{f,exponent+e};
    }
    static bool magnitude_less(Binary a,Binary b) {
        if(a.fraction==0.0)return b.fraction!=0.0;
        if(b.fraction==0.0)return false;
        return a.exponent==b.exponent?std::abs(a.fraction)<std::abs(b.fraction):a.exponent<b.exponent;
    }
    // An exact expansion of at most 1 + 2 + 4 signed product terms. The
    // mantissas and FMA remainders of products are normal or zero. The
    // exponents need not be representable physical double exponents.
    struct ScaledSum {
        std::array<Binary,7> partials{};
        std::size_t count{};
        void add(Binary x) {
            if(x.fraction==0.0)return;
            std::size_t out=0;
            for(std::size_t j=0;j<count;++j) {
                Binary y=partials[j];
                if(magnitude_less(x,y))std::swap(x,y);
                if(y.fraction==0.0)continue;
                const int gap=x.exponent-y.exponent;
                // Widely separated nonoverlapping terms remain separate;
                // this avoids rounding a surviving tiny physical term down
                // before larger terms have cancelled.
                if(gap>100){partials[out++]=y;continue;}
                const double yy=std::scalbn(y.fraction,-gap);
                const double hi=x.fraction+yy;
                // FastTwoSum: |x.fraction| >= |yy|, both aligned exactly.
                const double lo=yy-(hi-x.fraction);
                if(lo!=0.0)partials[out++]=split(lo,x.exponent);
                x=split(hi,x.exponent);
            }
            if(x.fraction!=0.0)partials[out++]=x;
            count=out;
        }
        void add_product(Binary a,Binary b) {
            if(a.fraction==0.0||b.fraction==0.0)return;
            const double p=a.fraction*b.fraction;
            const int e=a.exponent+b.exponent;
            add(split(p,e));
            add(split(std::fma(a.fraction,b.fraction,-p),e));
        }
        void add_product(Binary a,Binary b,Binary c) {
            if(a.fraction==0.0||b.fraction==0.0||c.fraction==0.0)return;
            const double p=a.fraction*b.fraction;
            const int e=a.exponent+b.exponent;
            add_product(split(p,e),c);
            add_product(split(std::fma(a.fraction,b.fraction,-p),e),c);
        }
        Binary rounded() const {
            if(count==0)return {};
            std::size_t n=count-1;
            const int e=partials[n].exponent;
            double hi=partials[n].fraction,lo=0.0;
            // Collapse the nonoverlapping expansion from its largest term.
            // An absorbed still-smaller term cannot change the high part;
            // its sign can resolve a half-way rounding tie.
            while(n>0) {
                --n;
                const double y=std::scalbn(partials[n].fraction,partials[n].exponent-e);
                const double x=hi;
                hi=x+y;
                lo=y-(hi-x);
                if(lo!=0.0||y==0.0)break;
            }
            if(n>0 && ((lo<0.0&&partials[n-1].fraction<0.0)||(lo>0.0&&partials[n-1].fraction>0.0))) {
                const double twice=2.0*lo,x=hi+twice;
                if(x-hi==twice)hi=x;
            }
            return split(hi,e);
        }
    };
    // Keep the cold range/cancellation expansion separate from the small
    // ordinary branch so a hot caller can inline the original expression.
    double joint_torque_fallback(double current) const {
        if(current==0.0)return current;
        ScaledSum sum;
        sum.add_product(split(parameters_.torque_constant),split(parameters_.gear_ratio),split(current));
        const auto v=sum.rounded();
        return std::scalbn(v.fraction,v.exponent);
    }
    double current_derivative_double(double voltage,double current,double speed) const {
        const double resistive=parameters_.resistance*current;
        const double gain=parameters_.back_emf_constant*parameters_.gear_ratio;
        const double emf=gain*speed;
        const double numerator=voltage-resistive-emf;
        const double ordinary=numerator/parameters_.inductance;
        const double magnitude=std::max({std::abs(voltage),std::abs(resistive),std::abs(emf)});
        // Keep the original operation order on well-resolved ordinary
        // values. A small numerator may need the product remainders; a
        // nonnormal gain may lose a term before multiplication by speed.
        if(std::abs(numerator)>0x1p-12*magnitude&&std::isnormal(numerator)&&std::isnormal(ordinary)&&
           (std::isnormal(gain)||speed==0.0)) [[likely]] return ordinary;
        return current_derivative_fallback(voltage,current,speed,ordinary);
    }
    // Keep this rare expansion out of the hot inline branch when the
    // compiler supports the ordinary non-inlining hint; all other builds
    // retain the same standard C++ semantics and header-only definition.
#if defined(_MSC_VER)
    __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
    [[gnu::noinline,gnu::cold]]
#endif
    double current_derivative_fallback(double voltage,double current,double speed,double ordinary) const {
        if(!std::isfinite(voltage)||!std::isfinite(current)||!std::isfinite(speed))return ordinary;
        if(voltage==0.0&&current==0.0&&speed==0.0)return 0.0;
        ScaledSum sum;
        sum.add(split(voltage));
        sum.add_product(split(-parameters_.resistance),split(current));
        sum.add_product(split(-parameters_.back_emf_constant),split(parameters_.gear_ratio),split(speed));
        const auto v=sum.rounded(),l=split(parameters_.inductance);
        if(v.fraction==0.0)return v.fraction;
        // The dyadic numerator expansion is rounded in normalized units;
        // the general quotient is numerical, not a correctly-rounded
        // rational arithmetic promise, particularly at subnormal outputs.
        return std::scalbn(v.fraction/l.fraction,v.exponent-l.exponent);
    }
    DcMotorParameters parameters_;
};

}
