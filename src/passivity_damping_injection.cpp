#include <control_library/passivity_damping_injection.hpp>

#include "quadratic_cost_accumulator.hpp"
#include <cfenv>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {
using Index=Eigen::Index;
using Sum=detail::QuadraticCostAccumulator;
static_assert(sizeof(double)==8 && std::numeric_limits<double>::is_iec559 &&
              std::numeric_limits<double>::digits==53 && std::numeric_limits<double>::radix==2 &&
              std::numeric_limits<double>::min_exponent==-1021 && std::numeric_limits<double>::max_exponent==1024,
              "Passivity damping requires IEC 559 binary64");

// Aligned with the separate two-DOF PID arithmetic precondition. Do not infer
// actual hardware arithmetic solely from the CRT mode or an exact subnormal
// product: probe both rounding ties and an inexact gradual-underflow result.
// Non-stop exceptions are a caller precondition; this is not a trap mask change.
bool supported_environment() {
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0) || defined(_M_FP_FAST)
    return false;
#else
    if(std::fegetround()!=FE_TONEAREST)return false;
    std::fexcept_t flags{};
    if(std::fegetexceptflag(&flags,FE_ALL_EXCEPT)!=0)return false;
    volatile double m=std::numeric_limits<double>::denorm_min(),one=1.;
    volatile double normal=std::numeric_limits<double>::min(),half=.5;
    volatile double half_plus=0x1.0000000000001p-1;
    volatile double half_ulp=0x1p-53,three_quarter_ulp=0x1.8p-53;
    // Materialize the probe arithmetic in volatile result objects, in
    // separate full expressions BEFORE restoring standard exception flags.
    // Volatile operands alone do not enforce this ordering in every compiler.
    volatile double input_probe=m*one;
    volatile double exact_probe=normal*half;
    volatile double inexact_probe=normal*half_plus;
    volatile double tie_probe=one+half_ulp;
    volatile double above_probe=one+three_quarter_ulp;
    const double input=input_probe,exact=exact_probe,inexact=inexact_probe;
    const double tie=tie_probe,above=above_probe;
    const double expected_min=std::numeric_limits<double>::denorm_min();
    const double expected_half=0x1p-1023,expected_tie=1.,expected_above=0x1.0000000000001p0;
    const bool pass=std::memcmp(&input,&expected_min,sizeof(double))==0 &&
                    std::memcmp(&exact,&expected_half,sizeof(double))==0 &&
                    std::memcmp(&inexact,&expected_half,sizeof(double))==0 &&
                    std::memcmp(&tie,&expected_tie,sizeof(double))==0 &&
                    std::memcmp(&above,&expected_above,sizeof(double))==0;
    const bool restored=std::fesetexceptflag(&flags,FE_ALL_EXCEPT)==0;
    return pass&&restored&&std::fegetround()==FE_TONEAREST;
#endif
}
void term(Sum& s,double a,double b,double weight=1.) {
    if(a!=0.&&b!=0.&&weight!=0.)s.add(Sum::split(a),Sum::split(b),weight,false);
}
void scalar(Sum& s,double x) {term(s,x,1.);}
PassivityScaledValue rounded_scale(Sum& sum) {
    const auto t=sum.finish_scaled();return {t.fraction,t.exponent};
}
bool larger_magnitude(const PassivityScaledValue& a,const PassivityScaledValue& b) {
    if(a.fraction==0.)return false;
    if(b.fraction==0.)return true;
    return a.exponent>b.exponent||(a.exponent==b.exponent&&std::abs(a.fraction)>std::abs(b.fraction));
}
// Refuse a command if its true magnitude exceeds max, even if nearest
// rounding would yield max, or if a nonzero exact sum would round to zero.
bool finite_command(Sum sum,double& value) {
    Sum sign_copy=sum;const auto sign=rounded_scale(sign_copy).fraction;
    if(sign==0.){value=0.;return true;}
    Sum bound=sum;scalar(bound,sign>0.?-std::numeric_limits<double>::max():std::numeric_limits<double>::max());
    const auto excess=rounded_scale(bound).fraction;
    if((sign>0.&&excess>0.)||(sign<0.&&excess<0.))return false;
    value=sum.finish();return std::isfinite(value)&&value!=0.;
}
// Exact signed checks on both inequalities, not a division or a rounded
// diagnostic. All products have at most three represented binary64 factors.
struct MatchingDefect {
    Sum residual,positive,negative;
    double relative;
    MatchingDefect(double absolute,double rel):relative(rel) {
        scalar(positive,-absolute);scalar(negative,-absolute);
    }
    void add(double a,double b,double sign=1.) {
        if(a==0.||b==0.)return;
        term(residual,a,b,sign);term(positive,a,b,sign);term(negative,a,b,-sign);
        if(relative!=0.) {
            const double x=std::abs(a),y=std::abs(b);
            term(positive,x,y,-relative);term(negative,x,y,-relative);
        }
    }
    bool passed() {return rounded_scale(positive).fraction<=0.&&rounded_scale(negative).fraction<=0.;}
    PassivityScaledValue magnitude() {auto v=rounded_scale(residual);v.fraction=std::abs(v.fraction);return v;}
};
bool finite_nonnegative(double x) {return std::isfinite(x)&&x>=0.;}
void validate(const Matrix& J,const Vector& r,const Matrix& G,const Vector& g,
              const Vector& gd,const Vector* shape,const Vector& d,const PassivityDampingOptions& o) {
    const Index n=J.rows(),m=G.cols();
    if(n<=0||J.cols()!=n||G.rows()!=n||r.size()!=n||g.size()!=n||gd.size()!=n||
       (shape&&shape->size()!=m)||d.size()!=m||!J.allFinite()||!r.allFinite()||!G.allFinite()||
       !g.allFinite()||!gd.allFinite()||(shape&&!shape->allFinite())||!d.allFinite()||
       !finite_nonnegative(o.matching_absolute_tolerance)||!finite_nonnegative(o.matching_relative_tolerance)||
       o.matching_relative_tolerance>=1.)
        throw std::invalid_argument("Invalid passivity damping dimensions, data or matching allowances");
    for(Index i=0;i<n;++i) {
        if(J(i,i)!=0.||r(i)<0.)throw std::invalid_argument("Interconnection must be exactly skew and state damping nonnegative");
        for(Index j=0;j<i;++j)if(J(i,j)!=-J(j,i))throw std::invalid_argument("Interconnection must be exactly skew");
    }
    for(Index j=0;j<m;++j)if(d(j)<0.)throw std::invalid_argument("Port damping must be nonnegative");
}
PassivityDampingResult evaluate_supported(
    const Matrix& J,const Vector& r,const Matrix& G,const Vector& g,const Vector& gd,
    const Vector* shape,const Vector& d,const PassivityDampingOptions& o) {
    validate(J,r,G,g,gd,shape,d,o);
    const Index n=J.rows(),m=G.cols();
    PassivityDampingResult result;Vector command(m);
    // Each port uses the exact unrounded expression. Do not form rounded y,
    // a separate damping coefficient, or a matrix product before cancellation.
    for(Index j=0;j<m;++j) {
        Sum s;if(shape)scalar(s,(*shape)(j));
        for(Index i=0;i<n;++i)term(s,G(i,j),gd(i),-d(j));
        if(!finite_command(s,command(j))) {
            result.message="True command is outside the finite represented range or nonzero rounds to zero";
            return result;
        }
    }
    bool exact_match=true,within_match=true;PassivityScaledValue maximum{};
    for(Index i=0;i<n;++i) {
        MatchingDefect e(o.matching_absolute_tolerance,o.matching_relative_tolerance);
        // Keep g and gd separate: subtracting/overflowing them first could
        // change both the exact residual and its absolute-term scale.
        for(Index j=0;j<n;++j){e.add(J(i,j),g(j));e.add(J(i,j),gd(j),-1.);}
        e.add(r(i),g(i),-1.);e.add(r(i),gd(i));
        if(shape)for(Index j=0;j<m;++j)e.add(G(i,j),(*shape)(j));
        const auto magnitude=e.magnitude();
        exact_match=exact_match&&magnitude.fraction==0.;
        // Defect::magnitude touches only residual; the two margin sums remain exact.
        const bool passed=e.passed();within_match=within_match&&passed;
        if(larger_magnitude(magnitude,maximum))maximum=magnitude;
    }
    // Independently certify the ORIGINAL represented instantaneous derivative.
    // J is exactly skew. The pairwise expression sums both original terms
    // using the same represented J entry and its exact negation.
    Sum rate;
    for(Index i=0;i<n;++i) {
        for(Index j=i+1;j<n;++j) {
            term(rate,gd(i),g(j),J(i,j));term(rate,gd(j),g(i),-J(i,j));
        }
        term(rate,gd(i),g(i),-r(i));
        for(Index j=0;j<m;++j)term(rate,gd(i),command(j),G(i,j));
    }
    result.energy_rate=rounded_scale(rate);result.maximum_matching_defect=maximum;
    result.exact_shaping_match=exact_match;result.shaping_matched=within_match;
    result.nonincreasing_energy=result.energy_rate.fraction<=0.;
    result.strictly_decreasing_energy=result.energy_rate.fraction<0.;
    result.command=std::move(command);result.has_candidate=true;
    const bool success=within_match&&result.nonincreasing_energy;
    result.status=success?NumericalStatus::success:NumericalStatus::tolerance_not_met;
    result.message=success?"Pointwise original matching bound and nonpositive represented energy rate":
        "Pointwise matching bound or nonpositive represented energy rate not met";
    return result;
}
PassivityDampingResult unsupported() {
    PassivityDampingResult r;r.unsupported_floating_environment=true;r.message="Unsupported floating-point environment";return r;
}
}
PassivityDampingResult evaluate_passivity_damping_injection(
    const Matrix& J,const Vector& r,const Matrix& G,const Vector& g,const Vector& gd,
    const Vector& shape,const Vector& d,const PassivityDampingOptions& o) {
    if(!supported_environment())return unsupported();
    return evaluate_supported(J,r,G,g,gd,&shape,d,o);
}
PassivityDampingResult evaluate_passivity_damping_injection(
    const Matrix& J,const Vector& r,const Matrix& G,const Vector& g,const Vector& d) {
    if(!supported_environment())return unsupported();
    return evaluate_supported(J,r,G,g,g,nullptr,d,{});
}

} // namespace control_library
