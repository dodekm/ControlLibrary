#include <control_library/polynomial_endpoint_filter.hpp>
#include "quadratic_cost_accumulator.hpp"
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace control_library {
namespace {
using Sum=detail::QuadraticCostAccumulator;
using Key=std::uint64_t;
constexpr Key sign_bit=Key{1}<<63;
Key representation(double x) {
    Key q{};static_assert(sizeof(q)==sizeof(x),"binary64 lattice layout");
    std::memcpy(&q,&x,sizeof(q));return q;
}
// Numeric monotone finite lattice with exactly one zero key.
Key key(double x) {const Key q=representation(x),mag=q&~sign_bit;return (q&sign_bit)?sign_bit-mag:sign_bit+mag;}
double number(Key k) {const Key q=k<sign_bit?sign_bit|(sign_bit-k):k-sign_bit;double x{};std::memcpy(&x,&q,sizeof(x));return x;}
bool supported_environment() {
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0) || defined(_M_FP_FAST)
    return false;
#else
    if(!std::numeric_limits<double>::is_iec559||std::numeric_limits<double>::digits!=53||
       sizeof(double)!=8||representation(1.)!=0x3ff0000000000000ULL||
       representation(-0.)!=sign_bit||representation(std::numeric_limits<double>::max())!=0x7fefffffffffffffULL||
       representation(std::numeric_limits<double>::denorm_min())!=1U||
       std::fegetround()!=FE_TONEAREST)return false;
    std::fexcept_t flags{};
    if(std::fegetexceptflag(&flags,FE_ALL_EXCEPT)!=0)return false;
    volatile double m=std::numeric_limits<double>::denorm_min(),one=1.;
    volatile double normal=std::numeric_limits<double>::min(),half=.5;
    volatile double half_plus=0x1.0000000000001p-1,half_ulp=0x1p-53,three_quarter_ulp=0x1.8p-53;
    // Volatile *results* in separate full expressions, before restoring flags.
    volatile double input_probe=m*one;
    volatile double exact_probe=normal*half;
    volatile double inexact_probe=normal*half_plus;
    volatile double tie_probe=one+half_ulp;
    volatile double above_probe=one+three_quarter_ulp;
    const double input=input_probe,exact=exact_probe,inexact=inexact_probe;
    const double tie=tie_probe,above=above_probe;
    const bool pass=representation(input)==1U && representation(exact)==0x0008000000000000ULL &&
                    representation(inexact)==0x0008000000000000ULL &&
                    representation(tie)==0x3ff0000000000000ULL && representation(above)==0x3ff0000000000001ULL;
    const bool restored=std::fesetexceptflag(&flags,FE_ALL_EXCEPT)==0;
    return pass&&restored&&std::fegetround()==FE_TONEAREST;
#endif
}

void require_environment() {
    if(!supported_environment())throw std::runtime_error("Unsupported detected polynomial endpoint filtering floating environment");
}
void validate_options(const PolynomialEndpointFilterOptions& o) {
    const bool linear=o.degree==EndpointPolynomialDegree::linear,quadratic=o.degree==EndpointPolynomialDegree::quadratic;
    if((!linear&&!quadratic)||o.window_samples<(linear?2U:3U)||o.window_samples>1024U||
       !std::isfinite(o.sample_period)||o.sample_period<=0.||o.maximum_local_rounding_cell_checks>8U)
        throw std::invalid_argument("Polynomial endpoint filtering requires degree 1 or 2, valid window through 1024, positive finite period and 0..8 local checks");
}
void validate_sample(double x) {
    if(!std::isfinite(x))throw std::invalid_argument("Polynomial endpoint filter raw sample/history must be finite");
}
void add(Sum& sum,double a,double b,double factor=1.,bool half=false) {
    if(a!=0.&&b!=0.&&factor!=0.)sum.add(Sum::split(a),Sum::split(b),factor,half);
}
int sign(Sum& s){const double f=s.finish_scaled().fraction;return f<0.?-1:(f>0.?1:0);}
// Exact compare N - D*T*x (T=1 for endpoint value; physical sampling period
// for derivative). For an adjacent midpoint, append each endpoint with half.
struct Quotient {
    const Sum& numerator;double D,T;
    int compare(double x) const {Sum s=numerator;add(s,D,T,-x);return sign(s);}
    int midpoint(double a,double b) const {Sum s=numerator;add(s,D,T,-a,true);add(s,D,T,-b,true);return sign(s);}
    // RN overflow boundary at +/- (max+2^970), not representable as a standalone double.
    int overflow_boundary(bool negative) const {
        Sum s=numerator;const double sg=negative?1.:-1.;
        add(s,D,T,sg*std::numeric_limits<double>::max());add(s,D,T,sg*0x1p970);return sign(s);
    }
};
double signed_zero(double x,double numerator_sign) {return x==0.?std::copysign(0.,numerator_sign):x;}
double select_cell(double a,double b,int midpoint_sign,double numerator_sign) {
    const double lo=a<b?a:b,hi=a<b?b:a;
    const double selected=midpoint_sign<0?lo:(midpoint_sign>0?hi:((representation(lo)&1U)==0?lo:hi));
    return signed_zero(selected,numerator_sign);
}

double rounded(const Sum& N,double D,double T,std::size_t local_limit,PolynomialEndpointRounding& diag) {
    const auto leading=[&]{Sum copy=N;return copy.finish_scaled();}();
    if(leading.fraction==0.)return 0.;
    const double M=std::numeric_limits<double>::max();const Quotient q{N,D,T};
    const int lower=q.compare(-M),upper=q.compare(M);
    if(lower<0&&upper>0)throw std::runtime_error("Polynomial endpoint quotient inconsistent range signs");
    if(lower==0)return -M;
    if(upper==0)return M;
    if(lower<0||upper>0){
        const bool neg=lower<0;diag.overflow_midpoint_checked=true;
        const int cmp=q.overflow_boundary(neg);
        const bool overflow=neg?cmp<=0:cmp>=0; // midpoint tie goes to infinite even exponent.
        return std::copysign(overflow?std::numeric_limits<double>::infinity():M,neg?-1.:1.);
    }
    if(local_limit!=0){
        int ed=0,et=0;const double fd=std::frexp(D,&ed),ft=std::frexp(T,&et);
        double x=std::scalbn(leading.fraction/(fd*ft),leading.exponent-ed-et);
        if(!std::isnan(x)){
            x=std::max(-M,std::min(M,x));
            for(std::size_t i=0;i<local_limit;++i){
                ++diag.local_cells;const int c=q.compare(x);
                if(c==0)return signed_zero(x,leading.fraction);
                const double direction=c>0?M:-M;if(x==direction)break;
                const double y=std::nextafter(x,direction);if(!std::isfinite(y)||y==x)break;
                const int mid=q.midpoint(x,y);
                if(mid==0)return select_cell(x,y,mid,leading.fraction);
                if((c>0&&mid<0)||(c<0&&mid>0))return signed_zero(x,leading.fraction);
                x=y;
            }
        }
    }
    diag.used_lattice=true;Key lo=key(-M),hi=key(M);
    // Strict finite bounds already independently certified by original signs.
    while(hi-lo>1U){
        if(diag.lattice_midpoints>=64U)throw std::runtime_error("Polynomial endpoint quotient bounded lattice did not close");
        const Key middle=lo+(hi-lo)/2U;const double x=number(middle);++diag.lattice_midpoints;
        if(!std::isfinite(x))throw std::runtime_error("Polynomial endpoint quotient nonfinite finite bracket midpoint");
        const int c=q.compare(x);if(c==0)return signed_zero(x,leading.fraction);if(c>0)lo=middle;else hi=middle;
    }
    const double a=number(lo),b=number(hi);
    if(!std::isfinite(a)||!std::isfinite(b)||!(a<b)||q.compare(a)<=0||q.compare(b)>=0)
        throw std::runtime_error("Polynomial endpoint quotient adjacent witness failed");
    return select_cell(a,b,q.midpoint(a,b),leading.fraction);
}
} // namespace

SampledPolynomialEndpointFilter::SampledPolynomialEndpointFilter(const std::vector<double>& history,
    const PolynomialEndpointFilterOptions& options):options_(options) {
    require_environment();validate_options(options_);
    if(history.size()!=options_.window_samples-1U)throw std::invalid_argument("Polynomial endpoint filter history must contain N-1 samples");
    for(double x:history)validate_sample(x);
    initialize_weights();history_=history;
}
SampledPolynomialEndpointFilter::SampledPolynomialEndpointFilter(double initial,
    const PolynomialEndpointFilterOptions& options,ConstantHistoryTag):options_(options) {
    require_environment();validate_options(options_);validate_sample(initial);
    initialize_weights();history_.assign(options_.window_samples-1U,initial);
}
SampledPolynomialEndpointFilter SampledPolynomialEndpointFilter::constant_prehistory(double initial,
    const PolynomialEndpointFilterOptions& options) {
    return SampledPolynomialEndpointFilter(initial,options,ConstantHistoryTag{});
}
void SampledPolynomialEndpointFilter::initialize_weights() {
    using I=std::int64_t;
    constexpr I maxn=1024;
    static_assert(maxn*(maxn*maxn-1)*(maxn*maxn-4)<(I{1}<<53),"exact integer slope denominator cap");
    const I n=static_cast<I>(options_.window_samples);
    const bool linear=options_.degree==EndpointPolynomialDegree::linear;
    const I dv=linear?n*(n+1):2*n*(n+1)*(n+2);
    const I ds=linear?n*(n*n-1):n*(n*n-1)*(n*n-4);
    value_denominator_=static_cast<double>(dv);slope_denominator_=static_cast<double>(ds);
    weights_.resize(options_.window_samples);
    // Orthogonal t_i=2i-(n-1), u_i=3t_i^2-(n^2-1).
    // Sum(t_i^2)=n(n^2-1)/3; Sum(u_i^2)=4n(n^2-1)(n^2-4)/5.
    // The integer ratios below are the endpoint value and index derivative of
    // the corresponding degree-1/2 orthogonal least-squares polynomial fit.
    for(I i=0;i<n;++i){
        const I t=2*i-(n-1),u=3*t*t-(n*n-1);
        const I v=linear?(n+1)+3*t:2*(n+2)*((n+1)+3*t)+5*u;
        const I s=linear?6*t:6*t*(n*n-4)+15*(n-1)*u;
        weights_[static_cast<std::size_t>(i)]={static_cast<double>(v),static_cast<double>(s)};
    }
}
void SampledPolynomialEndpointFilter::require_ready() const {
    if(history_.empty()||weights_.size()!=history_.size()+1U||cursor_>=history_.size())
        throw std::logic_error("Moved-from or uninitialized polynomial endpoint filter");
}
PolynomialEndpointEstimate SampledPolynomialEndpointFilter::evaluate(double sample) const {
    validate_sample(sample);PolynomialEndpointEstimate out;out.sample_index=sample_index_;
    Sum value,slope;const std::size_t past=history_.size();
    for(std::size_t i=0;i<weights_.size();++i){
        const double x=i<past?history_[(cursor_+i)%past]:sample;
        add(value,weights_[i].value,x);add(slope,weights_[i].slope,x);
    }
    out.value=rounded(value,value_denominator_,1.,options_.maximum_local_rounding_cell_checks,out.value_rounding);
    out.derivative=rounded(slope,slope_denominator_,options_.sample_period,options_.maximum_local_rounding_cell_checks,out.derivative_rounding);
    out.finite_value=std::isfinite(out.value);out.finite_derivative=std::isfinite(out.derivative);
    if(std::isnan(out.value)||std::isnan(out.derivative))throw std::runtime_error("Polynomial endpoint filter exact quotient unresolved");
    return out;
}
PolynomialEndpointEstimate SampledPolynomialEndpointFilter::preview(double sample) const {
    require_ready();require_environment();return evaluate(sample);
}
PolynomialEndpointEstimate SampledPolynomialEndpointFilter::step(double sample) {
    require_ready();require_environment();
    if(sample_index_==std::numeric_limits<std::size_t>::max())throw std::overflow_error("Polynomial endpoint filter sample index exhausted");
    const auto out=evaluate(sample);history_[cursor_]=sample;++sample_index_;if(++cursor_==history_.size())cursor_=0;
    return out;
}
void SampledPolynomialEndpointFilter::reset(const std::vector<double>& history) {
    require_ready();require_environment();
    if(history.size()!=history_.size())throw std::invalid_argument("Polynomial endpoint filter reset must preserve raw history length");
    for(double x:history)validate_sample(x);
    std::copy(history.begin(),history.end(),history_.begin());cursor_=sample_index_=0;
}
void SampledPolynomialEndpointFilter::reset_constant(double initial) {
    require_ready();require_environment();validate_sample(initial);std::fill(history_.begin(),history_.end(),initial);cursor_=sample_index_=0;
}

} // namespace control_library
