#include <control_library/overlapping_allan_variance.hpp>

#include <array>
#include <cstring>
#include <stdexcept>

namespace control_library {
namespace {
using U=std::uint64_t;
using W=std::uint32_t;
constexpr U sign_bit=U{1}<<63;
constexpr U frac_mask=(U{1}<<52)-1U;
constexpr U exponent_mask=UINT64_C(0x7ff0000000000000);
constexpr U finite_max=UINT64_C(0x7fefffffffffffff);
constexpr U maximum_n=U{1}<<20;
static_assert(sizeof(double)==sizeof(U)&&std::numeric_limits<U>::digits==64&&
              std::numeric_limits<W>::digits==32&&std::numeric_limits<std::size_t>::digits<=64,
              "Overlapping Allan variance requires binary64 storage and 64/32-bit unsigned integer words");
U bits(const double& x){U u{};std::memcpy(&u,&x,sizeof(u));return u;}
double from_bits(U u){double x{};std::memcpy(&x,&u,sizeof(x));return x;}
void require_layout(){
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0) || defined(_M_FP_FAST)
    throw std::runtime_error("Overlapping Allan variance requires strict binary64 representation semantics");
#else
    if(!std::numeric_limits<double>::is_iec559||std::numeric_limits<double>::digits!=53||
       bits(1.)!=UINT64_C(0x3ff0000000000000)||bits(-0.)!=sign_bit||
       bits(std::numeric_limits<double>::denorm_min())!=1U||
       bits(std::numeric_limits<double>::max())!=finite_max)
        throw std::runtime_error("Unsupported overlapping Allan variance binary64 layout");
#endif
}
[[noreturn]] void width_failure(){throw std::runtime_error("Overlapping Allan variance integer capacity invariant failed");}

// Every sample is an integer times eta=2^-1074. With N<=2^20, the
// difference magnitude is <2^2118 (including rolling intermediate values
// <2^2119). The squared sum is <2^4256, 4 times that <2^4258.
template<std::size_t N> using Words=std::array<W,N>;
using Difference=Words<67>;
using Numerator=Words<134>;
using Small=Words<6>;

template<std::size_t N>
std::size_t used(const Words<N>& a){
    std::size_t i=N;while(i!=0U&&a[i-1U]==0U)--i;return i;
}
template<std::size_t N>
int compare(const Words<N>& a,const Words<N>& b){
    for(std::size_t i=N;i!=0U;--i)if(a[i-1U]!=b[i-1U])return a[i-1U]<b[i-1U]?-1:1;
    return 0;
}
template<std::size_t N>
void add_word(Words<N>& a,std::size_t i,U carry){
    while(carry!=0U){
        if(i>=N)width_failure();
        const U sum=static_cast<U>(a[i])+static_cast<W>(carry);
        a[i]=static_cast<W>(sum);
        carry=(carry>>32)+(sum>>32);
        ++i;
    }
}
template<std::size_t N>
void add(Words<N>& a,const Words<N>& b){
    U carry=0U;
    for(std::size_t i=0;i<N;++i){
        const U sum=static_cast<U>(a[i])+b[i]+carry;
        a[i]=static_cast<W>(sum);carry=sum>>32;
    }
    if(carry!=0U)width_failure();
}
template<std::size_t N>
void subtract(Words<N>& a,const Words<N>& b){
    U borrow=0U;
    for(std::size_t i=0;i<N;++i){
        const U t=static_cast<U>(b[i])+borrow;
        const U x=a[i];a[i]=static_cast<W>(x-t);borrow=x<t?1U:0U;
    }
    if(borrow!=0U)width_failure();
}
struct Dyadic{U significand;int exponent;};
// Exponent is in the physical coordinate, not eta units.
Dyadic decode(U u){
    const U f=u&frac_mask;
    const unsigned e=static_cast<unsigned>((u&exponent_mask)>>52);
    return e==0U?Dyadic{f,-1074}:Dyadic{(U{1}<<52)|f,static_cast<int>(e)-1075};
}
template<std::size_t N>
void add_shifted_word(Words<N>& a,W value,unsigned shift){
    const unsigned rem=shift%32U;
    add_word(a,shift/32U,static_cast<U>(value)<<rem);
}
template<std::size_t N>
void add_shifted_u64(Words<N>& a,U value,unsigned shift){
    add_shifted_word(a,static_cast<W>(value),shift);
    add_shifted_word(a,static_cast<W>(value>>32),shift+32U);
}
struct SignedDifference{
    Difference magnitude{};
    bool negative{};
    void insert(U raw,bool negate,unsigned doubled){
        const Dyadic q=decode(raw);
        if(q.significand==0U)return;
        Difference atom{};
        add_shifted_u64(atom,q.significand,static_cast<unsigned>(q.exponent+1074)+doubled);
        const bool sign=((raw&sign_bit)!=0U)!=negate;
        if(negative==sign){add(magnitude,atom);return;}
        const int cmp=compare(magnitude,atom);
        if(cmp>=0){subtract(magnitude,atom);if(cmp==0)negative=false;}
        else{subtract(atom,magnitude);magnitude=atom;negative=sign;}
    }
};
U square_work(const Difference& a,std::size_t& lo,std::size_t& hi){
    hi=used(a);lo=0U;
    if(hi==0U)return 0U;
    while(a[lo]==0U)++lo;
    U nonzero=0U;
    for(std::size_t i=lo;i<hi;++i)if(a[i]!=0U)++nonzero;
    return nonzero*static_cast<U>(hi-lo);
}
void add_square(Numerator& total,const Difference& a,std::size_t lo,std::size_t hi){
    for(std::size_t i=lo;i<hi;++i)if(a[i]!=0U){
        U carry=0U;
        for(std::size_t j=lo;j<hi;++j){
            // (2^32-1)^2 + (2^32-1) + (2^32-1) <= 2^64-1.
            const U t=static_cast<U>(a[i])*a[j]+total[i+j]+carry;
            total[i+j]=static_cast<W>(t);carry=t>>32;
        }
        add_word(total,i+hi,carry);
    }
}
Small times(const Small& a,U factor){
    Small out{};
    const W part[]={static_cast<W>(factor),static_cast<W>(factor>>32)};
    for(std::size_t i=0;i<a.size();++i)if(a[i]!=0U){
        for(std::size_t j=0;j<2U;++j)if(part[j]!=0U){
            const U p=static_cast<U>(a[i])*part[j];
            add_word(out,i+j,p);
        }
    }
    return out;
}
Small factor_words(U value){
    Small a{};a[0]=static_cast<W>(value);a[1]=static_cast<W>(value>>32);return a;
}
template<std::size_t N,std::size_t M>
Words<N> shifted(const Words<M>& a,unsigned shift){
    Words<N> out{};
    for(std::size_t i=0;i<M;++i)if(a[i]!=0U)
        add_shifted_word(out,a[i],shift+static_cast<unsigned>(32U*i));
    return out;
}
struct Display {
    U raw{};
    bool exact{};
    bool exceeds{};
    std::size_t mids{};
    std::size_t comparisons{};
};
// Compare the exact statistic to q (variance) or q^2 (deviation).
// Variance numerator is in eta^2 units. For deviation multiply numerator
// by 4 and compare denominator*sig^2*2^(2*(e+1075)); all shifts nonnegative,
 // even for the midpoint eta/2. For variance use denominator*sig*2^(e+2148).
template<bool Root>
Display round_display(const Numerator& total,U denominator){
    Display result{};
    if(used(total)==0U){result.exact=true;return result;}
    const Numerator a=Root?shifted<134>(total,2U):total;
    const auto cmp=[&](Dyadic q){
        ++result.comparisons;
        Small product=times(factor_words(denominator),q.significand);
        int shift=q.exponent+2148;
        if constexpr(Root){product=times(product,q.significand);shift=2*(q.exponent+1075);}
        if(shift<0)width_failure();
        return compare(a,shifted<134>(product,static_cast<unsigned>(shift)));
    };
    const auto midpoint=[](U floor){
        const Dyadic q=decode(floor);
        return Dyadic{2U*q.significand+1U,q.exponent-1};
    };
    const int top=cmp(decode(finite_max));
    if(top>=0){
        result.raw=finite_max;result.exact=top==0;result.exceeds=top>0;
        // The conceptual next lattice value above maximum finite is 2^1024.
        // Its midpoint rounds to infinity on equality (maximum finite is odd).
        if(top>0&&cmp(midpoint(finite_max))>=0)result.raw=exponent_mask;
        return result;
    }
    U lo=0U,hi=finite_max;
    while(hi-lo>1U){
        const U mid=lo+(hi-lo)/2U;++result.mids;
        if(cmp(decode(mid))>=0)lo=mid;else hi=mid;
    }
    result.raw=lo;result.exact=cmp(decode(lo))==0;
    if(result.exact)return result;
    const int side=cmp(midpoint(lo));
    if(side>0||(side==0&&(lo&1U)!=0U))result.raw=hi;
    return result;
}

} // namespace

OverlappingAllanResult overlapping_allan_variance(
    const std::vector<double>& observations,std::size_t m,const OverlappingAllanOptions& options){
    require_layout();
    const auto n=observations.size();
    if(m==0U||m>n/2U)throw std::invalid_argument("Overlapping Allan variance requires 1 <= m <= N/2");
    OverlappingAllanResult out{};
    out.observations=n;out.averaging_factor=m;out.window_pairs=n-2U*m+1U;
    if(n>options.maximum_observations)return out;
    if(static_cast<U>(n)>maximum_n){out.status=OverlappingAllanStatus::arithmetic_capacity;return out;}
    for(const double& x:observations)if((bits(x)&exponent_mask)==exponent_mask)
        throw std::invalid_argument("Overlapping Allan variance requires finite observations");
    SignedDifference delta;
    for(std::size_t j=0U;j<m;++j){delta.insert(bits(observations[j]),true,0U);delta.insert(bits(observations[j+m]),false,0U);}
    Numerator total{};
    for(std::size_t k=0U;k<out.window_pairs;++k){
        std::size_t lo{},hi{};const U work=square_work(delta.magnitude,lo,hi);
        if(work>options.maximum_square_word_products-out.square_word_products){
            out.status=OverlappingAllanStatus::square_work_limit;return out;
        }
        add_square(total,delta.magnitude,lo,hi);
        out.square_word_products+=work;++out.completed_window_pairs;
        if(k+1U<out.window_pairs){
            // S_(k+1)=S_k + y_k - 2*y_(k+m) + y_(k+2m).
            delta.insert(bits(observations[k]),false,0U);
            delta.insert(bits(observations[k+m]),true,1U);
            delta.insert(bits(observations[k+2U*m]),false,0U);
        }
    }
    const U um=static_cast<U>(m),count=static_cast<U>(out.window_pairs);
    const U denominator=2U*um*um*count; // <2^60 by N<=2^20.
    const Display v=round_display<false>(total,denominator),d=round_display<true>(total,denominator);
    out.variance=from_bits(v.raw);out.deviation=from_bits(d.raw);
    out.variance_exact=v.exact;out.deviation_exact=d.exact;
    out.variance_exceeds_finite_range=v.exceeds;out.deviation_exceeds_finite_range=d.exceeds;
    out.exact_zero=used(total)==0U;
    out.variance_lattice_midpoints=v.mids;out.deviation_lattice_midpoints=d.mids;
    out.variance_exact_comparisons=v.comparisons;out.deviation_exact_comparisons=d.comparisons;
    out.status=OverlappingAllanStatus::computed;return out;
}

} // namespace control_library
