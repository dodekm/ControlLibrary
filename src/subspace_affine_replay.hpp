#pragma once

#include "quadratic_cost_accumulator.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace control_library::detail {
namespace subspace_replay {

using Word=std::uint32_t;
using Wide=std::uint64_t;
using Sum=QuadraticCostAccumulator;
constexpr std::size_t capacity=16;
constexpr std::size_t word_count=8;
constexpr int word_bits=32;
constexpr int precision=std::numeric_limits<double>::digits;
constexpr int subnormal_exponent=std::numeric_limits<double>::min_exponent-precision;
static_assert(precision==53&&std::numeric_limits<Word>::digits==word_bits&&
              std::numeric_limits<Wide>::digits==2*word_bits,"Compact replay requires binary64 and 32/64-bit words");
using Words=std::array<Word,word_count>;
using Product=std::array<Word,4>;
struct RawPair { double a,b; };
struct CachedPair {
    // Each field is the original exact Sum::split result. No rounded
    // products, reordered terms, or partial compact magnitude are cached.
    std::array<Word,2> a,b;
    int ea,eb;
    bool na,nb;
};

inline Product multiply(const std::array<Word,2>& a,const std::array<Word,2>& b) {
    Product result{};
    for(std::size_t j=0;j<b.size();++j){
        Wide carry=0;
        for(std::size_t i=0;i<a.size();++i){
            // (2^32-1)^2 + 2(2^32-1) = 2^64-1, even at maximal limbs.
            const Wide total=static_cast<Wide>(a[i])*b[j]+result[i+j]+carry;
            result[i+j]=static_cast<Word>(total);
            carry=total>>word_bits;
        }
        result[a.size()+j]=static_cast<Word>(carry);
    }
    return result;
}

inline bool insert(Words& words,const Product& digits,int offset) {
    if(offset<0)return false;
    std::size_t i=static_cast<std::size_t>(offset/word_bits);
    const int shift=offset%word_bits;
    Wide carry=0;
    for(Word digit:digits){
        if(i>=words.size()){
            // A zero high product limb may lie outside the compact array.
            // No out-of-range access, and any nonzero excess is a fallback.
            if(digit!=0||carry!=0)return false;
            ++i;continue;
        }
        const Wide total=(static_cast<Wide>(digit)<<shift)+words[i]+carry;
        words[i++]=static_cast<Word>(total);
        carry=total>>word_bits;
    }
    while(carry!=0){
        if(i>=words.size())return false;
        const Wide total=static_cast<Wide>(words[i])+carry;
        words[i++]=static_cast<Word>(total);
        carry=total>>word_bits;
    }
    return true;
}

inline bool bit(const Words& words,int position) {
    return ((words[static_cast<std::size_t>(position/word_bits)]>>(position%word_bits))&Word{1})!=0;
}

inline bool any_below(const Words& words,int position) {
    const auto w=static_cast<std::size_t>(position/word_bits);
    for(std::size_t i=0;i<w;++i)if(words[i]!=0)return true;
    const Word mask=(Word{1}<<(position%word_bits))-1;
    return (words[w]&mask)!=0;
}

// The exact factor cache is complete and its count/span/carry admission
// has already passed. This function never publishes a partial magnitude.
inline bool compact(const std::array<CachedPair,capacity>& terms,std::size_t count,
                    int base,double& result,bool& nonzero) {
    Words positive{},negative{};
    for(std::size_t i=0;i<count;++i){
        const auto& t=terms[i];
        if(!insert(t.na!=t.nb?negative:positive,multiply(t.a,t.b),t.ea+t.eb-base))return false;
    }
    std::size_t top=word_count;
    while(top!=0&&positive[top-1]==negative[top-1])--top;
    if(top==0){result=0.;nonzero=false;return true;}
    const bool minus=negative[top-1]>positive[top-1];
    Words& mag=minus?negative:positive;
    const Words& small=minus?positive:negative;
    Wide borrow=0;
    // Subtract all limbs, not just through top: common high bits must be
    // cleared before the wordwise extraction below.
    for(std::size_t i=0;i<word_count;++i){
        const Wide a=mag[i],b=static_cast<Wide>(small[i])+borrow;
        mag[i]=static_cast<Word>(a-b);
        borrow=a<b;
    }
    if(borrow!=0)return false;
    while(top!=0&&mag[top-1]==0)--top;
    if(top==0)return false; // defensive: the compared magnitudes differed
    const int highest=static_cast<int>(top-1)*word_bits+
                      std::ilogb(static_cast<double>(mag[top-1]));
    // The local base may be above the global accumulator base. All omitted
    // bits below it are exact zeros, hence the clamp to zero is lossless.
    const int lowest=std::max({0,highest-precision+1,subnormal_exponent-base});
    Wide retained=0;
    if(lowest<=highest){
        const auto w=static_cast<std::size_t>(lowest/word_bits);
        const int shift=lowest%word_bits;
        // At most 53 bits of the fully subtracted magnitude are retained.
        // Extract them across at most three words, with no shift by 64.
        retained=static_cast<Wide>(mag[w])>>shift;
        if(w+1<word_count)retained|=static_cast<Wide>(mag[w+1])<<(word_bits-shift);
        if(shift!=0&&w+2<word_count)retained|=static_cast<Wide>(mag[w+2])<<(2*word_bits-shift);
    }
    const int guard=lowest-1;
    if(guard>=0&&guard<=highest&&bit(mag,guard)&&((retained&Wide{1})!=0||any_below(mag,guard)))++retained;
    // Same exact integer-to-binary64 conversion, RNE guard/sticky rule,
    // positive-magnitude materialization, and sign application as Sum.
    // In particular preserve the legacy scalbn overflow under directed modes.
    const double rounded=std::scalbn(static_cast<double>(retained),base+lowest);
    result=minus?-rounded:rounded;
    nonzero=true;
    return true;
}

inline void finish_full(Sum& sum,double& result,bool& nonzero) {
    auto exact=sum;
    const auto s=exact.finish_scaled();
    result=sum.finish();
    nonzero=s.fraction!=0.;
}

// A count-complete wide span or defensive compact carry failure still
// replays every original exact factor pair into the unchanged full sum,
// in original order. No partial compact arithmetic enters this route.
inline bool full_cached(const std::array<CachedPair,capacity>& terms,std::size_t count,
                        double& result,bool& nonzero) {
    Sum sum;
    for(std::size_t i=0;i<count;++i){
        const auto& t=terms[i];
        sum.add(Sum::Factor{t.a,t.ea,t.na},Sum::Factor{t.b,t.eb,t.nb},1.,false);
    }
    finish_full(sum,result,nonzero);
    return true;
}

template<class Visit>
bool full(const Visit& visit,double& result,bool& nonzero) {
    Sum sum;
    if(!visit([&](double a,double b){
        if(a==0.||b==0.)return true;
        if(!std::isfinite(a)||!std::isfinite(b))return false;
        sum.add(Sum::split(a),Sum::split(b),1.,false);
        return true;
    }))return false;
    finish_full(sum,result,nonzero);
    return true;
}

// A finite Visit is repeatable and calls the visitor for each original
// represented pair in order, stopping immediately when it returns false.
// Internal diagnostic only: used_compact is not a public counter/API field.
template<class Visit>
bool reduce(const Visit& visit,double& result,bool& nonzero,bool* used_compact=nullptr) {
    // Count before splitting/multiplying. Dense wide rows return immediately
    // to the original visitor without wasted factor/product work; sparse
    // long rows can still qualify based on their actual nonzero pair count.
    std::array<RawPair,capacity> pairs;
    std::size_t count=0;
    if(!visit([&](double a,double b){
        if(a==0.||b==0.)return true;
        if(!std::isfinite(a)||!std::isfinite(b)||count==pairs.size())return false;
        pairs[count++]={a,b};return true;
    })){
        if(used_compact)*used_compact=false;
        return full(visit,result,nonzero);
    }
    if(count==0){
        result=0.;nonzero=false;
        if(used_compact)*used_compact=true;
        return true;
    }
    std::array<CachedPair,capacity> factors;
    int base=std::numeric_limits<int>::max(),high=std::numeric_limits<int>::min();
    for(std::size_t i=0;i<count;++i){
        const auto x=Sum::split(pairs[i].a),y=Sum::split(pairs[i].b);
        factors[i]={x.digits,y.digits,x.exponent,y.exponent,x.negative,y.negative};
        const int e=x.exponent+y.exponent;base=std::min(base,e);high=std::max(high,e);
    }
    // Products have strictly fewer than 2^106 integer units. Each signed
    // subtotal is <2^(spread+106+ceil(log2(count))), so signed magnitude
    // storage is exact, with an explicit insert/carry check as well.
    int count_bits=0;
    for(auto n=count-1;n!=0;n>>=1)++count_bits;
    if(high-base+2*precision+count_bits<=static_cast<int>(word_count)*word_bits&&
       compact(factors,count,base,result,nonzero)){
        if(used_compact)*used_compact=true;
        return true;
    }
    if(used_compact)*used_compact=false;
    return full_cached(factors,count,result,nonzero);
}

} // namespace subspace_replay
} // namespace control_library::detail
