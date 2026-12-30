#include <control_library/persistent_excitation.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {
using Index=Eigen::Index;
constexpr int zero_exponent=std::numeric_limits<int>::min();
struct Scaled { double fraction{}; int exponent{}; };

Scaled scaled(double x) {
    int exponent=0;
    const double fraction=std::frexp(x,&exponent);
    return {fraction,exponent};
}
Scaled magnitude(Scaled x) { x.fraction=std::abs(x.fraction);return x; }
Scaled multiply(Scaled a,Scaled b) {
    if(a.fraction==0.||b.fraction==0.)return {};
    auto product=scaled(a.fraction*b.fraction);
    product.exponent+=a.exponent+b.exponent;
    return product;
}
Scaled divide(Scaled a,Scaled b) {
    if(a.fraction==0.)return {};
    auto quotient=scaled(a.fraction/b.fraction);
    quotient.exponent+=a.exponent-b.exponent;
    return quotient;
}
bool less(Scaled a,Scaled b) {
    if(a.fraction==0.)return b.fraction!=0.;
    if(b.fraction==0.)return false;
    return a.exponent==b.exponent?a.fraction<b.fraction:a.exponent<b.exponent;
}
double represented(Scaled x) { return std::scalbn(x.fraction,x.exponent); }
double logarithm(Scaled x) {
    return x.fraction==0.?-std::numeric_limits<double>::infinity():
        std::log(x.fraction)+static_cast<double>(x.exponent)*std::log(2.);
}
bool fits_entries(Index rows,Index cols,std::size_t budget) {
    return rows>=0&&cols>=0&&(cols==0||static_cast<std::size_t>(rows)<=budget/static_cast<std::size_t>(cols));
}

// Input channel units are applied in exponent-separated form. This allows a
// mathematically defined RMS excitation diagnostic even when u/scale itself
// would be outside binary64 range. No automatic channel normalization hides
// a weak physical input; the caller explicitly chooses the channel scales.
struct Record {
    Index channels{},samples{},lag{},dimension{},usable{};
    const Matrix& raw_inputs;
    const Vector& channel_scales;
    std::vector<Scaled> values;
    std::vector<int> sample_maximum;

    Record(const Matrix& inputs,Index order,const Vector& scales)
        : channels(inputs.rows()),samples(inputs.cols()),lag(order),
          dimension(channels*order),usable(samples-order+1),
          raw_inputs(inputs),channel_scales(scales),
          values(static_cast<std::size_t>(inputs.size())),
          sample_maximum(static_cast<std::size_t>(samples),zero_exponent) {
        std::vector<Scaled> units(static_cast<std::size_t>(channels));
        for(Index c=0;c<channels;++c)units[static_cast<std::size_t>(c)]=scaled(scales.size()==0?1.:scales(c));
        for(Index t=0;t<samples;++t)for(Index c=0;c<channels;++c) {
            auto value=divide(scaled(inputs(c,t)),units[static_cast<std::size_t>(c)]);
            values[static_cast<std::size_t>(t*channels+c)]=value;
            if(value.fraction!=0.)sample_maximum[static_cast<std::size_t>(t)]=
                std::max(sample_maximum[static_cast<std::size_t>(t)],value.exponent);
        }
    }
    Scaled value(Index offset,Index column) const {
        const Index sample=offset+lag-1-column/channels;
        return values[static_cast<std::size_t>(sample*channels+column%channels)];
    }
    double raw(Index offset,Index column) const {
        return std::abs(raw_inputs(column%channels,offset+lag-1-column/channels));
    }
    double unit(Index column) const {
        return channel_scales.size()==0?1.:channel_scales(column%channels);
    }
    int exponent(Index offset,Index count) const {
        int e=zero_exponent;
        for(Index t=offset;t<offset+count+(lag-1);++t)e=std::max(e,sample_maximum[static_cast<std::size_t>(t)]);
        return e==zero_exponent?0:e;
    }
};

// Fill consecutive usable lag rows in the selected power-of-two units. A
// nonzero value lost while forming the SVD data is a numerical limitation,
// never silently interpreted as lack of excitation.
bool fill_rows(const Record& record,Matrix& matrix,Index row,Index offset,Index count,
               int exponent,bool& ordinary) {
    for(Index j=0;j<record.dimension;++j)for(Index i=0;i<count;++i) {
        const auto value=record.value(offset+i,j);
        const double normalized=std::scalbn(value.fraction,value.exponent-exponent);
        matrix(row+i,j)=normalized;
        if(value.fraction!=0.&&normalized==0.)return false;
        if(normalized!=0.&&std::abs(normalized)<0x1p-400)ordinary=false;
    }
    return true;
}

// Fast exact-support proof: if each regressor row has only one nonzero
// column, all singular values are its column norms. Retain the exponent
// range of each independent direction instead of normalizing a huge one
// and destroying a tiny but informative one.
struct SparseRow { Index column{-1}; Scaled value; };
bool disjoint_rows(const Record& record,std::vector<SparseRow>& rows) {
    for(Index i=0;i<record.usable;++i) {
        SparseRow row;
        for(Index j=0;j<record.dimension;++j) {
            const auto v=record.value(i,j);
            if(v.fraction==0.)continue;
            if(row.column>=0){std::vector<SparseRow>().swap(rows);return false;}
            row={j,magnitude(v)};
        }
        rows.push_back(row);
    }
    return true;
}

struct Spectrum {
    std::vector<Scaled> rms;
    std::vector<Scaled> column_rms; // only the separable path retains coordinate order
    bool constant_single{}; // single column, every regressor has the same magnitude
    Index weakest_column{-1}; // only the separable path has a canonical coordinate
};
// Stable scaled, compensated sum of nonnegative squares. Only the common
// scale exponent changes; individual values may have unrepresentable physical
// squares, yet their relative contribution and RMS norm remain available.
struct SquareNorm {
    int exponent{};
    double sum{},correction{};
    void add(Scaled value) {
        if(value.fraction==0.)return;
        if(sum==0.)exponent=value.exponent;
        if(value.exponent>exponent) {
            const int shift=2*(exponent-value.exponent);
            sum=std::scalbn(sum,shift);correction=std::scalbn(correction,shift);
            exponent=value.exponent;
        }
        const double term=std::scalbn(value.fraction*value.fraction,2*(value.exponent-exponent));
        const double next=sum+term;
        correction+=(sum>=term)?(sum-next)+term:(term-next)+sum;
        sum=next;
    }
    Scaled rms(Index count) const {
        // Take the mean before the single square root, avoiding an
        // independently rounded numerator and sqrt(count) denominator.
        auto result=scaled(std::sqrt((sum+correction)/static_cast<double>(count)));
        result.exponent+=exponent;return result;
    }
};
bool close_boundary(Scaled value,Scaled cutoff,double uncertainty) {
    if(value.fraction==0.||cutoff.fraction==0.)return false;
    if(std::abs(value.exponent-cutoff.exponent)>1)return false;
    const double ratio=std::scalbn(value.fraction/cutoff.fraction,value.exponent-cutoff.exponent);
    return std::abs(ratio-1.)<=uncertainty;
}
Spectrum sparse_spectrum(const std::vector<SparseRow>& rows,Index offset,Index count,Index p,
                         const PersistentExcitationOptions& options) {
    std::vector<SquareNorm> squares(static_cast<std::size_t>(p));
    Spectrum result;result.rms.resize(static_cast<std::size_t>(p));
    if(p==1) {
        // Only a one-column disjoint regressor can have a fully occupied
        // constant column. Keep its exact represented amplitude, without
        // imposing constant detection on every ordinary multichannel row.
        Scaled first;
        Index active=0;
        bool identical=true;
        for(Index i=offset;i<offset+count;++i) {
            const auto& row=rows[static_cast<std::size_t>(i)];
            if(row.column<0)continue;
            if(active==0)first=row.value;
            else identical=identical&&row.value.fraction==first.fraction&&row.value.exponent==first.exponent;
            ++active;
            squares.front().add(row.value);
        }
        result.constant_single=identical&&active==count;
        result.rms.front()=result.constant_single?first:squares.front().rms(count);
    } else {
        for(Index i=offset;i<offset+count;++i) {
            const auto& row=rows[static_cast<std::size_t>(i)];
            if(row.column<0)continue;
            squares[static_cast<std::size_t>(row.column)].add(row.value);
        }
        for(Index j=0;j<p;++j)
            result.rms[static_cast<std::size_t>(j)]=squares[static_cast<std::size_t>(j)].rms(count);
    }
    Index weakest=0,largest=0;
    for(Index j=1;j<p;++j) {
        const auto v=result.rms[static_cast<std::size_t>(j)];
        if(less(v,result.rms[static_cast<std::size_t>(weakest)]))weakest=j;
        if(less(result.rms[static_cast<std::size_t>(largest)],v))largest=j;
    }
    result.weakest_column=weakest;
    // Keep coordinate order only for the rare near-boundary checks.
    const auto cutoff=multiply(result.rms[static_cast<std::size_t>(largest)],
                               scaled(options.relative_rank_tolerance));
    const auto target=scaled(options.minimum_rms_singular_value);
    const double uncertainty=64.*std::numeric_limits<double>::epsilon()*
        (static_cast<double>(count)+static_cast<double>(p));
    if(close_boundary(result.rms[static_cast<std::size_t>(weakest)],target,uncertainty)||
       std::any_of(result.rms.begin(),result.rms.end(),[&](Scaled v) {
           return close_boundary(v,cutoff,uncertainty);
       }))result.column_rms=result.rms;
    std::sort(result.rms.begin(),result.rms.end(),[](Scaled a,Scaled b){return less(b,a);});
    return result;
}

Spectrum spectrum_from(const Vector& singular,Index p,Index count,int exponent) {
    Spectrum result;result.rms.resize(static_cast<std::size_t>(p));
    const auto divisor=scaled(std::sqrt(static_cast<double>(count)));
    for(Index j=0;j<singular.size();++j) {
        auto value=scaled(singular(j));value.exponent+=exponent;
        result.rms[static_cast<std::size_t>(j)]=divide(value,divisor);
    }
    return result;
}

double effective_rank_tolerance(Index count,Index p,bool disjoint,
                                const PersistentExcitationOptions& options) {
    // Dense orthogonal factorizations cannot resolve arbitrary near-zero modes
    // simply because the requested relative threshold is zero. Keep a standard
    // dimension-dependent arithmetic floor; exact disjoint-support column
    // norms do not suffer this subspace cancellation and need no added floor.
    const double floor=disjoint?0.:4.*std::numeric_limits<double>::epsilon()*
                                 static_cast<double>(std::max(count,p));
    return std::max(options.relative_rank_tolerance,floor);
}
PersistentExcitationWindow summarize(const Spectrum& spectrum,Index first,Index count,
                                     const PersistentExcitationOptions& options) {
    PersistentExcitationWindow result;result.first_sample=first;
    const auto largest=spectrum.rms.front(),smallest=spectrum.rms.back();
    result.effective_relative_rank_tolerance=effective_rank_tolerance(count,
        static_cast<Index>(spectrum.rms.size()),spectrum.weakest_column>=0,options);
    const auto cutoff=multiply(largest,scaled(result.effective_relative_rank_tolerance));
    for(const auto value:spectrum.rms)if(less(cutoff,value))++result.rank;
    result.largest_rms_singular_value=represented(largest);
    result.smallest_rms_singular_value=represented(smallest);
    result.log_largest_rms_singular_value=logarithm(largest);
    result.log_smallest_rms_singular_value=logarithm(smallest);
    result.relative_smallest=largest.fraction==0.?0.:represented(divide(smallest,largest));
    result.meets_target=result.rank==static_cast<Index>(spectrum.rms.size())&&
        !less(smallest,scaled(options.minimum_rms_singular_value));
    return result;
}

// For an independent lag column, the RMS decisions can be checked as squared
// energy inequalities on the original samples and caller's channel units.
// Use exact FMA products of normalized mantissas and reversible common
// power-of-two units. No rounded square root, division, or tolerance snapping.
struct ExactProduct {
    std::array<double,4> part{};
    int size{},exponent{};
};
ExactProduct product_parts(double a,double b,double c=1.) {
    if(a==0.||b==0.||c==0.)return {};
    const auto aa=scaled(a),bb=scaled(b),cc=scaled(c);
    if(b==1.&&c==1.)return {{{aa.fraction,0.,0.,0.}},1,aa.exponent};
    const double hi=aa.fraction*bb.fraction;
    const double lo=std::fma(aa.fraction,bb.fraction,-hi);
    if(c==1.)return {{{hi,lo,0.,0.}},2,aa.exponent+bb.exponent};
    const double h=hi*cc.fraction,l=lo*cc.fraction;
    return {{{h,std::fma(hi,cc.fraction,-h),l,std::fma(lo,cc.fraction,-l)}},
             4,aa.exponent+bb.exponent+cc.exponent};
}
using EnergySum=detail::QuadraticCostAccumulator;
bool add_exact_square(EnergySum& sum,ExactProduct product,int common,double weight) {
    for(int i=0;i<product.size;++i) {
        const double v=product.part[static_cast<std::size_t>(i)];
        const double normalized=std::scalbn(v,product.exponent-common);
        if(!std::isfinite(normalized)||std::scalbn(normalized,common-product.exponent)!=v)return false;
        product.part[static_cast<std::size_t>(i)]=normalized;
    }
    for(int i=0;i<product.size;++i)for(int j=0;j<product.size;++j) {
        const double a=product.part[static_cast<std::size_t>(i)],b=product.part[static_cast<std::size_t>(j)];
        if(a!=0.&&b!=0.)sum.add(EnergySum::split(a),EnergySum::split(b),weight,false);
    }
    return true;
}
struct RawPopulation {
    double first{},maximum{};
    Index count{};
    bool identical{true};
    void add(double raw) {
        if(count==0)first=raw;
        else identical=identical&&first==raw;
        maximum=std::max(maximum,raw);++count;
    }
};
bool add_population(EnergySum& sum,const Record& record,const std::vector<SparseRow>& rows,
    Index offset,Index count,Index column,const RawPopulation& population,
    double b,double c,int common,double sign) {
    if(population.count==0)return true;
    if(population.identical) {
        if(static_cast<std::uintmax_t>(population.count)>(std::uintmax_t{1}<<53))return false;
        return add_exact_square(sum,product_parts(population.first,b,c),common,
                                sign*static_cast<double>(population.count));
    }
    for(Index i=offset;i<offset+count;++i)
        if(rows[static_cast<std::size_t>(i)].column==column&&
           !add_exact_square(sum,product_parts(record.raw(i,column),b,c),common,sign))return false;
    return true;
}

// left energy compared with either an absolute RMS threshold (right<0), or
// a scaled second column. Cross-multiplying the original channel units
// avoids relying on the rounded u/scale mantissas for a strict decision.
std::optional<int> exact_energy_compare(const Record& record,const std::vector<SparseRow>& rows,
    Index offset,Index count,const std::vector<RawPopulation>& populations,
    Index left,Index right,double threshold) {
    const auto& a=populations[static_cast<std::size_t>(left)];
    RawPopulation b;
    if(right<0) {
        b.first=b.maximum=threshold;b.count=count;
    } else {
        b=populations[static_cast<std::size_t>(right)];
        if(left==right)return a.count==0?0:1; // 0 <= relative threshold < 1
    }
    const double scale_left=right<0?1.:record.unit(right);
    const double scale_right=record.unit(left);
    const double tolerance=right<0?1.:threshold;
    const auto largest_a=product_parts(a.maximum,scale_left);
    const auto largest_b=product_parts(b.maximum,scale_right,tolerance);
    const int common=std::max(largest_a.size==0?zero_exponent:largest_a.exponent,
                              largest_b.size==0?zero_exponent:largest_b.exponent);
    if(common==zero_exponent)return 0;
    EnergySum sum;
    if(!add_population(sum,record,rows,offset,count,left,a,scale_left,1.,common,1.)||
       !add_population(sum,record,rows,offset,count,right,b,scale_right,tolerance,common,-1.))
        return std::nullopt;
    const double sign=sum.finish_scaled().fraction;
    return sign<0.?-1:(sign>0.?1:0);
}
bool refine_sparse_decisions(const Record& record,const std::vector<SparseRow>& rows,
    Index offset,Index count,const Spectrum& spectrum,const PersistentExcitationOptions& options,
    PersistentExcitationWindow& result) {
    const Index p=record.dimension;
    const auto largest=spectrum.rms.front();
    const auto cutoff=multiply(largest,scaled(result.effective_relative_rank_tolerance));
    const auto absolute=scaled(options.minimum_rms_singular_value);
    const double uncertainty=64.*std::numeric_limits<double>::epsilon()*
        (static_cast<double>(count)+static_cast<double>(p));
    // All values of a fully occupied unscaled constant column are exactly its
    // stored magnitude, so comparison needs no repeated energy calculation.
    if(spectrum.constant_single&&record.unit(0)==1.) {
        result.rank=1; // nonzero column, relative cutoff is strictly below one
        result.meets_target=!less(largest,absolute);
        return true;
    }
    if(spectrum.column_rms.empty())return true;
    // One original-unit population scan per exceptional window, even if
    // several columns or ties require exact energy comparisons.
    std::vector<RawPopulation> populations;
    const auto compare=[&](Index left,Index right,double threshold) {
        if(populations.empty()) {
            populations.resize(static_cast<std::size_t>(p));
            for(Index i=offset;i<offset+count;++i) {
                const Index column=rows[static_cast<std::size_t>(i)].column;
                if(column>=0)populations[static_cast<std::size_t>(column)].add(record.raw(i,column));
            }
        }
        return exact_energy_compare(record,rows,offset,count,populations,left,right,threshold);
    };
    // The usual numerical decisions remain unchanged away from a boundary.
    // In a tie for the largest direction, compare against every plausible
    // maximum so a rounded ordering cannot make a strict rank inclusive.
    if(close_boundary(spectrum.rms.back(),cutoff,uncertainty)||
       (result.rank==0&&close_boundary(largest,cutoff,uncertainty))||
       (result.rank>0&&result.rank<p&&
        (close_boundary(spectrum.rms[static_cast<std::size_t>(result.rank-1)],cutoff,uncertainty)||
         close_boundary(spectrum.rms[static_cast<std::size_t>(result.rank)],cutoff,uncertainty)))) {
        Index rank=0;
        for(Index j=0;j<p;++j) {
            const auto v=spectrum.column_rms[static_cast<std::size_t>(j)];
            bool above=less(cutoff,v);
            if(close_boundary(v,cutoff,uncertainty)) {
                above=true;
                for(Index k=0;k<p&&above;++k) {
                    const auto candidate=spectrum.column_rms[static_cast<std::size_t>(k)];
                    if(!close_boundary(candidate,largest,uncertainty))continue;
                    const auto exact=compare(j,k,result.effective_relative_rank_tolerance);
                    if(!exact)return false;
                    above=*exact>0;
                }
            }
            if(above)++rank;
        }
        result.rank=rank;
    }
    result.meets_target=result.rank==p&&!less(spectrum.rms.back(),absolute);
    if(result.rank==p&&close_boundary(spectrum.rms.back(),absolute,uncertainty)) {
        result.meets_target=true;
        for(Index j=0;j<p&&result.meets_target;++j) {
            const auto v=spectrum.column_rms[static_cast<std::size_t>(j)];
            if(!close_boundary(v,absolute,uncertainty)) {
                result.meets_target=!less(v,absolute);
                continue;
            }
            const auto exact=compare(j,-1,options.minimum_rms_singular_value);
            if(!exact)return false;
            result.meets_target=*exact>=0;
        }
    }
    return true;
}

bool evaluate_direct(const Record& record,Index offset,Index count,int exponent,
                     const PersistentExcitationOptions& options,Spectrum& spectrum) {
    Matrix data(count,record.dimension);bool ordinary=true;
    if(!fill_rows(record,data,0,offset,count,exponent,ordinary))return false;
    // Extremely small scaled entries can be lost when a tall QR preconditioner
    // squares their norms. For a zero/exceptionally tiny rank cutoff do not
    // claim a numerical rank that cannot be resolved by this dense path.
    if(!ordinary&&options.relative_rank_tolerance<0x1p-350)return false;
    Eigen::JacobiSVD<Matrix> svd(data,0);
    if(svd.info()!=Eigen::Success||!svd.singularValues().allFinite())return false;
    spectrum=spectrum_from(svd.singularValues(),record.dimension,count,exponent);
    return true;
}

struct Block { Matrix r;int exponent{};bool valid{}; };
struct BlockCache { Index size{};std::vector<Block> blocks;Index valid{}; };
BlockCache prepare_cache(const Record& record,Index count,Index windows,
                         const PersistentExcitationOptions& options) {
    BlockCache cache;
    const Index p=record.dimension;
    if(!options.reuse_block_qr||windows<2||count/p<8||options.window_stride>=count)return cache;
    const Index optimum=static_cast<Index>(std::ceil(std::sqrt(static_cast<double>(count)*static_cast<double>(p)/2.)));
    cache.size=std::min(count/2,std::max(2*p,optimum));
    const Index blocks=record.usable/cache.size;
    if(blocks<2||!fits_entries(p,p,options.maximum_workspace_entries)||
       static_cast<std::size_t>(blocks)>options.maximum_workspace_entries/(
           static_cast<std::size_t>(p)*static_cast<std::size_t>(p)))return {};
    cache.blocks.resize(static_cast<std::size_t>(blocks));
    Matrix work(cache.size,p);
    for(Index id=0;id<blocks;++id) {
        auto& block=cache.blocks[static_cast<std::size_t>(id)];
        const Index offset=id*cache.size;
        block.exponent=record.exponent(offset,cache.size);
        bool ordinary=true;
        if(!fill_rows(record,work,0,offset,cache.size,block.exponent,ordinary)||!ordinary)continue;
        Eigen::HouseholderQR<Matrix> factor(work);
        block.r=factor.matrixQR().topLeftCorner(p,p).triangularView<Eigen::Upper>();
        block.valid=block.r.allFinite();
        if(block.valid)++cache.valid;else block.r.resize(0,0);
    }
    return cache;
}

// Block QR is orthogonal: stacking the triangular factors of whole blocks
// with uncovered boundary rows preserves the window singular spectrum.
// A direct-factorization fallback is required near rank/absolute decisions
// or whenever the cached data range is unresolved.
enum class CompressedResult { not_used,accepted,fallback };
CompressedResult evaluate_compressed(const Record& record,const BlockCache& cache,
    Index offset,Index count,int exponent,const PersistentExcitationOptions& options,Spectrum& spectrum) {
    if(cache.blocks.empty())return CompressedResult::not_used;
    const Index p=record.dimension,B=cache.size;
    const Index first=offset/B+(offset%B!=0),last=(offset+count)/B;
    if(first>=last||last>static_cast<Index>(cache.blocks.size()))return CompressedResult::not_used;
    const Index prefix=first*B-offset,suffix=offset+count-last*B;
    const Index rows=prefix+suffix+(last-first)*p;
    if(rows>=count)return CompressedResult::not_used;
    Matrix data(rows,p);bool ordinary=true;
    if(!fill_rows(record,data,0,offset,prefix,exponent,ordinary)||!ordinary)return CompressedResult::fallback;
    Index cursor=prefix;
    for(Index id=first;id<last;++id) {
        const auto& block=cache.blocks[static_cast<std::size_t>(id)];
        if(!block.valid)return CompressedResult::fallback;
        for(Index j=0;j<p;++j)for(Index i=0;i<p;++i) {
            const double v=block.r(i,j);
            const double normalized=std::scalbn(v,block.exponent-exponent);
            if(!std::isfinite(normalized)||(v!=0.&&std::scalbn(normalized,exponent-block.exponent)!=v)||
                (normalized!=0.&&std::abs(normalized)<0x1p-400))return CompressedResult::fallback;
            data(cursor+i,j)=normalized;
        }
        cursor+=p;
    }
    if(!fill_rows(record,data,cursor,last*B,suffix,exponent,ordinary)||!ordinary)return CompressedResult::fallback;
    Eigen::JacobiSVD<Matrix> svd(data,0);
    if(svd.info()!=Eigen::Success||!svd.singularValues().allFinite())return CompressedResult::fallback;
    const Vector& singular=svd.singularValues();
    const double largest=singular(0),smallest=singular(singular.size()-1);
    const double uncertainty=64.*std::numeric_limits<double>::epsilon()*
                             (static_cast<double>(count)+static_cast<double>(p));
    if(largest==0.||smallest/largest<=std::max(1e-8,uncertainty))return CompressedResult::fallback;
    const double rank_cutoff=effective_rank_tolerance(count,p,false,options);
    for(Index j=0;j<singular.size();++j)
        if(std::abs(singular(j)/largest-rank_cutoff)<=uncertainty)return CompressedResult::fallback;
    auto threshold=multiply(scaled(options.minimum_rms_singular_value),scaled(std::sqrt(static_cast<double>(count))));
    threshold.exponent-=exponent;
    const double absolute=represented(threshold);
    if(std::isfinite(absolute)&&std::abs(smallest-absolute)<=uncertainty*largest)return CompressedResult::fallback;
    spectrum=spectrum_from(singular,p,count,exponent);
    return CompressedResult::accepted;
}

// Compute one direct weakest direction. A wide regressor has a structural
// null space; a thin Householder factor of its transpose provides a null
// direction without allocating a p-by-p full right-singular basis.
bool weakest_direction(const Record& record,Index offset,Index count,const Spectrum& spectrum,
                       Vector& direction) {
    Matrix data(count,record.dimension);bool ordinary=true;
    const int exponent=record.exponent(offset,count);
    if(!fill_rows(record,data,0,offset,count,exponent,ordinary))return false;
    const Index p=record.dimension;
    if(data.isZero(0.)){direction=Vector::Unit(p,0);return true;}
    if(count<p) {
        Eigen::HouseholderQR<Matrix> factor(data.transpose());
        direction=factor.householderQ()*Vector::Unit(p,count);
    } else {
        Eigen::JacobiSVD<Matrix> svd(data,Eigen::ComputeFullV);
        if(svd.info()!=Eigen::Success||!svd.matrixV().allFinite())return false;
        direction=svd.matrixV().col(p-1);
    }
    const double norm=direction.stableNorm();
    if(!direction.allFinite()||!(norm>0.)||!std::isfinite(norm))return false;
    direction/=norm;
    if(!direction.allFinite())return false;
    // Independently check the direction against the reported spectrum in the
    // same normalized window units, without squaring a weak singular value.
    const auto divisor=scaled(std::sqrt(static_cast<double>(count)));
    auto min=multiply(spectrum.rms.back(),divisor),max=multiply(spectrum.rms.front(),divisor);
    min.exponent-=exponent;max.exponent-=exponent;
    const double observed=(data*direction).stableNorm();
    const double reference=represented(min),largest=represented(max);
    const double tolerance=512.*std::numeric_limits<double>::epsilon()*
                           (static_cast<double>(count)+static_cast<double>(p))*largest;
    return std::isfinite(observed)&&std::abs(observed-reference)<=tolerance;
}
} // namespace

PersistentExcitationResult analyze_persistent_excitation(
    const Matrix& inputs,const PersistentExcitationOptions& options) {
    const Index m=inputs.rows(),N=inputs.cols(),order=options.lag_order;
    if(m<1||N<1||order<1||order>N||!inputs.allFinite()||options.window_samples<0||
       options.window_stride<1||options.maximum_workspace_entries==0||
       (options.channel_scales.size()!=0&&options.channel_scales.size()!=m)||
       !options.channel_scales.allFinite()||(options.channel_scales.array()<=0.).any()||
       !std::isfinite(options.relative_rank_tolerance)||options.relative_rank_tolerance<0.||
       options.relative_rank_tolerance>=1.||!std::isfinite(options.minimum_rms_singular_value)||
       options.minimum_rms_singular_value<0.)throw std::invalid_argument("Invalid persistent-excitation record or options");
    if(m>std::numeric_limits<Index>::max()/order)throw std::length_error("Lag dimension is outside index range");
    const Index p=m*order,usable=N-order+1;
    const Index count=options.window_samples==0?usable:options.window_samples;
    if(count<1||count>usable)throw std::invalid_argument("Window must fit in the usable lag record");
    if(!fits_entries(count,p,options.maximum_workspace_entries)||
       count>std::numeric_limits<Index>::max()/p)throw std::length_error("Persistent-excitation window exceeds workspace budget");
    const Index windows=1+(usable-count)/options.window_stride;
    PersistentExcitationResult result;result.regressor_dimension=p;
    result.windows.reserve(static_cast<std::size_t>(windows));
    const Record record(inputs,order,options.channel_scales);
    std::vector<SparseRow> sparse;
    const bool disjoint=disjoint_rows(record,sparse);
    const BlockCache cache=disjoint?BlockCache{}:prepare_cache(record,count,windows,options);
    result.cached_blocks=cache.valid;
    Spectrum weakest;
    Index weakest_offset=0;bool all=true;
    for(Index w=0;w<windows;++w) {
        const Index offset=w*options.window_stride;
        Spectrum spectrum;
        if(disjoint) {
            spectrum=sparse_spectrum(sparse,offset,count,p,options);++result.disjoint_windows;
        } else {
            const int exponent=record.exponent(offset,count);
            const auto method=evaluate_compressed(record,cache,offset,count,exponent,options,spectrum);
            if(method==CompressedResult::accepted)++result.compressed_svd_windows;
            else {
                if(method==CompressedResult::fallback)++result.fallback_windows;
                ++result.direct_svd_windows;
                if(!evaluate_direct(record,offset,count,exponent,options,spectrum)) {
                    result.message="Window lag spectrum is outside the resolved numerical range";return result;
                }
            }
        }
        auto summary=summarize(spectrum,offset+order-1,count,options);
        if(disjoint&&!refine_sparse_decisions(record,sparse,offset,count,spectrum,options,summary)) {
            result.message="Independent lag-column threshold comparison is numerically unresolved";return result;
        }
        all=all&&summary.meets_target;
        result.windows.push_back(summary);
        if(result.weakest_window<0||less(spectrum.rms.back(),weakest.rms.back())) {
            result.weakest_window=w;weakest_offset=offset;weakest=std::move(spectrum);
        }
    }
    if(disjoint)result.weakest_direction=Vector::Unit(p,weakest.weakest_column);
    else if(!weakest_direction(record,weakest_offset,count,weakest,result.weakest_direction)) {
        result.message="Weakest direction is numerically unresolved";return result;
    }
    result.weakest_window_spectrum.resize(p);result.weakest_window_log_spectrum.resize(p);
    for(Index j=0;j<p;++j) {
        const auto value=weakest.rms[static_cast<std::size_t>(j)];
        result.weakest_window_spectrum(j)=represented(value);
        result.weakest_window_log_spectrum(j)=logarithm(value);
    }
    result.all_windows_meet_target=all;result.status=NumericalStatus::success;
    return result;
}

} // namespace control_library
