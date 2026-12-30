#include <control_library/orthogonal_matching_pursuit.hpp>
#include "quadratic_cost_accumulator.hpp"
#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {
using Index=Eigen::Index;
using Sum=detail::QuadraticCostAccumulator;
using Scaled=Sum::Scaled;
constexpr double eps=std::numeric_limits<double>::epsilon();
constexpr double inf=std::numeric_limits<double>::infinity();
constexpr double tiny=std::numeric_limits<double>::denorm_min();
Scaled split(double x){int e=0;const double f=std::frexp(x,&e);return {f,e};}
Scaled shift(Scaled a,int e){if(a.fraction!=0.)a.exponent+=e;return a;}
Scaled positive(Scaled a){return {std::abs(a.fraction),a.exponent};}
Scaled mul(Scaled a,Scaled b){return shift(split(a.fraction*b.fraction),a.exponent+b.exponent);}
Scaled div(Scaled a,Scaled b){return shift(split(a.fraction/b.fraction),a.exponent-b.exponent);}
double val(Scaled a){return std::scalbn(a.fraction,a.exponent);}
int compare(Scaled a,Scaled b){
    if(a.fraction==0.)return b.fraction==0.?0:-1;
    if(b.fraction==0.)return 1;
    if(a.exponent!=b.exponent)return a.exponent<b.exponent?-1:1;
    const double x=std::abs(a.fraction),y=std::abs(b.fraction);return (x>y)-(x<y);
}
Scaled root(Scaled a){
    if(a.fraction==0.)return {};
    if(a.exponent%2!=0){a.fraction*=2.;--a.exponent;}
    return shift(split(std::sqrt(a.fraction)),a.exponent/2);
}
OrthogonalMatchingPursuitMagnitude mag(Scaled a){a=positive(a);return{val(a),a.fraction,a.exponent};}
void raw(Sum& s,double a,double b,double sign=1.){
    if(a!=0.&&b!=0.)s.add(Sum::split(a),Sum::split(b),sign,false);
}
constexpr int digits=std::numeric_limits<double>::digits;
constexpr int base=3*(std::numeric_limits<double>::min_exponent-digits+1-digits)-1;
constexpr int limit=3*std::numeric_limits<double>::max_exponent+3*std::numeric_limits<std::size_t>::digits+2;
constexpr int low=base+3*digits+1,high=limit-std::numeric_limits<std::size_t>::digits-16;
// Conservative range guard for rebased significands. No writes beyond
// the private fixed-word accumulator if a solve has an excessive exponent.
bool raw_scaled(Sum& s,Scaled a,Scaled b,double sign=1.){
    if(a.fraction==0.||b.fraction==0.)return true;
    const int e=a.exponent+b.exponent;if(e<low||e>high)return false;
    auto fa=Sum::split(a.fraction),fb=Sum::split(b.fraction);fa.exponent+=a.exponent;fb.exponent+=b.exponent;
    s.add(fa,fb,sign,false);return true;
}
std::optional<Scaled> add(Scaled a,Scaled b){
    if(a.fraction==0.)return b;
    if(b.fraction==0.)return a;
    // At a gap greater than the precision plus two bits, the small
    // operand cannot change the nearest rounded large fraction.
    if(a.exponent-b.exponent>digits+2)return a;
    if(b.exponent-a.exponent>digits+2)return b;
    const int e=std::max(a.exponent,b.exponent);
    Sum s;if(!raw_scaled(s,shift(a,-e),split(1.))||!raw_scaled(s,shift(b,-e),split(1.)))return std::nullopt;
    return shift(s.finish_scaled(),e);
}
struct Positive {
    double sum{},compensation{};int exponent{};
    void add(Scaled a){
        if(a.fraction==0.)return;
        if(sum==0.)exponent=a.exponent;
        if(a.exponent>exponent){
            sum=std::scalbn(sum,exponent-a.exponent);
            compensation=std::scalbn(compensation,exponent-a.exponent);exponent=a.exponent;}
        const double x=std::scalbn(a.fraction,a.exponent-exponent),t=sum+x;
        compensation+=(sum>=x)?(sum-t)+x:(x-t)+sum;sum=t;
    }
    void square(Scaled a){add(mul(a,a));}
    Scaled total()const{return shift(split(sum+compensation),exponent);}
};
bool take_entries(std::size_t& left,Index rows,Index cols){
    if(rows<0||cols<0)return false;
    if(cols!=0&&static_cast<std::size_t>(rows)>left/static_cast<std::size_t>(cols))return false;
    left-=static_cast<std::size_t>(rows)*static_cast<std::size_t>(cols);return true;
}
struct Column {
    Scaled norm;
    bool lost{};
};
struct Residual {
    std::vector<Scaled> exact,forward; // rounded normalized signed row sums
    Vector scaled,physical,error_scaled,forward_physical;
    int exponent{};
    Scaled norm;
    double relative_norm_error{};
    bool has_screened_rows{},ordinary_forward{};
};
struct Work {
    const Matrix& a;const Vector& b;const OrthogonalMatchingPursuitOptions& o;
    OrthogonalMatchingPursuitResult result;
    Matrix unit,q,r;
    std::vector<Column> columns;
    std::vector<unsigned char> excluded;
    double guard;
    bool ordinary_data;
};
template<class Derived> bool ordinary_range(const Eigen::MatrixBase<Derived>& x){
    // Triple products, positive sums and ordinary residual arithmetic
    // are safely away from exponent limits on this screened range.
    constexpr double lo=0x1p-200,hi=0x1p200;
    return((x.array()==0.)||((x.array().abs()>=lo)&&(x.array().abs()<=hi))).all();
}

std::optional<Residual> residual(Work& w,const std::vector<Index>& support,const Vector& coefficients,
    bool exact_rows=false){
    Residual out;
    const Index m=w.a.rows();out.exact.resize(static_cast<std::size_t>(m));out.physical.resize(m);out.scaled.resize(m);
    out.error_scaled=Vector::Zero(m);
    out.ordinary_forward=w.ordinary_data&&ordinary_range(coefficients);
    const bool screen=out.ordinary_forward&&!w.o.force_exact_residuals&&!exact_rows;
    Vector ordinary;
    const double allowance=16.*eps*(static_cast<double>(coefficients.size())+4.);
    if(out.ordinary_forward){
        out.forward_physical=w.b.cwiseAbs();
        if(screen)ordinary=w.b;
        for(Index k=0;k<coefficients.size();++k){
            const auto j=support[static_cast<std::size_t>(k)];const double x=coefficients(k);
            out.forward_physical.noalias()+=w.a.col(j).cwiseAbs()*std::abs(x);
            if(screen)ordinary.noalias()-=w.a.col(j)*x;
        }
    }else out.forward.resize(static_cast<std::size_t>(m));
    int peak=std::numeric_limits<int>::min();Positive energy;
    for(Index i=0;i<m;++i){
        Scaled v;
        const double bi=w.b(i);
        // All ordinary nonzero factors have bounded exponents. A
        // forward absolute-sum allowance encloses accumulation error.
        // Small/cancelled rows get exact original products immediately.
        const bool screened=screen&&
            ((out.forward_physical(i)==0.&&ordinary(i)==0.)||
             std::abs(ordinary(i))>std::max(1e-4,16.*allowance)*out.forward_physical(i));
        if(screened){
            v=split(ordinary(i));out.physical(i)=ordinary(i);
            const double error=allowance*out.forward_physical(i);
            out.error_scaled(i)=error;
            if(v.fraction!=0.)out.relative_norm_error=std::max(out.relative_norm_error,error/std::abs(ordinary(i)));
            out.has_screened_rows=true;++w.result.screened_residual_rows;
        }else{
            Sum signed_row;Positive forward;raw(signed_row,bi,1.);
            if(!out.ordinary_forward)forward.add(split(std::abs(bi)));
            for(Index k=0;k<coefficients.size();++k){
                const double a=w.a(i,support[static_cast<std::size_t>(k)]),x=coefficients(k);
                raw(signed_row,a,x,-1.);
                if(!out.ordinary_forward)forward.add(mul(split(std::abs(a)),split(std::abs(x))));
            }
            // Direct physical rounding avoids a second rounding of a
            // scaled significand when the original residual is subnormal.
            auto physical=signed_row;out.physical(i)=physical.finish();
            v=signed_row.finish_scaled();++w.result.exact_residual_rows;
            if(!out.ordinary_forward)out.forward[static_cast<std::size_t>(i)]=forward.total();
        }
        out.exact[static_cast<std::size_t>(i)]=v;energy.square(v);
        if(v.fraction!=0.)peak=std::max(peak,v.exponent);
    }
    out.exponent=peak==std::numeric_limits<int>::min()?0:peak;
    for(Index i=0;i<m;++i){
        const auto v=out.exact[static_cast<std::size_t>(i)];out.scaled(i)=std::scalbn(v.fraction,v.exponent-out.exponent);
        out.error_scaled(i)=std::scalbn(out.error_scaled(i),-out.exponent);
    }
    out.norm=root(energy.total());++w.result.residual_refreshes;return out;
}
// Exact signed product reduction of d^T (b-As*x) in the original data.
// Every term has at most three physical binary64 factors.
template<class Derived> Scaled exact_projection(const Work& w,const Eigen::MatrixBase<Derived>& d,
    const std::vector<Index>& support,const Vector& coefficients){
    Sum s;
    for(Index i=0;i<w.a.rows();++i){
        const double v=d(i);if(v==0.)continue;
        raw(s,v,w.b(i));
        const auto f=Sum::split(v);
        for(Index k=0;k<coefficients.size();++k){
            const double a=w.a(i,support[static_cast<std::size_t>(k)]),x=coefficients(k);
            if(a!=0.&&x!=0.)s.add(f,Sum::split(a),-x,false);
        }
    }
    return s.finish_scaled();
}
// Difference of two candidate residual energies. In a nearly equal
// displayed norm, unchanged large rows must not obscure improvement or
// deterioration in another row. Expand the two exact signed row sums
// r_new-r_old and r_new+r_old, and reduce their products, rebasing if
// the represented exponent span requires it. This is a rare guard;
// if the fixed exact accumulator cannot cover the span we return
// unresolved rather than declaring a rounded tie to be an improvement.
bool expand_sum(Sum sum,std::vector<Scaled>& parts){
    parts.clear();
    constexpr std::size_t cap=static_cast<std::size_t>((limit-base)/(digits-1)+4);
    for(std::size_t i=0;i<cap;++i){
        auto copy=sum;const auto a=copy.finish_scaled();if(a.fraction==0.)return true;
        parts.push_back(a);if(!raw_scaled(sum,a,split(1.),-1.))return false;
    }
    return false;
}
template<class Emit> bool energy_terms(const Work& w,const std::vector<Index>& support,
    const Vector& old,const Vector& next,Emit emit){
    std::vector<Scaled> difference,total;
    for(Index i=0;i<w.a.rows();++i){
        Sum d;
        for(Index k=0;k<old.size();++k)if(old(k)!=next(k)){
            const double a=w.a(i,support[static_cast<std::size_t>(k)]);
            raw(d,a,old(k));raw(d,a,next(k),-1.);
        }
        if(!expand_sum(d,difference))return false;
        if(difference.empty())continue;
        Sum t;raw(t,w.b(i),1.);raw(t,w.b(i),1.);
        for(Index k=0;k<old.size();++k){
            const double a=w.a(i,support[static_cast<std::size_t>(k)]);
            raw(t,a,old(k),-1.);raw(t,a,next(k),-1.);
        }
        if(!expand_sum(t,total))return false;
        for(const auto a:difference)for(const auto b:total)emit(a,b);
    }
    return true;
}
std::optional<int> energy_change(const Work& w,const std::vector<Index>& support,
    const Vector& old,const Vector& next,const Residual& before,const Residual& after){
    const double error=std::min(.5,w.guard+4.*(before.relative_norm_error+after.relative_norm_error));
    const auto margin=split(1.-error);
    if(compare(after.norm,mul(before.norm,margin))<0)return -1;
    if(compare(before.norm,mul(after.norm,margin))<0)return 1;
    int lo=std::numeric_limits<int>::max(),hi=std::numeric_limits<int>::min();
    if(!energy_terms(w,support,old,next,[&](Scaled a,Scaled b){
        lo=std::min(lo,a.exponent+b.exponent);hi=std::max(hi,a.exponent+b.exponent);
    }))return std::nullopt;
    if(lo>hi)return 0;
    const int shift_min=hi-high,shift_max=lo-low;
    if(shift_min>shift_max)return std::nullopt;
    const int e=std::min(std::max(0,shift_min),shift_max);
    Sum s;bool ok=true;
    if(!energy_terms(w,support,old,next,[&](Scaled a,Scaled b){
        if(!raw_scaled(s,shift(a,-e),b))ok=false;
    })||!ok)return std::nullopt;
    const double sign=s.finish_scaled().fraction;
    return (sign>0.)-(sign<0.);
}

struct Interval {Scaled middle,lower,upper;};
template<class Derived> Interval approximate_projection(const Work& w,const Eigen::MatrixBase<Derived>& d,const Residual& r){
    const double dot=d.dot(r.scaled),sum=d.cwiseAbs().dot(r.scaled.cwiseAbs());
    // Covers original row rounding, binary scaling, rounded column norms,
    // component normalization, products and ordinary dot summation. A
    // termwise subnormal allowance covers underflow in either vector.
    const double inherited=d.cwiseAbs().dot(r.error_scaled);
    const double error=inherited+w.guard*(sum+inherited)+64.*(static_cast<double>(w.a.rows())+1.)*tiny;
    const double a=std::abs(dot);
    return {shift(split(dot),r.exponent),shift(split(std::max(0.,a-error)),r.exponent),
        shift(split(a+error),r.exponent)};
}

struct Candidate {Index column{};Scaled score,lower,upper;bool exact{},active{true};};
bool score_budget(Work& w,bool exact){
    if(w.result.candidate_scores==w.o.maximum_candidate_scores)return false;
    ++w.result.candidate_scores;
    if(exact)++w.result.exact_scores;else ++w.result.screened_scores;
    return true;
}
bool score_exact(Work& w,Candidate& c,const Residual&,const std::vector<Index>& support,const Vector& coefficients){
    if(c.exact)return true;
    if(!score_budget(w,true))return false;
    c.score=positive(div(exact_projection(w,w.a.col(c.column),support,coefficients),w.columns[static_cast<std::size_t>(c.column)].norm));
    c.lower=c.upper=c.score;c.exact=true;return true;
}
bool fill_candidates(Work& w,std::vector<Candidate>& candidates,const Residual& r,
    const std::vector<Index>& support,const Vector& coefficients){
    candidates.clear();
    for(Index j=0;j<w.a.cols();++j){
        if(w.excluded[static_cast<std::size_t>(j)]!=0)continue;
        Candidate c;c.column=j;
        if(w.o.force_exact_scores||w.columns[static_cast<std::size_t>(j)].lost){
            if(!score_exact(w,c,r,support,coefficients))return false;
        }else{
            if(!score_budget(w,false))return false;
            const auto v=approximate_projection(w,w.unit.col(j),r);
            c.score=positive(v.middle);c.lower=v.lower;c.upper=v.upper;
        }
        candidates.push_back(c);
    }
    return true;
}
// Only when a represented score equals the one-rounded tie boundary
// can that rounding obscure the inclusive comparison. Work in the
// largest score's exponent units so no physical score need fit binary64.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
bool rounded_tie_included(double cutoff,double best_fraction,double tolerance){
    Sum margin;
    raw(margin,cutoff,1.);
    raw(margin,best_fraction,1.,-1.);
    raw(margin,best_fraction,tolerance);
    return margin.finish_scaled().fraction>=0.;
}
// An exact rescore is required for every credible winner, including
// the configured tie band. Rejected rank candidates can be removed and
// the same scored set reused against the next highest eligible interval.
std::optional<std::size_t> best_candidate(Work& w,std::vector<Candidate>& a,const Residual& r,
    const std::vector<Index>& support,const Vector& coefficients,bool& exhausted){
    Scaled lower{};bool any=false;
    for(const auto& c:a)if(c.active){any=true;if(compare(c.lower,lower)>0)lower=c.lower;}
    if(!any)return std::nullopt;
    // Include a small additional numeric margin only in the screening,
    // not in the caller's final tie rule.
    const auto cutoff=mul(lower,split(std::max(0.,1.-w.o.relative_score_tie_tolerance-64.*eps)));
    for(auto& c:a)if(c.active&&!c.exact&&compare(c.upper,cutoff)>=0)
        if(!score_exact(w,c,r,support,coefficients)){exhausted=true;return std::nullopt;}
    Scaled best{};bool scored=false;
    for(const auto& c:a)if(c.active&&c.exact){scored=true;if(compare(c.score,best)>0)best=c.score;}
    if(!scored){exhausted=true;return std::nullopt;}
    // Fuse the relative subtraction/product in normalized units. For a
    // nonzero best fraction and tolerance < 1 this is a normal positive
    // cutoff; comparisons strictly away from its rounded value are decisive.
    const double tolerance=w.o.relative_score_tie_tolerance;
    const double boundary=best.fraction==0.||tolerance==0.?best.fraction:
        std::fma(-best.fraction,tolerance,best.fraction);
    const auto tie=shift(split(boundary),best.exponent);
    const bool tie_is_best=compare(tie,best)==0;
    bool equality_checked=false,equality_included=false;
    // The vector is in original index order, not an unstable sort.
    for(std::size_t i=0;i<a.size();++i)if(a[i].active&&a[i].exact){
        const int cmp=compare(a[i].score,tie);
        if(cmp>0)return i;
        if(cmp==0){
            // Exactly equal largest scores always belong to the inclusive
            // tie, including zero scores and zero tolerance.
            if(tie_is_best)return i;
            if(!equality_checked){
                equality_included=rounded_tie_included(boundary,best.fraction,tolerance);
                equality_checked=true;
            }
            if(equality_included)return i;
        }
    }
    exhausted=true;return std::nullopt;
}

// Independent local physical normal-equation check on the whole
// accepted support, scaled by the componentwise original forward data.
struct Fit {double relative{};Scaled largest_score;};
std::optional<Fit> fit_certificate(const Work& w,const Residual& r,
    const std::vector<Index>& support,const Vector& coefficients){
    Fit fit;
    for(Index k=0;k<coefficients.size();++k){
        const Index j=support[static_cast<std::size_t>(k)];
        const auto& column=w.columns[static_cast<std::size_t>(j)];
        Scaled denominator;
        if(r.ordinary_forward){
            // The original componentwise absolute scale is accumulated
            // once above and reused in vectorized normalized projections.
            denominator=split(w.unit.col(j).cwiseAbs().dot(r.forward_physical));
        }else{
            Positive forward;
            for(Index i=0;i<w.a.rows();++i){
                const double a=std::abs(w.a(i,j));
                if(a!=0.)forward.add(mul(split(a),r.forward[static_cast<std::size_t>(i)]));
            }
            denominator=div(forward.total(),column.norm);
        }
        const auto interval=approximate_projection(w,w.unit.col(j),r);
        Scaled g=interval.upper;
        // Exact original-products fallback avoids a cancellation-based
        // false rejection or a zero rounded projection being called a fit.
        const auto threshold=mul(denominator,split(w.o.relative_fit_tolerance));
        if(compare(g,mul(threshold,split(.999)))>0||column.lost)
            g=positive(div(exact_projection(w,w.a.col(j),support,coefficients),column.norm));
        if(g.fraction!=0.&&denominator.fraction==0.)return std::nullopt;
        if(g.fraction!=0.){
            // Outward allowance for rounding of the exact numerator,
            // positive forward scale and quotient. Keep a strict user
            // tolerance rather than rounding a boundary downward.
            const auto ratio=mul(div(g,denominator),split(1.+w.guard+
                64.*eps*(static_cast<double>(coefficients.size())+4.)));
            fit.relative=std::max(fit.relative,std::nextafter(val(ratio),inf));
        }
        if(compare(g,fit.largest_score)>0)fit.largest_score=g;
    }
    return fit;
}
template<class Derived> Scaled projected_rhs(const Work& w,const Eigen::MatrixBase<Derived>& q,const Residual& r,
    const std::vector<Index>& support,const Vector& coefficients){
    const auto v=approximate_projection(w,q,r);
    // A small/ambiguous rhs may determine a weak coefficient while an
    // unrelated residual is huge. Re-evaluate directly on the original
    // rows rather than erasing it through a single response scale.
    if(v.middle.fraction==0.||compare(v.lower,mul(v.upper,split(.999999)))<0)
        return exact_projection(w,q,support,coefficients);
    return v.middle;
}
enum class SolveState {ok,limit,failure};
SolveState refit(Work& w,const std::vector<Index>& support,Vector& coefficients,Residual& current,double& certificate){
    const Index k=coefficients.size();
    // A new support always gets one solve even if an old fit happened to
    // satisfy the (relative) selected-column diagnostic accidentally.
    bool certified=false;
    for(std::size_t step=0;;++step){
        if(w.result.refit_solves==w.o.maximum_refit_solves)return certified?SolveState::ok:SolveState::limit;
        const auto unusable=[&](){return certified?SolveState::ok:SolveState::failure;};
        ++w.result.refit_solves;if(step!=0)++w.result.refinements;
        std::vector<Scaled> delta(static_cast<std::size_t>(k));
        for(Index i=k;i-->0;){
            const auto rhs=projected_rhs(w,w.q.col(i),current,support,coefficients);
            // Rebase the triangular row by its largest represented term
            // exponent before reducing its signed cancellation exactly.
            int e=rhs.fraction==0.?std::numeric_limits<int>::min():rhs.exponent;
            for(Index j=i+1;j<k;++j){
                const auto d=delta[static_cast<std::size_t>(j)];
                if(d.fraction!=0.&&w.r(i,j)!=0.)
                    e=std::max(e,split(w.r(i,j)).exponent+d.exponent);
            }
            if(e==std::numeric_limits<int>::min()){delta[static_cast<std::size_t>(i)]={};continue;}
            Sum sum;
            if(!raw_scaled(sum,shift(rhs,-e),split(1.)))return unusable();
            for(Index j=i+1;j<k;++j)
                if(!raw_scaled(sum,split(w.r(i,j)),shift(delta[static_cast<std::size_t>(j)],-e),-1.))return unusable();
            const auto d=div(shift(sum.finish_scaled(),e),split(w.r(i,i)));
            if(d.fraction!=0.&&(d.exponent>4096||d.exponent< -4096))return unusable();
            delta[static_cast<std::size_t>(i)]=d;
        }
        Vector candidate(k);
        for(Index i=0;i<k;++i){
            const auto d=div(delta[static_cast<std::size_t>(i)],w.columns[static_cast<std::size_t>(support[static_cast<std::size_t>(i)])].norm);
            const auto sum=add(split(coefficients(i)),d);if(!sum)return unusable();
            candidate(i)=val(*sum);
            if(!std::isfinite(candidate(i)))return unusable();
        }
        if(candidate(k-1)==0.)return unusable(); // lost newly admitted coefficient
        if(!(candidate.array()!=coefficients.array()).any())return unusable();
        auto next=residual(w,support,candidate);if(!next)return unusable();
        const auto change=energy_change(w,support,coefficients,candidate,current,*next);
        if(!change||*change>=0)return unusable();
        const auto fit=fit_certificate(w,*next,support,candidate);
        if(!fit)return unusable();
        // A certified prefix is never replaced by an uncertified
        // correction, even when its actual energy has decreased.
        if(certified&&fit->relative>w.o.relative_fit_tolerance)return SolveState::ok;
        certificate=fit->relative;
        coefficients=std::move(candidate);current=std::move(*next);
        certified=certificate<=w.o.relative_fit_tolerance;
        if(step==w.o.maximum_refinements)return unusable();
        // Extra refinement is particularly useful near an exact fit:
        // a huge column-amplitude rounding error can otherwise dominate
        // a subsequent weak regressor selection. Ordinary noisy fits
        // with small residual-relative score don't pay for extra solves.
        if(certified&&(current.norm.fraction==0.||
            compare(fit->largest_score,mul(current.norm,split(w.o.relative_fit_tolerance)))<=0))return SolveState::ok;
    }
}
} // namespace

OrthogonalMatchingPursuitResult orthogonal_matching_pursuit(const Matrix& a,const Vector& b,Index maximum_columns,
    const OrthogonalMatchingPursuitOptions& o){
    const auto nonnegative=[](double x){return std::isfinite(x)&&x>=0.;};
    const auto relative=[](double x){return std::isfinite(x)&&x>0.&&x<1.;};
    if(a.rows()==0||a.cols()==0||b.size()!=a.rows()||!a.allFinite()||!b.allFinite()||
        maximum_columns<0||maximum_columns>a.cols()||
        !nonnegative(o.absolute_residual_tolerance)||!nonnegative(o.relative_residual_tolerance)||
        o.relative_residual_tolerance>=1.||!nonnegative(o.absolute_correlation_tolerance)||
        !relative(o.relative_rank_tolerance)||!nonnegative(o.relative_score_tie_tolerance)||
        o.relative_score_tie_tolerance>=1.||!relative(o.relative_fit_tolerance))
        throw std::invalid_argument("Invalid orthogonal matching pursuit input or options");
    const Index m=a.rows(),n=a.cols(),kmax=std::min(m,maximum_columns);
    std::size_t left=o.maximum_workspace_entries;
    // Dense normalized design, Q/R, path (conservative rectangular bound),
    // current/proposed/trial residuals and coefficient/support/score work vectors.
    if(!take_entries(left,m,n)||!take_entries(left,m,kmax)||
        !take_entries(left,kmax,kmax)||!take_entries(left,kmax,kmax)||
        !take_entries(left,m,30)||!take_entries(left,n,24)||!take_entries(left,kmax,16))
        throw std::length_error("Orthogonal matching pursuit workspace exceeds entry limit");
    const double guard=std::min(.25,64.*eps*(static_cast<double>(m)+8.));
    Work w{a,b,o,{},Matrix(m,n),Matrix(m,kmax),Matrix::Zero(kmax,kmax),
        std::vector<Column>(static_cast<std::size_t>(n)),std::vector<unsigned char>(static_cast<std::size_t>(n),0),guard,ordinary_range(a)&&ordinary_range(b)};
    for(Index j=0;j<n;++j){
        Sum energy;for(Index i=0;i<m;++i)raw(energy,a(i,j),a(i,j));
        auto& c=w.columns[static_cast<std::size_t>(j)];c.norm=root(energy.finish_scaled());
        if(c.norm.fraction==0.){
            w.unit.col(j).setZero();w.excluded[static_cast<std::size_t>(j)]=1;++w.result.zero_columns;continue;
        }
        for(Index i=0;i<m;++i){
            w.unit(i,j)=val(div(split(a(i,j)),c.norm));
            if(a(i,j)!=0.&&w.unit(i,j)==0.)c.lost=true;
        }
    }
    Vector coefficients(0);auto initial=residual(w,w.result.support,coefficients);
    if(!initial)throw std::runtime_error("Initial matching pursuit residual unavailable");
    Residual current=std::move(*initial);
    const auto bnorm=current.norm;
    const auto rtol=add(split(o.absolute_residual_tolerance),mul(bnorm,split(o.relative_residual_tolerance)));
    if(!rtol)throw std::runtime_error("Matching pursuit residual tolerance unavailable");
    auto finish=[&](NumericalStatus status,OrthogonalMatchingPursuitStop stop,const char* message){
        w.result.status=status;w.result.stop=stop;w.result.message=message;
        // Publication always uses exact original residual rows,
        // including on the last accepted prefix of an incomplete run.
        if(current.has_screened_rows){
            auto exact=residual(w,w.result.support,coefficients,true);
            if(exact)current=std::move(*exact);
        }
        if(!w.result.path.empty())w.result.path.back().residual_norm=mag(current.norm);
        w.result.coefficients=Vector::Zero(n);
        for(Index i=0;i<coefficients.size();++i)w.result.coefficients(w.result.support[static_cast<std::size_t>(i)])=coefficients(i);
        w.result.residual=std::move(current.physical);w.result.residual_norm=mag(current.norm);
        return std::move(w.result);
    };
    const auto ok=[&](OrthogonalMatchingPursuitStop stop,const char* message){return finish(NumericalStatus::success,stop,message);};
    const auto cap=[&](const char* message){return finish(NumericalStatus::max_iterations,OrthogonalMatchingPursuitStop::work_limit,message);};
    const auto failure=[&](const char* message){return finish(NumericalStatus::numerical_failure,OrthogonalMatchingPursuitStop::numerical_failure,message);};
    std::vector<Candidate> candidates;candidates.reserve(static_cast<std::size_t>(n));
    for(;;){
        const Index k=coefficients.size();
        if(k==maximum_columns)return ok(OrthogonalMatchingPursuitStop::cardinality_limit,"Requested support size reached");
        // An ordinary row estimate may straddle a requested stopping
        // boundary. Re-evaluate the residual before accepting or
        // rejecting that tolerance when the enclosure overlaps it.
        if(current.has_screened_rows){
            const double err=std::min(.5,2.*current.relative_norm_error+w.guard);
            const auto lower=mul(current.norm,split(1.-err)),upper=mul(current.norm,split(1.+err));
            if(compare(lower,*rtol)<=0&&compare(upper,*rtol)>=0){
                auto exact=residual(w,w.result.support,coefficients,true);
                if(exact)current=std::move(*exact);
            }
        }
        if(compare(current.norm,*rtol)<=0)return ok(OrthogonalMatchingPursuitStop::residual_tolerance,"Residual norm tolerance reached");
        if(k==kmax)return ok(OrthogonalMatchingPursuitStop::rank_exhausted,"Observation space exhausted");
        if(!fill_candidates(w,candidates,current,w.result.support,coefficients))return cap("Candidate score budget exhausted");
        bool accepted=false;
        for(;;){
            bool exhausted=false;const auto best=best_candidate(w,candidates,current,w.result.support,coefficients,exhausted);
            if(exhausted)return cap("Candidate rescore budget exhausted");
            if(!best)return ok(OrthogonalMatchingPursuitStop::rank_exhausted,"No further eligible independent columns");
            auto& candidate=candidates[*best];
            // Tie selection must not stop on a smaller tied candidate
            // while some other eligible score is above threshold.
            Scaled maximum{};
            for(const auto& c:candidates)if(c.active&&c.exact&&compare(c.score,maximum)>0)maximum=c.score;
            if(compare(maximum,split(o.absolute_correlation_tolerance))<=0)
                return ok(OrthogonalMatchingPursuitStop::correlation_tolerance,"Remaining normalized correlations met tolerance");
            const Index j=candidate.column;
            if(w.result.rank_tests==o.maximum_rank_tests)return cap("Rank-test budget exhausted");
            ++w.result.rank_tests;
            if(w.columns[static_cast<std::size_t>(j)].lost)return failure("Selected column normalization lost a nonzero component");
            Vector v=w.unit.col(j),projection=Vector::Zero(k);
            for(int pass=0;pass<2&&k>0;++pass){
                const Vector c=w.q.leftCols(k).transpose()*v;
                projection+=c;v.noalias()-=w.q.leftCols(k)*c;
            }
            const double length=v.stableNorm();
            if(!std::isfinite(length))return failure("Orthogonal component is not finite");
            if(length<=o.relative_rank_tolerance){
                candidate.active=false;w.excluded[static_cast<std::size_t>(j)]=1;++w.result.rank_rejections;continue;
            }
            if(w.result.refit_solves==o.maximum_refit_solves)return cap("Refit solve budget exhausted");
            if(k>0)w.r.col(k).head(k)=projection;
            w.r(k,k)=length;w.q.col(k)=v/length;++w.result.qr_extensions;
            auto proposed_support=w.result.support;proposed_support.push_back(j);
            Vector proposed(k+1);if(k>0)proposed.head(k)=coefficients;proposed(k)=0.;
            auto proposed_residual=current;double certificate=inf;
            const auto solved=refit(w,proposed_support,proposed,proposed_residual,certificate);
            if(solved==SolveState::limit)return cap("Refit solve budget exhausted before certification");
            if(solved==SolveState::failure)return failure("Joint refit did not produce a certified representable prefix");
            coefficients=std::move(proposed);current=std::move(proposed_residual);w.result.support=std::move(proposed_support);
            w.excluded[static_cast<std::size_t>(j)]=1;
            w.result.path.push_back({j,mag(candidate.score),length,coefficients,mag(current.norm),certificate});
            accepted=true;break;
        }
        if(!accepted)return failure("No further certified prefix");
    }
}
} // namespace control_library
