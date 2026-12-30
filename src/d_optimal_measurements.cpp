#include <control_library/d_optimal_measurements.hpp>

#include "quadratic_cost_accumulator.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {
using Index=Eigen::Index;
using Sum=detail::QuadraticCostAccumulator;
constexpr int maximum_root_exponent=1<<20;
struct Scaled { double fraction{};int exponent{}; };
Scaled scaled(double x){int e=0;const double f=std::frexp(x,&e);return {f,e};}
Scaled magnitude(Scaled x){x.fraction=std::abs(x.fraction);return x;}
Scaled multiply(Scaled a,Scaled b){
    if(a.fraction==0.||b.fraction==0.)return {};
    auto q=scaled(a.fraction*b.fraction);q.exponent+=a.exponent+b.exponent;return q;
}
Scaled divide(Scaled a,Scaled b){
    if(a.fraction==0.)return {};
    auto q=scaled(a.fraction/b.fraction);q.exponent+=a.exponent-b.exponent;return q;
}
bool less(Scaled a,Scaled b){
    if(a.fraction==0.)return b.fraction!=0.;
    if(b.fraction==0.)return false;
    return a.exponent==b.exponent?a.fraction<b.fraction:a.exponent<b.exponent;
}
double represented(Scaled x){return std::scalbn(x.fraction,x.exponent);}
double logarithm(Scaled x){return x.fraction==0.?-std::numeric_limits<double>::infinity():
    std::log(std::abs(x.fraction))+static_cast<double>(x.exponent)*std::log(2.);}
Scaled from_sum(Sum& sum){const auto s=sum.finish_scaled();return {s.fraction,s.exponent};}
void add_product(Sum& sum,double a,double b,double sign=1.){
    if(a!=0.&&b!=0.)sum.add(Sum::split(a),Sum::split(b),sign,false);
}
bool add_scaled_product(Sum& sum,double a,Scaled b,double sign=1.){
    if(a==0.||b.fraction==0.)return true;
    const auto fa=Sum::split(a);auto fb=Sum::split(b.fraction);fb.exponent+=b.exponent;
    constexpr int digits=std::numeric_limits<double>::digits;
    constexpr int subnormal=std::numeric_limits<double>::min_exponent-digits;
    constexpr int base=3*(subnormal+1-digits)-1;
    constexpr int limit=3*std::numeric_limits<double>::max_exponent+3*std::numeric_limits<std::size_t>::digits+2;
    const int low=fa.exponent+fb.exponent+1-digits;
    if(low<base||low+3*digits+1>=limit)return false;
    sum.add(fa,fb,sign,false);return true;
}

bool add_cached_scaled_product(Sum& sum,double a,const Sum::Factor& fb,double sign=1.){
    // The previously solved coordinate is already represented by exactly
    // the split(fraction) and adjusted exponent this reduction used to
    // recreate at each later triangular row. Its integer digits also
    // certify an exact zero, independently of the stored exponent/sign.
    if(a==0.||(fb.digits[0]==0&&fb.digits[1]==0))return true;
    const auto fa=Sum::split(a);
    constexpr int digits=std::numeric_limits<double>::digits;
    constexpr int subnormal=std::numeric_limits<double>::min_exponent-digits;
    constexpr int base=3*(subnormal+1-digits)-1;
    constexpr int limit=3*std::numeric_limits<double>::max_exponent+3*std::numeric_limits<std::size_t>::digits+2;
    const int low=fa.exponent+fb.exponent+1-digits;
    if(low<base||low+3*digits+1>=limit)return false;
    sum.add(fa,fb,sign,false);return true;
}

// Compensated sum of nonnegative squares in a movable exponent. It keeps
// independent information contributions and log gains even when their physical
// squares would overflow or underflow double precision.
struct SquareNorm {
    int exponent{};double sum{},correction{};
    void add(Scaled v){
        if(v.fraction==0.)return;
        if(sum==0.)exponent=v.exponent;
        if(v.exponent>exponent){
            const int shift=2*(exponent-v.exponent);
            sum=std::scalbn(sum,shift);correction=std::scalbn(correction,shift);exponent=v.exponent;
        }
        const double term=std::scalbn(v.fraction*v.fraction,2*(v.exponent-exponent));
        const double next=sum+term;
        correction+=(sum>=term)?(sum-next)+term:(term-next)+sum;
        sum=next;
    }
    Scaled square() const {auto q=scaled(sum+correction);q.exponent+=2*exponent;return q;}
    Scaled norm() const {auto q=scaled(std::sqrt(sum+correction));q.exponent+=exponent;return q;}
};
// Preserve the existing numerical root-update acceptance check. Its expected
// gain is deliberately evaluated as before; only the reported diagnostics use
// the more direct logarithm below.
double root_check_log_gain(Scaled q){
    const double l=logarithm(q);
    if(q.fraction==0.)return 0.;
    return l>0.?l+std::log1p(std::exp(-l)):std::log1p(std::exp(l));
}
double log_gain(Scaled q){
    if(q.fraction==0.)return 0.;
    // Avoid a log/exp round trip for exactly materializable normal scores.
    if(q.exponent>=std::numeric_limits<double>::min_exponent&&
       q.exponent<=std::numeric_limits<double>::max_exponent)
        return std::log1p(represented(q));
    return root_check_log_gain(q);
}
void compensated_add(double value,double& sum,double& correction){
    const double next=sum+value;
    correction+=(std::abs(sum)>=std::abs(value))?(sum-next)+value:(value-next)+sum;
    sum=next;
}
// Compute a diagonal product's logarithm without cancelling separately
// rounded large binary exponent contributions. Center each mantissa around
// unity so that log1p sees the exact represented small difference.
struct LogProduct {
    std::array<Scaled,3> small{};
    Index count{};
    std::int64_t powers{};
    double sum{},correction{};
    bool binary_only{true};
    double add(Scaled v){
        if(count<3)small[static_cast<std::size_t>(count)]=v;
        ++count;
        const bool recenter=v.fraction<0.70710678118654752440;
        const double m=recenter?2.*v.fraction:v.fraction;
        const int e=v.exponent-static_cast<int>(recenter);
        binary_only=binary_only&&m==1.;
        const double l=m==1.?0.:std::log1p(m-1.);
        compensated_add(l,sum,correction);powers+=e;
        return l+static_cast<double>(e)*std::log(2.);
    }
    double log_determinant() const {
        double total=sum,remaining=correction;
        compensated_add(static_cast<double>(powers)*std::log(2.),total,remaining);
        const double guess=total+remaining;
        // A two/three-factor product near one has an exactly computable
        // dyadic residual. Cancel in the product, not the rounded logarithms.
        // Normalize the fractions first, regardless of physical units.
        // The FMA two-factor check is cheap; a three-factor exact fallback
        // is only needed closer to unity, where relative log cancellation
        // would otherwise materially affect the diagnostic.
        if((count==2||count==3)&&std::abs(guess)<=(count==2?.125:1./1024.)&&!binary_only){
            const int exponent=small[0].exponent+small[1].exponent+(count==3?small[2].exponent:0);
            if(exponent>=0&&exponent<=count+1){
                const double a=std::scalbn(small[0].fraction,exponent),b=small[1].fraction;
                double d=0.;
                if(count==2)d=std::fma(a,b,-1.);
                else {
                    const double c=small[2].fraction;
                    // A power-of-two factor is exactly absorbed into either
                    // remaining factor. Otherwise split a*b with FMA. Here
                    // p*c is close to one, p>=.5 and c>=.5, so (p*c-1) is
                    // on a grid no finer than 2^-106. A strictly sub-2^-53
                    // residual is therefore exactly representable. One
                    // more FMA rounds (p*c-1)+(a*b-p)*c only once.
                    if(c==.5)d=std::fma(.5*a,b,-1.);
                    else if(b==.5)d=std::fma(.5*a,c,-1.);
                    else if(small[0].fraction==.5)d=std::fma(std::scalbn(b,exponent-1),c,-1.);
                    else {
                        const double p=a*b,error=std::fma(a,b,-p),high=std::fma(p,c,-1.);
                        if(error==0.)d=high;
                        else if(std::abs(high)<std::ldexp(1.,-53))d=std::fma(error,c,high);
                        else {Sum exact;exact.add(Sum::split(a),Sum::split(b),c,false);
                            add_product(exact,-1.,1.);d=exact.finish();}
                    }
                }
                return 2.*std::log1p(d);
            }
        }
        return 2.*guess;
    }
};
Scaled weighted(double a,double scale,double deviation){return divide(multiply(scaled(a),scaled(scale)),scaled(deviation));}
Scaled prior_value(double v,int exponent){auto x=scaled(v);x.exponent+=exponent;return x;}
bool fits(Index rows,Index cols,std::size_t budget){
    return rows>=0&&cols>=0&&(cols==0||static_cast<std::size_t>(rows)<=budget/static_cast<std::size_t>(cols));
}

struct History {
    std::vector<double> gains,logs,cumulative;
    double total{},correction{};
    void accept(Index index,Scaled score,DOptimalMeasurementResult& result){
        result.selected_indices.push_back(index);
        const double gain=log_gain(score);gains.push_back(gain);logs.push_back(logarithm(score));
        const double next=total+gain;
        correction+=(total>=gain)?(total-next)+gain:(gain-next)+total;total=next;
        cumulative.push_back(total+correction);
    }
    void finish(DOptimalMeasurementResult& result) const {
        const auto count=static_cast<Index>(gains.size());
        result.marginal_log_gains.resize(count);result.log_quadratic_scores.resize(count);result.cumulative_log_gains.resize(count);
        for(Index i=0;i<count;++i){const auto j=static_cast<std::size_t>(i);
            result.marginal_log_gains(i)=gains[j];result.log_quadratic_scores(i)=logs[j];result.cumulative_log_gains(i)=cumulative[j];}
        result.total_log_gain=total+correction;
    }
    double final_determinant(double prior,double root) const {
        if(gains.empty())return prior;
        // Accepted marginal gains are nonnegative. When the prior log is
        // nonnegative their sum cannot lose all information to cancellation,
        // even if the rounded posterior root has not changed. For a negative
        // prior log, retain the posterior-root expression rather than subtract
        // two large, individually rounded log totals.
        if(prior<0.)return root;
        double combined=total,remainder=correction;
        compensated_add(prior,combined,remainder);
        return combined+remainder;
    }
};

// Find the true largest represented score first; then use an order-independent
// tie set anchored at that maximum, rather than a pairwise approximate ordering.
Index choose(const std::vector<Scaled>& scores,const std::vector<bool>& used,double tolerance){
    Scaled largest{};bool found=false;
    for(std::size_t j=0;j<scores.size();++j)if(!used[j]){
        found=true;if(less(largest,scores[j]))largest=scores[j];
    }
    if(!found)return -1;
    const auto threshold=multiply(largest,scaled(1.-tolerance));
    for(std::size_t j=0;j<scores.size();++j)if(!used[j]&&!less(scores[j],threshold))return static_cast<Index>(j);
    return -1;
}

double logdet_root(const Matrix& r,int exponent,Vector& log_diag){
    log_diag.resize(r.rows());LogProduct product;
    for(Index j=0;j<r.rows();++j)log_diag(j)=product.add(prior_value(r(j,j),exponent));
    return product.log_determinant();
}
void finalize_root(const Matrix& r,int exponent,const History& history,DOptimalMeasurementResult& result,
                   Vector* known_prior_logs=nullptr){
    // Zero requested updates return exactly the prior root. Reuse its
    // already evaluated diagonal logs instead of factoring the same
    // determinant diagnostic twice.
    double root_logdet=result.prior_log_determinant;
    if(known_prior_logs)result.log_information_root_diagonal=std::move(*known_prior_logs);
    else root_logdet=logdet_root(r,exponent,result.log_information_root_diagonal);
    const int reusable_exponent=std::clamp(exponent,-maximum_root_exponent,maximum_root_exponent);
    Matrix reusable=r;
    bool available=true;
    if(exponent!=reusable_exponent)for(Index i=0;i<r.size();++i){
        const double value=r.data()[i],v=std::scalbn(value,exponent-reusable_exponent);
        reusable.data()[i]=v;
        if(!std::isfinite(v)||std::scalbn(v,reusable_exponent-exponent)!=value)available=false;
    }
    if(available){result.information_root=std::move(reusable);result.information_root_exponent=reusable_exponent;result.information_root_available=true;}
    else if(result.message.empty())result.message="Final information root exceeds reusable exponent range; logarithmic diagnostics remain valid";
    history.finish(result);
    result.final_log_determinant=history.final_determinant(result.prior_log_determinant,root_logdet);
}

struct AxisCandidate { Index axis{-1};Scaled amplitude; };
bool independent_axes(const Matrix& j,const Vector& dev,const Vector& scales,const Matrix& prior,
                      std::vector<AxisCandidate>& candidates){
    if(!prior.isDiagonal(0.))return false;
    candidates.resize(static_cast<std::size_t>(j.rows()));
    for(Index i=0;i<j.rows();++i){
        auto& candidate=candidates[static_cast<std::size_t>(i)];
        for(Index c=0;c<j.cols();++c)if(j(i,c)!=0.){
            if(candidate.axis>=0){candidates.clear();return false;}
            candidate={c,magnitude(weighted(j(i,c),scales(c),dev(i)))};
        }
    }
    return true;
}
void solve_independent(const Matrix& prior,int exponent,const std::vector<AxisCandidate>& candidates,
                       const DOptimalMeasurementOptions& options,DOptimalMeasurementResult& result){
    result.exact_disjoint_path=true;const Index n=prior.cols();
    std::vector<SquareNorm> information(static_cast<std::size_t>(n));
    for(Index j=0;j<n;++j)information[static_cast<std::size_t>(j)].add(prior_value(prior(j,j),exponent));
    std::vector<bool> used(candidates.size(),false);std::vector<Scaled> scores(candidates.size());History history;
    Index modified_axis=-1;
    for(Index k=0;k<options.measurement_count;++k){
        if(k==0||!options.reuse_projected_scores){
            for(std::size_t j=0;j<candidates.size();++j)if(!used[j]){
                const auto& c=candidates[j];++result.direct_score_evaluations;
                if(c.axis<0)scores[j]={};
                else {const auto z=divide(c.amplitude,information[static_cast<std::size_t>(c.axis)].norm());scores[j]=multiply(z,z);}
            }
        }else if(modified_axis>=0){
            // Exactly independent information axes: only the last updated
            // axis can change any remaining score. Reuse the represented
            // scores on every other axis, including zero rows, without
            // altering the anchored global tie selection below.
            const auto norm=information[static_cast<std::size_t>(modified_axis)].norm();
            for(std::size_t j=0;j<candidates.size();++j)if(!used[j]&&candidates[j].axis==modified_axis){
                ++result.direct_score_evaluations;
                const auto z=divide(candidates[j].amplitude,norm);scores[j]=multiply(z,z);
            }
        }
        const Index selected=choose(scores,used,options.relative_score_tolerance);
        if(selected<0){result.message="Independent candidate selection failed";break;}
        used[static_cast<std::size_t>(selected)]=true;const auto& c=candidates[static_cast<std::size_t>(selected)];
        history.accept(selected,scores[static_cast<std::size_t>(selected)],result);
        modified_axis=c.axis;
        if(c.axis>=0)information[static_cast<std::size_t>(c.axis)].add(c.amplitude);
    }
    history.finish(result);result.log_information_root_diagonal.resize(n);
    int largest=std::numeric_limits<int>::min(),smallest=std::numeric_limits<int>::max();
    std::vector<Scaled> diagonal(static_cast<std::size_t>(n));LogProduct product;
    for(Index j=0;j<n;++j){auto value=information[static_cast<std::size_t>(j)].norm();diagonal[static_cast<std::size_t>(j)]=value;
        largest=std::max(largest,value.exponent);smallest=std::min(smallest,value.exponent);
        result.log_information_root_diagonal(j)=product.add(value);}
    result.final_log_determinant=history.final_determinant(result.prior_log_determinant,product.log_determinant());
    // Prefer a max-normalized output, but use the full binary64 exponent range
    // when necessary to preserve both extreme independent axes. If no all-normal
    // common scale exists, the smallest scale that keeps the largest finite is
    // also the best chance to retain the remaining axes reversibly as subnormals.
    const int lower=std::max(-maximum_root_exponent,largest-std::numeric_limits<double>::max_exponent);
    const int upper_normal=std::min(maximum_root_exponent,smallest-std::numeric_limits<double>::min_exponent);
    const bool normal_interval=lower<=upper_normal;
    const int reusable_exponent=normal_interval?std::clamp(largest,lower,upper_normal):std::min(lower,maximum_root_exponent);
    Matrix root=Matrix::Zero(n,n);bool available=lower<=maximum_root_exponent;
    for(Index j=0;j<n;++j){const auto value=diagonal[static_cast<std::size_t>(j)];
        root(j,j)=std::scalbn(value.fraction,value.exponent-reusable_exponent);
        if(!std::isfinite(root(j,j))||root(j,j)==0.||std::scalbn(root(j,j),reusable_exponent-value.exponent)!=value.fraction)available=false;}
    if(available){result.information_root=std::move(root);result.information_root_exponent=reusable_exponent;result.information_root_available=true;}
    else if(result.message.empty())result.message="Independent information axes have no common representable root; logarithmic diagnostics remain valid";
    if(static_cast<Index>(result.selected_indices.size())==options.measurement_count)result.status=NumericalStatus::success;
}

bool normalize_dense(const Matrix& j,const Vector& dev,const Vector& scales,const Matrix& prior,int prior_exponent,
                     Matrix& root,Matrix& rows,int& exponent){
    const Index n=j.cols(),m=j.rows();Scaled largest{};
    for(Index c=0;c<n;++c)for(Index i=0;i<=c;++i){const auto v=magnitude(prior_value(prior(i,c),prior_exponent));if(less(largest,v))largest=v;}
    std::vector<Scaled> values(static_cast<std::size_t>(j.size()));
    for(Index i=0;i<m;++i)for(Index c=0;c<n;++c){auto& v=values[static_cast<std::size_t>(i*n+c)];v=weighted(j(i,c),scales(c),dev(i));
        if(less(largest,magnitude(v)))largest=magnitude(v);}
    exponent=largest.exponent;root=Matrix::Zero(n,n);rows.resize(n,m);
    for(Index c=0;c<n;++c)for(Index i=0;i<=c;++i){const auto v=prior_value(prior(i,c),prior_exponent);
        root(i,c)=std::scalbn(v.fraction,v.exponent-exponent);
        if(v.fraction!=0.&&(root(i,c)==0.||std::scalbn(root(i,c),exponent-v.exponent)!=v.fraction))return false;}
    for(Index i=0;i<m;++i)for(Index c=0;c<n;++c){const auto v=values[static_cast<std::size_t>(i*n+c)];
        rows(c,i)=std::scalbn(v.fraction,v.exponent-exponent);
        if(v.fraction!=0.&&(rows(c,i)==0.||std::scalbn(rows(c,i),exponent-v.exponent)!=v.fraction))return false;}
    return (root.diagonal().array()>0.).all();
}

// Solve R^T x=a without physically materializing an overflowing score vector.
// This is the eager reference, the refresh path and the direct check of a
// projected winner. Exponent-adjusted products are guarded before insertion
// into the exact binary accumulator's supported range.
bool direct_score(const Matrix& r,const Eigen::Ref<const Vector>& a,Scaled& score,Vector* coordinates){
    const Index n=r.rows();std::vector<Scaled> x(static_cast<std::size_t>(n));SquareNorm norm;
    if(coordinates)coordinates->resize(n);
    for(Index i=0;i<n;++i){
        Sum sum;add_product(sum,a(i),1.);
        for(Index k=0;k<i;++k)if(!add_scaled_product(sum,r(k,i),x[static_cast<std::size_t>(k)],-1.))return false;
        auto& value=x[static_cast<std::size_t>(i)];value=divide(from_sum(sum),scaled(r(i,i)));norm.add(value);
        if(coordinates){
            const double physical=represented(value);
            // An unmaterializable score coordinate does not invalidate its
            // exponent-separated quadratic score, but rules out projection reuse.
            (*coordinates)(i)=value.fraction!=0.&&(!std::isfinite(physical)||physical==0.||
                std::scalbn(physical,-value.exponent)!=value.fraction)?
                std::numeric_limits<double>::quiet_NaN():physical;
        }
    }
    score=norm.square();return true;
}

// Use the original per-candidate solve for small or sparse triangular
// roots. The exact Factor scratch is worthwhile for densely coupled roots;
// this structural performance gate cannot alter the score semantics.
bool prefer_cached_factors(const Matrix& r) {
    const auto n=static_cast<std::size_t>(r.rows());
    if(n<16)return false;
    const auto possible=n*(n-1)/2;
    const auto required=possible-possible/4; // at least 75% strict-upper entries
    std::size_t nonzero=0;
    for(Index j=1;j<r.cols();++j)for(Index i=0;i<j;++i)
        if(r(i,j)!=0.&&++nonzero>=required)return true;
    return false;
}
bool direct_score_cached(const Matrix& r,const Eigen::Ref<const Vector>& a,Scaled& score,Vector* coordinates,
                  std::vector<Sum::Factor>& x){
    const Index n=r.rows();x.resize(static_cast<std::size_t>(n));SquareNorm norm;
    if(coordinates)coordinates->resize(n);
    for(Index i=0;i<n;++i){
        Sum sum;add_product(sum,a(i),1.);
        for(Index k=0;k<i;++k)if(!add_cached_scaled_product(sum,r(k,i),x[static_cast<std::size_t>(k)],-1.))return false;
        const auto value=divide(from_sum(sum),scaled(r(i,i)));norm.add(value);
        if(i+1<n) {
            // Every used entry is overwritten before a later row reads it,
            // including exact-zero coordinates from a new candidate.
            auto& factor=x[static_cast<std::size_t>(i)];
            if(value.fraction==0.)factor=Sum::Factor{};
            else {factor=Sum::split(value.fraction);factor.exponent+=value.exponent;}
        }
        if(coordinates){
            const double physical=represented(value);
            // An unmaterializable score coordinate does not invalidate its
            // exponent-separated quadratic score, but rules out projection reuse.
            (*coordinates)(i)=value.fraction!=0.&&(!std::isfinite(physical)||physical==0.||
                std::scalbn(physical,-value.exponent)!=value.fraction)?
                std::numeric_limits<double>::quiet_NaN():physical;
        }
    }
    score=norm.square();return true;
}

struct Rotation { double c{},s{}; };
// Append the selected row to the upper information factor with Givens
// rotations. Keep the two representable product terms in each updated entry
// through cancellation, and verify that no nonzero represented result vanishes.
bool root_update(const Matrix& before,const Eigen::Ref<const Vector>& a,Matrix& after,
                 std::vector<Rotation>& rotations,double expected_gain){
    after=before;Vector tail=a;const Index n=before.rows();rotations.resize(static_cast<std::size_t>(n));
    double gain=0.;
    for(Index j=0;j<n;++j){
        const double old=after(j,j),v=tail(j),r=std::hypot(old,v);
        if(!std::isfinite(r)||!(r>0.))return false;
        const double c=old/r,s=v/r;
        if(c==0.||(v!=0.&&s==0.))return false;
        rotations[static_cast<std::size_t>(j)]={c,s};after(j,j)=r;
        const double relative=(r-old)/old;
        gain+=2.*(std::isfinite(relative)?std::log1p(relative):std::log(r)-std::log(old));
        for(Index k=j+1;k<n;++k){
            const double b=after(j,k),t=tail(k);
            Sum top,bottom;add_product(top,c,b);add_product(top,s,t);
            add_product(bottom,s,b,-1.);add_product(bottom,c,t);
            const auto u=from_sum(top),w=from_sum(bottom);
            after(j,k)=represented(u);tail(k)=represented(w);
            if(!std::isfinite(after(j,k))||!std::isfinite(tail(k))||(u.fraction!=0.&&after(j,k)==0.)||
               (w.fraction!=0.&&tail(k)==0.))return false;
        }
    }
    return std::abs(gain-expected_gain)<=1e-9*std::max(1.,std::abs(expected_gain));
}

// Infinity-norm condition bound of the lower solve from its absolute triangular
// recurrence. It is a conservative numerical admission measure, not a formal
// interval proof of factor accuracy. Large/overflowing bounds disable projection.
double condition_bound(const Matrix& r){
    const Index n=r.rows();Vector inverse(n);double max_row=0.,max_inverse=0.;
    for(Index i=0;i<n;++i){
        double row=std::abs(r(i,i)),bound=1.;
        for(Index k=0;k<i;++k){const double v=std::abs(r(k,i));row+=v;bound+=v*inverse(k);}
        inverse(i)=bound/r(i,i);max_row=std::max(max_row,row);max_inverse=std::max(max_inverse,inverse(i));
        if(!std::isfinite(inverse(i))||!std::isfinite(row))return std::numeric_limits<double>::infinity();
    }
    return max_row*max_inverse;
}

struct ScoreWorkspace {
    Matrix projected;
    Vector baseline_norm;
    std::vector<Scaled> scores;
    // Lazily allocated only by an eligible dense coupled score solve.
    std::vector<Sum::Factor> solve_factors;
    bool projection_available{};
    int steps{};
    double initial_condition{};
};
bool ordinary_score(Scaled score,double& norm){
    if(score.fraction==0.){norm=0.;return true;}
    // Ordinary projection is used only well inside binary64 range; extreme
    // scores remain exponent-separated and go through direct solves.
    if(score.exponent<-780||score.exponent>780)return false;
    norm=std::sqrt(represented(score));return std::isfinite(norm)&&norm>0.;
}
bool refresh(const Matrix& r,const Matrix& rows,const std::vector<bool>& used,
             ScoreWorkspace& work,DOptimalMeasurementResult& result,bool reuse){
    const Index m=rows.cols(),n=rows.rows();work.scores.resize(static_cast<std::size_t>(m));
    work.projection_available=reuse;work.steps=0;++result.full_score_refreshes;
    if(reuse){work.projected=Matrix::Zero(n,m);work.baseline_norm=Vector::Zero(m);}
    Vector x;
    const bool cached=prefer_cached_factors(r);
    for(Index j=0;j<m;++j)if(!used[static_cast<std::size_t>(j)]){
        auto& score=work.scores[static_cast<std::size_t>(j)];++result.direct_score_evaluations;
        if(cached){
            if(!direct_score_cached(r,rows.col(j),score,work.projection_available?&x:nullptr,work.solve_factors))return false;
        }else if(!direct_score(r,rows.col(j),score,work.projection_available?&x:nullptr))return false;
        if(work.projection_available){
            double norm=0.;
            if(!x.allFinite()||!ordinary_score(score,norm))work.projection_available=false;
            else {work.projected.col(j)=x;work.baseline_norm(j)=norm;}
        }
    }
    work.initial_condition=condition_bound(r);
    if(!std::isfinite(work.initial_condition))work.projection_available=false;
    return true;
}

bool apply_rotations(ScoreWorkspace& work,const std::vector<Rotation>& rotations,const std::vector<bool>& used,
                     DOptimalMeasurementResult& result){
    if(!work.projection_available)return false;
    const Index n=work.projected.rows(),m=work.projected.cols();
    Eigen::RowVectorXd tail=Eigen::RowVectorXd::Zero(m);
    for(Index j=0;j<n;++j){
        const auto rotation=rotations[static_cast<std::size_t>(j)];
        const Eigen::RowVectorXd previous=work.projected.row(j);
        work.projected.row(j)=rotation.c*previous+rotation.s*tail;
        tail=-rotation.s*previous+rotation.c*tail;
    }
    if(!work.projected.allFinite())return false;
    for(Index j=0;j<m;++j)if(!used[static_cast<std::size_t>(j)])++result.projected_candidate_updates;
    ++work.steps;return true;
}

// A projected winner is accepted only after its exact direct score agrees,
// and every competitor's score is separated under a conservative condition-
// and refresh-dependent absolute guard. Close ties, large condition, lost
// relative range and direct mismatch all force a complete direct refresh.
// This is numerical guarding, not symbolic interval arithmetic; the eager
// option always computes each represented candidate's current score directly.
Index projected_winner(const Matrix& r,const Matrix& rows,const std::vector<bool>& used,
                       ScoreWorkspace& work,const DOptimalMeasurementOptions& options,
                       DOptimalMeasurementResult& result){
    if(!work.projection_available||work.steps==0||work.steps>=options.maximum_projection_steps)return -1;
    const double cond=std::max(work.initial_condition,condition_bound(r));
    const double guard=256.*std::numeric_limits<double>::epsilon()*static_cast<double>(r.rows())*
                       (static_cast<double>(work.steps)+1.)*cond*cond;
    if(!std::isfinite(guard)||guard>=1e-4)return -1;
    Vector norms=Vector::Zero(rows.cols());
    for(Index j=0;j<rows.cols();++j)if(!used[static_cast<std::size_t>(j)]){
        norms(j)=work.projected.col(j).stableNorm();
        if(!std::isfinite(norms(j))||norms(j)>(1.+guard)*work.baseline_norm(j))return -1;
        const auto norm=scaled(norms(j));work.scores[static_cast<std::size_t>(j)]=multiply(norm,norm);
    }
    const Index best=choose(work.scores,used,options.relative_score_tolerance);
    if(best<0)return -1;
    Scaled verified;++result.direct_score_evaluations;
    if(prefer_cached_factors(r)){
        if(!direct_score_cached(r,rows.col(best),verified,nullptr,work.solve_factors))return -1;
    }else if(!direct_score(r,rows.col(best),verified,nullptr))return -1;
    double actual=0.;
    if(!ordinary_score(verified,actual)||std::abs(actual-norms(best))>guard*work.baseline_norm(best))return -1;
    // Scores compare squared norms. The square-root factor translates the
    // requested relative score tie into norm units.
    const double minimum=std::sqrt(1.-options.relative_score_tolerance)*actual;
    for(Index j=0;j<rows.cols();++j)if(j!=best&&!used[static_cast<std::size_t>(j)])
        if(norms(j)+guard*work.baseline_norm(j)>=minimum)return -1;
    work.scores[static_cast<std::size_t>(best)]=verified;return best;
}
} // namespace

DOptimalMeasurementResult select_d_optimal_measurements(const Matrix& j,const DOptimalMeasurementOptions& options){
    const Index m=j.rows(),n=j.cols();const auto& prior_input=options.prior_information_root;
    if(m<1||n<1||!j.allFinite()||options.measurement_count<0||options.measurement_count>m||
       (options.standard_deviations.size()!=0&&options.standard_deviations.size()!=m)||!options.standard_deviations.allFinite()||
       (options.standard_deviations.array()<=0.).any()||(options.parameter_scales.size()!=0&&options.parameter_scales.size()!=n)||
       !options.parameter_scales.allFinite()||(options.parameter_scales.array()<=0.).any()||
       (prior_input.size()!=0&&(prior_input.rows()!=n||prior_input.cols()!=n||!prior_input.allFinite()||
                               (prior_input.diagonal().array()<=0.).any()))||
       options.prior_root_exponent < -maximum_root_exponent||options.prior_root_exponent >maximum_root_exponent||
       !std::isfinite(options.relative_score_tolerance)||options.relative_score_tolerance<0.||options.relative_score_tolerance>=1.||
       options.maximum_projection_steps<1||options.maximum_workspace_entries==0)
        throw std::invalid_argument("Invalid D-optimal measurement design or options");
    if(prior_input.size()!=0)for(Index c=0;c<n;++c)for(Index i=c+1;i<n;++i)
        if(prior_input(i,c)!=0.)throw std::invalid_argument("Prior information root must be upper triangular");
    if(!fits(m,n,options.maximum_workspace_entries)||!fits(n,n,options.maximum_workspace_entries))
        throw std::length_error("D-optimal candidate or root workspace exceeds budget");
    const Vector dev=options.standard_deviations.size()==0?Vector::Ones(m):options.standard_deviations;
    const Vector scales=options.parameter_scales.size()==0?Vector::Ones(n):options.parameter_scales;
    const Matrix prior=prior_input.size()==0?Matrix::Identity(n,n):prior_input;
    DOptimalMeasurementResult result;History history;
    Vector prior_log;result.prior_log_determinant=logdet_root(prior,options.prior_root_exponent,prior_log);
    if(options.measurement_count==0){finalize_root(prior,options.prior_root_exponent,history,result,&prior_log);result.status=NumericalStatus::success;return result;}
    std::vector<AxisCandidate> axes;
    if(independent_axes(j,dev,scales,prior,axes)){
        solve_independent(prior,options.prior_root_exponent,axes,options,result);return result;
    }
    Matrix root,rows;int exponent=0;
    if(!normalize_dense(j,dev,scales,prior,options.prior_root_exponent,root,rows,exponent)){
        result.message="Candidate and prior roots have no resolved common numerical scale";return result;
    }
    std::vector<bool> used(static_cast<std::size_t>(m),false);ScoreWorkspace work;
    for(Index step=0;step<options.measurement_count;++step){
        Index selected=-1;
        if(step>0&&options.reuse_projected_scores)selected=projected_winner(root,rows,used,work,options,result);
        const bool projected=selected>=0;
        if(selected<0){
            if(!refresh(root,rows,used,work,result,options.reuse_projected_scores)){
                result.message="Direct candidate score exceeded numerical range";break;
            }
            selected=choose(work.scores,used,options.relative_score_tolerance);
        }
        if(selected<0){result.message="No remaining admissible candidate";break;}
        const auto score=work.scores[static_cast<std::size_t>(selected)];
        Matrix trial;std::vector<Rotation> rotations;
        if(!root_update(root,rows.col(selected),trial,rotations,root_check_log_gain(score))){
            result.message="Information root update or determinant-gain consistency check failed";break;
        }
        root=std::move(trial);used[static_cast<std::size_t>(selected)]=true;++result.factor_updates;
        if(projected)++result.verified_projected_selections;
        history.accept(selected,score,result);
        if(step+1<options.measurement_count&&options.reuse_projected_scores)
            if(!apply_rotations(work,rotations,used,result))work.projection_available=false;
    }
    finalize_root(root,exponent,history,result);
    if(static_cast<Index>(result.selected_indices.size())==options.measurement_count)result.status=NumericalStatus::success;
    return result;
}

} // namespace control_library
