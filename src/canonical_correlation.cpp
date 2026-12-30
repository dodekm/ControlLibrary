#include <control_library/canonical_correlation.hpp>
#include "quadratic_cost_accumulator.hpp"
#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <vector>

namespace control_library {
namespace {
using Index=Eigen::Index;
using Sum=detail::QuadraticCostAccumulator;
using Scaled=Sum::Scaled;
constexpr double eps=std::numeric_limits<double>::epsilon();
constexpr double inf=std::numeric_limits<double>::infinity();
Scaled split(double x){int e=0;const double f=std::frexp(x,&e);return {f,e};}
Scaled shift(Scaled a,int e){if(a.fraction!=0.)a.exponent+=e;return a;}
Scaled div(Scaled a,Scaled b){return shift(split(a.fraction/b.fraction),a.exponent-b.exponent);}
double val(Scaled a){return std::scalbn(a.fraction,a.exponent);}
void raw(Sum& s,double a,double b,double sign=1.){
    if(a!=0.&&b!=0.)s.add(Sum::split(a),Sum::split(b),sign,false);
}
constexpr int digits=std::numeric_limits<double>::digits;
constexpr int base=3*(std::numeric_limits<double>::min_exponent-digits+1-digits)-1;
constexpr int limit=3*std::numeric_limits<double>::max_exponent+3*std::numeric_limits<std::size_t>::digits+2;
constexpr int low=base+3*digits+1,high=limit-std::numeric_limits<std::size_t>::digits-16;
bool raw_scaled(Sum& s,Scaled a,Scaled b,double sign=1.){
    if(a.fraction==0.||b.fraction==0.)return true;
    const int e=a.exponent+b.exponent;if(e<low||e>high)return false;
    auto fa=Sum::split(a.fraction),fb=Sum::split(b.fraction);fa.exponent+=a.exponent;fb.exponent+=b.exponent;
    s.add(fa,fb,sign,false);return true;
}
Scaled difference(double a,double b){
    const double d=a-b;
    if(std::isfinite(d))return split(d);
    Sum s;raw(s,a,1.);raw(s,b,1.,-1.);return s.finish_scaled();
}
Scaled scaled_difference(double a,double b,double scale){
    return div(difference(a,b),split(scale));
}
bool odd_binary64(double x){
    std::uint64_t bits{};static_assert(sizeof(bits)==sizeof(x),"binary64 required");
    std::memcpy(&bits,&x,sizeof(bits));return (bits&1U)!=0;
}
struct Center {double high{};Scaled tail;};
std::optional<Center> exact_mean(const Eigen::Ref<const Vector>& a){
    const double count=static_cast<double>(a.size());Sum total;
    for(Index i=0;i<a.size();++i)raw(total,a(i),1.);
    auto t=total;const auto ideal=div(t.finish_scaled(),split(count));
    double high_part=val(ideal);
    if(!std::isfinite(high_part))high_part=std::copysign(std::numeric_limits<double>::max(),ideal.fraction);
    // Compare the exact product remainder at adjacent *physical* mean
    // midpoints. This also handles a subnormal rounded mean rather than
    // double-rounding its scaled significand.
    for(int attempt=0;attempt<5;++attempt){
        auto remainder=total;raw(remainder,high_part,count,-1.);
        auto c=remainder;const auto r=c.finish_scaled();
        if(r.fraction==0.)return Center{high_part,{}};
        const bool positive=r.fraction>0.;
        const double next=std::nextafter(high_part,positive?inf:-inf);
        if(!std::isfinite(next))return Center{high_part,div(r,split(count))};
        const double step=next-high_part;
        auto midpoint=remainder;raw(midpoint,step,count,-.5);
        const double sign=midpoint.finish_scaled().fraction;
        if((positive?sign>0.:sign<0.)||(sign==0.&&odd_binary64(high_part))){high_part=next;continue;}
        return Center{high_part,div(r,split(count))};
    }
    return std::nullopt;
}
template<class Derived> bool ordinary_range(const Eigen::MatrixBase<Derived>& x){
    constexpr double lo=0x1p-200,hi=0x1p200;
    return((x.array()==0.)||((x.array().abs()>=lo)&&(x.array().abs()<=hi))).all();
}
Center ordinary_center(const Eigen::Ref<const Vector>& a,bool& resolved){
    const double minimum=a.minCoeff(),maximum=a.maxCoeff();
    if(minimum==maximum){resolved=true;return {minimum,{}};}
    // Compensated raw sum plus product remainder preserves a center
    // below the physical high part. Severe mean cancellation or a
    // nearly constant high-offset column instead uses exact products.
    double sum=0.,correction=0.,magnitude=0.;
    for(Index i=0;i<a.size();++i){
        const double x=a(i),next=sum+x;
        correction+=(std::abs(sum)>=std::abs(x))?(sum-next)+x:(x-next)+sum;
        sum=next;magnitude+=std::abs(x);
    }
    const double peak=std::max(std::abs(minimum),std::abs(maximum));
    if(maximum-minimum<1e-4*peak||std::abs(sum+correction)<1e-4*magnitude){
        resolved=false;return {};
    }
    const double n=static_cast<double>(a.size()),mean=(sum+correction)/n;
    const double remainder=std::fma(-n,mean,sum)+correction;
    resolved=std::isfinite(mean)&&std::isfinite(remainder);
    return {mean,div(split(remainder),split(n))};
}
bool take(std::size_t& total,std::size_t cap,Index rows,Index cols){
    if(rows<0||cols<0||total>cap)return false;
    const auto left=cap-total;
    if(cols!=0&&static_cast<std::size_t>(rows)>left/static_cast<std::size_t>(cols))return false;
    total+=static_cast<std::size_t>(rows)*static_cast<std::size_t>(cols);return true;
}
bool positive_finite(double x){return std::isfinite(x)&&x>0.&&x<1.;}
bool nonnegative_relative(double x){return std::isfinite(x)&&x>=0.&&x<1.;}
bool strictly_above(double s,double cutoff,double leading){
    if(s==0.)return false;
    const double product=cutoff*leading;
    if(s!=product)return s>product;
    // The rounded product is an alias at the boundary. All represented
    // factors are normalized by the common exponent and the numerical
    // cutoff has a positive dimension roundoff floor.
    return std::fma(-cutoff,leading,s)>0.;
}
Index rank(const Vector& s,double cutoff){
    if(s.size()==0||s(0)==0.)return 0;
    Index k=0;while(k<s.size()&&strictly_above(s(k),cutoff,s(0)))++k;return k;
}
struct Prepared {Matrix thin;};
std::optional<Prepared> prepare(const Matrix& x,bool centered,CanonicalCorrelationSide& r){
    const Index m=x.rows(),p=x.cols(),rows=m-(centered?1:0);
    const bool ordinary=ordinary_range(x)&&ordinary_range(r.variable_scales);
    std::vector<Scaled> tails(static_cast<std::size_t>(p));
    r.center.resize(p);r.scaled_center_offset=Vector::Zero(p);
    for(Index j=0;j<p;++j){
        if(!centered){r.center(j)=0.;continue;}
        const auto col=x.col(j);
        if(col.minCoeff()==col.maxCoeff()){r.center(j)=col(0);continue;}
        bool resolved=false;Center c;
        if(ordinary)c=ordinary_center(col,resolved);
        if(!resolved){
            const auto v=exact_mean(col);if(!v)return std::nullopt;
            c=*v;++r.exact_center_columns;
        }
        r.center(j)=c.high;tails[static_cast<std::size_t>(j)]=c.tail;
    }
    Matrix b(rows,p);Vector first=Vector::Zero(p);
    int exponent=std::numeric_limits<int>::min();
    if(ordinary){
        for(Index j=0;j<p;++j){
            b.col(j)=(x.col(j).tail(rows).array()-r.center(j))/r.variable_scales(j);
            if(centered)first(j)=(x(0,j)-r.center(j))/r.variable_scales(j);
        }
        if(!b.allFinite()||!first.allFinite())return std::nullopt;
        double peak=std::max(rows?b.cwiseAbs().maxCoeff():0.,first.cwiseAbs().maxCoeff());
        if(peak!=0.)exponent=split(peak).exponent;
        for(Index j=0;j<p;++j){
            const auto z=div(tails[static_cast<std::size_t>(j)],split(r.variable_scales(j)));
            if(z.fraction!=0.)exponent=std::max(exponent,z.exponent);
        }
        if(exponent==std::numeric_limits<int>::min())exponent=0;
        const double factor=std::scalbn(1.,-exponent);
        b*=factor;first*=factor;
    }else{
        for(Index j=0;j<p;++j){
            for(Index i=0;i<m;++i){
                const auto z=scaled_difference(x(i,j),r.center(j),r.variable_scales(j));
                if(z.fraction!=0.)exponent=std::max(exponent,z.exponent);
            }
            const auto z=div(tails[static_cast<std::size_t>(j)],split(r.variable_scales(j)));
            if(z.fraction!=0.)exponent=std::max(exponent,z.exponent);
        }
        if(exponent==std::numeric_limits<int>::min())exponent=0;
        for(Index j=0;j<p;++j)for(Index i=0;i<m;++i){
            const auto z=scaled_difference(x(i,j),r.center(j),r.variable_scales(j));
            const double v=val(shift(z,-exponent));
            if(z.fraction!=0.&&v==0.)++r.lost_scaled_entries;
            if(centered&&i==0)first(j)=v;
            else b(i-(centered?1:0),j)=v;
        }
    }
    r.data_exponent=exponent;
    for(Index j=0;j<p;++j){
        const auto z=shift(div(tails[static_cast<std::size_t>(j)],split(r.variable_scales(j))),-exponent);
        r.scaled_center_offset(j)=val(z);
        if(z.fraction!=0.&&r.scaled_center_offset(j)==0.)++r.lost_scaled_entries;
    }
    if(r.lost_scaled_entries!=0||!b.allFinite()||!r.scaled_center_offset.allFinite())return std::nullopt;
    if(centered&&rows>0){
        // Householder mapping ones/sqrt(m) to -e0. The remaining rows
        // are orthonormal contrasts spanning the sample-mean-free space.
        // For y=(x-center_high)/scale/2^exponent, sum(y)=m*center_offset.
        const double n=static_cast<double>(m),q=std::sqrt(n);
        const Vector correction=(n*r.scaled_center_offset+q*first)/(n+q);
        b.rowwise()-=correction.transpose();
    }
    if(!b.allFinite())return std::nullopt;
    return Prepared{std::move(b)};
}


template<class Derived> double diagnostic_norm(const Eigen::MatrixBase<Derived>& expression){
    // Evaluate a lazy matrix product exactly once. Eigen's stable
    // reduction can repeatedly evaluate blocks of a product expression.
    // The ordinary squared norm is safe for the bounded exponent window;
    // take the stable route only when a squared diagnostic may lose range.
    const typename Derived::PlainObject value=expression;
    if(value.size()==0)return 0.;
    const double peak=value.cwiseAbs().maxCoeff();
    if(!std::isfinite(peak))return inf;
    if(peak==0.)return 0.;
    const int e=split(peak).exponent;
    return e> -450&&e<450?value.norm():value.stableNorm();
}
struct Basis {Matrix q,transform;};
std::optional<Basis> checked_basis(const Matrix& b,CanonicalCorrelationSide& side,
    const CanonicalCorrelationOptions& o){
    const Index m=b.rows(),n=b.cols(),d=std::min(m,n);
    if(d==0||b.isZero(0.)){
        side.numerical_rank=0;side.basis_orthogonality_error=0.;side.basis_map_error=0.;
        return Basis{Matrix(m,0),Matrix(n,0)};
    }
    const auto verify_basis=[&](const Matrix& q,const Matrix& t){
        if(!q.allFinite()||!t.allFinite())return false;
        const double ortho=diagnostic_norm(q.transpose()*q-Matrix::Identity(q.cols(),q.cols()));
        if(!std::isfinite(ortho)||ortho>o.verification_tolerance)return false;
        side.basis_orthogonality_error=ortho;return true;
    };
    if(o.prefer_qr&&m>=n){
        ++side.qr_factorizations;
        Eigen::ColPivHouseholderQR<Matrix> qr(b);
        const Matrix r=qr.matrixR().topLeftCorner(n,n).triangularView<Eigen::Upper>();
        if(r.allFinite()&&(r.diagonal().array()!=0.).all()){
            const Matrix inverse=r.triangularView<Eigen::Upper>().solve(Matrix::Identity(n,n));
            const double condition=diagnostic_norm(r)*diagnostic_norm(inverse);
            side.qr_condition_estimate=condition;
            // Frobenius-product upper estimate for cond2(R); keep a
            // wide separation from the requested numerical rank cutoff.
            if(inverse.allFinite()&&std::isfinite(condition)&&condition<=o.maximum_qr_condition&&
                8.*side.effective_relative_rank_tolerance*condition<1.){
                Matrix t=qr.colsPermutation()*inverse;
                // The actual weight map forms the observation basis.
                // Its scatter must verify independently of the QR rank
                // screen. No matrix of normal equations is formed.
                Matrix q=b*t;
                if(verify_basis(q,t)){
                    side.numerical_rank=n;side.used_qr=true;
                    side.basis_map_error=0.;return Basis{std::move(q),std::move(t)};
                }
            }
        }
    }
    ++side.svd_factorizations;
    Eigen::JacobiSVD<Matrix> svd(b,Eigen::ComputeThinU|Eigen::ComputeThinV);
    if(svd.info()!=Eigen::Success||!svd.singularValues().allFinite()||!svd.matrixU().allFinite()||!svd.matrixV().allFinite())
        return std::nullopt;
    const auto s=svd.singularValues();const Index k=rank(s,side.effective_relative_rank_tolerance);
    Matrix q=svd.matrixU().leftCols(k),t=svd.matrixV().leftCols(k);
    for(Index j=0;j<k;++j)t.col(j)/=s(j);
    if(!verify_basis(q,t))return std::nullopt;
    const double map=diagnostic_norm(b*t-q);
    if(!std::isfinite(map)||map>o.verification_tolerance)return std::nullopt;
    side.numerical_rank=k;side.basis_map_error=map;
    return Basis{std::move(q),std::move(t)};
}
Matrix original_scores(const Matrix& compact,bool centered,Index rows){
    if(!centered)return compact;
    Matrix out(rows,compact.cols());
    if(compact.cols()==0)return out;
    const Eigen::RowVectorXd total=compact.colwise().sum();
    const double n=static_cast<double>(rows),q=std::sqrt(n);
    out.row(0)=-total/q;
    out.bottomRows(rows-1)=compact.rowwise()-total/(n+q);
    return out;
}
void physical_weights(CanonicalCorrelationSide& side){
    Matrix weights(side.dimension,side.normalized_weights.cols());bool available=true;
    for(Index j=0;j<weights.cols();++j)for(Index i=0;i<weights.rows();++i){
        const auto v=shift(div(split(side.normalized_weights(i,j)),split(side.variable_scales(i))),-side.data_exponent);
        weights(i,j)=val(v);if(!std::isfinite(weights(i,j))||(v.fraction!=0.&&weights(i,j)==0.))available=false;
    }
    side.physical_weights_available=available;
    if(available)side.physical_weights=std::move(weights);
}
template<class Emit> std::optional<double> physical_reduce(Emit emit,bool reject_lost_nonzero=false){
    int lo=std::numeric_limits<int>::max(),hi=std::numeric_limits<int>::min();
    emit([&](Scaled a,Scaled b,Scaled c){
        if(a.fraction==0.||b.fraction==0.||c.fraction==0.)return;
        const int e=a.exponent+b.exponent+c.exponent;lo=std::min(lo,e);hi=std::max(hi,e);
    });
    if(lo>hi)return 0.;
    const int min_shift=hi-high,max_shift=lo-low;
    if(min_shift>max_shift)return std::nullopt;
    const int exponent=std::min(std::max(0,min_shift),max_shift);Sum total;
    emit([&](Scaled a,Scaled b,Scaled c){
        if(a.fraction==0.||b.fraction==0.||c.fraction==0.)return;
        auto fa=Sum::split(a.fraction),fb=Sum::split(b.fraction);
        fa.exponent+=a.exponent+c.exponent-exponent;fb.exponent+=b.exponent;
        total.add(fa,fb,c.fraction,false);
    });
    auto copy=total;const auto exact=copy.finish_scaled();
    if(exact.fraction==0.)return 0.;
    const auto checked=[&](double v)->std::optional<double>{
        if(!std::isfinite(v)||(reject_lost_nonzero&&v==0.))return std::nullopt;
        return v;
    };
    if(exponent==0)return checked(total.finish());
    double x=val(shift(exact,exponent));
    if(!std::isfinite(x))return std::nullopt;
    if(std::isnormal(x))return checked(x);
    // A scaled significand followed by a physical subnormal rounding
    // can round twice. Check the rebased exact physical midpoint.
    for(int attempt=0;attempt<5;++attempt){
        auto remainder=total;
        if(!raw_scaled(remainder,shift(split(x),-exponent),split(1.),-1.))return std::nullopt;
        auto c=remainder;const double direction=c.finish_scaled().fraction;
        if(direction==0.)return checked(x);
        const double next=std::nextafter(x,direction>0.?inf:-inf);
        if(!std::isfinite(next))return std::nullopt;
        auto midpoint=remainder;
        if(!raw_scaled(midpoint,shift(split(next-x),-exponent),split(.5),-1.))return std::nullopt;
        const double sign=midpoint.finish_scaled().fraction;
        if((direction>0.?sign>0.:sign<0.)||(sign==0.&&odd_binary64(x))){x=next;continue;}
        return checked(x);
    }
    return std::nullopt;
}
// Exact two-term original physical difference before rounded scaling.
// A large x-center can round away a nonzero center contribution even
// though that contribution matters after projecting opposing variables.
bool projected_parts(double x,double center,double scale,int exponent,
    double offset,std::vector<Scaled>& out){
    Sum difference;raw(difference,x,1.);raw(difference,center,1.,-1.);
    out.clear();
    constexpr std::size_t cap=static_cast<std::size_t>((limit-base)/(digits-1)+4);
    for(std::size_t i=0;i<cap;++i){
        auto copy=difference;const auto part=copy.finish_scaled();
        if(part.fraction==0.){
            if(offset!=0.)out.push_back(split(-offset));
            return true;
        }
        out.push_back(shift(div(part,split(scale)),-exponent));
        if(!raw_scaled(difference,part,split(1.),-1.))return false;
    }
    return false;
}

// Under a shared non-power-of-two variable scale, the products must
// cancel *before* rounding division by that scale. Compare the exact
// original numerator to adjacent physical-score midpoints, including
// half a minimum subnormal and the conceptual next value above max.
// This helper is selected only in round-to-nearest mode.
std::optional<double> common_scale_projection(const CanonicalCorrelationSide& side,
    const Vector& x,Index k){
    Sum total;
    for(Index j=0;j<side.dimension;++j)raw(total,x(j),side.normalized_weights(j,k));
    auto copy=total;const auto numerator=copy.finish_scaled();
    if(numerator.fraction==0.)return 0.;
    const auto scale=split(side.variable_scales(0));
    const auto estimate=shift(div(numerator,scale),-side.data_exponent);
    // The normalized significand roundings have relative error <4u.
    // These distant exponent bounds therefore cannot straddle a physical
    // rounding boundary; the near endpoints are checked exactly below.
    constexpr int min_subnormal=std::numeric_limits<double>::min_exponent-digits;
    constexpr int max_exponent=std::numeric_limits<double>::max_exponent;
    if(estimate.exponent<min_subnormal-1||estimate.exponent>max_exponent+1)
        return std::nullopt;
    double candidate=val(estimate);
    if(!std::isfinite(candidate))
        candidate=std::copysign(std::numeric_limits<double>::max(),estimate.fraction);
    const auto checked=[](double z)->std::optional<double>{
        // Unlike exact zero, a nonzero score rounded to zero is outside
        // the represented score range under the existing public policy.
        if(z==0.)return std::nullopt;
        return z;
    };
    // One scale division of an already rounded 53-bit numerator can be
    // a few adjacent binary64 values from the nearest exact quotient.
    // A fixed bounded search checks the actual represented products and
    // never materializes scale*2^e or a possibly unrepresentable numerator.
    for(int attempt=0;attempt<16;++attempt){
        auto remainder=total;
        if(!raw_scaled(remainder,shift(split(candidate),side.data_exponent),scale,-1.))
            return std::nullopt;
        auto c=remainder;const double direction=c.finish_scaled().fraction;
        if(direction==0.)return checked(candidate);
        const bool positive=direction>0.;
        const double next=std::nextafter(candidate,positive?inf:-inf);
        // At +/- max, use the outward spacing to the conceptual 2^1024,
        // equal to the inward finite spacing. The overflow tie rounds out.
        const double step=std::isfinite(next)?next-candidate:
            candidate-std::nextafter(candidate,0.);
        auto midpoint=remainder;
        if(!raw_scaled(midpoint,shift(split(step),side.data_exponent),scale,-.5))
            return std::nullopt;
        const double sign=midpoint.finish_scaled().fraction;
        if((positive?sign>0.:sign<0.)||(sign==0.&&odd_binary64(candidate))){
            if(!std::isfinite(next))return std::nullopt;
            candidate=next;continue;
        }
        return checked(candidate);
    }
    return std::nullopt;
}

bool valid_side(const CanonicalCorrelationSide& s,Index order){
    return s.dimension>0&&s.normalized_weights.rows()==s.dimension&&s.normalized_weights.cols()==order&&
        s.variable_scales.size()==s.dimension&&s.center.size()==s.dimension&&s.scaled_center_offset.size()==s.dimension&&
        s.normalized_weights.allFinite()&&s.variable_scales.allFinite()&&(s.variable_scales.array()>0.).all()&&
        s.center.allFinite()&&s.scaled_center_offset.allFinite()&&s.data_exponent> -4096&&s.data_exponent<4096;
}
Vector project(const CanonicalCorrelationResult& r,const CanonicalCorrelationSide& side,const Vector& x){
    if(!r.complete()||!valid_side(side,r.retained_order)||x.size()!=side.dimension||!x.allFinite())
        throw std::invalid_argument("Invalid CCA fit or physical observation");
    if(r.retained_order==0)return Vector(0);
    Vector delta(side.dimension);bool ordinary=true;
    for(Index j=0;j<side.dimension;++j){
        const double factor=std::scalbn(side.variable_scales(j),side.data_exponent);
        const double d=x(j)-side.center(j);
        if(std::isnormal(factor)&&std::isfinite(d)){
            const double v=d/factor;
            if(std::isnormal(v)||(v==0.&&d==0.)){delta(j)=v;continue;}
        }
        const auto v=shift(scaled_difference(x(j),side.center(j),side.variable_scales(j)),-side.data_exponent);
        delta(j)=val(v);
        if(!std::isfinite(delta(j))||(!std::isnormal(delta(j))&&v.fraction!=0.))ordinary=false;
    }
    Vector score=Vector::Zero(r.retained_order),forward=Vector::Constant(r.retained_order,inf);
    if(ordinary){
        const Vector normalized=delta-side.scaled_center_offset;
        score.noalias()=side.normalized_weights.transpose()*normalized;
        forward.noalias()=side.normalized_weights.cwiseAbs().transpose()*(delta.cwiseAbs()+side.scaled_center_offset.cwiseAbs());
    }
    const double allowance=32.*eps*(static_cast<double>(side.dimension)+8.);
    std::vector<std::vector<Scaled>> terms;
    bool shared_scale_checked=false,shared_scale=false;
    for(Index k=0;k<r.retained_order;++k){
        if(ordinary&&std::isnormal(score(k))&&std::isnormal(forward(k))&&std::abs(score(k))>allowance*forward(k))continue;
        if(!shared_scale_checked){
            shared_scale_checked=true;
            const double scale=side.variable_scales(0);
            shared_scale=!r.centered&&std::fegetround()==FE_TONEAREST&&split(scale).fraction!=.5&&
                (side.variable_scales.array()==scale).all()&&(side.center.array()==0.).all()&&
                (side.scaled_center_offset.array()==0.).all();
        }
        if(shared_scale){
            const auto z=common_scale_projection(side,x,k);
            if(!z)throw std::overflow_error("CCA score outside represented range");
            score(k)=*z;continue;
        }
        if(terms.empty()){
            terms.resize(static_cast<std::size_t>(side.dimension));
            for(Index j=0;j<side.dimension;++j)
                if(!projected_parts(x(j),side.center(j),side.variable_scales(j),side.data_exponent,
                    side.scaled_center_offset(j),terms[static_cast<std::size_t>(j)]))
                    throw std::overflow_error("CCA original difference could not be resolved");
        }
        const auto z=physical_reduce([&](auto emit){
            for(Index j=0;j<side.dimension;++j)
                for(const auto a:terms[static_cast<std::size_t>(j)])emit(a,split(side.normalized_weights(j,k)),split(1.));
        },true);
        if(!z)throw std::overflow_error("CCA score outside represented range");
        score(k)=*z;
    }
    if(!score.allFinite())throw std::overflow_error("CCA scores outside range");
    return score;
}
} // namespace

CanonicalCorrelationResult canonical_correlation_analysis(const Matrix& x,const Matrix& y,const CanonicalCorrelationOptions& o){
    const Index m=x.rows(),p=x.cols(),q=y.cols();
    const auto scales_ok=[](const Vector& d,Index size){return d.size()==0||
        (d.size()==size&&d.allFinite()&&(d.array()>0.).all());};
    if(m<=0||p<=0||q<=0||y.rows()!=m||!x.allFinite()||!y.allFinite()||!scales_ok(o.x_scales,p)||!scales_ok(o.y_scales,q)||
        o.order<0||o.order>std::min(p,q)||!nonnegative_relative(o.relative_rank_tolerance)||
        !nonnegative_relative(o.correlation_cluster_tolerance)||!std::isfinite(o.maximum_qr_condition)||o.maximum_qr_condition<1.||
        !positive_finite(o.verification_tolerance))throw std::invalid_argument("Invalid paired CCA input or options");
    CanonicalCorrelationResult r;r.sample_count=m;r.working_rows=m-(o.center?1:0);r.centered=o.center;
    const Index rows=r.working_rows,dx=std::min(rows,p),dy=std::min(rows,q),d=std::min(dx,dy),kmax=o.order==0?d:std::min(o.order,d);
    std::size_t entries=0,cap=o.maximum_workspace_entries;
    // Preflight tracked data, thin side basis/transform and QR/SVD
    // work matrices, cross basis, retained maps and optional scores.
    for(const Index dim:{p,q}){
        const Index dr=std::min(rows,dim);
        if(!take(entries,cap,rows,dim)||!take(entries,cap,rows,dr)||!take(entries,cap,rows,dr)||
            !take(entries,cap,dim,dr)||!take(entries,cap,dr,dr)||!take(entries,cap,dr,dr)||
            !take(entries,cap,dim,kmax)||!take(entries,cap,dim,kmax)||!take(entries,cap,rows,kmax)||
            !take(entries,cap,dim,12)||(o.include_training_scores&&!take(entries,cap,m,kmax)))
            throw std::length_error("CCA side workspace exceeds entry limit");
    }
    if(!take(entries,cap,dx,dy)||!take(entries,cap,dx,d)||!take(entries,cap,dy,d)||!take(entries,cap,kmax,kmax)||
        !take(entries,cap,kmax,kmax))throw std::length_error("CCA cross workspace exceeds entry limit");
    r.tracked_workspace_entries=entries;
    auto init=[&](CanonicalCorrelationSide& side,const Vector& scales,Index dim){
        side.dimension=dim;side.variable_scales=scales.size()?scales:Vector::Ones(dim);
        side.effective_relative_rank_tolerance=std::max(o.relative_rank_tolerance,
            std::min(.99,8.*eps*(static_cast<double>(std::max(m,dim))+1.)));
    };
    init(r.x,o.x_scales,p);init(r.y,o.y_scales,q);
    auto fail=[&](NumericalStatus status,const char* message){
        r.status=status;r.message=message;r.retained_order=0;
        r.x.normalized_weights.resize(p,0);r.y.normalized_weights.resize(q,0);
        r.x.physical_weights.resize(0,0);r.y.physical_weights.resize(0,0);
        r.x.training_scores.resize(0,0);r.y.training_scores.resize(0,0);
        r.x.physical_weights_available=false;r.y.physical_weights_available=false;
        return std::move(r);
    };
    const auto bx=prepare(x,o.center,r.x),by=prepare(y,o.center,r.y);
    if(!bx||!by)return fail(NumericalStatus::numerical_failure,"CCA centered normalized data could not be represented");
    auto fx=checked_basis(bx->thin,r.x,o),fy=checked_basis(by->thin,r.y,o);
    if(!fx||!fy)return fail(NumericalStatus::numerical_failure,"CCA side rank/weight basis could not be verified");
    const Index nx=r.x.numerical_rank,ny=r.y.numerical_rank,n=std::min(nx,ny);
    r.minimum_shared_dimensions=nx>rows-ny?nx-(rows-ny):0;
    Matrix weights_x(p,0),weights_y(q,0),scores_x(rows,0),scores_y(rows,0);
    if(n==0){
        r.correlations.resize(0);
        if(o.order>0)return fail(NumericalStatus::tolerance_not_met,"CCA requested pairs exceed resolved side ranks");
        r.x_score_orthogonality_error=0.;r.y_score_orthogonality_error=0.;r.cross_diagonal_error=0.;r.maximum_weight_map_error=0.;
    }else{
        const Matrix cross=fx->q.transpose()*fy->q;
        ++r.cross_svd_factorizations;
        Eigen::JacobiSVD<Matrix> svd(cross,Eigen::ComputeThinU|Eigen::ComputeThinV);
        if(svd.info()!=Eigen::Success||!svd.singularValues().allFinite()||!svd.matrixU().allFinite()||!svd.matrixV().allFinite())
            return fail(NumericalStatus::numerical_failure,"CCA cross-subspace SVD failed");
        r.correlations=svd.singularValues();
        r.maximum_correlation_overshoot=std::max(0.,r.correlations(0)-1.);
        if(r.maximum_correlation_overshoot>o.verification_tolerance)
            return fail(NumericalStatus::numerical_failure,"CCA computed correlation exceeds verified unit interval");
        r.correlations=r.correlations.cwiseMin(1.);
        const Index k=o.order==0?n:o.order;
        if(k>n)return fail(NumericalStatus::tolerance_not_met,"CCA requested pairs exceed resolved side ranks");
        r.split_cluster=k>0&&k<n&&r.correlations(k-1)-r.correlations(k)<=o.correlation_cluster_tolerance;
        if(r.split_cluster)return fail(NumericalStatus::tolerance_not_met,"CCA requested cutoff divides unresolved correlation cluster");
        const auto u=svd.matrixU().leftCols(k),v=svd.matrixV().leftCols(k);
        weights_x=fx->transform*u;weights_y=fy->transform*v;
        scores_x=bx->thin*weights_x;scores_y=by->thin*weights_y;
        if(!weights_x.allFinite()||!weights_y.allFinite()||!scores_x.allFinite()||!scores_y.allFinite())
            return fail(NumericalStatus::numerical_failure,"CCA retained canonical weight map outside range");
        const double ox=diagnostic_norm(scores_x.transpose()*scores_x-Matrix::Identity(k,k));
        const double oy=diagnostic_norm(scores_y.transpose()*scores_y-Matrix::Identity(k,k));
        Matrix cs=scores_x.transpose()*scores_y;cs.diagonal()-=r.correlations.head(k);
        const double ce=diagnostic_norm(cs),me=std::max(diagnostic_norm(scores_x-fx->q*u),diagnostic_norm(scores_y-fy->q*v));
        if(!std::isfinite(ox)||!std::isfinite(oy)||!std::isfinite(ce)||!std::isfinite(me)||
            std::max({ox,oy,ce,me})>o.verification_tolerance)
            return fail(NumericalStatus::numerical_failure,"CCA actual canonical score verification failed");
        r.x_score_orthogonality_error=ox;r.y_score_orthogonality_error=oy;r.cross_diagonal_error=ce;r.maximum_weight_map_error=me;
        r.retained_order=k;
    }
    r.x.normalized_weights=std::move(weights_x);r.y.normalized_weights=std::move(weights_y);
    physical_weights(r.x);physical_weights(r.y);
    if(o.include_training_scores){
        r.x.training_scores=original_scores(scores_x,o.center,m);
        r.y.training_scores=original_scores(scores_y,o.center,m);
        if(!r.x.training_scores.allFinite()||!r.y.training_scores.allFinite())
            return fail(NumericalStatus::numerical_failure,"CCA original-row scores outside range");
        if(r.retained_order>0){
            const auto k=r.retained_order;
            // Verify the published original-row variates independently
            // of the compact contrast-space score checks.
            const double ox=diagnostic_norm(r.x.training_scores.transpose()*r.x.training_scores-Matrix::Identity(k,k));
            const double oy=diagnostic_norm(r.y.training_scores.transpose()*r.y.training_scores-Matrix::Identity(k,k));
            Matrix cs=r.x.training_scores.transpose()*r.y.training_scores;cs.diagonal()-=r.correlations.head(k);
            const double ce=diagnostic_norm(cs);
            const double mu=o.center?std::max(diagnostic_norm(r.x.training_scores.colwise().sum()),
                diagnostic_norm(r.y.training_scores.colwise().sum()))/std::sqrt(static_cast<double>(m)):0.;
            if(!std::isfinite(ox)||!std::isfinite(oy)||!std::isfinite(ce)||!std::isfinite(mu)||
                std::max({ox,oy,ce,mu})>o.verification_tolerance)
                return fail(NumericalStatus::numerical_failure,"CCA original-row score verification failed");
            r.x_score_orthogonality_error=std::max(r.x_score_orthogonality_error,ox);
            r.y_score_orthogonality_error=std::max(r.y_score_orthogonality_error,oy);
            r.cross_diagonal_error=std::max(r.cross_diagonal_error,ce);r.training_mean_error=mu;
        }
    }
    r.status=NumericalStatus::success;r.message="Verified finite-sample canonical correlations and maps";
    return r;
}
Vector project_canonical_x(const CanonicalCorrelationResult& r,const Vector& x){return project(r,r.x,x);}
Vector project_canonical_y(const CanonicalCorrelationResult& r,const Vector& y){return project(r,r.y,y);}
} // namespace control_library
