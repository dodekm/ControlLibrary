#include <control_library/simpls_regression.hpp>
#include "quadratic_cost_accumulator.hpp"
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
// Ordered FastTwoSum gives the exact residual of a finite binary64
// addition in nearest-even with gradual underflow. Commit at most two
// represented terms only if the entire column has that exact sum;
// a third component or nonfinite intermediate requires the original
// whole-column integer reduction, never a partial rounded total.
double center_addition_error(double a,double b,double sum){
    return std::abs(a)>=std::abs(b)?b-(sum-a):a-(sum-b);
}
bool compressed_center_total(const Eigen::Ref<const Vector>& a,Sum& total){
    double hi=0.,lo=0.;
    for(Index i=0;i<a.size();++i){
        const double v=a(i);if(v==0.)continue;
        const double next=hi+v;
        if(!std::isfinite(next))return false;
        const double error=center_addition_error(hi,v,next);
        if(error!=0.){
            const double tail=lo+error;
            if(!std::isfinite(error)||!std::isfinite(tail)||center_addition_error(lo,error,tail)!=0.)return false;
            lo=tail;
        }
        hi=next;
    }
    raw(total,hi,1.);raw(total,lo,1.);
    return true;
}
std::optional<Center> exact_mean(const Eigen::Ref<const Vector>& a){
    const double count=static_cast<double>(a.size());Sum total;
    if(a.size()<16||std::fegetround()!=FE_TONEAREST||!compressed_center_total(a,total))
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
struct Prepared {Matrix thin;};
std::optional<Prepared> prepare(const Matrix& x,bool centered,SIMPLSCoordinateMap& r){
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

Scaled multiply(Scaled a,Scaled b){return shift(split(a.fraction*b.fraction),a.exponent+b.exponent);}
template<class A,class B> Scaled raw_dot(const Eigen::MatrixBase<A>& a,const Eigen::MatrixBase<B>& b){
    Sum s;for(Index i=0;i<a.size();++i)raw(s,a(i),b(i));return s.finish_scaled();
}
struct Cross {Matrix normalized;Vector xnorm,ynorm;};
std::optional<Cross> cross_matrix(const Matrix& x,const Matrix& y,SIMPLSResult& r){
    const Index p=x.cols(),q=y.cols();Cross c;
    c.xnorm.resize(p);c.ynorm.resize(q);
    for(Index j=0;j<p;++j)c.xnorm(j)=diagnostic_norm(x.col(j));
    for(Index j=0;j<q;++j)c.ynorm(j)=diagnostic_norm(y.col(j));
    const Matrix ordinary=x.transpose()*y;
    std::vector<Scaled> values(static_cast<std::size_t>(p)*static_cast<std::size_t>(q));
    int exponent=std::numeric_limits<int>::min();const double allowance=32.*eps*(static_cast<double>(x.rows())+8.);
    for(Index j=0;j<q;++j)for(Index i=0;i<p;++i){
        const double a=ordinary(i,j),threshold=allowance*c.xnorm(i)*c.ynorm(j);
        Scaled v;
        if(std::isnormal(a)&&std::isnormal(threshold)&&std::abs(a)>threshold){
            v=split(a);++r.screened_cross_entries;
        }else if(c.xnorm(i)==0.||c.ynorm(j)==0.){
            ++r.screened_cross_entries;
        }else{
            v=raw_dot(x.col(i),y.col(j));++r.exact_cross_entries;
        }
        values[static_cast<std::size_t>(i)+static_cast<std::size_t>(j)*static_cast<std::size_t>(p)]=v;
        if(v.fraction!=0.)exponent=std::max(exponent,v.exponent);
    }
    if(exponent==std::numeric_limits<int>::min())exponent=0;
    r.cross_exponent=exponent;c.normalized.resize(p,q);
    for(Index j=0;j<q;++j)for(Index i=0;i<p;++i){
        const auto v=values[static_cast<std::size_t>(i)+static_cast<std::size_t>(j)*static_cast<std::size_t>(p)];
        c.normalized(i,j)=val(shift(v,-exponent));
        if(v.fraction!=0.&&c.normalized(i,j)==0.)++r.lost_cross_entries;
    }
    if(r.lost_cross_entries!=0||!c.normalized.allFinite())return std::nullopt;
    return c;
}
std::optional<Vector> loading(const Matrix& x,const Vector& score,const Vector& norms){
    Vector out=x.transpose()*score;
    const double allowance=32.*eps*(static_cast<double>(x.rows())+8.)*diagnostic_norm(score);
    for(Index j=0;j<x.cols();++j){
        const double threshold=allowance*norms(j);
        if(std::isnormal(out(j))&&std::isnormal(threshold)&&std::abs(out(j))>threshold)continue;
        if(norms(j)==0.)continue;
        Sum sum;for(Index i=0;i<x.rows();++i)raw(sum,x(i,j),score(i));
        auto copy=sum;out(j)=copy.finish();
        if(out(j)==0.&&sum.finish_scaled().fraction!=0.)return std::nullopt;
    }
    if(!out.allFinite())return std::nullopt;
    return out;
}
struct Direction {Vector vector;double first{},second{};};
std::optional<Direction> direction(const Matrix& c,SIMPLSResult& r,const SIMPLSOptions& o,bool& budget){
    if(c.cols()==1){
        const double n=diagnostic_norm(c.col(0));
        if(!std::isfinite(n))return std::nullopt;
        Vector v=Vector::Zero(c.rows());if(n>0.)v=c.col(0)/n;
        return Direction{std::move(v),n,0.};
    }
    if(r.cross_factorizations==o.maximum_cross_factorizations){budget=true;return std::nullopt;}
    ++r.cross_factorizations;
    Eigen::JacobiSVD<Matrix> svd(c,Eigen::ComputeThinU);
    if(svd.info()!=Eigen::Success||!svd.singularValues().allFinite()||!svd.matrixU().allFinite())return std::nullopt;
    const auto& s=svd.singularValues();
    return Direction{svd.matrixU().col(0),s(0),s.size()>1?s(1):0.};
}
std::optional<Matrix> coefficient_map(const Matrix& w,const Matrix& q){
    if(w.cols()==0)return Matrix::Zero(w.rows(),q.rows());
    Matrix b=w*q.transpose();
    const Matrix forward=w.cwiseAbs()*q.cwiseAbs().transpose();
    const double allowance=32.*eps*(static_cast<double>(w.cols())+8.);
    for(Index j=0;j<b.cols();++j)for(Index i=0;i<b.rows();++i){
        if(std::isnormal(b(i,j))&&std::isfinite(forward(i,j))&&std::abs(b(i,j))>allowance*forward(i,j))continue;
        Sum sum;for(Index k=0;k<w.cols();++k)raw(sum,w(i,k),q(j,k));
        auto copy=sum;b(i,j)=copy.finish();
        if(b(i,j)==0.&&sum.finish_scaled().fraction!=0.)return std::nullopt;
    }
    if(!b.allFinite())return std::nullopt;
    return b;
}
void physical_map(SIMPLSResult& r){
    Matrix b(r.predictors.dimension,r.responses.dimension);bool available=true;
    const int exponent=r.responses.data_exponent-r.predictors.data_exponent;
    for(Index j=0;j<b.cols();++j)for(Index i=0;i<b.rows();++i){
        const auto v=shift(div(multiply(split(r.normalized_coefficients(i,j)),split(r.responses.variable_scales(j))),
            split(r.predictors.variable_scales(i))),exponent);
        b(i,j)=val(v);if(!std::isfinite(b(i,j))||(v.fraction!=0.&&b(i,j)==0.))available=false;
    }
    r.physical_coefficients_available=available;
    if(available)r.physical_coefficients=std::move(b);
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


bool valid_map(const SIMPLSCoordinateMap& map){
    return map.dimension>0&&map.variable_scales.size()==map.dimension&&map.center.size()==map.dimension&&
        map.scaled_center_offset.size()==map.dimension&&map.variable_scales.allFinite()&&
        (map.variable_scales.array()>0.).all()&&map.center.allFinite()&&map.scaled_center_offset.allFinite()&&
        map.data_exponent> -4096&&map.data_exponent<4096;
}
Vector normalized_prediction(const SIMPLSResult& r,const Vector& x){
    const auto& map=r.predictors;Vector delta(map.dimension);bool ordinary=true;
    for(Index j=0;j<map.dimension;++j){
        const double factor=std::scalbn(map.variable_scales(j),map.data_exponent),d=x(j)-map.center(j);
        if(std::isnormal(factor)&&std::isfinite(d)){
            const double v=d/factor;if(std::isnormal(v)||(v==0.&&d==0.)){delta(j)=v;continue;}
        }
        const auto v=shift(scaled_difference(x(j),map.center(j),map.variable_scales(j)),-map.data_exponent);
        delta(j)=val(v);
        if(!std::isfinite(delta(j))||(!std::isnormal(delta(j))&&v.fraction!=0.))ordinary=false;
    }
    Vector score=Vector::Zero(r.responses.dimension),forward=Vector::Constant(r.responses.dimension,inf);
    if(ordinary){
        const Vector normalized=delta-map.scaled_center_offset;
        score.noalias()=r.normalized_coefficients.transpose()*normalized;
        forward.noalias()=r.normalized_coefficients.cwiseAbs().transpose()*(delta.cwiseAbs()+map.scaled_center_offset.cwiseAbs());
    }
    const double allowance=32.*eps*(static_cast<double>(map.dimension)+8.);
    std::vector<std::vector<Scaled>> terms;
    for(Index k=0;k<r.responses.dimension;++k){
        if(ordinary&&std::isnormal(score(k))&&std::isnormal(forward(k))&&std::abs(score(k))>allowance*forward(k))continue;
        if(terms.empty()){
            terms.resize(static_cast<std::size_t>(map.dimension));
            for(Index j=0;j<map.dimension;++j)
                if(!projected_parts(x(j),map.center(j),map.variable_scales(j),map.data_exponent,map.scaled_center_offset(j),terms[static_cast<std::size_t>(j)]))
                    throw std::overflow_error("SIMPLS original predictor difference could not be resolved");
        }
        const auto z=physical_reduce([&](auto emit){
            for(Index j=0;j<map.dimension;++j)for(const auto a:terms[static_cast<std::size_t>(j)])
                emit(a,split(r.normalized_coefficients(j,k)),split(1.));
        },true);
        if(!z)throw std::overflow_error("SIMPLS normalized prediction outside represented range");
        score(k)=*z;
    }
    if(!score.allFinite())throw std::overflow_error("SIMPLS normalized prediction outside range");
    return score;
}
} // namespace

SIMPLSResult fit_simpls_regression(const Matrix& X,const Matrix& Y,const SIMPLSOptions& o){
    const Index m=X.rows(),p=X.cols(),q=Y.cols();
    const auto scales_ok=[](const Vector& d,Index size){return d.size()==0||
        (d.size()==size&&d.allFinite()&&(d.array()>0.).all());};
    if(m<=0||p<=0||q<=0||Y.rows()!=m||!X.allFinite()||!Y.allFinite()||
        !scales_ok(o.predictor_scales,p)||!scales_ok(o.response_scales,q)||
        o.maximum_components<0||o.maximum_components>p||
        !nonnegative_relative(o.relative_rank_tolerance)||!nonnegative_relative(o.relative_cross_tolerance)||
        !nonnegative_relative(o.relative_tie_tolerance)||!positive_finite(o.verification_tolerance))
        throw std::invalid_argument("Invalid paired SIMPLS input or options");
    SIMPLSResult r;r.sample_count=m;r.working_rows=m-(o.center?1:0);r.centered=o.center;
    const Index rows=r.working_rows,kmax=std::min(rows,o.maximum_components);
    std::size_t entries=0,cap=o.maximum_workspace_entries;
    if(!take(entries,cap,rows,p)||!take(entries,cap,rows,q)||!take(entries,cap,rows,q)||!take(entries,cap,rows,q)||
        !take(entries,cap,p,q)||!take(entries,cap,p,q)||!take(entries,cap,p,q)||!take(entries,cap,p,q)||
        !take(entries,cap,p,kmax)||!take(entries,cap,p,kmax)||!take(entries,cap,p,kmax)||!take(entries,cap,q,kmax)||
        !take(entries,cap,rows,kmax)||!take(entries,cap,p,12)||!take(entries,cap,q,12)||
        (o.include_training_scores&&(!take(entries,cap,m,kmax)||!take(entries,cap,m,q))))
        throw std::length_error("SIMPLS workspace exceeds entry limit");
    r.tracked_workspace_entries=entries;
    auto init=[](SIMPLSCoordinateMap& map,const Vector& scale,Index dim){
        map.dimension=dim;map.variable_scales=scale.size()?scale:Vector::Ones(dim);
    };
    init(r.predictors,o.predictor_scales,p);init(r.responses,o.response_scales,q);
    const double floor=std::min(.99,8.*eps*(static_cast<double>(std::max({m,p,q}))+1.));
    r.effective_relative_rank_tolerance=std::max(o.relative_rank_tolerance,floor);
    r.effective_relative_cross_tolerance=std::max(o.relative_cross_tolerance,floor);
    auto fail=[&](NumericalStatus status,SIMPLSStop stop,const char* message){
        r.status=status;r.stop=stop;r.message=message;return std::move(r);
    };
    const auto x=prepare(X,o.center,r.predictors),y=prepare(Y,o.center,r.responses);
    if(!x||!y)return fail(NumericalStatus::numerical_failure,SIMPLSStop::numerical_failure,"SIMPLS normalized data or center outside represented range");
    const Matrix& a=x->thin;const Matrix& b=y->thin;
    const double xnorm=diagnostic_norm(a),ynorm=diagnostic_norm(b);
    Matrix weights(p,kmax),loadings(p,kmax),response(q,kmax),score(rows,kmax),orthogonal_loadings(p,kmax);
    Vector strengths(kmax),errors(kmax);
    Matrix remaining=b;
    Index k=0;NumericalStatus status=NumericalStatus::success;SIMPLSStop stop=SIMPLSStop::component_limit;
    const char* message="Requested SIMPLS component count reached";
    if(kmax!=0&&xnorm!=0.&&ynorm!=0.){
        auto original_cross=cross_matrix(a,b,r);
        if(!original_cross)return fail(NumericalStatus::numerical_failure,SIMPLSStop::numerical_failure,"SIMPLS cross matrix scale lost a nonzero entry");
        const auto& initial=original_cross->normalized;
        double leading=0.;
        for(;k<kmax;){
            Matrix deflated=initial;
            if(k!=0){
                const auto v=orthogonal_loadings.leftCols(k);
                for(int pass=0;pass<2;++pass){
                    const Matrix projection=v.transpose()*deflated;
                    deflated.noalias()-=v*projection;
                }
            }
            if(deflated.isZero(0.)){stop=SIMPLSStop::cross_tolerance;message="No remaining cross covariance";break;}
            bool budget=false;++r.component_trials;
            const auto dir=direction(deflated,r,o,budget);
            if(!dir){
                status=budget?NumericalStatus::max_iterations:NumericalStatus::numerical_failure;
                stop=budget?SIMPLSStop::work_limit:SIMPLSStop::numerical_failure;
                message=budget?"SIMPLS cross-factorization budget exhausted":"SIMPLS dominant direction failed";break;
            }
            if(k==0)leading=dir->first;
            if(dir->first<=r.effective_relative_cross_tolerance*leading){
                stop=SIMPLSStop::cross_tolerance;message="Deflated cross covariance met numerical tolerance";break;
            }
            if(dir->second>0.&&dir->first-dir->second<=o.relative_tie_tolerance*dir->first){
                status=NumericalStatus::tolerance_not_met;stop=SIMPLSStop::tied_direction;
                message="SIMPLS dominant cross singular direction is tied";break;
            }
            const double dominant=diagnostic_norm(deflated.transpose()*dir->vector);
            if(!std::isfinite(dominant)||std::abs(dominant-dir->first)>o.verification_tolerance*dir->first){
                status=NumericalStatus::numerical_failure;stop=SIMPLSStop::numerical_failure;message="SIMPLS deflated cross direction verification failed";break;
            }
            Vector w=dir->vector,t=a*w;
            for(int pass=0;pass<2&&k>0;++pass){
                const Vector c=score.leftCols(k).transpose()*t;
                w.noalias()-=weights.leftCols(k)*c;
                t.noalias()-=score.leftCols(k)*c;
            }
            const double length=diagnostic_norm(t);
            if(!std::isfinite(length)){status=NumericalStatus::numerical_failure;stop=SIMPLSStop::numerical_failure;message="SIMPLS score outside range";break;}
            const double weight_norm=diagnostic_norm(w);
            if(!std::isfinite(weight_norm)){status=NumericalStatus::numerical_failure;stop=SIMPLSStop::numerical_failure;message="SIMPLS weight norm outside range";break;}
            if(length<=r.effective_relative_rank_tolerance*xnorm*weight_norm){
                stop=SIMPLSStop::rank_exhausted;message="Predictor score rank exhausted";break;
            }
            w/=length;t/=length;
            // Recompute the actual variable-space map once after the
            // two coupled reorthogonalization passes. Their short
            // score corrections do not each require a new tall GEMV.
            Vector actual=a*w;
            double unit=diagnostic_norm(actual),orth_error=k?diagnostic_norm(score.leftCols(k).transpose()*actual):0.;
            double map_error=diagnostic_norm(actual-t);
            if(!std::isfinite(unit)||!std::isfinite(orth_error)||!std::isfinite(map_error)||unit==0.){
                status=NumericalStatus::numerical_failure;stop=SIMPLSStop::numerical_failure;message="SIMPLS score normalization failed";break;
            }
            const double roundoff=64.*eps*(static_cast<double>(a.cols())+static_cast<double>(k)+8.);
            // A bounded repair is available when actual rounded weights
            // differ materially from the short score corrections.
            if(std::abs(unit-1.)>std::min(roundoff,o.verification_tolerance)||
                orth_error>std::min(roundoff,o.verification_tolerance)||map_error>o.verification_tolerance){
                if(k){const Vector c=score.leftCols(k).transpose()*actual;w.noalias()-=weights.leftCols(k)*c;actual.noalias()=a*w;}
                unit=diagnostic_norm(actual);
                if(unit==0.||!std::isfinite(unit)){status=NumericalStatus::numerical_failure;stop=SIMPLSStop::numerical_failure;message="SIMPLS corrective score normalization failed";break;}
                w/=unit;actual.noalias()=a*w;
                unit=diagnostic_norm(actual);orth_error=k?diagnostic_norm(score.leftCols(k).transpose()*actual):0.;
                map_error=0.; // the repaired basis is the actual map
            }
            t=std::move(actual);const double norm_error=std::abs(unit-1.);
            if(!w.allFinite()||!t.allFinite()||!std::isfinite(norm_error)||!std::isfinite(orth_error)||
                norm_error>o.verification_tolerance||orth_error>o.verification_tolerance||map_error>o.verification_tolerance){
                status=NumericalStatus::numerical_failure;stop=SIMPLSStop::numerical_failure;message="SIMPLS actual score map is not orthonormal";break;
            }
            const auto pl=loading(a,t,original_cross->xnorm),ql=loading(b,t,original_cross->ynorm);
            if(!pl||!ql){status=NumericalStatus::numerical_failure;stop=SIMPLSStop::numerical_failure;message="SIMPLS loading outside represented range";break;}
            if(ql->isZero(0.)){status=NumericalStatus::numerical_failure;stop=SIMPLSStop::numerical_failure;message="SIMPLS nonzero cross direction lost its response loading";break;}
            Vector v=*pl;
            for(int pass=0;pass<2&&k>0;++pass){
                const Vector c=orthogonal_loadings.leftCols(k).transpose()*v;
                v.noalias()-=orthogonal_loadings.leftCols(k)*c;
            }
            const double vn=diagnostic_norm(v);
            if(vn<=r.effective_relative_rank_tolerance*xnorm){stop=SIMPLSStop::rank_exhausted;message="Predictor loading rank exhausted";break;}
            if(!std::isfinite(vn)){status=NumericalStatus::numerical_failure;stop=SIMPLSStop::numerical_failure;message="SIMPLS loading normalization failed";break;}
            v/=vn;
            if(k&&diagnostic_norm(orthogonal_loadings.leftCols(k).transpose()*v)>o.verification_tolerance){
                status=NumericalStatus::numerical_failure;stop=SIMPLSStop::numerical_failure;message="SIMPLS loading deflation lost orthogonality";break;
            }
            weights.col(k)=w;loadings.col(k)=*pl;response.col(k)=*ql;score.col(k)=t;orthogonal_loadings.col(k)=v;
            strengths(k)=dir->first;
            Matrix proposed_remaining=remaining-t*ql->transpose();
            double residual=diagnostic_norm(proposed_remaining)/ynorm;
            // Refresh the actual response projection periodically and
            // whenever cancellation or an increasing residual makes
            // the inexpensive rank-one residual update questionable.
            if((k+1)%8==0||residual<1e-6||!std::isfinite(residual)||(k&&residual>errors(k-1))){
                proposed_remaining=b-score.leftCols(k+1)*response.leftCols(k+1).transpose();
                residual=diagnostic_norm(proposed_remaining)/ynorm;
            }
            if(!std::isfinite(residual)||(k&&residual>errors(k-1)+o.verification_tolerance)){
                status=NumericalStatus::numerical_failure;stop=SIMPLSStop::numerical_failure;message="SIMPLS response projection increased";break;
            }
            remaining=std::move(proposed_remaining);errors(k)=residual;++k;
        }
    }else if(kmax!=0){
        stop=SIMPLSStop::cross_tolerance;message="Zero predictor or response training energy";
    }
    if(status==NumericalStatus::success&&k<o.maximum_components&&k==kmax&&kmax==rows){
        stop=SIMPLSStop::rank_exhausted;message="Effective observation space exhausted";
    }
    // Verify the aggregated coefficient map independently of the score
    // projection. If a late aggregate is not representable, retain
    // only the largest earlier verified prefix and report incomplete.
    Matrix fitted(rows,q),coefs(p,q);bool verified=false;
    for(;;){
        const auto c=coefficient_map(weights.leftCols(k),response.leftCols(k));
        if(c){
            Matrix prediction=a*(*c);
            const Matrix projected=score.leftCols(k)*response.leftCols(k).transpose();
            const double map_error=ynorm==0.?diagnostic_norm(prediction-projected):diagnostic_norm(prediction-projected)/ynorm;
            const double orth_error=k?diagnostic_norm(score.leftCols(k).transpose()*score.leftCols(k)-Matrix::Identity(k,k)):0.;
            const double residual=ynorm==0.?diagnostic_norm(b-prediction):diagnostic_norm(b-prediction)/ynorm;
            const double spectral=k?errors(k-1):(ynorm==0.?0.:1.);
            const double explained=ynorm==0.?0.:std::pow(diagnostic_norm(prediction)/ynorm,2.);
            if(prediction.allFinite()&&std::isfinite(map_error)&&std::isfinite(orth_error)&&std::isfinite(residual)&&std::isfinite(explained)&&
                map_error<=o.verification_tolerance&&orth_error<=o.verification_tolerance&&
                std::abs(residual-spectral)<=o.verification_tolerance&&
                (ynorm==0.?explained==0.:std::abs(explained+residual*residual-1.)<=o.verification_tolerance)){

                coefs=*c;fitted=std::move(prediction);r.coefficient_map_error=map_error;
                r.score_orthogonality_error=orth_error;r.relative_response_error=residual;verified=true;break;
            }
        }
        status=NumericalStatus::numerical_failure;stop=SIMPLSStop::numerical_failure;message="SIMPLS aggregate coefficient verification failed";
        if(k==0)break;
        --k;
    }
    if(!verified)return fail(status,stop,message);
    r.components=k;r.scaled_cross_strengths=strengths.head(k);r.path_relative_response_errors=errors.head(k);
    r.predictor_weights=weights.leftCols(k);r.predictor_loadings=loadings.leftCols(k);r.response_loadings=response.leftCols(k);
    r.normalized_coefficients=std::move(coefs);
    r.explained_response_energy=ynorm==0.?0.:std::clamp(std::pow(diagnostic_norm(fitted)/ynorm,2.),0.,1.);
    physical_map(r);
    if(o.include_training_scores){
        r.training_scores=original_scores(score.leftCols(k),o.center,m);
        r.training_fitted_responses=original_scores(fitted,o.center,m);
        if(!r.training_scores.allFinite()||!r.training_fitted_responses.allFinite())
            return fail(NumericalStatus::numerical_failure,SIMPLSStop::numerical_failure,"SIMPLS original-row fitted data outside range");
    }
    return fail(status,stop,message);
}
Vector predict_simpls(const SIMPLSResult& r,const Vector& x){
    if(!r.complete()||!valid_map(r.predictors)||!valid_map(r.responses)||x.size()!=r.predictors.dimension||!x.allFinite()||
        r.normalized_coefficients.rows()!=r.predictors.dimension||r.normalized_coefficients.cols()!=r.responses.dimension||
        !r.normalized_coefficients.allFinite())throw std::invalid_argument("Invalid SIMPLS fit or physical predictor");
    const Vector predicted=r.components==0?Vector::Zero(r.responses.dimension):normalized_prediction(r,x);
    Vector out(r.responses.dimension);
    for(Index j=0;j<out.size();++j){
        const double factor=std::scalbn(r.responses.variable_scales(j),r.responses.data_exponent);
        const double y=predicted(j)+r.responses.scaled_center_offset(j);
        const double forward=std::abs(predicted(j))+std::abs(r.responses.scaled_center_offset(j));
        if(std::isnormal(factor)&&std::isfinite(y)&&std::isfinite(forward)&&(std::abs(y)>32.*eps*forward||forward==0.)){
            const double value=std::fma(factor,y,r.responses.center(j));
            const double magnitude=std::abs(r.responses.center(j))+factor*forward;
            if(std::isnormal(value)&&std::isfinite(magnitude)&&std::abs(value)>32.*eps*magnitude){out(j)=value;continue;}
            if(value==0.&&magnitude==0.){out(j)=0.;continue;}
        }
        const auto s=split(r.responses.variable_scales(j));
        const auto v=physical_reduce([&](auto emit){
            emit(split(r.responses.center(j)),split(1.),split(1.));
            emit(shift(split(r.responses.scaled_center_offset(j)),r.responses.data_exponent),s,split(1.));
            emit(shift(split(predicted(j)),r.responses.data_exponent),s,split(1.));
        });
        if(!v)throw std::overflow_error("SIMPLS physical response prediction outside range");
        out(j)=*v;
    }
    return out;
}
} // namespace control_library
