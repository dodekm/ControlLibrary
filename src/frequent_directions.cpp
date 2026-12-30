#include <control_library/frequent_directions.hpp>
#include "quadratic_cost_accumulator.hpp"
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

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
Scaled product(Scaled a,Scaled b){return shift(split(a.fraction*b.fraction),a.exponent+b.exponent);}
double val(Scaled a){return std::scalbn(a.fraction,a.exponent);}
double root(Scaled a){
    if(a.fraction==0.)return 0.;
    const bool odd=a.exponent%2!=0;
    return val(shift(split(std::sqrt(odd?2.*std::abs(a.fraction):std::abs(a.fraction))),
                     (a.exponent-static_cast<int>(odd))/2));
}
double ratio(Scaled a,Scaled b){
    return b.fraction==0.?(a.fraction==0.?0.:inf):
        val(shift(split(a.fraction/b.fraction),a.exponent-b.exponent));
}
void raw(Sum& sum,double a,double b,double sign=1.){
    if(a!=0.&&b!=0.)sum.add(Sum::split(a),Sum::split(b),sign,false);
}
template<class Derived> double norm(const Eigen::MatrixBase<Derived>& x){
    const double s=x.squaredNorm();if(std::isnormal(s)||x.size()==0)return std::sqrt(s);
    const double peak=x.cwiseAbs().maxCoeff();if(peak==0.)return 0.;
    int exponent=0;std::frexp(peak,&exponent);
    double q=0.,correction=0.;
    for(Index j=0;j<x.cols();++j)for(Index i=0;i<x.rows();++i){
        const double z=std::scalbn(x(i,j),-exponent),term=z*z,next=q+term;
        correction+=(q>=term)?(q-next)+term:(term-next)+q;q=next;
    }
    return std::scalbn(std::sqrt(q+correction),exponent);
}
bool take(std::size_t& total,std::size_t cap,Index rows,Index cols){
    if(rows<0||cols<0||total>cap)return false;
    if(cols!=0&&static_cast<std::size_t>(rows)>(cap-total)/static_cast<std::size_t>(cols))return false;
    total+=static_cast<std::size_t>(rows)*static_cast<std::size_t>(cols);return true;
}
bool exact_scale(double x,int exponent,double& v){
    v=std::scalbn(x,exponent);
    return std::isfinite(v)&&(x==0.||v!=0.)&&
        (v==0.||std::isnormal(v)||std::scalbn(v,-exponent)==x);
}
double shrink(double s,double threshold){
    if(s<=threshold)return 0.;
    if(threshold==0.)return s;
    // Difference is exact for nearby binary64 singular values, unlike
    // subtracting rounded squares; avoid squaring extreme magnitudes.
    const double a=(s-threshold)/s,b=1.+threshold/s;
    return s*std::sqrt(a*b);
}
} // namespace

struct FrequentDirectionsAccumulator::Impl {
    FrequentDirectionsOptions o;
    Matrix buffer;
    Index d{},ell{},used{};
    int exponent{};
    FrequentDirectionsResult report;
    Sum original_energy,threshold_energy,roundoff_energy;
    bool finalized{};
    explicit Impl(Index columns,const FrequentDirectionsOptions& options):o(options),d(columns),ell(o.sketch_rows){
        exponent=o.data_exponent.value_or(0);
        if(d<=0||ell<=0||ell>d||ell>std::numeric_limits<Index>::max()/2||
           exponent<-2048||exponent>2048||!(o.verification_tolerance>0.&&o.verification_tolerance<1.))
            throw std::invalid_argument("Invalid Frequent Directions dimensions, scale or options");
        const Index capacity=2*ell,p=std::min(d,capacity);
        std::size_t entries=0;const auto cap=o.maximum_workspace_entries;
        for(int i=0;i<5;++i)if(!take(entries,cap,capacity,d))
            throw std::length_error("Frequent Directions row workspace exceeded");
        for(int i=0;i<4;++i)if(!take(entries,cap,p,p)||!take(entries,cap,capacity,p)||!take(entries,cap,d,p))
            throw std::length_error("Frequent Directions SVD workspace exceeded");
        if(!take(entries,cap,d,2)||!take(entries,cap,p,8))
            throw std::length_error("Frequent Directions diagnostic workspace exceeded");
        buffer.resize(capacity,d);
        report.columns=d;report.requested_sketch_rows=ell;report.buffer_capacity=capacity;
        report.data_exponent=exponent;report.tracked_workspace_entries=entries;
    }
    bool compress(){
        if(used<=ell)return true;
        if(report.svd_factorizations>=o.maximum_compressions)return false;
        const double peak=buffer.topRows(used).cwiseAbs().maxCoeff();
        if(peak==0.){
            // Exact zero compression needs no SVD attempt. Keep the
            // deterministic buffer schedule and count the cheap collapse.
            used=ell;buffer.topRows(used).setZero();++report.compressions;return true;
        }
        int local_exponent=0;std::frexp(peak,&local_exponent);
        Matrix a(used,d);
        for(Index j=0;j<d;++j)for(Index i=0;i<used;++i)
            if(!exact_scale(buffer(i,j),-local_exponent,a(i,j)))return false;
        ++report.svd_factorizations;
        Eigen::JacobiSVD<Matrix> svd(a,Eigen::ComputeThinU|Eigen::ComputeThinV);
        if(svd.info()!=Eigen::Success||!svd.singularValues().allFinite()||
           !svd.matrixU().allFinite()||!svd.matrixV().allFinite())return false;
        const Vector s=svd.singularValues();const Index rank=s.size();
        const auto& u=svd.matrixU();const auto& v=svd.matrixV();
        const double n=norm(a),ns=norm(s);
        const double ortho=std::max(norm((u.transpose()*u-Matrix::Identity(rank,rank)).eval()),
                                    norm((v.transpose()*v-Matrix::Identity(rank,rank)).eval()));
        const double residual=norm((a-u*s.asDiagonal()*v.transpose()).eval())/n;
        if(!std::isfinite(ortho)||!std::isfinite(residual)||!std::isfinite(ns)||
           ortho>o.verification_tolerance||residual>o.verification_tolerance)return false;
        // Buffered variant: the first discarded singular value defines
        // delta. Retain up to ell directions after subtracting delta^2
        // from their squared singular values.
        const double threshold=ell<rank?s(ell):0.;
        Vector shrunk(ell);
        for(Index i=0;i<ell;++i)shrunk(i)=shrink(s(i),threshold);
        Matrix next(ell,d),represented(ell,d);
        const Matrix ideal=shrunk.asDiagonal()*v.leftCols(ell).transpose();
        for(Index j=0;j<d;++j)for(Index i=0;i<ell;++i){
            const auto part=shift(product(split(shrunk(i)),split(v(j,i))),local_exponent);
            const double x=val(part);
            if(!std::isfinite(x)||(part.fraction!=0.&&x==0.))return false;
            next(i,j)=x;
            represented(i,j)=std::scalbn(x,-local_exponent);
        }
        const double conversion=norm((represented-ideal).eval())/n;
        if(!std::isfinite(conversion)||conversion>o.verification_tolerance)return false;
        // Numerical (not interval) covariance allowance. For exact
        // arithmetic the SVD covariance difference is solely shrinkage.
        // Reconstruction perturbation <= (||A||+||A_hat||)*||A-A_hat||,
        // basis nonorthogonality adds a spectral-energy perturbation,
        // and represented shrink conversion adds the analogous factor
        // product defect. The dimension-dependent margin covers ordinary
        // local product/shrink/certificate rounding.
        const double gamma=64.*eps*(static_cast<double>(used)+static_cast<double>(d)+
                                   static_cast<double>(ell)+8.);
        const double ratio_s=ns/n,ratio_b=norm(ideal)/n;
        const double allowance=(2.+residual)*residual+
            (2.*ortho+gamma)*ratio_s*ratio_s+(2.*ratio_b+conversion)*conversion;
        if(!std::isfinite(allowance)||allowance<0.)return false;
        double delta_root{};
        if(!exact_scale(threshold,local_exponent,delta_root))return false;
        const auto numerical_root=shift(product(split(n),split(std::sqrt(allowance))),local_exponent);
        double floating_root=val(numerical_root);
        if(!std::isfinite(floating_root))return false;
        if(numerical_root.fraction!=0.)floating_root=std::nextafter(floating_root,inf);
        if(!std::isfinite(floating_root))return false;
        raw(threshold_energy,delta_root,delta_root);raw(roundoff_energy,floating_root,floating_root);
        report.maximum_reconstruction_error=std::max(report.maximum_reconstruction_error,residual);
        report.maximum_orthogonality_error=std::max(report.maximum_orthogonality_error,ortho);
        report.maximum_conversion_error=std::max(report.maximum_conversion_error,conversion);
        buffer.topRows(ell)=next;used=ell;++report.compressions;
        return true;
    }
};

FrequentDirectionsAccumulator::FrequentDirectionsAccumulator(Index columns,const FrequentDirectionsOptions& o):
    impl_(std::make_unique<Impl>(columns,o)){}
FrequentDirectionsAccumulator::~FrequentDirectionsAccumulator()=default;
FrequentDirectionsAccumulator::FrequentDirectionsAccumulator(FrequentDirectionsAccumulator&&) noexcept=default;
FrequentDirectionsAccumulator& FrequentDirectionsAccumulator::operator=(FrequentDirectionsAccumulator&&) noexcept=default;

FrequentDirectionsAppendResult FrequentDirectionsAccumulator::append(const Matrix& rows){
    if(!impl_||impl_->finalized)throw std::logic_error("Frequent Directions append unavailable after finish or move");
    auto& p=*impl_;
    if(rows.cols()!=p.d||!rows.allFinite())throw std::invalid_argument("Invalid Frequent Directions row batch");
    FrequentDirectionsAppendResult result;
    auto stop=[&](NumericalStatus status,const char* why){
        result.status=status;result.message=why;result.total_rows=p.report.accepted_rows;return result;
    };
    Vector row(p.d);
    for(Index i=0;i<rows.rows();++i){
        if(p.report.accepted_rows==std::numeric_limits<std::size_t>::max())
            return stop(NumericalStatus::max_iterations,"Accepted row count exceeds range");
        for(Index j=0;j<p.d;++j)
            if(!exact_scale(rows(i,j),-p.exponent,row(j))||std::abs(row(j))>1.)
                return stop(NumericalStatus::numerical_failure,"Original row outside exact fixed data scale; earlier rows retained");
        // A zero row counts in the original prefix, contributes no
        // covariance, and consumes neither storage nor an SVD slot.
        if(row.isZero(0.)){++p.report.accepted_rows;++result.accepted_rows;continue;}
        // Preserve a compression slot for finalizing a buffered prefix
        // when possible. A failed attempted compression can consume the
        // last slot, leaving more than ell earlier rows unfinalizable.
        if(p.used>=p.ell&&p.report.svd_factorizations>=p.o.maximum_compressions)
            return stop(NumericalStatus::max_iterations,"Compression budget exhausted; earlier rows retained");
        p.buffer.row(p.used)=row.transpose();++p.used;
        p.report.peak_buffer_rows=std::max(p.report.peak_buffer_rows,p.used);
        if(p.used==p.report.buffer_capacity&&!p.compress()){
            --p.used;
            return stop(NumericalStatus::numerical_failure,"Candidate compression unresolved; earlier rows retained");
        }
        for(Index j=0;j<p.d;++j)raw(p.original_energy,row(j),row(j));
        ++p.report.accepted_rows;++result.accepted_rows;
    }
    return stop(NumericalStatus::success,"Accepted entire row batch");
}
FrequentDirectionsResult FrequentDirectionsAccumulator::finish(){
    if(!impl_)throw std::logic_error("Frequent Directions finish unavailable after move");
    auto& p=*impl_;
    if(p.finalized)return p.report;
    p.finalized=true;
    auto stop=[&](NumericalStatus status,const char* why){
        p.report.status=status;p.report.message=why;
        if(!p.report.verified_sketch)p.report.sketch.resize(0,p.d);
        return p.report;
    };
    if(p.used>p.ell){
        if(p.report.svd_factorizations>=p.o.maximum_compressions)
            return stop(NumericalStatus::max_iterations,"Final compression budget exhausted");
        if(!p.compress())return stop(NumericalStatus::numerical_failure,"Final numerical compression unresolved");
    }
    auto original=p.original_energy,threshold=p.threshold_energy,roundoff=p.roundoff_energy;
    const auto energy=original.finish_scaled(),delta=threshold.finish_scaled(),error=roundoff.finish_scaled();
    p.report.scaled_input_norm=root(energy);p.report.shrinkage_root=root(delta);
    p.report.covariance_negative_allowance_root=root(error);
    if(p.report.covariance_negative_allowance_root!=0.)
        p.report.covariance_negative_allowance_root=std::nextafter(p.report.covariance_negative_allowance_root,inf);
    auto upper=p.threshold_energy;
    if(!upper.merge(p.roundoff_energy))return stop(NumericalStatus::numerical_failure,"Cumulative error allowance outside range");
    p.report.covariance_error_upper_root=root(upper.finish_scaled());
    if(p.report.covariance_error_upper_root!=0.)
        p.report.covariance_error_upper_root=std::nextafter(p.report.covariance_error_upper_root,inf);
    auto loss=p.original_energy;Sum sketch_energy;
    for(Index j=0;j<p.d;++j)for(Index i=0;i<p.used;++i){
        const double x=p.buffer(i,j);raw(loss,x,x,-1.);raw(sketch_energy,x,x);
    }
    p.report.scaled_sketch_norm=root(sketch_energy.finish_scaled());
    const auto signed_loss=loss.finish_scaled();
    if(signed_loss.fraction>=0.)p.report.scaled_energy_loss_root=root(signed_loss);
    else p.report.scaled_energy_gain_root=root(signed_loss);
    p.report.energy_loss_fraction=ratio(signed_loss,energy);
    p.report.shrinkage_fraction=ratio(delta,energy);p.report.roundoff_fraction=ratio(error,energy);
    const double trace_allowance=static_cast<double>(p.d)*p.report.roundoff_fraction+p.o.verification_tolerance;
    if(!std::isfinite(p.report.energy_loss_fraction)||!std::isfinite(p.report.shrinkage_fraction)||
       !std::isfinite(p.report.roundoff_fraction)||!std::isfinite(p.report.covariance_error_upper_root)||
       p.report.energy_loss_fraction>1.+trace_allowance||
       p.report.energy_loss_fraction+trace_allowance<static_cast<double>(p.ell)*p.report.shrinkage_fraction)
        return stop(NumericalStatus::numerical_failure,"Original energy/shrinkage trace consistency unresolved");
    p.report.sketch=p.buffer.topRows(p.used);
    p.report.verified_sketch=true;
    return stop(NumericalStatus::success,"Verified deterministic covariance sketch");
}

FrequentDirectionsResult frequent_directions(const Matrix& matrix,const FrequentDirectionsOptions& options){
    if(matrix.cols()<=0||!matrix.allFinite())throw std::invalid_argument("Invalid Frequent Directions input");
    auto o=options;
    if(!o.data_exponent){
        int exponent=0;if(matrix.size()!=0)std::frexp(matrix.cwiseAbs().maxCoeff(),&exponent);
        o.data_exponent=exponent;
    }
    FrequentDirectionsAccumulator accumulator(matrix.cols(),o);
    const auto prefix=accumulator.append(matrix);auto result=accumulator.finish();
    if(!prefix.complete()&&result.complete()){
        result.status=prefix.status;result.message=prefix.message+"; sketch represents accepted prefix";
    }else if(!prefix.complete()){
        // Finalization status and actual work counts remain authoritative;
        // do not hide the earlier append failure when no sketch is available.
        result.message=prefix.message+"; finalization failed: "+result.message;
    }
    return result;
}
} // namespace control_library
