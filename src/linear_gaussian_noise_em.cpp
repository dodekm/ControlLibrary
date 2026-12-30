#include <control_library/linear_gaussian_noise_em.hpp>
#include <control_library/kalman_smoother.hpp>
#include "covariance_boundary.hpp"
#include "positive_semidefinite.hpp"
#include "quadratic_cost_accumulator.hpp"
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {
using Sum=detail::QuadraticCostAccumulator;
constexpr double inf=std::numeric_limits<double>::infinity();
constexpr double eps=std::numeric_limits<double>::epsilon();
constexpr double eta=std::numeric_limits<double>::denorm_min();
constexpr double log_two_pi=1.83787706640934548356;

void add(Sum& sum,double a,double b=1.,double weight=1.) {
    if(a!=0. && b!=0. && weight!=0.) sum.add(Sum::split(a),Sum::split(b),weight,false);
}
std::size_t checked_add(std::size_t a,std::size_t b) {
    if(a>std::numeric_limits<std::size_t>::max()-b)throw std::length_error("EM workspace/counter sum exceeds size_t");
    return a+b;
}
std::size_t checked_mul(std::size_t a,std::size_t b) {
    if(b!=0 && a>std::numeric_limits<std::size_t>::max()/b)throw std::length_error("EM workspace/counter product exceeds size_t");
    return a*b;
}
// Deliberately conservative tracked dense-entry accounting. Input buffers belong
// to the caller; opaque Eigen/KF/RTS internals and allocator metadata are not RSS.
std::size_t workspace_bound(std::size_t n,std::size_t m,std::size_t p,std::size_t nodes,
                            const LinearGaussianNoiseEmOptions& o) {
    const auto nn=checked_mul(n,n), pp=checked_mul(p,p), np=checked_mul(n,p);
    const auto node=checked_add(n,nn), interval=checked_add(n,checked_mul(2,nn));
    auto count=checked_add(checked_mul(checked_mul(2,nodes),node),
                           checked_mul(nodes-1,checked_add(interval,nn)));
    // Allow reusable dense scratch/model/estimator copies and result/candidate
    // summaries, plus compensated exact accumulators and likelihood history.
    auto static_dense=checked_add(checked_add(nn,pp),np);
    static_dense=checked_add(static_dense,checked_mul(checked_add(n,p),m));
    static_dense=checked_add(static_dense,checked_add(checked_add(n,p),m));
    count=checked_add(count,checked_mul(32,static_dense));
    const auto accum_count=checked_add(checked_add(o.estimate_process?n:0,o.estimate_measurement?p:0),4);
    count=checked_add(count,checked_mul(accum_count,(sizeof(Sum)+sizeof(double)-1)/sizeof(double)));
    const auto max_passes=std::min(o.maximum_e_steps,checked_add(o.maximum_iterations,1));
    count=checked_add(count,max_passes);
    // Each pass has at most N predictions/corrections, twice as many score
    // factor attempts, and at most N*(n+p) moment replay attempts.
    (void)checked_mul(max_passes,checked_mul(nodes,std::max({std::size_t(2),checked_add(n,p),pp})));
    if(count>o.maximum_workspace_entries)throw std::length_error("EM tracked workspace exceeds entry cap");
    // Exact conversion of a denominator count to binary64 for the M step.
    if(nodes>9007199254740992ULL)throw std::length_error("EM sample count exceeds exact binary64 integer range");
    return count;
}
void covariance_input(const Matrix& covariance,Eigen::Index dim,const char* label) {
    if(covariance.rows()!=dim || covariance.cols()!=dim || !covariance.allFinite() ||
       covariance!=covariance.transpose())throw std::invalid_argument(std::string(label)+" must be finite, exactly symmetric and correctly sized");
    detail::validate_positive_semidefinite(covariance,label);
}
// A rounded raw Cholesky pivot can look positive for a singular or
// slightly indefinite represented covariance. For small fixed full R, use
// exact leading principal-minor signs. Larger full blocks require a
// reversibly normalized, numerically well resolved positive factor. Retain
// the existing raw KF gate: true SPD covariances outside it remain unsupported.
void validate_measurement_spd(const Matrix& R) {
    if((R.diagonal().array()<=0.).any())throw std::invalid_argument("EM measurement covariance must be positive definite");
    if(!R.isDiagonal(0.)){
        if(R.rows()<=3){
            // Exactly symmetric finite R and positive first principal minor
            // were already checked. The empty RHS requests only the exact
            // represented 2x2/3x3 covariance minor sign checks.
            Matrix empty_rhs(R.rows(),0);
            detail::covariance_boundary::exact_small_covariance_whitening(R,empty_rhs);
        }else{
            const auto scaled=detail::covariance_boundary::reversible_covariance_units(R);
            if(!scaled)throw std::invalid_argument("EM measurement covariance positive definiteness unresolved in reversible units");
            const Eigen::LLT<Matrix> factor(scaled->normalized);
            if(!detail::covariance_boundary::resolved_covariance_pivots(factor,Vector(scaled->normalized.diagonal())))
                throw std::invalid_argument("EM measurement covariance positive definiteness unresolved in reversible units");
        }
    }
    if(Eigen::LLT<Matrix>(R).info()!=Eigen::Success)
        throw std::invalid_argument("EM measurement covariance unsupported by the existing Kalman filter positive-definite check");
}
void floor_input(const Matrix& covariance,const Vector& floor,bool estimated,const char* label) {
    if(!estimated){if(floor.size()!=0)throw std::invalid_argument(std::string(label)+" floor supplied for fixed block");return;}
    if(floor.size()!=covariance.rows() || !floor.allFinite() || (floor.array()<=0.).any() ||
       !covariance.isDiagonal(0.) || (covariance.diagonal().array()<floor.array()).any())
        throw std::invalid_argument(std::string(label)+" initial estimated block must be diagonal and satisfy positive explicit floors");
}
Vector input_at(const Matrix& inputs,Eigen::Index k) {
    return inputs.rows()==0 ? Vector(0) : Vector(inputs.col(k));
}
bool observed(const std::vector<bool>& mask,std::size_t k){return mask.empty()||mask[k];}
// Positive product upper scale in separated binary units. Roundoff in the
// bound is dominated by the deliberately generous replay guard below.
double peak_product(double a,double b,double c=1.) {
    if(a==0.||b==0.||c==0.)return 0.;
    int ea=0,eb=0,ec=0;
    const double fa=std::frexp(a,&ea),fb=std::frexp(b,&eb),fc=std::frexp(c,&ec);
    return std::scalbn(fa*fb*fc,ea+eb+ec);
}
double peak(const Matrix& x){return x.size()?x.cwiseAbs().maxCoeff():0.;}
double peak(const Vector& x){return x.size()?x.cwiseAbs().maxCoeff():0.;}
// Original signed affine residual with a cold exact replay for cancellation
// and nonfinite intermediate products. The final result must be representable.
Vector residual(Vector base,const Matrix& A,const Vector& x,const Matrix* B=nullptr,
                const Vector* u=nullptr) {
    Vector value=base-A*x;
    if(B)value.noalias()-=(*B)*(*u);
    const double xp=peak(x),up=u?peak(*u):0.;
    const double terms=1.+static_cast<double>(x.size())+(u?static_cast<double>(u->size()):0.);
    const double guard=64.*eps*terms*terms;
    for(Eigen::Index i=0;i<base.size();++i){
        const double a=x.size()&&xp!=0.?A.row(i).cwiseAbs().maxCoeff():0.;
        const double b=B&&u->size()&&up!=0.?B->row(i).cwiseAbs().maxCoeff():0.;
        if(a==0.&&b==0.){value(i)=base(i);continue;}
        const double scale=std::max({std::abs(base(i)),peak_product(a,xp),peak_product(b,up)});
        if(std::isfinite(value(i))&&std::abs(value(i))>guard*scale+8.*terms*eta)continue;
        Sum sum;add(sum,base(i));
        for(Eigen::Index j=0;j<x.size();++j)add(sum,A(i,j),x(j),-1.);
        if(B)for(Eigen::Index j=0;j<u->size();++j)add(sum,(*B)(i,j),(*u)(j),-1.);
        value(i)=sum.finish();
    }
    return value;
}
void symmetric_in_place(Matrix& s) {
    for(Eigen::Index j=0;j<s.cols();++j)for(Eigen::Index i=0;i<j;++i){
        const double a=s(i,j),b=s(j,i);
        if(a!=b){const bool tiny=(a!=0.&&std::abs(a)<2.*std::numeric_limits<double>::min())||
                                (b!=0.&&std::abs(b)<2.*std::numeric_limits<double>::min());
            s(i,j)=s(j,i)=tiny?.5*(a+b):.5*a+.5*b;}
    }
}
// Evaluate the actual innovation Gaussian density in represented forecast
// coordinates. This is separate from the public KF correction internals.
struct LikelihoodWorkspace {
    Matrix pht,covariance;
    Vector whitened,row_peaks;
    Eigen::LLT<Matrix> factor;
};
bool append_likelihood(const DiscreteStateSpace& model,const Matrix& R,const KalmanFilter& filter,
                       const Vector& y,const Vector& u,Sum& sum,LikelihoodWorkspace& w,
                       LinearGaussianNoiseEmResult& result) {
    const Vector innovation=residual(y,model.C,filter.state(),&model.D,&u);
    w.pht.noalias()=filter.covariance()*model.C.transpose();
    w.covariance.noalias()=model.C*w.pht;
    w.covariance+=R;
    if(!innovation.allFinite())return false;
    // Replay suspect innovation covariance entries from original represented
    // triple products before factoring. In independent diagonal channels,
    // structural off-diagonals need no cancellation work.
    const Matrix& P=filter.covariance();
    const double pp=peak(P),n=static_cast<double>(P.rows());
    w.row_peaks.resize(model.C.rows());
    for(Eigen::Index i=0;i<model.C.rows();++i)w.row_peaks(i)=model.C.row(i).cwiseAbs().maxCoeff();
    const bool independent=model.C.rows()==model.C.cols()&&model.C.isDiagonal(0.)&&P.isDiagonal(0.);
    for(Eigen::Index j=0;j<w.covariance.cols();++j)for(Eigen::Index i=0;i<=j;++i){
        const double a=w.row_peaks(i),b=w.row_peaks(j);
        if(a==0.||b==0.||pp==0.||(independent&&i!=j)){w.covariance(i,j)=w.covariance(j,i)=R(i,j);continue;}
        const double bound=std::max(std::abs(R(i,j)),peak_product(a,b,pp));
        const double cutoff=64.*eps*(n+1.)*(n+1.)*(n+1.)*bound+16.*(n+1.)*(n+1.)*eta;
        const double x=w.covariance(i,j),y0=w.covariance(j,i);
        if(std::isfinite(x)&&std::isfinite(y0)&&std::abs(x)>cutoff&&std::abs(y0)>cutoff&&
           std::signbit(x)==std::signbit(y0))continue;
        ++result.exact_likelihood_covariance_replays;
        Sum exact;add(exact,R(i,j));
        for(Eigen::Index h=0;h<P.rows();++h){if(model.C(i,h)==0.)continue;
            for(Eigen::Index k=0;k<P.cols();++k)add(exact,model.C(i,h),P(h,k),model.C(j,k));}
        const double entry=exact.finish();
        if(!std::isfinite(entry))return false;
        w.covariance(i,j)=w.covariance(j,i)=entry;
    }
    if(!w.covariance.allFinite())return false;
    symmetric_in_place(w.covariance);
    const auto resolved=[&](const Matrix& s){
        return (s.diagonal().array()>0.).all()&&
            detail::covariance_boundary::resolved_covariance_pivots(w.factor,Vector(s.diagonal()));
    };
    // Below 2^-969 (53 binary exponents above the smallest normal),
    // subnormal Schur products can affect retained diagonal digits even
    // when the rounded raw factor appears to have well-separated pivots.
    // Use reciprocal upper headroom as well. Do not first accept a raw
    // factor in these extreme represented covariance units; if reversible
    // normalization is unavailable, the score is unresolved. The ordinary
    // direct factor route and its fallback are unchanged.
    constexpr double low=0x1p-969,high=0x1p969;
    const bool extreme=w.covariance.diagonal().minCoeff()<low||w.covariance.diagonal().maxCoeff()>high;
    bool raw_resolved=false;
    if(!extreme){++result.likelihood_factorizations;w.factor.compute(w.covariance);raw_resolved=resolved(w.covariance);}
    Vector units;
    if(raw_resolved)w.whitened=w.factor.matrixL().solve(innovation);
    else {
        const auto scaled=detail::covariance_boundary::reversible_covariance_units(w.covariance);
        if(!scaled)return false;
        ++result.likelihood_factorizations;w.factor.compute(scaled->normalized);
        if(!resolved(scaled->normalized))return false;
        units=scaled->units;
        const Vector rhs=innovation.cwiseQuotient(units);
        if(!rhs.allFinite())return false;
        w.whitened=w.factor.matrixL().solve(rhs);
    }
    if(!w.whitened.allFinite())return false;
    // Accumulate log determinant and half-NIS without materializing a
    // potentially overflowing squared norm or cancelling node log sums.
    for(Eigen::Index j=0;j<y.size();++j){
        const double d=w.factor.matrixLLT()(j,j);
        if(!(d>0.)||!std::isfinite(d))return false;
        add(sum,log_two_pi,1.,-.5);add(sum,std::log(d),1.,-1.);
        if(units.size())add(sum,std::log(units(j)),1.,-1.);
        add(sum,w.whitened(j),w.whitened(j),-.5);
    }
    return true;
}
// Add the covariance part of a posterior residual moment. For a process
// interval, use Cov(next,current) only through column i of M=Cov(current,next),
// i.e. diag(A M). A negative exact represented result is unresolved posterior
// uncertainty, not a variance-floor argument. No clamp to zero.
bool append_moment(Sum& aggregate,double mean_residual,const Matrix& H,const Matrix& P,
                   const Matrix& HP,Eigen::Index i,double P_peak,const Matrix* lag,
                   double next_variance,double lag_peak,LinearGaussianNoiseEmResult& result) {
    if(!std::isfinite(mean_residual)||!std::isfinite(next_variance)||!std::isfinite(P_peak)||!std::isfinite(lag_peak))return false;
    const double a=H.row(i).cwiseAbs().maxCoeff();
    if(a==0.) {
        if(!std::isfinite(next_variance)||next_variance<0.)return false;
        add(aggregate,next_variance);add(aggregate,mean_residual,mean_residual);return true;
    }
    const double n=static_cast<double>(P.rows());
    const double signal=HP.row(i).dot(H.row(i));
    const double cross=lag?H.row(i).dot(lag->col(i)):0.;
    const double value=(next_variance+signal)-2.*cross;
    const double scale=std::max({std::abs(next_variance),peak_product(a,a,P_peak),peak_product(a,lag_peak)});
    const double cutoff=64.*eps*(n+1.)*(n+1.)*(n+1.)*scale+16.*(n+1.)*(n+1.)*eta;
    if(std::isfinite(value)&&value>cutoff) add(aggregate,value);
    else {
        ++result.exact_covariance_moment_replays;
        Sum exact;add(exact,next_variance);
        for(Eigen::Index j=0;j<P.rows();++j){
            if(H(i,j)==0.)continue;
            if(lag)add(exact,H(i,j),(*lag)(j,i),-2.);
            for(Eigen::Index k=0;k<P.cols();++k)add(exact,H(i,j),P(j,k),H(i,k));
        }
        auto sign_check=exact;
        if(sign_check.finish_scaled().fraction<0. || !aggregate.merge(exact))return false;
    }
    add(aggregate,mean_residual,mean_residual);
    return true;
}
bool average_moments(std::vector<Sum>& sums,std::size_t count,Vector& result) {
    result.resize(static_cast<Eigen::Index>(sums.size()));
    if(sums.empty())return true;
    int exponent=0;const double denominator=std::frexp(static_cast<double>(count),&exponent);
    for(std::size_t i=0;i<sums.size();++i){
        const auto value=sums[i].finish_scaled();
        const double q=std::scalbn(value.fraction/denominator,value.exponent-exponent);
        if(!std::isfinite(q)||q<0.)return false;
        result(static_cast<Eigen::Index>(i))=q;
    }
    return true;
}
struct Moments {
    Vector process,measurement;
    double likelihood{};
};
struct EStep {
    std::optional<Moments> value;
    std::string message;
    std::optional<std::size_t> failed_node,failed_interval;
};
EStep failure(std::string message,std::optional<std::size_t> node={},std::optional<std::size_t> interval={}) {
    return {std::nullopt,std::move(message),node,interval};
}
EStep evaluate(const DiscreteStateSpace& model,const Matrix& U,const Matrix& Y,const std::vector<bool>& mask,
               const Vector& prior,const Matrix& P0,const Matrix& Q,const Matrix& R,
               std::vector<RtsInterval>& intervals,const LinearGaussianNoiseEmOptions& o,
               LinearGaussianNoiseEmResult& work) {
    ++work.attempted_e_steps;
    // Preflight handled caller covariance validation. A later diagonal
    // proposed block is positive and finite by construction.
    KalmanFilter filter(model,Q,R,prior,P0);
    const auto nodes=static_cast<std::size_t>(Y.cols());
    if(o.estimate_process)for(auto& interval:intervals)interval.process_covariance.diagonal()=Q.diagonal();
    std::vector<EstimatorResult> filtered;filtered.reserve(nodes);
    Sum likelihood;
    LikelihoodWorkspace score;
    for(std::size_t k=0;k<nodes;++k){
        const auto index=static_cast<Eigen::Index>(k);
        EstimatorResult predicted;
        if(k!=0){++work.predictions;predicted=filter.predict(input_at(U,index-1));
            if(!predicted.complete())return failure("EM prediction: "+predicted.message,k);}
        if(observed(mask,k)){
            const Vector y=Y.col(index),u=input_at(U,index);
            if(!append_likelihood(model,R,filter,y,u,likelihood,score,work))return failure("EM innovation likelihood unresolved",k);
            ++work.corrections;auto corrected=filter.correct(y,u);
            if(!corrected.complete())return failure("EM correction: "+corrected.message,k);
            filtered.push_back(std::move(corrected));
        }else if(k!=0)filtered.push_back(std::move(predicted));
        else filtered.push_back({filter.state(),filter.covariance(),NumericalStatus::success,{}});
    }
    const double ell=likelihood.finish();
    if(!std::isfinite(ell))return failure("EM total observed log likelihood is not representable");
    ++work.smoother_calls;
    RtsResult posterior;
    try{posterior=smooth_rts(filtered,intervals);}
    catch(const std::invalid_argument& e){return failure(std::string("EM internal RTS record unresolved: ")+e.what());}
    if(!posterior.complete())return failure("EM smoothing: "+posterior.message,{},posterior.failed_interval);
    // Fail closed on any inconsistent generated result before exact arithmetic.
    if(posterior.smoothed.size()!=nodes||posterior.lag_one_covariances.size()!=nodes-1)
        return failure("EM internal RTS posterior shape mismatch");
    for(std::size_t k=0;k<nodes;++k){const auto& estimate=posterior.smoothed[k];
        if(!estimate.complete()||estimate.state.size()!=model.A.rows()||!estimate.state.allFinite()||
           estimate.covariance.rows()!=model.A.rows()||estimate.covariance.cols()!=model.A.rows()||!estimate.covariance.allFinite())
            return failure("EM internal RTS posterior invalid",k);
        if(k+1<nodes){const Matrix& lag=posterior.lag_one_covariances[k];
            if(lag.rows()!=model.A.rows()||lag.cols()!=model.A.rows()||!lag.allFinite())
                return failure("EM internal RTS lag covariance invalid",{},k);}
    }
    // We only retain the smoothed and lagged posterior for the moment pass.
    filtered.clear();
    const auto n=static_cast<std::size_t>(model.A.rows()),p=static_cast<std::size_t>(model.C.rows());
    std::vector<Sum> process(o.estimate_process?n:0),measurement(o.estimate_measurement?p:0);
    Matrix HP;
    if(o.estimate_process)for(std::size_t k=0;k+1<nodes;++k){
        const auto& here=posterior.smoothed[k];const auto& next=posterior.smoothed[k+1];
        const Matrix& lag=posterior.lag_one_covariances[k];
        const Vector u=input_at(U,static_cast<Eigen::Index>(k));
        const Vector mean=residual(next.state,model.A,here.state,&model.B,&u);
        HP.noalias()=model.A*here.covariance;
        const double pp=peak(here.covariance),lp=peak(lag);
        for(Eigen::Index i=0;i<mean.size();++i)
            if(!append_moment(process[static_cast<std::size_t>(i)],mean(i),model.A,here.covariance,HP,i,pp,&lag,next.covariance(i,i),lp,work))
                return failure("EM process second moment unresolved",{},k);
    }
    if(o.estimate_measurement)for(std::size_t k=0;k<nodes;++k)if(observed(mask,k)){
        const auto& here=posterior.smoothed[k];const auto index=static_cast<Eigen::Index>(k);
        const Vector u=input_at(U,index);
        const Vector mean=residual(Y.col(index),model.C,here.state,&model.D,&u);
        HP.noalias()=model.C*here.covariance;
        const double pp=peak(here.covariance);
        for(Eigen::Index i=0;i<mean.size();++i)
            if(!append_moment(measurement[static_cast<std::size_t>(i)],mean(i),model.C,here.covariance,HP,i,pp,nullptr,0.,0.,work))
                return failure("EM measurement second moment unresolved",k);
    }
    Moments result;result.likelihood=ell;
    if(!average_moments(process,nodes-1,result.process)||!average_moments(measurement,work.observed_count,result.measurement))
        return failure("EM average second moment is not representable");
    return {std::move(result),{},{},{}};
}
Vector target(const Vector& moments,const Vector& floor){return moments.cwiseMax(floor);}
double gap(const Matrix& q,const Matrix& r,const Moments& moments,const LinearGaussianNoiseEmOptions& o) {
    double change=0.;
    if(o.estimate_process)for(Eigen::Index i=0;i<q.rows();++i){const double a=q(i,i),b=std::max(moments.process(i),o.process_variance_floor(i));change=std::max(change,std::abs(a-b)/std::max(a,b));}
    if(o.estimate_measurement)for(Eigen::Index i=0;i<r.rows();++i){const double a=r(i,i),b=std::max(moments.measurement(i),o.measurement_variance_floor(i));change=std::max(change,std::abs(a-b)/std::max(a,b));}
    return change;
}
void record_failure(LinearGaussianNoiseEmResult& result,EStep&& evaluation) {
    result.status=NumericalStatus::numerical_failure;result.message=std::move(evaluation.message);
    result.failed_node=evaluation.failed_node;result.failed_interval=evaluation.failed_interval;
}
void commit(LinearGaussianNoiseEmResult& result,Matrix q,Matrix r,Moments moments,
            const LinearGaussianNoiseEmOptions& o) {
    result.relative_fixed_point_change=gap(q,r,moments,o);
    result.process_covariance=std::move(q);result.measurement_covariance=std::move(r);
    result.process_second_moments=std::move(moments.process);result.measurement_second_moments=std::move(moments.measurement);
    result.log_likelihood=moments.likelihood;result.likelihood_history.push_back(result.log_likelihood);result.verified_estimate=true;
}
} // namespace

LinearGaussianNoiseEmResult fit_linear_gaussian_noise_em(
    const DiscreteStateSpace& model,const Matrix& inputs,const Matrix& measurements,
    const std::vector<bool>& mask,const Vector& prior,const Matrix& P0,const Matrix& Q0,
    const Matrix& R0,const LinearGaussianNoiseEmOptions& o) {
    validate(model);
    const auto n=model.A.rows(),m=model.B.cols(),p=model.C.rows(),N=measurements.cols();
    if(p<=0||N<=0||measurements.rows()!=p||inputs.rows()!=m||
       (inputs.cols()!=N&&!(m==0&&inputs.cols()==0))||!inputs.allFinite()||prior.size()!=n||!prior.allFinite()||
       (!mask.empty()&&mask.size()!=static_cast<std::size_t>(N))||(!o.estimate_process&&!o.estimate_measurement)||
       (o.estimate_process&&N<2)||o.maximum_e_steps==0||!(o.relative_parameter_tolerance>0.)||
       !std::isfinite(o.relative_parameter_tolerance)||!(o.relative_likelihood_tolerance>0.)||!std::isfinite(o.relative_likelihood_tolerance))
        throw std::invalid_argument("Invalid EM dimensions, prior, data mask, estimate flags, or budgets/tolerances");
    LinearGaussianNoiseEmResult result;
    for(Eigen::Index k=0;k<N;++k)if(observed(mask,static_cast<std::size_t>(k))){
        if(!measurements.col(k).allFinite())throw std::invalid_argument("Observed EM measurement columns must be finite");
        ++result.observed_count;
    }
    if(result.observed_count==0)throw std::invalid_argument("EM requires at least one observed measurement node");
    result.workspace_entries=workspace_bound(static_cast<std::size_t>(n),static_cast<std::size_t>(m),static_cast<std::size_t>(p),static_cast<std::size_t>(N),o);
    covariance_input(P0,n,"EM prior covariance");covariance_input(Q0,n,"EM process covariance");covariance_input(R0,p,"EM measurement covariance");
    floor_input(Q0,o.process_variance_floor,o.estimate_process,"EM process");floor_input(R0,o.measurement_variance_floor,o.estimate_measurement,"EM measurement");
    validate_measurement_spd(R0);
    result.likelihood_history.reserve(std::min(o.maximum_e_steps,checked_add(o.maximum_iterations,1)));
    std::vector<RtsInterval> intervals;intervals.reserve(static_cast<std::size_t>(N-1));
    for(Eigen::Index k=0;k+1<N;++k){
        const Vector u=input_at(inputs,k);Vector offset;
        if(m){offset=-residual(Vector::Zero(n),model.B,u);if(!offset.allFinite()){
            result.failed_interval=static_cast<std::size_t>(k);result.message="EM affine interval offset not representable";return result;}}
        intervals.push_back({model.A,Q0,std::move(offset)});
    }
    auto initial=evaluate(model,inputs,measurements,mask,prior,P0,Q0,R0,intervals,o,result);
    if(!initial.value){record_failure(result,std::move(initial));return result;}
    commit(result,Q0,R0,std::move(*initial.value),o);
    result.status=NumericalStatus::max_iterations;result.message="EM covariance update or E-step budget exhausted";
    if(o.maximum_iterations==0)return result;
    while(result.accepted_iterations<o.maximum_iterations){
        if(result.relative_fixed_point_change==0.){result.status=NumericalStatus::success;result.message.clear();return result;}
        if(result.attempted_e_steps>=o.maximum_e_steps)return result;
        Matrix q=result.process_covariance,r=result.measurement_covariance;
        if(o.estimate_process)q.diagonal()=target(result.process_second_moments,o.process_variance_floor);
        if(o.estimate_measurement)r.diagonal()=target(result.measurement_second_moments,o.measurement_variance_floor);
        auto next=evaluate(model,inputs,measurements,mask,prior,P0,q,r,intervals,o,result);
        if(!next.value){record_failure(result,std::move(next));return result;}
        const double old=result.log_likelihood,newer=next.value->likelihood;
        if(newer<old){result.status=NumericalStatus::tolerance_not_met;result.message="EM candidate decreased computed observed likelihood; previous pair retained";return result;}
        const double scale=std::max({1.,std::abs(newer),std::abs(old)});
        const double change=old<0.&&newer>0.?newer/scale-old/scale:(newer-old)/scale;
        commit(result,std::move(q),std::move(r),std::move(*next.value),o);++result.accepted_iterations;
        if(result.relative_fixed_point_change==0.||
           (result.relative_fixed_point_change<=o.relative_parameter_tolerance&&change<=o.relative_likelihood_tolerance)){
            result.status=NumericalStatus::success;result.message.clear();return result;}
    }
    return result;
}
} // namespace control_library
