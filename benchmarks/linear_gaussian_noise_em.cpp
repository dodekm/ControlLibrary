// Independent public-header consumer & calibrated timing fixture. No private
// implementation header. The reference forms the unconditional joint observed
// Gaussian directly, not a second filter or smoother.
#include <control_library/control_library.hpp>
#include <Eigen/Cholesky>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace control_library;
namespace {
using Clock=std::chrono::steady_clock;
volatile double sink=0.;
struct Fixture {
    DiscreteStateSpace model;
    Matrix U,Y,P,Q,R;
    Vector prior;
    std::vector<bool> mask;
    LinearGaussianNoiseEmOptions options;
    std::string name;
};
Fixture fixture(Eigen::Index n,Eigen::Index p,Eigen::Index N,bool qfit,bool rfit,bool missing,const std::string& tag){
    Fixture f; f.name=tag;
    Matrix A=Matrix::Zero(n,n),B(n,1),C(p,n),D(p,1);
    for(Eigen::Index i=0;i<n;++i){
        A(i,i)=.60+.02*double(i%4);B(i,0)=.10+double(i%5)*.02;
        if(i+1<n){A(i,i+1)=.075;A(i+1,i)=-.035;}
    }
    for(Eigen::Index i=0;i<p;++i){
        D(i,0)=.035*double(i+1);
        for(Eigen::Index j=0;j<n;++j)C(i,j)= (i==j?1.:0.)+.15*std::cos(.4*double((i+1)*(j+1)))/std::sqrt(double(n));
    }
    f.model={A,B,C,D,1.};f.P=Matrix::Identity(n,n);f.Q=Matrix::Zero(n,n);f.R=Matrix::Zero(p,p);f.prior=Vector::Zero(n);
    for(Eigen::Index i=0;i<n;++i){f.P(i,i)=.7+.02*double(i%7);f.Q(i,i)=.4+.03*double(i%3);f.prior(i)=.15*std::sin(double(i+1));if(!qfit&&i+1<n)f.Q(i,i+1)=f.Q(i+1,i)=.04;}
    for(Eigen::Index i=0;i<p;++i){f.R(i,i)=.5+.04*double(i%3);if(!rfit&&i+1<p)f.R(i,i+1)=f.R(i+1,i)=.06;}
    f.options.estimate_process=qfit;f.options.estimate_measurement=rfit;
    if(qfit)f.options.process_variance_floor=Vector::Constant(n,.015);
    if(rfit)f.options.measurement_variance_floor=Vector::Constant(p,.015);
    f.options.maximum_iterations=3;f.options.maximum_e_steps=4;
    f.options.relative_parameter_tolerance=1e-12;f.options.relative_likelihood_tolerance=1e-12;
    f.mask.resize(static_cast<std::size_t>(N),true);f.U.resize(1,N);f.Y.resize(p,N);
    Vector state=f.prior;
    for(Eigen::Index k=0;k<N;++k){
        const double t=double(k+1),u=.45*std::sin(.22*t)+.18*std::cos(.07*t);f.U(0,k)=u;
        f.Y.col(k)=C*state+D.col(0)*u;
        for(Eigen::Index i=0;i<p;++i)f.Y(i,k)+=.4*std::sin(.83*t+.52*double(i+1))+.22*std::cos(.29*t*double(i+1));
        if(missing&&k%7==3){f.mask[static_cast<std::size_t>(k)]=false;f.Y.col(k).setConstant(std::numeric_limits<double>::quiet_NaN());}
        state=A*state+B.col(0)*u;
        for(Eigen::Index i=0;i<n;++i)state(i)+=.31*std::sin(.97*t+.13*double(i+1))+.17*std::cos(.41*t*double(i+1));
    }
    return f;
}
struct DenseReference {double likelihood{};Vector q,r;Eigen::Index observation_dimension{};};
DenseReference reference(const Fixture& f,const Matrix& Q,const Matrix& R,bool moments){
    const auto n=f.model.A.rows(),p=f.model.C.rows(),N=f.Y.cols();
    const Matrix& A=f.model.A;const Matrix& C=f.model.C;
    std::vector<Eigen::Index> slot(static_cast<std::size_t>(N),-1);Eigen::Index D=0;
    for(Eigen::Index k=0;k<N;++k)if(f.mask[static_cast<std::size_t>(k)]){slot[static_cast<std::size_t>(k)]=D;D+=p;}
    Matrix joint=Matrix::Zero(D,D);Vector y(D),mu=f.prior;Matrix P=f.P;
    for(Eigen::Index k=0;k<N;++k){
        const auto i=slot[static_cast<std::size_t>(k)];
        if(i>=0){
            y.segment(i,p)=f.Y.col(k)-C*mu-f.model.D*f.U.col(k);
            Matrix cross=C*P;
            joint.block(i,i,p,p)=cross*C.transpose()+R;
            for(Eigen::Index l=k+1;l<N;++l){
                // Cov(y_k,x_{k+1})=C P_k A^T; future process noise independent.
                cross=(cross*A.transpose()).eval();const auto j=slot[static_cast<std::size_t>(l)];
                if(j>=0){joint.block(i,j,p,p)=cross*C.transpose();joint.block(j,i,p,p)=joint.block(i,j,p,p).transpose();}
            }
        }
        if(k+1<N){mu=(A*mu+f.model.B*f.U.col(k)).eval();P=(A*P*A.transpose()+Q).eval();}
    }
    // Direct observed joint Gaussian, no state-conditioned filter recursion.
    const Eigen::LLT<Matrix> factor(joint);
    if(factor.info()!=Eigen::Success)throw std::runtime_error("Independent joint Gaussian factorization failed");
    const Vector whitened=factor.matrixL().solve(y);
    DenseReference ref;ref.observation_dimension=D;
    ref.likelihood=-.5*(double(D)*std::log(2.*std::acos(-1.))+2.*factor.matrixLLT().diagonal().array().log().sum()+whitened.squaredNorm());
    if(!moments)return ref;
    // Conditioning the independent latent process/measurement noise directly
    // (not reconstructing smoothed state moments or lag covariances) provides
    // a separate expectation-step statistic oracle.
    if(f.options.estimate_process){
        ref.q=Vector::Zero(n);
        for(Eigen::Index k=0;k<N-1;++k){
            Matrix cross=Matrix::Zero(n,D),cov=Q;
            for(Eigen::Index l=k+1;l<N;++l){
                const auto j=slot[static_cast<std::size_t>(l)];if(j>=0)cross.block(0,j,n,p)=cov*C.transpose();
                cov=(cov*A.transpose()).eval();
            }
            const Matrix X=factor.matrixL().solve(cross.transpose());
            const Vector mean=X.transpose()*whitened;
            ref.q+=Q.diagonal()-X.colwise().squaredNorm().transpose()+mean.cwiseProduct(mean);
        }
        ref.q/=double(N-1);
    }
    if(f.options.estimate_measurement){
        ref.r=Vector::Zero(p);Eigen::Index observations=0;
        for(Eigen::Index k=0;k<N;++k){const auto j=slot[static_cast<std::size_t>(k)];if(j<0)continue;++observations;
            Matrix cross=Matrix::Zero(D,p);cross.block(j,0,p,p)=R;
            const Matrix X=factor.matrixL().solve(cross);const Vector mean=X.transpose()*whitened;
            ref.r+=R.diagonal()-X.colwise().squaredNorm().transpose()+mean.cwiseProduct(mean);
        }
        ref.r/=double(observations);
    }
    return ref;
}
LinearGaussianNoiseEmResult run(const Fixture& f){return fit_linear_gaussian_noise_em(f.model,f.U,f.Y,f.mask,f.prior,f.P,f.Q,f.R,f.options);}
void validate(const Fixture& f,bool moments){
    const auto a=run(f);const auto n=f.model.A.rows(),p=f.model.C.rows(),N=f.Y.cols();
    if(!a.verified_estimate||a.accepted_iterations!=3||a.attempted_e_steps!=4||a.status!=NumericalStatus::max_iterations||
       a.predictions!=4*static_cast<std::size_t>(N-1)||a.corrections!=4*a.observed_count||a.smoother_calls!=4||
       a.likelihood_history.size()!=4||a.log_likelihood!=a.likelihood_history.back()){
        std::cerr<<f.name<<" status="<<int(a.status)<<" accepted="<<a.accepted_iterations<<" attempted="<<a.attempted_e_steps<<" message="<<a.message<<'\n';throw std::runtime_error("Public EM consumer work/status mismatch");}
    for(std::size_t k=1;k<a.likelihood_history.size();++k)if(a.likelihood_history[k]<a.likelihood_history[k-1])throw std::runtime_error("Likelihood decreased");
    if((!f.options.estimate_process&&a.process_covariance!=f.Q)||(!f.options.estimate_measurement&&a.measurement_covariance!=f.R))throw std::runtime_error("Fixed full block changed");
    if((f.options.estimate_process&&!a.process_covariance.isDiagonal(0.))||(f.options.estimate_measurement&&!a.measurement_covariance.isDiagonal(0.)))throw std::runtime_error("Estimated block no longer diagonal");
    const auto rb=Clock::now();const auto first=reference(f,f.Q,f.R,false);const auto last=reference(f,a.process_covariance,a.measurement_covariance,moments);
    const double reference_ms=std::chrono::duration<double,std::milli>(Clock::now()-rb).count();
    const double e0=std::abs(a.likelihood_history.front()-first.likelihood)/std::max(1.,std::abs(first.likelihood));
    const double e1=std::abs(a.log_likelihood-last.likelihood)/std::max(1.,std::abs(last.likelihood));
    double qdiff=0.,rdiff=0.;if(moments&&last.q.size())qdiff=(a.process_second_moments-last.q).cwiseAbs().maxCoeff();if(moments&&last.r.size())rdiff=(a.measurement_second_moments-last.r).cwiseAbs().maxCoeff();
    if(e0>3e-11||e1>3e-11||qdiff>3e-10||rdiff>3e-10)throw std::runtime_error("Independent observed joint Gaussian likelihood or conditional moment discrepancy");
    std::cout<<std::setprecision(13)<<"PASS "<<f.name<<" n="<<n<<" p="<<p<<" N="<<N<<" observed="<<a.observed_count<<" Qfit="<<f.options.estimate_process<<" Rfit="<<f.options.estimate_measurement
       <<" initial_ll="<<a.likelihood_history.front()<<" final_ll="<<a.log_likelihood<<" ll_relative_error="<<e0<<","<<e1<<" moments_checked="<<moments<<" moment_abs_error="<<qdiff<<","<<rdiff
       <<" accepted="<<a.accepted_iterations<<" E="<<a.attempted_e_steps<<" predict="<<a.predictions<<" correct="<<a.corrections<<" score_factors="<<a.likelihood_factorizations<<" RTS="<<a.smoother_calls
       <<" score_replays="<<a.exact_likelihood_covariance_replays<<" moment_replays="<<a.exact_covariance_moment_replays<<" tracked_entries="<<a.workspace_entries<<" tracked_MiB="<<double(a.workspace_entries)*8./1048576.
       <<" joint_dim="<<last.observation_dimension<<" oracle_total_ms="<<reference_ms<<'\n';
    // Absolute fixture timings, not a library comparison/speedup. Independent
    // reference is validated separately and not timed within EM batches.
    auto batch=[&](int count){const auto start=Clock::now();for(int k=0;k<count;++k){const auto r=run(f);if(r.accepted_iterations!=a.accepted_iterations||r.attempted_e_steps!=a.attempted_e_steps||r.log_likelihood!=a.log_likelihood)throw std::runtime_error("Nondeterministic benchmark work/result");sink=sink+r.log_likelihood;}return std::chrono::duration<double>(Clock::now()-start).count();};
    int count=1;while(count<4096&&batch(count)<.025)count*=2;
    std::vector<double> milliseconds;for(int j=0;j<9;++j)milliseconds.push_back(1e3*batch(count)/count);
    std::sort(milliseconds.begin(),milliseconds.end());std::cout<<"TIME "<<f.name<<" repetitions="<<count<<" milliseconds median="<<milliseconds[4]<<" range="<<milliseconds.front()<<","<<milliseconds.back()<<" all:";for(double v:milliseconds)std::cout<<" "<<v;std::cout<<'\n';
}
}
int main(){
    // Ordinary and longer time series, larger coupled state model, both
    // possible fixed covariance blocks and both-fit route. All are synthetic.
    validate(fixture(1,1,32,false,true,false,"scalar_R_32"),true);
    validate(fixture(1,1,128,false,true,true,"scalar_R_128"),false);
    validate(fixture(1,1,512,false,true,true,"scalar_R_512"),false);
    validate(fixture(1,1,1024,false,true,true,"scalar_R_1024"),false);
    validate(fixture(4,2,48,true,false,true,"coupled_Q_4"),true);
    validate(fixture(4,2,48,false,true,true,"coupled_R_4"),true);
    validate(fixture(4,2,48,true,true,true,"coupled_both_4"),true);
    validate(fixture(16,4,48,true,false,true,"coupled_Q_16"),true);
    validate(fixture(32,4,48,false,true,true,"coupled_R_32"),true);
}
