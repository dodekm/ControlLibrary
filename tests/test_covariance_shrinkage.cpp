#include <control_library/covariance_shrinkage.hpp>
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <cfenv>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace control_library;
namespace {
const double inf=std::numeric_limits<double>::infinity(),eps=std::numeric_limits<double>::epsilon();
void check(bool yes,const char* what){if(!yes)throw std::runtime_error(what);}
void near(double got,double want,double tol,const char* what){
    if(!std::isfinite(got)||std::abs(got-want)>tol*(1.+std::abs(want))){
        std::cerr<<what<<" actual="<<got<<" expected="<<want<<'\n';throw std::runtime_error(what);}
}
void relative(double got,double want,double tol,const char* what){
    if(!std::isfinite(got)||std::abs(got-want)>tol*std::abs(want)){
        std::cerr<<what<<" actual="<<got<<" expected="<<want<<'\n';throw std::runtime_error(what);}
}
void rational(){
    Matrix x(8,2);x<<2.,0.,-2.,0.,2.,0.,-2.,0.,0.,1.,0.,-1.,0.,1.,0.,-1.;
    CovarianceShrinkageOptions o;o.known_mean=Vector::Zero(2);
    auto r=estimate_covariance_shrinkage(x,o);
    check(r.complete()&&r.mean_known&&r.degrees_of_freedom==8&&r.positive_definite_verified&&r.physical_root_representable,"known mean OAS");
    near(r.empirical_covariance(0,0),2.,1e-14,"known mean empirical variance");near(r.empirical_covariance(1,1),.5,1e-14,"known mean second variance");
    near(r.target_variance.value,1.25,1e-14,"target variance");near(r.anisotropy.value,1.125,1e-14,"shape");
    near(r.intensity,25./36.,1e-14,"original OAS p=2 formula");
    near(r.covariance(0,0),(11./36.)*2.+(25./36.)*1.25,2e-14,"shrunk variance");
    near(r.covariance(1,1),(11./36.)*.5+(25./36.)*1.25,2e-14,"shrunk second variance");
    check(r.covariance(0,1)==0.&&r.fast_pairs+r.exact_pairs==3,"pair count");
    check((r.physical_root*r.physical_root.transpose()-r.covariance).norm()<1e-14,"physical root");
    o.known_mean.resize(0);r=estimate_covariance_shrinkage(x,o);
    check(r.complete()&&!r.mean_known&&r.degrees_of_freedom==7,"estimated mean degrees of freedom");
    near(r.empirical_covariance(0,0),16./7.,1e-14,"estimated mean divisor");near(r.intensity,50./63.,1e-14,"estimated mean OAS formula");
    near(r.mean.norm(),0.,0.,"estimated zero mean");
    o.method=CovarianceShrinkageMethod::fixed;o.fixed_intensity=.25;
    r=estimate_covariance_shrinkage(x,o);check(r.complete()&&r.intensity==.25&&r.retention.value==.75,"fixed intensity");
    near(r.covariance(0,0),.75*16./7.+.25*10./7.,2e-14,"fixed shrinkage");
    o.fixed_intensity=0.;o.variable_scales.resize(2);o.variable_scales<<3.,.7;
    r=estimate_covariance_shrinkage(x,o);check(r.complete()&&r.covariance==r.empirical_covariance,"exact fixed zero physical identity");
    Matrix scalar(5,1);scalar<<1.,2.,3.,4.,5.;o={};o.variable_scales=Vector::Constant(1,3.7);
    r=estimate_covariance_shrinkage(scalar,o);check(r.complete()&&r.intensity==1.&&r.covariance==r.empirical_covariance&&r.positive_definite_verified,"scalar target equals empirical");
    near(r.covariance(0,0),2.5,2e-14,"scalar variance");
    // Independent exact rational division witnesses: rounding the raw
    // numerator first and dividing gives a one-ULP wrong normalized result.
    scalar.resize(3,1);scalar<<0x1.ef7f920d36ed4p-5,0x1.c8eb659dfcb4cp+0,0x1.07ed55e417d13p+4;
    o={};o.known_mean=Vector::Zero(1);o.force_exact_covariance=true;
    r=estimate_covariance_shrinkage(scalar,o);
    check(r.complete()&&r.empirical_covariance(0,0)==0x1.6f0d4cf68da2ep+6,"correct exact covariance quotient rounding");
    scalar<<0x1.61652ed44a868p-2,-0x1.4d733eeb57c0ep+4,0x1.d6aa13a0d4590p-9;
    o={};r=estimate_covariance_shrinkage(scalar,o);
    check(r.complete()&&r.mean(0)==-0x1.b529467f376aep+2,"correct exact mean quotient rounding");
    Matrix zero=Matrix::Constant(4,3,7.);r=estimate_covariance_shrinkage(zero);
    check(r.complete()&&r.zero_variance&&r.intensity==1.&&!r.positive_definite_verified&&r.root_factorizations==0&&r.covariance.isZero(0.),"zero variance no fabricated SPD");
    check(r.mean==Vector::Constant(3,7.),"constant mean");
    Matrix rank(2,3);rank<<1.,2.,3.,-1.,-2.,-3.;o={};o.method=CovarianceShrinkageMethod::fixed;o.fixed_intensity=0.;
    r=estimate_covariance_shrinkage(rank,o);check(r.complete()&&!r.positive_definite_verified&&r.root_factorizations==1,"rank deficient raw covariance no floor");
    o.fixed_intensity=0x1p-100;r=estimate_covariance_shrinkage(rank,o);
    check(r.complete()&&r.intensity>0.&&!r.positive_definite_verified,"tiny shrinkage does not floor unresolved physical SPD");
    o.fixed_intensity=.5;r=estimate_covariance_shrinkage(rank,o);
    check(r.complete()&&r.positive_definite_verified&&r.covariance_representable,"positive shrinkage resolves rank deficient estimate");
    o.compute_root=false;r=estimate_covariance_shrinkage(rank,o);
    check(r.complete()&&r.root_factorizations==0&&!r.positive_definite_verified&&r.normalized_covariance_available,"optional root skipped");
}
struct Reference{Matrix empirical,shrunk;Vector mean;double intensity,target,anisotropy;};
Reference direct(const Matrix& x,const CovarianceShrinkageOptions& o){
    using LD=long double;using LM=Eigen::Matrix<LD,Eigen::Dynamic,Eigen::Dynamic>;using LV=Eigen::Matrix<LD,Eigen::Dynamic,1>;
    const Eigen::Index n=x.rows(),p=x.cols();const bool known=o.known_mean.size()!=0;const Eigen::Index nu=known?n:n-1;
    LV mean=known?LV(o.known_mean.cast<LD>()):LV(x.cast<LD>().colwise().mean().transpose()),scale=o.variable_scales.size()?LV(o.variable_scales.cast<LD>()):LV::Ones(p);
    LM S=LM::Zero(p,p);
    for(Eigen::Index i=0;i<n;++i){const LV d=x.row(i).transpose().cast<LD>()-mean;S+=d*d.transpose();}
    S/=static_cast<LD>(nu);
    const LM C=scale.cwiseInverse().asDiagonal()*S*scale.cwiseInverse().asDiagonal();
    const LD T=C.trace(),Q=C.squaredNorm(),A=Q-T*T/static_cast<LD>(p),target=T/static_cast<LD>(p);
    const LD alpha=o.method==CovarianceShrinkageMethod::fixed?o.fixed_intensity:(p==1||A<=0.?1.L:
        std::min(1.L,((1.L-2.L/p)*Q+T*T)/((static_cast<LD>(nu)+1.L-2.L/p)*A)));
    const LM estimate=scale.asDiagonal()*((1.L-alpha)*C+alpha*target*LM::Identity(p,p))*scale.asDiagonal();
    return {S.cast<double>(),estimate.cast<double>(),mean.cast<double>(),static_cast<double>(alpha),static_cast<double>(target),static_cast<double>(std::max(0.L,A))};
}
void random_references(){
    std::mt19937_64 gen(0x482d6);std::normal_distribution<double> normal(0.,1.);
    std::size_t refs=0,fast_pairs=0,exact_pairs=0;double max_raw=0.,max_cov=0.,max_alpha=0.,max_target=0.,max_root=0.;
    for(int trial=0;trial<96;++trial){
        const Eigen::Index n=3+trial%23,p=2+trial%7;Matrix A(n,p),mix(p,p);
        for(Eigen::Index i=0;i<A.size();++i)A.data()[i]=normal(gen);
        for(Eigen::Index i=0;i<mix.size();++i)mix.data()[i]=normal(gen)*.4;
        mix.diagonal().array()+=1.;
        Matrix x=A*mix;CovarianceShrinkageOptions o;o.variable_scales.resize(p);Vector offset(p);
        for(Eigen::Index j=0;j<p;++j){offset(j)=normal(gen)*2.;o.variable_scales(j)=std::exp(.4*normal(gen));x.col(j).array()+=offset(j);}
        if(trial%2)o.known_mean=offset;
        if(trial%3==0){o.method=CovarianceShrinkageMethod::fixed;o.fixed_intensity=.2;}
        const auto ref=direct(x,o);const auto r=estimate_covariance_shrinkage(x,o);
        o.force_exact_covariance=true;const auto exact=estimate_covariance_shrinkage(x,o);
        check(r.complete()&&exact.complete()&&r.positive_definite_verified&&exact.positive_definite_verified,"dense reference status");
        check(r.fast_pairs+r.exact_pairs==static_cast<std::size_t>(p*(p+1)/2)&&exact.fast_pairs==0&&exact.exact_pairs==static_cast<std::size_t>(p*(p+1)/2),"dense reference exact pair count");
        max_raw=std::max(max_raw,(r.empirical_covariance-ref.empirical).cwiseAbs().maxCoeff());
        max_cov=std::max(max_cov,(r.covariance-ref.shrunk).cwiseAbs().maxCoeff());max_alpha=std::max(max_alpha,std::abs(r.intensity-ref.intensity));
        max_target=std::max(max_target,std::abs(r.target_variance.value-ref.target));max_root=std::max(max_root,(r.physical_root*r.physical_root.transpose()-ref.shrunk).cwiseAbs().maxCoeff());
        check((r.empirical_covariance-ref.empirical).norm()<2e-12&&(exact.empirical_covariance-ref.empirical).norm()<2e-12,"reference empirical covariance");
        check((r.covariance-ref.shrunk).norm()<2e-12&&(exact.covariance-ref.shrunk).norm()<2e-12,"reference shrunk covariance");
        check((r.mean-ref.mean).norm()<1e-13,"reference mean");
        near(r.intensity,ref.intensity,3e-13,"reference OAS intensity");near(exact.intensity,ref.intensity,3e-13,"reference exact OAS intensity");
        near(r.target_variance.value,ref.target,3e-13,"reference target");near(r.anisotropy.value,ref.anisotropy,3e-13,"reference shape");
        check((r.physical_root*r.physical_root.transpose()-r.covariance).norm()<2e-12,"reference root");
        fast_pairs+=r.fast_pairs;exact_pairs+=r.exact_pairs;++refs;
    }
    std::cout<<"independent long-double centered covariance/OAS references="<<refs<<" max_empirical="<<max_raw<<" max_shrunk="<<max_cov
        <<" max_intensity="<<max_alpha<<" max_target="<<max_target<<" max_root="<<max_root<<" fast_pairs="<<fast_pairs<<" exact_pairs="<<exact_pairs<<'\n';
}
void extremes(){
    const double H=0x1p800;Matrix x(4,2);x<<H,H,H,-H,1.,1.,-1.,-1.;CovarianceShrinkageOptions o;
    o.method=CovarianceShrinkageMethod::fixed;o.fixed_intensity=.5;
    auto r=estimate_covariance_shrinkage(x,o);
    check(r.complete()&&r.exact_pairs==3&&!r.empirical_covariance_representable&&!r.covariance_representable,"wide exact covariance physical range");
    near(r.empirical_covariance(0,1),2./3.,0.,"hidden original cross term");near(r.covariance(0,1),1./3.,0.,"hidden shrunk cross term");
    check(!r.normalized_covariance_available&&!r.positive_definite_verified&&r.root_factorizations==0,"no rounded-away scaled cross for root");
    check(r.covariance_fractions(0,0)>0.&&r.covariance_exponents(0,0)>1500,"physical covariance retained scaled");
    // Huge offset with representable one-ulp variations, exact estimated mean.
    x.resize(3,2);const double offset=0x1p100,step=0x1p48;
    x<<offset+step,offset-step,offset,offset,offset-step,offset+step;
    o={};o.method=CovarianceShrinkageMethod::fixed;o.fixed_intensity=0.;
    r=estimate_covariance_shrinkage(x,o);
    check(r.complete()&&r.mean(0)==offset&&r.mean(1)==offset,"huge offset mean");
    relative(r.empirical_covariance(0,0),step*step,2e-15,"offset variance");relative(r.empirical_covariance(0,1),-step*step,2e-15,"offset cross variance");
    // Opposite physical variance exponents, explicit standardized target.
    Matrix z(6,2);z<<1.,2.,2.,1.,-1.,-2.,-2.,-1.,1.,-1.,-1.,1.;
    o={};o.known_mean=Vector::Zero(2);const auto base=estimate_covariance_shrinkage(z,o);
    o.variable_scales.resize(2);o.variable_scales<<0x1p450,0x1p-450;
    x=z*o.variable_scales.asDiagonal();r=estimate_covariance_shrinkage(x,o);
    check(r.complete()&&r.covariance_representable&&r.physical_root_representable&&r.positive_definite_verified,"opposite physical variance units");
    near(r.intensity,base.intensity,1e-14,"unit-equivalent OAS intensity");
    relative(r.covariance(0,0),base.covariance(0,0)*0x1p900,2e-14,"large physical variance");
    relative(r.covariance(1,1),base.covariance(1,1)*0x1p-900,2e-14,"small physical variance");
    near(r.covariance(0,1),base.covariance(0,1),2e-14,"scaled cross covariance");
    // Positive anisotropy in a nearly spherical sample does not vanish
    // through subtraction of the squared trace.
    x.resize(2,2);x<<1.,0.,0.,std::nextafter(1.,inf);o={};o.known_mean=Vector::Zero(2);o.force_exact_covariance=true;
    r=estimate_covariance_shrinkage(x,o);
    check(r.complete()&&r.intensity==1.&&r.anisotropy.fraction>0.&&r.anisotropy.value>0.,"near-spherical nonnegative shape");
    const double d=r.empirical_covariance(0,0)-r.empirical_covariance(1,1);
    relative(r.anisotropy.value,d*d/2.,0.,"diagonal-difference shape");
    // OAS cutoff exactly at one then a slightly more anisotropic
    // represented empirical covariance: verify the small positive retention.
    x=Matrix::Zero(8,2);x.col(0).head(6)<<1.,-1.,1.,-1.,1.,-1.;x(6,1)=1.;x(7,1)=-1.;
    r=estimate_covariance_shrinkage(x,o);check(r.complete()&&r.intensity==1.&&r.retention.value==0.,"exact OAS cap boundary");
    x(0,0)=std::nextafter(1.,inf);r=estimate_covariance_shrinkage(x,o);
    check(r.complete()&&r.retention.fraction>0.,"strict positive OAS retention near rounded cap");
    // Independent represented diagonal witness: a=.75 and b=nextafter(.25,0)
    // make 8*(a-b)^2-2*(a+b)^2 strictly positive although rounded totals tie.
    x(0,0)=1.;x(6,1)=std::nextafter(1.,0.);r=estimate_covariance_shrinkage(x,o);
    check(r.complete()&&r.empirical_covariance(0,0)==.75&&r.empirical_covariance(1,1)==std::nextafter(.25,0.)&&
        r.retention.fraction>0.&&r.exact_oas_cap_check,"exact OAS cutoff sign despite rounded moment tie");
    relative(r.retention.value,0x1.7ffffffffffffp-53,2e-14,"exact represented cap retention");
    // Tiny physical variance can round to zero while root remains resolved.
    x.resize(2,1);x<<0x1p-800,-0x1p-800;o={};o.known_mean=Vector::Zero(1);
    r=estimate_covariance_shrinkage(x,o);
    check(r.complete()&&!r.covariance_representable&&r.covariance(0,0)==0.&&r.covariance_fractions(0,0)>0.&&r.positive_definite_verified&&r.physical_root_representable,"tiny covariance and scaled root");
    relative(r.physical_root(0,0),0x1p-800,0.,"tiny physical root");
    x<<0x1p800,-0x1p800;r=estimate_covariance_shrinkage(x,o);
    check(r.complete()&&!r.covariance_representable&&r.covariance(0,0)==inf&&r.positive_definite_verified&&r.physical_root_representable,"huge covariance scaled root");
    relative(r.physical_root(0,0),0x1p800,0.,"huge physical root");
}
void exact_unknown_mean_compression(){
    // The compressed represented column sum must remain available unrounded
    // to the exact centered covariance calculation, not just its displayed mean.
    Matrix x=Matrix::Zero(32,2);x(0,0)=0x1p53;x(1,0)=1.;x(2,0)=-0x1p53;x(1,1)=1.;
    CovarianceShrinkageOptions o;o.force_exact_covariance=true;o.method=CovarianceShrinkageMethod::fixed;o.fixed_intensity=0.;
    auto r=estimate_covariance_shrinkage(x,o);
    check(r.complete()&&r.mean==Vector::Constant(2,1./32.)&&r.exact_pairs==3&&
          r.empirical_covariance(0,1)==1./32.&&r.empirical_covariance(1,0)==1./32.,
          "Exact represented mean pair preserves original cross covariance tail");
    // Three separated binary components cannot be silently rounded to two.
    // The original exact accumulator replay sees cancellation of every tail.
    x.setZero();x(0,0)=1.;x(1,0)=0x1p-60;x(2,0)=0x1p-120;x(3,0)=-1.;x(4,0)=-0x1p-60;x(5,0)=-0x1p-120;x(1,1)=1.;
    r=estimate_covariance_shrinkage(x,o);
    check(r.complete()&&r.mean(0)==0.&&r.mean(1)==1./32.&&r.exact_pairs==3,
          "Third exact component triggers whole-column replay");
    relative(r.empirical_covariance(0,1),0x1p-60/31.,2e-15,"Replayed mean retains physical cross tail");
    const double m=std::numeric_limits<double>::max(),d=std::numeric_limits<double>::denorm_min();
    x=Matrix::Zero(32,1);x(0,0)=m;x(1,0)=m;x(2,0)=-m;x(3,0)=-m;
    r=estimate_covariance_shrinkage(x,o);
    check(r.complete()&&r.mean(0)==0.&&!r.empirical_covariance_representable&&r.empirical_fractions(0,0)>0.,
          "Nonfinite partial sum replays exact finite mean and scaled variance");
    x.setConstant(d);r=estimate_covariance_shrinkage(x,o);
    check(r.complete()&&r.mean(0)==d&&r.zero_variance&&r.mean_representable,"Exact subnormal mean survives compression");
    // Unknown mean, nu=18, two disjoint centered channels with diagonal
    // variance ratio 2:1 at the exact OAS cap. A representable decrement in
    // the smaller channel must enter the exact cap sign calculation.
    x=Matrix::Zero(19,2);x(0,0)=1.;x(1,0)=-1.;
    x(2,1)=x(4,1)=.5;x(3,1)=x(5,1)=-.5;
    o={};o.force_exact_covariance=true;
    r=estimate_covariance_shrinkage(x,o);
    check(r.complete()&&r.mean.isZero(0.)&&r.exact_oas_cap_check&&r.intensity==1.&&r.retention.fraction==0.,
          "Unknown mean compressed exact sums preserve represented OAS cap");
    const double small=std::nextafter(.5,0.);x(2,1)=x(4,1)=small;x(3,1)=x(5,1)=-small;
    r=estimate_covariance_shrinkage(x,o);
    check(r.complete()&&r.exact_oas_cap_check&&r.retention.fraction>0.,
          "Unknown mean compressed exact sums preserve strict positive cap retention");
    // The compression proof assumes nearest-even; other rounding modes
    // retain the original accumulation. Restore the caller mode on exit.
    const int prior=std::fegetround();struct Restore {int mode;~Restore(){std::fesetround(mode);}} restore{prior};
    x=Matrix::Zero(33,1);x(0,0)=1.;x(1,0)=-1.;
    for(int mode:{FE_TONEAREST,FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO})if(std::fesetround(mode)==0){
        r=estimate_covariance_shrinkage(x,o);
        check(r.complete()&&r.mean(0)==0.,"All supported rounding modes retain exact zero mean");
    }
}

// Non-dyadic represented covariance quotients require the original
// signed midpoint comparisons, including actual adjacent corrections
// for the known-mean diagonal entries on this seven-row fixture.
void exact_pair_remainders(){
    const double a[]={.1,-.3,1.7,-2.1,3.141592653589793,.17,-.125};
    Matrix x(7,2);
    for(Eigen::Index i=0;i<7;++i){x(i,0)=a[i];x(i,1)=-a[(i+3)%7];}
    CovarianceShrinkageOptions o;o.force_exact_covariance=true;
    o.method=CovarianceShrinkageMethod::fixed;o.fixed_intensity=.25;
    o.known_mean=Vector::Zero(2);
    auto r=estimate_covariance_shrinkage(x,o);
    check(r.complete()&&r.exact_pairs==3&&r.fast_pairs==0&&
          r.empirical_covariance(0,0)==0x1.3c99e9c5be012p+1&&
          r.empirical_covariance(1,1)==0x1.3c99e9c5be012p+1&&
          r.empirical_covariance(1,0)==0x1.4203d43f9491ep-4&&
          r.empirical_covariance(0,1)==r.empirical_covariance(1,0),
          "Known-mean exact pair cache preserves actual adjacent quotient corrections");
    o.known_mean.resize(0);
    r=estimate_covariance_shrinkage(x,o);
    check(r.complete()&&r.exact_pairs==3&&r.fast_pairs==0&&
          r.mean(0)==0x1.7a61ad8423676p-2&&r.mean(1)==-0x1.7a61ad8423676p-2&&
          r.empirical_covariance(0,0)==0x1.5cfa65cc500e8p+1&&
          r.empirical_covariance(1,1)==0x1.5cfa65cc500e8p+1&&
          r.empirical_covariance(1,0)==0x1.010a7565a2eb6p-2,
          "Unknown-mean exact pair cache preserves original column-sum cross products");
    for(std::size_t cap:{0U,1U,2U}){
        o.maximum_exact_pairs=cap;r=estimate_covariance_shrinkage(x,o);
        check(!r.complete()&&r.status==NumericalStatus::max_iterations&&r.exact_pairs==cap&&
              r.empirical_covariance.size()==0,"Exact numerator reuse does not change pair budget or publish partial covariance");
    }
    o.maximum_exact_pairs=3;x.setConstant(.25);
    for(bool known:{false,true}){
        if(known)o.known_mean=Vector::Constant(2,.25);else o.known_mean.resize(0);
        r=estimate_covariance_shrinkage(x,o);
        check(r.complete()&&r.exact_pairs==3&&r.zero_variance&&r.empirical_fractions.isZero(0.),
              "Exact zero numerator retains zero covariance and original work count");
    }
}

void budget(){
    Matrix x(4,2);x<<1.,2.,3.,1.,4.,0.,-1.,2.;CovarianceShrinkageOptions o;o.force_exact_covariance=true;o.maximum_exact_pairs=1;
    auto r=estimate_covariance_shrinkage(x,o);check(r.status==NumericalStatus::max_iterations&&r.exact_pairs==1&&r.covariance.size()==0,"exact pair cap no partial covariance success");
    bool threw=false;try{o={};o.variable_scales=Vector::Zero(2);(void)estimate_covariance_shrinkage(x,o);}catch(const std::invalid_argument&){threw=true;}check(threw,"zero variable scale");
    threw=false;try{o={};o.known_mean=Vector::Zero(3);(void)estimate_covariance_shrinkage(x,o);}catch(const std::invalid_argument&){threw=true;}check(threw,"bad known mean dimension");
    threw=false;try{o={};o.fixed_intensity=1.1;(void)estimate_covariance_shrinkage(x,o);}catch(const std::invalid_argument&){threw=true;}check(threw,"invalid intensity");
    threw=false;try{o={};o.maximum_covariance_entries=3;(void)estimate_covariance_shrinkage(x,o);}catch(const std::length_error&){threw=true;}check(threw,"covariance storage cap");
    Matrix one=Matrix::Ones(1,3);
    threw=false;try{(void)estimate_covariance_shrinkage(one);}catch(const std::invalid_argument&){threw=true;}check(threw,"unknown one-sample mean");
    o={};o.known_mean=Vector::Zero(3);r=estimate_covariance_shrinkage(one,o);
    check(r.complete()&&r.degrees_of_freedom==1&&r.intensity==1.&&r.positive_definite_verified,"known one-sample OAS");
}
}
int main(){try{rational();random_references();extremes();exact_unknown_mean_compression();exact_pair_remainders();budget();std::cout<<"Covariance shrinkage tests passed\n";return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
