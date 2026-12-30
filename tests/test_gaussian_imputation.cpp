#include <control_library/gaussian_imputation.hpp>
#include <Eigen/Cholesky>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

using namespace control_library;
namespace {
const double inf=std::numeric_limits<double>::infinity(),nan=std::numeric_limits<double>::quiet_NaN();
constexpr double eps=std::numeric_limits<double>::epsilon();
void check(bool yes,const char* what){if(!yes)throw std::runtime_error(what);}
void near(double got,double want,double tol,const char* what){
    if(!std::isfinite(got)||std::abs(got-want)>tol*(1.+std::abs(want))){
        std::cerr<<what<<" got="<<got<<" expected="<<want<<'\n';throw std::runtime_error(what);}
}
void relative(double got,double want,double tol,const char* what){
    if(!std::isfinite(got)||std::abs(got-want)>tol*std::abs(want)){
        std::cerr<<what<<" got="<<got<<" expected="<<want<<'\n';throw std::runtime_error(what);}
}
const GaussianImputationPattern& pattern(const GaussianImputationResult& r,std::size_t row){
    return r.patterns.at(r.rows.at(row).pattern_index);
}
void conditional_cross_cancellation(){
    // Full prior well resolved; the missing covariance cross is exactly e-1.
    // Permute all coordinates, preserving observed index and missing order.
    std::array<int,3> order{0,1,2};
    do for(const double e:{std::nextafter(1.,0.),1.,std::nextafter(1.,2.)}){
        Matrix C(3,3);C<<3.,1.,3.,1.,2.,e,3.,e,5.;
        Matrix cov(3,3),records=Matrix::Constant(2,3,nan);
        GaussianObservationMask mask=GaussianObservationMask::Constant(2,3,false);
        for(int i=0;i<3;++i){
            for(int j=0;j<3;++j)cov(i,j)=C(order[i],order[j]);
            if(order[i]==0){mask.col(i).setConstant(true);records(0,i)=3.;records(1,i)=-3.;}
        }
        const Vector mean=Vector::Zero(3);
        GaussianImputationOptions uncached;uncached.cache_patterns=false;
        const auto r=impute_conditional_gaussian(records,mask,mean,cov);
        const auto u=impute_conditional_gaussian(records,mask,mean,cov,uncached);
        check(r.complete()&&u.complete()&&r.exact_small_factorizations==0&&u.exact_small_factorizations==0,
              "Well-resolved prior and conditional mask are still successful, with unchanged factor counters");
        const auto& P=pattern(r,0);const auto& Q=pattern(u,0);
        const double want=e-1.;
        check(P.conditional_covariance(0,1)==want&&P.conditional_covariance(1,0)==want&&
              std::scalbn(P.covariance_fractions(1,0),P.covariance_exponents(1,0))==want,
              "Original Schur cofactor preserves exact zero and signed adjacent conditional covariance");
        relative(P.conditional_root(1,0)*P.conditional_root(0,0),want,4*eps,
                 "Conditional root has the original signed cross or exact zero");
        check(P.root_representable&&P.covariance_representable&&P.conditional_root==Q.conditional_root&&
              P.conditional_covariance==Q.conditional_covariance&&r.conditional_means==u.conditional_means&&
              r.rows[0].observed_log_likelihood==u.rows[0].observed_log_likelihood,
              "Cached and uncached conditional cross recovery and observed-data parity");
        for(int j=0;j<3;++j){
            const double y=order[j]==1?1.:3.;
            check(r.conditional_means(0,j)==y&&r.conditional_means(1,j)==-y,
                  "Known conditional mean unaffected by uncertainty replay");
        }
    }while(std::next_permutation(order.begin(),order.end()));
    {
        const double t=std::scalbn(1./3.,-1022),u=0x1p-511;
        Matrix C(3,3);C<<3.,u,u,u,0x1p-1021,t,u,t,0x1p-1021;
        GaussianObservationMask observed(1,3);observed<<true,false,false;
        Matrix records(1,3);records<<0.,nan,nan;
        const auto r=impute_conditional_gaussian(records,observed,Vector::Zero(3),C);
        const auto& P=pattern(r,0);
        check(r.complete()&&P.root_representable&&!P.covariance_representable&&
              P.conditional_covariance(1,0)==0.&&std::signbit(P.conditional_covariance(1,0))&&
              P.covariance_fractions(1,0)==-2./3.&&P.covariance_exponents(1,0)==-1075&&
              P.conditional_root(1,0)<0.,
              "Physical covariance rounds to negative zero but nonzero scaled cross and root survive");
        C(1,2)=C(2,1)=std::nextafter(t,std::numeric_limits<double>::infinity());
        const auto s=impute_conditional_gaussian(records,observed,Vector::Zero(3),C);
        const auto& Q=pattern(s,0);
        check(s.complete()&&Q.root_representable&&Q.covariance_representable&&
              Q.conditional_covariance(1,0)==std::numeric_limits<double>::denorm_min()&&
              Q.covariance_fractions(1,0)==2./3.&&Q.covariance_exponents(1,0)==-1074&&
              Q.conditional_root(1,0)>0.,
              "Adjacent represented covariance yields positive subnormal physical cross");
    }
}
void analytic(){
    Vector mu(2);mu<<1.,2.;Matrix C(2,2);C<<4.,2.,2.,9.;
    Matrix x(5,2);x<<5.,nan,inf,-1.,nan,-inf,5.,-1.,nan,8.;
    GaussianObservationMask mask(5,2);mask<<true,false,false,true,false,false,true,true,false,true;
    const auto r=impute_conditional_gaussian(x,mask,mu,C);
    check(r.complete()&&r.prior_spd_verified&&r.completed_rows==5&&r.rows_attempted==5,"analytic status");
    check(r.prior_factorizations==1&&r.pattern_factorizations==1&&r.cached_pattern_reuses==1&&r.identity_factor_reuses==3,"analytic cache counters");
    check(r.patterns.size()==4&&r.retained_pattern_entries>0,"analytic mask count");
    check(r.conditional_means(0,0)==5.&&r.conditional_means(1,1)==-1.&&r.conditional_means(3,0)==5.&&r.conditional_means(3,1)==-1.,"observed exact");
    near(r.conditional_means(0,1),4.,2e-15,"first conditional mean");
    near(r.conditional_means(1,0),1./3.,2e-15,"second conditional mean");
    near(r.conditional_means(4,0),7./3.,2e-15,"repeated conditional mean");
    near(pattern(r,0).conditional_covariance(0,0),8.,2e-15,"first conditional variance");
    near(pattern(r,1).conditional_covariance(0,0),32./9.,2e-15,"second conditional variance");
    check(r.conditional_means.row(2)==mu.transpose()&&pattern(r,2).conditional_covariance==C,"all missing exact prior");
    check(r.rows[2].observed_log_likelihood==0.&&r.rows[2].observed_mahalanobis_squared.value==0.&&r.rows[2].likelihood_available,"empty observation likelihood");
    check(pattern(r,3).missing.empty()&&pattern(r,3).conditional_covariance.rows()==0,"all-observed empty conditional covariance");
    near(r.rows[0].observed_log_likelihood,-.5*(std::log(2.*std::acos(-1.))+std::log(4.)+4.),2e-15,"first observed likelihood");
    // Full raw covariance inverse has determinant 32; numerator 9*16-4*4*(-3)+4*9=228.
    near(r.rows[3].observed_mahalanobis_squared.value,228./32.,2e-15,"full observed distance");
    near(r.rows[3].observed_log_likelihood,-.5*(2.*std::log(2.*std::acos(-1.))+std::log(32.)+228./32.),2e-15,"full observed likelihood");
    GaussianImputationOptions uncached;uncached.cache_patterns=false;
    const auto u=impute_conditional_gaussian(x,mask,mu,C,uncached);
    check(u.complete()&&u.pattern_factorizations==2&&u.cached_pattern_reuses==0&&u.conditional_means==r.conditional_means,"uncached analytic");
}
void invariant_likelihood_cache(){
    // Repeated observed prefixes, permutations, missing-only and complete
    // masks share only invariant normalization/units, never observed values.
    constexpr Eigen::Index n=32,p=4;Matrix x(n,p);Vector mean(p);mean<<1.,-2.,.5,3.;
    Matrix root=Matrix::Identity(p,p);root(1,0)=.25;root(2,0)=-.125;root(3,2)=.5;
    Matrix C=root*root.transpose();GaussianObservationMask observed(n,p);
    for(Eigen::Index i=0;i<n;++i)for(Eigen::Index j=0;j<p;++j){
        const bool present=i%4==0|| (i%4==1&&j<2) || (i%4==2&&(j==1||j==3));
        observed(i,j)=present;x(i,j)=present?static_cast<double>((i+3*j)%13)-4.:nan;
    }
    const auto cached=impute_conditional_gaussian(x,observed,mean,C);GaussianImputationOptions o;o.cache_patterns=false;
    const auto eager=impute_conditional_gaussian(x,observed,mean,C,o);
    check(cached.complete()&&eager.complete()&&cached.patterns.size()==4&&eager.patterns.size()==4&&
        cached.cached_pattern_reuses>0&&eager.cached_pattern_reuses==0,"Actual repeated-mask cache and eager comparison");
    const auto bits=[](double a,double b){return std::memcmp(&a,&b,sizeof(double))==0;};
    check((cached.conditional_means.array()==eager.conditional_means.array()).all(),"Exact repeated-mask imputation parity");
    for(Eigen::Index i=0;i<n;++i){const auto& a=cached.rows[static_cast<std::size_t>(i)];const auto& b=eager.rows[static_cast<std::size_t>(i)];
        check(a.pattern_index==b.pattern_index&&a.status==b.status&&a.likelihood_available==b.likelihood_available&&
            bits(a.observed_log_likelihood,b.observed_log_likelihood)&&
            bits(a.observed_mahalanobis_squared.value,b.observed_mahalanobis_squared.value)&&
            bits(a.observed_mahalanobis_squared.fraction,b.observed_mahalanobis_squared.fraction)&&
            a.observed_mahalanobis_squared.exponent==b.observed_mahalanobis_squared.exponent,
            "Bit-identical row-specific likelihood and Mahalanobis diagnostics with invariant cache");
    }
}
void randomized(){
    std::mt19937_64 gen(0x9a4f3);std::normal_distribution<double> normal(0.,1.);
    std::size_t references=0;double max_mean=0.,max_cov=0.,max_ll=0.,max_root=0.;
    for(int trial=0;trial<96;++trial){
        const Eigen::Index p=3+trial%6,n=8+trial%5;
        Matrix A(p+2,p);for(Eigen::Index i=0;i<A.size();++i)A.data()[i]=normal(gen);
        Matrix C=A.transpose()*A+Matrix::Identity(p,p)*(.75+.01*trial);C=(.5*(C+C.transpose())).eval();
        Vector mu(p);for(Eigen::Index j=0;j<p;++j)mu(j)=normal(gen);
        Matrix x(n,p);GaussianObservationMask mask(n,p);
        for(Eigen::Index i=0;i<n;++i)for(Eigen::Index j=0;j<p;++j){
            mask(i,j)=i==0?false:i==1?true:i==n-1?mask(2,j):((gen()>>7U)&1U);
            x(i,j)=mask(i,j)?normal(gen)*3.:((j%2)?nan:inf);
        }
        const auto result=impute_conditional_gaussian(x,mask,mu,C);
        GaussianImputationOptions uncached;uncached.cache_patterns=false;
        const auto other=impute_conditional_gaussian(x,mask,mu,C,uncached);
        check(result.complete()&&other.complete()&&result.conditional_means==other.conditional_means,"random status/cache means");
        for(Eigen::Index i=0;i<n;++i){
            const auto& P=pattern(result,static_cast<std::size_t>(i));const auto& Q=pattern(other,static_cast<std::size_t>(i));
            check(P.observed==Q.observed&&P.missing==Q.missing&&P.conditional_covariance==Q.conditional_covariance,"random cache uncertainty");
            check(result.rows[static_cast<std::size_t>(i)].observed_log_likelihood==other.rows[static_cast<std::size_t>(i)].observed_log_likelihood,"random cache likelihood");
            std::vector<Eigen::Index> o,m;
            for(Eigen::Index j=0;j<p;++j)(mask(i,j)?o:m).push_back(j);
            check(P.observed==o&&P.missing==m&&P.root_representable&&P.covariance_representable,"random coordinate order/range");
            const auto O=static_cast<Eigen::Index>(o.size()),M=static_cast<Eigen::Index>(m.size());
            Matrix Coo(O,O),Cmo(M,O),Cmm(M,M);Vector y(O),v(M);
            for(Eigen::Index j=0;j<O;++j){
                y(j)=x(i,o[j])-mu(o[j]);check(result.conditional_means(i,o[j])==x(i,o[j]),"random observed exact");
                for(Eigen::Index k=0;k<O;++k)Coo(j,k)=C(o[j],o[k]);
            }
            for(Eigen::Index j=0;j<M;++j){v(j)=mu(m[j]);for(Eigen::Index k=0;k<O;++k)Cmo(j,k)=C(m[j],o[k]);
                for(Eigen::Index k=0;k<M;++k)Cmm(j,k)=C(m[j],m[k]);}
            double ll=0.,distance=0.;
            if(O){Eigen::LDLT<Matrix> factor(Coo);check(factor.info()==Eigen::Success&&factor.isPositive(),"reference positive LDLT");
                const Vector a=factor.solve(y);v+=Cmo*a;Cmm-=Cmo*factor.solve(Cmo.transpose());
                distance=y.dot(a);ll=-.5*(distance+O*std::log(2.*std::acos(-1.))+factor.vectorD().array().log().sum());}
            for(Eigen::Index j=0;j<M;++j){const double err=std::abs(result.conditional_means(i,m[j])-v(j));max_mean=std::max(max_mean,err);
                near(result.conditional_means(i,m[j]),v(j),2e-12,"reference conditional mean");
                near(P.standard_deviations(j),std::sqrt(Cmm(j,j)),2e-12,"reference conditional SD");}
            if(M){const Matrix root=P.conditional_root*P.conditional_root.transpose();
                max_root=std::max(max_root,(root-Cmm).cwiseAbs().maxCoeff());
                max_cov=std::max(max_cov,(P.conditional_covariance-Cmm).cwiseAbs().maxCoeff());
                check((root-Cmm).norm()<2e-11&&(P.conditional_covariance-Cmm).norm()<2e-11,"reference conditional covariance/root");}
            max_ll=std::max(max_ll,std::abs(result.rows[i].observed_log_likelihood-ll));
            near(result.rows[i].observed_mahalanobis_squared.value,distance,2e-12,"reference Mahalanobis norm");
            near(result.rows[i].observed_log_likelihood,ll,2e-12,"reference observed log likelihood");++references;
        }
    }
    std::cout<<"independent LDLT/Schur row references="<<references<<" max_mean="<<max_mean<<" max_cov="<<max_cov<<" max_root="<<max_root<<" max_ll="<<max_ll<<'\n';
}
void extremes(){
    const double H=0x1p800,tiny=std::numeric_limits<double>::denorm_min();
    Vector mu(2);mu<<0x1p450,0x1p-450;Matrix C(2,2);C<<0x1p900,.5,.5,0x1p-900;
    Matrix x(2,2);x<<0x1p451,nan,nan,0x1p-449;GaussianObservationMask obs(2,2);obs<<true,false,false,true;
    auto r=impute_conditional_gaussian(x,obs,mu,C);
    check(r.complete(),"variance exponents +-900");
    relative(r.conditional_means(0,1),1.5*0x1p-450,3e-15,"scaled tiny mean");
    relative(r.conditional_means(1,0),1.5*0x1p450,3e-15,"scaled huge mean");
    relative(pattern(r,0).conditional_covariance(0,0),.75*0x1p-900,3e-15,"scaled tiny variance");
    relative(pattern(r,1).conditional_covariance(0,0),.75*0x1p900,3e-15,"scaled huge variance");
    near(r.rows[0].observed_log_likelihood,-.5*(1.+std::log(2.*std::acos(-1.))+900.*std::log(2.)),3e-15,"scaled likelihood");
    near(r.rows[1].observed_log_likelihood,-.5*(1.+std::log(2.*std::acos(-1.))-900.*std::log(2.)),3e-15,"scaled likelihood second");

    // True hidden tail in raw innovation, not representable if x-mu is rounded first.
    mu<<1.,-H;C<<1.,1.,1.,2.;x.resize(1,2);obs.resize(1,2);obs<<true,false;x<<H,nan;
    r=impute_conditional_gaussian(x,obs,mu,C);check(r.complete()&&r.conditional_means(0,1)==-1.&&r.rows[0].observed_log_likelihood==-inf&&r.rows[0].likelihood_available,"hidden raw tail and scaled likelihood");
    check(r.rows[0].observed_mahalanobis_squared.value==inf&&r.rows[0].observed_mahalanobis_squared.fraction>0.&&r.rows[0].observed_mahalanobis_squared.exponent>1024,"scaled observed norm");
    // Non-dyadic gain, numerator must cancel before division.
    mu<<3.,-H;C<<3.,1.,1.,2.;x<<3.*H,nan;
    r=impute_conditional_gaussian(x,obs,mu,C);check(r.complete()&&r.conditional_means(0,1)==-1.,"exact rational gain hidden tail");
    // Gains too small for ordinary binary64 still contribute to the mean.
    mu.setZero();C<<2.,tiny,tiny,1.;x<<0x1p1000,nan;
    r=impute_conditional_gaussian(x,obs,mu,C);check(r.complete(),"tiny gain status");
    relative(r.conditional_means(0,1),0x1p-75,0.,"tiny physical gain times huge value");
    // Positive determinant far below the ordinary resolved-pivot threshold.
    const double b=std::nextafter(1.,0.);C<<1.,b,b,1.;x<<1.,nan;
    r=impute_conditional_gaussian(x,obs,mu,C);check(r.complete()&&r.exact_small_factorizations>0,"strict near-SPD original covariance");
    relative(pattern(r,0).conditional_covariance(0,0),(1.-b)*(1.+b),8*eps,"tiny true conditional variance");
    check(r.conditional_means(0,1)==b,"near-boundary gain");
    obs<<true,true;x<<1.,1.+0x1p-25;
    r=impute_conditional_gaussian(x,obs,mu,C);
    const long double bl=b,y=x(0,1);const long double expected=1.L+(y-bl)*(y-bl)/((1.L-bl)*(1.L+bl));
    check(r.complete(),"near-SPD full observation status");
    near(r.rows[0].observed_mahalanobis_squared.value,static_cast<double>(expected),8*eps,"original near-SPD observed norm");
    // Three original principal minors, with exact known full and permuted
    // observed whitening, independent of rounded near-zero Cholesky pivots.
    const double d=0x1p-48;Matrix near3(3,3);near3<<1.,1.,1.,1.,1.+d,1.,1.,1.,1.+d;
    Vector prior3=Vector::Zero(3);Matrix v3(2,3);v3<<1.,1.+0x1p-24,1.+0x1p-23,1.,nan,1.+0x1p-23;
    GaussianObservationMask m3(2,3);m3<<true,true,true,true,false,true;
    const auto near_r=impute_conditional_gaussian(v3,m3,prior3,near3);
    check(near_r.complete()&&near_r.exact_small_factorizations==2,"three-dimensional original SPD fallback and permutation");
    relative(near_r.rows[0].observed_mahalanobis_squared.value,6.,8*eps,"three-observation exact whitening");
    relative(near_r.rows[1].observed_mahalanobis_squared.value,5.,8*eps,"two-observation exact whitening permuted");
    relative(pattern(near_r,1).conditional_covariance(0,0),d,8*eps,"three-dimensional exact conditional variance");
    check(near_r.conditional_means(1,1)==1.,"three-dimensional gain");
    // A genuinely out-of-range missing mean is not reported as successfully
    // imputed; the independent observed likelihood is still available.
    C<<0x1p900,.5,.5,0x1p-900;x<<nan,0x1p1000;obs<<false,true;
    r=impute_conditional_gaussian(x,obs,mu,C);
    check(!r.complete()&&r.rows[0].likelihood_available&&r.rows[0].observed_log_likelihood==-inf&&
        std::isnan(r.conditional_means(0,0))&&r.conditional_means(0,1)==0x1p1000,"conditional mean overflow is not success");
    // Physical conditional variance underflows but the normalized root and scaled magnitude survive.
    C<<tiny,std::nextafter(0x1p-537,0.),std::nextafter(0x1p-537,0.),1.;
    x<<nan,1.;obs<<false,true;r=impute_conditional_gaussian(x,obs,mu,C);
    check(r.complete()&&!pattern(r,0).covariance_representable&&pattern(r,0).root_representable,"conditional covariance physical underflow flags");
    const auto& p=pattern(r,0);check(p.conditional_covariance(0,0)==0.&&p.covariance_fractions(0,0)>0.&&p.covariance_exponents(0,0)<-1074&&p.standard_deviations(0)>0.,"conditional covariance scaled nonzero");
    relative(p.standard_deviations(0),0x1p-537*std::sqrt((1.-b)*(1.+b)),8*eps,"underflow SD from scaled covariance");
    // Exact 2-observation numerator, independent cofactor cancellation.
    Vector mu3(3);mu3<<2.,3.,-H;Matrix C3(3,3);C3<<2.,0.,1.,0.,3.,1.,1.,1.,2.;
    Matrix x3(1,3);x3<<2.*H,3.,nan;GaussianObservationMask o3(1,3);o3<<true,true,false;
    auto r3=impute_conditional_gaussian(x3,o3,mu3,C3);check(r3.complete()&&r3.conditional_means(0,2)==-1.,"two-observation exact cofactor tail");
    // Three observed coordinates: full four-factor Cramer numerator,
    // with an exact mathematical 1/3 coefficient, preserves the hidden tail.
    Matrix C3obs=Matrix::Identity(4,4);C3obs(0,0)=3.;C3obs(3,3)=2.;C3obs(0,3)=C3obs(3,0)=1.;
    Vector mu3obs=Vector::Zero(4);mu3obs(0)=3.;mu3obs(3)=-H;
    Matrix x3obs=Matrix::Zero(1,4);x3obs(0,0)=3.*H;x3obs(0,3)=nan;
    GaussianObservationMask m3obs=GaussianObservationMask::Constant(1,4,true);m3obs(0,3)=false;
    auto q3=impute_conditional_gaussian(x3obs,m3obs,mu3obs,C3obs);
    check(q3.complete()&&q3.conditional_means(0,3)==-1.,"three-observation rational gain tail");
    C3obs<<3.,1.,1.,1.,1.,4.,1.,1.,1.,1.,5.,1.,1.,1.,1.,2.;
    mu3obs<<3.,1.,1.,-H;x3obs<<3.*H,H,H,nan;
    q3=impute_conditional_gaussian(x3obs,m3obs,mu3obs,C3obs);
    check(q3.complete()&&q3.conditional_means(0,3)==-1.,"coupled three-observation cofactor cancellation");
    // Four observations: do not claim extreme cancellation of a rounded
    // unverified gain. An exactly represented original-map row still succeeds.
    Matrix C4obs=Matrix::Identity(5,5);C4obs(0,0)=3.;C4obs(4,4)=2.;C4obs(0,4)=C4obs(4,0)=1.;
    Vector mu4obs=Vector::Zero(5);mu4obs(0)=3.;mu4obs(4)=-H;
    Matrix x4obs=Matrix::Zero(1,5);x4obs(0,0)=3.*H;x4obs(0,4)=nan;
    GaussianObservationMask m4obs=GaussianObservationMask::Constant(1,5,true);m4obs(0,4)=false;
    auto q4=impute_conditional_gaussian(x4obs,m4obs,mu4obs,C4obs);
    check(!q4.complete()&&q4.rows[0].likelihood_available&&std::isnan(q4.conditional_means(0,4)),"dense risky rounded gain not reported as resolved");
    C4obs(0,0)=1.;mu4obs(0)=1.;x4obs(0,0)=H;
    q4=impute_conditional_gaussian(x4obs,m4obs,mu4obs,C4obs);
    check(q4.complete()&&q4.conditional_means(0,4)==-1.,"dense exact original map tail");
    // Signed observed zero and completely unobserved signed prior zero preserved.
    mu<<-0.,-0.;x<<-0.,nan;obs<<true,false;C.setIdentity();
    r=impute_conditional_gaussian(x,obs,mu,C);check(r.complete()&&std::signbit(r.conditional_means(0,0)),"observed negative zero");
    obs.setConstant(false);r=impute_conditional_gaussian(x,obs,mu,C);
    check(r.complete()&&std::signbit(r.conditional_means(0,0))&&std::signbit(r.conditional_means(0,1)),"all-missing prior negative zero");
}
void invalid_budgets(){
    Vector mu=Vector::Zero(2);Matrix C=Matrix::Identity(2,2),x(5,2);
    x<<nan,1.,2.,nan,nan,3.,nan,inf,-0.,inf;
    GaussianObservationMask obs(5,2);obs<<false,true,true,false,false,true,false,false,true,true;
    GaussianImputationOptions o;o.maximum_pattern_factorizations=1;
    auto r=impute_conditional_gaussian(x,obs,mu,C,o);
    check(!r.complete()&&r.status==NumericalStatus::numerical_failure&&r.completed_rows==4&&r.rows_attempted==5&&r.pattern_factorizations==1&&r.cached_pattern_reuses==1,"cache enables repeat after factor budget");
    check(!r.rows[4].complete()&&std::signbit(r.conditional_means(4,0))&&std::isnan(r.conditional_means(4,1))&&r.rows[4].pattern_index==std::numeric_limits<std::size_t>::max(),"invalid observed partial row");
    o.cache_patterns=false;r=impute_conditional_gaussian(x,obs,mu,C,o);
    check(r.status==NumericalStatus::max_iterations&&r.completed_rows==3&&r.pattern_factorizations==1&&!r.rows[2].complete()&&r.conditional_means(2,1)==3.&&std::isnan(r.conditional_means(2,0)),"uncached factor cap");
    o={};o.maximum_rows=1;r=impute_conditional_gaussian(x,obs,mu,C,o);
    check(r.status==NumericalStatus::max_iterations&&r.rows_attempted==1&&r.completed_rows==1&&std::isnan(r.conditional_means(1,0)),"actual row cap");
    o={};o.maximum_patterns=1;r=impute_conditional_gaussian(x,obs,mu,C,o);
    check(r.status==NumericalStatus::max_iterations&&r.patterns.size()==1&&r.completed_rows==2&&r.rows[2].complete(),"actual distinct pattern cap");
    o={};o.maximum_total_pattern_entries=0;r=impute_conditional_gaussian(x,obs,mu,C,o);
    check(r.status==NumericalStatus::max_iterations&&r.patterns.empty()&&r.pattern_factorizations==0&&r.rows_attempted==5,"retained dense budget");
    bool threw=false;try{o={};o.maximum_workspace_entries=4;(void)impute_conditional_gaussian(x,obs,mu,C,o);}catch(const std::length_error&){threw=true;}check(threw,"matrix entry budget");
    threw=false;try{C<<1.,1.,1.,1.;(void)impute_conditional_gaussian(x,obs,mu,C);}catch(const std::invalid_argument&){threw=true;}check(threw,"represented singular prior rejected");
    threw=false;try{C<<1.,2.,2.,1.;(void)impute_conditional_gaussian(x,obs,mu,C);}catch(const std::invalid_argument&){threw=true;}check(threw,"indefinite prior rejected");
    threw=false;try{C<<1.,2.,1.,1.;(void)impute_conditional_gaussian(x,obs,mu,C);}catch(const std::invalid_argument&){threw=true;}check(threw,"asymmetric prior rejected");
    Matrix x4=Matrix::Zero(1,4),C4=Matrix::Ones(4,4);GaussianObservationMask m4=GaussianObservationMask::Constant(1,4,true);
    auto r4=impute_conditional_gaussian(x4,m4,Vector::Zero(4),C4);
    check(!r4.complete()&&!r4.prior_spd_verified&&r4.rows_attempted==0&&r4.prior_factorizations==1,"unresolved dense prior not floored");
}
}
int main(){try{analytic();conditional_cross_cancellation();invariant_likelihood_cache();randomized();extremes();invalid_budgets();std::cout<<"Conditional Gaussian imputation tests passed\n";return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
