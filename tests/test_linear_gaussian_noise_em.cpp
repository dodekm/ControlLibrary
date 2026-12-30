#include <control_library/linear_gaussian_noise_em.hpp>
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace control_library;
namespace {
constexpr double inf=std::numeric_limits<double>::infinity(),nan=std::numeric_limits<double>::quiet_NaN();
void check(bool yes,const char* text){if(!yes)throw std::runtime_error(text);}
void near(double value,double expected,double rel,const char* text){
    if(!std::isfinite(value)||std::abs(value-expected)>rel*std::max(1.,std::abs(expected))){
        std::cerr<<text<<" actual="<<value<<" expected="<<expected<<'\n';throw std::runtime_error(text);}
}
template<class F> void invalid(const F& fn,const char* text){try{fn();}catch(const std::invalid_argument&){return;}throw std::runtime_error(text);}
template<class F> void length(const F& fn,const char* text){try{fn();}catch(const std::length_error&){return;}throw std::runtime_error(text);}
Matrix scalar(double value){return Matrix::Constant(1,1,value);}
Vector one_vector(double value){return Vector::Constant(1,value);}
DiscreteStateSpace scalar_model(double a=.5,double c=1.){return {scalar(a),Matrix(1,0),scalar(c),Matrix(1,0),1.};}
LinearGaussianNoiseEmOptions options(Eigen::Index n,Eigen::Index p,bool q=true,bool r=true){
    LinearGaussianNoiseEmOptions o;o.estimate_process=q;o.estimate_measurement=r;
    if(q)o.process_variance_floor=Vector::Constant(n,0.01);
    if(r)o.measurement_variance_floor=Vector::Constant(p,0.01);
    o.maximum_iterations=1;o.maximum_e_steps=2;o.relative_parameter_tolerance=1e-12;o.relative_likelihood_tolerance=1e-12;return o;
}
void verified(const LinearGaussianNoiseEmResult& r,std::size_t observed,std::size_t updates,std::size_t passes,std::size_t nodes){
    check(r.verified_estimate&&r.observed_count==observed&&r.accepted_iterations==updates&&r.attempted_e_steps==passes&&
        r.predictions==passes*(nodes-1)&&r.corrections==passes*observed&&r.smoother_calls==passes&&
        r.likelihood_factorizations==passes*observed&&r.likelihood_history.size()==updates+1&&r.log_likelihood==r.likelihood_history.back(),
        "Verified EM actual work and accepted history");
    for(std::size_t i=1;i<r.likelihood_history.size();++i)check(r.likelihood_history[i]>=r.likelihood_history[i-1],"Numerically nondecreasing observed likelihood");
    check(std::isfinite(r.relative_fixed_point_change)&&r.relative_fixed_point_change>=0.,"Finite constrained fixed-point gap");
}
void scalar_reference(){
    const auto model=scalar_model();const Matrix Q=scalar(1.),R=Q,P0=Q;const Vector x0=one_vector(0.);Matrix Y(1,2);Y<<1.,2.;
    auto o=options(1,1);
    const auto r=fit_linear_gaussian_noise_em(model,Matrix(),Y,{},x0,P0,Q,R,o);
    verified(r,2,1,2,2);check(r.status==NumericalStatus::max_iterations,"One nonstationary EM update respects budget");
    // Independent exact joint Gaussian posterior: mu=(12,20)/17,
    // P=[[8,2],[2,9]]/17. Correct M-step uses both uncertainty and lag.
    near(r.process_covariance(0,0),349./289.,2e-13,"Scalar Q one-step reference");near(r.measurement_covariance(0,0),15./17.,2e-13,"Scalar R one-step reference");
    near(r.likelihood_history[0],-.5*(2.*std::log(2.*std::acos(-1.))+std::log(17./4.)+33./17.),2e-13,"Scalar initial likelihood");
    near(r.log_likelihood,-.5*(2.*std::log(2.*std::acos(-1.))+std::log(81647./19652.)+154649./81647.),2e-13,"Scalar updated likelihood");
    auto initial_only=o;initial_only.maximum_iterations=0;
    const auto initial=fit_linear_gaussian_noise_em(model,Matrix(0,2),Y,{},x0,P0,Q,R,initial_only);
    verified(initial,2,0,1,2);check(initial.status==NumericalStatus::max_iterations&&initial.process_covariance==Q&&initial.measurement_covariance==R,"Zero-update retains initial pair");
    near(initial.process_second_moments(0),349./289.,2e-13,"Initial exact Q sufficient statistic");near(initial.measurement_second_moments(0),15./17.,2e-13,"Initial exact R sufficient statistic");
    auto capped=o;capped.maximum_e_steps=1;
    const auto b=fit_linear_gaussian_noise_em(model,Matrix(0,2),Y,{},x0,P0,Q,R,capped);
    verified(b,2,0,1,2);check(b.status==NumericalStatus::max_iterations&&b.process_covariance==Q&&b.measurement_covariance==R&&b.likelihood_history==initial.likelihood_history&&b.process_second_moments==initial.process_second_moments&&b.measurement_second_moments==initial.measurement_second_moments,"E-step refusal preserves initial verified pair");
    auto forced=model;forced.B=scalar(1.);forced.D=scalar(2.);Matrix U(1,2),Z(1,2);U<<.5,-.25;Z<<2.,2.;
    const auto f=fit_linear_gaussian_noise_em(forced,U,Z,{},x0,P0,Q,R,o);
    verified(f,2,1,2,2);near(f.process_covariance(0,0),349./289.,3e-13,"Input interval column indexing");near(f.measurement_covariance(0,0),15./17.,3e-13,"Feedthrough measurement column indexing");near(f.log_likelihood,r.log_likelihood,3e-13,"Centered likelihood invariant to known affine input");
    o.measurement_variance_floor(0)=1.;
    const auto floor=fit_linear_gaussian_noise_em(model,Matrix(),Y,{},x0,P0,Q,R,o);
    verified(floor,2,1,2,2);near(floor.process_covariance(0,0),349./289.,2e-13,"Constrained Q optimum");check(floor.measurement_covariance(0,0)==1.,"Active R floor exactly respected");near(floor.log_likelihood,-3.514397898658905,2e-13,"Active floor likelihood");
}
void missing_reference(){
    const auto model=scalar_model();const Matrix Q=scalar(1.),R=Q,P0=Q;const Vector x0=one_vector(0.);Matrix Y(1,3);Y<<1.,nan,2.;
    const std::vector<bool> mask{true,false,true};const auto o=options(1,1);
    const auto a=fit_linear_gaussian_noise_em(model,Matrix(0,3),Y,mask,x0,P0,Q,R,o);Y(0,1)=-1e300;
    const auto b=fit_linear_gaussian_noise_em(model,Matrix(0,3),Y,mask,x0,P0,Q,R,o);
    verified(a,2,1,2,3);verified(b,2,1,2,3);
    check(a.process_covariance==b.process_covariance&&a.measurement_covariance==b.measurement_covariance&&a.likelihood_history==b.likelihood_history&&a.process_second_moments==b.process_second_moments&&a.measurement_second_moments==b.measurement_second_moments,"Missing measurement is never used");
    near(a.process_covariance(0,0),6119./5329.,3e-13,"Q divides by transitions, not observations");near(a.measurement_covariance(0,0),5031./5329.,3e-13,"R divides by observed nodes");near(a.likelihood_history[0],-3.6173603710691298,3e-13,"Missing initial likelihood");near(a.log_likelihood,-3.593888650628017,3e-13,"Missing updated likelihood");
}
void fixed_and_identifiability(){
    auto o=options(1,1,false,true);const auto x0=one_vector(0.);const auto P0=scalar(1.);Matrix Y=scalar(2.);
    auto r=fit_linear_gaussian_noise_em(scalar_model(),Matrix(),Y,{},x0,P0,scalar(.25),scalar(1.),o);
    verified(r,1,1,2,1);check(r.process_covariance==scalar(.25)&&r.process_second_moments.size()==0,"Fixed Q unchanged at N=1");near(r.measurement_covariance(0,0),1.5,2e-13,"One-node R-only expected moment");near(r.log_likelihood,-2.17708389914175,2e-13,"One-node verified likelihood");
    Y.resize(1,2);Y<<1.,2.;r=fit_linear_gaussian_noise_em(scalar_model(1.),Matrix(),Y,{},x0,P0,scalar(0.),scalar(1.),o);
    verified(r,2,1,2,2);check(r.process_covariance==scalar(0.),"Fixed deterministic process noise remains exactly singular");near(r.measurement_covariance(0,0),5./6.,3e-13,"Fixed singular Q valid latent probability law");near(r.log_likelihood,-3.361560872485272,3e-13,"Fixed singular Q marginal likelihood");
    Y.resize(1,3);Y<<nan,-1.,1.;o=options(1,1);o.maximum_iterations=3;o.maximum_e_steps=4;
    for(double Q:{.25,.75}){
        const auto f=fit_linear_gaussian_noise_em(scalar_model(0.),Matrix(),Y,{false,true,true},x0,P0,scalar(Q),scalar(1.-Q),o);
        check(f.verified_estimate&&f.attempted_e_steps<=4&&f.observed_count==2,"Nonidentifiable fixed-model estimate remains verified");
        near(f.process_covariance(0,0),Q,5e-14,"Nonidentifiable variance split Q fixed point");near(f.measurement_covariance(0,0),1.-Q,5e-14,"Nonidentifiable variance split R fixed point");
        near(f.log_likelihood,-2.8378770664093453,3e-13,"Distinct covariance pairs same observed likelihood");
        check(f.relative_fixed_point_change<1e-12,"Both different parameters stationary, not identified by fit");
    }
}
void observation_timing_identifiability(){
    // One late observation on a random walk sees only 1+2Q+R. The
    // observed square equals variance 9/4, so independent latent noise
    // conditional second moments equal their prior variances exactly.
    const auto model=scalar_model(1.);const Vector prior=one_vector(0.);const Matrix P0=scalar(1.);
    Matrix Y(1,3);Y<<nan,nan,1.5;auto o=options(1,1);o.maximum_iterations=0;
    for(int k=0;k<2;++k){const double q=k?.5:.25,r=k?.25:.75;
        const auto sparse=fit_linear_gaussian_noise_em(model,Matrix(),Y,{false,false,true},prior,P0,scalar(q),scalar(r),o);
        verified(sparse,1,0,1,3);near(sparse.process_second_moments(0),q,3e-13,"Late-only Q fixed moment");near(sparse.measurement_second_moments(0),r,3e-13,"Late-only R fixed moment");
        near(sparse.log_likelihood,-.5*(std::log(2.*std::acos(-1.))+std::log(9./4.)+1.),3e-13,"Same late marginal Gaussian likelihood");
        check(sparse.relative_fixed_point_change<1e-12,"Both distinct Q/R are EM fixed points under sparse timing");
        Matrix extra=Y;extra(0,1)=0.;
        const auto joint=fit_linear_gaussian_noise_em(model,Matrix(),extra,{false,true,true},prior,P0,scalar(q),scalar(r),o);
        verified(joint,2,0,1,3);const double det=k?27./16.:47./16.,quad=k?7./3.:72./47.;
        near(joint.log_likelihood,-.5*(2.*std::log(2.*std::acos(-1.))+std::log(det)+quad),3e-13,"Earlier observation changes joint covariance law");
        // This verifies the covariance law, not identification from one realization.
    }
}
void coupled_reference(){
    Matrix A(2,2);A<<.5,.25,0.,.75;const Matrix I=Matrix::Identity(2,2);DiscreteStateSpace model{A,Matrix(2,0),I,Matrix(2,0),1.};
    Matrix Y(2,2);Y<<1.,2.,-1.,0.;const Vector x0=Vector::Zero(2);auto o=options(2,2);
    const auto r=fit_linear_gaussian_noise_em(model,Matrix(),Y,{},x0,I,I,I,o);
    verified(r,2,1,2,2);
    near(r.process_covariance(0,0),675119./526683.,5e-13,"Nonsymmetric lag orientation Q0");near(r.process_covariance(1,1),101381./175561.,5e-13,"Nonsymmetric lag orientation Q1");
    check(std::abs(r.process_covariance(0,0)-229928./175561.)>.01,"Wrong lag transpose gives different physical expected Q");
    near(r.measurement_covariance(0,0),482825./526683.,5e-13,"Coupled R0");near(r.measurement_covariance(1,1),379477./526683.,5e-13,"Coupled R1");
    near(r.log_likelihood,-6.265557412919851,5e-13,"Coupled updated exact Gaussian likelihood");
    check(r.process_covariance.isDiagonal(0.)&&r.measurement_covariance.isDiagonal(0.),"Estimated blocks remain exactly diagonal");
    Matrix full(2,2);full<<1.,.25,.25,1.5;
    o=options(2,2,true,false);
    const auto qfit=fit_linear_gaussian_noise_em(model,Matrix(),Y,{},x0,I,I,full,o);
    verified(qfit,2,1,2,2);check(qfit.measurement_covariance==full&&qfit.measurement_second_moments.size()==0,"Fixed correlated R unchanged");
    near(qfit.process_covariance(0,0),163854907./132153175.,5e-13,"Fixed R coupled Q0");near(qfit.process_covariance(1,1),84417483./132153175.,5e-13,"Fixed R coupled Q1");
    o=options(2,2,false,true);
    const auto rfit=fit_linear_gaussian_noise_em(model,Matrix(),Y,{},x0,I,full,I,o);
    verified(rfit,2,1,2,2);check(rfit.process_covariance==full&&rfit.process_second_moments.size()==0,"Fixed correlated Q unchanged");
    near(rfit.measurement_covariance(0,0),295467./323575.,5e-13,"Fixed Q coupled R0");near(rfit.measurement_covariance(1,1),9469./12943.,5e-13,"Fixed Q coupled R1");
}
void failures_and_rollback(){
    Matrix Y(1,2);Y<<nan,1.;const auto o=options(1,1);
    const auto failed=fit_linear_gaussian_noise_em(scalar_model(std::numeric_limits<double>::max()),Matrix(),Y,{false,true},one_vector(2.),scalar(1.),scalar(1.),scalar(1.),o);
    check(!failed.verified_estimate&&!failed.complete()&&failed.status==NumericalStatus::numerical_failure&&failed.failed_node==1&&failed.attempted_e_steps==1&&failed.predictions==1&&failed.corrections==0&&failed.likelihood_history.empty()&&failed.process_covariance.size()==0,"Unrepresentable initial forecast fails without fabricated estimate");
    // Single observed node, P=2^1023, R=2^1022, y=2^513. The initial
    // S=3*2^1022 is representable, posterior variance=P/3, residual=y/3.
    // Thus proposed R=(11/18)*2^1024 is finite, but P+R=(10/9)*2^1024
    // exceeds binary64. A failed trial E step must not overwrite incumbent.
    const double P=0x1p1023,R=0x1p1022,y=0x1p513;
    auto fitR=options(1,1,false,true);const auto r=fit_linear_gaussian_noise_em(scalar_model(),Matrix(),scalar(y),{},one_vector(0.),scalar(P),scalar(0.),scalar(R),fitR);
    check(r.verified_estimate&&!r.complete()&&r.status==NumericalStatus::numerical_failure&&r.failed_node==0&&r.accepted_iterations==0&&r.attempted_e_steps==2&&r.smoother_calls==1&&r.corrections==1&&r.measurement_covariance==scalar(R)&&r.process_covariance==scalar(0.)&&r.likelihood_history.size()==1,"Failed next E step retains last objectively verified covariance pair");
    near(r.measurement_second_moments(0)/P,11./9.,2e-13,"Aggregate finite residual moment before rejected likelihood trial");
    near(r.log_likelihood,-.5*(std::log(2.*std::acos(-1.))+std::log(3.*R)+16./3.),3e-13,"Rollback retains correct initial likelihood");
}
void validation(){
    const auto model=scalar_model();const auto x0=one_vector(0.);Matrix P=scalar(1.),Q=P,R=P,Y(1,2);Y<<1.,2.;const auto o=options(1,1);
    const auto fit=[&](const Matrix& U,const Matrix& Z,const std::vector<bool>& mask,const Vector& mean,const Matrix& prior,const Matrix& q,const Matrix& r,const LinearGaussianNoiseEmOptions& a){return fit_linear_gaussian_noise_em(model,U,Z,mask,mean,prior,q,r,a);};
    invalid([&]{fit(Matrix(),Y,{true},x0,P,Q,R,o);},"Malformed mask");invalid([&]{fit(Matrix(),Y,{false,false},x0,P,Q,R,o);},"No observed node");
    invalid([&]{fit(Matrix(),Matrix(1,0),{},x0,P,Q,R,o);},"Empty trajectory");invalid([&]{fit(Matrix(),scalar(1.),{},x0,P,Q,R,o);},"No process transitions");
    invalid([&]{fit(Matrix(1,2),Y,{},x0,P,Q,R,o);},"Invalid input rows");invalid([&]{fit(Matrix(),Matrix(2,2),{},x0,P,Q,R,o);},"Invalid observation rows");
    invalid([&]{fit(Matrix(),Y,{},Vector(),P,Q,R,o);},"Invalid prior state");invalid([&]{fit(Matrix(),Y,{},x0,scalar(-1.),Q,R,o);},"Invalid prior covariance");
    invalid([&]{fit(Matrix(),Y,{},x0,P,scalar(0.),R,o);},"Initial Q below positive floor");invalid([&]{fit(Matrix(),Y,{},x0,P,Q,scalar(0.),o);},"Initial R below positive floor");
    auto bad=o;bad.process_variance_floor=Vector();invalid([&]{fit(Matrix(),Y,{},x0,P,Q,R,bad);},"Explicit Q floor required");
    bad=o;bad.measurement_variance_floor(0)=0.;invalid([&]{fit(Matrix(),Y,{},x0,P,Q,R,bad);},"Positive R floor required");
    bad=o;bad.estimate_process=false;invalid([&]{fit(Matrix(),Y,{},x0,P,Q,R,bad);},"Fixed Q floor disallowed");
    bad=options(1,1,false,true);invalid([&]{fit(Matrix(),Y,{},x0,P,scalar(-1.),R,bad);},"Fixed Q must be PSD");
    bad=options(1,1,true,false);invalid([&]{fit(Matrix(),Y,{},x0,P,Q,scalar(0.),bad);},"Fixed R must be SPD");
    bad=options(1,1,false,false);invalid([&]{fit(Matrix(),Y,{},x0,P,Q,R,bad);},"No estimate flags");
    bad=o;bad.relative_parameter_tolerance=nan;invalid([&]{fit(Matrix(),Y,{},x0,P,Q,R,bad);},"Invalid parameter tolerance");
    bad=o;bad.maximum_e_steps=0;invalid([&]{fit(Matrix(),Y,{},x0,P,Q,R,bad);},"No initial E step budget");
    bad=o;bad.maximum_workspace_entries=1;length([&]{fit(Matrix(),Y,{},x0,P,Q,R,bad);},"Workspace cap refusal");
    bad=o;bad.maximum_iterations=std::numeric_limits<std::size_t>::max();length([&]{fit(Matrix(),Y,{},x0,P,Q,R,bad);},"Checked maximum iteration arithmetic");
    Y(0,1)=nan;invalid([&]{fit(Matrix(),Y,{},x0,P,Q,R,o);},"Observed NaN rejected");
    Matrix I=Matrix::Identity(2,2),W=I;W(0,1)=W(1,0)=.1;DiscreteStateSpace dense{I,Matrix(2,0),I,Matrix(2,0),1.};
    const Matrix Z=Matrix::Zero(2,2);const auto dopt=options(2,2);
    invalid([&]{fit_linear_gaussian_noise_em(dense,Matrix(),Z,{},Vector::Zero(2),I,W,I,dopt);},"Estimated Q off-diagonal not silently discarded");
    W(0,1)=.2;invalid([&]{fit_linear_gaussian_noise_em(dense,Matrix(),Z,{},Vector::Zero(2),W,I,I,dopt);},"Asymmetric covariance disallowed");
    auto forced=model;forced.B=scalar(1.);forced.D=scalar(0.);Matrix U(1,2);U<<0.,inf;
    invalid([&]{fit_linear_gaussian_noise_em(forced,U,Y,{true,false},x0,P,Q,R,o);},"Even missing-node input must remain finite");
}
void covariance_boundary_likelihood(){
    const double d=std::numeric_limits<double>::denorm_min();
    const auto check_score=[&](const Matrix& R,double schur){
        const Eigen::Index p=R.rows();const Matrix Q=scalar(1.);
        const DiscreteStateSpace model{scalar(0.),Matrix(1,0),Matrix::Zero(p,1),Matrix(p,0),1.};
        auto qopt=options(1,p,true,false);qopt.process_variance_floor=one_vector(.1);
        const bool raw=Eigen::LLT<Matrix>(R).info()==Eigen::Success;
        if(schur==0.){
            invalid([&]{fit_linear_gaussian_noise_em(model,Matrix(),Matrix::Zero(p,2),{},one_vector(0.),Q,Q,R,qopt);},"Exact singular mixed-unit R rejected before likelihood");return;
        }
        if(!raw){
            invalid([&]{fit_linear_gaussian_noise_em(model,Matrix(),Matrix::Zero(p,2),{},one_vector(0.),Q,Q,R,qopt);},"Existing raw KF positive-definite gate remains fail-closed");return;
        }
        const auto f=fit_linear_gaussian_noise_em(model,Matrix(),Matrix::Zero(p,2),{},one_vector(0.),Q,Q,R,qopt);
        verified(f,2,0,1,2);check(f.complete()&&f.process_covariance==Q&&f.measurement_covariance==R&&f.relative_fixed_point_change==0.,"Mixed-unit true SPD R verified with fixed Q moment and unchanged actual work");
        // Independent determinant d*schur using reversible unit congruence.
        const double expected=1074.*std::log(2.)-std::log(schur)-double(p)*std::log(2.*std::acos(-1.));
        near(f.log_likelihood,expected,2e-15,"Extreme mixed-unit observed likelihood retains Schur contribution before Cholesky");
    };
    for(bool swap:{false,true})for(double sign:{-1.,1.})for(double corr:{0.,.25,.5,.75}){
        Matrix R(2,2);R<<1.,std::scalbn(sign*corr,-537),std::scalbn(sign*corr,-537),d;if(swap){R(0,0)=d;R(1,1)=1.;}
        check_score(R,1.-corr*corr);
    }
    // In normalized arrowhead units, exact Schur complement 1-(p-1)/4.
    // p2/3/4 SPD, p5 true singular despite raw underflow-positive pivot.
    for(Eigen::Index p:{2,3,4,5})for(bool swap:{false,true}){
        Matrix R=Matrix::Identity(p,p);R(p-1,p-1)=d;
        for(Eigen::Index i=0;i<p-1;++i)R(i,p-1)=R(p-1,i)=0x1p-538;
        if(swap){R.row(0).swap(R.row(p-1));R.col(0).swap(R.col(p-1));}
        check_score(R,1.-.25*double(p-1));
    }
    const Matrix I=Matrix::Identity(2,2);const DiscreteStateSpace model{Matrix::Zero(2,2),Matrix(2,0),I,Matrix(2,0),1.};
    auto qopt=options(2,2,true,false);qopt.maximum_iterations=0;qopt.maximum_e_steps=1;
    const auto validate_R=[&](const Matrix& R,int exact_sign){
        const auto fit=[&]{return fit_linear_gaussian_noise_em(model,Matrix(),Matrix::Zero(2,2),{},Vector::Zero(2),I,I,R,qopt);};
        if(exact_sign<=0||Eigen::LLT<Matrix>(R).info()!=Eigen::Success){invalid(fit,"Fixed R strict determinant sign and underlying raw KF gate");return;}
        const auto f=fit();verified(f,2,0,1,2);check(f.measurement_covariance==R,"Neighboring true SPD fixed R remains unchanged");
        const double determinant=(1.+R(0,0))*(1.+R(1,1))-R(0,1)*R(1,0);
        near(f.log_likelihood,-2.*std::log(2.*std::acos(-1.))-std::log(determinant),2e-13,"Neighboring SPD fixed R actual likelihood");
    };
    for(double sign:{-1.,1.})for(double b:{std::nextafter(2.,0.),2.,std::nextafter(2.,inf)}){
        Matrix R(2,2);R<<2.,sign*b,sign*b,2.;validate_R(R,b<2.?1:(b>2.?-1:0));
    }
    for(double last:{std::nextafter(2.,0.),2.,std::nextafter(2.,inf)}){
        Matrix R(2,2);R<<2.,2.,2.,last;validate_R(R,last>2.?1:(last<2.?-1:0));
    }
}
void physical_units(){
    Matrix Y(1,2);Y<<1.,2.;const Vector x0=one_vector(0.);const Matrix P0=scalar(1.);
    auto o=options(1,1);const auto original=fit_linear_gaussian_noise_em(scalar_model(),Matrix(),Y,{},x0,P0,P0,P0,o);
    o.process_variance_floor*=4.;o.measurement_variance_floor*=16.;Y*=4.;
    const auto scaled=fit_linear_gaussian_noise_em(scalar_model(.5,2.),Matrix(),Y,{},x0,scalar(4.),scalar(4.),scalar(16.),o);
    verified(scaled,2,1,2,2);
    near(scaled.process_covariance(0,0),4.*349./289.,3e-13,"State units square estimated Q");
    near(scaled.measurement_covariance(0,0),16.*15./17.,3e-13,"Output units square estimated R");
    near(scaled.log_likelihood,original.log_likelihood-2.*std::log(4.),3e-13,"Output units shift observed density, not covariance law");
}
void convergence(){
    // Known deterministic zero state with C=0, Q fixed, R estimated. R M-step
    // is exactly the observed average of squares and becomes a fixed point.
    Matrix Y(1,3);Y<<-1.,2.,3.;auto o=options(1,1,false,true);o.maximum_iterations=10;o.maximum_e_steps=11;
    const auto f=fit_linear_gaussian_noise_em(scalar_model(0.,0.),Matrix(),Y,{},one_vector(0.),scalar(1.),scalar(1.),scalar(1.),o);
    verified(f,3,1,2,3);check(f.complete()&&f.relative_fixed_point_change==0.,"Known mean noise variance reaches exact constrained EM fixed point");near(f.measurement_covariance(0,0),14./3.,2e-14,"Analytic sample second moment");
}
}
int main(){scalar_reference();missing_reference();fixed_and_identifiability();observation_timing_identifiability();coupled_reference();failures_and_rollback();validation();covariance_boundary_likelihood();physical_units();convergence();}
