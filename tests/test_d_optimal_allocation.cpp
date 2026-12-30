#include <control_library/d_optimal_allocation.hpp>
#include <Eigen/Cholesky>
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace control_library;
namespace {
using Index=Eigen::Index;
void require(bool v,const char* why){if(!v)throw std::runtime_error(why);}
void near(double a,double b,double tol,const char* why){
    if(!std::isfinite(a)||std::abs(a-b)>tol){std::cerr<<why<<": "<<a<<" vs "<<b<<'\n';throw std::runtime_error(why);}
}
void simplex(const Vector& w){
    double sum=0.;
    for(Index i=0;i<w.size();++i){
        require(std::isfinite(w(i))&&w(i)>=0.&&w(i)<=1.,"Exact feasible simplex component");
        const double mass=std::scalbn(w(i),53);
        require(std::floor(mass)==mass,"Exact represented lattice mass");
        sum+=w(i);
    }
    require(sum==1.,"Exact represented simplex sum");
}
struct Direct{Matrix information;Vector score;double gain{},gap{};};
// Independent direct posterior accumulation/Cholesky reference in moderate
// original units, not the production prior-relative weighted QR.
Direct direct(const Matrix& H,const DOptimalAllocationOptions& o,const Vector& w){
    const Index p=H.cols(),m=H.rows();
    const Matrix R=o.prior_information_root.size()?o.prior_information_root:Matrix::Identity(p,p);
    Matrix A=H;
    for(Index i=0;i<m;++i)for(Index j=0;j<p;++j)
        A(i,j)*=(o.parameter_scales.size()?o.parameter_scales(j):1.)/(o.standard_deviations.size()?o.standard_deviations(i):1.);
    Direct v;v.information=R.transpose()*R;
    for(Index i=0;i<m;++i)v.information.noalias()+=o.total_budget*w(i)*A.row(i).transpose()*A.row(i);
    Eigen::LLT<Matrix> chol(v.information);
    require(chol.info()==Eigen::Success,"Independent direct SPD information");
    const Matrix L=chol.matrixL();v.gain=0.;
    for(Index i=0;i<p;++i)v.gain+=2.*std::log(L(i,i)/R(i,i));
    v.score.resize(m);
    for(Index i=0;i<m;++i)v.score(i)=o.total_budget*A.row(i).dot(chol.solve(A.row(i).transpose()));
    v.gap=v.score.maxCoeff()-w.dot(v.score);return v;
}
void verify(const Matrix& H,const DOptimalAllocationOptions& o,const DOptimalAllocationResult& r,bool success=true){
    if(success&&!r.complete())std::cerr<<"allocation status "<<static_cast<int>(r.status)<<": "<<r.message<<", gap "<<r.numerical_gap<<" upper "<<r.numerical_gap_upper_estimate<<", moves "<<r.accepted_exchanges<<'\n';
    require(r.verified_incumbent&&r.gap_resolved&&r.complete()==success,"Verified allocation and expected stopping");
    require(r.weights.size()==H.rows()&&r.scores.size()==H.rows(),"Allocation result shapes");simplex(r.weights);
    require(r.score_lower_estimates.size()==H.rows()&&r.score_upper_estimates.size()==H.rows(),"Score envelope shapes");
    require((r.score_lower_estimates.array()<=r.scores.array()).all()&&(r.scores.array()<=r.score_upper_estimates.array()).all(),"Numerical score envelope contains score");
    require(r.factorizations<=o.maximum_factorizations&&r.accepted_exchanges<=o.maximum_exchange_steps&&
            r.score_evaluations<=o.maximum_score_evaluations&&r.verification_passes<=o.maximum_verification_passes&&
            r.tracked_workspace_entries<=o.maximum_workspace_entries,"Actual work caps");
    if(success)require(r.numerical_gap_upper_estimate<=o.absolute_log_gap_tolerance,"Numerical continuous gap target met");
    const auto ref=direct(H,o,r.weights);
    near(r.log_information_gain,ref.gain,2e-10,"Original-unit log information gain");
    require((r.scores-ref.score).stableNorm()<2e-9*std::max(1.,ref.score.stableNorm()),"Independent original-unit scores");
    require((ref.score.array()>=r.score_lower_estimates.array()-2e-12).all()&&
            (ref.score.array()<=r.score_upper_estimates.array()+2e-12).all(),"Independent moderate reference inside numerical score envelope");
    near(r.numerical_gap,ref.gap,2e-10,"Independent continuous numerical gap");
    require(ref.gap<=r.numerical_gap_upper_estimate+2e-12,"Independent moderate direct gap below numerical estimate");
    const Matrix R=o.prior_information_root.size()?o.prior_information_root:Matrix::Identity(H.cols(),H.cols());
    Matrix rel=r.prior_relative_information_root;
    for(Index i=0;i<rel.size();++i)rel.data()[i]=std::scalbn(rel.data()[i],r.information_root_exponent);
    const Matrix physical=rel*R;
    require((physical.transpose()*physical-ref.information).stableNorm()<2e-10*std::max(1.,ref.information.stableNorm()),"Independent physical posterior root reconstruction");
}
void exact_cases(){
    Matrix H(2,2);H<<2.,0.,0.,1.;
    DOptimalAllocationOptions o;auto r=optimize_d_optimal_allocation(H,o);verify(H,o,r);
    near(r.weights(0),7./8.,1e-8,"Exact diagonal continuous weight");
    near(r.weights(1),1./8.,1e-8,"Exact diagonal second weight");
    near(r.log_information_gain,std::log(81./16.),2e-12,"Exact diagonal determinant gain");
    for(Index i=0;i<2;++i)near(r.scores(i),8./9.,2e-8,"Exact diagonal optimal score");
    require(r.accepted_exchanges>=1,"Nontrivial exact exchange");
    H.resize(3,2);H<<5.,0.,3.,4.,3.,-4.;
    r=optimize_d_optimal_allocation(H,o);verify(H,o,r);
    const Vector w=(Vector(3)<<7./32.,25./64.,25./64.).finished();
    require((r.weights-w).stableNorm()<5e-8,"Exact coupled optimum weights");
    near(r.log_information_gain,std::log(729./4.),2e-12,"Exact coupled determinant gain");
    for(Index i=0;i<3;++i)near(r.scores(i),50./27.,2e-8,"Exact coupled active scores");
    H<<1.,0.,1.,0.,0.,1.;r=optimize_d_optimal_allocation(H,o);verify(H,o,r);
    near(r.weights(0)+r.weights(1),.5,1e-8,"Duplicate aggregate mass");
    near(r.weights(2),.5,1e-8,"Duplicate complementary mass");
    near(r.log_information_gain,std::log(9./4.),2e-12,"Duplicate nonunique objective");
    H<<2.,0.,1.,0.,0.,0.;r=optimize_d_optimal_allocation(H,o);verify(H,o,r);
    near(r.weights(0),1.,1e-8,"Rank-deficient candidate pool with SPD prior");
    near(r.log_information_gain,std::log(5.),2e-12,"Rank-deficient pool objective");
    H.resize(3,1);H<<1.,1.,-1.;o.total_budget=2.;o.parameter_scales=Vector::Constant(1,3.);
    o.standard_deviations=(Vector(3)<<2.,1.,1.).finished();o.prior_information_root=Matrix::Constant(1,1,2.);
    r=optimize_d_optimal_allocation(H,o);verify(H,o,r);
    near(r.weights(0),0.,1e-8,"Scalar known noise weaker row");
    near(r.weights(1)+r.weights(2),1.,1e-8,"Scalar tied best allocation");
    near(r.log_information_gain,std::log(22./4.),2e-12,"Scalar exact prior-relative objective");
}
void congruence_and_range(){
    Matrix H(3,2);H<<1.,3.,2.,-1.,-2.,4.;
    DOptimalAllocationOptions o;o.total_budget=2.5;
    o.standard_deviations=(Vector(3)<<2.,3.,1.).finished();o.parameter_scales=(Vector(2)<<.5,2.).finished();
    o.prior_information_root.resize(2,2);o.prior_information_root<<2.,.5,0.,1.5;
    const auto base=optimize_d_optimal_allocation(H,o);verify(H,o,base);
    // Exact dyadic change of scaled parameter-coordinate units. Work with
    // prior roots and sensitivities, never square unrepresentable physical F.
    for(int k:{-900,-400,400,900}){
        Matrix recoded=H;auto r_o=o;
        for(Index j=0;j<2;++j){
            const int e=j==0?k:-k;
            for(Index i=0;i<H.rows();++i)recoded(i,j)=std::scalbn(H(i,j),e);
            for(Index i=0;i<2;++i)r_o.prior_information_root(i,j)=std::scalbn(o.prior_information_root(i,j),e);
        }
        const auto r=optimize_d_optimal_allocation(recoded,r_o);
        require(r.complete()&&r.verified_incumbent,"Exact reversible large prior/sensitivity recode");
        simplex(r.weights);
        require((r.weights-base.weights).stableNorm()<2e-9,"Congruence-invariant allocation");
        near(r.log_information_gain,base.log_information_gain,1e-11,"Congruence-invariant objective");
        require((r.scores-base.scores).stableNorm()<1e-10,"Congruence-invariant score");
    }
    Matrix one=Matrix::Constant(1,1,0x1p900);o=DOptimalAllocationOptions{};o.parameter_scales=Vector::Constant(1,0x1p900);
    auto r=optimize_d_optimal_allocation(one,o);
    require(r.status==NumericalStatus::numerical_failure&&!r.verified_incumbent&&r.weights.size()==0,"True unresolved prior/source range is not success");
    one(0,0)=0x1p-1000;o.parameter_scales(0)=0x1p-1000;r=optimize_d_optimal_allocation(one,o);
    require(r.status==NumericalStatus::numerical_failure&&!r.verified_incumbent,"Nonzero original source loss rejected");
    Matrix near_collinear(2,2);near_collinear<<1.,1.,2.,2.+0x1p-51;
    o=DOptimalAllocationOptions{};r=optimize_d_optimal_allocation(near_collinear,o);verify(near_collinear,o,r);
    near(r.weights(1),1.,1e-8,"Represented near-collinear stronger candidate");
}
void caps_and_diagnostics(){
    Matrix H(2,2);H<<2.,0.,0.,1.;
    DOptimalAllocationOptions o;const auto initial_o=[&](){auto x=o;x.maximum_exchange_steps=0;return x;}();
    const auto initial=optimize_d_optimal_allocation(H,initial_o);verify(H,initial_o,initial,false);
    require(initial.status==NumericalStatus::max_iterations&&initial.accepted_exchanges==0,"Zero exchange cap retains verified initial");
    for(int cap=0;cap<3;++cap){
        auto x=o;
        if(cap==0)x.maximum_factorizations=0;
        if(cap==1)x.maximum_score_evaluations=0;
        if(cap==2)x.maximum_verification_passes=0;
        const auto r=optimize_d_optimal_allocation(H,x);
        require(r.status==NumericalStatus::max_iterations&&!r.verified_incumbent&&r.factorizations==0&&r.score_evaluations==0,"Zero initial budget no solver work");
    }
    for(int cap=0;cap<3;++cap){
        auto x=o;
        if(cap==0)x.maximum_factorizations=1;
        if(cap==1)x.maximum_score_evaluations=static_cast<std::size_t>(H.rows());
        if(cap==2)x.maximum_verification_passes=1;
        const auto r=optimize_d_optimal_allocation(H,x);verify(H,x,r,false);
        require(r.status==NumericalStatus::max_iterations&&r.weights==initial.weights&&r.accepted_exchanges==0,"Trial cap rollback to exact verified initial");
    }
    // Family of non-dyadic line optima: some adjacent lattice comparisons
    // require a second trial. A cap after the first actual attempt cannot
    // publish a partially compared trial. No hardcoded rounded neighbor.
    bool interrupted=false;
    for(int i=2;i<=7;++i){
        Matrix A=Matrix::Zero(2,2);A(0,0)=i;A(1,1)=i+1;
        auto limited=o;limited.maximum_factorizations=2;
        const auto r=optimize_d_optimal_allocation(A,limited);
        require(r.status==NumericalStatus::max_iterations||r.status==NumericalStatus::success,"Adjacent trial work status");
        require(r.factorizations<=2&&r.verified_incumbent,"Adjacent trial cap and incumbent");
        simplex(r.weights);
        if(r.factorizations==2&&r.accepted_exchanges==0){require(r.weights==Vector::Constant(2,.5),"Partial trial retained initial masses");interrupted=true;}
    }
    require(interrupted,"Actual at least one two-neighbor cap rollback");
    Matrix non_dyadic(2,2);non_dyadic<<2.,0.,0.,3.;
    o.absolute_log_gap_tolerance=1e-30;
    auto r=optimize_d_optimal_allocation(non_dyadic,o);
    require(!r.complete()&&r.verified_incumbent&&r.numerical_gap_upper_estimate>o.absolute_log_gap_tolerance,"No false continuous success at unresolvable tiny gap");
    simplex(r.weights);
    o=DOptimalAllocationOptions{};o.total_budget=0.;o.maximum_factorizations=o.maximum_score_evaluations=o.maximum_verification_passes=o.maximum_exchange_steps=0;
    o.maximum_workspace_entries=24; // exact output-only path, not unallocated QR work
    H(0,0)=0x1p900;o.parameter_scales=Vector::Constant(2,0x1p900);
    r=optimize_d_optimal_allocation(H,o);
    require(r.complete()&&r.factorizations==0&&r.score_evaluations==0&&r.log_information_gain==0.&&r.numerical_gap_upper_estimate==0.,"Exact zero budget no work despite extreme directions");
    simplex(r.weights);
    Matrix zero=Matrix::Zero(3,2);o.total_budget=1.;r=optimize_d_optimal_allocation(zero,o);
    require(r.complete()&&r.factorizations==0&&r.numerical_gap_upper_estimate==0.,"Exact zero candidate pool no work");simplex(r.weights);
    // Normal finite numerical verification explicitly assumes nearest;
    // exact zero budget remains valid under other supported modes.
    struct Restore{int mode{std::fegetround()};~Restore(){std::fesetround(mode);}} restore;
    if(std::fesetround(FE_DOWNWARD)==0){
        o=DOptimalAllocationOptions{};r=optimize_d_optimal_allocation(Matrix::Ones(2,1),o);
        require(!r.complete()&&!r.verified_incumbent&&r.factorizations==0,"Unsupported directed numerical envelope is not success");
        o.total_budget=0.;r=optimize_d_optimal_allocation(Matrix::Ones(2,1),o);require(r.complete(),"Directed exact zero-work route");
    }
}
template<class F> void invalid(F f){bool threw=false;try{f();}catch(const std::invalid_argument&){threw=true;}require(threw,"Malformed allocation input rejected");}
void invalid_inputs(){
    const Matrix H=Matrix::Ones(3,2);
    DOptimalAllocationOptions x;
    x.total_budget=-1.;invalid([&]{(void)optimize_d_optimal_allocation(H,x);});
    x=DOptimalAllocationOptions{};x.absolute_log_gap_tolerance=0.;invalid([&]{(void)optimize_d_optimal_allocation(H,x);});
    x=DOptimalAllocationOptions{};x.standard_deviations=Vector::Ones(2);invalid([&]{(void)optimize_d_optimal_allocation(H,x);});
    x=DOptimalAllocationOptions{};x.standard_deviations=Vector::Zero(3);invalid([&]{(void)optimize_d_optimal_allocation(H,x);});
    x=DOptimalAllocationOptions{};x.parameter_scales=Vector::Constant(2,std::numeric_limits<double>::infinity());invalid([&]{(void)optimize_d_optimal_allocation(H,x);});
    x=DOptimalAllocationOptions{};x.prior_information_root=Matrix::Identity(2,2);x.prior_information_root(1,0)=1.;invalid([&]{(void)optimize_d_optimal_allocation(H,x);});
    x.prior_information_root(1,0)=0.;x.prior_information_root(0,0)=0.;invalid([&]{(void)optimize_d_optimal_allocation(H,x);});
    x=DOptimalAllocationOptions{};Matrix bad=H;bad(0,0)=std::numeric_limits<double>::quiet_NaN();invalid([&]{(void)optimize_d_optimal_allocation(bad,x);});
    invalid([&]{(void)optimize_d_optimal_allocation(Matrix(0,2),x);});
    x.maximum_workspace_entries=1;bool threw=false;try{(void)optimize_d_optimal_allocation(H,x);}catch(const std::length_error&){threw=true;}require(threw,"Workspace preflight cap");
}
void cross_curvature_direction(){
    // Prior I, B=1: the nearly parallel slightly stronger candidate
    // has the exact endpoint optimum. The Cauchy directional envelope
    // formerly required 256 exchanges/511 factorizations on this witness.
    Matrix H(2,2);H<<1.,0.,1.+0x1p-10,0x1p-20;
    DOptimalAllocationOptions o;auto r=optimize_d_optimal_allocation(H,o);verify(H,o,r);
    require(r.weights(0)==0.&&r.weights(1)==1.,"Cross-aware exact endpoint mass");
    near(r.log_information_gain,std::log1p((1.+0x1p-10)*(1.+0x1p-10)+0x1p-40),2e-12,"Cross-aware independent endpoint determinant");
    require(r.accepted_exchanges==1&&r.factorizations==2&&r.score_evaluations==4&&r.verification_passes==2,
            "Resolved cross-aware analytic endpoint rather than small conservative moves");
    const auto tracked=r.tracked_workspace_entries;
    auto capped=o;capped.maximum_factorizations=1;
    const auto prefix=optimize_d_optimal_allocation(H,capped);verify(H,capped,prefix,false);
    require(prefix.status==NumericalStatus::max_iterations&&prefix.accepted_exchanges==0&&
            prefix.weights==Vector::Constant(2,.5),"Cross-aware trial cap retains exact prior mass");
    capped=o;capped.maximum_exchange_steps=1;r=optimize_d_optimal_allocation(H,capped);verify(H,capped,r);
    require(r.weights(0)==0.&&r.weights(1)==1.&&r.accepted_exchanges==1,"Exact one-exchange cap resolves endpoint");
    auto limited=o;limited.maximum_workspace_entries=tracked-1;bool rejected=false;
    try{(void)optimize_d_optimal_allocation(H,limited);}catch(const std::length_error&){rejected=true;}
    require(rejected,"Additional private directional workspace counted before allocation");
    for(double cross:{0.,0x1p-40}){
        H<<2.,0.,cross,1.;r=optimize_d_optimal_allocation(H,o);verify(H,o,r);
        require(r.accepted_exchanges==1&&r.factorizations==2,"Already admitted orthogonal/near-orthogonal direction unchanged");
        near(r.weights(0),7./8.,1e-8,"Independent orthogonal allocation");
    }
}
void diagonal_family(){
    double max_weight=0.,max_gap=0.;
    for(Index p=2;p<=5;++p)for(int k=0;k<8;++k){
        Matrix H=Matrix::Zero(p,p);Vector inv(p);
        for(Index i=0;i<p;++i){const double a=2.+static_cast<double>((i+k)%4);H(i,i)=a;inv(i)=1./(a*a);}
        const Vector expected=Vector::Constant(p,(1.+inv.sum())/static_cast<double>(p))-inv;
        require((expected.array()>0.).all(),"Analytic water filling all active");
        DOptimalAllocationOptions o;
        const auto r=optimize_d_optimal_allocation(H,o);verify(H,o,r);
        max_weight=std::max(max_weight,(r.weights-expected).stableNorm());
        max_gap=std::max(max_gap,r.numerical_gap_upper_estimate);
        require((r.weights-expected).stableNorm()<1e-7,"Independent analytic water-filling allocation");
    }
    std::cout<<"32 independent analytic diagonal water-fill cases; max weight error "<<max_weight<<", max numerical gap estimate "<<max_gap<<'\n';
}
}
int main(){exact_cases();congruence_and_range();caps_and_diagnostics();invalid_inputs();cross_curvature_direction();diagonal_family();std::cout<<"Continuous D-optimal allocation tests passed\n";}
