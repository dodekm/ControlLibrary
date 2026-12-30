#include <control_library/principal_component_pursuit.hpp>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
using namespace control_library;
namespace {
void require(bool v,const char* why){if(!v)throw std::runtime_error(why);}
void near(double a,double b,double tol,const char* why){
    if(!std::isfinite(a)||!std::isfinite(b)||std::abs(a-b)>tol){
        std::cerr<<why<<": "<<a<<" vs "<<b<<" tolerance "<<tol<<'\n';throw std::runtime_error(why);
    }
}
double physical_bound(double x,const PrincipalComponentPursuitResult& r){return std::scalbn(x,r.objective_exponent+r.data_exponent);}
Matrix scaled(const Matrix& a,int e){
    Matrix x(a.rows(),a.cols());for(Eigen::Index j=0;j<a.cols();++j)for(Eigen::Index i=0;i<a.rows();++i)x(i,j)=std::scalbn(a(i,j),-e);return x;
}
struct Independent {double primal{},dual{},feasibility{};};
Independent verify(const Matrix& a,const PrincipalComponentPursuitResult& r,double tol){
    require(r.verified_certificate&&r.low_rank.rows()==a.rows()&&r.sparse.cols()==a.cols()&&r.dual.allFinite(),"certificate dimensions");
    const Matrix x=scaled(a,r.data_exponent);
    const double n=x.norm(),feas=n==0.?0.:(x-r.low_rank-r.sparse).norm()/n;
    Eigen::JacobiSVD<Matrix> low(r.low_rank),dual(r.dual);
    const double spectral=dual.singularValues().size()?dual.singularValues()(0):0.;
    const double maximum=r.dual.cwiseAbs().maxCoeff();
    require(spectral<=1.+tol&&maximum<=r.sparse_weight&&r.dual_spectral_upper<=1.&&
            r.dual_maximum_absolute<=r.sparse_weight,"independent actual dual feasibility");
    require(r.dual_spectral_upper+tol>=spectral,"reported spectral upper");
    // Independent convex objective of the mathematically corrected sparse
    // part in ordinary normalized physical units. Direct SVD + independent
    // extended-precision weighted L1 and dual dot.
    long double l1=0.,d=0.;
    for(Eigen::Index j=0;j<a.cols();++j)for(Eigen::Index i=0;i<a.rows();++i){
        l1+=std::abs(static_cast<long double>(x(i,j))-r.low_rank(i,j));
        d+=static_cast<long double>(x(i,j))*r.dual(i,j);
    }
    const double obj=low.singularValues().sum()+r.sparse_weight*static_cast<double>(l1);
    const double lower=std::scalbn(r.scaled_dual_lower,r.objective_exponent);
    const double upper=std::scalbn(r.scaled_primal_upper,r.objective_exponent);
    const double scale=std::max(1.,std::max(obj,upper));
    require(upper+tol*scale>=obj&&lower<=static_cast<double>(d)+tol*scale&&lower<=upper,"independent primal-dual brackets");
    near(r.relative_feasibility,feas,tol,"independent original feasibility");
    require(r.relative_feasibility_upper>=r.relative_feasibility&&
            r.raw_relative_feasibility_upper>=r.raw_relative_feasibility,
            "numerical upper feasibility estimates contain measured values");
    near(r.relative_gap,upper==0.?0.:(upper-lower)/upper,tol,"gap arithmetic");
    return {obj,static_cast<double>(d),feas};
}
void examples(){
    Matrix a(1,1);a<<-3.;
    for(double lambda:{.25,1.,2.}){
        PrincipalComponentPursuitOptions o;o.sparse_weight=lambda;
        const auto r=principal_component_pursuit(a,o);
        require(r.complete()&&r.iterations==0,"analytic scalar endpoints");
        const double optimum=3.*std::min(lambda,1.);
        const auto independent=verify(a,r,1e-12);
        near(std::scalbn(independent.primal,r.data_exponent),optimum,1e-12,"scalar convex optimum");
        require(physical_bound(r.scaled_dual_lower,r)<=optimum&&physical_bound(r.scaled_primal_upper,r)>=optimum,"scalar objective bracket");
        near(r.relative_feasibility,0.,0.,"scalar exact feasibility");
    }
    // Boundary lambda=1 is not a uniqueness condition. Dense rank-one
    // minimum switches at lambda=1/sqrt(mn), with known dual constant.
    Matrix all=Matrix::Constant(3,3,2.);
    for(double lambda:{.25,1./3.,.5}){
        PrincipalComponentPursuitOptions o;o.sparse_weight=lambda;
        auto r=principal_component_pursuit(all,o);
        require(r.complete(),"dense rank one known convex optimum");
        const double optimum=std::min(6.,18.*lambda);
        const auto ref=verify(all,r,1e-10);
        near(std::scalbn(ref.primal,r.data_exponent),optimum,1e-5,"dense rank-one objective");
        require(physical_bound(r.scaled_dual_lower,r)<=optimum+1e-11&&physical_bound(r.scaled_primal_upper,r)+1e-11>=optimum,"dense exact dual bound");
    }
    // Orthogonal block certificate: dense 3x3 constant block and
    // isolated scalar. Dual block constant 1/3 and scalar .5 give
    // spectral norm <=1 and entrywise bound lambda=.5 exactly.
    a=Matrix::Zero(4,4);a.topLeftCorner(3,3).setConstant(.4);a(3,3)=2.;
    PrincipalComponentPursuitOptions o;o.sparse_weight=.5;o.relative_gap_tolerance=1e-7;
    auto r=principal_component_pursuit(a,o);
    require(r.complete()&&r.iterations>0,"mixed block convex optimum");
    const auto ref=verify(a,r,1e-11);
    near(std::scalbn(ref.primal,r.data_exponent),2.2,1e-6,"mixed objective");
    require(physical_bound(r.scaled_dual_lower,r)<=2.2+1e-11&&physical_bound(r.scaled_primal_upper,r)+1e-11>=2.2,"mixed exact objective bracket");
    a.setZero();r=principal_component_pursuit(a,o);
    require(r.complete()&&r.relative_gap==0.&&r.iterations==0&&r.svd_factorizations==0,"zero matrix");
}
void ranges(){
    Matrix a(2,2);a<<0x1p900,0.,0.,-0x1p899;
    PrincipalComponentPursuitOptions o;o.sparse_weight=.5;
    auto high=principal_component_pursuit(a,o);
    require(high.complete()&&high.data_exponent==901,"large data scale");
    a<<0x1p-900,0.,0.,-0x1p-901;
    auto low=principal_component_pursuit(a,o);
    require(low.complete()&&low.data_exponent==-899&&
            (high.low_rank.array()==low.low_rank.array()).all()&&
            (high.sparse.array()==low.sparse.array()).all(),"exact common scale invariance");
    a<<1.,0.,0.,1.;o.sparse_weight=std::numeric_limits<double>::denorm_min();
    auto r=principal_component_pursuit(a,o);
    require(r.complete()&&r.scaled_primal_upper>0.&&r.scaled_dual_lower>0.&&r.objective_exponent<-1000,
            "positive tiny objective preserved in scale");
    near(r.relative_gap,0.,1e-12,"tiny lambda gap");
    // The true physical optimum can be below the smallest positive
    // binary64 magnitude while BOTH normalized objective bounds remain
    // positive in their common exponent. A zero physical conversion is
    // not evidence of a zero objective or a zero relative gap denominator.
    Matrix extreme(1,1);extreme<<std::numeric_limits<double>::denorm_min();
    const auto tiny_objective=principal_component_pursuit(extreme,o);
    require(tiny_objective.complete()&&tiny_objective.scaled_primal_upper>0.&&
            tiny_objective.scaled_dual_lower>0.&&tiny_objective.data_exponent==-1073&&
            tiny_objective.objective_exponent+tiny_objective.data_exponent<-1074&&
            physical_bound(tiny_objective.scaled_primal_upper,tiny_objective)==0.,
            "physical objective below binary64 range");
    near(tiny_objective.relative_gap,0.,1e-12,"subnormal physical objective gap");
    o.sparse_weight=std::numeric_limits<double>::max();
    r=principal_component_pursuit(a,o);
    require(r.complete()&&r.scaled_primal_upper>0.&&r.objective_exponent<10,"large lambda endpoint");
    require(physical_bound(r.scaled_dual_lower,r)<=2.&&physical_bound(r.scaled_primal_upper,r)>=2.&&
            r.relative_gap<=o.relative_gap_tolerance,"large lambda exact objective bracket");
    // A row of two maximal represented values has a nuclear norm
    // above binary64 maximum. The scaled convex bounds remain finite.
    extreme.resize(1,2);extreme.setConstant(std::numeric_limits<double>::max());
    const auto huge_objective=principal_component_pursuit(extreme,o);
    require(huge_objective.complete()&&huge_objective.data_exponent==1024&&
            std::isfinite(huge_objective.scaled_primal_upper)&&huge_objective.scaled_dual_lower>0.&&
            std::isinf(physical_bound(huge_objective.scaled_primal_upper,huge_objective)),
            "physical objective above binary64 range");
    require(huge_objective.relative_gap<=o.relative_gap_tolerance,"overflowed physical objective gap");
    o.sparse_weight=.5;a<<0x1p900,0.,0.,0x1p-900;
    r=principal_component_pursuit(a,o);
    require(!r.complete()&&!r.verified_certificate&&r.low_rank.size()==0,"lost normalized data");
    a<<1.,0.,0.,3.*std::numeric_limits<double>::denorm_min();r=principal_component_pursuit(a,o);
    require(!r.complete()&&!r.verified_certificate,"rounded nonzero data");
}
void budgets_and_invalid(){
    Matrix a=Matrix::Zero(4,4);a.topLeftCorner(3,3).setConstant(.4);a(3,3)=2.;
    PrincipalComponentPursuitOptions o;o.sparse_weight=.5;o.maximum_iterations=0;
    auto r=principal_component_pursuit(a,o);
    require(r.status==NumericalStatus::max_iterations&&r.verified_certificate&&r.iterations==0&&r.svd_factorizations==0,"initial feasible cap");
    o.maximum_iterations=20;o.maximum_svd_factorizations=1;o.certificate_interval=1;
    r=principal_component_pursuit(a,o);
    require(r.status==NumericalStatus::max_iterations&&r.verified_certificate&&r.svd_factorizations==1&&r.iterations==1,"actual SVD cap");
    // One ADMM update completed but the certificate's required dual SVD
    // could not start. Every published matrix/diagnostic must still be
    // the initial feasible sparse-only prefix, not an uncertified iterate.
    require(r.low_rank.isZero(0.)&&r.dual.isZero(0.)&&
            (r.sparse.array()==scaled(a,r.data_exponent).array()).all()&&
            r.relative_gap==1.&&r.raw_relative_feasibility==1.&&r.certificate_iteration==0,
            "SVD cap retains entire published certificate prefix");
    o=PrincipalComponentPursuitOptions{};o.sparse_weight=.5;o.penalty=std::numeric_limits<double>::denorm_min();
    r=principal_component_pursuit(a,o);
    require(r.status==NumericalStatus::numerical_failure&&r.verified_certificate&&
            r.iterations==0&&r.svd_factorizations==0&&r.low_rank.isZero(0.),
            "unrepresentable ADMM threshold preserves baseline, not work exhaustion");
    o=PrincipalComponentPursuitOptions{};o.sparse_weight=2.;o.maximum_svd_factorizations=0;
    r=principal_component_pursuit(a,o);
    require(r.status==NumericalStatus::max_iterations&&r.verified_certificate&&
            r.iterations==0&&r.svd_factorizations==0&&r.low_rank.isZero(0.),
            "analytic endpoint still requires available certificate work");
    o=PrincipalComponentPursuitOptions{};o.sparse_weight=.5;o.maximum_iterations=1;
    r=principal_component_pursuit(a,o);
    require(!r.complete()&&r.verified_certificate&&r.iterations==1,"iteration cap honest feasible candidate");
    verify(a,r,1e-11);
    o.maximum_iterations=3;o.certificate_interval=1;o.relative_gap_tolerance=1e-14;o.relative_feasibility_tolerance=1e-14;
    r=principal_component_pursuit(a,o);
    require(!r.complete()&&r.verified_certificate&&r.certificate_iteration<=r.iterations&&r.iterations<=3,
            "strict limited ADMM candidate retains certified iteration");
    verify(a,r,1e-11);
    auto invalid=[&](PrincipalComponentPursuitOptions opts,Matrix x){
        bool caught=false;try{(void)principal_component_pursuit(x,opts);}catch(const std::invalid_argument&){caught=true;}require(caught,"invalid");
    };
    o=PrincipalComponentPursuitOptions{};o.sparse_weight=0.;invalid(o,a);
    o=PrincipalComponentPursuitOptions{};o.penalty=0.;invalid(o,a);
    o=PrincipalComponentPursuitOptions{};o.certificate_interval=0;invalid(o,a);
    o=PrincipalComponentPursuitOptions{};Matrix x=a;x(0,0)=std::numeric_limits<double>::quiet_NaN();invalid(o,x);
    o.maximum_workspace_entries=10;bool caught=false;try{(void)principal_component_pursuit(a,o);}
    catch(const std::length_error&){caught=true;}require(caught,"workspace");
}
void references(){
    std::mt19937_64 rng(20261230);
    double max_obj=0.,max_gap=0.,max_feas=0.,max_dual=0.;
    std::size_t sum_iterations=0,sum_svd=0;
    for(int t=0;t<64;++t){
        const Eigen::Index k=2+t%4;
        const double lambda=.5*(1.+1./static_cast<double>(k));
        const double dense=.25+std::ldexp(static_cast<double>(rng()%128),-7);
        const double isolated=.5+std::ldexp(static_cast<double>(rng()%64),-5);
        Matrix a=Matrix::Zero(k+1,k+1);
        Vector left(k),right(k);
        for(Eigen::Index i=0;i<k;++i){left(i)=rng()%2?1.:-1.;right(i)=rng()%2?1.:-1.;}
        a.topLeftCorner(k,k)=dense*left*right.transpose();a(k,k)=t%2?isolated:-isolated;
        // Exact independent primal-dual proof: rank-one dense block has
        // nuclear norm k*dense; isolated scalar is cheaper sparse.
        // Dual block left*right^T/k plus lambda*sign(isolated) has
        // spectral norm 1 and infinity norm at most lambda.
        const double optimum=k*dense+lambda*isolated;
        PrincipalComponentPursuitOptions o;o.sparse_weight=lambda;o.relative_gap_tolerance=1e-7;
        auto r=principal_component_pursuit(a,o);
        if(!r.complete())std::cerr<<"case "<<t<<", iterations "<<r.iterations<<", gap "<<r.relative_gap
                                    <<", raw "<<r.raw_relative_feasibility<<", "<<r.message<<'\n';
        require(r.complete()&&r.certificate_iteration==r.iterations,"certifiable independent block problem");
        const auto ref=verify(a,r,1e-11);
        const double actual=std::scalbn(ref.primal,r.data_exponent);
        const double upper=physical_bound(r.scaled_primal_upper,r),lower=physical_bound(r.scaled_dual_lower,r);
        require(lower<=optimum+1e-11&&upper+1e-11>=optimum,"known optimal bracket");
        max_obj=std::max(max_obj,std::abs(actual-optimum)/optimum);
        max_gap=std::max(max_gap,r.relative_gap);max_feas=std::max(max_feas,r.raw_relative_feasibility_upper);
        max_dual=std::max(max_dual,r.dual_spectral_upper);sum_iterations+=r.iterations;sum_svd+=r.svd_factorizations;
    }
    std::cout<<"64 independent analytic mixed-block primal-dual certificates, iterations "<<sum_iterations<<", SVD "<<sum_svd
             <<"; max objective relative "<<max_obj<<", gap "<<max_gap<<", raw feasibility "<<max_feas
             <<", dual spectral upper "<<max_dual<<'\n';
    require(max_obj<1e-7&&max_gap<=1e-7&&max_feas<=1e-8&&max_dual<=1.,"independent convex certificate");
}
// Strict sparse-endpoint dispatch witness. In exact binary rational
// arithmetic, 3*lambda_lo^2-1 = -587556922996717/5070602400912917605986812821504,
// and 3*lambda_hi^2-1 = 21800942718268379/81129638414606681695789005144064.
// The rounded reciprocal sqrt(3) is lambda_hi, but the analytic sufficient
// inequality only covers the lower neighbor. Both feasible solutions
// may be within the numerical gap budget. The above-boundary route must
// not be labeled/provided as the exact analytic sparse endpoint.
void strict_endpoint_dispatch(){
    const Matrix a=Matrix::Ones(1,3);
    PrincipalComponentPursuitOptions o;o.maximum_iterations=0;o.sparse_weight=0x1.279a74590331cp-1;
    const auto lo=principal_component_pursuit(a,o);
    require(lo.complete()&&lo.iterations==0&&lo.svd_factorizations==1,
            "exact sparse endpoint below threshold");
    o.sparse_weight=0x1.279a74590331dp-1;
    const auto hi=principal_component_pursuit(a,o);
    require(hi.status==NumericalStatus::max_iterations&&hi.verified_certificate&&hi.iterations==0&&
            hi.svd_factorizations==0&&hi.certificate_iteration==0&&hi.relative_gap==1.,
            "above exact sparse threshold must not shortcut");
    require(hi.low_rank.isZero(0.)&&hi.dual.isZero(0.)&&
            (hi.sparse.array()==scaled(a,hi.data_exponent).array()).all(),"boundary kept exact feasible initialization");
    const Matrix b=Matrix::Ones(2,2);
    o.sparse_weight=.5;
    const auto eq=principal_component_pursuit(b,o);
    require(eq.complete()&&eq.iterations==0&&eq.svd_factorizations==1,"exact sparse endpoint equality");
    o.sparse_weight=std::nextafter(.5,std::numeric_limits<double>::infinity());
    const auto above=principal_component_pursuit(b,o);
    require(above.status==NumericalStatus::max_iterations&&above.svd_factorizations==0&&
            above.verified_certificate&&above.relative_gap==1.,"adjacent above dyadic equality");
}
void aliased_nuclear_endpoint(){
    // A nonzero rectangular rank-one matrix has singular value
    // ||(3,4)|| * ||(3,-4)|| = 25; its entrywise L1 norm is 49.
    // Signed zero entries and exact common binary data scales ensure
    // the same Matrix endpoint, not a numerical "nearly equal" test.
    Matrix a=Matrix::Constant(16,2,-0.);
    a(0,0)=9.;a(0,1)=-12.;a(15,0)=12.;a(15,1)=-16.;
    for(bool wide:{false,true})for(int e:{-1070,-900,0,900}){
        const Matrix original=(wide?Matrix(a.transpose()):a).unaryExpr([&](double v){return std::scalbn(v,e);});
        PrincipalComponentPursuitOptions o;o.maximum_iterations=0;o.maximum_svd_factorizations=2;
        for(double lambda:{1.,std::numeric_limits<double>::max()}){
            o.sparse_weight=lambda;
            const auto r=principal_component_pursuit(original,o);
            const Matrix x=scaled(original,r.data_exponent);
            const double optimum=std::scalbn(25.,e-r.data_exponent);
            require(r.complete()&&r.iterations==0&&r.certificate_iteration==0&&
                    r.certificate_checks==2&&r.svd_factorizations==2&&r.sparse.isZero(0.)&&
                    r.low_rank.size()==x.size()&&std::memcmp(r.low_rank.data(),x.data(),static_cast<std::size_t>(x.size())*sizeof(double))==0,
                    "nuclear endpoint exact aliased low-rank and unchanged SVD work");
            require(std::scalbn(r.scaled_dual_lower,r.objective_exponent)<=optimum&&
                    std::scalbn(r.scaled_primal_upper,r.objective_exponent)>=optimum,
                    "nuclear endpoint independent rank-one objective bracket");
            verify(original,r,1e-10);
        }
        // The separate sparse-only and zero-iteration initialization
        // use distinct Matrix operands; the nonalias L1 cost must remain.
        o.sparse_weight=0x1p-10;
        const auto sparse=principal_component_pursuit(original,o);
        const double optimum=std::scalbn(49.,e-sparse.data_exponent-10);
        require(sparse.complete()&&sparse.low_rank.isZero(0.)&&sparse.svd_factorizations==1&&
                sparse.certificate_checks==2&&sparse.iterations==0&&
                std::scalbn(sparse.scaled_dual_lower,sparse.objective_exponent)<=optimum&&
                std::scalbn(sparse.scaled_primal_upper,sparse.objective_exponent)>=optimum,
                "nonalias sparse endpoint keeps independent nonzero L1 objective");
        o.sparse_weight=.75;
        const auto capped=principal_component_pursuit(original,o);
        require(capped.status==NumericalStatus::max_iterations&&capped.verified_certificate&&
                capped.iterations==0&&capped.svd_factorizations==0&&capped.certificate_checks==1&&
                capped.low_rank.isZero(0.)&&capped.scaled_primal_upper>0.,
                "nonalias cap0 initial certificate and nonzero L1 cost");
        // Even after the aliased cost is known, the required dual SVD
        // cannot be skipped when its budget is exhausted.
        o.sparse_weight=1.;o.maximum_svd_factorizations=1;
        const auto partial=principal_component_pursuit(original,o);
        require(partial.status==NumericalStatus::max_iterations&&partial.verified_certificate&&
                partial.iterations==0&&partial.svd_factorizations==1&&partial.certificate_checks==2&&
                partial.low_rank.isZero(0.)&&partial.scaled_primal_upper>0.,
                "nuclear endpoint dual cap retains nonalias initial certificate");
    }
}
Matrix hadamard(Eigen::Index k){
    Matrix h(k,k);
    for(Eigen::Index j=0;j<k;++j)for(Eigen::Index i=0;i<k;++i){
        auto bits=static_cast<unsigned long long>(i&j);bool odd=false;
        for(;bits;bits>>=1)if(bits&1ULL)odd=!odd;
        h(i,j)=odd?-1.:1.;
    }
    return h;
}
void larger_rank_envelope(){
    // Sylvester Hadamard matrices have exact Gram k I. For lambda=1
    // nuclear-only endpoint optimum k*sqrt(k) is exactly representable
    // at powers of four: no numerical oracle slack in these brackets.
    PrincipalComponentPursuitOptions o;o.sparse_weight=1.;o.maximum_iterations=0;
    o.relative_gap_tolerance=1e-8;
    for(Eigen::Index k:{4,16,64}){
        const Matrix h=hadamard(k);const double optimum=static_cast<double>(k)*std::sqrt(static_cast<double>(k));
        const auto r=principal_component_pursuit(h,o);
        require(r.complete()&&r.certificate_iteration==0&&r.relative_gap<=o.relative_gap_tolerance,
                "larger-rank numerical envelope remains useful");
        require(physical_bound(r.scaled_dual_lower,r)<=optimum&&physical_bound(r.scaled_primal_upper,r)>=optimum,
                "exact Hadamard objective bracket");
        verify(h,r,1e-10);
    }
    Matrix rectangular(16,4);
    for(Eigen::Index i=0;i<4;++i)rectangular.middleRows(4*i,4)=hadamard(4);
    const auto r=principal_component_pursuit(rectangular,o);
    require(r.complete()&&physical_bound(r.scaled_dual_lower,r)<=16.&&
            physical_bound(r.scaled_primal_upper,r)>=16.,"exact rectangular Gram objective bracket");
    verify(rectangular,r,1e-10);
}
} // namespace
int main(){examples();ranges();budgets_and_invalid();references();strict_endpoint_dispatch();aliased_nuclear_endpoint();larger_rank_envelope();std::cout<<"PCP passed\n";}
