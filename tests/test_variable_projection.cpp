#include <control_library/variable_projection.hpp>
#include <Eigen/QR>

#include <cmath>
#include <array>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace control_library;
namespace {
Vector values(std::initializer_list<double> list) {
    Vector x(static_cast<Eigen::Index>(list.size()));Eigen::Index i=0;
    for(double a:list)x(i++)=a;
    return x;
}
void require(bool b,const char* why){if(!b)throw std::runtime_error(why);}
template<class F> void invalid(F fn){
    try{fn();}catch(const std::invalid_argument&){return;}
    throw std::runtime_error("Invalid variable projection problem accepted");
}
Vector linear_reference(const VariableProjectionModel& m,const Vector& y) {
    const Vector rhs=m.offset.size()?Vector(y-m.offset):y;
    return m.design.colPivHouseholderQr().solve(rhs);
}
Vector residual_reference(const VariableProjectionModel& m,const Vector& y) {
    Vector r=m.design*linear_reference(m,y)-y;
    if(m.offset.size())r+=m.offset;
    return r;
}
void analytical() {
    // One column Phi=(1,t), nonzero residual. Differentiate the
    // scalar regression formula independently, including c'(t).
    const double t=.4;const Vector y=values({2.,3.});
    VariableProjectionModel m;
    m.design.resize(2,1);m.design<<1.,t;
    m.design_derivatives.resize(1,Matrix(2,1));m.design_derivatives[0]<<0.,1.;
    auto r=evaluate_variable_projection(m,y);
    const double denom=1.+t*t,c=(2.+3.*t)/denom;
    const double derivative=(3.*denom-2.*t*(2.+3.*t))/(denom*denom);
    Vector expected=values({derivative,c+t*derivative});
    require(r.complete()&&r.rank_available&&r.rank==1&&
        std::abs(r.coefficients(0)-c)<1e-14&&(r.jacobian.col(0)-expected).cwiseAbs().maxCoeff()<1e-14,
        "Independent scalar nonzero-residual full variable-projection derivative");
    const Vector v=values({0.,c});
    const Vector first=v-m.design*(m.design.transpose()*v)(0)/denom;
    require((r.jacobian.col(0)-first).norm()>.1,
        "Residual-transpose term is essential, not merely projected partial derivative");
    require(std::abs(r.partial_gradient(0)-r.residual.dot(v))<1e-14&&
        std::abs(r.residual.dot(r.jacobian.col(0))-r.partial_gradient(0))<1e-14,
        "Reduced and original partial gradients agree at linear optimum");

    // Add a nonlinear offset h=(t^2,sin t). Differentiate regression
    // scalar numerator directly instead of using the GP identity.
    m.offset=values({t*t,std::sin(t)});
    m.offset_jacobian.resize(2,1);m.offset_jacobian<<2.*t,std::cos(t);
    const Vector shifted=y-m.offset;
    const double c2=(shifted(0)+t*shifted(1))/denom;
    const double numerator_prime=-2.*t+shifted(1)-t*std::cos(t);
    const double dc2=(numerator_prime-2.*t*c2)/denom;
    expected=values({dc2+2.*t,c2+t*dc2+std::cos(t)});
    r=evaluate_variable_projection(m,y);
    require(r.complete()&&(r.jacobian.col(0)-expected).cwiseAbs().maxCoeff()<1e-14,
        "Analytical nonlinear offset derivative");

    VariableProjectionOptions o;o.force_svd=true;
    const auto exact=evaluate_variable_projection(m,y,o);
    require(exact.complete()&&exact.svd_factorizations==1&&
        (r.jacobian-exact.jacobian).cwiseAbs().maxCoeff()<1e-14,
        "Forced full-rank SVD derivative agrees");
    m.design_derivatives.clear();m.offset_jacobian.resize(0,0);
    r=evaluate_variable_projection(m,y);
    require(r.complete()&&r.jacobian.cols()==0&&std::abs(r.coefficients(0)-c2)<1e-14,
        "Linear-fit-only evaluation");
}
VariableProjectionModel coupled_model(const Vector& theta) {
    constexpr Eigen::Index rows=13,columns=3;
    VariableProjectionModel m;m.design.resize(rows,columns);
    m.design_derivatives.assign(2,Matrix(rows,columns));
    m.offset.resize(rows);m.offset_jacobian.resize(rows,2);
    for(Eigen::Index i=0;i<rows;++i) {
        const double t=.15*static_cast<double>(i+1);
        m.design(i,0)=1.;
        m.design(i,1)=std::exp(-theta(0)*t);
        m.design(i,2)=std::sin(theta(1)*t);
        m.design_derivatives[0](i,0)=0.;
        m.design_derivatives[0](i,1)=-t*m.design(i,1);
        m.design_derivatives[0](i,2)=0.;
        m.design_derivatives[1](i,0)=m.design_derivatives[1](i,1)=0.;
        m.design_derivatives[1](i,2)=t*std::cos(theta(1)*t);
        m.offset(i)=.05*theta(0)*theta(1)*t;
        m.offset_jacobian(i,0)=.05*theta(1)*t;
        m.offset_jacobian(i,1)=.05*theta(0)*t;
    }
    return m;
}
void family() {
    std::mt19937 rng(31);std::uniform_real_distribution<double> random(-1.,1.);
    double worst=0.,max_fd=0.,qrs=0.;
    for(int k=0;k<96;++k) {
        Vector theta=values({.45+.4*std::abs(random(rng)),1.2+.8*std::abs(random(rng))});
        auto m=coupled_model(theta);
        Vector y(m.design.rows());for(Eigen::Index i=0;i<y.size();++i)y(i)=random(rng);
        const auto expected=linear_reference(m,y);
        const auto a=evaluate_variable_projection(m,y);
        VariableProjectionOptions o;o.force_svd=true;
        const auto b=evaluate_variable_projection(m,y,o);
        require(a.complete()&&b.complete()&&a.rank==3&&b.rank==3&&
            (a.coefficients-expected).cwiseAbs().maxCoeff()<2e-12&&
            (b.coefficients-expected).cwiseAbs().maxCoeff()<2e-12&&
            (a.jacobian-b.jacobian).cwiseAbs().maxCoeff()<2e-12,
            "Independent full-rank QR coefficient reference and SVD derivative");
        Matrix fd(y.size(),2);
        for(Eigen::Index j=0;j<theta.size();++j) {
            Vector lo=theta,hi=theta;const double h=1e-5;
            lo(j)-=h;hi(j)+=h;
            fd.col(j)=(residual_reference(coupled_model(hi),y)-residual_reference(coupled_model(lo),y))
                /(hi(j)-lo(j));
        }
        const double error=(a.jacobian-fd).cwiseAbs().maxCoeff();
        require(error<2e-8,"Independent centered finite difference of reduced residual");
        worst=std::max(worst,(a.coefficients-expected).cwiseAbs().maxCoeff());
        max_fd=std::max(max_fd,error);qrs+=a.qr_factorizations;
    }
    std::cout<<"96 independent finite-difference/nonzero residual references: max c error "<<worst
        <<" Jacobian error "<<max_fd<<" QR attempts "<<qrs<<'\n';
}
void extreme_and_rank() {
    auto m=coupled_model(values({.6,1.5}));
    const auto base=m;Vector y(m.design.rows());
    for(Eigen::Index i=0;i<y.size();++i)y(i)=std::sin(.37*i)+.1*i;
    const auto reference=evaluate_variable_projection(base,y);
    require(reference.complete(),"Moderate variable projection reference");
    Vector scales(3);scales<<std::scalbn(1.,900),std::scalbn(1.,-900),std::scalbn(1.,500);
    m.design=m.design*scales.asDiagonal();
    for(auto& d:m.design_derivatives)d=d*scales.asDiagonal();
    const auto r=evaluate_variable_projection(m,y);
    require(r.complete()&&(r.coefficients.cwiseProduct(scales)-reference.coefficients).cwiseAbs().maxCoeff()<1e-12&&
        (r.residual-reference.residual).cwiseAbs().maxCoeff()<1e-12&&
        (r.jacobian-reference.jacobian).cwiseAbs().maxCoeff()<2e-12,
        "Full variable projection invariant under 1800-exponent linear column scales");
    VariableProjectionOptions o;o.force_svd=true;
    const auto s=evaluate_variable_projection(m,y,o);
    require(s.complete()&&(s.jacobian-reference.jacobian).cwiseAbs().maxCoeff()<2e-12,
        "SVD with disparate linear column units");
    m=base;m.design.col(1)=m.design.col(0);
    const auto rank=evaluate_variable_projection(m,y);
    require(!rank.complete()&&rank.rank_available&&rank.rank<3&&rank.jacobian.size()==0,
        "Rank-deficient design cannot claim full variable-projection derivative");
    m=base;m.design.col(1)=m.design.col(0)+1e-10*m.design.col(1);
    o={};o.relative_rank_tolerance=1e-7;
    const auto truncated=evaluate_variable_projection(m,y,o);
    require(!truncated.complete()&&truncated.rank_available&&truncated.rank<3,
        "Explicit numerical rank cutoff guards reduced derivative");

    // Independent rank-changing model. At t!=0 the fitted subspace contains
    // both coordinate axes, so the residual is (0,0,-1). At t=0 its rank
    // falls and the z=1 reduced objective jumps .5 -> 1. For z=0 the cost
    // stays .5 but the minimum-norm coefficient convention changes. In
    // neither case may the evaluator report a full-rank derivative at zero.
    for(double z:{0.,1.}) for(bool svd:{false,true}) {
        VariableProjectionOptions ro;ro.force_svd=svd;ro.relative_rank_tolerance=1e-12;
        y=values({1.,z,1.});
        for(double t:{-std::scalbn(1.,-20),0.,std::scalbn(1.,-20)}) {
            m={};m.design=Matrix::Zero(3,2);m.design.row(0)<<1.,1.;m.design(1,1)=t;
            m.design_derivatives={Matrix::Zero(3,2)};m.design_derivatives[0](1,1)=1.;
            const auto v=evaluate_variable_projection(m,y,ro);
            if(t==0.) {
                require(!v.complete()&&v.rank_available&&v.rank==1&&v.jacobian.size()==0,
                    "Rank-loss center rejected even when profile cost is continuous");
            } else {
                require(v.complete()&&v.rank_available&&v.rank==2&&
                    (v.residual-values({0.,0.,-1.})).cwiseAbs().maxCoeff()<1e-9&&
                    (v.coefficients-values({1.-z/t,z/t})).cwiseAbs().maxCoeff()<1e-3&&
                    std::abs(.5*v.residual.squaredNorm()-.5)<1e-12,
                    "Full-rank neighbors independently known at both sides of rank loss");
            }
        }
    }

    // Exact cancellation of offset/y, plus extreme independent columns.
    m={};m.design=Matrix::Zero(3,2);
    m.design(0,0)=std::scalbn(1.,900);m.design(1,1)=std::scalbn(1.,-900);
    m.offset=Vector::Constant(3,std::scalbn(1.,900));
    m.design_derivatives={Matrix::Zero(3,2)};m.offset_jacobian=Matrix::Zero(3,1);
    m.offset_jacobian(2,0)=1.;
    y=m.offset;
    const auto canceled=evaluate_variable_projection(m,y);
    require(canceled.complete()&&canceled.coefficients.isZero(0.)&&canceled.residual.isZero(0.)&&
        (canceled.jacobian.col(0)-values({0.,0.,1.})).isZero(0.),
        "Exact large offset cancellation and independent scaled columns");

    // Pure column rescaling leaves the fitted subspace unchanged.
    // With theta=2^-900, subtracting two rounded huge projected vectors
    // would otherwise fabricate a very large non-informative derivative.
    Matrix B(4,2);B<<1.,2.,3.,1.,-2.,1.,1.,-1.;
    const double scale=std::scalbn(1.,-900);
    m={};m.design=B*scale;m.design_derivatives={B};y=values({1.,4.,2.,-3.});
    const auto rescaled=evaluate_variable_projection(m,y);
    require(rescaled.complete()&&rescaled.span_preserving_derivatives==1&&
        rescaled.jacobian.isZero(0.)&&rescaled.residual.norm()>0.,
        "Exact column-proportional design derivative is not falsely informative");
    m.design_derivatives[0](0,0)=2.;
    const auto changed=evaluate_variable_projection(m,y);
    require(changed.complete()&&changed.span_preserving_derivatives==0&&!changed.jacobian.isZero(0.),
        "Nonzero represented departure from proportional design not silently discarded");

    // Non-diagonal basis change: [a, a+t*b] spans exactly the same space
    // for every nonzero t. Near dependence amplifies ordinary projected
    // subtraction, but exact dyadic reconstruction proves zero tangent.
    const Vector aa=values({1.,1.,1.,1.}),bb=values({1.,-1.,1.,-1.});
    const double t=std::scalbn(1.,-20);
    m={};m.design.resize(4,2);m.design.col(0)=aa;m.design.col(1)=aa+t*bb;
    m.design_derivatives={Matrix::Zero(4,2)};m.design_derivatives[0].col(1)=bb;
    y=values({2.,3.,4.,-1.});
    const auto mixed=evaluate_variable_projection(m,y);
    require(mixed.complete()&&mixed.span_proof_attempts==1&&mixed.span_preserving_derivatives==1&&
        mixed.jacobian.isZero(0.),"Exact non-diagonal span-preserving derivative");
    m.design_derivatives[0](0,1)+=std::scalbn(1.,-20);
    const auto information=evaluate_variable_projection(m,y);
    require(information.complete()&&information.span_preserving_derivatives==0&&
        !information.jacobian.isZero(0.),"Non-span derivative not clipped by near-zero guard");
    m.design_derivatives[0].setZero();m.offset=Vector::Zero(4);
    m.offset_jacobian.resize(4,1);m.offset_jacobian.col(0)=aa;
    const auto offset_span=evaluate_variable_projection(m,y);
    require(offset_span.complete()&&offset_span.span_preserving_derivatives==1&&offset_span.jacobian.isZero(0.),
        "Exact offset derivative in column space is eliminated");
}

VariableProjectionModel exponential(const Vector& theta) {
    constexpr Eigen::Index n=64;
    VariableProjectionModel m;m.design.resize(n,3);
    m.design_derivatives.assign(2,Matrix::Zero(n,3));
    for(Eigen::Index i=0;i<n;++i) {
        const double t=.09*static_cast<double>(i);
        m.design(i,0)=1.;m.design(i,1)=std::exp(-theta(0)*t);m.design(i,2)=std::exp(-theta(1)*t);
        m.design_derivatives[0](i,1)=-t*m.design(i,1);
        m.design_derivatives[1](i,2)=-t*m.design(i,2);
    }
    return m;
}
void nonlinear_and_budget() {
    const Vector theta=values({.45,1.7}),c=values({.4,1.3,-.8});
    const Vector y=exponential(theta).design*c;
    std::size_t calls=0;
    const auto model=[&](const Vector& x){++calls;return exponential(x);};
    VariableProjectionOptions o;o.nonlinear.gradient_tolerance=1e-11;
    auto r=solve_variable_projection(model,y,values({.35,1.4}),o);
    if(!r.complete())std::cerr<<"varpro nonlinear status "<<static_cast<int>(r.status)
        <<" theta "<<r.nonlinear_parameters.transpose()<<" residual "<<r.residual_norm
        <<" partial "<<r.evaluation.partial_gradient_norm<<" reduced "<<r.evaluation.reduced_gradient_norm
        <<" message "<<r.message<<'\n';
    require(r.complete()&&calls==r.model_evaluations&&
        (r.nonlinear_parameters-theta).cwiseAbs().maxCoeff()<1e-7&&
        (r.evaluation.coefficients-c).cwiseAbs().maxCoeff()<1e-7&&r.residual_norm<1e-9,
        "Independent planted exponential-type separable fit");
    require(r.qr_factorizations+r.svd_factorizations==r.model_evaluations,
        "One design factorization per actual model callback on full-rank fixture");
    std::cout<<"Planted exponential reduced solve: nonlinear error "
        <<(r.nonlinear_parameters-theta).cwiseAbs().maxCoeff()<<" linear error "
        <<(r.evaluation.coefficients-c).cwiseAbs().maxCoeff()<<" residual "<<r.residual_norm
        <<" model calls "<<r.model_evaluations<<" accepted updates "<<r.accepted_updates<<'\n';
    // Certified initial fit at budget one; cache the reduced Jacobian.
    o.maximum_model_evaluations=1;calls=0;
    r=solve_variable_projection(model,y,theta,o);
    require(r.complete()&&calls==1&&r.model_evaluations==1,"Initial certified solution at exact callback budget");
    calls=0;r=solve_variable_projection(model,y,values({.35,1.4}),o);
    require(!r.complete()&&r.status==NumericalStatus::max_iterations&&calls==1&&r.model_evaluations==1&&
        (r.nonlinear_parameters-values({.35,1.4})).isZero(0.)&&r.evaluation.complete(),
        "Exact callback budget stops before new model call and retains accepted point");

    o={};calls=0;
    const auto rank_model=[&](const Vector& x){++calls;auto m=exponential(x);return m;};
    r=solve_variable_projection(rank_model,y,values({.5,.5}),o);
    require(!r.complete()&&r.rank_rejections==1&&r.model_evaluations==1&&r.evaluation.rank_available&&
        r.evaluation.jacobian.size()==0,"Rank-deficient initial point guarded");

    // Domain-invalid trials must consume the actual callback budget, while
    // the accepted analytic point remains available.
    o={};o.maximum_model_evaluations=5;
    std::size_t bad=0;calls=0;
    // Smooth model whose residual drives theta toward a rank-changing
    // boundary. A large numerical rank cutoff invalidates trial points
    // near zero while retaining the last full-rank evaluation.
    const auto boundary=[](const Vector& x) {
        VariableProjectionModel m;m.design=Matrix::Zero(3,2);
        m.design.row(0)<<1.,1.;m.design(1,1)=x(0);
        m.design_derivatives={Matrix::Zero(3,2)};m.design_derivatives[0](1,1)=1.;
        m.offset=values({0.,0.,x(0)});m.offset_jacobian.resize(3,1);m.offset_jacobian<<0.,0.,1.;
        return m;
    };
    VariableProjectionOptions rank_options;rank_options.relative_rank_tolerance=.1;
    rank_options.maximum_model_evaluations=12;
    const auto guarded=solve_variable_projection(boundary,values({1.,1.,0.}),values({.5}),rank_options);
    require(!guarded.complete()&&guarded.rank_rejections>0&&guarded.evaluation.complete()&&
        guarded.model_evaluations<=12,"Smooth numerical rank-boundary trials rejected without losing accepted fit");

    const auto limited=[&](const Vector& x){
        ++calls;if(x(0)!=.35||x(1)!=1.4){++bad;throw std::domain_error("domain");}
        return exponential(x);
    };
    r=solve_variable_projection(limited,y,values({.35,1.4}),o);
    require(!r.complete()&&r.model_evaluations==calls&&calls<=5&&bad>0&&
        r.invalid_evaluations==bad&&r.evaluation.complete(),
        "Domain-invalid reduced trials retained accepted model and budget");
}
void strict_represented_rank_cutoff() {
    // At tol=15/16 the represented rounded cutoff equals the smaller
    // diagonal singular value in all three cases. Exact positive,
    // negative and zero margins are respectively +2^-56, -2^-56, 0.
    const std::array<double,3> largest{0x1.2000000000001p0,0x1.1ffffffffffffp0,0x1.2000000000000p0};
    const std::array<double,3> smallest{0x1.0e00000000001p0,0x1.0dfffffffffffp0,0x1.0e00000000000p0};
    const double t=0x1.ep-1;
    const std::array<double,3> cutoffs{std::nextafter(t,0.),t,std::nextafter(t,1.)};
    for(std::size_t k=0;k<largest.size();++k)for(std::size_t j=0;j<cutoffs.size();++j)
        for(int e:{-900,0,900})for(bool permute:{false,true})for(bool zero:{false,true}) {
            VariableProjectionModel m;m.design=Matrix::Zero(2,2);
            const Eigen::Index big=permute?1:0,small=1-big;
            m.design(0,big)=std::scalbn(largest[k],e);
            m.design(1,small)=-std::scalbn(smallest[k],-e);
            Vector known=values({1.,-1.});if(zero)known.setZero();
            const Vector y=m.design*known;m.design_derivatives={m.design};
            VariableProjectionOptions o;o.force_svd=true;o.relative_rank_tolerance=cutoffs[j];
            const auto v=evaluate_variable_projection(m,y,o);
            const bool retained=j==0||(j==1&&k==0);
            require(v.rank_available&&v.rank==(retained?2:1)&&v.qr_factorizations==0&&v.svd_factorizations==1,
                    "Strict represented cutoff distinguishes positive rounded tie from negative and exact equality");
            if(retained) {
                require(v.complete()&&(v.coefficients-known).isZero(0.)&&v.residual.isZero(0.)&&
                        v.jacobian.rows()==2&&v.jacobian.cols()==1&&v.jacobian.isZero(0.)&&
                        v.span_preserving_derivatives==1,
                        "Recovered full-rank known coefficient and proportional zero tangent");
            } else {
                require(!v.complete()&&v.coefficients.size()==0&&v.jacobian.size()==0,
                        "Negative and exact-zero cutoff margins remain unresolved");
            }
        }
    // Multiple first-excluded singular values equal the same rounded
    // cutoff; their exact represented comparison is identical.
    VariableProjectionModel m;m.design=Matrix::Zero(3,3);
    m.design.diagonal()<<largest[0],smallest[0],smallest[0];
    VariableProjectionOptions o;o.force_svd=true;o.relative_rank_tolerance=t;
    auto v=evaluate_variable_projection(m,Vector::Zero(3),o);
    require(v.complete()&&v.rank==3&&v.coefficients.isZero(0.)&&v.residual.isZero(0.),
            "All positive rounded-cutoff aliases are retained in a tied singular group");
    m.design(2,2)=0.;o.relative_rank_tolerance=0.;
    v=evaluate_variable_projection(m,Vector::Zero(3),o);
    require(!v.complete()&&v.rank_available&&v.rank==2&&v.jacobian.size()==0,
            "An exact zero singular value remains excluded at zero cutoff");
}
void invalid_inputs() {
    auto m=coupled_model(values({.6,1.5}));Vector y=Vector::Ones(m.design.rows());
    invalid([&]{evaluate_variable_projection(m,Vector::Zero(1));});
    auto bad=m;bad.design_derivatives[0].resize(1,1);
    invalid([&]{evaluate_variable_projection(bad,y);});
    bad=m;bad.offset_jacobian.resize(0,0);invalid([&]{evaluate_variable_projection(bad,y);});
    VariableProjectionOptions o;o.relative_rank_tolerance=1.;invalid([&]{evaluate_variable_projection(m,y,o);});
    o={};o.maximum_model_evaluations=0;
    invalid([&]{solve_variable_projection(coupled_model,y,values({.6,1.5}),o);});
    o={};
    invalid([&]{solve_variable_projection([](const Vector&){VariableProjectionModel m;m.design=Matrix::Ones(13,1);return m;},
                                        y,values({.6,1.5}),o);});
}
}
int main() {
    analytical();family();extreme_and_rank();strict_represented_rank_cutoff();nonlinear_and_budget();invalid_inputs();
}
