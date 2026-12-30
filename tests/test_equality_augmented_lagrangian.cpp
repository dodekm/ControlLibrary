#include <control_library/equality_augmented_lagrangian.hpp>

#include <cmath>
#include <cfenv>
#include <limits>
#include <stdexcept>

using namespace control_library;

namespace {
constexpr double inf=std::numeric_limits<double>::infinity();
void require(bool condition,const char* message){if(!condition)throw std::runtime_error(message);}
template<class F> void invalid(F fn){try{fn();}catch(const std::invalid_argument&){return;}throw std::runtime_error("Invalid equality augmented-Lagrangian problem accepted");}
void verify(const EqualityAugmentedLagrangianResult& fit,const EqualityConstrainedProblem& p,
            const EqualityAugmentedLagrangianOptions& o,std::size_t calls) {
    const auto f=p.objective(fit.solution);const auto c=p.equalities(fit.solution);
    require(fit.complete()&&fit.solution.allFinite()&&fit.equalities.allFinite()&&fit.multipliers.allFinite()&&
                fit.objective==f.value&&(fit.equalities.array()==c.value.array()).all()&&
                fit.evaluations==calls&&fit.evaluations<=o.maximum_evaluations&&fit.outer_iterations<=o.maximum_outer_iterations&&
                fit.feasibility_residual<=o.feasibility_tolerance&&fit.stationarity_residual<=o.optimality_tolerance,
            "Result has actual outer values, finite physical multipliers and exact model budget");
    const Vector scale=o.constraint_scales.size()==0?Vector::Ones(c.value.size()):o.constraint_scales;
    for(Eigen::Index i=0;i<scale.size();++i)require(std::abs(c.value(i))/scale(i)<=o.feasibility_tolerance,"Independent scaled feasibility");
    require((f.gradient+c.jacobian.transpose()*fit.multipliers).cwiseAbs().maxCoeff()<=o.optimality_tolerance*1.001,
            "Independent physical Lagrangian stationarity");
}
void linear_nonlinear_equalities() {
    Vector target(2),gstar(2);target<<1.5,-.5;gstar<<-.5,-.5;
    Matrix A=Matrix::Ones(1,2);std::size_t calls=0;
    EqualityConstrainedProblem p;
    p.objective=[&](const Vector& x){++calls;Vector d=x-target;return ObjectiveEvaluation{.5*d.squaredNorm()+gstar.dot(d),d+gstar};};
    p.equalities=[&](const Vector& x){return ValueJacobian{A*(x-target),A};};
    EqualityAugmentedLagrangianOptions o;
    auto fit=solve_equality_augmented_lagrangian(p,Vector::Zero(2),o);
    const auto checked_calls=calls;verify(fit,p,o,checked_calls);
    require((fit.solution-target).norm()<2e-8&&std::abs(fit.multipliers(0)-.5)<2e-8,
            "Analytical equality quadratic solution and physical multiplier sign");

    const double r=std::sqrt(5.);target<<2./r,1./r;Vector desired(2);desired<<2.,1.;gstar=target-desired;
    p.equalities=[](const Vector& x){return ValueJacobian{Vector::Constant(1,x.squaredNorm()-1.),Matrix(2.*x.transpose())};};
    Vector x0(2);x0<<1.,.5;calls=0;
    fit=solve_equality_augmented_lagrangian(p,x0,o);const auto circle_calls=calls;verify(fit,p,o,circle_calls);
    require((fit.solution-target).norm()<2e-8&&std::abs(fit.multipliers(0)-(r-1.)/2.)<2e-8,
            "Closest point on unit circle agrees with independent geometric optimum and multiplier");
}
void scaled_redundant_and_infeasible() {
    Vector target(3),gstar(3);target<<1.5,-.5,2.;gstar<<-.5,-.5,-1.;
    Matrix A=Matrix::Zero(2,3);A(0,0)=A(0,1)=std::scalbn(1.,600);A(1,2)=std::scalbn(1.,-600);
    EqualityConstrainedProblem p;
    p.objective=[&](const Vector& x){Vector d=x-target;return ObjectiveEvaluation{.5*d.squaredNorm()+gstar.dot(d),d+gstar};};
    p.equalities=[&](const Vector& x){return ValueJacobian{A*(x-target),A};};
    EqualityAugmentedLagrangianOptions o;o.constraint_scales=Vector(2);o.constraint_scales<<A(0,0),A(1,2);
    auto fit=solve_equality_augmented_lagrangian(p,Vector::Zero(3),o);verify(fit,p,o,fit.evaluations);
    require((fit.solution-target).norm()<2e-8&&std::abs(fit.multipliers(0)*A(0,0)-.5)<2e-8&&
                std::abs(fit.multipliers(1)*A(1,2)-1.)<2e-8,
            "Disparate equality units preserve physical multiplier transformation and KKT");
    target.resize(2);gstar.resize(2);target<<1.5,-.5;gstar<<-.5,-.5;A.resize(2,2);A<<1.,1.,2.,2.;o={};
    fit=solve_equality_augmented_lagrangian(p,Vector::Zero(2),o);verify(fit,p,o,fit.evaluations);
    require((fit.solution-target).norm()<2e-8&&std::abs(fit.multipliers(0)+2.*fit.multipliers(1)-.5)<2e-8,
            "Redundant equalities solve without needing a nonsingular equality KKT matrix; multipliers may be nonunique");

    EqualityConstrainedProblem impossible;
    impossible.objective=[](const Vector& x){return ObjectiveEvaluation{.5*x.squaredNorm(),x};};
    impossible.equalities=[](const Vector& x){Vector c(2);c<<x(0)-1.,x(0)-2.;return ValueJacobian{std::move(c),Matrix::Ones(2,1)};};
    o={};o.maximum_outer_iterations=10;o.maximum_penalty=1e4;
    auto failed=solve_equality_augmented_lagrangian(impossible,Vector::Zero(1),o);
    require(!failed.complete()&&failed.feasibility_residual>=.5&&failed.outer_iterations<=10&&failed.penalty<=1e4,
            "Inconsistent equalities cannot report success even at stationary penalized solutions");
}
void budgets_domain_and_exact_checks() {
    EqualityConstrainedProblem p;std::size_t calls=0,rejected=0;
    p.objective=[&](const Vector& x){++calls;if(x(0)<=0.){++rejected;throw std::domain_error("positive domain");}Vector d=x;d(0)-=.2;d(1)-=1.;return ObjectiveEvaluation{.5*d.squaredNorm(),d};};
    p.equalities=[](const Vector& x){Matrix J(1,2);J<<0.,1.;return ValueJacobian{Vector::Constant(1,x(1)-1.),J};};
    Vector x0(2);x0<<2.,0.;EqualityAugmentedLagrangianOptions o;o.inner.initial_inverse_hessian_diagonal=Vector::Constant(2,100.);
    auto fit=solve_equality_augmented_lagrangian(p,x0,o);auto prior=calls;verify(fit,p,o,prior);
    require(rejected>0&&std::abs(fit.solution(0)-.2)<1e-8&&std::abs(fit.solution(1)-1.)<1e-8,
            "Invalid inner trial rejected by domain backtracking without losing equality convergence");
    calls=0;o={};o.maximum_evaluations=1;fit=solve_equality_augmented_lagrangian(p,x0,o);
    require(fit.status==NumericalStatus::max_iterations&&fit.evaluations==1&&calls==1&&fit.outer_iterations==0,
            "Exact physical evaluation budget includes the initial point");
    calls=0;o.maximum_evaluations=2;fit=solve_equality_augmented_lagrangian(p,x0,o);
    require(fit.evaluations<=2&&fit.evaluations==calls&&!fit.complete(),"Strict actual model budget across cached inner evaluations");
    o={};o.maximum_outer_iterations=0;calls=0;fit=solve_equality_augmented_lagrangian(p,x0,o);
    require(fit.status==NumericalStatus::max_iterations&&fit.evaluations==1&&calls==1,"Zero outer updates check KKT only");
    x0<<.2,1.;o.maximum_evaluations=1;calls=0;fit=solve_equality_augmented_lagrangian(p,x0,o);
    require(fit.complete()&&fit.evaluations==1&&fit.outer_iterations==0&&calls==1,"A true initial KKT point needs no inner solve");

    // Physical initial KKT is already exact, although normalizing its
    // supplied physical multiplier would overflow (no AL solve is needed).
    EqualityConstrainedProblem initial_range;
    const double huge_multiplier=std::scalbn(1.,700);
    initial_range.objective=[=](const Vector& x){return ObjectiveEvaluation{-huge_multiplier*x(0),Vector::Constant(1,-huge_multiplier)};};
    initial_range.equalities=[](const Vector& x){return ValueJacobian{x,Matrix::Identity(1,1)};};
    o={};o.constraint_scales=Vector::Constant(1,std::scalbn(1.,600));
    o.initial_multipliers=Vector::Constant(1,huge_multiplier);
    fit=solve_equality_augmented_lagrangian(initial_range,Vector::Zero(1),o);
    require(fit.complete()&&fit.evaluations==1&&fit.outer_iterations==0&&fit.multipliers(0)==huge_multiplier,
            "Verified physical initial KKT does not need an unrepresentable normalized multiplier");

    EqualityConstrainedProblem rounded;
    rounded.objective=[](const Vector& x){Vector g(2);g<<0.,1.;return ObjectiveEvaluation{1e20+x(1),g};};
    rounded.equalities=[](const Vector& x){Matrix J(1,2);J<<1.,0.;return ValueJacobian{Vector::Constant(1,x(0)),J};};
    fit=solve_equality_augmented_lagrangian(rounded,Vector::Zero(2));
    require(fit.status==NumericalStatus::tolerance_not_met&&fit.feasibility_residual==0.&&fit.stationarity_residual==1.,
            "Feasible point with rounded-away tangent objective decrease is not false KKT convergence");

    EqualityConstrainedProblem tie;
    tie.objective=[](const Vector& x){return ObjectiveEvaluation{x(0),Vector::Ones(1)};};
    tie.equalities=[](const Vector& x){return ValueJacobian{x,Matrix::Identity(1,1)};};
    o={};o.maximum_outer_iterations=0;o.optimality_tolerance=1.;o.initial_multipliers=Vector::Constant(1,std::scalbn(1.,-60));
    fit=solve_equality_augmented_lagrangian(tie,Vector::Zero(1),o);
    require(!fit.complete()&&fit.status==NumericalStatus::max_iterations&&fit.stationarity_residual==1.,
            "Exact sum just above rounded physical KKT tolerance cannot yield false success");
    tie.objective=[](const Vector& x){return ObjectiveEvaluation{0.,Vector::Zero(x.size())};};
    tie.equalities=[](const Vector&){return ValueJacobian{Vector::Ones(1),Matrix::Zero(1,1)};};
    o={};o.maximum_outer_iterations=0;o.constraint_scales=Vector::Constant(1,3.);o.feasibility_tolerance=1./3.;
    fit=solve_equality_augmented_lagrangian(tie,Vector::Zero(1),o);
    require(!fit.complete()&&fit.feasibility_residual==o.feasibility_tolerance,
            "Rounded scaled equality ratio cannot hide exact threshold violation");

    invalid([&]{solve_equality_augmented_lagrangian({},Vector::Zero(1));});
    invalid([&]{solve_equality_augmented_lagrangian(tie,Vector());});
    o={};o.penalty_growth=1.;invalid([&]{solve_equality_augmented_lagrangian(tie,Vector::Zero(1),o);});
    o={};o.maximum_penalty=.5;invalid([&]{solve_equality_augmented_lagrangian(tie,Vector::Zero(1),o);});
    o={};o.constraint_scales=Vector::Ones(2);invalid([&]{solve_equality_augmented_lagrangian(tie,Vector::Zero(1),o);});
    o={};o.initial_multipliers=Vector::Ones(2);invalid([&]{solve_equality_augmented_lagrangian(tie,Vector::Zero(1),o);});
    o={};o.inner.maximum_evaluations=1;invalid([&]{solve_equality_augmented_lagrangian(tie,Vector::Zero(1),o);});
    tie.equalities=[](const Vector&){return ValueJacobian{Vector::Ones(1),Matrix::Ones(2,2)};};
    invalid([&]{solve_equality_augmented_lagrangian(tie,Vector::Zero(1));});
}
// Zero outer updates or no model calls left means the supplied physical
// initial multiplier is the certificate subject, not a rounded round trip
// through the normalized multiplier used for a later outer update.
void initial_physical_budget_identity() {
    struct Case { const char* name;double multiplier,scale,g,c,optimality,feasibility;bool rescale,certified; };
    const double H=std::numeric_limits<double>::max(),t=std::numeric_limits<double>::denorm_min();
    const double lambda0=0x1.8p0,lambda1=0x1.7ffffffffffffp0,s=0x1.db6db6db6db6ep0;
    const Case cases[]={
        {"roundtrip-stationarity",lambda0,s,-lambda1,0.,0x1p-54,1e-8,true,false},
        {"roundtrip-stationarity-2",0x1.fffffffffffffp-1,0x1.2492492492492p-3,-0x1.ffffffffffffep-1,0.,0x1p-55,1e-8,true,false},
        {"changed-diagnostic",lambda0,s,0.,0.,1e-8,1e-8,true,false},
        {"exact-roundtrip",lambda0,2.,-lambda1,0.,0x1p-54,1e-8,true,false},
        {"initial-certified",lambda0,s,-lambda0,0.,0x1p-54,1e-8,true,true},
        {"normalized-lambda-overflow",H,2.,0.,0.,1e-8,1e-8,false,false},
        {"normalized-lambda-underflow",t,t,1.,0.,1e-8,1e-8,false,false},
        {"certified-extreme",H,2.,-H,0.,1e-8,1e-8,false,true},
        {"infeasible-stationary",lambda0,s,-lambda0,1.,1e-8,1e-8,true,false},
        {"normalized-equality-range",0.,t,1.,H,1e-8,1e-8,false,false},
        {"subnormal-feasibility",0.,t,0.,t,1e-8,.5,false,false},
        {"ordinary-budget",0.,1.,-1.,.5,1e-8,1e-8,false,false}
    };
    struct Restore{int mode{std::fegetround()};~Restore(){std::fesetround(mode);}} restore;
    const auto same_value=[](double a,double b){return a==b&&(a!=0.||std::signbit(a)==std::signbit(b));};
    for(int mode:{FE_TONEAREST,FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}) {
        if(std::fesetround(mode)!=0)continue;
        for(int e:{-500,0,500})for(int sign:{-1,1})for(const auto& item:cases) {
            if(!item.rescale&&e!=0)continue;
            const double lambda=sign*std::scalbn(item.multiplier,e),g=sign*std::scalbn(item.g,e);
            const double c=sign*item.c,tol=std::scalbn(item.optimality,e);
            for(int budget:{0,1,2}) {
                EqualityAugmentedLagrangianOptions o;o.initial_multipliers=Vector::Constant(1,lambda);
                o.constraint_scales=Vector::Constant(1,item.scale);o.optimality_tolerance=tol;o.feasibility_tolerance=item.feasibility;
                o.maximum_outer_iterations=budget==0||budget==2?0:4;
                o.maximum_evaluations=budget==1||budget==2?1:10;
                int ocalls=0,ccalls=0;double actual_g=0.,actual_c=0.,actual_value=0.;
                EqualityConstrainedProblem problem;
                problem.objective=[&](const Vector& x){++ocalls;actual_value=std::fma(.5*x(0),x(0),g*x(0));
                    actual_g=x(0)+g;return ObjectiveEvaluation{actual_value,Vector::Constant(1,actual_g)};};
                problem.equalities=[&](const Vector& x){++ccalls;actual_c=x(0)+c;
                    return ValueJacobian{Vector::Constant(1,actual_c),Matrix::Identity(1,1)};};
                const auto fit=solve_equality_augmented_lagrangian(problem,Vector::Zero(1),o);
                const double scaled=actual_c/item.scale;
                const double norm=std::abs(actual_g+lambda);
                // The exact initial certificate is known in these fixtures;
                // retain the prior explicit range status when scaled c is nonfinite.
                const NumericalStatus expected=!std::isfinite(scaled)?NumericalStatus::numerical_failure:
                    item.certified?NumericalStatus::success:NumericalStatus::max_iterations;
                require(fit.status==expected&&fit.complete()==(expected==NumericalStatus::success),
                        "Initial physical certificate only at exhausted budget");
                require(fit.multipliers.size()==1&&same_value(fit.multipliers(0),lambda)&&fit.stationarity_residual==norm&&
                        fit.solution.size()==1&&same_value(fit.solution(0),0.)&&fit.equalities.size()==1&&
                        same_value(fit.equalities(0),actual_c)&&same_value(fit.objective,actual_value)&&fit.penalty==o.initial_penalty,
                        "Preserve supplied physical multiplier and initial signed diagnostics at exhausted budget");
                require(std::isfinite(scaled)?fit.feasibility_residual==std::abs(scaled):std::isinf(fit.feasibility_residual),
                        "Existing normalized equality diagnostic and range preserved");
                require(fit.outer_iterations==0&&fit.inner_iterations==0&&fit.inner_evaluations==0&&fit.penalty_updates==0&&
                        fit.last_inner_status==NumericalStatus::numerical_failure&&fit.evaluations==1&&ocalls==1&&ccalls==1,
                        "Exhausted initial budgets do no inner or outer work");
            }
        }
    }
    require(std::fesetround(FE_TONEAREST)==0,"Nearest rounding supported");
    // Nonexhausted budgets retain the existing normalized method. A rounded
    // multiplier may be valid KKT at its changed physical value, but not at
    // the original supplied value in the initial-only contract above.
    EqualityConstrainedProblem p;
    p.objective=[=](const Vector& x){return ObjectiveEvaluation{.5*x(0)*x(0)-lambda1*x(0),Vector::Constant(1,x(0)-lambda1)};};
    p.equalities=[](const Vector& x){return ValueJacobian{x,Matrix::Identity(1,1)};};
    EqualityAugmentedLagrangianOptions o;o.initial_multipliers=Vector::Constant(1,lambda0);o.constraint_scales=Vector::Constant(1,s);
    o.optimality_tolerance=0x1p-54;o.maximum_outer_iterations=1;o.maximum_evaluations=8;
    const auto allowed=solve_equality_augmented_lagrangian(p,Vector::Zero(1),o);
    require(allowed.complete()&&allowed.multipliers(0)==lambda1&&allowed.stationarity_residual==0.&&
            allowed.outer_iterations==0&&allowed.inner_evaluations==0&&allowed.evaluations==1,
            "Nonexhausted normalization behavior unchanged");
}
void seeded_analytic_family_and_penalty_pair() {
    for(int k=0;k<64;++k){
        double angle=.037*(k+1);Matrix R(2,2);R<<std::cos(angle),-std::sin(angle),std::sin(angle),std::cos(angle);
        Vector d(2);d<<.5+.1*(k%7),2.+.2*(k%9);Matrix H=R*d.asDiagonal()*R.transpose();H=.5*(H+H.transpose()).eval();
        Vector target(2),x0(2);target<<std::sin(2.*angle),std::cos(3.*angle);x0<<4.*std::cos(angle),-3.*std::sin(angle);
        Matrix A(1,2);A<<std::cos(.4+angle),std::sin(.4+angle);const double expected_lambda=.3+.05*(k%11);Vector gstar=-expected_lambda*A.transpose();
        EqualityConstrainedProblem p;p.objective=[&](const Vector& x){Vector e=x-target,He=H*e;return ObjectiveEvaluation{.5*e.dot(He)+gstar.dot(e),He+gstar};};
        p.equalities=[&](const Vector& x){return ValueJacobian{A*(x-target),A};};
        EqualityAugmentedLagrangianOptions o;auto fit=solve_equality_augmented_lagrangian(p,x0,o);verify(fit,p,o,fit.evaluations);
        require((fit.solution-target).norm()<5e-8&&std::abs(fit.multipliers(0)-expected_lambda)<5e-8,
                "Independent rotated SPD equality KKT analytical family");
    }
    EqualityConstrainedProblem p;p.objective=[](const Vector& x){double d=x(0)-1.;return ObjectiveEvaluation{10.*d*d+20.*d,Vector::Constant(1,20.*d+20.)};};
    p.equalities=[](const Vector& x){return ValueJacobian{Vector::Constant(1,x(0)-1.),Matrix::Identity(1,1)};};
    EqualityAugmentedLagrangianOptions o;o.maximum_outer_iterations=2000;o.maximum_evaluations=20000;
    const auto adaptive=solve_equality_augmented_lagrangian(p,Vector::Zero(1),o);verify(adaptive,p,o,adaptive.evaluations);
    o.maximum_penalty=o.initial_penalty;
    const auto fixed=solve_equality_augmented_lagrangian(p,Vector::Zero(1),o);verify(fixed,p,o,fixed.evaluations);
    require(std::abs(adaptive.solution(0)-1.)<1e-8&&std::abs(fixed.solution(0)-1.)<1e-8&&
                std::abs(adaptive.multipliers(0)+20.)<3e-7&&std::abs(fixed.multipliers(0)+20.)<3e-7&&
                adaptive.evaluations<fixed.evaluations/2,
            "Matched equality quadratic: adaptive penalty needs fewer physical evaluations at same KKT criteria");
}
}
int main(){linear_nonlinear_equalities();scaled_redundant_and_infeasible();budgets_domain_and_exact_checks();initial_physical_budget_identity();seeded_analytic_family_and_penalty_pair();}
