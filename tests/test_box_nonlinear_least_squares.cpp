#include <control_library/box_nonlinear_least_squares.hpp>
#include <control_library/differentiation.hpp>
#include <Eigen/QR>
#include <algorithm>
#include <cfenv>
#include <cmath>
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
bool feasible(const Vector& x,const Vector& l,const Vector& u){return x.allFinite()&&(x.array()>=l.array()).all()&&(x.array()<=u.array()).all();}
struct Fit {Vector x;double cost{inf};};
Fit independent_box_linear(const Matrix& A,const Vector& b,const Vector& l,const Vector& u){
    const Eigen::Index p=A.cols();Fit best;std::vector<int> state(static_cast<std::size_t>(p));
    const auto visit=[&](auto&& self,Eigen::Index j)->void{
        if(j<p){for(int k=0;k<3;++k){state[j]=k;self(self,j+1);}return;}
        Vector x=Vector::Zero(p),rhs=b;std::vector<Eigen::Index> free;
        for(Eigen::Index k=0;k<p;++k){
            if(state[k]==0)free.push_back(k);
            else{x(k)=state[k]==1?l(k):u(k);if(!std::isfinite(x(k)))return;rhs-=A.col(k)*x(k);}
        }
        if(!free.empty()){
            Matrix D(A.rows(),static_cast<Eigen::Index>(free.size()));for(std::size_t k=0;k<free.size();++k)D.col(static_cast<Eigen::Index>(k))=A.col(free[k]);
            const Vector z=D.colPivHouseholderQr().solve(rhs);
            for(std::size_t k=0;k<free.size();++k)x(free[k])=z(static_cast<Eigen::Index>(k));
        }
        if((x.array()<l.array()-1e-10).any()||(x.array()>u.array()+1e-10).any())return;
        x=x.cwiseMax(l).cwiseMin(u);const double cost=.5*(A*x-b).squaredNorm();if(cost<best.cost){best.cost=cost;best.x=x;}
    };
    visit(visit,0);return best;
}
void linear_oracles(){
    std::mt19937_64 gen(0x532ef);std::normal_distribution<double> normal(0.,1.);double worst_x=0.,worst_cost=0.,worst_gradient=0.;
    std::size_t references=0,total_trials=0;
    for(int trial=0;trial<64;++trial){
        const Eigen::Index p=2+trial%3,m=p+3+trial%4;Matrix A(m,p);Vector b(m),l(p),u(p),x0(p);
        for(Eigen::Index i=0;i<A.size();++i)A.data()[i]=normal(gen);
        for(Eigen::Index i=0;i<m;++i)b(i)=3.*normal(gen);
        for(Eigen::Index j=0;j<p;++j){l(j)=-.6-.3*std::abs(normal(gen));u(j)=.4+.3*std::abs(normal(gen));x0(j)=0.;}
        if(trial%5==0)l(0)=-inf;
        if(trial%7==0)u(p-1)=inf;
        if(trial%11==0)l(1)=u(1)=.3;
        x0=x0.cwiseMax(l).cwiseMin(u);std::size_t rc=0,jc=0;
        LeastSquaresProblem problem;
        problem.residual=[&](const Vector& x){check(feasible(x,l,u),"linear residual evaluated outside original box");++rc;return Vector(A*x-b);};
        problem.jacobian=[&](const Vector& x){check(feasible(x,l,u),"linear Jacobian evaluated outside original box");++jc;return A;};
        const auto result=solve_box_nonlinear_least_squares(problem,x0,l,u);
        if(!result.complete())std::cerr<<"linear trial="<<trial<<" status="<<(int)result.status<<" grad="<<result.scaled_gradient<<" trials="<<result.trials<<" "<<result.message<<'\n';
        check(result.complete()&&result.residual_evaluations==rc&&result.jacobian_evaluations==jc&&feasible(result.solution,l,u),"linear constrained solve/status work");
        const auto oracle=independent_box_linear(A,b,l,u);
        const double err=(oracle.x-result.solution).norm();worst_x=std::max(worst_x,err);
        worst_cost=std::max(worst_cost,std::abs(oracle.cost-result.objective.value));
        worst_gradient=std::max(worst_gradient,result.scaled_gradient);
        check(err<1e-6*(1.+oracle.x.norm()),"independent linear active-state coefficients");
        near(result.objective.value,oracle.cost,2e-10,"independent linear active-state objective");
        check(result.scaled_gradient<=1e-8,"actual linear projected gradient");
        total_trials+=result.trials;++references;
    }
    std::cout<<"independent linear active-state refs="<<references<<" max_x_norm_error="<<worst_x<<" max_objective_error="<<worst_cost
        <<" max_scaled_gradient="<<worst_gradient<<" actual_trials="<<total_trials<<'\n';
}
void nonlinear(){
    Vector l(2),u(2),x(2);l<<-2.,-1.;u<<.8,2.;x<<-1.2,1.;
    LeastSquaresProblem rosen;
    rosen.residual=[&](const Vector& z){check(feasible(z,l,u),"Rosenbrock residual outside box");Vector r(2);r<<10.*(z(1)-z(0)*z(0)),1.-z(0);return r;};
    rosen.jacobian=[&](const Vector& z){check(feasible(z,l,u),"Rosenbrock Jacobian outside box");Matrix J(2,2);J<<-20.*z(0),10.,-1.,0.;return J;};
    auto r=solve_box_nonlinear_least_squares(rosen,x,l,u);
    if(!r.complete())std::cerr<<"Rosen status="<<(int)r.status<<" trials="<<r.trials<<" grad="<<r.scaled_gradient<<" "<<r.message<<'\n';
    check(r.complete()&&r.solution(0)==.8,"constrained Rosenbrock active optimum");
    near(r.solution(1),.64,1e-9,"constrained Rosenbrock y");near(r.objective.value,.02,1e-10,"constrained Rosenbrock objective");
    // Unique zero residual inside physical bounds for a planted nonlinear model.
    constexpr Eigen::Index m=24;Vector truth(2);truth<<1.8,-.7;l<<.1,-3.;u<<3.,-.05;x<<.2,-2.5;
    LeastSquaresProblem exp;
    exp.residual=[&](const Vector& z){check(feasible(z,l,u),"exponential residual outside box");Vector a(m);for(Eigen::Index i=0;i<m;++i){
        const double t=.1*i;a(i)=z(0)*std::exp(z(1)*t)-truth(0)*std::exp(truth(1)*t);}return a;};
    exp.jacobian=[&](const Vector& z){check(feasible(z,l,u),"exponential Jacobian outside box");Matrix J(m,2);for(Eigen::Index i=0;i<m;++i){
        const double t=.1*i,s=std::exp(z(1)*t);J(i,0)=s;J(i,1)=z(0)*t*s;}return J;};
    r=solve_box_nonlinear_least_squares(exp,x,l,u);
    check(r.complete()&&(r.solution-truth).norm()<1e-7&&r.objective.value<1e-14,"planted constrained nonlinear estimate");
    // Analytic first-order stationarity is not a second-order guarantee.
    Vector one(1),lo(1),hi(1);one<<0.;lo<<0.;hi<<1.5;
    LeastSquaresProblem square{[](const Vector& z){return Vector::Constant(1,z(0)*z(0)-4.);},
        [](const Vector& z){return Matrix::Constant(1,1,2.*z(0));}};
    r=solve_box_nonlinear_least_squares(square,one,lo,hi);
    check(r.complete()&&r.solution(0)==0.&&r.objective.value==8.&&r.accepted_steps==0,"stationary maximum not falsely asserted minimum");
    one<<.2;r=solve_box_nonlinear_least_squares(square,one,lo,hi);
    check(r.complete()&&r.solution(0)==1.5,"nonlinear upper-bound optimum");near(r.objective.value,.5*1.75*1.75,1e-14,"nonlinear upper objective");
}
void transformed_nonlinear_oracle(){
    // exp(x) is a bijection from each physical box to a positive linear
    // box; hence the original nonlinear fit has an independently solvable
    // convex least-squares reference in these transformed coordinates.
    Matrix A(6,3);A<<1.,.2,-.4,-.3,1.,.5,.7,-.2,1.,1.,-.7,.2,.3,.8,-.4,-.6,.4,.9;
    Vector target(3),l(3),u(3),x(3);target<<3.5,.3,1.5;l<<-2.,-1.,-2.;u<<.5,1.,.8;x<<-1.8,-.8,-1.7;
    const Vector b=A*target;
    const auto oracle=independent_box_linear(A,b,l.array().exp().matrix(),u.array().exp().matrix());
    const Vector reference=oracle.x.array().log().matrix();
    LeastSquaresProblem problem;
    problem.residual=[&](const Vector& z){check(feasible(z,l,u),"transformed problem residual outside box");return Vector(A*z.array().exp().matrix()-b);};
    problem.jacobian=[&](const Vector& z){check(feasible(z,l,u),"transformed problem Jacobian outside box");return Matrix(A*z.array().exp().matrix().asDiagonal());};
    BoxNonlinearLeastSquaresOptions o;o.initial_damping=1e-10;
    auto warm=solve_box_nonlinear_least_squares(problem,x,l,u,o);o.warm_start_inner=false;
    auto cold=solve_box_nonlinear_least_squares(problem,x,l,u,o);
    check(warm.complete()&&cold.complete(),"transformed nonlinear warm/cold");
    check((warm.solution-reference).norm()<1e-7&&(cold.solution-reference).norm()<1e-7,"independent transformed convex oracle coefficients");
    near(warm.objective.value,oracle.cost,1e-10,"independent transformed convex objective");
    near(cold.objective.value,oracle.cost,1e-10,"independent transformed cold objective");
    check(warm.scaled_gradient<=o.scaled_gradient_tolerance&&cold.scaled_gradient<=o.scaled_gradient_tolerance,"transformed original KKT");
}
void domain_and_budgets(){
    Vector x(1),l(1),u(1);x<<.1;l<<0.;u<<2.;
    for(bool typed:{false,true}){
        std::size_t rc=0,jc=0,bad=0;
        LeastSquaresProblem f;
        f.residual=[&](const Vector& z){check(feasible(z,l,u),"domain residual outside box");++rc;
            if(z(0)>=.9){++bad;if(typed)throw NonfiniteEvaluation("outside residual domain");return Vector::Constant(1,inf);}
            return Vector::Constant(1,z(0)*z(0)-.36);};
        f.jacobian=[&](const Vector& z){check(feasible(z,l,u)&&z(0)<.9,"Jacobian evaluated at rejected/domain point");++jc;return Matrix::Constant(1,1,2.*z(0));};
        const auto r=solve_box_nonlinear_least_squares(f,x,l,u);
        check(r.complete()&&std::abs(r.solution(0)-.6)<1e-7&&bad>0&&r.nonfinite_trials==bad,"nonfinite trial recover");
        check(r.residual_evaluations==rc&&r.jacobian_evaluations==jc&&r.reused_linearization_trials>0&&jc<rc,"cached Jacobian and actual callback counters");
    }
    LeastSquaresProblem line{[](const Vector& z){return Vector::Constant(1,z(0)-1.);},
        [](const Vector&){return Matrix::Ones(1,1);}};
    BoxNonlinearLeastSquaresOptions o;o.maximum_residual_evaluations=0;
    auto r=solve_box_nonlinear_least_squares(line,x,l,u,o);check(r.status==NumericalStatus::max_iterations&&r.residual_evaluations==0&&r.solution==x,"zero residual cap");
    o={};o.maximum_jacobian_evaluations=0;r=solve_box_nonlinear_least_squares(line,x,l,u,o);
    check(r.status==NumericalStatus::max_iterations&&r.residual_evaluations==1&&r.jacobian_evaluations==0,"zero Jacobian cap");
    o={};o.maximum_trials=0;r=solve_box_nonlinear_least_squares(line,x,l,u,o);
    check(r.status==NumericalStatus::max_iterations&&r.trials==0&&r.jacobian_evaluations==1,"verify initial point at zero trial cap");
    o={};o.maximum_residual_evaluations=1;r=solve_box_nonlinear_least_squares(line,x,l,u,o);
    check(r.status==NumericalStatus::max_iterations&&r.residual_evaluations==1&&r.trials==0,"actual residual cap");
    o={};o.maximum_jacobian_evaluations=1;r=solve_box_nonlinear_least_squares(line,x,l,u,o);
    check(r.status==NumericalStatus::max_iterations&&r.accepted_steps==1&&r.solution(0)!=x(0)&&r.scaled_gradient==inf,"accepted point cannot expose stale gradient after budget");
    o={};o.maximum_total_passive_solves=0;r=solve_box_nonlinear_least_squares(line,x,l,u,o);
    check(r.complete()&&r.passive_solves==0&&r.inner_solves==0&&r.coordinate_fallbacks>0,"coordinate fallback honors inner work cap");
    o.coordinate_fallback=false;r=solve_box_nonlinear_least_squares(line,x,l,u,o);
    check(r.status==NumericalStatus::max_iterations&&r.trials==0&&r.inner_solves==0&&r.solution==x,"disabled fallback exposes actual inner cap");
    // A fixed physical point requires its residual but no derivative.
    x<<.3;l=u=x;std::size_t derivative_calls=0;
    line.jacobian=[&](const Vector&){++derivative_calls;return Matrix::Ones(1,1);};
    r=solve_box_nonlinear_least_squares(line,x,l,u);
    check(r.complete()&&r.solution==x&&derivative_calls==0&&r.jacobian_evaluations==0,"all fixed box");
    bool threw=false;try{line.jacobian={};(void)solve_box_nonlinear_least_squares(line,x,l,u);}catch(const std::invalid_argument&){threw=true;}check(threw,"analytic Jacobian required");
    l<<0.;u<<2.;x<<.3;line.jacobian=[](const Vector&){return Matrix::Constant(1,1,inf);};
    r=solve_box_nonlinear_least_squares(line,x,l,u);check(r.status==NumericalStatus::numerical_failure&&r.solution==x&&r.jacobian_evaluations==1,"nonfinite accepted Jacobian incomplete");
    line.jacobian=[](const Vector&){return Matrix::Zero(2,1);};threw=false;
    try{(void)solve_box_nonlinear_least_squares(line,x,l,u);}catch(const std::invalid_argument&){threw=true;}check(threw,"malformed Jacobian propagates");
    line.jacobian=[](const Vector&){return Matrix::Ones(1,1);};o={};o.maximum_workspace_entries=1;threw=false;
    try{(void)solve_box_nonlinear_least_squares(line,x,l,u,o);}catch(const std::length_error&){threw=true;}check(threw,"augmented workspace cap");
}
void extremes(){
    const double H=0x1p800;Vector x(1),l(1),u(1);x<<0.;l<<-2.;u<<2.;
    LeastSquaresProblem constant{[&](const Vector& z){Vector r(2);r<<H,z(0)-1.;return r;},
        [](const Vector&){Matrix J(2,1);J<<0.,1.;return J;}};
    auto r=solve_box_nonlinear_least_squares(constant,x,l,u);
    check(r.complete()&&r.accepted_steps>0&&r.objective.value==inf&&r.objective.fraction>0.,"huge constant original objective");
    near(r.solution(0),1.,1e-8,"exact small objective change under huge constant");
    LeastSquaresProblem opposing{[&](const Vector& z){Vector r(3);r<<H+z(0),-H+z(0),z(0)-1.;return r;},
        [](const Vector&){return Matrix::Ones(3,1);}};
    r=solve_box_nonlinear_least_squares(opposing,x,l,u);
    if(!r.complete())std::cerr<<"opposing status="<<(int)r.status<<" x="<<r.solution(0)<<" grad="<<r.scaled_gradient<<" "<<r.message<<'\n';
    check(r.complete()&&r.coordinate_fallbacks>0,"opposing raw columns require coordinate fallback");
    near(r.solution(0),1.,3e-8,"opposing raw gradient hidden unit");
    Vector zx=Vector::Zero(2),zl=Vector::Zero(2),zu(2);zu<<2.5*0x1p900,2.*0x1p-900;
    BoxNonlinearLeastSquaresOptions o;o.parameter_scales.resize(2);o.parameter_scales<<0x1p900,0x1p-900;
    LeastSquaresProblem scaled;
    scaled.residual=[&](const Vector& z){check(feasible(z,zl,zu),"scaled residual outside box");Vector r(2);r<<z(0)*0x1p-900-2.,z(1)*0x1p900-3.;return r;};
    scaled.jacobian=[](const Vector&){Matrix J=Matrix::Zero(2,2);J.diagonal()<<0x1p-900,0x1p900;return J;};
    r=solve_box_nonlinear_least_squares(scaled,zx,zl,zu,o);
    check(r.complete()&&r.solution(1)==zu(1),"extreme parameter units bounded solution");
    relative(r.solution(0),0x1p901,1e-8,"huge physical coefficient");relative(r.solution(1),2.*0x1p-900,0.,"tiny physical active coefficient");
    // Local optimum not representable: rounding the proposed unit step at H
    // must not be interpreted as convergence.
    x<<H;l<<-inf;u<<inf;
    LeastSquaresProblem unrepresentable{[&](const Vector& z){return Vector::Constant(1,(z(0)-H)-1.);},
        [](const Vector&){return Matrix::Ones(1,1);}};
    r=solve_box_nonlinear_least_squares(unrepresentable,x,l,u);
    check(!r.complete()&&r.solution==x&&r.scaled_gradient==1.&&r.objective.value==.5&&r.accepted_steps==0,"lost physical unit step not convergence");
}
void exact_one_row_projected_kkt(){
    const double j=0x1.08p+0;const Vector x=Vector::Zero(1);
    BoxNonlinearLeastSquaresOptions o;o.maximum_trials=0;
    for(double a:{0x1.f3fffffffffffp+0,0x1.f400000000001p+0})for(double sign:{1.,-1.}){
        const double r0=sign*a;
        LeastSquaresProblem problem{[&](const Vector& z){return Vector::Constant(1,std::fma(j,z(0),r0));},
            [&](const Vector&){return Matrix::Constant(1,1,j);}};
        o.scaled_gradient_tolerance=std::nextafter(a,0.);
        auto fit=solve_box_nonlinear_least_squares(problem,x,{},{},o);
        check(fit.status==NumericalStatus::max_iterations&&fit.scaled_gradient==a&&fit.relative_gradient==1.&&
            fit.solution==x&&fit.residual_evaluations==1&&fit.jacobian_evaluations==1&&fit.trials==0,
            "Exact one-row projected KKT strictly exceeds tolerance by one ULP");
        const Vector empty;const Vector l=sign>0.?x:empty,u=sign>0.?empty:x;
        fit=solve_box_nonlinear_least_squares(problem,x,l,u,o);
        check(fit.complete()&&fit.scaled_gradient==0.&&fit.relative_gradient==0.,"Nonviolating active bound excludes one-row score");
        fit=solve_box_nonlinear_least_squares(problem,x,u,l,o);
        check(fit.status==NumericalStatus::max_iterations&&fit.scaled_gradient==a,"Violating active bound retains exact one-row score");
        o.scaled_gradient_tolerance=a;fit=solve_box_nonlinear_least_squares(problem,x,{},{},o);
        check(fit.complete()&&fit.scaled_gradient==a&&fit.trials==0,"Exact one-row equality meets tolerance even if rounded quotient was larger");
    }
    const double tiny=std::numeric_limits<double>::denorm_min(),huge=std::numeric_limits<double>::max();
    for(double a:{tiny,0x1p-900,0x1p900,huge}){
        LeastSquaresProblem problem{[](const Vector&){return Vector::Constant(1,1.5);},
            [&](const Vector&){return Matrix::Constant(1,1,a);}};
        o.scaled_gradient_tolerance=std::nextafter(1.5,0.);
        const auto fit=solve_box_nonlinear_least_squares(problem,x,{},{},o);
        check(fit.status==NumericalStatus::max_iterations&&fit.scaled_gradient==1.5&&fit.relative_gradient==1.,
            "One-row normalized KKT magnitude independent of extreme nonzero Jacobian units");
    }
    LeastSquaresProblem zero{[](const Vector&){return Vector::Constant(1,1.5);},[](const Vector&){return Matrix::Zero(1,1);}};
    auto fit=solve_box_nonlinear_least_squares(zero,x,{},{},o);
    check(fit.complete()&&fit.scaled_gradient==0.&&fit.relative_gradient==0.,"Zero Jacobian one-row score remains zero");
    const Vector start=Vector::Zero(3);Vector lo(3),hi(3);lo<<0.,-inf,0.;hi<<inf,0.,0.;
    LeastSquaresProblem tied{[](const Vector&){return Vector::Constant(1,2.);},[](const Vector&){Matrix A(1,3);A<<1.,-3.,5.;return A;}};
    fit=solve_box_nonlinear_least_squares(tied,start,lo,hi,o);
    check(fit.complete()&&fit.scaled_gradient==0.,"All one-row signed active/fixed coordinates nonviolating");
    lo<<-inf,0.,0.;hi<<0.,inf,0.;fit=solve_box_nonlinear_least_squares(tied,start,lo,hi,o);
    check(fit.status==NumericalStatus::max_iterations&&fit.scaled_gradient==2.&&fit.relative_gradient==1.,"Multiple violating one-row columns share exact normalized score");
}


void exact_structural_singleton_projected_kkt(){
    struct Restore{int mode{std::fegetround()};~Restore(){std::fesetround(mode);}} restore;
    const double j0=0x1.08p0,ra=0x1.f3fffffffffffp0,rb=0x1.f400000000001p0;
    const auto run=[&](const Matrix& J,const Vector& residual,const Vector& lo,const Vector& hi,
                      double tol,double expected){
        const Vector start=Vector::Zero(J.cols());int rc=0,jc=0;
        LeastSquaresProblem problem{[&](const Vector& x){check(x==start,"Singleton zero-work callback point");++rc;return residual;},
            [&](const Vector& x){check(x==start,"Singleton zero-work Jacobian point");++jc;return J;}};
        BoxNonlinearLeastSquaresOptions o;o.maximum_trials=0;o.scaled_gradient_tolerance=tol;
        const auto fit=solve_box_nonlinear_least_squares(problem,start,lo,hi,o);
        check(fit.complete()==(expected<=tol)&&fit.status==(expected<=tol?NumericalStatus::success:NumericalStatus::max_iterations),
              "Structural singleton exact projected KKT inclusive threshold");
        check(fit.scaled_gradient==expected&&fit.solution==start&&fit.residual==residual&&fit.trials==0&&fit.accepted_steps==0&&
              fit.residual_evaluations==1&&rc==1&&fit.jacobian_evaluations==static_cast<std::size_t>(jc)&&
              jc==int((lo.array()!=hi.array()).any()&&(residual.array()!=0.).any())&&fit.inner_solves==0&&fit.passive_solves==0&&
              fit.coordinate_fallbacks==0,"Structural singleton score and zero-trial work");
    };
    std::size_t cases=0;
    for(int mode:{FE_TONEAREST,FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}){
        if(std::fesetround(mode)!=0)continue;
        for(double a:{ra,rb})for(int sign:{-1,1})for(int e:{-900,0,900})for(int k:{0,1,2}){
            const int m=k==0?1:k==1?2:5,row=k==2?4:0;Matrix J=Matrix::Zero(m,1);
            Vector r=Vector::Constant(m,std::scalbn(.5,e));J(row,0)=std::scalbn(j0,e);r(row)=sign*std::scalbn(a,e);
            const double expected=std::abs(r(row));
            for(double tol:{std::nextafter(expected,0.),expected,std::nextafter(expected,inf)}){
                run(J,r,Vector::Constant(1,-inf),Vector::Constant(1,inf),tol,expected);++cases;
            }
        }
        for(double a:{ra,rb})for(int sign:{-1,1})for(int bound:{0,1,2}){
            Matrix J(2,1);J<<j0,0.;Vector r(2);r<<sign*a,7.;
            const Vector lo=Vector::Constant(1,bound!=1?0.:-inf),hi=Vector::Constant(1,bound!=0?0.:inf);
            const double expected=(bound==0&&sign<0)||(bound==1&&sign>0)?a:0.;
            for(double tol:{std::nextafter(a,0.),a,std::nextafter(a,inf)}){run(J,r,lo,hi,tol,expected);++cases;}
        }
        for(double j:{std::numeric_limits<double>::denorm_min(),0x1p-900,0x1p900,std::numeric_limits<double>::max()})for(int sign:{-1,1}){
            Matrix J(3,1);J<<0.,sign*j,0.;Vector r(3);r<<1.,1.5,-2.;
            for(double tol:{std::nextafter(1.5,0.),1.5}){run(J,r,Vector::Constant(1,-inf),Vector::Constant(1,inf),tol,1.5);++cases;}
        }
        // Subnormal and maximal residual itself: exact score is independent of J.
        for(double a:{std::numeric_limits<double>::denorm_min(),std::numeric_limits<double>::max()})for(int sign:{-1,1}){
            Matrix J(3,1);J<<0.,j0,0.;Vector r(3);r<<1.,sign*a,-2.;
            for(double tol:{std::nextafter(a,0.),a}){run(J,r,Vector::Constant(1,-inf),Vector::Constant(1,inf),tol,a);++cases;}
        }
        for(double a:{ra,rb})for(int sign:{-1,1})for(bool permute:{false,true}){
            Matrix J(2,2);J<<j0,1.,0.,1.;if(permute)J.col(0).swap(J.col(1));Vector r(2);r<<sign*a,0.;
            for(double tol:{std::nextafter(a,0.),a}){run(J,r,Vector::Constant(2,-inf),Vector::Constant(2,inf),tol,a);++cases;}
            r<<sign*a,7.;Vector lo=Vector::Constant(2,-inf),hi=Vector::Constant(2,inf);
            lo(permute?0:1)=hi(permute?0:1)=0.;run(J,r,lo,hi,a,a);++cases;
        }
        // Exact dense contribution 25/5=5 dominates a singleton contribution
        // of 3, in either column order; a zero residual row still contributes
        // its nonzero Jacobian entry to the dense norm (15/5=3, not 5).
        for(bool permute:{false,true}){
            Matrix J(2,2);J<<2.,3.,0.,4.;if(permute)J.col(0).swap(J.col(1));Vector r(2);r<<3.,4.;
            for(double tol:{std::nextafter(5.,0.),5.}){
                run(J,r,Vector::Constant(2,-inf),Vector::Constant(2,inf),tol,5.);++cases;
            }
        }
        {Matrix J(2,1);J<<3.,4.;Vector r(2);r<<5.,0.;
            run(J,r,Vector::Constant(1,-inf),Vector::Constant(1,inf),3.,3.);++cases;}
        for(int sign:{-1,1}){
            Matrix J=Matrix::Zero(3,2);J(0,0)=j0;J(1,1)=-j0;Vector r(3);r<<sign*ra,sign*rb,3.;
            for(double tol:{std::nextafter(rb,0.),rb,std::nextafter(rb,inf)}){
                run(J,r,Vector::Constant(2,-inf),Vector::Constant(2,inf),tol,rb);++cases;
            }
            J.setZero();r<<sign*ra,1.,3.;run(J,r,Vector::Constant(2,-inf),Vector::Constant(2,inf),0.,0.);++cases;
            // Deliberately unequal raw rounded scores for two truly tied columns.
            // Preserve the existing raw coordinate proposal, not the corrected maximum.
            J(0,0)=j0;J(0,1)=1.;const Vector start=Vector::Zero(2);std::vector<Vector> points;
            LeastSquaresProblem p{[&](const Vector& x){points.push_back(x);return Vector(r+J*x);},[&](const Vector&){return J;}};
            BoxNonlinearLeastSquaresOptions o;o.maximum_trials=1;o.maximum_total_passive_solves=0;
            o.maximum_inner_passive_solves=0;o.maximum_residual_evaluations=2;
            const auto fit=solve_box_nonlinear_least_squares(p,start,{},{},o);
            // Compare against the original one-row shortcut on the same
            // informative row, rather than assuming a platform-specific
            // directed-rounding implementation chooses a particular tie.
            const Matrix J1=J.topRows(1);const Vector r1=r.head(1);std::vector<Vector> reference_points;
            LeastSquaresProblem reference{[&](const Vector& x){reference_points.push_back(x);return Vector(r1+J1*x);},[&](const Vector&){return J1;}};
            const auto row_fit=solve_box_nonlinear_least_squares(reference,start,{},{},o);
            check(points.size()==2&&reference_points.size()==2&&fit.trials==1&&fit.accepted_steps==1&&fit.coordinate_fallbacks==1&&
                fit.inner_solves==0&&fit.passive_solves==0&&row_fit.coordinate_fallbacks==1&&points[1]==reference_points[1]&&
                (points[1].array()!=0.).count()==1,"Structural singleton correction preserves existing raw coordinate order");cases+=2;
        }
    }
    std::cout<<"Exact structural singleton projected KKT cases="<<cases<<'\n';
}

}
int main(){try{linear_oracles();nonlinear();transformed_nonlinear_oracle();domain_and_budgets();extremes();exact_one_row_projected_kkt();exact_structural_singleton_projected_kkt();std::cout<<"Box nonlinear least squares tests passed\n";return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
