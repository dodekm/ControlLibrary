#include <control_library/profile_least_squares.hpp>
#include <control_library/differentiation.hpp>
#include <Eigen/QR>

#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

using namespace control_library;
namespace {
Vector v(std::initializer_list<double> list) {
    Vector x(static_cast<Eigen::Index>(list.size()));Eigen::Index i=0;
    for(double a:list)x(i++)=a;
    return x;
}
void require(bool b,const char* why){if(!b)throw std::runtime_error(why);}
template<class F> void invalid(F fn){try{fn();}catch(const std::invalid_argument&){return;}throw std::runtime_error("Expected invalid input");}
void counts(const LeastSquaresProfileResult& p,std::size_t residual,std::size_t jacobian) {
    require(p.residual_evaluations==residual&&p.jacobian_evaluations==jacobian,"Actual callback counters");
    std::size_t r=1,j=0;
    for(const auto& x:p.points){r+=x.residual_evaluations;j+=x.jacobian_evaluations;}
    require(r==residual&&j==jacobian,"Reference and per-grid callback accounting");
}
void curved() {
    const auto f=[](double t,double u){return v({u*u*u-(2.+t),t*t-1.,.2*t-.1});};
    LeastSquaresProfileOptions options;options.nuisance.gradient_tolerance=1e-10;
    std::size_t warm_work=0,cold_work=0;
    for(bool reverse:{false,true})for(bool warm:{true,false}) {
        std::size_t r=0,j=0;
        const Eigen::Index fixed=reverse?1:0,nuisance=1-fixed;
        LeastSquaresProblem problem;
        problem.residual=[&](const Vector& x){++r;return f(x(fixed),x(nuisance));};
        problem.jacobian=[&](const Vector& x){++j;Matrix J=Matrix::Zero(3,2);
            J.col(fixed)<<-1.,2.*x(fixed),.2;J(0,nuisance)=3.*x(nuisance)*x(nuisance);return J;};
        Vector reference(2);reference(fixed)=.1;reference(nuisance)=std::cbrt(2.1);
        const Vector grid=Vector::LinSpaced(31,-.9,1.1);
        options.warm_start=warm;
        const auto out=profile_nonlinear_least_squares(problem,reference,fixed,grid,{},options);
        if(!out.complete())for(const auto& p:out.points)if(!p.complete())
            std::cerr<<"Curved incomplete t="<<p.fixed_value<<" status "<<static_cast<int>(p.status)
                <<" gradient "<<p.nuisance_gradient_norm<<" RSS "<<p.sum_squares.value<<'\n';
        require(out.complete()&&out.completed_points==31,"Curved local profile complete");counts(out,r,j);
        double max_error=0.;const double baseline=std::pow(.1*.1-1.,2)+std::pow(.2*.1-.1,2);
        for(Eigen::Index i=0;i<grid.size();++i) {
            const auto& p=out.points[static_cast<std::size_t>(i)];const double t=grid(i);
            const double expected=std::pow(t*t-1.,2)+std::pow(.2*t-.1,2);
            max_error=std::max(max_error,std::abs(p.parameters(nuisance)-std::cbrt(2.+t)));
            require(p.complete()&&p.search_complete&&p.stationary&&p.fixed_value==t&&p.parameters(fixed)==t&&
                std::abs(p.parameters(nuisance)-std::cbrt(2.+t))<1e-9&&
                std::abs(p.sum_squares.value-expected)<1e-12&&
                std::abs(p.delta_sum_squares.value-(expected-baseline))<1e-12,
                "Independent asymmetric curved profile objective and nuisance root");
        }
        if(warm)warm_work+=r+j;else cold_work+=r+j;
        std::cout<<"Curved profile fixed "<<fixed<<" warm "<<warm<<" max nuisance error "<<max_error
                 <<" callbacks "<<r+j<<'\n';
    }
    std::cout<<"Curved paired total callback counts warm/cold "<<warm_work<<'/'<<cold_work<<'\n';
}
void linear_family() {
    std::mt19937_64 gen(7321298);std::uniform_real_distribution<double> random(-1.,1.);
    double max_x=0.,max_cost=0.,max_gradient_error=0.;std::size_t stationary=0,unresolved=0;
    for(int k=0;k<96;++k) {
        Matrix A(7,4);Vector y(7),reference(4);
        for(Eigen::Index i=0;i<A.rows();++i){y(i)=random(gen);for(Eigen::Index j=0;j<A.cols();++j)A(i,j)=random(gen)+(i==j?2.:0.);}
        for(Eigen::Index i=0;i<4;++i)reference(i)=random(gen);
        const Eigen::Index fixed=k%4;
        Matrix B(A.rows(),3);B.leftCols(fixed)=A.leftCols(fixed);B.rightCols(3-fixed)=A.rightCols(3-fixed);
        const auto Q=B.colPivHouseholderQr();
        LeastSquaresProblem p;p.residual=[&](const Vector& x){return Vector(A*x-y);};
        p.jacobian=[&](const Vector&){return A;};
        const auto grid=v({-1.,-.2,.3,1.4});
        LeastSquaresProfileOptions o;o.warm_start=(k%2)!=0;o.nuisance.gradient_tolerance=1e-9;
        const auto out=profile_nonlinear_least_squares(p,reference,fixed,grid,{},o);
        for(Eigen::Index i=0;i<grid.size();++i) {
            const Vector rhs=y-A.col(fixed)*grid(i);const Vector q=Q.solve(rhs);
            Vector x(4);x.head(fixed)=q.head(fixed);x(fixed)=grid(i);x.tail(3-fixed)=q.tail(3-fixed);
            const double rss=(A*x-y).squaredNorm();const double delta=rss-(A*reference-y).squaredNorm();
            const auto& a=out.points[static_cast<std::size_t>(i)];
            max_x=std::max(max_x,(a.parameters-x).cwiseAbs().maxCoeff());
            max_cost=std::max(max_cost,std::abs(a.delta_sum_squares.value-delta));
            const Vector actual=A*a.parameters-y;double gradient=0.;
            for(Eigen::Index c=0;c<B.cols();++c) {
                long double dot=0.;for(Eigen::Index row=0;row<B.rows();++row)dot+=static_cast<long double>(B(row,c))*actual(row);
                gradient=std::max(gradient,static_cast<double>(std::abs(dot)));
            }
            max_gradient_error=std::max(max_gradient_error,std::abs(gradient-a.nuisance_gradient_norm));
            if(a.stationary)++stationary;else ++unresolved;
            // Rounded nonlinear callbacks at a nonzero residual can stall
            // even for a linear model. Do not waive the strict user gradient
            // criterion or hide the best observed lower RSS. Independently
            // compare the actual coefficient, objective and gradient instead.
            require(a.has_evaluation&&a.parameters(fixed)==grid(i)&&(a.parameters-x).cwiseAbs().maxCoeff()<1e-7&&
                std::abs(a.sum_squares.value-rss)<1e-11&&std::abs(a.delta_sum_squares.value-delta)<1e-11&&
                std::abs(gradient-a.nuisance_gradient_norm)<1e-13&&
                (gradient>o.nuisance.gradient_tolerance+1e-13?!a.stationary:
                 gradient<o.nuisance.gradient_tolerance-1e-13?a.stationary:true)&&a.complete()==a.stationary,
                "Independent conditional QR profile for linear model, including honest rounding-limited status");
        }
    }
    std::cout<<"384 independent conditional QR profiles: max parameter error "<<max_x<<" delta RSS error "<<max_cost<<" gradient error "<<max_gradient_error<<" stationary/unresolved "<<stationary<<'/'<<unresolved<<'\n';
}
void flat_and_multistart() {
    LeastSquaresProblem p;
    p.residual=[](const Vector& x){const double r=x(0)*x(1)-2.;return v({r,.3*r,1.});};
    p.jacobian=[](const Vector& x){Matrix J(3,2);J<<x(1),x(0),.3*x(1),.3*x(0),0.,0.;return J;};
    const auto grid=v({-2.,-1.,0.,.5,1.,2.});
    auto fit=profile_nonlinear_least_squares(p,v({1.,2.}),0,grid);
    require(fit.complete(),"Flat confounded profile with isolated rank loss");
    for(std::size_t i=0;i<fit.points.size();++i) {
        const auto& a=fit.points[i];const double t=grid(static_cast<Eigen::Index>(i));
        require(a.stationary&&a.parameters(0)==t,"Fixed value and nuisance stationarity on confounded profile");
        if(t!=0.)require(std::abs(a.parameters(1)-2./t)<1e-7&&std::abs(a.delta_sum_squares.value)<1e-12,
            "Analytically flat structural non-identifiability");
        else require(std::abs(a.delta_sum_squares.value-4.36)<1e-14,"Rank loss leaves all nuisance values stationary, but worsens profile");
    }
    // Two branches: a negative nuisance basin and a positive zero-residual basin.
    p.residual=[](const Vector& x){return v({x(1)*x(1)-1.,.2*(x(1)-1.),x(0)});};
    p.jacobian=[](const Vector& x){Matrix J(3,2);J<<0.,2.*x(1),0.,.2,1.,0.;return J;};
    LeastSquaresProfileOptions o;o.warm_start=false;
    const auto reference=v({0.,-1.});const auto one=v({.2});
    const auto local=profile_nonlinear_least_squares(p,reference,0,one,{},o);
    require(local.complete()&&local.points[0].parameters(1)<0.&&local.points[0].sum_squares.value>.1,
        "Single local basin does not imply global profile");
    Matrix starts(2,3);starts<<10.,-5.,4.,1.,1.,-1.;
    const auto multi=profile_nonlinear_least_squares(p,reference,0,one,starts,o);
    const auto& a=multi.points[0];
    require(multi.complete()&&a.starts_attempted==2&&a.starts_stationary==2&&a.parameters(0)==.2&&
        std::abs(a.parameters(1)-1.)<1e-13&&std::abs(a.sum_squares.value-.04)<1e-14&&
        std::abs(a.delta_sum_squares.value+.12)<1e-14,
        "Multistart chooses lower evaluated basin; duplicate nuisance starts removed, negative delta kept");

    // At u=-1 the nuisance derivative is exactly zero but the loss is high.
    // A one-step start near +1 is not stationary yet, but already has known
    // lower RSS. Never report the worse stationary point as best profile.
    p.residual=[](const Vector& x){const double u=x(1);return v({u*u-1.,.2*(u-1.)*(u-1.)*(u+2.),x(0)});};
    p.jacobian=[](const Vector& x){const double u=x(1);Matrix J(3,2);
        J<<0.,2.*u,0.,.2*(2.*(u-1.)*(u+2.)+(u-1.)*(u-1.)),1.,0.;return J;};
    o.nuisance.max_iterations=1;o.nuisance.gradient_tolerance=1e-14;
    starts.resize(2,1);starts<<0.,.8;
    const auto unresolved=profile_nonlinear_least_squares(p,reference,0,one,starts,o);
    const auto& b=unresolved.points[0];
    require(!unresolved.complete()&&b.has_evaluation&&!b.stationary&&b.starts_stationary==1&&b.starts_unresolved==1&&
        b.search_complete&&b.sum_squares.value<.1&&b.parameters(1)>0.&&b.status==NumericalStatus::max_iterations,
        "Unresolved better candidate is retained rather than falsely reporting worse stationary branch");
}
void ranges() {
    // No free coordinates: no Jacobian needed. Even if both RSS totals
    // overflow, their actual signed difference can be exactly finite.
    LeastSquaresProblem p;p.residual=[](const Vector& x){return v({std::scalbn(1.,800),x(0)});};
    auto out=profile_nonlinear_least_squares(p,v({1.}),0,v({0.,1.,2.}));
    require(out.complete()&&out.residual_evaluations==3&&out.jacobian_evaluations==0&&
        std::isinf(out.reference_sum_squares.value)&&out.reference_sum_squares.fraction==.5&&
        out.reference_sum_squares.exponent==1601,"Overflowing total with represented exact scale");
    require(out.points[0].delta_sum_squares.value==-1.&&out.points[1].delta_sum_squares.value==0.&&
        out.points[2].delta_sum_squares.value==3.,"Signed RSS difference survives cancellation of enormous totals");
    const double t=std::scalbn(1.,-600);
    p.residual=[](const Vector& x){return x;};
    out=profile_nonlinear_least_squares(p,v({t}),0,v({0.,t,2.*t}));
    const auto& lo=out.points[0].delta_sum_squares;const auto& hi=out.points[2].delta_sum_squares;
    require(out.complete()&&lo.value==0.&&std::signbit(lo.value)&&lo.fraction==-.5&&lo.exponent==-1199&&
        hi.value==0.&&hi.fraction==.75&&hi.exponent==-1198,"Signed exponent-separated delta below binary64 range");

    // A deterministic callback may distinguish represented signed zero.
    p.residual=[](const Vector& x){return v({std::signbit(x(0))?1.:2.});};
    out=profile_nonlinear_least_squares(p,v({-0.}),0,v({0.}));
    require(out.complete()&&out.residual_evaluations==2&&!std::signbit(out.points[0].parameters(0))&&
        out.points[0].delta_sum_squares.value==3.,"Callback cache preserves actual signed-zero argument");

    // With a nuisance variable, a constant huge observation still cannot
    // mask smaller informative RSS changes or exact nuisance stationarity.
    p.residual=[](const Vector& x){return v({std::scalbn(1.,600),x(1)-2.*x(0),x(0)});};
    p.jacobian=[](const Vector&){Matrix J(3,2);J<<0.,0.,-2.,1.,1.,0.;return J;};
    const auto huge=profile_nonlinear_least_squares(p,v({1.,2.}),0,v({0.,1.,2.}));
    require(huge.complete()&&std::abs(huge.points[0].parameters(1))<1e-8&&
        std::abs(huge.points[2].parameters(1)-4.)<1e-8&&
        std::abs(huge.points[0].delta_sum_squares.value+1.)<1e-13&&
        std::abs(huge.points[2].delta_sum_squares.value-3.)<1e-13,
        "Full nuisance fit and signed profile change hidden under overflowing fixed cost");
}
void budgets_and_invalid() {
    LeastSquaresProblem p;std::size_t r=0,j=0;
    p.residual=[&](const Vector& x){++r;return v({x(1)-x(0),x(0)});};
    p.jacobian=[&](const Vector&){++j;Matrix J(2,2);J<<-1.,1.,1.,0.;return J;};
    LeastSquaresProfileOptions o;o.maximum_callback_evaluations=1;
    auto result=profile_nonlinear_least_squares(p,v({0.,0.}),0,v({-1.,1.}),{},o);
    require(!result.complete()&&result.status==NumericalStatus::max_iterations&&r==1&&j==0&&
        result.points[0].starts_attempted==0&&result.points[1].starts_attempted==0&&result.points[0].budget_exhausted,
        "Global budget accounts baseline and leaves explicit unvisited points");counts(result,r,j);
    o={};o.maximum_callback_evaluations=2;o.maximum_point_callback_evaluations=1;r=j=0;
    result=profile_nonlinear_least_squares(p,v({0.,0.}),0,v({0.}),{},o);
    require(result.complete()&&r==1&&j==1&&result.points[0].residual_evaluations==0,
        "Cached baseline and exactly sufficient one-call point budget");counts(result,r,j);
    o={};o.maximum_point_callback_evaluations=1;r=j=0;
    result=profile_nonlinear_least_squares(p,v({0.,0.}),0,v({1.,2.}),{},o);
    require(!result.complete()&&result.points[0].has_evaluation&&!result.points[0].stationary&&
        result.points[0].budget_exhausted&&result.points[1].has_evaluation&&r==3&&j==0,
        "Per-point cap retains finite unresolved candidate and continues other points");counts(result,r,j);

    r=j=0;o={};
    p.residual=[&](const Vector& x){++r;if(x(0)==.25)throw std::domain_error("fixed value outside domain");
        return v({x(1)-x(0),x(0)});};
    result=profile_nonlinear_least_squares(p,v({0.,0.}),0,v({-1.,.25,1.}),{},o);
    require(!result.complete()&&result.completed_points==2&&!result.points[1].has_evaluation&&
        result.points[1].starts_invalid>0&&result.points[1].status==NumericalStatus::numerical_failure&&
        result.invalid_evaluations>0,"Invalid fixed slice does not prevent neighboring profiles");counts(result,r,j);
    r=j=0;result=profile_nonlinear_least_squares(p,v({.25,0.}),0,v({1.}),{},o);
    require(!result.reference_available&&!result.complete()&&r==1&&j==0&&result.invalid_evaluations==1,
        "Invalid reference prevents interpreting profile differences");counts(result,r,j);

    // Warm start on the next slice is outside its nuisance domain; the
    // deterministic reference fallback still finds its valid local solution.
    p.residual=[&](const Vector& x){++r;if(x(0)==1.&&x(1)>=1.)throw std::domain_error("nuisance domain");
        return v({x(1)-(x(0)==0.?2.:.5)});};
    p.jacobian=[&](const Vector&){++j;Matrix J(1,2);J<<0.,1.;return J;};
    r=j=0;result=profile_nonlinear_least_squares(p,v({0.,0.}),0,v({0.,1.}),{},o);
    require(result.complete()&&result.points[1].starts_attempted==2&&result.points[1].starts_invalid==1&&
        std::abs(result.points[1].parameters(1)-.5)<1e-8,"Cold fallback after domain-invalid warm continuation");counts(result,r,j);

    // Rejected nuisance proposals, not merely invalid fixed slices, consume
    // the actual budget. Preserve the last finite lower-bound-free candidate.
    p.residual=[&](const Vector& x){++r;if(x(0)==1.&&x(1)!=0.)throw std::domain_error("nuisance trial");
        return v({x(1)-x(0)});};
    r=j=0;o.maximum_point_callback_evaluations=5;
    result=profile_nonlinear_least_squares(p,v({0.,0.}),0,v({1.}),{},o);
    require(!result.complete()&&result.points[0].budget_exhausted&&result.points[0].has_evaluation&&
        result.points[0].parameters(1)==0.&&result.points[0].invalid_evaluations>0&&
        result.points[0].residual_evaluations+result.points[0].jacobian_evaluations==5,
        "Invalid nuisance proposals charge actual point budget");counts(result,r,j);
    o={};p.residual=[&](const Vector& x){++r;return v({x(1)-x(0),x(0)});};

    // A valid residual but invalid Jacobian cannot certify local stationarity.
    p.jacobian=[&](const Vector&){++j;throw NonfiniteEvaluation("jacobian");return Matrix{};};
    r=j=0;result=profile_nonlinear_least_squares(p,v({0.,0.}),0,v({1.}),{},o);
    require(!result.complete()&&result.points[0].has_evaluation&&!result.points[0].stationary&&
        result.invalid_evaluations==1&&j==1,"Typed nonfinite Jacobian remains incomplete, no duplicate call");counts(result,r,j);

    // Additional invalid and shape checks.
    invalid([&]{profile_nonlinear_least_squares(p,v({0.,0.}),0,v({1.,1.}));});
    invalid([&]{profile_nonlinear_least_squares(p,v({0.,0.}),2,v({1.}));});
    invalid([&]{profile_nonlinear_least_squares(p,v({0.,0.}),0,v({1.}),Matrix(0,2));});
    invalid([&]{profile_nonlinear_least_squares({p.residual,{}},v({0.,0.}),0,v({1.}));});
    p.jacobian=[](const Vector&){return Matrix::Zero(2,1).eval();};
    invalid([&]{profile_nonlinear_least_squares(p,v({0.,0.}),0,v({1.}));});
    p.residual=[](const Vector& x){return x(0)==0.?v({0.,0.}):v({1.});};
    invalid([&]{profile_nonlinear_least_squares(p,v({0.,0.}),0,v({1.}));});
}
}
int main(){curved();linear_family();flat_and_multistart();ranges();budgets_and_invalid();}
