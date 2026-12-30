#include <control_library/nonlinear_system_newton.hpp>

#include <cmath>
#include <vector>
#include <limits>
#include <stdexcept>
#include <utility>

using namespace control_library;

namespace {
void require(bool condition,const char* message){if(!condition)throw std::runtime_error(message);}
template<class F> void invalid(F fn){try{fn();}catch(const std::invalid_argument&){return;}throw std::runtime_error("Invalid Newton root problem accepted");}
void verify(const NonlinearSystemNewtonResult& fit,const ValueJacobian& actual,
            const NonlinearSystemNewtonOptions& o,std::size_t calls) {
    require(fit.complete()&&fit.solution.allFinite()&&fit.residual.allFinite()&&
                (fit.residual.array()==actual.value.array()).all()&&fit.evaluations==calls&&
                fit.evaluations<=o.maximum_evaluations&&fit.iterations<=o.maximum_iterations,
            "Result has actual accepted equation residual and exact callback budget");
    const Vector scale=o.residual_scales.size()==0?Vector::Ones(fit.residual.size()):o.residual_scales;
    for(Eigen::Index i=0;i<scale.size();++i)require(std::abs(fit.residual(i))/scale(i)<=o.residual_tolerance,
            "Independent componentwise residual check");
}
void diagonal_default_linear_step() {
    // A dense QR pivot and orthogonal transformation can lose a small
    // independent residual behind the large one, even though the exact
    // diagonal Newton step is representable in both coordinates.
    const Vector d=(Vector(2)<<1.,1.5).finished();
    const Matrix J=d.asDiagonal();
    for(const double sign:{-1.,1.}) {
        const Vector initial=(Vector(2)<<std::scalbn(sign,60),1.).finished();
        std::vector<Vector> calls;
        auto linear=[&](const Vector&x) {
            calls.push_back(x);return ValueJacobian{d.cwiseProduct(x),J};
        };
        NonlinearSystemNewtonOptions o;o.maximum_iterations=1;o.maximum_evaluations=3;
        const auto fit=solve_nonlinear_system_newton(linear,initial,o);
        require(fit.complete()&&fit.solution.isZero(0.)&&fit.residual.isZero(0.)&&
                    fit.last_linear_rank==2&&fit.iterations==1&&fit.evaluations==2&&
                    fit.qr_factorizations==0&&fit.svd_factorizations==0&&calls.size()==2&&
                    calls[0]==initial&&calls[1].isZero(0.),
                "Exactly diagonal default Newton directly resolves both represented coordinates");
    }
    // Separate nonlinear monotone equations with unequal row scales.
    constexpr Eigen::Index n=16;
    Vector root(n),x0(n),scale(n),a(n);
    for(Eigen::Index i=0;i<n;++i){
        root(i)=double(i%7-3)*.25;
        x0(i)=root(i)+double(i%5+1)*.25;
        a(i)=std::scalbn(i%2?-1.5:1.25,int(i%9)-4);
        scale(i)=std::scalbn(std::abs(a(i)),int(i%3)-1);
    }
    std::size_t count=0;
    auto equations=[&](const Vector&x){
        ++count;const Vector z=x-root;
        const Vector diag=a.cwiseProduct((1.+.375*z.array().square()).matrix());
        return ValueJacobian{a.cwiseProduct((z.array()+.125*z.array().cube()).matrix()),Matrix(diag.asDiagonal())};
    };
    NonlinearSystemNewtonOptions o;o.residual_scales=scale;
    auto fit=solve_nonlinear_system_newton(equations,x0,o);auto actual=equations(fit.solution);verify(fit,actual,o,count-1);
    require(fit.last_linear_rank==n&&fit.qr_factorizations==0&&fit.svd_factorizations==0&&
                (fit.solution-root).cwiseAbs().maxCoeff()<1e-10,
            "Separable nonlinear equations retain physical scaling and original residual root check");

    // Explicit and forced SVD must still use that decomposition, and a
    // genuine off-diagonal entry or zero diagonal uses the original route.
    for(int mode=0;mode<4;++mode) {
        Matrix M=J;o={};
        if(mode==0)o.force_svd=true;
        if(mode==1)o.rank_tolerance=.2;
        if(mode==2)M(0,1)=.125;
        if(mode==3)M(1,1)=0.;
        auto fn=[&](const Vector&x){return ValueJacobian{M*x,M};};
        const auto r=solve_nonlinear_system_newton(fn,Vector::Ones(2),o);
        require(r.complete()&&r.last_linear_rank==(mode==3?1:2),
                "Explicit, coupled and rank-deficient Newton controls retain valid root/rank");
        if(mode<=1)require(r.qr_factorizations==0&&r.svd_factorizations>0,"Explicit or forced SVD unchanged");
        if(mode==2)require(r.qr_factorizations>0&&r.svd_factorizations==0,"Nonzero coupling retains QR");
        if(mode==3)require(r.qr_factorizations>0&&r.svd_factorizations>0,"Deficient diagonal falls back to SVD");
    }
}

void nonlinear_and_domain() {
    Vector x0(2);x0<<5.,2.;std::size_t calls=0;
    const auto equations=[&](const Vector& x){++calls;Vector f(2);f<<x(0)*x(0)+x(1)-37.,x(0)-x(1)*x(1)-5.;Matrix J(2,2);J<<2.*x(0),1.,1.,-2.*x(1);return ValueJacobian{std::move(f),std::move(J)};};
    NonlinearSystemNewtonOptions o;
    auto fit=solve_nonlinear_system_newton(equations,x0,o);auto actual=equations(fit.solution);verify(fit,actual,o,calls-1);
    require(std::abs(fit.solution(0)-6.)<1e-11&&std::abs(fit.solution(1)-1.)<1e-11&&
                fit.last_linear_rank==2&&fit.qr_factorizations>0&&fit.svd_factorizations==0,
            "Coupled nonlinear exact root, direct full-rank QR route");
    x0<<-1.2,1.;calls=0;
    const auto rosen=[&](const Vector& x){++calls;Vector f(2);f<<10.*(x(1)-x(0)*x(0)),1.-x(0);Matrix J(2,2);J<<-20.*x(0),10.,-1.,0.;return ValueJacobian{std::move(f),std::move(J)};};
    fit=solve_nonlinear_system_newton(rosen,x0,o);actual=rosen(fit.solution);verify(fit,actual,o,calls-1);
    require((fit.solution-Vector::Ones(2)).norm()<1e-10&&fit.evaluations>fit.iterations+1,"Backtracking safeguards the curved root valley");
    Vector one=Vector::Constant(1,4.);std::size_t rejected=0;calls=0;
    const auto domain=[&](const Vector& x){++calls;if(!(x(0)>0.)){++rejected;throw std::domain_error("log domain");}Matrix J(1,1);J(0,0)=1./x(0);return ValueJacobian{Vector::Constant(1,std::log(x(0))),J};};
    fit=solve_nonlinear_system_newton(domain,one,o);actual=domain(fit.solution);verify(fit,actual,o,calls-1);
    require(rejected>0&&std::abs(fit.solution(0)-1.)<1e-10,"Domain violation rejected by safeguarded search");
}
void rank_deficiency_and_nonroots() {
    Vector x0=Vector::Zero(2);std::size_t calls=0;
    const auto dependent=[&](const Vector& x){++calls;double r=x.sum()-3.;Vector f(2);f<<r,2.*r;Matrix J(2,2);J<<1.,1.,2.,2.;return ValueJacobian{std::move(f),std::move(J)};};
    NonlinearSystemNewtonOptions o;
    auto fit=solve_nonlinear_system_newton(dependent,x0,o);auto actual=dependent(fit.solution);verify(fit,actual,o,calls-1);
    require((fit.solution-Vector::Constant(2,1.5)).norm()<1e-12&&fit.last_linear_rank==1&&fit.svd_factorizations>=1,
            "Consistent rank-deficient square system uses retained singular directions");
    const auto impossible=[](const Vector& x){Vector f(2);f<<x(0)*x(0)+1.,x(1);Matrix J=Matrix::Zero(2,2);J(0,0)=2.*x(0);J(1,1)=1.;return ValueJacobian{std::move(f),std::move(J)};};
    fit=solve_nonlinear_system_newton(impossible,x0,o);
    require(!fit.complete()&&fit.status==NumericalStatus::tolerance_not_met&&fit.scaled_residual_norm==1.&&
                fit.last_linear_rank==1&&fit.iterations==0,
            "Stationary nonzero least-squares residual is not a nonlinear root");
    const auto bad_newton=[](const Vector& x){
        const double a=x.sum(), b=x(0)-x(1), db=.001+3.*b*b;
        Vector f(2);f<<a-1.,a+.001*b+b*b*b-2.;
        Matrix J(2,2);J<<1.,1.,1.+db,1.-db;
        return ValueJacobian{std::move(f),std::move(J)};
    };
    o={};o.maximum_line_search_trials=1;o.maximum_iterations=1;
    fit=solve_nonlinear_system_newton(bad_newton,x0,o);
    require(fit.status==NumericalStatus::max_iterations&&fit.iterations==1&&fit.gradient_fallbacks==1&&
                fit.scaled_residual_norm<1.,
            "Rejected huge full Newton direction retries a bounded merit-gradient step");
    o={};
    const auto offset=[](const Vector& x){Vector f(2);f<<1e200,x(1)-1.;Matrix J=Matrix::Zero(2,2);J(1,1)=1.;return ValueJacobian{std::move(f),std::move(J)};};
    fit=solve_nonlinear_system_newton(offset,x0,o);
    require(!fit.complete()&&fit.status==NumericalStatus::tolerance_not_met&&fit.iterations==1&&
                std::abs(fit.solution(1)-1.)<1e-12&&fit.residual(0)==1e200&&fit.residual(1)==0.,
            "Exact residual-change merit accepts small decrease despite fixed huge residual; no false root");

    Matrix J(2,2);J<<1.,1.,0.,1e-12;Vector target(2);target<<-1.,1.;
    const auto near_rank=[&](const Vector& x){return ValueJacobian{J*(x-target),J};};
    o={};o.rank_tolerance=1e-8;o.residual_tolerance=1e-16;o.maximum_iterations=10;
    fit=solve_nonlinear_system_newton(near_rank,x0,o);
    require(!fit.complete()&&fit.last_linear_rank==1&&fit.qr_factorizations==0&&fit.svd_factorizations>0&&
                fit.scaled_residual_norm>o.residual_tolerance,
            "Explicit SVD rank cutoff cannot be mistaken for full equation convergence");
}
void scaled_systems_and_range() {
    Vector x0=Vector::Zero(2), target(2);target<<1.,-2.;Matrix J=Matrix::Zero(2,2);J.diagonal()<<std::scalbn(1.,900),std::scalbn(1.,-900);
    auto linear=[&](const Vector& x){return ValueJacobian{J*(x-target),J};};
    NonlinearSystemNewtonOptions o;o.residual_scales=J.diagonal();
    auto fit=solve_nonlinear_system_newton(linear,x0,o);
    verify(fit,linear(fit.solution),o,fit.evaluations);
    require((fit.solution-target).isZero(0.)&&fit.iterations==1&&fit.last_linear_rank==2,
            "Mixed row units spanning 1800 binary exponents are normalized without dropping equations");

    J.diagonal()<<std::scalbn(1.,600),std::scalbn(1.,-600);target<<std::scalbn(1.,-600),std::scalbn(1.,600);
    o={};fit=solve_nonlinear_system_newton(linear,x0,o);
    verify(fit,linear(fit.solution),o,fit.evaluations);
    require((fit.solution-target).isZero(0.)&&fit.iterations==1&&fit.last_linear_rank==2,
            "Power-of-two column equilibration preserves physically representable weak and strong variables");

    Vector scalar0=Vector::Zero(1);double h=std::scalbn(1.,700), t=std::scalbn(1.,-700);
    auto overflowing_ratio=[&](const Vector& x){return ValueJacobian{Vector::Constant(1,h*(x(0)-t)),Matrix::Constant(1,1,h)};};
    o={};o.residual_scales=Vector::Constant(1,std::scalbn(1.,-600));
    fit=solve_nonlinear_system_newton(overflowing_ratio,scalar0,o);
    require(fit.complete()&&fit.solution(0)==t&&fit.iterations==1,"J/row_scale overflow avoided by combined column normalization");
    h=std::scalbn(1.,-700);t=std::scalbn(1.,700);
    o={};o.residual_scales=Vector::Constant(1,std::scalbn(1.,600));o.residual_tolerance=std::scalbn(1.,-650);
    fit=solve_nonlinear_system_newton(overflowing_ratio,scalar0,o);
    require(fit.complete()&&fit.solution(0)==t&&fit.iterations==1,"J/row_scale underflow avoided by combined column normalization");

    const double a=std::scalbn(1.,900), P=std::scalbn(1.,150);
    // Raw products J_ij*p_j in the first equation overflow, although their
    // exact row sum and the physical residual remain representable.
    const auto cancelled=[=](const Vector& x){Vector f(2);f<<a*(x(0)+x(1)),x(0)-x(1)+2.*P;Matrix jac(2,2);jac<<a,a,1.,-1.;return ValueJacobian{std::move(f),std::move(jac)};};
    o={};o.residual_scales=Vector(2);o.residual_scales<<a,1.;o.residual_tolerance=std::scalbn(1.,102);
    fit=solve_nonlinear_system_newton(cancelled,x0,o);
    require(fit.complete()&&std::abs(fit.solution(0)/P+1.)<1e-14&&std::abs(fit.solution(1)/P-1.)<1e-14,
            "Exceptional physical linear image handles cancellation of individually overflowing products");

    const double huge=std::scalbn(1.,900);
    const auto huge_merit=[=](const Vector& x){return ValueJacobian{Vector::Constant(1,huge*(x(0)*x(0)-4.)),Matrix::Constant(1,1,2.*huge*x(0))};};
    o={};fit=solve_nonlinear_system_newton(huge_merit,Vector::Constant(1,3.),o);
    require(fit.complete()&&fit.solution(0)==2.&&fit.iterations>1,"Overflowing squared residual merit uses exact signed comparison during Newton search");

    // 1/3 in binary64 rounds below the exact quotient. Multiplying it by 3
    // rounds up to 1; success must check the exact tolerance product instead.
    const auto fixed=[](const Vector&){return ValueJacobian{Vector::Ones(1),Matrix::Zero(1,1)};};
    o={};o.residual_scales=Vector::Constant(1,3.);o.residual_tolerance=1./3.;o.maximum_iterations=0;
    fit=solve_nonlinear_system_newton(fixed,scalar0,o);
    require(!fit.complete()&&fit.status==NumericalStatus::max_iterations&&fit.scaled_residual_norm==o.residual_tolerance,
            "Rounded scaled residual equality is not a false exact tolerance certificate");
}
void budgets_and_invalid() {
    Vector x0=Vector::Constant(1,1.);const auto identity=[](const Vector& x){return ValueJacobian{x,Matrix::Identity(1,1)};};
    NonlinearSystemNewtonOptions o;o.maximum_evaluations=1;auto fit=solve_nonlinear_system_newton(identity,x0,o);
    require(fit.status==NumericalStatus::max_iterations&&fit.evaluations==1&&fit.iterations==0,"Exact combined callback budget");
    fit=solve_nonlinear_system_newton(identity,Vector::Zero(1),o);
    require(fit.complete()&&fit.evaluations==1&&fit.iterations==0&&fit.qr_factorizations==0&&fit.svd_factorizations==0,"Initial verified root needs no factorization");
    o.maximum_evaluations=2;o.maximum_iterations=0;fit=solve_nonlinear_system_newton(identity,x0,o);
    require(fit.status==NumericalStatus::max_iterations&&fit.evaluations==1,"Zero nonlinear updates check residual only");
    o={};const auto nonfinite=[](const Vector&){return ValueJacobian{Vector::Constant(1,std::numeric_limits<double>::quiet_NaN()),Matrix::Identity(1,1)};};
    fit=solve_nonlinear_system_newton(nonfinite,x0,o);require(fit.status==NumericalStatus::numerical_failure&&fit.evaluations==1&&fit.residual.size()==0,"Invalid initial callback cannot report root");
    const auto rejected_derivative=[](const Vector&)->ValueJacobian{throw NonfiniteEvaluation("invalid derivative");};
    fit=solve_nonlinear_system_newton(rejected_derivative,x0,o);
    require(fit.status==NumericalStatus::numerical_failure&&fit.evaluations==1,
            "Differentiation helper's NonfiniteEvaluation is a rejected callback");
    invalid([&]{solve_nonlinear_system_newton({},x0);});invalid([&]{solve_nonlinear_system_newton(identity,Vector());});
    invalid([&]{solve_nonlinear_system_newton([](const Vector&){return ValueJacobian{Vector::Ones(2),Matrix::Identity(2,2)};},x0);});
    invalid([&]{solve_nonlinear_system_newton([](const Vector&){return ValueJacobian{Vector::Ones(1),Matrix::Zero(1,2)};},x0);});
    o.maximum_evaluations=0;invalid([&]{solve_nonlinear_system_newton(identity,x0,o);});o={};o.rank_tolerance=1.;invalid([&]{solve_nonlinear_system_newton(identity,x0,o);});
    o={};o.residual_scales=Vector::Zero(1);invalid([&]{solve_nonlinear_system_newton(identity,x0,o);});
    bool propagated=false;try{solve_nonlinear_system_newton([](const Vector&)->ValueJacobian{throw 17;},x0);}catch(int v){propagated=v==17;}
    require(propagated,"Non-domain callback exceptions propagate");
}
void analytic_family_and_factorization_pair() {
    // Strictly monotone coupled family F=Q*d_diag*(z+0.1*z^3),
    // z=Q^T(x-target) with positive weights. Only root x=target.
    for(int k=0;k<128;++k){
        double angle=.037*(k+1);Matrix Q(2,2);Q<<std::cos(angle),-std::sin(angle),std::sin(angle),std::cos(angle);
        Vector d(2),target(2),x0(2);d<<.3+.1*(k%7),2.+.2*(k%9);target<<std::sin(2.*angle),std::cos(3.*angle);x0<<4.*std::cos(angle),-3.*std::sin(angle);
        std::size_t calls=0;auto equations=[&](const Vector& x){++calls;Vector z=Q.transpose()*(x-target),f=d.cwiseProduct((z.array()+.1*z.array().cube()).matrix()),jacdiag=d.cwiseProduct((1.+.3*z.array().square()).matrix());return ValueJacobian{Vector(Q*f),Matrix(Q*jacdiag.asDiagonal()*Q.transpose())};};
        NonlinearSystemNewtonOptions o;auto qr=solve_nonlinear_system_newton(equations,x0,o);auto actual=equations(qr.solution);verify(qr,actual,o,calls-1);calls=0;o.force_svd=true;auto svd=solve_nonlinear_system_newton(equations,x0,o);actual=equations(svd.solution);verify(svd,actual,o,calls-1);
        require((qr.solution-target).norm()<4e-10&&(svd.solution-target).norm()<4e-10&&
                    (qr.solution-svd.solution).norm()<4e-10&&qr.qr_factorizations>0&&qr.svd_factorizations==0&&
                    svd.svd_factorizations>0&&svd.qr_factorizations==0,
                "Matched equilibrated QR/SVD nonlinear solutions agree with independently known roots");
    }
}
void subnormal_armijo_weights() {
    const double minsub = std::numeric_limits<double>::denorm_min();
    for (double sign : {1.0, -1.0}) {
        for (bool force_svd : {false, true}) {
            const auto scalar_check = [&](double coefficient, bool plateau,
                                          std::size_t evaluation_budget,
                                          std::size_t line_budget, double initial,
                                          const std::vector<double>& expected_trace,
                                          double expected_point, NumericalStatus status,
                                          std::size_t iterations, std::size_t fallbacks) {
                std::vector<double> trace;
                const auto f = [&](const Vector& x) -> ValueJacobian {
                    const double u = sign * x(0);
                    trace.push_back(u);
                    const double value = plateau ? 2.0*u*u*u - 3.0*u*u + u - 2.0
                                                 : u*u + u - 2.0;
                    const double derivative = plateau ? 6.0*u*u - 6.0*u + 1.0
                                                      : 2.0*u + 1.0;
                    return {Vector::Constant(1, value),
                            Matrix::Constant(1, 1, sign * derivative)};
                };
                NonlinearSystemNewtonOptions options;
                options.force_svd = force_svd;
                options.armijo_coefficient = coefficient;
                options.maximum_iterations = 1;
                options.maximum_evaluations = evaluation_budget;
                options.maximum_line_search_trials = line_budget;
                const auto result = solve_nonlinear_system_newton(
                    f, Vector::Constant(1, sign * initial), options);
                require(trace == expected_trace && result.evaluations == trace.size() &&
                            result.iterations == iterations && result.status == status &&
                            result.solution(0) == sign * expected_point &&
                            result.gradient_fallbacks == fallbacks,
                        "Tiny Armijo weight must not skip valid trials or accept a plateau");
            };
            // F(0)=-2, F'(0)=1, so p=2. Full trial has residual 4;
            // alpha=1/2 is a verified root, even though minsub*alpha
            // rounds to zero. A smooth cubic also tests two equal-merit
            // trials before a genuinely decreasing quarter-coordinate.
            scalar_check(minsub, false, 600, 64, 0.0, {0.0, 2.0, 1.0},
                         1.0, NumericalStatus::success, 1, 0);
            scalar_check(minsub, true, 600, 64, 0.0, {0.0, 2.0, 1.0, 0.5, 0.25},
                         0.25, NumericalStatus::max_iterations, 1, 0);
            // Ordinary and exactly representable subnormal weights retain
            // the same chronology; explicit budgets and fallback still bind.
            scalar_check(1e-4, false, 600, 64, 0.0, {0.0, 2.0, 1.0},
                         1.0, NumericalStatus::success, 1, 0);
            scalar_check(1e-4, true, 600, 64, 0.0, {0.0, 2.0, 1.0, 0.5, 0.25},
                         0.25, NumericalStatus::max_iterations, 1, 0);
            scalar_check(std::numeric_limits<double>::min(), false, 600, 64,
                         0.0, {0.0, 2.0, 1.0}, 1.0, NumericalStatus::success, 1, 0);
            scalar_check(minsub, false, 2, 64, 0.0, {0.0, 2.0},
                         0.0, NumericalStatus::max_iterations, 0, 0);
            scalar_check(minsub, false, 600, 1, 0.0, {0.0, 2.0, 2.0},
                         0.0, NumericalStatus::tolerance_not_met, 0, 1);
            scalar_check(minsub, false, 600, 64, 1.0, {1.0},
                         1.0, NumericalStatus::success, 0, 0);

            for (bool rounds_up : {true, false}) {
                // Both independent smooth rows have exact p=(2,2) after
                // equilibration. The full trial is rejected. At the half
                // trial the first residual A=2^500 is unchanged. The second
                // residual controls a tiny exact merit change:
                // 1.71875*2^-74 versus required decrease >1.5*2^-74
                // (rounds up to 2*2^-74), or 2.3046875*2^-74 versus
                // >2.5*2^-74 (rounds down to 2*2^-74).
                const double a = 0x1p500;
                const double b = rounds_up ? 0x1p-36 : 0x1p-35;
                const double c = rounds_up ? -0.125 : 11.0 / 32.0;
                std::vector<double> trace;
                const auto f = [&](const Vector& x) -> ValueJacobian {
                    const double u = sign*x(0), v = sign*x(1);
                    require(u == v, "Equilibrated two-row Newton directions have equal coordinates");
                    trace.push_back(u);
                    Vector residual(2);
                    residual << a*(1.0 - 0.5*u + 0.5*u*u), b*(1.0 - 0.5*v + c*v*v);
                    Matrix J = Matrix::Zero(2, 2);
                    J(0, 0) = sign*a*(-0.5 + u);
                    J(1, 1) = sign*b*(-0.5 + 2.0*c*v);
                    return {residual, J};
                };
                NonlinearSystemNewtonOptions options;
                options.force_svd = force_svd;
                options.maximum_iterations = 1;
                options.armijo_coefficient = (rounds_up ? 3.0 : 5.0)*minsub;
                const auto result = solve_nonlinear_system_newton(f, Vector::Zero(2), options);
                const std::vector<double> expected = rounds_up
                    ? std::vector<double>{0.0, 2.0, 1.0}
                    : std::vector<double>{0.0, 2.0, 1.0, 0.5};
                const double point = rounds_up ? 1.0 : 0.5;
                const Vector expected_residual =
                    (Vector(2) << a*(1.0 - 0.5*point + 0.5*point*point),
                                  b*(1.0 - 0.5*point + c*point*point)).finished();
                require(trace == expected && result.evaluations == trace.size() &&
                            result.iterations == 1 && result.status == NumericalStatus::max_iterations &&
                            result.solution == Vector::Constant(2, sign*point) &&
                            result.residual == expected_residual && result.last_linear_rank == 2 &&
                            result.gradient_fallbacks == 0,
                        "Subnormal Armijo product cannot round away or inflate exact required decrease");
            }
        }
    }
}

void minimum_backtracking_fraction() {
    constexpr double amplitude = 0x1p1023;
    constexpr double direction = 0x1p1022;
    constexpr double endpoint = 0x1p-52;
    for (double sign : {1.0, -1.0}) {
        for (bool force_svd : {false, true}) {
            std::vector<double> trace;
            // Initial residual amplitude and derivative -2 produce an
            // exact Newton direction 2^1022. A domain-limited smooth
            // cubic-shoulder permits only its smallest positive binary
            // backtracking fraction (2^-1074), with a finite derivative
            // and residual A/4 at the first valid trial. This exercises
            // the maximum exponent shift and near-max residual squares.
            const auto f = [&](const Vector& x) -> ValueJacobian {
                const double u = sign*x(0);
                trace.push_back(u);
                if (u < 0.0 || u > endpoint)
                    throw std::domain_error("Restricted scalar callback domain");
                const double t = u / endpoint;
                const double value = amplitude*(1.0 - u/direction - 0.75*t*t*(3.0 - 2.0*t));
                const double derivative =
                    -2.0 - (amplitude*0.75*(6.0*t - 6.0*t*t)) / endpoint;
                return {Vector::Constant(1, value),
                        Matrix::Constant(1, 1, sign*derivative)};
            };
            NonlinearSystemNewtonOptions options;
            options.force_svd = force_svd;
            options.maximum_iterations = 1;
            options.maximum_evaluations = 1076;
            options.maximum_line_search_trials = 1075;
            options.armijo_coefficient = std::numeric_limits<double>::denorm_min();
            const auto result = solve_nonlinear_system_newton(f, Vector::Zero(1), options);
            require(trace.size() == 1076 && trace.front() == 0.0 &&
                        result.status == NumericalStatus::max_iterations &&
                        result.iterations == 1 && result.evaluations == trace.size() &&
                        result.solution(0) == sign*endpoint &&
                        result.residual(0) == amplitude/4.0 &&
                        result.gradient_fallbacks == 0,
                    "Deep binary backtracking reaches its final representable valid proposal");
            for (int k = 0; k <= 1074; ++k)
                require(trace[static_cast<std::size_t>(k + 1)] == std::scalbn(direction, -k),
                        "Deep backtracking retains exact halving and callback count");
        }
    }
}

}
int main(){diagonal_default_linear_step();nonlinear_and_domain();rank_deficiency_and_nonroots();scaled_systems_and_range();budgets_and_invalid();analytic_family_and_factorization_pair();subnormal_armijo_weights();minimum_backtracking_fraction();}
