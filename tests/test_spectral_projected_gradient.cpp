#include <control_library/differentiation.hpp>
#include <control_library/spectral_projected_gradient.hpp>

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace control_library;

namespace {
constexpr double inf = std::numeric_limits<double>::infinity();
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
template <class F> void invalid(F fn) {
    try { fn(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Invalid spectral projected-gradient problem accepted");
}
void verify(const SpectralProjectedGradientResult& fit, const ObjectiveEvaluation& e,
            const Vector& lower, const Vector& upper, const SpectralProjectedGradientOptions& o,
            std::size_t calls) {
    require(fit.complete() && fit.solution.allFinite() && fit.gradient.allFinite() &&
                fit.objective == e.value && (fit.gradient.array() == e.gradient.array()).all() &&
                fit.evaluations == calls && fit.evaluations <= o.maximum_evaluations &&
                fit.iterations <= o.maximum_iterations && fit.stationarity_residual <= o.stationarity_tolerance,
            "Result has actual accepted value/gradient and budgeted stationarity certificate");
    require((fit.solution.array() >= lower.array()).all() && (fit.solution.array() <= upper.array()).all() &&
                (fit.lower_multipliers.array() >= 0.).all() && (fit.upper_multipliers.array() >= 0.).all() &&
                (fit.gradient - fit.lower_multipliers + fit.upper_multipliers).cwiseAbs().maxCoeff() <= o.stationarity_tolerance,
            "Independent primal bounds and signed original-coordinate stationarity");
    for (Eigen::Index i = 0; i < fit.solution.size(); ++i) {
        require((fit.lower_multipliers(i) == 0. || fit.solution(i) == lower(i)) &&
                    (fit.upper_multipliers(i) == 0. || fit.solution(i) == upper(i)),
                "Bound multipliers satisfy exact represented complementarity");
    }
}
void active_and_fixed() {
    Vector target(4), weights(4), lower(4), upper(4), initial(4), expected(4);
    target << -2., 1., 5., 0.; weights << 2., 3., 4., 7.;
    lower << 0., -1., -inf, 2.; upper << 3., 4., 4., 2.;
    initial << -7., 8., 10., 0.; expected << 0., 1., 4., 2.;
    const auto objective = [&](const Vector& x) {
        require((x.array() >= lower.array()).all() && (x.array() <= upper.array()).all(),
                "Every callback, including initial projection, obeys exact physical bounds");
        const Vector d = x-target, g=weights.cwiseProduct(d);
        return ObjectiveEvaluation{.5*d.dot(g), g};
    };
    SpectralProjectedGradientOptions o; std::size_t calls=0;
    auto fit = solve_spectral_projected_gradient([&](const Vector& x){++calls;return objective(x);}, initial, lower, upper, o);
    verify(fit, objective(fit.solution), lower, upper, o, calls);
    require((fit.solution-expected).norm()<1e-8 && fit.lower_multipliers(0)==4. &&
                fit.upper_multipliers(2)==4. && fit.lower_multipliers(3)==14.,
            "Analytical asymmetric active lower/upper/free/fixed solution and duals");

    Matrix H(2,2); H << 2.,1.,1.,2.;
    Vector xstar(2), gstar(2), lo(2), hi(2), x0(2);
    xstar << 1., .5; gstar << -2., 0.; lo << -inf, -2.; hi << 1., 2.; x0 << -4., -1.;
    const auto coupled = [&](const Vector& x) {
        Vector d=x-xstar, g=H*d+gstar;
        return ObjectiveEvaluation{.5*d.dot(H*d)+gstar.dot(d),g};
    };
    calls=0;
    fit=solve_spectral_projected_gradient([&](const Vector& x){++calls;return coupled(x);},x0,lo,hi,o);
    verify(fit,coupled(fit.solution),lo,hi,o,calls);
    require((fit.solution-xstar).norm()<1e-8 && std::abs(fit.upper_multipliers(0)-2.)<1e-8,
            "Coupled Hessian active-set analytic reference");

    const auto linear=[](const Vector& x){return ObjectiveEvaluation{x.sum(),Vector::Ones(x.size())};};
    fit=solve_spectral_projected_gradient(linear, x0, xstar, xstar);
    require(fit.complete() && (fit.solution-xstar).isZero(0.) && fit.evaluations==1 &&
                fit.iterations==0 && fit.stationarity_residual==0.,
            "All-fixed box has original-coordinate KKT certificate even for nonzero gradients");
}
void ill_scaling_and_range() {
    Vector w(2), target(2), lower(2), upper(2), initial=Vector::Zero(2);
    w << std::scalbn(1.,-40),std::scalbn(1.,40); target << 3.,-4.; lower << -5.,-2.; upper << 2.,5.;
    const auto objective=[&](const Vector& x){const Vector d=x-target,g=w.cwiseProduct(d);return ObjectiveEvaluation{.5*d.dot(g),g};};
    SpectralProjectedGradientOptions o; o.stationarity_tolerance=std::scalbn(1.,-60);o.inverse_hessian_diagonal=w.cwiseInverse();
    auto fit=solve_spectral_projected_gradient(objective,initial,lower,upper,o);
    verify(fit,objective(fit.solution),lower,upper,o,fit.evaluations);
    Vector expected(2);expected<<2.,-2.;
    require((fit.solution-expected).isZero(0.) && fit.iterations==1 && fit.evaluations==2,
            "Preconditioned 2^80 condition-number active-bound optimum takes one feasible step");

    const double large=1e20, left=std::nextafter(large,-inf);
    Vector x0=Vector::Constant(1,large), lo=Vector::Constant(1,left), hi=Vector::Constant(1,inf);
    const auto large_coordinate=[=](const Vector& x){return ObjectiveEvaluation{x(0)-left,Vector::Ones(1)};};
    o={};o.maximum_step=1.;
    fit=solve_spectral_projected_gradient(large_coordinate,x0,lo,hi,o);
    require(!fit.complete() && fit.status==NumericalStatus::tolerance_not_met && fit.evaluations==1 &&
                fit.stationarity_residual==1. && fit.solution(0)==large,
            "Rounded unit-step displacement zero is not false KKT convergence at a huge coordinate");
    o={};fit=solve_spectral_projected_gradient(large_coordinate,x0,lo,hi,o);
    require(fit.complete() && fit.solution(0)==left && fit.stationarity_residual==0. && fit.iterations==1,
            "Expansion recovers actual motion to an adjacent representable active bound");

    const double max=std::numeric_limits<double>::max();
    x0(0)=-max;lo(0)=-max;hi(0)=max;
    const auto full_range=[=](const Vector& x){return ObjectiveEvaluation{-4.*(x(0)/max),Vector::Constant(1,-4./max)};};
    o={};o.stationarity_tolerance=std::numeric_limits<double>::denorm_min();
    o.initial_step=max;o.maximum_step=max;o.inverse_hessian_diagonal=Vector::Constant(1,max);
    fit=solve_spectral_projected_gradient(full_range,x0,lo,hi,o);
    require(fit.complete() && fit.solution(0)==max && fit.evaluations==2 && fit.iterations==1 && fit.skipped_spectral_updates==1,
            "Opposite extreme finite endpoints use exact Armijo despite overflowing raw displacement");

    // D*g underflows, but the complete product alpha*D*g is a representable
    // movement. The exceptional exact projection should recover it.
    lo(0)=-inf;hi(0)=inf;x0(0)=std::scalbn(1.,-100);
    double h=std::scalbn(1.,-500);
    const auto tiny_scale=[=](const Vector& x){return ObjectiveEvaluation{(.5*h*x(0))*x(0),Vector::Constant(1,h*x(0))};};
    o={};o.stationarity_tolerance=std::scalbn(1.,-650);o.initial_step=std::scalbn(1.,1000);o.maximum_step=o.initial_step;
    o.inverse_hessian_diagonal=Vector::Constant(1,h);
    fit=solve_spectral_projected_gradient(tiny_scale,x0,lo,hi,o);
    require(fit.complete() && fit.solution(0)==0. && fit.iterations==1,
            "Exceptional scale product avoids discarding a true move when D*g underflows");

    x0(0)=std::scalbn(1.,200);h=std::scalbn(1.,500);
    const auto huge_scale=[=](const Vector& x){return ObjectiveEvaluation{(.5*h*x(0))*x(0),Vector::Constant(1,h*x(0))};};
    o={};o.initial_step=std::scalbn(1.,-1000);o.minimum_step=o.initial_step;o.inverse_hessian_diagonal=Vector::Constant(1,h);
    fit=solve_spectral_projected_gradient(huge_scale,x0,lo,hi,o);
    require(fit.complete() && fit.solution(0)==0. && fit.iterations==1,
            "Exceptional scale product avoids overflowing a true finite move when D*g overflows");
}
void status_and_domain() {
    Vector x0=Vector::Constant(1,2.),lo=Vector::Constant(1,0.),hi=Vector::Constant(1,5.);
    std::size_t calls=0, rejected=0;
    const auto domain=[&](const Vector& x){++calls;require(x(0)>=0.&&x(0)<=5.,"No callback outside box");if(x(0)<=0.){++rejected;throw std::domain_error("open domain");}double d=x(0)-.2;return ObjectiveEvaluation{d*d,Vector::Constant(1,2.*d)};};
    SpectralProjectedGradientOptions o;o.inverse_hessian_diagonal=Vector::Constant(1,100.);
    auto fit=solve_spectral_projected_gradient(domain,x0,lo,hi,o);
    auto actual=domain(fit.solution);verify(fit,actual,lo,hi,o,calls-1);
    require(rejected>0 && std::abs(fit.solution(0)-.2)<1e-8,"Domain error causes feasible backtracking");

    const auto q=[](const Vector& x){return ObjectiveEvaluation{x.squaredNorm(),2.*x};};
    o={};o.maximum_evaluations=1;fit=solve_spectral_projected_gradient(q,x0,lo,hi,o);
    require(fit.status==NumericalStatus::max_iterations && fit.evaluations==1 && fit.iterations==0,
            "Exact callback budget");
    o.maximum_evaluations=2;o.maximum_iterations=0;fit=solve_spectral_projected_gradient(q,x0,lo,hi,o);
    require(fit.status==NumericalStatus::max_iterations && fit.evaluations==1,"Zero outer updates check initial point only");
    o={};const auto invalid_initial=[](const Vector& x){return ObjectiveEvaluation{std::numeric_limits<double>::quiet_NaN(),Vector::Zero(x.size())};};
    fit=solve_spectral_projected_gradient(invalid_initial,x0,lo,hi,o);
    require(fit.status==NumericalStatus::numerical_failure && fit.evaluations==1 && std::isnan(fit.objective),"Nonfinite initial objective cannot imply stationarity");
    const auto flat=[](const Vector& x){return ObjectiveEvaluation{1e20+x.squaredNorm(),2.*x};};
    fit=solve_spectral_projected_gradient(flat,x0,lo,hi,o);
    require(fit.status==NumericalStatus::tolerance_not_met && fit.iterations==0 && fit.stationarity_residual==4.,
            "Equal rounded objective cannot falsely pass strict negative original-coordinate Armijo");

    invalid([&]{solve_spectral_projected_gradient({},x0,lo,hi);});
    invalid([&]{solve_spectral_projected_gradient(q,x0,hi,lo);});
    invalid([&]{solve_spectral_projected_gradient(q,x0,Vector::Constant(1,inf),hi);});
    invalid([&]{solve_spectral_projected_gradient(q,x0,lo,Vector::Constant(1,-inf));});
    invalid([&]{solve_spectral_projected_gradient(q,x0,Vector::Zero(2),hi);});
    invalid([&]{solve_spectral_projected_gradient([](const Vector&){return ObjectiveEvaluation{0.,Vector::Zero(2)};},x0,lo,hi);});
    o.maximum_evaluations=0;invalid([&]{solve_spectral_projected_gradient(q,x0,lo,hi,o);});
    o={};o.nonmonotone_window=0;invalid([&]{solve_spectral_projected_gradient(q,x0,lo,hi,o);});
    o={};o.initial_step=2.;o.maximum_step=1.;invalid([&]{solve_spectral_projected_gradient(q,x0,lo,hi,o);});
    o={};o.inverse_hessian_diagonal=Vector::Zero(1);invalid([&]{solve_spectral_projected_gradient(q,x0,lo,hi,o);});
    bool propagated=false;try{solve_spectral_projected_gradient([](const Vector&)->ObjectiveEvaluation{throw 19;},x0,lo,hi);}catch(int v){propagated=v==19;}
    require(propagated,"Non-domain callback exceptions propagate");
}
void nonlinear_and_analytic_family() {
    Vector x0(2),lo(2),hi(2);x0<<.25,4.;lo<<-2.,-1.;hi<<2.,5.;
    const auto nonlinear=[](const Vector& x){double d=x(0)*x(0)-1.,b=x(1)+2.;Vector g(2);g<<4.*x(0)*d,2.*b;return ObjectiveEvaluation{d*d+b*b,g};};
    SpectralProjectedGradientOptions o;o.nonmonotone_window=5;
    auto fit=solve_spectral_projected_gradient(nonlinear,x0,lo,hi,o);
    verify(fit,nonlinear(fit.solution),lo,hi,o,fit.evaluations);
    require(std::abs(fit.solution(0)-1.)<2e-8 && fit.solution(1)==-1.,"Smooth nonconvex local solution and active bound");

    for(int k=0;k<128;++k){
        double angle=.037*(k+1);Matrix R(2,2);R<<std::cos(angle),-std::sin(angle),std::sin(angle),std::cos(angle);
        Vector d(2);d<<.3+.1*(k%7),2.+.2*(k%9);Matrix H=R*d.asDiagonal()*R.transpose();H=.5*(H+H.transpose()).eval();
        Vector target(2),gstar(2);target<<std::sin(2.*angle),std::cos(3.*angle);gstar.setZero();
        lo<<-2.,-2.;hi<<2.,2.;
        if(k%3==0){lo(0)=target(0);gstar(0)=1.+.1*(k%4);}else if(k%3==1){hi(0)=target(0);gstar(0)=-1.-.1*(k%4);}
        if(k%4==0){lo(1)=hi(1)=target(1);gstar(1)=.3;}
        x0<<4.*std::cos(angle),-3.*std::sin(angle);
        std::size_t calls=0;
        auto objective=[&](const Vector& x){++calls;require((x.array()>=lo.array()).all()&&(x.array()<=hi.array()).all(),"Analytic family callback respects box");Vector e=x-target,g=H*e+gstar;return ObjectiveEvaluation{.5*e.dot(H*e)+gstar.dot(e),g};};
        o={};o.nonmonotone_window=1+k%5;
        fit=solve_spectral_projected_gradient(objective,x0,lo,hi,o);
        auto actual=objective(fit.solution);verify(fit,actual,lo,hi,o,calls-1);
        require((fit.solution-target).norm()<4e-8 && fit.spectral_updates+fit.skipped_spectral_updates==fit.iterations,
                "Rotated strictly convex active/free/fixed analytical KKT family");
    }
}
void terminal_projection_stall_range() {
    // Under RN, the represented D*g rounds to exactly half the distance
    // to the adjacent bound, but the original product lies strictly above
    // that midpoint. The true represented projection reaches the bound.
    if(std::fegetround()!=FE_TONEAREST)return;
    for(int k:{-300,-100,-10,0,10,100,300}) {
        const double mag=std::scalbn(1.,k),near=std::nextafter(mag,0.),half=(mag-near)/2;
        for(int ae:{-200,0,200}) {
            const double a=std::scalbn(1.,ae),d0=std::scalbn(half,-ae),d1=std::nextafter(d0,inf),gp=std::nextafter(1.,0.);
            for(int sign:{-1,1})for(int kind=0;kind<6;++kind) {
                const double x=sign*mag,bound=sign*near,g=sign*(kind==1||kind==3?1.:gp);
                const double d=kind==1||kind==2?d0:d1;
                const bool moving=kind==0||kind==3,cap=kind>=4;
                SpectralProjectedGradientOptions o;o.minimum_step=o.maximum_step=o.initial_step=a;
                o.maximum_iterations=kind==4?0:1;o.maximum_evaluations=kind==5?1:2;o.maximum_line_search_trials=1;
                o.use_spectral_step=false;o.inverse_hessian_diagonal=Vector::Constant(1,d);
                std::vector<double> trace;
                const auto f=[&](const Vector& v){trace.push_back(v(0));return ObjectiveEvaluation{g*(v(0)-bound),Vector::Constant(1,g)};};
                const auto r=solve_spectral_projected_gradient(f,Vector::Constant(1,x),Vector::Constant(1,std::min(x,bound)),Vector::Constant(1,std::max(x,bound)),o);
                const auto expected=moving?NumericalStatus::success:(cap?NumericalStatus::max_iterations:NumericalStatus::tolerance_not_met);
                const double final=moving?bound:x;
                require(r.status==expected&&r.iterations==(moving?1U:0U)&&r.evaluations==(moving?2U:1U)&&trace.size()==r.evaluations&&trace[0]==x&&
                        (!moving||trace[1]==bound)&&r.solution(0)==final&&r.gradient(0)==g&&r.objective==g*(final-bound)&&
                        r.stationarity_residual==(moving?0.:std::abs(g))&&r.lower_multipliers(0)==(moving&&g>0.?g:0.)&&
                        r.upper_multipliers(0)==(moving&&g<0.?-g:0.)&&r.spectral_updates==0&&r.skipped_spectral_updates==0,
                        "Terminal exact projection replay, strict midpoint and all work controls");
            }
        }
        for(int sign:{-1,1})for(bool above:{false,true}) {
            const double x=sign*mag,b=sign*near,g=static_cast<double>(sign),a=above?std::nextafter(half,inf):half;
            SpectralProjectedGradientOptions o;o.minimum_step=o.maximum_step=o.initial_step=a;o.maximum_line_search_trials=1;
            o.maximum_iterations=1;o.maximum_evaluations=2;o.use_spectral_step=false;
            std::size_t calls=0;const auto f=[&](const Vector& v){++calls;return ObjectiveEvaluation{g*(v(0)-b),Vector::Constant(1,g)};};
            const auto r=solve_spectral_projected_gradient(f,Vector::Constant(1,x),Vector::Constant(1,std::min(x,b)),Vector::Constant(1,std::max(x,b)),o);
            require(r.status==(above?NumericalStatus::success:NumericalStatus::tolerance_not_met)&&calls==(above?2U:1U)&&
                    r.solution(0)==(above?b:x),"Identity projection retains original FMA midpoint chronology");
        }
    }
    const double b=std::nextafter(1.,0.),d1=std::nextafter(0x1p-54,inf),d2=std::nextafter(0x1p-55,inf);
    const Vector initial=Vector::Ones(2),lower=Vector::Constant(2,b),upper=initial;
    Vector g(2);g<<b,1.;
    const auto f=[&](const Vector& x){return ObjectiveEvaluation{g.dot(x-lower),g};};
    SpectralProjectedGradientOptions o;o.initial_step=o.minimum_step=1.;o.maximum_step=2.;o.maximum_iterations=1;
    o.maximum_evaluations=2;o.maximum_line_search_trials=2;o.use_spectral_step=false;o.inverse_hessian_diagonal.resize(2);o.inverse_hessian_diagonal<<d1,d2;
    auto fit=solve_spectral_projected_gradient(f,initial,lower,upper,o);
    require(fit.complete()&&fit.evaluations==2&&fit.iterations==1&&(fit.solution.array()==lower.array()).all(),"Existing projection growth is tried before terminal replay");
    o.maximum_line_search_trials=1;fit=solve_spectral_projected_gradient(f,initial,lower,upper,o);
    require(fit.status==NumericalStatus::max_iterations&&fit.evaluations==2&&fit.iterations==1&&fit.solution(0)==b&&fit.solution(1)==1.,"Terminal attempt replay does not add a projection attempt");
    // Rigorous far-displacement and normal-product residual screens:
    // true no-motion remains no-motion also for a positive nonzero product
    // rounding error, subnormal adjacent spacing, and either side of the
    // exact-residual range cutoff. These do not imply convergence.
    const auto true_stall=[](double x,double bound,double gradient,double diagonal,double alpha){
        SpectralProjectedGradientOptions s;s.initial_step=s.minimum_step=s.maximum_step=alpha;
        s.maximum_iterations=1;s.maximum_evaluations=2;s.maximum_line_search_trials=1;s.use_spectral_step=false;
        s.inverse_hessian_diagonal=Vector::Constant(1,diagonal);std::size_t calls=0;
        const auto fn=[&](const Vector& v){++calls;return ObjectiveEvaluation{gradient*(v(0)-bound),Vector::Constant(1,gradient)};};
        const auto r=solve_spectral_projected_gradient(fn,Vector::Constant(1,x),Vector::Constant(1,std::min(x,bound)),Vector::Constant(1,std::max(x,bound)),s);
        require(r.status==NumericalStatus::tolerance_not_met&&r.solution(0)==x&&r.iterations==0&&calls==1&&r.evaluations==1&&
                r.stationarity_residual==std::abs(gradient),"Rigorous terminal no-motion screens preserve true stall");
    };
    for(double sign:{-1.,1.}) {
        true_stall(sign,sign*b,sign*b,std::nextafter(0x1p-60,inf),1.);
        const double tiny=std::numeric_limits<double>::denorm_min();
        true_stall(sign*tiny,0.,sign,0x1p-5,tiny);
        const double x=sign*0x1p-900,bound=std::nextafter(x,0.);
        true_stall(x,bound,sign,0x1p-968,0x1p14);
        true_stall(x,bound,sign,0x1p-969,0x1p15);
    }
    // Already moving targets are left exactly as the ordinary rounded map.
    o.maximum_step=1.;o.inverse_hessian_diagonal(1)=d1;fit=solve_spectral_projected_gradient(f,initial,lower,upper,o);
    require(fit.status==NumericalStatus::max_iterations&&fit.evaluations==2&&fit.iterations==1&&fit.solution(0)==1.&&fit.solution(1)==b,"Already moving target stays on ordinary projected path");
}
// The sequence is the value of a C1 piecewise cubic Hermite function
// at x=-i, with gradient +1 at every knot. A constant projection step
// visits the knots in order. The independent chronological maximum permits
// each accepted trial, including increases, equal maxima, and +0/-0 ties.
void nonmonotone_history_chronology() {
    for (std::size_t w : {std::size_t{3}, std::size_t{16}, std::size_t{17}, std::size_t{64}}) {
        std::vector<double> knots(2*w+6, -1.);
        knots[0]=4.;knots[1]=knots[2]=2.;
        for (std::size_t i=3;i<=w;++i)knots[i]=1.;
        knots[w+1]=1.5;knots[w+2]=1.25;knots[w+3]=+0.;knots[w+4]=-0.;
        knots[2*w+3]=-.5;knots[2*w+4]=-.75;knots[2*w+5]=-1.25;
        std::vector<double> visited;visited.reserve(knots.size());
        auto objective=[&](const Vector& x){
            const double t=-x(0);double v{},g{};
            if(t>=0.&&t<=static_cast<double>(knots.size()-1)&&t==std::floor(t)) {
                v=knots[static_cast<std::size_t>(t)];g=1.;
            } else if(t<0.) {v=knots.front()-t;g=1.;}
            else if(t>static_cast<double>(knots.size()-1)) {v=knots.back()-t+static_cast<double>(knots.size()-1);g=1.;}
            else {
                const auto i=static_cast<std::size_t>(std::floor(t));
                const double u=t-static_cast<double>(i),u2=u*u,u3=u2*u;
                v=(2.*u3-3.*u2+1.)*knots[i]-(u3-2.*u2+u)+(-2.*u3+3.*u2)*knots[i+1]-(u3-u2);
                g=-((6.*u2-6.*u)*knots[i]-(3.*u2-4.*u+1.)+(-6.*u2+6.*u)*knots[i+1]-(3.*u2-2.*u));
            }
            visited.push_back(v);return ObjectiveEvaluation{v,Vector::Constant(1,g)};
        };
        SpectralProjectedGradientOptions o;o.nonmonotone_window=w;
        o.maximum_iterations=knots.size()-1;o.maximum_evaluations=knots.size();
        o.initial_step=o.minimum_step=o.maximum_step=1.;o.use_spectral_step=false;
        const auto fit=solve_spectral_projected_gradient(objective,Vector::Zero(1),Vector::Constant(1,-1000.),Vector::Constant(1,1000.),o);
        require(fit.status==NumericalStatus::max_iterations&&fit.iterations==knots.size()-1&&fit.evaluations==knots.size()&&
                visited.size()==knots.size()&&fit.solution(0)==-static_cast<double>(knots.size()-1)&&fit.objective==knots.back()&&
                fit.gradient(0)==1.&&fit.stationarity_residual==1.&&fit.lower_multipliers.isZero(0.)&&fit.upper_multipliers.isZero(0.)&&
                fit.spectral_updates==0&&fit.skipped_spectral_updates==0,"Exact nonmonotone history chronology and all work/status diagnostics");
        for(std::size_t i=0;i<knots.size();++i)
            require(visited[i]==knots[i]&&std::signbit(visited[i])==std::signbit(knots[i]),"Exact history callback chronology, signed zero");
        for(std::size_t i=0;i+1<knots.size();++i) {
            const auto begin=knots.begin()+static_cast<std::ptrdiff_t>(i>=w-1?i-(w-1):0);
            const auto end=knots.begin()+static_cast<std::ptrdiff_t>(i+1);
            const auto first=std::max_element(begin,end);
            require(knots[i+1]<=*first-o.armijo_coefficient,"Independent chronological maximum sufficient decrease");
            if(i==2*w+2)require(first==knots.begin()+static_cast<std::ptrdiff_t>(w+3)&&!std::signbit(*first),"First equal positive zero retained");
            if(i==2*w+3)require(first==knots.begin()+static_cast<std::ptrdiff_t>(w+4)&&std::signbit(*first),"First zero expires chronologically");
        }
    }
    // A very large window is an option, not a requirement to allocate its
    // full size or to form index+window before the first genuine search.
    for(std::size_t n:{std::size_t{0},std::size_t{1}}) {
        SpectralProjectedGradientOptions o;o.nonmonotone_window=std::numeric_limits<std::size_t>::max();
        o.maximum_iterations=n;o.maximum_evaluations=n+1;o.use_spectral_step=false;
        std::size_t calls=0;
        const auto f=[&](const Vector& x){++calls;return ObjectiveEvaluation{x(0),Vector::Ones(1)};};
        const auto fit=solve_spectral_projected_gradient(f,Vector::Zero(1),Vector{},Vector{},o);
        require(fit.status==NumericalStatus::max_iterations&&fit.evaluations==n+1&&calls==n+1&&fit.iterations==n&&
                fit.solution(0)==-static_cast<double>(n)&&fit.stationarity_residual==1.,"Huge history option respects no/one-work cap");
    }
}
void paired_spectral_comparison() {
    constexpr Eigen::Index n = 64;
    Vector weights(n), target(n), lower=Vector::Constant(n,-1.), upper=Vector::Constant(n,1.);
    for (Eigen::Index i=0;i<n;++i) {
        weights(i)=std::pow(100.,static_cast<double>(i)/static_cast<double>(n-1));
        target(i)=1.8*std::sin(.41*static_cast<double>(i));
    }
    const Vector expected=target.cwiseMax(lower).cwiseMin(upper);
    const Vector gstar=weights.cwiseProduct(expected-target);
    // Same physical quadratic minus its analytically known constrained
    // minimum, avoiding a positive objective offset that hides tiny decrease.
    const auto objective=[&](const Vector& x) {
        require((x.array()>=lower.array()).all()&&(x.array()<=upper.array()).all(),
                "Paired benchmark callbacks stay feasible");
        const Vector d=x-expected, Hd=weights.cwiseProduct(d),g=Hd+gstar;
        return ObjectiveEvaluation{.5*d.dot(Hd)+gstar.dot(d),g};
    };
    SpectralProjectedGradientOptions o;o.initial_step=.01;o.maximum_iterations=10000;o.maximum_evaluations=100000;
    const auto spectral=solve_spectral_projected_gradient(objective,Vector::Zero(n),lower,upper,o);
    verify(spectral,objective(spectral.solution),lower,upper,o,spectral.evaluations);
    o.use_spectral_step=false;
    const auto fixed=solve_spectral_projected_gradient(objective,Vector::Zero(n),lower,upper,o);
    verify(fixed,objective(fixed.solution),lower,upper,o,fixed.evaluations);
    require((spectral.solution-expected).norm()<2e-8 && (fixed.solution-expected).norm()<2e-8 &&
                spectral.evaluations<fixed.evaluations/2,
            "Same analytic active box and KKT criterion: spectral updates reduce callbacks vs stable fixed step");
}
void differentiation_callback_rejections() {
    struct Run {
        SpectralProjectedGradientResult result;
        std::vector<double> trace;
        std::size_t invalid{0};
    };
    const auto same_scalar = [](double a, double b) {
        return std::memcmp(&a, &b, sizeof(double)) == 0;
    };
    const auto same_vector = [](const Vector& a, const Vector& b) {
        return a.size() == b.size() &&
               (a.size() == 0 || std::memcmp(a.data(), b.data(),
                    static_cast<std::size_t>(a.size()) * sizeof(double)) == 0);
    };
    const auto same = [&](const Run& a, const Run& b) {
        const auto& x = a.result;
        const auto& y = b.result;
        return a.trace == b.trace && a.invalid == b.invalid &&
               x.status == y.status && x.iterations == y.iterations &&
               x.evaluations == y.evaluations &&
               x.spectral_updates == y.spectral_updates &&
               x.skipped_spectral_updates == y.skipped_spectral_updates &&
               same_scalar(x.objective, y.objective) &&
               same_scalar(x.stationarity_residual, y.stationarity_residual) &&
               same_vector(x.solution, y.solution) &&
               same_vector(x.gradient, y.gradient) &&
               same_vector(x.lower_multipliers, y.lower_multipliers) &&
               same_vector(x.upper_multipliers, y.upper_multipliers);
    };
    enum class Derivative { analytical, numerical, joint };
    enum class Rejection { typed, returned_nonfinite, domain_error };
    for (bool square_root : {false, true}) {
        const double target = square_root ? 0.25 : 0.2;
        for (auto method : {Derivative::analytical, Derivative::numerical, Derivative::joint}) {
            for (int mode = 0; mode < 5; ++mode) {
                const auto run = [&](Rejection rejection) {
                    Run out;
                    DifferentiableVectorMap map;
                    const auto value = [&](const Vector& x) -> Vector {
                        return Vector::Constant(1, square_root ? std::sqrt(x(0)) - 0.5
                                                              : std::log(x(0) / target));
                    };
                    const auto jacobian = [&](const Vector& x) -> Matrix {
                        return Matrix::Constant(1, 1, square_root ? 0.5 / std::sqrt(x(0))
                                                                : 1.0 / x(0));
                    };
                    map.value = value;
                    if (method == Derivative::analytical)
                        map.jacobian = jacobian;
                    if (method == Derivative::joint)
                        map.value_and_jacobian = [&](const Vector& x) {
                            return ValueJacobian{value(x), jacobian(x)};
                        };
                    const auto objective = [&](const Vector& x) -> ObjectiveEvaluation {
                        out.trace.push_back(x(0));
                        require(x(0) >= 0.0 && x(0) <= 5.0, "SPG objective respects its box");
                        try {
                            const auto evaluation = evaluate_jacobian(map, x);
                            return {0.5 * evaluation.value.squaredNorm(),
                                    evaluation.jacobian.transpose() * evaluation.value};
                        } catch (const NonfiniteEvaluation&) {
                            ++out.invalid;
                            if (rejection == Rejection::typed)
                                throw;
                            if (rejection == Rejection::domain_error)
                                throw std::domain_error("Converted numerical failure");
                            return {std::numeric_limits<double>::quiet_NaN(), Vector::Zero(1)};
                        }
                    };
                    SpectralProjectedGradientOptions options;
                    options.initial_step = square_root ? 10.0 : 1.0;
                    if (mode == 2)
                        options.maximum_evaluations = 2;
                    if (mode == 3)
                        options.maximum_line_search_trials = 1;
                    const double initial = mode == 1 ? 0.0 : mode == 4 ? target : 1.0;
                    out.result = solve_spectral_projected_gradient(
                        objective, Vector::Constant(1, initial), Vector::Zero(1),
                        Vector::Constant(1, 5.0), options);
                    return out;
                };
                // Independent explicit adapters to the already supported
                // returned-nonfinite and domain-error protocols are the
                // exact reference for the library's typed nonfinite error.
                const auto reference = run(Rejection::returned_nonfinite);
                const auto domain = run(Rejection::domain_error);
                require(same(reference, domain), "Existing numerical rejection protocols agree");
                const auto typed = run(Rejection::typed);
                require(same(typed, reference),
                        "Jacobian helper's typed nonfinite errors preserve rejection and solver trace");
                const auto& result = typed.result;
                if (mode == 0)
                    require(result.complete() && std::abs(result.solution(0) - target) < 1e-8 &&
                                typed.invalid > 0,
                            "Ordinary open-domain objective reaches its independent interior minimum");
                if (mode == 1)
                    require(result.status == NumericalStatus::numerical_failure &&
                                result.evaluations == 1 && result.solution(0) == 0.0 &&
                                result.gradient.size() == 0 && std::isnan(result.objective),
                            "Typed invalid initial point is not a successful evaluation");
                if (mode == 2 || mode == 3)
                    require(result.status == (mode == 2 ? NumericalStatus::max_iterations
                                                        : NumericalStatus::numerical_failure) &&
                                result.evaluations == 2 && result.iterations == 0 &&
                                result.solution(0) == 1.0,
                            "Typed failed trial consumes the real budget and preserves accepted point");
                if (mode == 4)
                    require(result.complete() && result.evaluations == 1 && result.iterations == 0 &&
                                result.solution(0) == target && typed.invalid == 0,
                            "Valid stationary helper evaluation remains unchanged");
            }
        }
    }

    // Shape/argument errors are not recoverable numerical failures, even
    // when the error comes from the same public differentiation helper.
    const auto malformed = [](const Vector& x) -> ObjectiveEvaluation {
        DifferentiableVectorMap map;
        map.value = [](const Vector&) { return Vector::Ones(1); };
        map.jacobian = [](const Vector&) { return Matrix::Ones(2, 1); };
        const auto evaluation = evaluate_jacobian(map, x);
        return {0.5 * evaluation.value.squaredNorm(),
                evaluation.jacobian.transpose() * evaluation.value};
    };
    invalid([&] {
        solve_spectral_projected_gradient(malformed, Vector::Ones(1), Vector{}, Vector{});
    });
    invalid([&] {
        solve_spectral_projected_gradient([](const Vector&) -> ObjectiveEvaluation {
            throw std::invalid_argument("Unrelated invalid argument");
        }, Vector::Ones(1), Vector{}, Vector{});
    });
}

}
int main(){active_and_fixed();ill_scaling_and_range();status_and_domain();nonlinear_and_analytic_family();paired_spectral_comparison();differentiation_callback_rejections();nonmonotone_history_chronology();terminal_projection_stall_range();}
