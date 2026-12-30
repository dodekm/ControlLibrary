#include <control_library/l1_proximal_gradient.hpp>

#include <cmath>
#include <cfenv>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace control_library;

namespace {
constexpr double inf=std::numeric_limits<double>::infinity();
void require(bool condition,const char* message){if(!condition)throw std::runtime_error(message);}
template<class F> void invalid(F fn){try{fn();}catch(const std::invalid_argument&){return;}throw std::runtime_error("Invalid L1 proximal problem accepted");}
void verify(const L1ProximalGradientResult& fit,const ObjectiveEvaluation& e,const Vector& lambda,
            const L1ProximalGradientOptions& o,std::size_t calls) {
    require(fit.complete()&&fit.solution.allFinite()&&fit.smooth_gradient.allFinite()&&
                fit.smooth_objective==e.value&&(fit.smooth_gradient.array()==e.gradient.array()).all()&&
                fit.evaluations==calls&&fit.evaluations<=o.maximum_evaluations&&fit.iterations<=o.maximum_iterations&&
                fit.stationarity_residual<=o.stationarity_tolerance,
            "Result has actual accepted smooth value/gradient and budgeted composite certificate");
    require((fit.smooth_gradient+fit.penalty_subgradient).cwiseAbs().maxCoeff()<=o.stationarity_tolerance,
            "Independent original-coordinate L1 stationarity residual");
    for(Eigen::Index i=0;i<lambda.size();++i){
        const double x=fit.solution(i),z=fit.penalty_subgradient(i);
        require(x>0.?z==lambda(i):(x<0.?z==-lambda(i):std::abs(z)<=lambda(i)),
                "Independent weighted L1 subgradient membership");
    }
}
void analytic_weighted_and_uniform() {
    Vector weights(6),target(6),lambda(6),x0(6),expected(6);
    weights<<2.,4.,.5,8.,1.,16.;target<<2.,-2.,.3,-.01,5.,0.;lambda<<1.,2.,1.,1.,0.,0.;
    x0<<-3.,4.,-1.,2.,-2.,7.;expected<<1.5,-1.5,0.,0.,5.,0.;
    const auto smooth=[&](const Vector& x){Vector d=x-target,g=weights.cwiseProduct(d);return ObjectiveEvaluation{.5*d.dot(g),g};};
    L1ProximalGradientOptions o;o.inverse_hessian_diagonal=weights.cwiseInverse();
    std::size_t calls=0;
    auto fit=solve_l1_proximal_gradient([&](const Vector& x){++calls;return smooth(x);},x0,lambda,o);
    verify(fit,smooth(fit.solution),lambda,o,calls);
    require((fit.solution-expected).norm()<1e-13&&fit.solution(2)==0.&&fit.solution(3)==0.&&fit.iterations==1&&fit.evaluations==2,
            "Independent diagonal weighted soft-threshold oracle, including unpenalized and exact zero coordinates");
    require(std::abs(fit.objective-(smooth(expected).value+lambda.dot(expected.cwiseAbs())))<1e-13,
            "Reported composite objective includes weighted penalty");
    weights.setOnes();const double uniform=.5;
    expected=(target.cwiseAbs().array()-uniform).max(0.).matrix().cwiseProduct(target.array().sign().matrix());
    fit=solve_l1_proximal_gradient(smooth,x0,uniform);
    verify(fit,smooth(fit.solution),Vector::Constant(6,uniform),{},fit.evaluations);
    require((fit.solution-expected).norm()<1e-13,"Uniform penalty overload agrees with analytical shrinkage");
}
void coupled_sparse_and_nonlinear() {
    Matrix H(4,4);H<<4.,1.,.2,.3,1.,3.,.5,.1,.2,.5,2.,.4,.3,.1,.4,3.;
    Vector target(4),lambda(4),gstar(4),x0(4);target<<1.,0.,-2.,0.;lambda<<.2,.4,.3,.6;gstar<<-.2,.1,.3,-.2;x0<<-3.,4.,2.,-1.;
    auto smooth=[&](const Vector& x){Vector d=x-target,g=H*d+gstar;return ObjectiveEvaluation{.5*d.dot(H*d)+gstar.dot(d),g};};
    L1ProximalGradientOptions o;auto fit=solve_l1_proximal_gradient(smooth,x0,lambda,o);
    verify(fit,smooth(fit.solution),lambda,o,fit.evaluations);
    require((fit.solution-target).norm()<1e-8&&fit.solution(1)==0.&&fit.solution(3)==0.,
            "Coupled SPD sparse optimum constructed independently by L1 KKT");
    Vector initial=Vector::Constant(1,.8);
    auto quartic=[](const Vector& x){double d=x(0)*x(0)-1.;return ObjectiveEvaluation{d*d,Vector::Constant(1,4.*x(0)*d)};};
    fit=solve_l1_proximal_gradient(quartic,initial,.1);
    verify(fit,quartic(fit.solution),Vector::Constant(1,.1),{},fit.evaluations);
    require(fit.solution(0)>.9&&fit.solution(0)<1.&&std::abs(4.*fit.solution(0)*(fit.solution(0)*fit.solution(0)-1.)+.1)<1e-8,
            "Smooth nonconvex local composite stationary point");
}
void range_and_exact_certificates() {
    const auto zero=[](const Vector& x){return ObjectiveEvaluation{0.,Vector::Zero(x.size())};};
    const double max=std::numeric_limits<double>::max();Vector x0=Vector::Constant(1,max);
    L1ProximalGradientOptions o;o.maximum_iterations=0;
    auto fit=solve_l1_proximal_gradient(zero,x0,2.,o);
    require(!fit.complete()&&fit.status==NumericalStatus::max_iterations&&std::isinf(fit.l1_penalty)&&
                std::isinf(fit.objective)&&fit.stationarity_residual==2.,"Composite objective range does not imply stationarity");
    const auto negative_constant=[=](const Vector& x){return ObjectiveEvaluation{-max,Vector::Zero(x.size())};};
    fit=solve_l1_proximal_gradient(negative_constant,x0,1.5,o);
    require(std::isinf(fit.l1_penalty)&&fit.objective==.5*max,"Composite sum rounded once after cancellation of an overflowing L1 penalty");
    o={};o.initial_step=max;o.maximum_step=max;fit=solve_l1_proximal_gradient(zero,x0,2.,o);
    require(fit.complete()&&fit.solution(0)==0.&&fit.objective==0.&&fit.iterations==1&&fit.skipped_spectral_updates==1,
            "Soft-threshold and composite Armijo resolve an entirely overflowing initial penalty");

    x0(0)=-std::scalbn(1.,100);const double small=std::scalbn(1.,-1000);
    o={};o.stationarity_tolerance=std::scalbn(1.,-1020);o.initial_step=std::scalbn(1.,100);o.maximum_step=o.initial_step;
    o.inverse_hessian_diagonal=Vector::Constant(1,std::scalbn(1.,1000));
    fit=solve_l1_proximal_gradient(zero,x0,small,o);
    require(fit.complete()&&fit.solution(0)==0.&&fit.iterations==1,"alpha*D overflow avoided in the exact threshold product");
    x0(0)=std::scalbn(1.,-200);const double huge=std::scalbn(1.,1000);
    o={};o.initial_step=std::scalbn(1.,-500);o.minimum_step=o.initial_step;
    o.inverse_hessian_diagonal=Vector::Constant(1,std::scalbn(1.,-700));
    fit=solve_l1_proximal_gradient(zero,x0,huge,o);
    require(fit.complete()&&fit.solution(0)==0.&&fit.iterations==1,"alpha*D underflow avoided in the exact threshold product");

    x0(0)=1.;const auto linear=[](const Vector& x){return ObjectiveEvaluation{x(0),Vector::Ones(1)};};
    o={};o.stationarity_tolerance=1.;o.maximum_iterations=0;
    fit=solve_l1_proximal_gradient(linear,x0,std::scalbn(1.,-60),o);
    require(!fit.complete()&&fit.status==NumericalStatus::max_iterations&&fit.stationarity_residual==1.,
            "Rounded subgradient equality does not certify an exact sum outside tolerance");
    x0(0)=1e20;o={};o.maximum_step=1.;
    fit=solve_l1_proximal_gradient(linear,x0,0.,o);
    require(!fit.complete()&&fit.status==NumericalStatus::tolerance_not_met&&fit.stationarity_residual==1.&&fit.evaluations==1,
            "Rounded zero proximal displacement at large coordinate is not stationarity");
}
// Under nearest rounding a valid one-ULP move can disappear when either
// alpha*D or gradient+penalty is rounded before the final proximal FMA.
// This is distinct from a genuinely rounded-away exact motion.
void terminal_represented_motion() {
    struct Case { double penalty,alpha,diagonal,max_multiplier;std::size_t trials,iterations,evaluations;
                  bool at_optimum,nearest_moves,all_modes_move; };
    const double half=0x1p-54,below=std::nextafter(half,0.),above=std::nextafter(half,1.);
    const double above2=std::nextafter(above,1.),onebelow=std::nextafter(1.,0.);
    const Case cases[]={
        {half,1.,half,1.,2,1,2,false,true,false}, // hidden penalty tail
        {0.,above,onebelow,1.,2,1,2,false,true,false}, // hidden scale tail
        {half,1.,below,1.,2,1,2,false,false,false},
        {half,1.,above,1.,2,1,2,false,true,false},
        {0.,1.,half,1.,2,1,2,false,false,false}, // exact midpoint, even x0
        {0.,1.,below,1.,2,1,2,false,false,false},
        {0.,1.,above,1.,2,1,2,false,true,false},
        {0.,half,onebelow,1.,2,1,2,false,false,false},
        {0.,above2,onebelow,1.,2,1,2,false,true,false},
        {0.,half,1.,1.,2,1,2,false,false,false}, // single correctly rounded FMA
        {0.,above,1.,1.,2,1,2,false,true,false},
        {half,1.,half,2.,2,1,2,false,true,true}, // ordinary growth remains available
        {0.,above,onebelow,2.,2,1,2,false,true,true},
        {half,1.,half,2.,1,1,2,false,true,false}, // last proposal, no room to grow
        {0.,above,onebelow,2.,1,1,2,false,true,false},
        {half,1.,half,1.,2,0,2,false,false,false},
        {half,1.,half,1.,2,1,1,false,false,false},
        {half,1.,half,1.,2,1,2,true,false,false},
        {half,1.,0x1p-53,1.,2,1,2,false,true,true}
    };
    struct Restore { int mode{std::fegetround()}; ~Restore(){std::fesetround(mode);} } restore;
    for(int mode:{FE_TONEAREST,FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}) {
        if(std::fesetround(mode)!=0)continue;
        for(int e:{-500,0,500})for(int sign:{-1,1})for(const auto& item:cases) {
            const double start=std::scalbn(double(sign),e),target=sign*std::scalbn(onebelow,e);
            const double H=std::scalbn(1.,53-e),x0=item.at_optimum?target:start;
            const bool scale_in_alpha=item.alpha!=1.;
            const double alpha=std::scalbn(item.alpha,scale_in_alpha?e:0);
            const double diagonal=std::scalbn(item.diagonal,scale_in_alpha?0:e);
            L1ProximalGradientOptions o;o.use_spectral_step=false;
            o.initial_step=o.minimum_step=alpha;o.maximum_step=alpha*item.max_multiplier;
            o.maximum_line_search_trials=item.trials;o.maximum_iterations=item.iterations;
            o.maximum_evaluations=item.evaluations;o.inverse_hessian_diagonal=Vector::Constant(1,diagonal);
            std::vector<double> points,gradients,values;
            // Strictly convex composite, unique exact minimizer at target.
            // At start in nearest mode g=sign, while true represented g+sgn*lambda
            // is strictly larger in magnitude when lambda=half.
            const auto smooth=[&](const Vector& x) {
                const double d=x(0)-target,g=std::fma(H,d,-sign*item.penalty);
                const double v=std::fma(-sign*item.penalty,d,.5*(H*d)*d);
                points.push_back(x(0));gradients.push_back(g);values.push_back(v);
                return ObjectiveEvaluation{v,Vector::Constant(1,g)};
            };
            const auto fit=solve_l1_proximal_gradient(smooth,Vector::Constant(1,x0),item.penalty,o);
            require(!points.empty()&&points.front()==x0&&fit.evaluations==points.size()&&
                    fit.spectral_updates==0&&fit.skipped_spectral_updates==0,
                    "Terminal replay preserves evaluation budgets and fixed-step policy");
            const bool budget=item.iterations==0||item.evaluations==1;
            const bool directed_moves=mode==FE_TOWARDZERO||(mode==FE_DOWNWARD&&sign>0)||
                                      (mode==FE_UPWARD&&sign<0);
            const bool moves=!budget&&!item.at_optimum&&
                (item.all_modes_move||(mode==FE_TONEAREST?item.nearest_moves:directed_moves));
            if(item.at_optimum||moves) {
                require(fit.complete()&&fit.solution(0)==target&&fit.stationarity_residual==0.&&
                        fit.smooth_gradient(0)==-sign*item.penalty&&fit.smooth_objective==0.&&
                        fit.penalty_subgradient(0)==sign*item.penalty,
                        "Exact terminal proximal movement reaches certified unique convex optimum");
                require(fit.iterations==(moves?1U:0U)&&fit.evaluations==(moves?2U:1U)&&points.back()==target,
                        "Recovered motion uses one original proposal and one new callback");
                if(moves)require(values.front()>values.back(),"Exact stationary target has smooth descent");
            } else {
                require(!fit.complete()&&fit.status==(budget?NumericalStatus::max_iterations:NumericalStatus::tolerance_not_met)&&
                        fit.solution(0)==x0&&fit.iterations==0&&fit.evaluations==1&&fit.stationarity_residual>o.stationarity_tolerance,
                        "Genuine no motion, directed or exhausted budget remains an honest refusal");
            }
            require(fit.smooth_gradient(0)==gradients.back()&&fit.smooth_objective==values.back(),
                    "Actual callback diagnostics are retained");
        }
    }
    require(std::fesetround(FE_TONEAREST)==0,"Nearest rounding supported");
    // Whole-target recovery only: if a different component already moves,
    // the original represented moving trial and chronology remain unchanged.
    Vector start(2),target(2),lambda(2);start<<1.,2.;target<<onebelow,1.;lambda<<half,0.;
    L1ProximalGradientOptions o;o.use_spectral_step=false;o.initial_step=o.minimum_step=o.maximum_step=1.;
    o.maximum_line_search_trials=1;o.maximum_evaluations=2;o.maximum_iterations=1;
    o.inverse_hessian_diagonal.resize(2);o.inverse_hessian_diagonal<<half,1.;
    std::vector<Vector> trace;
    const auto smooth=[&](const Vector& x){trace.push_back(x);const double d=x(0)-target(0),d1=x(1)-target(1);
        Vector g(2);g<<std::fma(0x1p53,d,-half),d1;
        return ObjectiveEvaluation{std::fma(-half,d,.5*(0x1p53*d)*d)+.5*d1*d1,g};};
    auto fit=solve_l1_proximal_gradient(smooth,start,lambda,o);
    require(!fit.complete()&&fit.status==NumericalStatus::max_iterations&&fit.iterations==1&&trace.size()==2&&
            fit.solution(0)==1.&&fit.solution(1)==1.&&trace.back()(0)==1.,
            "An already moving ordinary proposal is not replayed");
    // With the second component initially stationary, the whole fast target
    // is unchanged and terminal replay must recover only the valid first move.
    trace.clear();start(1)=target(1);
    fit=solve_l1_proximal_gradient(smooth,start,lambda,o);
    require(fit.complete()&&fit.iterations==1&&fit.evaluations==2&&trace.size()==2&&
            (fit.solution.array()==target.array()).all(),"Whole-target replay retains independent stationary coordinate");

    // Far-below-half-spacing vector, zero-component ambiguity, and a
    // smallest-subnormal coordinate. No extra callback or exception from
    // taking an integer exponent of zero; signed zero remains unchanged.
    const auto linear=[](const Vector& x) {
        Vector g=Vector::Zero(x.size());g(0)=1.;g(1)=-1.;
        return ObjectiveEvaluation{x(0)-x(1),g};
    };
    for(int n:{2,3,64}) {
        Vector far=Vector::Constant(n,0x1p60),p=Vector::Constant(n,.25);far(1)=-far(1);
        if(n==3){far(2)=-0.;p(2)=0.;}
        o.inverse_hessian_diagonal=Vector::Constant(n,.125);
        // All nonzero coordinates are far from any half-ULP motion.
        std::feclearexcept(FE_ALL_EXCEPT);
        const auto stalled=solve_l1_proximal_gradient(linear,far,p,o);
        require(stalled.status==NumericalStatus::tolerance_not_met&&stalled.evaluations==1&&stalled.iterations==0&&
                (stalled.solution.array()==far.array()).all()&&
                (n!=3||std::signbit(stalled.solution(2))),"Exact far-stall proof retains actual coordinates and signed zero");
        require((std::fetestexcept(FE_INVALID|FE_DIVBYZERO))==0,"Zero-safe integer displacement proof");
    }
    const double tiny=std::numeric_limits<double>::denorm_min();
    o.initial_step=o.minimum_step=o.maximum_step=tiny;o.stationarity_tolerance=tiny;
    o.inverse_hessian_diagonal=Vector::Constant(1,tiny);
    const auto small=[=](const Vector& x) {return ObjectiveEvaluation{2*tiny*x(0),Vector::Constant(1,2*tiny)};};
    const auto stalled=solve_l1_proximal_gradient(small,Vector::Constant(1,tiny),0.,o);
    require(stalled.status==NumericalStatus::tolerance_not_met&&stalled.evaluations==1&&stalled.solution(0)==tiny,
            "Exact subnormal far-below-half-spacing move remains a genuine stall");
}
void statuses_and_domains() {
    Vector initial=Vector::Constant(1,2.);std::size_t calls=0,rejected=0;
    const auto domain=[&](const Vector& x){++calls;if(x(0)<=0.){++rejected;throw std::domain_error("positive domain");}double d=x(0)-.2;return ObjectiveEvaluation{d*d,Vector::Constant(1,2.*d)};};
    L1ProximalGradientOptions o;o.inverse_hessian_diagonal=Vector::Constant(1,100.);
    auto fit=solve_l1_proximal_gradient(domain,initial,.1,o);auto actual=domain(fit.solution);
    verify(fit,actual,Vector::Constant(1,.1),o,calls-1);
    require(rejected>0&&std::abs(fit.solution(0)-.15)<1e-8,"Domain error causes proximal backtracking");
    const auto quadratic=[](const Vector& x){return ObjectiveEvaluation{x.squaredNorm(),2.*x};};
    o={};o.maximum_evaluations=1;fit=solve_l1_proximal_gradient(quadratic,initial,.1,o);
    require(fit.status==NumericalStatus::max_iterations&&fit.evaluations==1&&fit.iterations==0,"Exact callback budget");
    fit=solve_l1_proximal_gradient(quadratic,Vector::Zero(1),.1,o);
    require(fit.complete()&&fit.evaluations==1&&fit.iterations==0,"Initial verified sparse optimum uses one callback");
    o.maximum_evaluations=2;o.maximum_iterations=0;fit=solve_l1_proximal_gradient(quadratic,initial,.1,o);
    require(fit.status==NumericalStatus::max_iterations&&fit.evaluations==1,"Zero outer updates check initial stationarity only");
    o={};const auto nonfinite=[](const Vector& x){return ObjectiveEvaluation{std::numeric_limits<double>::quiet_NaN(),Vector::Zero(x.size())};};
    fit=solve_l1_proximal_gradient(nonfinite,initial,.1,o);
    require(fit.status==NumericalStatus::numerical_failure&&fit.evaluations==1&&std::isnan(fit.objective),"Nonfinite initial evaluation cannot indicate sparse success");
    const auto flat=[](const Vector& x){return ObjectiveEvaluation{1e20+x.squaredNorm(),2.*x};};
    fit=solve_l1_proximal_gradient(flat,initial,0.,o);
    require(fit.status==NumericalStatus::tolerance_not_met&&fit.iterations==0&&fit.stationarity_residual==4.,
            "Equal rounded composite objective and no penalty change cannot imply strict decrease");
    invalid([&]{solve_l1_proximal_gradient({},initial,.1);});invalid([&]{solve_l1_proximal_gradient(quadratic,Vector(),.1);});
    invalid([&]{solve_l1_proximal_gradient(quadratic,initial,-1.);});invalid([&]{solve_l1_proximal_gradient(quadratic,initial,inf);});
    invalid([&]{solve_l1_proximal_gradient(quadratic,initial,Vector::Zero(2));});invalid([&]{solve_l1_proximal_gradient(quadratic,initial,Vector::Constant(1,-1.));});
    invalid([&]{solve_l1_proximal_gradient([](const Vector&){return ObjectiveEvaluation{0.,Vector::Zero(2)};},initial,.1);});
    o.maximum_evaluations=0;invalid([&]{solve_l1_proximal_gradient(quadratic,initial,.1,o);});o={};o.initial_step=2.;o.maximum_step=1.;invalid([&]{solve_l1_proximal_gradient(quadratic,initial,.1,o);});
    o={};o.inverse_hessian_diagonal=Vector::Zero(1);invalid([&]{solve_l1_proximal_gradient(quadratic,initial,.1,o);});
    bool propagated=false;try{solve_l1_proximal_gradient([](const Vector&)->ObjectiveEvaluation{throw 7;},initial,.1);}catch(int i){propagated=i==7;}
    require(propagated,"Non-domain callback exceptions propagate");
}
void seeded_analytic_family() {
    for(int k=0;k<128;++k){
        const double angle=.037*(k+1);Matrix R(2,2);R<<std::cos(angle),-std::sin(angle),std::sin(angle),std::cos(angle);
        Vector d(2),target(2),gstar(2),lambda(2),x0(2);d<<.3+.1*(k%7),2.+.2*(k%9);Matrix H=R*d.asDiagonal()*R.transpose();H=.5*(H+H.transpose()).eval();
        target<<std::sin(2.*angle),std::cos(3.*angle);if(k%3==0)target(0)=0.;if(k%4==0)target(1)=0.;
        lambda<<.1+.05*(k%3),.2+.03*(k%5);for(Eigen::Index i=0;i<2;++i)gstar(i)=target(i)>0.?-lambda(i):(target(i)<0.?lambda(i):.25*lambda(i));
        x0<<4.*std::cos(angle),-3.*std::sin(angle);std::size_t calls=0;
        auto smooth=[&](const Vector& x){++calls;Vector e=x-target,g=H*e+gstar;return ObjectiveEvaluation{.5*e.dot(H*e)+gstar.dot(e),g};};
        L1ProximalGradientOptions o;auto fit=solve_l1_proximal_gradient(smooth,x0,lambda,o);auto actual=smooth(fit.solution);verify(fit,actual,lambda,o,calls-1);
        require((fit.solution-target).norm()<4e-8&&fit.spectral_updates+fit.skipped_spectral_updates==fit.iterations,
                "Rotated strictly convex sparse KKT analytical family");
        for(Eigen::Index i=0;i<2;++i)if(target(i)==0.)require(fit.solution(i)==0.,"Strictly inactive optimal coefficient is exactly zero");
    }
}
void paired_spectral_comparison() {
    constexpr Eigen::Index n=64;
    Vector weights(n), target(n), lambda(n), gstar(n);
    for (Eigen::Index i=0;i<n;++i) {
        const double index=static_cast<double>(i);
        weights(i)=std::pow(100.,index/static_cast<double>(n-1));
        target(i)=i%3==0?0.:1.8*std::sin(.41*index);
        lambda(i)=.1+.03*static_cast<double>(i%5);
        gstar(i)=target(i)>0.?-lambda(i):(target(i)<0.?lambda(i):.4*lambda(i));
    }
    const auto smooth=[&](const Vector& x) {
        const Vector d=x-target,Hd=weights.cwiseProduct(d),g=Hd+gstar;
        return ObjectiveEvaluation{.5*d.dot(Hd)+gstar.dot(d),g};
    };
    L1ProximalGradientOptions o;o.initial_step=.01;o.maximum_iterations=10000;o.maximum_evaluations=100000;
    const Vector initial=Vector::Constant(n,2.);
    const auto spectral=solve_l1_proximal_gradient(smooth,initial,lambda,o);
    verify(spectral,smooth(spectral.solution),lambda,o,spectral.evaluations);
    o.use_spectral_step=false;
    const auto fixed=solve_l1_proximal_gradient(smooth,initial,lambda,o);
    verify(fixed,smooth(fixed.solution),lambda,o,fixed.evaluations);
    require((spectral.solution-target).norm()<2e-8&&(fixed.solution-target).norm()<2e-8&&
                spectral.evaluations<fixed.evaluations/2,
            "Same analytic sparse optimum and KKT criterion: spectral updates reduce callbacks vs stable fixed step");
    for(Eigen::Index i=0;i<n;++i)if(target(i)==0.) {
        require(spectral.solution(i)==0.&&fixed.solution(i)==0.,"Matched comparison retains the same exact sparse support");
    }
}
}
int main(){analytic_weighted_and_uniform();coupled_sparse_and_nonlinear();range_and_exact_certificates();terminal_represented_motion();statuses_and_domains();seeded_analytic_family();paired_spectral_comparison();}
