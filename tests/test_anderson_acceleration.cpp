#include <control_library/anderson_acceleration.hpp>

#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <iostream>

using namespace control_library;
namespace {
void require(bool b,const char* why) { if(!b)throw std::runtime_error(why); }
template<class F> void invalid(F fn) {
    try{fn();}catch(const std::invalid_argument&){return;}
    throw std::runtime_error("Invalid Anderson problem accepted");
}
Vector one(double x) {return Vector::Constant(1,x);}
void verify(const AndersonAccelerationResult& r,const Vector& actual,
            const AndersonAccelerationOptions& o,std::size_t calls) {
    require(r.complete()&&r.solution.allFinite()&&r.map_value.allFinite()&&
        (r.map_value.array()==actual.array()).all()&&
        (r.residual.array()==(actual-r.solution).array()).all()&&calls==r.evaluations&&
        r.evaluations<=o.maximum_evaluations&&r.iterations<=o.maximum_iterations&&
        r.iterations==r.picard_steps+r.accelerated_steps,
        "Direct accepted map and actual budgets");
    for(Eigen::Index i=0;i<actual.size();++i) {
        const long double scale=o.residual_scales.size()==0?1.L:o.residual_scales(i);
        const long double residual=std::abs(static_cast<long double>(actual(i))-r.solution(i));
        require(residual<=static_cast<long double>(o.residual_tolerance)*scale,
                "Independent physical fixed-point residual");
    }
}
void scalar_and_rank() {
    AndersonAccelerationOptions o;
    std::size_t calls=0;
    const auto cosine=[&](const Vector& x){++calls;return one(std::cos(x(0)));};
    auto r=solve_fixed_point_anderson(cosine,one(.5),o);
    auto actual=cosine(r.solution);verify(r,actual,o,calls-1);
    require(std::abs(r.solution(0)-.7390851332151607)<1e-10&&r.accelerated_steps>0,
            "Analytical cosine fixed point and accelerated updates");
    const auto acalls=r.evaluations;
    calls=0;o.history_depth=0;
    r=solve_fixed_point_anderson(cosine,one(.5),o);
    actual=cosine(r.solution);verify(r,actual,o,calls-1);
    require(r.factorizations==0&&r.accelerated_steps==0&&r.evaluations>acalls,
            "Same stopping criterion with safeguarded Picard baseline");
    o={};o.history_depth=4;calls=0;
    const auto dependent=[&](const Vector& x){++calls;return Vector::Constant(x.size(),std::cos(x(0)));};
    r=solve_fixed_point_anderson(dependent,Vector::Constant(4,.5),o);
    actual=dependent(r.solution);verify(r,actual,o,calls-1);
    require(r.rank_deficient_histories>0&&r.factorizations>0&&
        (r.solution-Vector::Constant(4,.7390851332151607)).norm()<2e-10,
        "Dependent residual-history columns, retained SVD rank; no normal equations");
}
void globalization_and_budget() {
    AndersonAccelerationOptions o;
    std::size_t calls=0,bad=0;
    // Near initial points the secant extrapolates to x=10, outside the
    // allowable domain. The true continuous piecewise-linear root is 2.
    const auto domain=[&](const Vector& x){
        ++calls;const double t=x(0);
        if(t>2.5||t<0.){++bad;throw std::domain_error("domain");}
        return one(t+(t<=1.?1.-.1*t:.9*(2.-t)));
    };
    auto r=solve_fixed_point_anderson(domain,one(0.),o);
    auto actual=domain(r.solution);verify(r,actual,o,calls-1);
    require(bad>0&&r.rejected_accelerations>0&&r.restarts>0&&r.rejected_evaluations>0&&
        std::abs(r.solution(0)-2.)<1e-10,"Out-of-domain accelerated trial restarted");
    calls=bad=0;
    const auto nonfinite=[&](const Vector& x){
        ++calls;if(x(0)>=.8){++bad;return one(std::numeric_limits<double>::quiet_NaN());}
        return one(1.-x(0));};
    r=solve_fixed_point_anderson(nonfinite,one(0.),o);
    actual=nonfinite(r.solution);verify(r,actual,o,calls-1);
    require(bad==1&&r.solution(0)==.5&&r.picard_steps==1&&r.rejected_evaluations==1,
        "Nonfinite Picard trial recovered by damping backtracking");
    calls=0;
    const auto finite_bad=[&](const Vector& x){
        ++calls;const double t=x(0);return one(t+(t<=1.?1.-.1*t:.9*(2.-t)));};
    r=solve_fixed_point_anderson(finite_bad,one(0.),o);
    actual=finite_bad(r.solution);verify(r,actual,o,calls-1);
    require(r.rejected_accelerations>0&&r.solution(0)==2.,
        "Finite but residual-increasing accelerated trial rejected");
    calls=0;o.coefficient_limit=1.;
    r=solve_fixed_point_anderson(finite_bad,one(0.),o);
    actual=finite_bad(r.solution);verify(r,actual,o,calls-1);
    require(r.rejected_accelerations>0&&std::abs(r.solution(0)-2.)<1e-10,
        "Oversized multisecant coefficients rejected");
    o={};
    const auto diverging=[](const Vector& x){return one(2.*x(0)+1.);};
    r=solve_fixed_point_anderson(diverging,one(0.),o);
    require(!r.complete()&&r.status==NumericalStatus::tolerance_not_met&&
        r.solution(0)==0.&&r.residual(0)==1.&&r.iterations==0,
        "Divergent Picard mapping not falsely reported a fixed point");
    o.maximum_evaluations=1;calls=0;
    const auto shift=[&](const Vector& x){++calls;return one(x(0)+1.);};
    r=solve_fixed_point_anderson(shift,one(0.),o);
    require(!r.complete()&&r.status==NumericalStatus::max_iterations&&calls==1&&r.evaluations==1,
        "Map-call budget includes the initial evaluation");
    o={};o.maximum_evaluations=2;calls=bad=0;
    r=solve_fixed_point_anderson(nonfinite,one(0.),o);
    require(!r.complete()&&r.status==NumericalStatus::max_iterations&&calls==2&&bad==1&&r.rejected_evaluations==1,
        "Failed callback consumes budget; no unbudgeted fallback call");
    o={};o.acceptance_factor=.5;o.maximum_evaluations=3;calls=0;
    // At the second point the least-squares coefficient is zero because
    // F_1 is orthogonal to F_1-F_0. Anderson and Picard propose the same
    // point: its decrease is valid for Picard but not the stricter
    // acceleration rule. The cached call must remain usable at the budget.
    const auto reused=[&](const Vector& x){
        ++calls;
        Vector f(2);
        if(x(0)==0.)f<<1.,2.;
        else if(x(0)==1.)f<<1.,0.;
        else f<<.75,0.;
        return Vector(x+f);
    };
    r=solve_fixed_point_anderson(reused,Vector::Zero(2),o);
    require(!r.complete()&&r.status==NumericalStatus::max_iterations&&r.evaluations==3&&
        calls==3&&r.iterations==2&&r.picard_steps==2&&r.rejected_accelerations==1&&
        r.solution(0)==2.&&r.solution(1)==2.&&r.scaled_residual_norm==.75,
        "Reuse strict acceleration rejection when the same Picard candidate decreases");

    o={};o.maximum_iterations=0;
    r=solve_fixed_point_anderson([](const Vector& x){return x;},one(2.),o);
    require(r.complete()&&r.iterations==0&&r.evaluations==1,"Initial fixed point at zero iteration budget");
    r=solve_fixed_point_anderson(shift,one(0.),o);
    require(!r.complete()&&r.status==NumericalStatus::max_iterations&&r.iterations==0,
        "Nonzero residual at zero iteration budget");
    o={};r=solve_fixed_point_anderson([](const Vector&)->Vector{
        throw NonfiniteEvaluation("initial");},one(0.),o);
    require(!r.complete()&&r.status==NumericalStatus::numerical_failure&&r.map_value.size()==0&&
        r.evaluations==1,"Invalid initial map is numerical failure");
}
void range_and_validation() {
    const double huge=std::numeric_limits<double>::max();
    const double tiny=std::numeric_limits<double>::denorm_min();
    AndersonAccelerationOptions o;
    const auto opposite=[](const Vector& x){return Vector(-x);};
    o.maximum_iterations=0;
    auto r=solve_fixed_point_anderson(opposite,one(huge),o);
    require(!r.complete()&&std::isinf(r.scaled_residual_norm)&&std::isinf(r.residual(0)),
        "An overflowing original residual is not a root");
    o.maximum_iterations=10;o.damping=.5;
    r=solve_fixed_point_anderson(opposite,one(huge),o);
    require(r.complete()&&r.solution(0)==0.&&r.iterations==1,
        "Convex relaxation avoids overflowing residual subtraction");
    o={};o.maximum_iterations=2;o.history_depth=0;o.residual_tolerance=1e-20;
    // The first actual residual decreases from 1+2^-54 to 1, but both
    // double subtractions round to 1. This must not stall Picard.
    const auto rounded_tie=[](const Vector& x){return one(x(0)<0.?1.:2.);};
    r=solve_fixed_point_anderson(rounded_tie,one(-std::scalbn(1.,-54)),o);
    require(r.complete()&&r.solution(0)==2.&&r.iterations==2,
        "Exact physical merit detects progress hidden by rounded infinity-norm tie");
    o={};o.maximum_iterations=0;o.residual_tolerance=1.;
    const auto constant=[](const Vector&){return one(1.);};
    r=solve_fixed_point_anderson(constant,one(-std::scalbn(1.,-54)),o);
    require(!r.complete()&&r.residual(0)==1.&&r.scaled_residual_norm==1.,
        "Exact represented residual greater than rounded tolerance is not success");
    o.residual_scales=one(.75);o.residual_tolerance=tiny;
    r=solve_fixed_point_anderson([&](const Vector&){return one(tiny);},one(0.),o);
    require(!r.complete()&&r.scaled_residual_norm==tiny,
        "Exact subnormal tolerance-scale product avoids rounded-ratio false success");

    Vector target(2);target<<std::scalbn(1.,900),-std::scalbn(1.,-900);
    const auto mixed=[&](const Vector& x){return Vector(target+.75*(x-target));};
    o={};o.residual_scales=target.cwiseAbs();
    r=solve_fixed_point_anderson(mixed,Vector::Zero(2),o);
    verify(r,mixed(r.solution),o,r.evaluations);
    require((r.solution-target).cwiseQuotient(o.residual_scales).cwiseAbs().maxCoeff()<1e-9,
        "Mixed physical units across 1800 binary exponents");
    o={};o.residual_scales=one(std::scalbn(1.,-900));
    const auto large=[&](const Vector&){return one(std::scalbn(1.,900));};
    r=solve_fixed_point_anderson(large,one(0.),o);
    require(r.complete()&&r.iterations==1&&r.solution(0)==std::scalbn(1.,900),
        "Overflowing scaled residual ratio can still reach a physical fixed point");

    o={};invalid([&]{solve_fixed_point_anderson({},one(0.),o);});
    invalid([&]{solve_fixed_point_anderson(constant,Vector{},o);});
    invalid([&]{solve_fixed_point_anderson([](const Vector&){return Vector::Zero(2);},one(0.),o);});
    o.maximum_evaluations=0;invalid([&]{solve_fixed_point_anderson(constant,one(0.),o);});
    o={};o.maximum_backtracking_trials=0;invalid([&]{solve_fixed_point_anderson(constant,one(0.),o);});
    o={};o.residual_scales=one(0.);invalid([&]{solve_fixed_point_anderson(constant,one(0.),o);});
    o={};o.damping=1.01;invalid([&]{solve_fixed_point_anderson(constant,one(0.),o);});
    o={};o.acceptance_factor=0.;invalid([&]{solve_fixed_point_anderson(constant,one(0.),o);});
    o={};o.rank_tolerance=1.;invalid([&]{solve_fixed_point_anderson(constant,one(0.),o);});
    o={};o.coefficient_limit=std::numeric_limits<double>::infinity();
    invalid([&]{solve_fixed_point_anderson(constant,one(0.),o);});
}
void identical_operand_norm_ties() {
    AndersonAccelerationOptions o;o.maximum_iterations=0;
    const Eigen::Index n=64;
    const double huge=std::numeric_limits<double>::max();
    const double tiny=std::numeric_limits<double>::denorm_min();
    Vector x(n);for(Eigen::Index i=0;i<n;++i)x(i)=i%2?huge:-huge;
    const auto opposite=[](const Vector& v){return Vector(-v);};
    auto r=solve_fixed_point_anderson(opposite,x,o);
    require(!r.complete()&&r.status==NumericalStatus::max_iterations&&r.evaluations==1&&
        std::isinf(r.scaled_residual_norm)&&r.solution==x,"Equal unordered overflowing residual operands remain non-root");
    for(Eigen::Index i=0;i<n;++i)x(i)=i%2?tiny:-tiny;
    o.residual_scales=Vector::Constant(n,.75);o.residual_tolerance=tiny;
    r=solve_fixed_point_anderson(opposite,x,o);
    require(!r.complete()&&r.status==NumericalStatus::max_iterations&&r.evaluations==1&&
        r.scaled_residual_norm>tiny,"Subnormal equal operand norm ties retain physical bound");
    // Sign-reversed and identical pairs in one complete fixed-point solve.
    Vector target(n);for(Eigen::Index i=0;i<n;++i){x(i)=i%2?1.:0.;target(i)=i%2?0.:1.;}
    o={};o.history_depth=0;std::size_t calls=0;
    r=solve_fixed_point_anderson([&](const Vector&){++calls;return target;},x,o);
    verify(r,target,o,calls);
    require(r.iterations==1&&calls==2&&r.solution==target,"Unordered equal residual pairs preserve callback chronology");
    // The following two rounded norm quotients are equal, but their exact
    // differences are not. The larger original norm must still be selected,
    // so the subsequent exact decrease from 1+2^-54 to 1 is accepted.
    x.resize(2);x<<0.,-0x1p-54;o={};o.history_depth=0;o.maximum_iterations=2;o.residual_tolerance=1e-20;
    calls=0;const auto map=[&](const Vector&v){++calls;return Vector::Constant(2,v(0)==0.?1.:2.);};
    r=solve_fixed_point_anderson(map,x,o);
    require(r.complete()&&r.solution==Vector::Constant(2,2.)&&r.iterations==2&&calls==3,
        "Different operands with rounded equal merit still require exact ordering");
}
void affine_family() {
    std::mt19937 engine(19);
    std::uniform_real_distribution<double> random(-1.,1.);
    double worst=0.,maxres=0.;std::size_t a_total=0,p_total=0;
    for(int k=0;k<128;++k) {
        const Eigen::Index n=3+k%14;
        Matrix A(n,n);Vector target(n),initial(n);
        for(Eigen::Index i=0;i<n;++i) {
            for(Eigen::Index j=0;j<n;++j)A(i,j)=random(engine);
            const double contraction=.94-.003*(k%17);
            A.row(i)*=contraction/A.row(i).cwiseAbs().sum();
            target(i)=random(engine);initial(i)=random(engine);
        }
        AndersonAccelerationOptions o;o.residual_tolerance=1e-11;
        std::size_t calls=0;
        const auto map=[&](const Vector& x){++calls;return Vector(target+A*(x-target));};
        auto r=solve_fixed_point_anderson(map,initial,o);
        auto actual=map(r.solution);verify(r,actual,o,calls-1);
        const double err=(r.solution-target).cwiseAbs().maxCoeff();
        require(err<=o.residual_tolerance/(1.-A.cwiseAbs().rowwise().sum().maxCoeff())+1e-14,
            "Analytic affine contraction error bound");
        worst=std::max(worst,err);maxres=std::max(maxres,r.scaled_residual_norm);a_total+=r.evaluations;
        calls=0;o.history_depth=0;
        r=solve_fixed_point_anderson(map,initial,o);
        actual=map(r.solution);verify(r,actual,o,calls-1);p_total+=r.evaluations;
    }
    std::cout<<"128 paired affine contractions: worst true error="<<worst
        <<" max residual="<<maxres<<" Anderson calls="<<a_total<<" Picard calls="<<p_total<<'\n';
}
void mixed_scale_family() {
    std::mt19937 engine(91);
    std::uniform_real_distribution<double> random(-1.,1.);
    double worst=0.,maxres=0.;std::size_t accelerated_calls=0;
    for(int k=0;k<128;++k) {
        const Eigen::Index n=3+k%14;
        Matrix A(n,n);Vector target(n),initial(n),scales(n);
        for(Eigen::Index i=0;i<n;++i) {
            for(Eigen::Index j=0;j<n;++j)A(i,j)=random(engine);
            A.row(i)*=.82/A.row(i).cwiseAbs().sum();
            target(i)=random(engine);initial(i)=random(engine);
            const int exponent=-900+static_cast<int>(1800*i/(n-1));
            scales(i)=std::scalbn(1.,exponent);
        }
        AndersonAccelerationOptions o;o.residual_scales=scales;o.residual_tolerance=1e-11;
        o.damping=.5+.1*(k%6);o.acceptance_factor=.9+.025*(k%5);
        std::size_t calls=0;
        const auto map=[&](const Vector& x){
            ++calls;
            const Vector normalized=target+A*(x.cwiseQuotient(scales)-target);
            return Vector(normalized.cwiseProduct(scales));
        };
        auto r=solve_fixed_point_anderson(map,initial.cwiseProduct(scales),o);
        auto actual=map(r.solution);verify(r,actual,o,calls-1);
        const double err=(r.solution.cwiseQuotient(scales)-target).cwiseAbs().maxCoeff();
        require(err<o.residual_tolerance/(1.-.82)+1e-14,
            "Analytical affine contraction in disparate physical units");
        worst=std::max(worst,err);maxres=std::max(maxres,r.scaled_residual_norm);
        accelerated_calls+=r.evaluations;
    }
    std::cout<<"128 disparate-unit affine contractions: worst normalized true error="<<worst
        <<" max residual="<<maxres<<" Anderson calls="<<accelerated_calls<<'\n';
}
}
int main() {
    scalar_and_rank();globalization_and_budget();range_and_validation();identical_operand_norm_ties();affine_family();mixed_scale_family();
    return 0;
}
