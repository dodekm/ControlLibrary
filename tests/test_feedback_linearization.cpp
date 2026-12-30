#include <control_library/feedback_linearization.hpp>

#include <cfenv>
#include <cmath>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

using namespace control_library;
namespace {
int assertions=0;
void check(bool pass,const std::string& msg) {
    ++assertions;if(!pass)throw std::runtime_error(msg);
}
Vector vec(std::initializer_list<double> values) {
    Vector x(static_cast<Eigen::Index>(values.size()));Eigen::Index i=0;
    for(double value:values){x(i++)=value;}
    return x;
}
InputAffineSisoModel constant_fields(Vector f,Vector g,Vector h_gradient) {
    InputAffineSisoModel model;
    model.state_dimension=f.size();
    model.drift=[f](const Vector&){return f;};
    model.input_field=[g](const Vector&){return g;};
    model.output=[h_gradient](const Vector& x){return h_gradient.dot(x);};
    model.output_gradient=[h_gradient](const Vector&){return h_gradient;};
    return model;
}
void success(const FeedbackLinearizationResult& r,double u,const char* why) {
    check(r.complete()&&r.reason==FeedbackLinearizationReason::none,why);
    check(r.input==u&&r.unconstrained_input==u,r.message+" rounded input");
    check(r.decoupling_nonzero_exact&&r.decoupling_above_threshold&&r.quotient_checks<=8,
          "exact nonzero decoupling, bounded quotient checks");
}
void failure(const FeedbackLinearizationResult& r,FeedbackLinearizationReason reason,const char* why) {
    check(!r.complete()&&r.reason==reason,why);
    check(std::isnan(r.input),"no actionable input on failure");
}
FeedbackLinearizationOptions degree2() {
    FeedbackLinearizationOptions o;o.relative_degree=InputOutputRelativeDegree::two;return o;
}
void scalar_thermal() {
    // Smooth scalar educational normalized thermal-like dynamics:
    // xdot=-x^2+x*u, y=x, evaluated away from singular x=0.
    InputAffineSisoModel model;model.state_dimension=1;
    model.drift=[](const Vector& x){return vec({-x(0)*x(0)});};
    model.input_field=[](const Vector& x){return vec({x(0)});};
    model.output=[](const Vector& x){return x(0);};
    model.output_gradient=[](const Vector&){return vec({1.});};
    FeedbackLinearizationReference ref;ref.output=1.;
    auto r=feedback_linearization_track(model,vec({2.}),ref);
    success(r,1.5,"degree-one thermal tracking");
    check(r.output==2.&&r.lie_f_h==-4.&&r.lie_g_h==2.&&r.drift_lie==-4.&&
          r.decoupling_gain==2.&&r.virtual_input==-1.&&r.residual_exact_zero,
          "explicit scalar first Lie derivatives");
    r=input_output_feedback_linearize(model,vec({0.}),2.);
    failure(r,FeedbackLinearizationReason::decoupling_gain_too_small,"scalar singular decoupling");
    check(!r.decoupling_nonzero_exact&&r.lie_g_h==0.,"exact zero gain diagnostic");
    FeedbackLinearizationOptions o;o.maximum_input=1.;
    r=feedback_linearization_track(model,vec({2.}),ref,{},o);
    failure(r,FeedbackLinearizationReason::input_limit,"does not silently clip ideal input");
    check(r.unconstrained_input==1.5&&r.residual_exact_zero,"unconstrained diagnostic retained");
}
void second_degree() {
    // Generic smooth second-order laboratory model, scalar output position.
    InputAffineSisoModel model;model.state_dimension=2;
    model.drift=[](const Vector& x){return vec({x(1),-x(0)-x(1)*x(1)*x(1)});};
    model.input_field=[](const Vector& x){return vec({0.,1.+x(0)*x(0)});};
    model.output=[](const Vector& x){return x(0);};
    model.output_gradient=[](const Vector&){return vec({1.,0.});};
    model.lie_drift_gradient=[](const Vector&){return vec({0.,1.});};
    FeedbackLinearizationTrackingGains gains;gains.output_error_gain=2.;gains.output_rate_error_gain=3.;
    auto r=feedback_linearization_track(model,vec({1.,2.}),{},gains,degree2());
    success(r,.5,"degree-two laboratory tracking");
    check(r.first_input_lie_exact_zero&&r.lie_f_h==2.&&r.lie_g_h==0.&&r.drift_lie==-9.&&
          r.decoupling_gain==2.&&r.virtual_input==-8.&&r.residual_exact_zero,"explicit second Lie derivatives");

    // Nonlinear output h=x1^2. The gradient of L_f h=2*x1*x2
    // must contain both terms; using grad(h) alone is incorrect.
    model.drift=[](const Vector& x){return vec({x(1),-x(0)});};
    model.input_field=[](const Vector&){return vec({0.,1.});};
    model.output=[](const Vector& x){return x(0)*x(0);};
    model.output_gradient=[](const Vector& x){return vec({2.*x(0),0.});};
    model.lie_drift_gradient=[](const Vector& x){return vec({2.*x(1),2.*x(0)});};
    r=input_output_feedback_linearize(model,vec({2.,3.}),2.,degree2());
    success(r,-2.,"nonlinear output second Lie derivative");
    check(r.output==4.&&r.lie_f_h==12.&&r.first_input_lie_exact_zero&&r.drift_lie==10.&&
          r.decoupling_gain==4.&&r.residual_exact_zero,"nonlinear output exact known derivative values");
}

void scope_counterexamples() {
    InputAffineSisoModel model;model.state_dimension=2;
    model.drift=[](const Vector& x){return vec({x(1),0.});};
    model.input_field=[](const Vector& x){return vec({x(1),1.});};
    model.output=[](const Vector& x){return x(0);};
    model.output_gradient=[](const Vector&){return vec({1.,0.});};
    int grad_calls=0;
    model.lie_drift_gradient=[&](const Vector&){++grad_calls;return vec({0.,1.});};
    auto r=input_output_feedback_linearize(model,vec({0.,0.}),1.,degree2());
    success(r,1.,"pointwise degree-two algebra only");
    check(grad_calls==1,"one required second gradient callback");
    // Here actual ydot=x2*(1+u). For constant u=1, x2dot=1,
    // so the actual second output derivative is 2, not the formal v=1.
    // The pointwise algebraic check is not a structural relative-degree proof.
    check((1.+r.input)*r.input==2.&&r.virtual_input==1.,
          "pointwise fake-degree counterexample requires neighborhood assumption");
    r=input_output_feedback_linearize(model,vec({0.,1.}),1.,degree2());
    failure(r,FeedbackLinearizationReason::first_input_lie_nonzero,
            "pointwise Lg h=0 does not extend to neighboring states");
    check(grad_calls==1&&!r.first_input_lie_exact_zero&&r.lie_g_h==1.,
          "failed relative degree check does not evaluate second gradient");
    const double m=std::numeric_limits<double>::denorm_min();
    model.drift=[](const Vector& x){return vec({x(1),0.});};
    model.input_field=[](const Vector&){return vec({.5,1.});};
    model.output=[m](const Vector& x){return m*x(0);};
    model.output_gradient=[m](const Vector&){return vec({m,0.});};
    model.lie_drift_gradient=[&](const Vector&){++grad_calls;return vec({0.,m});};
    r=input_output_feedback_linearize(model,vec({0.,0.}),1.,degree2());
    failure(r,FeedbackLinearizationReason::first_input_lie_nonzero,
            "nonzero first input Lie derivative rounded to zero must not pass");
    check(r.lie_g_h==0.&&!r.first_input_lie_exact_zero&&grad_calls==1,
          "exact degree-two zero test below binary64 range");

    // y=x1 can follow a stabilizing output law while x2dot=x2 grows.
    // The pointwise method does NOT certify the internal/zero dynamics.
    model.drift=[](const Vector& x){return vec({0.,x(1)});};
    model.input_field=[](const Vector&){return vec({1.,0.});};
    model.output=[](const Vector& x){return x(0);};
    model.output_gradient=[](const Vector&){return vec({1.,0.});};
    model.lie_drift_gradient={};
    const Vector x=vec({1.,2.});
    r=feedback_linearization_track(model,x,{});
    success(r,-1.,"output tracking with unstable internal dynamics");
    check((model.drift(x)+model.input_field(x)*r.input)(1)==2.,
          "explicit zero-dynamics limitation");
}

void exact_range() {
    const double M=std::numeric_limits<double>::max(),m=std::numeric_limits<double>::denorm_min();
    auto model=constant_fields(vec({-.5}),vec({.5}),vec({m}));
    auto r=input_output_feedback_linearize(model,vec({0.}),0.);
    success(r,1.,"nonzero decoupling dot below binary64 range");
    check(r.decoupling_gain==0.&&r.decoupling_nonzero_exact&&r.residual_exact_zero,
          "nonzero represented exact gain can round to zero");
    FeedbackLinearizationOptions o;o.minimum_decoupling_gain=m;
    r=input_output_feedback_linearize(model,vec({0.}),0.,o);
    failure(r,FeedbackLinearizationReason::decoupling_gain_too_small,"exact small gain threshold");
    model=constant_fields(vec({0.,0.}),vec({1.,0x1p-54}),vec({1.,1.}));
    o.minimum_decoupling_gain=1.;
    r=input_output_feedback_linearize(model,vec({0.,0.}),1.,o);
    success(r,1.,"gain just above threshold rounded to same diagnostic");
    check(r.decoupling_gain==1.&&r.decoupling_above_threshold,"exact strict threshold");
    model=constant_fields(vec({0.,0.}),vec({1.,-0x1p-54}),vec({1.,1.}));
    r=input_output_feedback_linearize(model,vec({0.,0.}),1.,o);
    failure(r,FeedbackLinearizationReason::decoupling_gain_too_small,"gain just below threshold");
    model=constant_fields(vec({0.}),vec({1.-0x1p-52}),vec({1.+0x1p-52}));
    r=input_output_feedback_linearize(model,vec({0.}),1.,o);
    failure(r,FeedbackLinearizationReason::decoupling_gain_too_small,
            "exact product gain 1-2^-104 rounds to threshold but remains below");
    check(r.decoupling_gain==1.&&!r.decoupling_above_threshold,"product-threshold exact comparison");

    model=constant_fields(vec({2.,-2.,3.}),vec({2.,-2.,1.}),vec({M,M,1.}));
    r=input_output_feedback_linearize(model,Vector::Zero(3),4.);
    success(r,1.,"overflowing Lie dot products cancel");
    check(r.drift_lie==3.&&r.decoupling_gain==1.&&r.residual_exact_zero,
          "exact Lie cancellation");
    model=constant_fields(vec({0.,0.}),vec({1.,1.}),vec({M,M}));
    r=input_output_feedback_linearize(model,Vector::Zero(2),M);
    success(r,.5,"finite quotient despite unrepresentable decoupling diagnostic");
    check(std::isinf(r.decoupling_gain)&&r.residual_exact_zero,"huge decoupling diagnostic");
    model=constant_fields(vec({-M}),vec({2.}),vec({1.}));
    r=input_output_feedback_linearize(model,vec({0.}),M);
    success(r,M,"finite quotient despite overflowing numerator");
    check(r.residual_exact_zero,"overflowing numerator exact residual");
    model=constant_fields(vec({M,1.}),vec({M,0.}),vec({1.,1.}));
    r=input_output_feedback_linearize(model,Vector::Zero(2),0.);
    success(r,-1.,"rounded cancellation against huge contributors");
    check(r.drift_lie==M&&r.decoupling_gain==M&&r.virtual_residual==1.&&!r.residual_exact_zero,
          "exact net residual reveals hidden unit error after huge cancellation");
    o=FeedbackLinearizationOptions{};o.maximum_virtual_residual=.5;
    r=input_output_feedback_linearize(model,Vector::Zero(2),0.,o);
    failure(r,FeedbackLinearizationReason::virtual_residual_limit,"finite net residual limit rejects hidden unit error");

    model=constant_fields(vec({-0x1p916,0.}),vec({.5,std::nextafter(.5,0.)}),vec({1.,1.}));
    r=input_output_feedback_linearize(model,Vector::Zero(2),M);
    failure(r,FeedbackLinearizationReason::unrepresentable_input,
            "exact quotient overflow midpoint hidden by rounded-mantissa estimate");
    model=constant_fields(vec({-std::nextafter(0x1p916,0.),0.}),
                          vec({.5,std::nextafter(.5,0.)}),vec({1.,1.}));
    r=input_output_feedback_linearize(model,Vector::Zero(2),M);
    success(r,M,"just below exact quotient overflow midpoint");
    model=constant_fields(vec({0.,0.}),vec({1.,std::nextafter(1.,0.)}),vec({1.,1.}));
    r=input_output_feedback_linearize(model,Vector::Zero(2),m);
    success(r,m,"hidden positive quotient above zero-subnormal midpoint");
    check(!r.residual_exact_zero,"subnormal rounded input is not exact cancellation");
    r=input_output_feedback_linearize(model,Vector::Zero(2),-m);
    success(r,-m,"hidden negative quotient above zero-subnormal midpoint");

    model=constant_fields(vec({0.}),vec({3.}),vec({1.}));
    o=FeedbackLinearizationOptions{};o.maximum_virtual_residual=0x1p-54;
    r=input_output_feedback_linearize(model,vec({0.}),1.,o);
    success(r,0x1.5555555555555p-2,"exact residual threshold at rounded one-third");
    check(r.virtual_residual==0x1p-54&&!r.residual_exact_zero,"exact one-third cancellation error");
    o.maximum_virtual_residual=std::nextafter(0x1p-54,0.);
    r=input_output_feedback_linearize(model,vec({0.}),1.,o);
    failure(r,FeedbackLinearizationReason::virtual_residual_limit,
            "exact residual just above tightened threshold");
    model=constant_fields(vec({-1.}),vec({3.}),vec({m}));
    o.maximum_virtual_residual=0.;
    r=input_output_feedback_linearize(model,vec({0.}),0.,o);
    failure(r,FeedbackLinearizationReason::virtual_residual_limit,
            "nonzero residual rounded to zero cannot pass exact zero tolerance");
    check(r.virtual_residual==0.&&!r.residual_exact_zero&&
          r.unconstrained_input==0x1.5555555555555p-2,"hidden residual diagnostic");
}

void tracking_ranges() {
    const double M=std::numeric_limits<double>::max();
    auto model=constant_fields(vec({-M}),vec({1.}),vec({1.}));
    FeedbackLinearizationReference ref;ref.output=-M;
    FeedbackLinearizationTrackingGains gains;gains.output_error_gain=.5;
    auto r=feedback_linearization_track(model,vec({M}),ref,gains);
    success(r,0.,"tracking error difference can overflow before gain multiplication");
    check(r.virtual_input==-M&&r.residual_exact_zero,"exact expanded reference expression");

    // h=M*(x1+x2), f=(1+x1,1-x2), g=(1,-1).
    // L_g h=0, L_f h=2M at zero, gradient L_f h=(M,-M).
    InputAffineSisoModel d;d.state_dimension=2;
    d.drift=[](const Vector& x){return vec({1.+x(0),1.-x(1)});};
    d.input_field=[](const Vector&){return vec({1.,-1.});};
    d.output=[M](const Vector& x){return M*(x(0)+x(1));};
    d.output_gradient=[M](const Vector&){return vec({M,M});};
    d.lie_drift_gradient=[M](const Vector&){return vec({M,-M});};
    gains.output_error_gain=1.;gains.output_rate_error_gain=.5;
    r=feedback_linearization_track(d,Vector::Zero(2),{},gains,degree2());
    success(r,-.5,"unrepresentable L_f h retained in exact tracking expansion");
    check(std::isinf(r.lie_f_h)&&std::isinf(r.decoupling_gain)&&r.virtual_input==-M&&
          r.drift_lie==0.&&r.first_input_lie_exact_zero&&r.residual_exact_zero,
          "expanded second tracking terms and huge Lie diagnostics");
}

template<class F> void invalid(F invoke,const char* why) {
    bool got=false;try{invoke();}catch(const std::invalid_argument&){got=true;}
    check(got,why);
}
void validation_and_environment() {
    auto model=constant_fields(vec({0.}),vec({1.}),vec({1.}));
    invalid([&]{input_output_feedback_linearize(model,vec({0.,0.}),1.);},"state dimensions");
    FeedbackLinearizationOptions o;
    o.minimum_decoupling_gain=-1.;
    invalid([&]{input_output_feedback_linearize(model,vec({0.}),1.,o);},"negative decoupling threshold");
    o=FeedbackLinearizationOptions{};o.maximum_virtual_residual=-1.;
    invalid([&]{input_output_feedback_linearize(model,vec({0.}),1.,o);},"negative residual tolerance");
    o=FeedbackLinearizationOptions{};o.minimum_input=1.;o.maximum_input=1.;
    invalid([&]{input_output_feedback_linearize(model,vec({0.}),1.,o);},"invalid input bounds");
    FeedbackLinearizationTrackingGains gains;gains.output_error_gain=0.;
    invalid([&]{feedback_linearization_track(model,vec({0.}),{},gains);},"invalid active gains");
    auto bad=model;bad.input_field=[](const Vector&){return vec({1.,2.});};
    invalid([&]{input_output_feedback_linearize(bad,vec({0.}),1.);},"invalid callback output dimensions");
    bad=model;bad.output=[](const Vector&){return std::numeric_limits<double>::quiet_NaN();};
    invalid([&]{input_output_feedback_linearize(bad,vec({0.}),1.);},"invalid output callback value");
    int calls=0;
    model.drift=[&](const Vector&){++calls;return vec({0.});};
    o=FeedbackLinearizationOptions{};o.maximum_state_dimension=0;
    auto r=input_output_feedback_linearize(model,vec({0.}),1.,o);
    failure(r,FeedbackLinearizationReason::state_dimension_limit,"state cap before callbacks");
    check(calls==0,"dimension limit invokes no model callback");

    const Vector x=vec({0.});
    std::fenv_t saved{};
    check(std::fegetenv(&saved)==0,"save environment");
    struct Restore{std::fenv_t env;~Restore(){std::fesetenv(&env);}} restore{saved};
    check(std::fesetround(FE_TONEAREST)==0&&std::feclearexcept(FE_ALL_EXCEPT)==0&&
          std::feraiseexcept(FE_INVALID|FE_DIVBYZERO)==0,"seed sticky flags");
    const int flags=std::fetestexcept(FE_ALL_EXCEPT);
    r=input_output_feedback_linearize(model,x,1.,o);
    failure(r,FeedbackLinearizationReason::state_dimension_limit,"sticky flag probe zero work");
    check(std::fetestexcept(FE_ALL_EXCEPT)==flags&&calls==0&&std::fegetround()==FE_TONEAREST,
          "probe preserves preexisting standard flags before callbacks");
    check(std::fesetround(FE_DOWNWARD)==0,"directed test mode");
    r=input_output_feedback_linearize(model,x,1.,o);
    failure(r,FeedbackLinearizationReason::unsupported_floating_environment,"directed rounding fail closed");
    check(std::fegetround()==FE_DOWNWARD&&calls==0,"mode unchanged, no callback under unsupported environment");
    check(std::fesetround(FE_TONEAREST)==0,"restore nearest under test control");
    int later=0;
    model.drift=[](const Vector&){std::fesetround(FE_DOWNWARD);return vec({0.});};
    model.input_field=[&](const Vector&){++later;return vec({1.});};
    r=input_output_feedback_linearize(model,x,1.);
    failure(r,FeedbackLinearizationReason::unsupported_floating_environment,
            "callback changed rounding after entry guard");
    check(later==0&&std::fegetround()==FE_DOWNWARD,"detected callback mode change blocks later callbacks and is not forced");
    check(std::fesetround(FE_TONEAREST)==0,"restore nearest for degree two callback test");
    InputAffineSisoModel second;
    second.state_dimension=2;
    second.drift=[](const Vector& z){return vec({z(1),0.});};
    second.input_field=[](const Vector&){return vec({0.,1.});};
    second.output=[](const Vector& z){return z(0);};
    second.output_gradient=[](const Vector&){return vec({1.,0.});};
    second.lie_drift_gradient=[](const Vector&){std::fesetround(FE_UPWARD);return vec({0.,1.});};
    r=input_output_feedback_linearize(second,vec({0.,0.}),1.,degree2());
    failure(r,FeedbackLinearizationReason::unsupported_floating_environment,
            "degree-two gradient callback changed rounding");
    check(std::fegetround()==FE_UPWARD&&r.first_input_lie_exact_zero&&r.quotient_checks==0,
          "second-gradient FENV rejection occurs before quotient evaluation");
}
} // namespace

int main() {
    try {
        scalar_thermal();second_degree();scope_counterexamples();exact_range();tracking_ranges();validation_and_environment();
        std::cout<<"Feedback linearization focused checks "<<assertions<<" assertions passed\n";
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<"Feedback linearization focused failure after "<<assertions<<" assertions: "<<e.what()<<'\n';
        return 1;
    }
}
