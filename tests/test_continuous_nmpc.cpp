#include <control_library/continuous_nmpc.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

using namespace control_library;

namespace {

Vector scalar(double value) { return Vector::Constant(1, value); }
Matrix coefficient(double value) { return Matrix::Constant(1, 1, value); }

void check(bool valid, const char* message) {
    if (!valid) {
        throw std::runtime_error(message);
    }
}

void near(double actual, double expected, double tolerance, const char* message) {
    check(std::abs(actual - expected) <= tolerance, message);
}

StageObjectiveEvaluation quadratic(double, const Vector& state, const Vector& input) {
    return {0.5 * (state.squaredNorm() + input.squaredNorm()), state, input};
}

void test_held_interval() {
    TimedContinuousSystem system;
    system.state_dimension = system.input_dimension = system.parameter_dimension = 1;
    system.dynamics.value = [](double, const Vector& x, const Vector& u, const Vector& p) -> Vector {
        return x + u + p;
    };
    system.dynamics.jacobian = [](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{coefficient(1), coefficient(1), coefficient(1)};
    };
    const TimedOperatingPoint initial{2.25, scalar(1), scalar(0.25), scalar(-0.125)};
    const double h = 0.8, a = 1.125, b = 0.125;
    const double i1 = std::expm1(h), i2 = 0.5 * std::expm1(2.0 * h);
    const double expected_state = a * std::exp(h) - b;
    const double expected_cost = 0.5 * (a*a*i2 - 2*a*b*i1 + (b*b + 0.25*0.25)*h);
    const double expected_cx = a * i2 - b * i1;
    const double expected_cu = a * i2 - (a+b)*i1 + (b+0.25)*h;
    const auto coarse = integrate_held_interval(system, initial, h, 4, quadratic);
    const auto fine = integrate_held_interval(system, initial, h, 16, quadratic);
    const auto error = [&](const ContinuousIntervalEvaluation& result) {
        return std::abs(result.transition.value(0) - expected_state) +
               std::abs(result.integrated_cost.value - expected_cost);
    };
    check(error(fine) < error(coarse) / 100, "State and quadrature converge as the RK4 grid is refined");
    near(fine.transition.value(0), expected_state, 4e-7, "Held-input flow");
    near(fine.transition.jacobian.state(0, 0), std::exp(h), 4e-7, "Held-input state derivative");
    near(fine.transition.jacobian.input(0, 0), i1, 4e-7, "Held-input control derivative");
    near(fine.transition.jacobian.parameters(0, 0), i1, 4e-7, "Held-input parameter derivative");
    near(fine.integrated_cost.value, expected_cost, 2e-6, "Integrated running cost");
    near(fine.integrated_cost.state_gradient(0), expected_cx, 3e-6, "Integrated state gradient");
    near(fine.integrated_cost.input_gradient(0), expected_cu, 3e-6, "Integrated input gradient");

    system.dynamics.value = [](double t, const Vector&, const Vector& u, const Vector&) -> Vector {
        return t * u;
    };
    system.dynamics.jacobian = [](double t, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{coefficient(0), coefficient(t), coefficient(0)};
    };
    const auto timed = integrate_held_interval(system, initial, 0.5, 2);
    near(timed.transition.value(0), 1.3125, 1e-14, "RK4 uses the physical stage times");
    near(timed.transition.jacobian.input(0, 0), 1.25, 1e-14, "Time-dependent control derivative");
}

void test_rk4_endpoint_weighted_range() {
    // Constant slopes, nilpotent state sensitivity and linear cost gradient
    // each have exact finite RK4 endpoint solutions even if the unscaled
    // weighted sum of four finite stages exceeds the binary64 range.
    constexpr double magnitude=0x1p1022, h=.25;
    for(double sign:{-1.,1.})for(int kind=0;kind<5;++kind)for(int steps:{1,2}) {
        const double a=sign*magnitude;
        TimedContinuousSystem sys;
        sys.state_dimension=kind==2?2:1;sys.input_dimension=sys.parameter_dimension=1;
        const auto n=sys.state_dimension;
        TimedOperatingPoint start{0.,Vector::Zero(n),scalar(0.),scalar(0.)};
        Vector d=Vector::Zero(n),cx=Vector::Zero(n),cu=scalar(0.);
        Matrix A=Matrix::Zero(n,n),B=Matrix::Zero(n,1),P=Matrix::Zero(n,1);
        double cost=0.;
        if(kind==0)d(0)=a;
        if(kind==1)cost=a;
        if(kind==2)A(0,1)=a;
        if(kind==3){B(0,0)=a;P(0,0)=-a;}
        if(kind==4){cx(0)=a;cu(0)=-a;}
        std::vector<double> times;int jacobians=0,costs=0;
        sys.dynamics.value=[&](double t,const Vector&x,const Vector&u,const Vector&p)->Vector {
            times.push_back(t);return A*x+B*u+P*p+d;
        };
        sys.dynamics.jacobian=[&](double,const Vector&,const Vector&,const Vector&) {
            ++jacobians;return ModelJacobian{A,B,P};
        };
        const auto running=[&](double,const Vector&x,const Vector&u) {
            ++costs;return StageObjectiveEvaluation{cost+cx.dot(x)+cu.dot(u),cx,cu};
        };
        const auto result=integrate_held_interval(sys,start,h,steps,running);
        check(result.transition.value==start.state+h*d &&
                  result.transition.jacobian.state==Matrix::Identity(n,n)+h*A &&
                  result.transition.jacobian.input==h*B && result.transition.jacobian.parameters==h*P &&
                  result.integrated_cost.value==h*cost && result.integrated_cost.state_gradient==h*cx &&
                  result.integrated_cost.input_gradient==h*cu,
              "Finite RK4 state, sensitivity and cost updates survive oversized intermediate weighted sums");
        check(times.size()==static_cast<std::size_t>(4*steps) && jacobians==4*steps && costs==4*steps,
              "RK4 endpoint replay requires no extra callbacks");
        const double dt=h/steps;
        for(int k=0;k<steps;++k) {
            check(times[4*k]==k*dt && times[4*k+1]==k*dt+.5*dt &&
                      times[4*k+2]==k*dt+.5*dt && times[4*k+3]==(k+1)*dt,
                  "RK4 endpoint replay preserves stage chronology");
        }
    }
    TimedContinuousSystem sys;
    sys.state_dimension=1;sys.dynamics.jacobian=[](double,const Vector&,const Vector&,const Vector&) {
        return ModelJacobian{coefficient(0.),Matrix(1,0),Matrix(1,0)};};
    const TimedOperatingPoint start{0.,scalar(0.),Vector{},Vector{}};
    constexpr double duration=.125,big=0x1p1023;
    sys.dynamics.value=[](double t,const Vector&,const Vector&,const Vector&) {
        return scalar(t==0.||t==duration?-big:big);};
    const auto mixed=integrate_held_interval(sys,start,duration,1);
    const double expected=big*(duration/3.);
    near(mixed.transition.value(0),expected,std::abs(expected)*3e-16,
         "Mixed-sign overflowing weighted stages retain the finite RK4 endpoint");
    // The final increment itself can overflow but cancel a finite base. A
    // separate ordinary component must retain its unchanged endpoint.
    TimedContinuousSystem pair;
    pair.state_dimension=2;
    pair.dynamics.jacobian=[](double,const Vector&,const Vector&,const Vector&) {
        return ModelJacobian{Matrix::Zero(2,2),Matrix(2,0),Matrix(2,0)};};
    const double limit=std::numeric_limits<double>::max();
    for(double sign:{-1.,1.}) {
        const TimedOperatingPoint initial{0.,(Vector(2)<<sign*limit,1.).finished(),Vector{},Vector{}};
        pair.dynamics.value=[sign,limit](double t,const Vector&,const Vector&,const Vector&)->Vector {
            return (Vector(2)<< (t==8.?-sign*limit:0.),.125).finished();};
        const auto result=integrate_held_interval(pair,initial,8.,1);
        const double expected=std::fma(8./6.,-sign*limit,sign*limit);
        check(std::isfinite(expected) && result.transition.value(0)==expected && result.transition.value(1)==2.,
              "Finite complete RK4 update survives an overflowing increment with exact base cancellation");
    }
    sys.dynamics.value=[](double t,const Vector&,const Vector&,const Vector&) {
        return scalar(t==8.?std::numeric_limits<double>::max():0.);};
    bool failed=false;
    try{(void)integrate_held_interval(sys,start,8.,1);}
    catch(const NonfiniteEvaluation&){failed=true;}
    check(failed,"A genuinely nonrepresentable RK4 endpoint remains a numerical failure");
    sys.dynamics.value=[](double t,const Vector&,const Vector&,const Vector&) {
        return scalar(t>0.?std::numeric_limits<double>::quiet_NaN():0.);};
    failed=false;
    try{(void)integrate_held_interval(sys,start,1.,1);}
    catch(const NonfiniteEvaluation&){failed=true;}
    check(failed,"A nonfinite RK4 callback remains a numerical failure");
}

void test_rk4_tiny_endpoint_coefficient() {
    const double tick=std::numeric_limits<double>::denorm_min(), huge=0x1p1000;
    // The represented duration is positive. Its rounded sixth can be zero
    // or severely quantized, while h*slope is a finite normal value.
    for(double sign:{-1.,1.})for(int ticks:{1,2,3,4,6,7})for(int kind=0;kind<5;++kind) {
        const double h=ticks*tick, a=sign*huge;
        TimedContinuousSystem sys;
        sys.state_dimension=kind==2?2:1;sys.input_dimension=sys.parameter_dimension=1;
        const auto n=sys.state_dimension;
        TimedOperatingPoint start{0.,Vector::Zero(n),scalar(0.),scalar(0.)};
        Vector d=Vector::Zero(n),cx=Vector::Zero(n),cu=scalar(0.);
        Matrix A=Matrix::Zero(n,n),B=Matrix::Zero(n,1),P=Matrix::Zero(n,1);
        double cost=0.;
        if(kind==0)d(0)=a;
        if(kind==1)cost=a;
        if(kind==2)A(0,1)=a;
        if(kind==3){B(0,0)=a;P(0,0)=-a;}
        if(kind==4){cx(0)=a;cu(0)=-a;}
        std::vector<double> times;int jacobians=0,costs=0;
        sys.dynamics.value=[&](double t,const Vector&x,const Vector&u,const Vector&p)->Vector {
            times.push_back(t);return A*x+B*u+P*p+d;
        };
        sys.dynamics.jacobian=[&](double,const Vector&,const Vector&,const Vector&) {
            ++jacobians;return ModelJacobian{A,B,P};
        };
        const auto running=[&](double,const Vector&x,const Vector&u) {
            ++costs;return StageObjectiveEvaluation{cost+cx.dot(x)+cu.dot(u),cx,cu};
        };
        const auto result=integrate_held_interval(sys,start,h,1,running);
        check(result.transition.value==start.state+h*d &&
                  result.transition.jacobian.state==Matrix::Identity(n,n)+h*A &&
                  result.transition.jacobian.input==h*B && result.transition.jacobian.parameters==h*P &&
                  result.integrated_cost.value==h*cost && result.integrated_cost.state_gradient==h*cx &&
                  result.integrated_cost.input_gradient==h*cu,
              "Tiny positive RK4 step retains exactly representable state, cost and derivative increments");
        check(times==std::vector<double>{0.,.5*h,.5*h,h} && jacobians==4 && costs==4,
              "Tiny RK4 endpoint evaluation keeps the original representable stage clocks and callbacks");
    }
    TimedContinuousSystem sys;
    sys.state_dimension=1;
    sys.dynamics.jacobian=[](double,const Vector&,const Vector&,const Vector&) {
        return ModelJacobian{coefficient(0.),Matrix(1,0),Matrix(1,0)};};
    const TimedOperatingPoint start{0.,scalar(0.),Vector{},Vector{}};
    const auto constant=[&](double f,double h,double base=0.,int steps=1) {
        sys.dynamics.value=[f](double,const Vector&,const Vector&,const Vector&){return scalar(f);};
        auto initial=start;initial.state=scalar(base);
        return integrate_held_interval(sys,initial,h,steps).transition.value(0);
    };
    for(double sign:{-1.,1.}) {
        const double half=constant(sign*.5,tick), halfway=constant(sign*1.5,tick);
        check(half==0. && std::signbit(half)==std::signbit(sign) && halfway==sign*2.*tick,
              "Tiny RK4 endpoint rounds exact subnormal halfway ties to even, retaining the zero sign");
        const double cancelled=constant(-sign*1.5,tick,sign*tick);
        check(cancelled==0. && std::signbit(cancelled)!=std::signbit(sign),
              "Tiny exact base/increment cancellation rounds the signed halfway result once");
        check(constant(sign*std::numeric_limits<double>::max(),tick)==sign*0x1.fffffffffffffp-51,
              "Tiny-step update survives overflowing unscaled RK4 slope weights");
        check(constant(sign*huge,4.*tick,0.,2)==sign*0x1p-72,
              "Multiple tiny RK4 substeps retain their exact increments");
    }
    sys.dynamics.value=[tick,huge](double t,const Vector&,const Vector&,const Vector&) {
        return scalar(t==0.||t==2.*tick?huge:-huge);};
    const auto mixed=integrate_held_interval(sys,start,2.*tick,1);
    check(mixed.transition.value(0)==-0x1.5555555555555p-75,
          "Tiny mixed-sign weighted stages round the exact quotient by six, not a pre-rounded coefficient");
    sys.dynamics.value=[tick,huge](double t,const Vector&,const Vector&,const Vector&) {
        return scalar(t==tick?std::numeric_limits<double>::quiet_NaN():huge);};
    bool failed=false;
    try{(void)integrate_held_interval(sys,start,tick,1);}
    catch(const NonfiniteEvaluation&){failed=true;}
    check(failed,"Tiny endpoint processing does not accept a nonfinite callback");
}

void test_rk4_shifted_stage_range() {
    const double limit=std::numeric_limits<double>::max();
    // The first half-stage product alone overflows. Exact base+increment
    // equals the opposite finite endpoint; the other coordinate is ordinary.
    for(double sign:{-1.,1.}) {
        TimedContinuousSystem sys;sys.state_dimension=2;
        sys.dynamics.jacobian=[](double,const Vector&,const Vector&,const Vector&) {
            return ModelJacobian{Matrix::Zero(2,2),Matrix(2,0),Matrix(2,0)};};
        const TimedOperatingPoint start{0.,(Vector(2)<<sign*limit,1.).finished(),Vector{},Vector{}};
        std::vector<double> times;std::vector<Vector> states;
        sys.dynamics.value=[&](double t,const Vector&x,const Vector&,const Vector&)->Vector {
            times.push_back(t);states.push_back(x);
            return (Vector(2)<<(t==0.?-sign*limit:0.),.125).finished();};
        const auto result=integrate_held_interval(sys,start,4.,1);
        check(times==std::vector<double>{0.,2.,2.,4.} && states[1](0)==-sign*limit && states[1](1)==1.25,
              "Finite RK4 half-stage survives an overflowing intermediate increment without extra callbacks");
        check(result.transition.value(0)==sign*0x1.5555555555556p+1022 && result.transition.value(1)==1.5,
              "Recovered stage retains ordinary endpoint arithmetic and unaffected coordinate");
    }
    // Two substeps, stage slopes [-1.5*2^1023, -1.25*2^1022,
    // -1.25*2^1022, 1.75*2^1023] then [same final slope, 0, 0, 0].
    // The exact represented first endpoint is -0x1.ep1022, the second
    // half-stage is 0x1.4p1023, final is -0x1.aaaaaaaaaaaa8p1020.
    for(double sign:{-1.,1.})for(int kind=0;kind<5;++kind) {
        TimedContinuousSystem sys;sys.state_dimension=(kind==0||kind==2)?2:1;
        sys.input_dimension=sys.parameter_dimension=1;const auto n=sys.state_dimension;
        const TimedOperatingPoint start{0.,Vector::Zero(n),scalar(0.),scalar(0.)};
        const auto profile=[sign](double t) {
            if(t==0.)return sign*-0x1.8p1023;
            if(t==1.25)return sign*-0x1.4p1022;
            if(t==2.5)return sign*0x1.cp1023;
            return 0.;
        };
        const auto derivatives=[&](double t) {
            Matrix A=Matrix::Zero(n,n),B=Matrix::Zero(n,1),P=Matrix::Zero(n,1);
            if(kind==2)A(0,1)=profile(t);
            if(kind==3){B(0,0)=profile(t);P(0,0)=-profile(t);}
            return ModelJacobian{A,B,P};
        };
        std::vector<double> times;std::vector<Vector> states;int jacobians=0,costs=0;
        sys.dynamics.value=[&](double t,const Vector&x,const Vector&u,const Vector&p)->Vector {
            times.push_back(t);states.push_back(x);
            if(kind==0)return (Vector(2)<<profile(t),.125).finished();
            const auto j=derivatives(t);return j.state*x+j.input*u+j.parameters*p;
        };
        sys.dynamics.jacobian=[&](double t,const Vector&,const Vector&,const Vector&) {
            ++jacobians;return derivatives(t);};
        const auto running=[&](double t,const Vector&x,const Vector&u) {
            ++costs;Vector cx=Vector::Zero(n),cu=scalar(0.);double cost=0.;
            if(kind==1)cost=profile(t);
            if(kind==4){cx(0)=profile(t);cu(0)=-profile(t);cost=cx.dot(x)+cu.dot(u);}
            return StageObjectiveEvaluation{cost,cx,cu};
        };
        const auto result=integrate_held_interval(sys,start,5.,2,running);
        const double end=sign*-0x1.aaaaaaaaaaaa8p+1020;
        if(kind==0)check(result.transition.value(0)==end && result.transition.value(1)==.625 &&
                            states[5](0)==sign*0x1.4p1023,"Recover state stage and unaffected coordinate");
        if(kind==1)check(result.integrated_cost.value==end,"Recover running-cost stage");
        if(kind==2)check(result.transition.jacobian.state(0,1)==end,"Recover state sensitivity stage");
        if(kind==3)check(result.transition.jacobian.input(0,0)==end && result.transition.jacobian.parameters(0,0)==-end,
                        "Recover input and parameter sensitivity stages");
        if(kind==4)check(result.integrated_cost.state_gradient(0)==end && result.integrated_cost.input_gradient(0)==-end,
                        "Recover cost-gradient stage");
        check(times==std::vector<double>{0.,1.25,1.25,2.5,2.5,3.75,3.75,5.} && jacobians==8 && costs==8,
              "All shifted-block recovery retains the original RK4 stage chronology and work");
    }
    // If the complete stage is genuinely outside the binary64 range, the
    // model must still not receive it, whether the affected block is a state,
    // sensitivity or accumulated cost.
    for(int kind=0;kind<3;++kind) {
        TimedContinuousSystem sys;sys.state_dimension=kind==1?2:1;const auto n=sys.state_dimension;
        Matrix A=Matrix::Zero(n,n);if(kind==1)A(0,1)=limit;
        int calls=0;
        sys.dynamics.value=[&](double,const Vector&x,const Vector&,const Vector&)->Vector {
            ++calls;if(kind==0)return scalar(limit);return A*x;};
        sys.dynamics.jacobian=[&](double,const Vector&,const Vector&,const Vector&) {
            return ModelJacobian{A,Matrix(n,0),Matrix(n,0)};};
        const auto running=[&](double,const Vector&,const Vector&) {
            return StageObjectiveEvaluation{kind==2?limit:0.,Vector::Zero(n),Vector{}};};
        bool failed=false;
        try{(void)integrate_held_interval(sys,{0.,Vector::Zero(n),Vector{},Vector{}},4.,1,running);}
        catch(const NonfiniteEvaluation&){failed=true;}
        check(failed && calls==1,"Genuinely unrepresentable shifted stage fails before another model evaluation");
    }
}

void test_conditioned_numeric_shooting_parameters() {
    // In a continuous shooting problem p is immutable data, not a decision
    // coordinate. The private interval needs only x/u partials. The public
    // held-interval API still returns all partials and therefore stays strict.
    for(auto method:{HeldInputIntegrator::rk4,HeldInputIntegrator::backward_euler}) {
        for(Eigen::Index q:{0,1,16})for(bool cold:{false,true}) {
            ContinuousShootingProblem p;
            p.initial_time=2.;p.initial_state=scalar(0.);p.parameters=Vector::Zero(q);
            p.sample_time=1.;p.horizon=2;p.system.state_dimension=p.system.input_dimension=1;
            p.system.parameter_dimension=q;p.system.output_dimension=1;
            bool held=true;int calls=0,costs=0,outputs=0;
            p.system.dynamics.value=[&](double,const Vector&,const Vector&u,const Vector&parameters) {
                ++calls;held=held&&parameters==p.parameters;
                return scalar(u(0)+(q?std::sqrt(parameters(0)):0.));
            };
            p.system.output.value=[&](double,const Vector&x,const Vector&,const Vector&parameters) {
                ++outputs;held=held&&parameters==p.parameters;return x;
            };
            p.running_cost=[&](double,const Vector&,const Vector&u) {
                ++costs;const double r=u(0)-1.;return StageObjectiveEvaluation{.5*r*r,scalar(0.),scalar(r)};
            };
            p.terminal_cost=[](double,const Vector&x) {
                const Vector r=x-scalar(2.);return ObjectiveEvaluation{.5*r.squaredNorm(),r};
            };
            p.path_constraint.evaluate=[](double,const Vector&x,const Vector&) {
                return ValueJacobian{x,(Matrix(1,2)<<1.,0.).finished()};};
            p.path_constraint.upper=scalar(10.);
            MultipleShootingGuess guess;guess.controls=Matrix::Ones(1,2);
            const Matrix desired=(Matrix(1,3)<<0.,1.,2.).finished();
            if(!cold)guess.states=desired;
            NonlinearProgramOptions opts;opts.maximum_iterations=1;
            ContinuousShootingOptions integration;integration.integration_substeps=2;
            integration.verification_substeps=cold?3:0;integration.stepper.method=method;
            const auto optimum=solve_multiple_shooting(p,guess,opts,integration);
            check(optimum.complete() && optimum.plan.states==desired && optimum.plan.controls==guess.controls &&
                      optimum.plan.optimization.iterations==0 && optimum.plan.optimization.function_evaluations==1 &&
                      optimum.plan.optimization.objective==0. && held && outputs==0,
                  "Prescribed continuous numeric parameter boundary permits exact feasible optimum");
            const bool be=method==HeldInputIntegrator::backward_euler;
            const int expected=be?(cold?72:32):(cold?120:80);
            check(calls==expected && costs==(be?4:16) && optimum.intersample.evaluations==(cold?4:0),
                  "Continuous transcription differentiates only requested x/u coordinates, preserves cold/verification work");
            if(cold)check(optimum.intersample.status==IntersampleStatus::no_observed_violation,
                         "Intersample verification uses the same fixed parameter point");
            if(q) {
                bool rejected=false;
                try{(void)integrate_held_interval(p.system,{2.,p.initial_state,scalar(1.),p.parameters},1.,1,p.running_cost,integration.stepper);}
                catch(const NonfiniteEvaluation&){rejected=true;}
                check(rejected,"Public full held interval still validates requested parameter derivatives");
            }
        }
        // Independent reduction: h=1, dx/dt=u, J=.5*u²+.5*(u-3)².
        ContinuousShootingProblem p;p.initial_state=scalar(0.);p.parameters=scalar(0.);
        p.sample_time=1.;p.horizon=1;p.system.state_dimension=p.system.input_dimension=p.system.parameter_dimension=1;
        bool held=true;
        p.system.dynamics.value=[&](double,const Vector&,const Vector&u,const Vector&params) {
            held=held&&params==p.parameters;return scalar(u(0)+std::sqrt(params(0)));};
        p.running_cost=[](double,const Vector&,const Vector&u){return StageObjectiveEvaluation{.5*u.squaredNorm(),scalar(0.),u};};
        p.terminal_cost=[](double,const Vector&x){const Vector r=x-scalar(3.);return ObjectiveEvaluation{.5*r.squaredNorm(),r};};
        ContinuousShootingOptions integration;integration.integration_substeps=1;integration.stepper.method=method;
        NonlinearProgramOptions opts;opts.feasibility_tolerance=1e-8;opts.optimality_tolerance=1e-7;
        const auto optimum=solve_multiple_shooting(p,{},opts,integration);
        check(optimum.complete() && optimum.plan.optimization.iterations>0 && held,"Conditioned continuous nonoptimal-start solve succeeds");
        near(optimum.plan.controls(0),1.5,1e-6,"Independent continuous held input optimum");
        near(optimum.plan.states(0,1),1.5,1e-6,"Independent continuous optimum terminal state");
        near(optimum.plan.optimization.objective,2.25,1e-9,"Independent continuous quadratic optimum");
        ContinuousNonlinearMpc controller(p,opts,integration);
        check(controller.solve(0.,scalar(0.)).complete() && controller.solve(1.,scalar(0.)).complete() && held,
              "Receding-horizon private transcription retains prescribed parameters across warm calls");
        for(bool joint:{false,true}) {
            const auto invalid=[](double,const Vector&,const Vector&,const Vector&) {
                return ModelJacobian{coefficient(0.),coefficient(1.),coefficient(std::numeric_limits<double>::infinity())};};
            if(joint)p.system.dynamics.joint=[&](double t,const Vector&x,const Vector&u,const Vector&par) {
                return ModelEvaluation{p.system.dynamics.value(t,x,u,par),invalid(t,x,u,par)};};
            else p.system.dynamics.jacobian=invalid;
            const auto failed=solve_multiple_shooting(p,{},opts,integration);
            check(failed.plan.optimization.status==NumericalStatus::numerical_failure,
                  "Supplied analytic and joint parameter derivatives retain strict validation");
            p.system.dynamics.jacobian={};p.system.dynamics.joint={};
        }
    }
}

void test_value_only_backward_euler_derivatives() {
    // The optimization has one BE step at t=1 and an independently
    // requested verification grid with an interior point t=.5. The value
    // at its fixed input u=0 is finite, but its input derivative is unused
    // and undefined during this state-only implicit rollout.
    for(int kind=0;kind<3;++kind) {
        ContinuousShootingProblem p;p.initial_state=scalar(0.);p.sample_time=1.;p.horizon=1;
        p.system.state_dimension=p.system.input_dimension=1;
        int calls=0;std::vector<double> path_times,path_values;
        p.system.dynamics.value=[&](double t,const Vector&x,const Vector&u,const Vector&) {
            ++calls;if(t!=.5)return scalar(0.);
            if(kind==2)return scalar(1.+std::sqrt(x(0)));
            return scalar((kind==1?1.:0.)+std::sqrt(u(0)));};
        p.running_cost=[](double,const Vector&,const Vector&u) {
            return StageObjectiveEvaluation{.5*u.squaredNorm(),scalar(0.),u};};
        p.terminal_cost=[](double,const Vector&x){return ObjectiveEvaluation{.5*x.squaredNorm(),x};};
        p.path_constraint.evaluate=[&](double t,const Vector&x,const Vector&) {
            path_times.push_back(t);path_values.push_back(x(0));return ValueJacobian{x,(Matrix(1,2)<<1.,0.).finished()};};
        p.path_constraint.upper=scalar(1.);
        MultipleShootingGuess guess;guess.states=Matrix::Zero(1,2);guess.controls=Matrix::Zero(1,1);
        ContinuousShootingOptions integration;integration.integration_substeps=1;integration.verification_substeps=2;
        integration.stepper.method=HeldInputIntegrator::backward_euler;
        NonlinearProgramOptions opts;opts.maximum_iterations=1;
        const auto result=solve_multiple_shooting(p,guess,opts,integration);
        check(result.plan.complete() && result.sampled_feasible && result.plan.optimization.iterations==0 &&
                  result.plan.optimization.function_evaluations==1 && result.plan.optimization.objective==0.,
              "Sampled full-derivative BE plan remains exact before verification");
        if(kind<2) {
            check(result.complete() && result.intersample.status==IntersampleStatus::no_observed_violation &&
                      result.intersample.evaluations==1 && path_times.back()==.5 && path_values.back()==(kind? .5:0.) &&
                      calls==(kind?10:7),
                  "Value-only BE verification accepts finite held input, using only necessary state derivatives");
            // The public interval still needs the input derivative, so the
            // exact same fixed input boundary remains invalid for that API.
            bool failed=false;
            try{(void)integrate_held_interval(p.system,{0.,scalar(0.),scalar(0.),Vector{}},.5,1,p.running_cost,integration.stepper);}
            catch(const NonfiniteEvaluation&){failed=true;}
            check(failed,"Public differentiated BE interval retains strict requested input derivative");
        } else {
            check(result.intersample.status==IntersampleStatus::numerical_failure && result.intersample.evaluations==0 && calls==8,
                  "A genuinely required state derivative at a nonconverged BE stage remains strict");
        }
    }
    // At a converged state-only Newton step no derivatives are used. A
    // high-dimensional zero-motion cold rollout and verification exercise
    // the same rule; the optimizer's actual differentiated interval is intact.
    constexpr Eigen::Index n=16,m=16,q=16;
    ContinuousShootingProblem p;p.initial_state=Vector::Zero(n);p.parameters=Vector::Zero(q);
    p.sample_time=1.;p.horizon=2;p.system.state_dimension=n;p.system.input_dimension=m;p.system.parameter_dimension=q;
    int calls=0;bool held=true;
    p.system.dynamics.value=[&](double,const Vector&,const Vector&u,const Vector&par)->Vector {
        ++calls;held=held&&par==p.parameters;return u;};
    p.running_cost=[](double,const Vector&,const Vector&u) {
        return StageObjectiveEvaluation{.5*u.squaredNorm(),Vector::Zero(n),u};};
    p.terminal_cost=[](double,const Vector&x){return ObjectiveEvaluation{.5*x.squaredNorm(),x};};
    p.path_constraint.evaluate=[](double,const Vector&x,const Vector&) {
        Matrix j=Matrix::Zero(n,n+m);j.leftCols(n).setIdentity();return ValueJacobian{x,j};};
    p.path_constraint.upper=Vector::Ones(n);
    ContinuousShootingOptions integration;integration.integration_substeps=2;integration.verification_substeps=3;
    integration.stepper.method=HeldInputIntegrator::backward_euler;
    NonlinearProgramOptions opts;opts.maximum_iterations=1;
    const auto optimum=solve_multiple_shooting(p,{},opts,integration);
    check(optimum.complete() && optimum.plan.states==Matrix::Zero(n,3) && optimum.plan.controls==Matrix::Zero(m,2) &&
              optimum.plan.optimization.objective==0. && optimum.plan.optimization.function_evaluations==1 && held &&
              optimum.intersample.evaluations==4 && calls==270,
          "Converged cold and verification BE steps evaluate only the state value, preserving optimization derivatives and work");
}

void test_differentiated_backward_euler_requested_derivatives() {
    HeldInputIntegrationOptions implicit;implicit.method=HeldInputIntegrator::backward_euler;
    for(bool parameter:{false,true}) {
        TimedContinuousSystem sys;sys.state_dimension=sys.input_dimension=1;sys.parameter_dimension=parameter?1:0;
        struct Call {Vector x,u,p;};std::vector<Call> calls;
        const TimedOperatingPoint start{0.,scalar(0.),scalar(0.),Vector::Zero(sys.parameter_dimension)};
        sys.dynamics.value=[&](double,const Vector&x,const Vector&u,const Vector&p) {
            calls.push_back({x,u,p});const double a=x(0),b=parameter?p(0):u(0);
            return scalar(.75+std::sqrt(a*a*a*a+b));};
        // At fixed b=0 this is .75+x². With h=.5 the smaller implicit
        // root is x=.5. The provisional input or parameter partial at x=0
        // is not defined, but the actual endpoint partials exist.
        const auto result=integrate_held_interval(sys,start,.5,1,{},implicit);
        near(result.transition.value(0),.5,1e-10,"Exact smaller implicit root");
        near(result.transition.jacobian.state(0,0),2.,2e-6,"Endpoint state sensitivity");
        near(result.transition.jacobian.input(0,0),parameter?0.:2.,2e-6,"Endpoint input sensitivity");
        if(parameter)near(result.transition.jacobian.parameters(0,0),2.,2e-6,"Endpoint parameter sensitivity");
        int input_probes=0,parameter_probes=0;
        for(const auto& call:calls) {
            if(call.u!=start.input){++input_probes;check(call.x==result.transition.value,"Requested input derivative is evaluated only at actual endpoint");}
            if(call.p!=start.parameters){++parameter_probes;check(call.x==result.transition.value,"Requested parameter derivative is evaluated only at actual endpoint");}
        }
        check(input_probes==2 && parameter_probes==(parameter?2:0),"Endpoint numerical derivative probes each requested held coordinate exactly twice");
    }
    // Private transcription also differentiates the actual implicit endpoint
    // with respect to the input, rather than a provisional Newton iterate.
    ContinuousShootingProblem p;p.initial_state=scalar(0.);p.parameters=scalar(0.);p.sample_time=.5;p.horizon=1;
    p.system.state_dimension=p.system.input_dimension=p.system.parameter_dimension=1;
    p.system.dynamics.value=[](double,const Vector&x,const Vector&u,const Vector&) {
        const double a=x(0);return scalar(.75+std::sqrt(a*a*a*a+u(0)));};
    p.running_cost=[](double,const Vector&,const Vector&u){return StageObjectiveEvaluation{.5*u.squaredNorm(),scalar(0.),u};};
    p.terminal_cost=[](double,const Vector&x){const Vector r=x-scalar(.5);return ObjectiveEvaluation{.5*r.squaredNorm(),r};};
    ContinuousShootingOptions parameters;parameters.integration_substeps=1;parameters.stepper=implicit;
    MultipleShootingGuess guess;guess.states=(Matrix(1,2)<<0.,.5).finished();guess.controls=Matrix::Zero(1,1);
    NonlinearProgramOptions opts;opts.maximum_iterations=1;
    const auto optimum=solve_multiple_shooting(p,guess,opts,parameters);
    check(optimum.complete() && optimum.plan.states==guess.states && optimum.plan.controls==guess.controls &&
              optimum.plan.optimization.objective==0. && optimum.plan.optimization.iterations==0,
          "Differentiated private implicit shooting uses only actual endpoint input derivatives");

    TimedContinuousSystem sys;sys.state_dimension=sys.input_dimension=1;
    const TimedOperatingPoint start{0.,scalar(0.),scalar(0.),Vector{}};
    // An input derivative that is genuinely undefined at the converged
    // endpoint must still fail, not disappear with the provisional probes.
    sys.dynamics.value=[](double,const Vector&,const Vector&u,const Vector&) {
        return scalar(.75+std::sqrt(u(0)));};
    bool failed=false;
    try{(void)integrate_held_interval(sys,start,.5,1,{},implicit);}
    catch(const NonfiniteEvaluation&){failed=true;}
    check(failed,"Requested invalid endpoint input derivative remains strict");
    sys.dynamics.value=[](double,const Vector&x,const Vector&,const Vector&){return scalar(.75+std::sqrt(x(0)));};
    failed=false;
    try{(void)integrate_held_interval(sys,start,.5,1,{},implicit);}
    catch(const NonfiniteEvaluation&){failed=true;}
    check(failed,"Actual invalid provisional Newton state derivative remains strict");
    // Budget exhaustion must not become convergence, and it does not need
    // a derivative at a known nonconverged final trial.
    int calls=0;
    sys.dynamics.value=[&](double,const Vector&x,const Vector&,const Vector&){++calls;return scalar(.75+x(0)*x(0));};
    auto budget=implicit;budget.maximum_newton_iterations=1;failed=false;
    try{(void)integrate_held_interval(sys,start,.5,1,{},budget);}
    catch(const NonfiniteEvaluation& error){failed=std::string(error.what()).find("exhausted its Newton budget")!=std::string::npos;}
    check(failed && calls==4,"Newton iteration budget remains strict without unused final-provisional derivatives");
    // Backtracking is really exercised: x-x^3 at h=1 gives x1^3=x0.
    // From x0=1/8 the first full Newton proposal overshoots; the exact
    // implicit root is 1/2 and the endpoint sensitivities are 4/3.
    sys.parameter_dimension=16;
    sys.dynamics.value=[](double,const Vector&x,const Vector&u,const Vector&p) {
        const double a=x(0);return scalar(a-a*a*a+u(0)+p.sum());};
    const auto root=integrate_held_interval(sys,{0.,scalar(.125),scalar(0.),Vector::Zero(16)},1.,1,{},implicit);
    near(root.transition.value(0),.5,1e-10,"Backtracking implicit root");
    near(root.transition.jacobian.state(0,0),4./3.,2e-6,"Backtracking state sensitivity");
    near(root.transition.jacobian.input(0,0),4./3.,2e-6,"Backtracking input sensitivity");
    check((root.transition.jacobian.parameters.array()-4./3.).abs().maxCoeff()<2e-6,
          "Backtracking full requested endpoint parameter sensitivities retained");
}

void test_implicit_mixed_scale_state() {
    // x0 is only an offset. It cannot change the x1 motion or its input derivative.
    TimedContinuousSystem system;
    system.state_dimension = 2;
    system.input_dimension = 1;
    system.dynamics.value = [](double, const Vector& x, const Vector& u, const Vector&) -> Vector {
        return Eigen::Vector2d(0., u(0) - 2. * x(1));
    };
    system.dynamics.jacobian = [](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{(Matrix(2, 2) << 0., 0., 0., -2.).finished(),
                             Eigen::Vector2d(0., 1.), Matrix(2, 0)};
    };
    for (double offset : {0., 1e11, -1e11}) {
        const auto run = [&](double u) {
            return integrate_held_interval(system, {0., Eigen::Vector2d(offset, 0.), scalar(u), {}},
                                           1., 1, {}, {HeldInputIntegrator::backward_euler});
        };
        const auto center = run(1.);
        const double du = 0.125;
        const double difference = (run(1. + du).transition.value(1) -
                                   run(1. - du).transition.value(1)) / (2. * du);
        near(center.transition.value(0), offset, 0., "Unaffected state should be preserved");
        near(center.transition.value(1), 1. / 3., 1e-14, "Backward Euler respects each component");
        near(center.transition.jacobian.input(1, 0), difference, 1e-14,
             "Discrete input derivative agrees with the actual mixed-scale flow");
    }
}

void test_stiff_held_interval() {
    TimedContinuousSystem system;
    system.state_dimension = system.input_dimension = 1;
    system.dynamics.value = [](double, const Vector& x, const Vector& u, const Vector&) -> Vector {
        return 500.0 * (u - x);
    };
    system.dynamics.jacobian = [](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{coefficient(-500), coefficient(500), Matrix(1, 0)};
    };
    const TimedOperatingPoint initial{0.75, scalar(0.25), scalar(1), {}};
    const double duration = 0.2;
    constexpr Eigen::Index steps = 4;
    const auto implicit = integrate_held_interval(system, initial, duration, steps, quadratic,
                                                  {HeldInputIntegrator::backward_euler});
    double weight = 1.0, cost = 0.0, state_cost_gradient = 0.0, input_cost_gradient = 0.0;
    for (Eigen::Index k = 0; k < steps; ++k) {
        weight /= 26.0;
        const double state = 1.0 - 0.75 * weight;
        cost += 0.025 * (state * state + 1.0);
        state_cost_gradient += 0.05 * state * weight;
        input_cost_gradient += 0.05 * (state * (1.0 - weight) + 1.0);
    }
    near(implicit.transition.value(0), 1.0 - 0.75 * weight, 5e-14, "Backward Euler stiff state");
    near(implicit.transition.jacobian.state(0, 0), weight, 5e-14, "Backward Euler state derivative");
    near(implicit.transition.jacobian.input(0, 0), 1.0 - weight, 5e-14, "Backward Euler input derivative");
    near(implicit.integrated_cost.value, cost, 5e-14, "Backward Euler cost quadrature");
    near(implicit.integrated_cost.state_gradient(0), state_cost_gradient, 5e-14, "Backward Euler cost state derivative");
    near(implicit.integrated_cost.input_gradient(0), input_cost_gradient, 5e-14, "Backward Euler cost input derivative");
    const auto explicit_step = integrate_held_interval(system, initial, duration, steps);
    const double exact = 1.0 - 0.75 * std::exp(-100.0);
    check(std::abs(implicit.transition.value(0) - exact) < 2e-6 &&
              std::abs(explicit_step.transition.value(0) - exact) > 1e4,
          "Backward Euler is stable on the stiff grid where RK4 lies outside its stability region");
}

ContinuousShootingProblem integrator() {
    ContinuousShootingProblem p;
    p.system.state_dimension = p.system.input_dimension = 1;
    p.system.dynamics.value = [](double, const Vector&, const Vector& u, const Vector&) { return u; };
    p.system.dynamics.jacobian = [](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{coefficient(0), coefficient(1), Matrix(1, 0)};
    };
    p.sample_time = 0.5;
    p.horizon = 2;
    p.initial_state = scalar(0);
    p.running_cost = [](double, const Vector&, const Vector& u) {
        return StageObjectiveEvaluation{0.5 * u.squaredNorm(), scalar(0), u};
    };
    p.terminal_cost = [](double, const Vector&) { return ObjectiveEvaluation{0.0, scalar(0)}; };
    p.terminal_constraint.evaluate = [](double, const Vector& x) {
        return ValueJacobian{x, coefficient(1)};
    };
    p.terminal_constraint.lower = p.terminal_constraint.upper = scalar(1);
    p.input_rate.lower = scalar(-0.75);
    p.input_rate.upper = scalar(0.75);
    p.input_rate.previous_input = scalar(0);
    return p;
}

void test_constrained_solve_and_receding_horizon() {
    const auto problem = integrator();
    const auto solution = solve_multiple_shooting(problem);
    check(solution.complete() && solution.sampled_feasible && solution.first_input(),
          "Constrained continuous solve converges and supplies a command");
    near(solution.plan.controls(0, 0), 0.75, 2e-6, "First move is constrained by previous input");
    near(solution.plan.controls(0, 1), 1.25, 2e-6, "Second move reaches the terminal equality");
    near(solution.plan.states(0, 2), 1.0, 2e-6, "Terminal equality in continuous transcription");
    near(solution.plan.optimization.objective, 0.53125, 2e-6, "Quadrature scales the objective once");

    ContinuousNonlinearMpc controller(problem);
    const auto first = controller.solve(2.0, scalar(0), scalar(0));
    check(first.complete(), "Prepared continuous controller accepts its first plan");
    const auto impossible = controller.solve(2.5, scalar(0), scalar(-10));
    check(!impossible.complete() && !impossible.first_input(), "Failed rate-limited plan withholds the command");
    const auto recovered = controller.solve(2.5, scalar(0), scalar(1));
    check(recovered.complete(), "Continuous controller recovers after a failed plan");
    near(recovered.plan.controls(0, 0), 1.0, 2e-5, "Actual applied input overrides the problem seed");
}

void test_intersample_affine_grid_consistency() {
    // All values below are independently rounded from the exact binary
    // rationals t0+k*T and the actual held interval's midpoint.
    const std::vector<double> wide_nodes{-0x1.fffffffffffffp1023, -0x1.3ffffffffffffp1023,
        -0x1.ffffffffffffcp1021, 0x1.0000000000004p1021, 0x1.0000000000001p1023};
    const std::vector<double> wide_midpoints{-0x1.9ffffffffffffp1023, -0x1.bfffffffffffep1022,
        -0x1.ffffffffffffp1019, 0x1.4000000000002p1022};
    const std::vector<double> mixed_nodes{-0x1.fffffffffffffp1023, -0x1.67ffffffffffep1023,
        -0x1.9fffffffffffcp1022, -0x1.bffffffffffecp1020, 0x1.800000000000cp1021};
    const std::vector<double> mixed_midpoints{-0x1.b3fffffffffffp1023, -0x1.1bffffffffffep1023,
        -0x1.07ffffffffffcp1022, 0x1.400000000002cp1019};
    for (auto method : {HeldInputIntegrator::rk4, HeldInputIntegrator::backward_euler}) {
        for (const bool mixed : {false, true}) {
            const auto& nodes = mixed ? mixed_nodes : wide_nodes;
            const auto& midpoints = mixed ? mixed_midpoints : wide_midpoints;
            for (const bool violation : {false, true}) {
                ContinuousShootingProblem p;
                p.system.state_dimension = p.system.input_dimension = 1;
                p.horizon = 4;
                p.initial_time = nodes.front();
                p.sample_time = mixed ? 0x1.3000000000001p1022 : 0x1.8p1022;
                p.initial_state = p.lower_input = p.upper_input = scalar(0.);
                std::vector<double> paths, terminals;
                std::size_t dynamics_calls = 0, running_calls = 0;
                p.system.dynamics.value = [&](double, const Vector&, const Vector&, const Vector&) {
                    ++dynamics_calls;
                    return scalar(0.);
                };
                p.running_cost = [&](double, const Vector&, const Vector&) {
                    ++running_calls;
                    return StageObjectiveEvaluation{0., scalar(0.), scalar(0.)};
                };
                p.terminal_cost = [&](double t, const Vector&) {
                    terminals.push_back(t);
                    return ObjectiveEvaluation{0., scalar(0.)};
                };
                p.path_constraint.evaluate = [&](double t, const Vector&, const Vector&) {
                    paths.push_back(t);
                    // Smooth clock-dependent peak: for the mixed grid the
                    // old verifier was eight ulps away from this midpoint,
                    // missing the peak even though its late start was finite.
                    const double d = std::scalbn(t-midpoints.back(), -970);
                    return ValueJacobian{scalar(violation ? 2.*std::exp(-d*d) : 0.),
                                         Matrix::Zero(1, 2)};
                };
                p.path_constraint.upper = scalar(1.);
                ContinuousShootingOptions options;
                options.integration_substeps = 1;
                options.verification_substeps = 2;
                options.stepper.method = method;
                const auto check_result = [&](const ContinuousShootingResult& result, bool command) {
                    check(result.plan.complete() && result.sampled_feasible &&
                              result.plan.states.isZero(0.) && result.plan.controls.isZero(0.) &&
                              result.plan.optimization.iterations == 0 &&
                              result.plan.optimization.function_evaluations == 1 &&
                              result.plan.optimization.objective == 0.,
                          "Intersample grid must retain the exact sampled optimum");
                    check(result.intersample.evaluations == 4 &&
                              result.intersample.status == (violation ? IntersampleStatus::violation :
                                                                       IntersampleStatus::no_observed_violation) &&
                              command == !violation &&
                              result.intersample.maximum_violation == (violation ? 1. : 0.) &&
                              result.intersample.maximum_relaxed_violation == (violation ? 1. : 0.),
                          "Intersample grid must observe the exact represented interior clock");
                    check(paths.size() == 9 && terminals.size() == 1 && terminals.front() == nodes.back() &&
                              paths[0] == nodes.front(), "Expected sampled and verification callback counts");
                    for (int k = 0; k < 4; ++k) {
                        check(paths[1+k] == nodes[k] && paths[5+k] == midpoints[k],
                              "Verification starts from the same complete affine grid as sampled solve");
                    }
                    check(dynamics_calls == (method == HeldInputIntegrator::rk4 ? 128u : 32u) &&
                              running_calls == (method == HeldInputIntegrator::rk4 ? 16u : 4u),
                          "Grid consistency changes no requested interval work");
                };
                auto result = solve_multiple_shooting(p, {}, {}, options);
                check_result(result, result.first_input().has_value());
                paths.clear(); terminals.clear(); dynamics_calls = running_calls = 0;
                ContinuousNonlinearMpc controller(p, {}, options);
                result = controller.solve(p.initial_time, p.initial_state);
                check_result(result, result.first_input().has_value());
                paths.clear(); terminals.clear(); dynamics_calls = running_calls = 0;
                ContinuousNonlinearMpc iteration(p, {}, options);
                auto single = iteration.solve_iteration(p.initial_time, p.initial_state,
                    MpcIterationAcceptance::feasible_on_iteration_limit);
                check_result(single.result, single.command.has_value());
                paths.clear(); terminals.clear(); dynamics_calls = running_calls = 0;
                p.horizon = 8;
                bool rejected = false;
                try { (void)solve_multiple_shooting(p, {}, {}, options); }
                catch (const std::invalid_argument&) { rejected = true; }
                check(rejected && paths.empty() && terminals.empty() && dynamics_calls == 0 &&
                          running_calls == 0, "A genuinely nonrepresentable horizon fails before callbacks");
            }
        }
    }
}

void test_intersample_observation() {
    ContinuousShootingProblem p;
    p.system.state_dimension = 2;
    p.system.input_dimension = 1;
    p.system.dynamics.value = [](double, const Vector& x, const Vector& u, const Vector&) -> Vector {
        return (Vector(2) << x(1), u(0)).finished();
    };
    p.system.dynamics.jacobian = [](double, const Vector&, const Vector&, const Vector&) {
        return ModelJacobian{(Matrix(2, 2) << 0, 1, 0, 0).finished(),
                             (Matrix(2, 1) << 0, 1).finished(), Matrix(2, 0)};
    };
    p.sample_time = 1.0;
    p.horizon = 1;
    p.initial_state = Eigen::Vector2d(0, 1);
    p.running_cost = quadratic;
    p.terminal_cost = [](double, const Vector&) { return ObjectiveEvaluation{0.0, Vector::Zero(2)}; };
    p.lower_input = p.upper_input = scalar(-2);
    p.path_constraint.evaluate = [](double, const Vector& x, const Vector&) {
        return ValueJacobian{scalar(x(0)), (Matrix(1, 3) << 1, 0, 0).finished()};
    };
    p.path_constraint.upper = scalar(0.2);

    const auto sampled_only = solve_multiple_shooting(p);
    check(sampled_only.complete() && sampled_only.intersample.status == IntersampleStatus::not_checked,
          "Every shooting node satisfies the nodal problem");
    const auto checked = solve_multiple_shooting(p, {}, {}, {4, 2});
    check(checked.plan.complete() && checked.sampled_feasible && !checked.first_input() &&
              checked.intersample.status == IntersampleStatus::violation &&
              checked.intersample.evaluations == 1,
          "Observed intersample violation withholds the command from a sampled-feasible plan");
    near(checked.intersample.maximum_violation, 0.05, 2e-12, "Exact midpoint path violation");

    ContinuousNonlinearMpc controller(p, {}, {4, 2});
    check(controller.solve(0.0, Vector::Zero(2)).complete(), "First sampled and probed plan succeeds");
    check(!controller.solve(1.0, p.initial_state).first_input(), "Controller rejects an interior violation");
    check(controller.solve(1.0, Vector::Zero(2)).complete(), "Controller recovers at the scheduled sample");
    const auto probe_gated = controller.solve_iteration(2.0, p.initial_state,
        MpcIterationAcceptance::feasible_on_iteration_limit);
    check(probe_gated.result.sampled_feasible && !probe_gated.command &&
              probe_gated.result.intersample.status == IntersampleStatus::violation,
          "One-step policy also gates sampled-feasible controls on requested intersample probes");

    p.initial_state = Eigen::Vector2d(0.2, 0.25);
    p.path_constraint.upper = scalar(0.1);
    p.path_constraint.slack.linear = scalar(1);
    const auto softened = solve_multiple_shooting(p, {}, {}, {4, 4});
    check(softened.complete() && softened.first_input() &&
              softened.intersample.maximum_violation > 0.09 &&
              softened.intersample.maximum_relaxed_violation <= 1e-6,
          "Intersample verification reports physical deviation and uses the planned slack");
}

void test_one_iteration_policy() {
    auto p = integrator();
    p.horizon = 1;
    p.sample_time = 1.0;
    p.terminal_constraint = {};
    p.input_rate = {};
    p.lower_input = scalar(-2);
    p.upper_input = scalar(2);
    p.running_cost = [](double, const Vector&, const Vector& u) {
        const double exponential = std::exp(u(0));
        return StageObjectiveEvaluation{exponential + 0.5 * u.squaredNorm(), scalar(0),
                                        scalar(exponential + u(0))};
    };
    ContinuousNonlinearMpc controller(p);
    const auto strict = controller.solve_iteration(0.0, p.initial_state);
    const auto accepted = controller.solve_iteration(0.0, p.initial_state,
                                                       MpcIterationAcceptance::feasible_on_iteration_limit);
    check(!strict.command && accepted.command && accepted.result.sampled_feasible &&
              accepted.result.plan.optimization.iterations == 1 &&
              accepted.result.plan.optimization.status == NumericalStatus::max_iterations,
          "One-update continuous MPC retains the raw status and gates a feasible command on explicit policy");
}

} // namespace

int main() {
    test_held_interval();
    test_rk4_endpoint_weighted_range();
    test_rk4_tiny_endpoint_coefficient();
    test_rk4_shifted_stage_range();
    test_conditioned_numeric_shooting_parameters();
    test_value_only_backward_euler_derivatives();
    test_differentiated_backward_euler_requested_derivatives();
    test_implicit_mixed_scale_state();
    test_stiff_held_interval();
    test_constrained_solve_and_receding_horizon();
    test_intersample_observation();
    test_intersample_affine_grid_consistency();
    test_one_iteration_policy();
}
