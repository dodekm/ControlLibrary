#include <control_library/scenario_nmpc.hpp>
#include <control_library/tube_nonlinear_mpc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace control_library;
namespace {
using Clock = std::chrono::steady_clock;
Vector one(double x) { return Vector::Constant(1,x); }
Matrix scalar(double x) { return Matrix::Constant(1,1,x); }
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
double ms(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
struct Summary { double median,p95; };
Summary summary(std::vector<double> values) {
    std::sort(values.begin(),values.end());
    return {values.at(values.size()/2),values.at(static_cast<std::size_t>(std::ceil(.95*values.size()))-1)};
}

ScenarioNmpcProblem scenario_problem(int count) {
    ScenarioNmpcProblem p;
    p.system = {1,1,1,0,1.,{}, {}};
    p.system.transition.value=[](double,const Vector& x,const Vector& u,const Vector& d)->Vector {
        return one(x(0)+u(0)+.125*x(0)*x(0)+d(0));
    };
    p.system.transition.jacobian=[](double,const Vector& x,const Vector&,const Vector&) {
        return ModelJacobian{scalar(1+.25*x(0)),scalar(1),scalar(1)};
    };
    p.horizon=2; p.initial_state=one(0);
    const std::vector<double> ds = count==1 ? std::vector<double>{.5} : std::vector<double>{-1.,-.5,.5,1.};
    for (int i=0;i<count;++i) {
        NmpcScenario s;
        s.parameters=(Matrix(1,2)<<ds[static_cast<std::size_t>(i)],0).finished();
        s.groups={0,i+1};
        p.scenarios.push_back(s);
    }
    p.stage_cost=[](double,const Vector& x,const Vector& u,const Vector&) {
        const double v=u(0)+.125*x(0)*x(0);
        return StageObjectiveEvaluation{.5*v*v,one(.25*x(0)*v),one(v)};
    };
    p.terminal_cost=[](double,const Vector& x) { return ObjectiveEvaluation{.5*x.squaredNorm(),x}; };
    p.input_lower=one(-1); p.input_upper=one(1);
    p.state_lower=Matrix::Constant(1,3,-2); p.state_upper=Matrix::Constant(1,3,2);
    return p;
}
void validate_scenario(const ScenarioNmpcProblem& p,const ScenarioNmpcResult& r) {
    require(r.complete() && r.first_input() && r.states.size()==p.scenarios.size() &&
            r.inputs.size()==p.scenarios.size(),"scenario solve failed");
    const double root=p.scenarios.size()==1 ? -1./6 : 0.;
    const double expected_cost=p.scenarios.size()==1 ? 1./24 : .15625;
    require(std::abs((*r.first_input())(0)-root)<3e-6 &&
            std::abs(r.optimization.objective-expected_cost)<3e-6 &&
            r.optimization.feasibility_residual<=1e-6 && r.optimization.stationarity_residual<=1e-5,
            "scenario analytic objective, root or KKT failed");
    for (std::size_t i=0;i<p.scenarios.size();++i) {
        const double d=p.scenarios[i].parameters(0,0);
        const double x1=root+d, recourse=-x1/2-.125*x1*x1;
        require(std::abs(r.inputs[i](0,0)-root)<3e-6 && std::abs(r.states[i](0,1)-x1)<3e-6 &&
                std::abs(r.inputs[i](0,1)-recourse)<3e-6 && std::abs(r.states[i](0,2)-x1/2)<3e-6 &&
                r.states[i].cwiseAbs().maxCoeff()<=2+1e-7 && r.inputs[i].cwiseAbs().maxCoeff()<=1+1e-7,
                "scenario causal trajectory reference failed");
    }
}
void scenario_case(int count) {
    const auto p=scenario_problem(count);
    NonlinearProgramOptions opts;
    opts.feasibility_tolerance=1e-8; opts.optimality_tolerance=1e-7;
    std::vector<double> setup_times, solve_times;
    double checksum=0; Eigen::Index iterations=-1,evaluations=-1;
    for (int run=-1;run<7;++run) {
        auto start=Clock::now();
        ScenarioNmpc controller(p,opts);
        const double setup=ms(start);
        start=Clock::now();
        const auto result=controller.solve(0,one(0));
        const double elapsed=ms(start);
        validate_scenario(p,result);
        if (run==0) { iterations=result.optimization.iterations; evaluations=result.optimization.function_evaluations; }
        if (run>=0) {
            require(iterations==result.optimization.iterations && evaluations==result.optimization.function_evaluations,
                    "scenario work changed across repetitions");
            setup_times.push_back(setup); solve_times.push_back(elapsed);
            checksum+=result.optimization.objective+(*result.first_input())(0);
        }
    }
    const auto a=summary(setup_times),b=summary(solve_times);
    std::cout << "scenario,scenarios=" << count << ",horizon=2,samples=7,iterations=" << iterations
              << ",evaluations=" << evaluations << ",setup_median_ms=" << a.median << ",setup_p95_ms=" << a.p95
              << ",solve_median_ms=" << b.median << ",solve_p95_ms=" << b.p95 << ",checksum=" << checksum << '\n';
}

MultipleShootingProblem tube_problem() {
    MultipleShootingProblem p;
    p.system.state_dimension=1; p.system.input_dimension=1; p.system.sample_time=.125;
    p.system.transition.value=[](double,const Vector& x,const Vector& u,const Vector&)->Vector {
        return one(.5*x(0)+u(0)+.125*std::sin(x(0)));
    };
    p.system.transition.jacobian=[](double,const Vector& x,const Vector&,const Vector&) {
        return ModelJacobian{scalar(.5+.125*std::cos(x(0))),scalar(1),Matrix(1,0)};
    };
    p.horizon=2; p.lower_state=Matrix::Constant(1,3,-1); p.upper_state=Matrix::Constant(1,3,1);
    p.lower_input=one(-.5); p.upper_input=one(.5);
    p.stage_cost=[](double,const Vector& x,const Vector& u) {
        const double d=u(0)-.125;
        return StageObjectiveEvaluation{.5*(d*d+x(0)*x(0)),x,one(d)};
    };
    p.terminal_cost=[](double,const Vector& x) { return ObjectiveEvaluation{.5*x.squaredNorm(),x}; };
    return p;
}
void tube_case() {
    const auto p=tube_problem();
    const double contraction=affine_input_contraction_bound(scalar(.5),scalar(1),scalar(.25),.125);
    std::vector<double> setup_times,update_times;
    double checksum=0,worst_error=0; Eigen::Index iterations=-1,evaluations=-1;
    for (int run=-1;run<7;++run) {
        auto start=Clock::now();
        TubeNonlinearMpc controller(p,scalar(.25),one(.125),contraction);
        const double setup=ms(start);
        require(controller.preparation_status()==NumericalStatus::success &&
                controller.state_radius()>=.2 && controller.state_radius()<.2+1e-12 &&
                controller.input_margin()(0)>=.05 && controller.input_margin()(0)<.05+1e-12,
                "tube certified margins differ from geometric reference");
        double x=.5, previous_w=0; Eigen::Index total_iterations=0,total_evaluations=0;
        for (int k=0;k<8;++k) {
            start=Clock::now();
            const auto result=controller.update(k*.125,one(x));
            const double elapsed=ms(start);
            require(result.complete() && result.command && result.plan.complete() &&
                    result.plan.optimization.feasibility_residual<=1e-6 &&
                    result.plan.optimization.stationarity_residual<=1e-5,"tube update failed");
            const double z=result.verified_nominal_states(0,0), v=result.plan.controls(0,0);
            const double u=(*result.command)(0), next_z=.5*z+v+.125*std::sin(z);
            const double err=std::max({std::abs(result.error(0)-(x-z)),std::abs(u-(v-.25*(x-z))),
                                       std::abs(result.verified_nominal_states(0,1)-next_z)});
            require(err<1e-12 && std::abs(x)<=1+1e-8 && std::abs(u)<=.5+1e-8 &&
                    std::abs(result.error(0))<=controller.state_radius()+1e-8 &&
                    (k==0 ? !result.disturbance : result.disturbance &&
                     std::abs((*result.disturbance)(0)-previous_w)<1e-12),"tube recurrence or physical bounds failed");
            previous_w=k%2==0?.0625:-.03125;
            x=.5*x+u+.125*std::sin(x)+previous_w;
            require(std::abs(x-next_z)<=controller.state_radius()+1e-8,"tube next-state certificate failed");
            total_iterations+=result.plan.optimization.iterations;
            total_evaluations+=result.plan.optimization.function_evaluations;
            if (run>=0) { update_times.push_back(elapsed); checksum+=u+result.plan.optimization.objective; worst_error=std::max(worst_error,err); }
        }
        if (run==0) { iterations=total_iterations; evaluations=total_evaluations; }
        if (run>=0) {
            require(iterations==total_iterations && evaluations==total_evaluations,"tube work changed across repetitions");
            setup_times.push_back(setup);
        }
    }
    const auto a=summary(setup_times),b=summary(update_times);
    std::cout << "tube,n=1,horizon=2,updates_per_run=8,runs=7,rho=" << contraction
              << ",radius=0.2,input_margin=0.05,iterations=" << iterations << ",evaluations=" << evaluations
              << ",setup_median_ms=" << a.median << ",setup_p95_ms=" << a.p95
              << ",update_median_ms=" << b.median << ",update_p95_ms=" << b.p95
              << ",max_recurrence_error=" << worst_error << ",checksum=" << checksum << '\n';
}
} // namespace
int main() {
    std::cout << std::scientific << std::setprecision(9);
    scenario_case(1); scenario_case(4); tube_case();
}
