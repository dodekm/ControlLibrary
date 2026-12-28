#include <control_library/tube_nonlinear_mpc.hpp>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

using namespace control_library;
namespace {
Vector one(double value) { return Vector::Constant(1,value); }
Matrix scalar(double value) { return Matrix::Constant(1,1,value); }
double plant(double speed, double input) {
    return .5*speed + input + .125*std::sin(speed);
}
} // namespace

int main() {
    try {
        // Sampled speed model: x[k+1] = .5*x[k] + u[k] + .125*sin(x[k]) + w[k].
        // Since |d(.125*sin(x))/dx| <= .125 globally, K=.25 gives the
        // certified infinity-norm contraction bound |.5-K|+.125 = .375.
        MultipleShootingProblem problem;
        problem.system.state_dimension = 1;
        problem.system.input_dimension = 1;
        problem.system.sample_time = .125;
        problem.system.transition.value = [](double,const Vector& x,const Vector& u,const Vector&) {
            return one(plant(x(0),u(0)));
        };
        problem.system.transition.jacobian = [](double,const Vector& x,const Vector&,const Vector&) {
            return ModelJacobian{scalar(.5+.125*std::cos(x(0))),scalar(1),Matrix(1,0)};
        };
        problem.horizon = 2;
        problem.lower_state = Matrix::Constant(1,3,-1);
        problem.upper_state = Matrix::Constant(1,3,1);
        problem.lower_input = one(-.5);
        problem.upper_input = one(.5);
        problem.stage_cost = [](double,const Vector& x,const Vector& u) {
            const double input_error = u(0)-.125;
            return StageObjectiveEvaluation{.5*(x(0)*x(0)+input_error*input_error),x,one(input_error)};
        };
        problem.terminal_cost = [](double,const Vector& x) {
            return ObjectiveEvaluation{.5*x.squaredNorm(),x};
        };
        const Matrix gain = scalar(.25);
        const double rho = affine_input_contraction_bound(scalar(.5),scalar(1),gain,.125);
        TubeNonlinearMpc controller(problem,gain,one(.125),rho);
        if (controller.preparation_status()!=NumericalStatus::success || rho>=1 ||
            controller.state_radius()<.2 || controller.state_radius()>.2+1e-12 ||
            controller.input_margin()(0)<.05 || controller.input_margin()(0)>.05+1e-12)
            throw std::runtime_error("Tube preparation failed its analytical support checks");

        double measured=.5, previous_disturbance=0;
        std::cout << std::fixed << std::setprecision(6)
                  << "Certified contraction bound: " << rho << "\n"
                  << "Tube radius: " << controller.state_radius()
                  << ", input tightening: " << controller.input_margin()(0) << "\n"
                  << "sample,speed,nominal_speed,error,command,disturbance\n";
        for (int k=0;k<12;++k) {
            const auto result=controller.update(k*.125,one(measured));
            if (!result.complete() || !result.command || !result.command->allFinite() ||
                !result.plan.complete() || result.verified_nominal_states.cols()!=3)
                throw std::runtime_error("No verified command is available");
            const double nominal=result.verified_nominal_states(0,0);
            const double applied=(*result.command)(0);
            const double nominal_input=result.plan.controls(0,0);
            const double next_nominal=plant(nominal,nominal_input);
            if (std::abs(measured)>1+1e-9 || std::abs(applied)>.5+1e-9 ||
                std::abs(result.error(0)-(measured-nominal))>1e-12 ||
                std::abs(result.error(0))>controller.state_radius()+1e-9 ||
                std::abs(applied-(nominal_input-.25*result.error(0)))>1e-12 ||
                std::abs(result.verified_nominal_states(0,1)-next_nominal)>1e-12 ||
                (k==0 ? result.disturbance.has_value() :
                 !result.disturbance || std::abs((*result.disturbance)(0)-previous_disturbance)>1e-12))
                throw std::runtime_error("A sampled limit or recurrence check failed");
            const double disturbance=k%2==0?.0625:-.03125;
            std::cout << k << ',' << measured << ',' << nominal << ',' << result.error(0) << ','
                      << applied << ',' << disturbance << '\n';
            measured=plant(measured,applied)+disturbance;
            if (std::abs(measured-next_nominal)>controller.state_radius()+1e-9)
                throw std::runtime_error("The simulated disturbance left the certified tube");
            previous_disturbance=disturbance;
        }
        std::cout << "Sampled checks completed. The tube does not certify intersample behavior or recursive feasibility.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Nonlinear tube speed example failed: " << error.what() << '\n';
        return 1;
    }
}
