#include <control_library/scheduled_state_feedback.hpp>
#include <cmath>

int main(){
    using namespace control_library;
    Vector rho(3);rho<<-2.,-.5,3.;
    const ScheduledStateFeedback s(rho,{Matrix::Constant(1,1,1.),Matrix::Constant(1,1,-2.),Matrix::Constant(1,1,5.)},
        {Vector::Constant(1,0.),Vector::Constant(1,4.),Vector::Constant(1,-3.)});
    const auto p=s.evaluate(1.);
    if(p.K.rows()!=1||std::abs(p.K(0,0)-1.)>1e-12||std::abs(p.bias(0)-1.)>1e-12)return 1;
    const auto u=s.control(1.,Vector::Constant(1,3.));
    if(u.size()!=1||std::abs(u(0)+2.)>1e-12)return 2;
    const auto clamped=s.evaluate(4.,ScheduleBoundary::clamp);
    return clamped.clamped&&clamped.parameter_used==3.&&clamped.K(0,0)==5.?0:3;
}
