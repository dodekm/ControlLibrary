#include <control_library/pid_tuning.hpp>
#include <iostream>

int main(){
    using namespace control_library;
    // Hypothetical stable thermal process model, no physical plant action.
    const PidTimeDelayModel plant{2.0,20.0,0.0,2.0};
    const auto fit=tune_pid_time_delay(plant,2.0);
    if(!fit.complete()){std::cerr<<fit.message<<'\n';return 1;}
    std::cout<<"SIMC PI: Kc="<<fit.controller_gain<<", Ti="<<fit.integral_time
             <<", Td="<<fit.derivative_time<<" s\nParallel gains: "<<fit.kp<<", "<<fit.ki<<", "<<fit.kd<<'\n';
    return 0;
}
