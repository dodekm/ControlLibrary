#include <control_library/pid_tuning.hpp>
#include <control_library/controllers.hpp>
#include <cmath>
#include <iostream>
int main(){
 using namespace control_library;
 const auto fit=tune_pid_time_delay({-2.,20.,0.,2.},2.);
 if(!fit.complete()||fit.controller_gain!=-2.5||fit.integral_time!=16.||fit.kp!=-2.5||fit.ki!=-.15625||fit.kd!=0.)return 1;
 PidOptions opt;opt.kp=fit.kp;opt.ki=fit.ki;opt.kd=fit.kd;opt.sample_time=.1;opt.minimum_output=-10.;opt.maximum_output=10.;
 if(!(opt.kp<0.&&opt.ki<0.&&opt.kd==0.&&opt.sample_time>0.&&opt.minimum_output<opt.maximum_output))return 2;
 std::cout<<"PID_TUNING_ISOLATED_PREFIX_CONSUMER_PASS\n";
 return 0;
}
