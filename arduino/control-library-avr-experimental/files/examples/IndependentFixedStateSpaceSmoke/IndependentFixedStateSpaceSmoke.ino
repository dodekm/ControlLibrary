// Local genuine Eigen fixed-state-space compile/link fixture; no I/O or actuation.
#include <ControlLibrary.h>
#include <float.h>
using namespace control_library::arduino_profile;
using control_library::embedded::Status;
typedef float R;
typedef FixedDiscreteStateSpace<R,2,2,2> Model;
typedef FixedDiscreteObserver<R,2,2,2> Observer;
static_assert(EIGEN_WORLD_VERSION==3&&EIGEN_MAJOR_VERSION==4&&EIGEN_MINOR_VERSION==1,"actual Eigen3.4.1 required");
extern "C" {
Model cl_fixed_model __attribute__((used));Observer cl_fixed_observer __attribute__((used));
Model::State cl_fixed_state __attribute__((used)),cl_fixed_next __attribute__((used));
volatile R cl_fixed_input=R(2),cl_fixed_sink=R(0);volatile unsigned char cl_fixed_result=0xff,cl_fixed_observation=0;
}
void setup(){
  if (!control_library::arduino_pristine_external::profile_consistent()) return;
 auto& m=cl_fixed_model;m.sample_time=R(.5);m.A(0,0)=R(1);m.A(0,1)=R(1);m.A(1,1)=R(2);m.B(0,0)=R(1);m.B(1,0)=R(.5);m.B(1,1)=R(-1);m.C(0,0)=R(1);m.C(1,1)=R(1);m.D(0,0)=R(.25);m.D(1,1)=R(.5);
 const R x0=cl_fixed_input;cl_fixed_state(0)=x0;cl_fixed_state(1)=R(3);Model::Input u;u(0)=R(4);u(1)=R(5);Model::Output y;
 bool ok=(fixed_discrete_step(m,cl_fixed_state,u,cl_fixed_next)==Status::ok&&cl_fixed_next(0)==x0+R(7)&&cl_fixed_next(1)==R(3));
 ok=ok&&(fixed_discrete_output(m,cl_fixed_state,u,y)==Status::ok&&y(0)==x0+R(1)&&y(1)==R(5.5));
 Observer::Gain gain;gain(0,0)=R(.5);gain(0,1)=R(0);gain(1,0)=R(1);gain(1,1)=R(.25);Model::Output measurement;measurement(0)=x0+R(2);measurement(1)=R(3.5);
 ok=ok&&(cl_fixed_observer.configure(m,gain,cl_fixed_state)==Status::ok&&cl_fixed_observer.step(u,measurement,cl_fixed_next)==Status::ok&&cl_fixed_next(0)==x0+R(7.5)&&cl_fixed_next(1)==R(3.5));
 Eigen::Matrix<R,2,2>K;K.setZero();K(0,0)=R(.5);K(1,1)=R(.5);Model::State ref;ref(0)=x0;ref(1)=R(3);Model::Input ff;ff(0)=R(1);ff(1)=R(2);ok=ok&&(fixed_state_feedback(K,cl_fixed_next,ref,ff,ff)==Status::ok&&ff(0)==R(-2.75)&&ff(1)==R(1.75));
 // Actual Eigen zero-channel matrix instantiation, not a custom sentinel type.
 FixedDiscreteStateSpace<R,1,0,0> empty;empty.sample_time=R(1);empty.A(0,0)=R(2);Eigen::Matrix<R,1,1> z;z(0)=x0;Eigen::Matrix<R,0,1> none;Eigen::Matrix<R,0,1> output;
 ok=ok&&(fixed_discrete_step(empty,z,none,z)==Status::ok&&z(0)==R(2)*x0&&fixed_discrete_output(empty,z,none,output)==Status::ok&&output.size()==0);
 FixedDiscreteObserver<R,1,0,0> zero_obs;FixedDiscreteObserver<R,1,0,0>::Gain zero_gain;ok=ok&&(zero_obs.configure(empty,zero_gain,z)==Status::ok&&zero_obs.step(none,output,z)==Status::ok&&z(0)==R(4)*x0);
 cl_fixed_sink=cl_fixed_next(0)+cl_fixed_next(1)+ff(0)+ff(1)+z(0);cl_fixed_result=ok&&x0==R(2)?0:1;
 cl_fixed_observation=*reinterpret_cast<const volatile unsigned char*>(&cl_fixed_model)^*reinterpret_cast<const volatile unsigned char*>(&cl_fixed_observer)^*reinterpret_cast<const volatile unsigned char*>(&cl_fixed_state)^*reinterpret_cast<const volatile unsigned char*>(&cl_fixed_next);
}
void loop(){}
