// Generic simulated finite-horizon linear regulation design; no physical I/O.
#include <ControlLibrary.h>
using namespace control_library::arduino_profile;
using control_library::embedded::succeeded;
static volatile float coefficient=1.0f;
static volatile float gain_result=0.0f;
static volatile uint8_t status_result=0;
void setup(){
  if (!control_library::arduino_pristine_external::profile_consistent()) return;
  FixedDiscreteStateSpace<float,2,1,1> model;model.sample_time=0.1f;
  model.A(0,0)=coefficient;model.A(0,1)=0.125f;model.A(1,1)=0.875f;
  model.B(1,0)=0.25f;
  Eigen::Matrix<float,2,2> Q;Q.setIdentity();Eigen::Matrix<float,1,1> R;R(0,0)=1.0f;
  FixedLqrStepResult<float,2,1> step;step.value.setIdentity(); // terminal cost
  for (int k=0;k<4;++k) {
    // Reuse the value matrix in-place across backward steps; only the
    // earliest gain remains, not an entire finite-horizon gain sequence.
    if (!succeeded(fixed_lqr_backward_step(model,Q,R,step.value,-1.0f,step))){status_result=0;return;}
  }
  gain_result=step.gain(0,0)+step.gain(0,1);status_result=1;
}
void loop(){}
