// Genuine Eigen fixed matrices, simulated plant and observer only; no pin I/O.
#include <ControlLibrary.h>
using namespace control_library::arduino_profile;
using control_library::embedded::succeeded;
using R=float;
static FixedDiscreteStateSpace<R,2,1,1> model;
static FixedDiscreteObserver<R,2,1,1> observer;
static Eigen::Matrix<R,2,1> state;
static Eigen::Matrix<R,1,2> feedback;
static uint32_t previous_us;
static bool ready;
void setup() {
  if (!control_library::arduino_pristine_external::profile_consistent()) return;
  model.sample_time=0.1f;
  model.A(0,0)=0.875f;model.A(0,1)=0.125f;model.A(1,1)=0.75f;
  model.B(0,0)=0.125f;model.B(1,0)=0.25f;model.C(0,0)=1.0f;
  state.setZero();feedback(0,0)=0.25f;feedback(0,1)=0.125f;
  Eigen::Matrix<R,2,1> zero, gain;zero.setZero();gain(0)=0.25f;gain(1)=0.125f;
  ready=succeeded(observer.configure(model,gain,zero));
  previous_us=static_cast<uint32_t>(micros());
}
void loop() {
  if (!ready) return;
  const uint32_t now=static_cast<uint32_t>(micros());
  const uint32_t elapsed=static_cast<uint32_t>(now-previous_us);
  if (elapsed < UINT32_C(100000))return;
  previous_us=now;
  if (elapsed > UINT32_C(150000))return; // reject a missed fixed interval
  Eigen::Matrix<R,2,1> reference,next,estimate;reference(0)=1.0f;reference(1)=0.0f;
  Eigen::Matrix<R,1,1> feedforward,input,measurement;feedforward(0)=0.5f;
  // Start-node estimate/command, measurement, then propagate both to next node.
  if (!succeeded(fixed_state_feedback(feedback,observer.state(),reference,feedforward,input))||
      !succeeded(fixed_discrete_output(model,state,input,measurement))||
      !succeeded(fixed_discrete_step(model,state,input,next))||
      !succeeded(observer.step(input,measurement,estimate))) {ready=false;return;}
  state=next;
  static volatile R sink=0.0f;sink=estimate(0)+state(0)+input(0);
}
