// Simulated discrete-model Gramian calculation only; no physical operation.
#include <ControlLibrary.h>
using namespace control_library::arduino_profile;
using control_library::embedded::succeeded;
static volatile float result=0.0f;
void setup() {
  if (!control_library::arduino_pristine_external::profile_consistent()) return;
  FixedDiscreteStateSpace<float,2,1,1> model;model.sample_time=0.1f;
  model.A(0,0)=0.5f;model.A(0,1)=0.25f;model.A(1,1)=0.5f;
  model.B(1,0)=1.0f;model.C(0,0)=1.0f;
  Eigen::Matrix<float,2,2> W;
  if (!succeeded(fixed_reachability_gramian(model,4,W))) {result=-1.0f;return;}
  const float reach_trace=W(0,0)+W(1,1);
  // Reuse result storage when only one Gramian is needed at a time.
  if (!succeeded(fixed_observability_gramian(model,4,W))) {result=-2.0f;return;}
  result=reach_trace+W(0,0)+W(1,1);
}
void loop() {}
