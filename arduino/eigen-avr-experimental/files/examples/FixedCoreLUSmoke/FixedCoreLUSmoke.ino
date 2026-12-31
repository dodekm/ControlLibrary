// Genuine Eigen fixed Core/LU smoke, ordinary benign exact data. Compile and
// size first; no physical upload. Use volatile outputs to retain computation.
#include <ControlLibraryEigenPristineAVR.h>
volatile float fixed_seed=2.0f;
volatile float fixed_results[6];
volatile uint8_t fixed_status;
void setup(){
  using Eigen::Matrix;
  using Eigen::Vector2f;
  bool pass=control_library::arduino_pristine_external::profile_consistent();
  Matrix<float,2,2> A,B,C;
  const float seed=fixed_seed;
  A<<seed,3.f,1.f,4.f; B<<5.f,2.f,1.f,-1.f;
  C.noalias()=A*B;
  Vector2f rhs; rhs<<8.f,9.f;
  Vector2f x=A.partialPivLu().solve(rhs);
  fixed_results[0]=C(0,0);fixed_results[1]=C(0,1);
  fixed_results[2]=C(1,0);fixed_results[3]=C(1,1);
  fixed_results[4]=x(0);fixed_results[5]=x(1);
  pass &= C(0,0)==13.f && C(0,1)==1.f && C(1,0)==9.f && C(1,1)==-2.f && x(0)==1.f && x(1)==2.f;
  fixed_status=pass?1u:0u;
}
void loop(){}

