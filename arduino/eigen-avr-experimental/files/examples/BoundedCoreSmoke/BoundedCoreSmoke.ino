// Runtime-shape finite-capacity real Eigen owned storage + validated Map.
// Exact observed bare-AVR primitive fixture; Arduino package itself pending.
#include <ControlLibraryEigenPristineAVR.h>
using namespace control_library::arduino_profile;
using Store=BoundedMatrixType<float,4,4>::type;
volatile float bounded_seed=1.f;
volatile float bounded_results[8];
volatile uint8_t bounded_status;
void setup(){
  bool pass=control_library::arduino_pristine_external::profile_consistent();
  Store A,B,C;
  float* const a_storage=A.data();
  pass &= try_resize(A,2,3)==StorageStatus::ok;
  pass &= try_resize(B,3,2)==StorageStatus::ok;
  pass &= try_resize(C,2,2)==StorageStatus::ok;
  pass &= A.data()==a_storage;
  const float seed=bounded_seed;
  A<<seed,2.f,3.f,4.f,5.f,6.f;B<<2.f,0.f,1.f,1.f,0.f,2.f;
  C.noalias()=A.lazyProduct(B);
  bounded_results[0]=C(0,0);bounded_results[1]=C(0,1);
  bounded_results[2]=C(1,0);bounded_results[3]=C(1,1);
  pass &= C(0,0)==4.f && C(0,1)==8.f && C(1,0)==13.f && C(1,1)==17.f;
  pass &= try_resize(A,5,1)==StorageStatus::exceeds_capacity && A.rows()==2 && A.cols()==3 && A.data()==a_storage;
  pass &= try_resize(A,-1,1)==StorageStatus::negative_shape && A.rows()==2 && A.cols()==3;
  pass &= try_resize(A,0,4)==StorageStatus::ok && A.size()==0 && A.data()==a_storage;
  float raw[4]={seed,2.f,3.f,4.f};
  pass &= validate_map_buffer(raw,4,2,2)==StorageStatus::ok;
  pass &= validate_map_buffer(raw,3,2,2)==StorageStatus::exceeds_capacity;
  pass &= validate_map_buffer(raw,4,-1,2)==StorageStatus::negative_shape;
  pass &= validate_map_buffer<float>(0,0,1,1)==StorageStatus::null_buffer;
  pass &= validate_map_buffer<float>(0,0,0,4)==StorageStatus::ok;
  Eigen::Map<Eigen::Matrix<float,Eigen::Dynamic,Eigen::Dynamic>,Eigen::Unaligned> M(raw,2,2);
  bounded_results[4]=M(0,0);bounded_results[5]=M(0,1);bounded_results[6]=M(1,0);bounded_results[7]=M(1,1);
  pass &= M(0,0)==1.f && M(0,1)==3.f && M(1,0)==2.f && M(1,1)==4.f;
  bounded_status=pass?1u:0u;
}
void loop(){}

