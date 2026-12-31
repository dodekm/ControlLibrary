// Source-only generated independent finite-horizon Gramian known-answer fixture.
#include <ControlLibrary.h>
// No I/O, peripherals, heap allocation or physical actuation.
#include <float.h>
using namespace control_library::arduino_profile;
using control_library::embedded::Status;
typedef float R;
typedef FixedDiscreteStateSpace<R,2,2,2> Model;
typedef Eigen::Matrix<R,2,2> Mat;
static_assert(EIGEN_WORLD_VERSION==3&&EIGEN_MAJOR_VERSION==4&&EIGEN_MINOR_VERSION==1,"actual Eigen3.4.1 required");
extern "C" {
Model cl_gramian_model __attribute__((used));
Mat cl_gramian_reach __attribute__((used)),cl_gramian_observe __attribute__((used));
volatile R cl_gramian_trial=R(1),cl_gramian_sink=R(0);
volatile unsigned char cl_gramian_result=0xff,cl_gramian_observation=0;
}
static bool same(const Mat& x,R aa,R ab,R bb){return x(0,0)==aa&&x(0,1)==ab&&x(1,0)==ab&&x(1,1)==bb;}
void setup(){
  if (!control_library::arduino_pristine_external::profile_consistent()) return;
 auto& m=cl_gramian_model; const R s=cl_gramian_trial;const R s2=s*s;
 m.sample_time=R(.5);m.A(0,0)=R(.5);m.A(1,1)=R(.25);m.B(0,0)=s;m.B(1,0)=R(2)*s;m.C(0,0)=R(3)*s;m.C(0,1)=R(4)*s;m.D(0,0)=R(1024);
 auto& W=cl_gramian_reach;auto& V=cl_gramian_observe;
 bool ok=fixed_reachability_gramian(m,3,W)==Status::ok&&same(W,R(1.3125)*s2,R(2.28125)*s2,R(4.265625)*s2);
 ok=(fixed_observability_gramian(m,3,V)==Status::ok&&same(V,R(11.8125)*s2,R(13.6875)*s2,R(17.0625)*s2))&&ok;
 cl_gramian_sink=W(0,0)+W(1,1)+V(0,0)+V(1,1);
 // Range refusal preserves previous complete matrix, not a partially updated result.
 Model alias=m;alias.A(0,0)=FLT_MAX;
 ok=(fixed_reachability_gramian(alias,2,W)==Status::numerical_failure&&same(W,R(1.3125)*s2,R(2.28125)*s2,R(4.265625)*s2))&&ok;
 alias=m;ok=(fixed_reachability_gramian(alias,3,alias.A)==Status::ok&&same(alias.A,R(1.3125)*s2,R(2.28125)*s2,R(4.265625)*s2))&&ok;
 alias=m;ok=(fixed_observability_gramian(alias,3,alias.A)==Status::ok&&same(alias.A,R(11.8125)*s2,R(13.6875)*s2,R(17.0625)*s2))&&ok;
 // Actual MIMO swap, independently computed finite-horizon sums (5I,25I).
 alias=Model();alias.sample_time=R(1);alias.A(0,1)=alias.A(1,0)=R(1);
 alias.B(0,0)=s;alias.B(1,1)=R(2)*s;alias.C(0,0)=R(3)*s;alias.C(1,1)=R(4)*s;
 ok=(fixed_reachability_gramian(alias,2,W)==Status::ok&&same(W,R(5)*s2,R(0),R(5)*s2))&&ok;
 ok=(fixed_observability_gramian(alias,2,V)==Status::ok&&same(V,R(25)*s2,R(0),R(25)*s2))&&ok;
 // A genuine fixed Eigen zero-column/row model must compile and return zero.
 FixedDiscreteStateSpace<R,2,0,0> empty;empty.sample_time=R(1);empty.A(0,0)=FLT_MAX;
 ok=(fixed_reachability_gramian(empty,INT64_MAX,W)==Status::ok&&same(W,R(0),R(0),R(0)))&&ok;
 ok=(fixed_observability_gramian(empty,INT64_MAX,V)==Status::ok&&same(V,R(0),R(0),R(0)))&&ok;
 ok=(fixed_reachability_gramian(m,0,W)==Status::ok&&same(W,R(0),R(0),R(0)))&&ok;
 ok=(fixed_observability_gramian(m,-1,V)==Status::invalid_input&&same(V,R(0),R(0),R(0)))&&ok;
 cl_gramian_result=ok&&s==R(1)?0:1;
 cl_gramian_observation=*reinterpret_cast<const volatile unsigned char*>(&m)^*reinterpret_cast<const volatile unsigned char*>(&W)^*reinterpret_cast<const volatile unsigned char*>(&V);
}
void loop(){}
