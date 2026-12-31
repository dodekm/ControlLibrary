// Independent genuine Eigen fixed Krylov/rank fixture; no I/O or actuation.
#include <ControlLibrary.h>
#include <float.h>
using namespace control_library::arduino_profile;
using control_library::embedded::Status;
typedef float R;typedef FixedDiscreteStateSpace<R,2,2,2> Model;
typedef FixedReachabilityMatrix<R,2,2,2> Reach;typedef FixedObservabilityMatrix<R,2,2,2> Observe;
static_assert(EIGEN_WORLD_VERSION==3&&EIGEN_MAJOR_VERSION==4&&EIGEN_MINOR_VERSION==1,"actual Eigen3.4.1 required");
extern "C" {
Model cl_krylov_model __attribute__((used));Reach cl_krylov_reach __attribute__((used));Observe cl_krylov_observe __attribute__((used));FixedPivotRankResult<R> cl_krylov_rank __attribute__((used));
volatile R cl_krylov_trial=R(1),cl_krylov_sink=R(0);volatile unsigned char cl_krylov_result=0xff,cl_krylov_subnormal=0xff,cl_krylov_observation=0;
}
static bool same_rank(const FixedPivotRankResult<R>& a,const FixedPivotRankResult<R>& b){return a.rank==b.rank&&a.rows==b.rows&&a.columns==b.columns&&a.relative_pivot_tolerance==b.relative_pivot_tolerance&&a.normalization_scale==b.normalization_scale&&a.largest_normalized_pivot==b.largest_normalized_pivot;}
void setup(){
  if (!control_library::arduino_pristine_external::profile_consistent()) return;
 auto& m=cl_krylov_model;const R s=cl_krylov_trial;m.sample_time=R(.5);m.A(0,1)=R(1);m.B(1,0)=s;m.C(0,0)=s;m.D(0,0)=R(128);
 auto& W=cl_krylov_reach;auto& O=cl_krylov_observe;auto& rr=cl_krylov_rank;
 bool ok=fixed_reachability_matrix<2>(m,W)==Status::ok&&W(0,0)==R(0)&&W(1,0)==s&&W(0,1)==R(0)&&W(1,1)==R(0)&&W(0,2)==s&&W(1,2)==R(0)&&W(0,3)==R(0)&&W(1,3)==R(0);
 ok=(fixed_observability_matrix<2>(m,O)==Status::ok&&O(0,0)==s&&O(0,1)==R(0)&&O(1,0)==R(0)&&O(1,1)==R(0)&&O(2,0)==R(0)&&O(2,1)==s&&O(3,0)==R(0)&&O(3,1)==R(0))&&ok;
 ok=(fixed_reachability_rank<2>(m,R(-1),rr)==Status::ok&&rr.rank==2&&rr.rows==2&&rr.columns==4&&rr.relative_pivot_tolerance==R(2)*Eigen::NumTraits<R>::epsilon())&&ok;
 ok=(fixed_observability_rank<2>(m,R(0),rr)==Status::ok&&rr.rank==2&&rr.rows==4&&rr.columns==2)&&ok;
 cl_krylov_sink=W(1,0)+W(0,2)+O(0,0)+O(2,1)+R(rr.rank);
 auto alias=m;ok=(fixed_reachability_matrix<1>(alias,alias.A)==Status::ok&&alias.A(1,0)==s&&alias.A(0,1)==R(0))&&ok;
 alias=m;ok=(fixed_observability_matrix<1>(alias,alias.A)==Status::ok&&alias.A(0,0)==s&&alias.A(1,1)==R(0))&&ok;
 // Strict absolute pivot tolerance excludes equality; native rank diagnostic.
 Eigen::Matrix<R,2,2> d;d.setZero();d(0,0)=R(8)*s;d(1,1)=R(2)*s;
 ok=(fixed_pivot_rank(d,R(.125),rr)==Status::ok&&rr.rank==2&&rr.normalization_scale==R(8))&&ok;
 ok=(fixed_pivot_rank(d,R(.25),rr)==Status::ok&&rr.rank==1&&rr.largest_normalized_pivot==s)&&ok;
 ok=(fixed_pivot_rank(d,R(1),rr)==Status::ok&&rr.rank==0)&&ok;
 const FixedPivotRankResult<R> prior=rr;d(0,0)=FLT_MAX;d(1,1)=FLT_MIN;
 ok=(fixed_pivot_rank(d,R(0),rr)==Status::numerical_failure&&same_rank(rr,prior))&&ok;
 // Independent explicit gradual-underflow contract marker: only claim this
 // fixture's subnormal control if actual nonzero native eta is observed.
 const volatile R eta=R(::ldexp(1.0,FLT_MIN_EXP-FLT_MANT_DIG));cl_krylov_subnormal=eta>R(0)?1:0;
 if(cl_krylov_subnormal==1){d(0,0)=R(3);d(1,1)=R(3)*eta;ok=(fixed_pivot_rank(d,R(0),rr)==Status::numerical_failure&&same_rank(rr,prior))&&ok;}
 FixedDiscreteStateSpace<R,2,0,0> empty;empty.sample_time=R(1);empty.A(0,0)=FLT_MAX;
 FixedReachabilityMatrix<R,2,0,3> er;FixedObservabilityMatrix<R,2,0,3> eo;
 ok=(fixed_reachability_matrix<3>(empty,er)==Status::ok&&er.rows()==2&&er.cols()==0&&er.size()==0)&&ok;
 ok=(fixed_observability_matrix<3>(empty,eo)==Status::ok&&eo.rows()==0&&eo.cols()==2&&eo.size()==0)&&ok;
 ok=(fixed_reachability_rank<3>(empty,R(0),rr)==Status::ok&&rr.rank==0&&rr.normalization_scale==R(0))&&ok;
 ok=(fixed_observability_rank<0>(m,R(-1),rr)==Status::ok&&rr.rank==0&&rr.rows==0&&rr.columns==2)&&ok;
 cl_krylov_result=ok&&s==R(1)?0:1;cl_krylov_observation=*reinterpret_cast<const volatile unsigned char*>(&m)^*reinterpret_cast<const volatile unsigned char*>(&W)^*reinterpret_cast<const volatile unsigned char*>(&O)^*reinterpret_cast<const volatile unsigned char*>(&rr);
}
void loop(){}
