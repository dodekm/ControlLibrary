// Optional portable v2 compile/link and controlled known-answer fixture; no I/O.
#include <ControlLibrary.h>
using namespace control_library::embedded;
static volatile double sample=double(2);
static volatile bool passed=false;
static volatile double sink=double(0);
void setup(){
  if (!control_library::arduino_pristine_external::profile_consistent()) return;
 using R=double; R input=sample,out=R(99); bool ok=true;
 ok=ok&&(clamp_value(input,R(0),R(1),out)==Status::ok&&out==R(1));
 ok=ok&&(dead_zone(input,R(.5),out)==Status::ok&&out==R(1.5));
 SlewRateLimiter<R> rate; ok=ok&&(rate.configure(R(.5),R(2),R(1),R(0))==Status::ok&&rate.step(input,out)==Status::ok&&out==R(1));
 FirstOrderLowPass<R> lp; ok=ok&&(lp.configure(R(1),R(1),R(0))==Status::ok&&lp.step(input,out)==Status::ok&&out==R(1));
 FixedMovingAverage<R,3> avg; ok=ok&&(avg.configure(R(0))==Status::ok&&avg.step(input*R(3),out)==Status::ok&&out==input);
 RunningMoments<R> moments; ok=ok&&(moments.update(R(1))==Status::ok&&moments.update(input)==Status::ok&&moments.mean(out)==Status::ok&&out==R(1.5)&&moments.population_variance(out)==Status::ok&&out==R(.25));
 ScalarKalmanOptions<R> cfg; cfg.b=R(1);cfg.q=R(1);cfg.r=R(2);
 ScalarKalmanFilter<R> f; ScalarKalmanUpdate<R> z;
 ok=ok&&(f.configure(cfg,R(0),R(1))==Status::ok&&f.step(input,R(4),z)==Status::ok&&z.estimate==R(3)&&z.variance==R(1)&&z.gain==R(.5));
 sink=ok?z.estimate:R(-1);passed=ok;
}
void loop(){}
