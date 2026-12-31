// Portable scalar Kalman tiny-covariance regression; ordinary exact control too.
// Offline debugger-visible counters only, no sensor or physical actuator.
#include <ControlLibrary.h>
using namespace control_library::embedded;
volatile double volatile_one=1.0;
volatile uint16_t kalman_controls=0;
volatile uint16_t kalman_failures=0;
volatile uint8_t kalman_status=0;
static void check(bool passed,const char*){++kalman_controls;if(!passed)++kalman_failures;}
template<class R> void tiny_covariance_kalman() {
    // These controls require nearest arithmetic with represented subnormals.
    const int bits=sizeof(R)==4?24:53;
    const R N=detail::ScalarLimits<R>::smallest_normal(),M=detail::ScalarLimits<R>::largest_finite();
    const R eta=N/R(ldexp(volatile_one,bits-1));
    check(eta>R(0)&&eta+eta>eta,"tiny covariance fixtures require gradual arithmetic");
    ScalarKalmanOptions<R> options;ScalarKalmanFilter<R> f;ScalarKalmanUpdate<R> z;
    struct Tiny { unsigned p,r,s,posterior;R h,gain; };
    const Tiny rows[]={{1,1,1,1,R(.5),R(2)/R(5)}, {2,1,2,1,R(.5),R(2)/R(3)},
                       {1,2,2,1,R(.5),R(2)/R(9)}, {2,2,4,1,R(1),R(.5)},
                       {3,5,8,2,R(1),R(3)/R(8)}};
    for (const Tiny& row:rows) for (int hs=-1;hs<=1;hs+=2) for (int ys=-1;ys<=1;ys+=2) {
        options.h=R(hs)*row.h;options.r=R(row.r)*eta;
        check(f.configure(options,R(0),R(row.p)*eta)==Status::ok,"tiny covariance configure");
        const R measurement=R(ys),gain=R(hs)*row.gain;
        check(f.correct(measurement,z)==Status::ok&&z.gain==gain&&z.estimate==gain*measurement&&
              z.innovation==measurement&&z.innovation_variance==R(row.s)*eta&&
              z.variance==R(row.posterior)*eta&&f.estimate()==z.estimate&&f.variance()==z.variance,
              "normalized tiny gain, diagnostics and Joseph covariance");
    }
    options.h=R(.5);options.r=eta;options.b=R(1);
    check(f.configure(options,R(1),eta)==Status::ok&&f.predict(R(2))==Status::ok&&f.estimate()==R(3),"tiny separate prediction");
    check(f.correct(R(2.5),z)==Status::ok&&z.gain==R(2)/R(5)&&z.estimate==R(3)+R(2)/R(5),"tiny separate correction chronology");
    check(f.configure(options,R(1),eta)==Status::ok&&f.step(R(2),R(2.5),z)==Status::ok&&
          z.gain==R(2)/R(5)&&z.estimate==R(3)+R(2)/R(5),"tiny atomic chronology");
    const auto old=z;
    check(f.configure(options,M,eta)==Status::ok,"tiny range transaction configure");
    check(f.correct(M,z)==Status::numerical_failure&&f.estimate()==M&&f.variance()==eta&&
          z.gain==old.gain&&z.estimate==old.estimate&&z.variance==old.variance&&
          z.innovation==old.innovation&&z.innovation_variance==old.innovation_variance,
          "recovered nonzero gain makes true state overflow; correction must roll back");
    check(f.step(R(0),M,z)==Status::numerical_failure&&f.estimate()==M&&f.variance()==eta&&
          z.gain==old.gain&&z.estimate==old.estimate&&z.variance==old.variance,
          "tiny normalized atomic range failure rolls back both phases");
    options.h=R(0);
    check(f.configure(options,R(1),eta)==Status::ok&&f.correct(M,z)==Status::ok&&z.gain==R(0)&&
          z.estimate==R(1)&&z.variance==eta,"zero measurement coefficient unchanged");
}
void setup(){
 if(!control_library::arduino_pristine_external::profile_consistent())return;
 // On actual stock AVR float/double are both native binary32; test each type
 // independently rather than inferring binary64 behavior.
 tiny_covariance_kalman<float>();tiny_covariance_kalman<double>();
 ScalarKalmanOptions<float> cfg;cfg.b=1.f;cfg.q=1.f;cfg.r=2.f;
 ScalarKalmanFilter<float> f; ScalarKalmanUpdate<float> z;
 check(f.configure(cfg,0.f,1.f)==Status::ok&&f.step(2.f,4.f,z)==Status::ok&&z.estimate==3.f&&z.variance==1.f&&z.gain==.5f,"ordinary");
 kalman_status=kalman_failures==0?1u:0u;
}
void loop(){}
