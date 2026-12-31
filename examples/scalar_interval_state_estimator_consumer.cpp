#include <control_library/scalar_interval_state_estimator.hpp>
#include <iostream>
int main(){
    using namespace control_library;
    ScalarIntervalModel m;m.a=.5;m.b=1.;m.c=1.;m.process_error={-.125,.125};m.measurement_error={-.25,.25};
    // Educational sampled thermal-process deviation with bounded errors.
    ScalarIntervalStateEstimator f({0.,2.},m);
    const auto estimate=f.step(1.,1.5);
    if(!estimate.advanced||estimate.status!=ScalarIntervalStatus::enclosed||!estimate.enclosure||
       estimate.enclosure->lower!=1.25||estimate.enclosure->upper!=1.75||f.sample_index()!=1U)return 1;
    const auto pred=f.preview(0.);
    if(pred.advanced||!pred.enclosure||pred.enclosure->lower!=.5||pred.enclosure->upper!=1.||f.sample_index()!=1U)return 2;
    std::cout<<"Scalar interval state estimator consumer passed\n";return 0;
}
