#include "demo.hpp"
volatile float two_seed=3.f;
volatile float two_results[2];
volatile uint8_t two_status;
void setup(){
  const float seed=two_seed;
  Eigen::Vector2f input; input<<seed,4.f;
  bool pass=control_library::arduino_pristine_external::profile_consistent();
  Eigen::Vector2f output=demo_transfer(nullptr,input);
  two_results[0]=output(0);two_results[1]=output(1);
  two_status=pass && output(0)==4.f && output(1)==8.f ?1u:0u;
}
void loop(){}

