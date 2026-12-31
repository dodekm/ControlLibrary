#include "demo.hpp"
Eigen::Vector2f demo_transfer(control_library::arduino_pristine_external::Profile*,const Eigen::Vector2f& input){
  Eigen::Vector2f result;
  result<<input(0)+1.f,input(1)*2.f;
  if(!control_library::arduino_pristine_external::profile_consistent())result.setZero();
  return result;
}
