// Shared public API path crosses two independently compiled C++ TUs.
#pragma once
#include <ControlLibraryEigenPristineAVR.h>
Eigen::Vector2f demo_transfer(control_library::arduino_pristine_external::Profile*,const Eigen::Vector2f&);
