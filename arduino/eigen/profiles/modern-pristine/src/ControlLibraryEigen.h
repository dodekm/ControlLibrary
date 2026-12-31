// SPDX-License-Identifier: MIT
#pragma once
// Pristine upstream/native-stdlib profile. AVR has a distinct genuine Eigen adapter.
#if defined(__AVR__)
#error "Select the generated AVR compatibility profile for the stock AVR toolchain; this profile uses native standard library and pristine Eigen"
#endif
#include <control_library/arduino/arduino_eigen.hpp>
