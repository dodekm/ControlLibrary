// SPDX-License-Identifier: MIT
#pragma once
// Primary Arduino IDE entry: genuine Eigen, optional portable scalar
// controls, and genuine fixed-dimension model/linear-algebra APIs.
// This experimental stock AVR package is separate from desktop ControlLibrary.
#include <ControlLibraryEigenPristineAVR.h>
// Protect additional ControlLibrary/Eigen module parsing without altering
// the user's Arduino macro environment after this primary include.
#pragma push_macro("min")
#pragma push_macro("max")
#pragma push_macro("abs")
#pragma push_macro("round")
#pragma push_macro("F")
#pragma push_macro("B0")
#pragma push_macro("B1")
#pragma push_macro("A0")
#pragma push_macro("A1")
#undef min
#undef max
#undef abs
#undef round
#undef F
#undef B0
#undef B1
#undef A0
#undef A1
#include <ControlLibraryEmbedded.h>
#include <control_library/arduino/fixed_state_space.hpp>
#include <control_library/arduino/fixed_finite_horizon_gramians.hpp>
#include <control_library/arduino/fixed_krylov_rank.hpp>
#include <control_library/arduino/fixed_lqr_step.hpp>
#pragma pop_macro("A1")
#pragma pop_macro("A0")
#pragma pop_macro("B1")
#pragma pop_macro("B0")
#pragma pop_macro("F")
#pragma pop_macro("round")
#pragma pop_macro("abs")
#pragma pop_macro("max")
#pragma pop_macro("min")
