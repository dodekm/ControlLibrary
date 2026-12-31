// SPDX-License-Identifier: MIT
#include "ControlLibraryEigenPristineAVR.h"
namespace control_library { namespace arduino_pristine_external {
// Active volatile read discourages dead constant-folding of the ABI witness;
// matching active calls pass, deliberately different mangled tag cannot bind.
// Never infer that inactive/foreign Eigen TUs are covered by this anchor.
namespace { volatile const uint8_t marker=0xA7u; }
__attribute__((noinline)) uint8_t profile_marker(Profile*){return marker;}
}}
