// SPDX-License-Identifier: MIT
/// @file
/// @brief Arduino adapter for the actual upstream Eigen 3.4.1 headers.
/// @details AVR fixed-size real-scalar Core/LU candidate with limited missing
/// language-library compatibility and verified-width repairs. STM32/ESP32 use
/// their actual standard library and modern Eigen path. No replacement matrix type.
#pragma once

#include <float.h>
#include <limits.h>
#include <stdint.h>

#if defined(__AVR__)
# if defined(EIGEN_CORE_H)
#  error "Include ControlLibraryEigen.h before Eigen headers so AVR ABI settings are uniform"
# endif
# if defined(EIGEN_MAX_CPP_VER) && EIGEN_MAX_CPP_VER != 3
#  error "AVR initial Eigen compatibility profile requires Eigen's C++03-compatible library path"
# endif
# define CONTROLLIBRARY_EIGEN_AVR_COMPAT_ACTIVE 1
# define EIGEN_MAX_CPP_VER 3
# define EIGEN_NO_IO
# define EIGEN_DONT_VECTORIZE
# define EIGEN_DONT_PARALLELIZE
# define EIGEN_NO_CPUID
# define EIGEN_NO_MALLOC
# if defined(NDEBUG) || defined(EIGEN_NO_DEBUG) || defined(EIGEN_DEBUG_ASSIGN)
#  error "AVR fixed-size Eigen profile requires actual assertions, no debug stream output"
# endif
# if defined(EIGEN_MAX_ALIGN_BYTES) && EIGEN_MAX_ALIGN_BYTES != 0
#  error "AVR fixed-size Eigen profile requires uniform non-vectorized alignment"
# endif
# if defined(EIGEN_MAX_STATIC_ALIGN_BYTES) && EIGEN_MAX_STATIC_ALIGN_BYTES != 0
#  error "AVR fixed-size Eigen profile requires uniform non-vectorized static alignment"
# endif
# define EIGEN_MAX_ALIGN_BYTES 0
# define EIGEN_MAX_STATIC_ALIGN_BYTES 0
// Keep the initial fixed-profile limit representable in this target's
// pointer difference type instead of imposing a board-independent 512-byte cap.
// Actual SRAM/stack consumption (including concurrent matrices/temporaries)
// still needs board-specific compilation and measurement. An application may
// choose a smaller uniform project-wide limit.
# ifndef EIGEN_STACK_ALLOCATION_LIMIT
#  ifdef CONTROLLIBRARY_EIGEN_AVR_STACK_ALLOCATION_LIMIT
#   define EIGEN_STACK_ALLOCATION_LIMIT CONTROLLIBRARY_EIGEN_AVR_STACK_ALLOCATION_LIMIT
#  else
#   define EIGEN_STACK_ALLOCATION_LIMIT PTRDIFF_MAX
#  endif
# endif
static_assert(EIGEN_STACK_ALLOCATION_LIMIT > 0 && EIGEN_STACK_ALLOCATION_LIMIT <= PTRDIFF_MAX,
              "Initial AVR Eigen fixed-size stack allocation limit must be positive and representable");
# define EIGEN_DEFAULT_L1_CACHE_SIZE 256
# define EIGEN_DEFAULT_L2_CACHE_SIZE 512
# define EIGEN_DEFAULT_L3_CACHE_SIZE 1024
# define EIGEN_HAS_CXX11_ATOMIC 0
# define EIGEN_HAS_CXX11_MATH 0
// The stock-AVR missing-stdlib shim has binary32 implementations for all
// three native floating types. In particular its double/long-double math
// wrappers must not silently narrow a different ABI (e.g. double64).
static_assert(CHAR_BIT == 8 && FLT_RADIX == 2 &&
              sizeof(float) == 4 && FLT_MANT_DIG == 24 && FLT_MIN_EXP == -125 && FLT_MAX_EXP == 128 &&
              sizeof(double) == 4 && DBL_MANT_DIG == 24 && DBL_MIN_EXP == -125 && DBL_MAX_EXP == 128 &&
              sizeof(long double) == 4 && LDBL_MANT_DIG == 24 && LDBL_MIN_EXP == -125 && LDBL_MAX_EXP == 128,
              "Initial stock-AVR Eigen stdlib shim requires binary32 float/double/long double; another scalar ABI needs its own compatible stdlib/math profile");
#endif

// Arduino names interfere with upstream template parsing, especially AVR's
// B1 binary literal macro and F flash-string macro. Preserve the previous
// macro environment after parsing the supported Core/LU closure.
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
#if defined(__AVR__)
#include <control_library/arduino/avr_eigen_std.hpp>
#endif
#include <Eigen/Core>
#include <Eigen/LU>
#pragma pop_macro("A1")
#pragma pop_macro("A0")
#pragma pop_macro("B1")
#pragma pop_macro("B0")
#pragma pop_macro("F")
#pragma pop_macro("round")
#pragma pop_macro("abs")
#pragma pop_macro("max")
#pragma pop_macro("min")

static_assert(EIGEN_WORLD_VERSION==3&&EIGEN_MAJOR_VERSION==4&&EIGEN_MINOR_VERSION==1,
              "ControlLibrary Arduino adapter requires the pinned actual Eigen 3.4.1 headers");

namespace control_library {
namespace arduino_eigen {
/// @return Whether this TU selected the initial AVR real/fixed-size compatibility policy, not a proof of support.
constexpr bool avr_fixed_profile() noexcept {
#if defined(__AVR__)
    return true;
#else
    return false;
#endif
}
} // namespace arduino_eigen
} // namespace control_library
