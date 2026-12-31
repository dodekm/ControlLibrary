// Source-only stock AVR compatibility diagnostic, genuinely unmodified Eigen.
#pragma once
#include <stdint.h>
#include <limits.h>
#if !defined(__AVR__) || CHAR_BIT != 8 || INT_MAX != 32767
#error "This probe targets stock AVR 16-bit-int ABI"
#endif
#define EIGEN_MAX_CPP_VER 3
#define EIGEN_NO_IO
#define EIGEN_DONT_VECTORIZE
#define EIGEN_DONT_PARALLELIZE
#define EIGEN_NO_CPUID
#define EIGEN_NO_MALLOC
#define EIGEN_MAX_ALIGN_BYTES 0
#define EIGEN_MAX_STATIC_ALIGN_BYTES 0
#define EIGEN_STACK_ALLOCATION_LIMIT PTRDIFF_MAX
#define EIGEN_HAS_CXX11_ATOMIC 0
#if defined(NDEBUG) || defined(EIGEN_NO_DEBUG) || defined(EIGEN_NO_STATIC_ASSERT)
#error "Keep native assertions and static assertions"
#endif
