// SPDX-License-Identifier: MIT
#pragma once
// Separate experimental profile, not the existing generated V4 fallback.
#if defined(CONTROLLIBRARY_EIGEN_AVR_COMPAT_ACTIVE) || defined(EIGEN_CORE_H) || defined(EIGEN_MACROS_H) || defined(EIGEN_CONSTANTS_H) || defined(EIGEN_STATIC_ASSERT_H)
#error "Use this experimental profile first, before any Eigen headers; never mix provider profiles"
#endif
#if defined(__HEADER_STD_STRING) || defined(__STD_HEADER_COMPLEX) || defined(__STD_HEADER_LIMITS) || defined(__UCLIBCXX_MAJOR__)
#error "Do not mix another AVRSTL/standard shim with this experimental profile"
#endif
// Initial profile is the actual tested default Index16 and exact probe config.
// Other native widths require their own measured uniform profile, not a ban
// on future legitimate stock architectures.
#if defined(EIGEN_DEFAULT_DENSE_INDEX_TYPE) || defined(EIGEN_MAX_CPP_VER) || defined(EIGEN_NO_IO) || defined(EIGEN_DONT_VECTORIZE) || defined(EIGEN_DONT_PARALLELIZE) || defined(EIGEN_NO_CPUID) || defined(EIGEN_NO_MALLOC) || defined(EIGEN_MAX_ALIGN_BYTES) || defined(EIGEN_MAX_STATIC_ALIGN_BYTES) || defined(EIGEN_STACK_ALLOCATION_LIMIT) || defined(EIGEN_HAS_CXX11_ATOMIC)
#error "Experimental profile sets these exact uniform options itself"
#endif
#if defined(EIGEN_NO_STATIC_ASSERT) || defined(EIGEN_NO_DEBUG) || defined(NDEBUG) || defined(EIGEN_DEBUG_ASSIGN) || defined(EIGEN_USE_SYCL) || defined(EIGEN_USE_MKL_ALL) || defined(EIGEN_USE_MKL) || defined(EIGEN_USE_BLAS) || defined(EIGEN_USE_LAPACKE) || defined(_OPENMP) || defined(EIGEN_CUDACC) || defined(EIGEN_HIPCC)
#error "This exact bounded stock AVR probe does not admit alternate backend/assertion options"
#endif
#define CONTROLLIBRARY_EIGEN_PRISTINE_EXTERNAL_AVR_ACTIVE 1
// Arduino.h may be injected before the sketch. The requirement concerns the
// first Eigen/C++ compatibility header, not the platform C/Arduino headers.
// Same balanced nine-name scope as existing Arduino macro gateway.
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
#include "control_library/arduino/pristine_external/pristine-config.hpp"
#include "control_library/arduino/pristine_external/avr_stdlib_adapter.hpp"
#include "control_library/arduino/pristine_external/avr_eigen_external_nested_v2b.hpp"
#include "control_library/arduino/pristine_external/bounded_eigen_storage_v2.hpp"
#pragma pop_macro("A1")
#pragma pop_macro("A0")
#pragma pop_macro("B1")
#pragma pop_macro("B0")
#pragma pop_macro("F")
#pragma pop_macro("round")
#pragma pop_macro("abs")
#pragma pop_macro("max")
#pragma pop_macro("min")
#if defined(DynamicIndex) || defined(UndefinedIncr) || defined(log2) || defined(nested_eval)
#error "Private adapter aliases must not leak"
#endif
static_assert(CHAR_BIT==8 && sizeof(int)==2 && sizeof(long)==4 && sizeof(size_t)==2 && sizeof(void*)==2 && sizeof(ptrdiff_t)==2,"Exact tested stock address ABI");
static_assert(Eigen::internal::is_same<Eigen::Index,std::ptrdiff_t>::value && Eigen::internal::is_same<Eigen::Index,Eigen::DenseIndex>::value,"Exact tested default Index16");
static_assert(Eigen::DynamicIndex==32767 && Eigen::UndefinedIncr==32766 && Eigen::Dynamic==-1,"Private native-int metadata generation");
namespace control_library { namespace arduino_pristine_external {
using FixedLayout=Eigen::Matrix<float,2,2,Eigen::ColMajor>;
using BoundedLayout=Eigen::Matrix<float,Eigen::Dynamic,Eigen::Dynamic,Eigen::ColMajor,2,2>;
static_assert(sizeof(FixedLayout)==16 && sizeof(BoundedLayout)==20 && alignof(FixedLayout)==1 && alignof(BoundedLayout)==1,"Exact fixture shape metadata and layout; reject mismatched profile");
template<typename Index,unsigned Bits,unsigned FixedBytes,unsigned BoundedBytes,unsigned Generation> struct ProfileTag{};
using Profile=ProfileTag<Eigen::Index,sizeof(Eigen::Index)*CHAR_BIT,sizeof(FixedLayout),sizeof(BoundedLayout),2>;
/// @brief Active link-time ABI witness; call from every application TU using
/// this profile and keep build dependency closure uniform. Not a proof that
/// unrelated TUs that skip this header are safe.
__attribute__((noinline)) uint8_t profile_marker(Profile*);
/// @brief Validate that this active TU resolves the matching profile anchor.
/// @return True for the exact expected anchor; missing/mismatched link fails.
inline bool profile_consistent(){return profile_marker(nullptr)==0xA7u;}
}}
