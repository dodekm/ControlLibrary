// SPDX-License-Identifier: MPL-2.0
// Contains a narrowly scoped derivative of original Eigen XprHelper.h; see author notice below.
// Private AVR probe only: all consumed upstream Eigen files remain byte-exact.
// Additional exact two-declaration external sentinel alias, not unchanged preprocessing.
// This wrapper replaces one private assertion macro and adds exact overloads;
// it is NOT evidence of general pristine Eigen correctness or AVR support.
#pragma once
#include <float.h>
#include <limits.h>
#include <stdint.h>
#include <avr/version.h>
#if !defined(__AVR__) || CHAR_BIT!=8 || INT_MAX!=32767 || !defined(__AVR_LIBC_VERSION__) || __AVR_LIBC_VERSION__!=20000UL || !defined(__GNUC__) || __GNUC__!=7 || __GNUC_MINOR__!=3
#error "Exact stock AVR-GCC7.3/avr-libc2.0.0 initial test ABI only"
#endif
#if defined(EIGEN_CORE_H) || defined(EIGEN_MACROS_H) || defined(EIGEN_STATIC_ASSERT_H) || defined(EIGEN_STATIC_ASSERT) || defined(EIGEN_INTERNAL_CHECK_COST_VALUE) || defined(EIGEN_BFLOAT16_H) || defined(EIGEN_CONSTANTS_H)
#error "Include exact external extension before any Eigen headers/private assertions"
#endif
#if defined(EIGEN_NO_STATIC_ASSERT) || defined(EIGEN_NO_DEBUG) || defined(NDEBUG)
#error "Keep Eigen assertions enabled for this diagnostic"
#endif
static_assert(sizeof(unsigned short)*CHAR_BIT==16 && sizeof(unsigned int)*CHAR_BIT==16,"distinct stock AVR 16-bit types");
static_assert(FLT_RADIX==2 && sizeof(float)==4 && FLT_MANT_DIG==24 && FLT_MIN_EXP==-125 && FLT_MAX_EXP==128 && sizeof(double)==4 && DBL_MANT_DIG==24 && DBL_MIN_EXP==-125 && DBL_MAX_EXP==128 && sizeof(long double)==4 && LDBL_MANT_DIG==24 && LDBL_MIN_EXP==-125 && LDBL_MAX_EXP==128,"verified stock native binary32 ABI required");
// Narrow private extension points pinned to 3.4.1. Use real upstream
// macro definitions and the actual static assertion header, replacing only
// its single named cost-check macro with the equivalent width-safe condition.
// No broad `int` macro or disabling of assertions. The Core include guards
// preserve these already-parsed genuine headers.
#include <Eigen/src/Core/util/Macros.h>
// Only these two exact declarations in pinned 3.4.1 Constants.h carry the
// target aliases. The macro scope ends before any downstream Eigen source.
// This is an external token redirection, NOT unchanged preprocessor semantics.
#include <string>
#if defined(EIGEN_CONSTANTS_H) || defined(DynamicIndex) || defined(UndefinedIncr)
#error "Original Constants must be first and no external sentinel macros"
#endif
#define DynamicIndex control_library_discarded_unrepresentable_dynamic_index
#define UndefinedIncr control_library_discarded_unrepresentable_undefined_incr
#include <Eigen/src/Core/util/Constants.h>
#undef UndefinedIncr
#undef DynamicIndex
namespace Eigen {
// Reserve the top two signed-16 compile-time metadata values for the same
// purposes as their unrepresentable historical upstream values. Do not use
// these values as fixed literal index/increment; ordinary runtime indexing
// must independently stay in physically representable object bounds.
const int DynamicIndex=INT_MAX;
const int UndefinedIncr=INT_MAX-1;
}
static_assert(Eigen::DynamicIndex==32767 && Eigen::UndefinedIncr==32766 && Eigen::Dynamic==-1 && Eigen::Infinity==-1,"exact stock sentinel meanings");
static_assert(Eigen::DynamicIndex!=Eigen::Dynamic && Eigen::DynamicIndex!=Eigen::UndefinedIncr && Eigen::UndefinedIncr!=Eigen::Dynamic,"distinct sentinels");
#include <Eigen/src/Core/util/StaticAssert.h>
#undef EIGEN_INTERNAL_CHECK_COST_VALUE
#define EIGEN_INTERNAL_CHECK_COST_VALUE(C) \
    EIGEN_STATIC_ASSERT((C)>=0 && (C)<=static_cast<long>(HugeCost)*HugeCost, EIGEN_INTERNAL_ERROR_PLEASE_FILE_A_BUG_REPORT__INVALID_COST_VALUE);

// Upstream BFloat16.h declares unsigned short but defines uint16_t, which
// is unsigned int on this ABI. Publish the exact existing definition's
// declaration early and add a precise int-literal overload. No replacement
// BFloat16 type or conversion algorithm. Definitions below delegate to
// upstream's genuine uint16_t implementation.
namespace Eigen { namespace bfloat16_impl {
struct __bfloat16_raw;
EIGEN_STRONG_INLINE EIGEN_DEVICE_FUNC EIGEN_CONSTEXPR __bfloat16_raw raw_uint16_to_bfloat16(unsigned int value);
EIGEN_STRONG_INLINE EIGEN_DEVICE_FUNC EIGEN_CONSTEXPR __bfloat16_raw raw_uint16_to_bfloat16(int value);
}}
// Narrow original MathFunctions preinclude. Stock AVR has no GPU/BLAS/OpenMP
// extension here; the applicable Core prelude is supplied before parsing it.
// This experiment changes one original log2 definition token externally.
// The discarded native-width-invalid body remains in the raw original file.
#if defined(EIGEN_MATHFUNCTIONS_H) || defined(log2) || defined(EIGEN_USE_MKL_ALL) || defined(EIGEN_USE_MKL) || defined(EIGEN_USE_BLAS) || defined(EIGEN_USE_LAPACKE) || defined(_OPENMP) || defined(EIGEN_CUDACC) || defined(EIGEN_HIPCC)
#error "Pinned stock AVR MathFunctions prelude only; uniform wrapper first required"
#endif
#include <Eigen/src/Core/util/ConfigureVectorization.h>
#include <complex>
#include <Eigen/src/Core/util/MKL_support.h>
#if !(EIGEN_COMP_MSVC && EIGEN_OS_WINCE) && !EIGEN_COMP_ARM
#ifndef EIGEN_HAS_ERRNO
#define EIGEN_HAS_ERRNO
#endif
#endif
#ifdef EIGEN_HAS_ERRNO
#include <cerrno>
#endif
#include <cstddef>
#include <cstdlib>
#include <cmath>
#include <cassert>
#include <functional>
#include <cstring>
#include <string>
#include <limits>
#include <climits>
#include <algorithm>
#if EIGEN_HAS_CXX11
#include <array>
#endif
#ifdef EIGEN_INCLUDE_TYPE_TRAITS
#include <type_traits>
#endif
namespace Eigen {using std::size_t;using std::ptrdiff_t;}
#include <Eigen/src/Core/util/Meta.h>
#include <Eigen/src/Core/util/ForwardDeclarations.h>
// Derived from pinned Eigen 3.4.1 XprHelper.h:
// Copyright (C) 2008 Gael Guennebaud <gael.guennebaud@inria.fr>
// Copyright (C) 2006-2008 Benoit Jacob <jacob.benoit.1@gmail.com>
// This private compatibility derivative is MPL-2.0, same original license.
// Scoped redirect of only the one nested_eval declaration/definition. All
// downstream original Eigen headers see the equivalent width-safe template.
// NOT unchanged preprocessing/API semantics; all TUs require uniform first
// include of this wrapper. Unsupported custom costs fail at compile time.
#if defined(EIGEN_XPRHELPER_H) || defined(nested_eval)
#error "Pinned nested_eval preinclude must be first and uniform"
#endif
#define nested_eval control_library_discarded_unrepresentable_nested_eval
#include <Eigen/src/Core/util/XprHelper.h>
#undef nested_eval
static_assert(sizeof(long long)*CHAR_BIT==64,"width-safe stock AVR cost arithmetic needs native signed64");
namespace Eigen { namespace internal {
// Check the original value before converting to signed64. Unscoped native
// enums may have an unsigned64 underlying type. Casting UINT64_MAX to signed
// first can alias a negative value, defeating the intended upper bound.
// This wrapper is pinned to stock AVR-GCC7.3; its documented enum builtins
// expose the exact integral underlying type without narrowing the value.
template<typename Raw,bool IsEnum=__is_enum(Raw)>
struct control_library_nested_native_cost_type {typedef Raw type;};
template<typename Raw>
struct control_library_nested_native_cost_type<Raw,true> {typedef __underlying_type(Raw) type;};
template<typename Raw,bool Integral=is_integral<typename control_library_nested_native_cost_type<Raw>::type>::value>
struct control_library_nested_raw_cost_guard {
    static constexpr bool valid(const Raw&) {return false;}
    static constexpr long long safe(const Raw&) {return 0LL;}
};
template<typename Raw>
struct control_library_nested_raw_cost_guard<Raw,true> {
    typedef typename control_library_nested_native_cost_type<Raw>::type V;
    static constexpr bool valid(Raw raw) {
        return static_cast<V>(raw)>=V(0) && static_cast<V>(raw)<=100000000LL;
    }
    static constexpr long long safe(Raw raw) {
        // The signed64 conversion is selected only after the actual raw
        // nonnegative and upper-bound tests. Invalid operands become zero
        // for the derived constant expressions, alongside hard static errors.
        return valid(raw)?static_cast<long long>(static_cast<V>(raw)):0LL;
    }
};
template<typename T, int n, typename PlainObject = typename plain_object_eval<T>::type>
struct nested_eval {
private:
    typedef typename traits<T>::Scalar CostScalar;
    typedef typename remove_const<decltype(NumTraits<CostScalar>::ReadCost)>::type RawScalarCost;
    typedef typename remove_const<decltype(evaluator<T>::CoeffReadCost)>::type RawCoeffCost;
    typedef control_library_nested_raw_cost_guard<RawScalarCost> ScalarCostGuard;
    typedef control_library_nested_raw_cost_guard<RawCoeffCost> CoeffCostGuard;
    static_assert(ScalarCostGuard::valid(NumTraits<CostScalar>::ReadCost),
                  "Unsupported raw scalar evaluator cost outside Eigen integral nonnegative cost contract");
    static_assert(CoeffCostGuard::valid(evaluator<T>::CoeffReadCost),
                  "Unsupported raw coefficient evaluator cost outside Eigen integral nonnegative cost contract");
    static constexpr long long scalar_cost=ScalarCostGuard::safe(NumTraits<CostScalar>::ReadCost);
    static constexpr long long coeff_cost=CoeffCostGuard::safe(evaluator<T>::CoeffReadCost);
public:
    enum {
        ScalarReadCost = scalar_cost,
        CoeffReadCost = coeff_cost,
        NAsInteger = n == Dynamic ? HugeCost : n,
        CostEval = (static_cast<long long>(NAsInteger)+1LL)*static_cast<long long>(ScalarReadCost)+static_cast<long long>(CoeffReadCost),
        CostNoEval = static_cast<long long>(NAsInteger)*static_cast<long long>(CoeffReadCost),
        Evaluate = (int(evaluator<T>::Flags) & EvalBeforeNestingBit) || (static_cast<long long>(CostEval) < static_cast<long long>(CostNoEval))
    };
    typedef typename conditional<Evaluate,PlainObject,typename ref_selector<T>::type>::type type;
};
}}
#include <Eigen/src/Core/util/Memory.h>
#include <Eigen/src/Core/util/IntegralConstant.h>
#include <Eigen/src/Core/util/SymbolicIndex.h>
#include <Eigen/src/Core/NumTraits.h>
#define log2 control_library_discarded_unrepresentable_log2
#include <Eigen/src/Core/MathFunctions.h>
#undef log2
namespace Eigen {namespace numext {
// Same nonnegative native-int domain, zero returns zero. All shifts by one
// in unsigned native type; no signed overflow or 16-bit-wide shift.
inline int log2(int x){
    eigen_assert(x>=0);
    unsigned int v=static_cast<unsigned int>(x);
    int n=0;
    while(v>1u){v>>=1;++n;}
    return n;
}
}}
#include <Eigen/Core>
static_assert(Eigen::internal::is_same<Eigen::numext::uint16_t,unsigned int>::value,
              "Externalized BFloat16 overloads require actual upstream uint16_t==unsigned int");
namespace Eigen { namespace bfloat16_impl {
EIGEN_STRONG_INLINE EIGEN_DEVICE_FUNC EIGEN_CONSTEXPR __bfloat16_raw raw_uint16_to_bfloat16(int value) {
    return raw_uint16_to_bfloat16(static_cast<numext::uint16_t>(value));
}
EIGEN_STRONG_INLINE EIGEN_DEVICE_FUNC EIGEN_CONSTEXPR __bfloat16_raw raw_uint16_to_bfloat16(unsigned short value) {
    return raw_uint16_to_bfloat16(static_cast<numext::uint16_t>(value));
}
}}
#include <Eigen/LU>
static_assert(EIGEN_WORLD_VERSION==3 && EIGEN_MAJOR_VERSION==4 && EIGEN_MINOR_VERSION==1,"exact Eigen 3.4.1");
