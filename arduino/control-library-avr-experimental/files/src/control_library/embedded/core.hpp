/// @file
/// @brief Allocation-free C++11 scalar utilities for portable embedded control.
/// @ingroup cl_control
#pragma once

#include <float.h>
#include <stddef.h>
#include <stdint.h>

// Finite-input/result refusal is part of the portable contract. Fast-math
// builds that assume all values are finite cannot enforce this contract.
// The portable facade assumes the target default round-to-nearest, ordinary
// nontrapping arithmetic; it does not require or force an FENV API on AVR.
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0) || defined(_M_FP_FAST)
#error "ControlLibrary embedded requires ordinary floating-point arithmetic, without fast-math or finite-math-only assumptions"
#endif

namespace control_library {
namespace embedded {

/// @brief Explicit result status; no exceptions, allocations or hidden I/O.
enum class Status : uint8_t {
    ok = 0,                ///< Operation succeeded.
    not_configured,         ///< Configure the object before use.
    invalid_configuration,  ///< Settings are outside their supported domain.
    invalid_input,          ///< The supplied sample or state is invalid.
    numerical_failure       ///< Required native arithmetic result is unresolved.
};

/// @brief Test whether an explicit embedded status denotes success.
/// @param status Status returned by a portable method.
/// @return True only for Status::ok.
inline bool succeeded(Status status) noexcept { return status == Status::ok; }

/// @cond CONTROL_LIBRARY_EMBEDDED_INTERNAL
namespace detail {
// No std::numeric_limits or <type_traits> dependency (legacy AVR libraries
// may lack those headers). Unsupported scalar types have no specialization.
template <class Real> struct ScalarLimits;
template <> struct ScalarLimits<float> {
    static float largest_finite() noexcept { return FLT_MAX; }
    static float smallest_normal() noexcept { return FLT_MIN; }
};
template <> struct ScalarLimits<double> {
    static double largest_finite() noexcept { return DBL_MAX; }
    static double smallest_normal() noexcept { return DBL_MIN; }
};

static_assert(FLT_RADIX == 2 && FLT_MANT_DIG == 24 && FLT_MIN_EXP == -125 && FLT_MAX_EXP == 128 && sizeof(float) == 4,
              "ControlLibrary embedded expects binary32 float");
static_assert((DBL_MANT_DIG == 24 && DBL_MIN_EXP == -125 && DBL_MAX_EXP == 128 && sizeof(double) == 4) ||
                  (DBL_MANT_DIG == 53 && DBL_MIN_EXP == -1021 && DBL_MAX_EXP == 1024 && sizeof(double) == 8),
              "ControlLibrary embedded accepts binary32 or binary64 double");

// Under ordinary IEEE arithmetic, unordered NaN and both infinities fail.
// This compares the native scalar, not a coerced desktop double.
template <class Real> inline bool finite(Real x) noexcept {
    const Real largest = ScalarLimits<Real>::largest_finite();
    return x >= -largest && x <= largest;
}

template <class Real> inline Real magnitude(Real x) noexcept {
    return x < Real(0) ? -x : x;
}

template <class Real> inline Real command_limit(Real x, Real lo, Real hi) noexcept {
    return x < lo ? lo : (x > hi ? hi : x);
}

// Operands are finite at call sites; publish a result only when represented.
// An underflowed finite zero is ordinary target precision, not an exactness
// certificate. Nonfinite intermediates are rejected or locally regrouped.
template <class Real> inline bool checked_sum(Real a, Real b, Real& result) noexcept {
    const Real value = a + b;
    if (!finite(value)) return false;
    result = value;
    return true;
}
template <class Real> inline bool checked_product(Real a, Real b, Real& result) noexcept {
    const Real value = a * b;
    if (!finite(value)) return false;
    result = value;
    return true;
}

// Real-scale times a sum/difference. First retain the ordinary arithmetic;
// when the addition/subtraction alone overflows, scale each operand first.
// This is an inexpensive range fallback, not an arbitrary exact-product sum.
template <class Real> inline bool scaled_sum(Real scale, Real a, Real b, Real& result) noexcept {
    const Real sum = a + b;
    if (finite(sum)) return checked_product(scale, sum, result);
    Real x, y;
    return checked_product(scale, a, x) && checked_product(scale, b, y) && checked_sum(x, y, result);
}
template <class Real> inline bool scaled_difference(Real scale, Real a, Real b, Real& result) noexcept {
    return scaled_sum(scale, a, -b, result);
}

// Sign of the exact sum of two finite native represented real numbers;
// comparison cannot overflow. Useful for the integral contribution direction.
template <class Real> inline int sum_sign(Real a, Real b) noexcept {
    return a > -b ? 1 : (a < -b ? -1 : 0);
}

// Weights a/(a+b), b/(a+b) for finite nonnegative operands, not both zero.
// Optional inverse is evaluated once at configuration, not each sample.
// Normalize only if the positive intermediate sum is outside native range.
template <class Real>
inline bool positive_pair_weights(Real a, Real b, Real& first, Real& second,
                                  Real* inverse = 0) noexcept {
    if (!finite(a) || !finite(b) || a < Real(0) || b < Real(0) ||
        (a == Real(0) && b == Real(0))) return false;
    const Real total = a + b;
    Real w1, w2, inv = Real(0);
    if (finite(total) && total > Real(0)) {
        w1 = a / total;
        w2 = b / total;
        if (inverse) inv = Real(1) / total;
    } else {
        const Real scale = a > b ? a : b;
        const Real na = a / scale, nb = b / scale, norm = na + nb;
        w1 = na / norm;
        w2 = nb / norm;
        if (inverse) inv = (Real(1) / norm) / scale;
    }
    if (!finite(w1) || !finite(w2) || w1 < Real(0) || w1 > Real(1) ||
        w2 < Real(0) || w2 > Real(1) ||
        (inverse && (!finite(inv) || !(inv > Real(0))))) return false;
    first = w1;
    second = w2;
    if (inverse) *inverse = inv;
    return true;
}
} // namespace detail
/// @endcond
} // namespace embedded
} // namespace control_library