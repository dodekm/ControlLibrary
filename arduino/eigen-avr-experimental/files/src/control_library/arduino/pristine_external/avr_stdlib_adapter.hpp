// SPDX-License-Identifier: MIT
// Stock AVR external stdlib experiment; original Eigen bytes and tokens intact.
// Official Arduino_AVRSTL supplies real std::string and complex, not substitutes.
#pragma once
#include <avr/version.h>
#if !defined(__AVR_LIBC_VERSION__) || __AVR_LIBC_VERSION__!=20000UL || !defined(__GNUC__) || __GNUC__!=7 || __GNUC_MINOR__!=3
#error "Stock AVR-GCC7.3/avr-libc2.0.0 only"
#endif
#include <limits>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <complex>
#include <cmath>
#if defined(__UCLIBCXX_SUPPORT_MATH__)
#error "Do not enable incompatible whole complex-math branch together with supplement"
#endif
inline float rintf(float value) {
 uint32_t bits;::memcpy(&bits,&value,sizeof bits);
 const uint32_t sign=bits&UINT32_C(0x80000000),a=bits&UINT32_C(0x7fffffff);
 const unsigned field=static_cast<unsigned>((a>>23)&UINT32_C(255));
 if(field>=150U)return value; // exponent>=23, infinity or NaN
 uint32_t rounded;
 if(field<126U)rounded=0;
 else if(field==126U)rounded=(a&UINT32_C(0x7fffff))?UINT32_C(0x3f800000):0;
 else {
  const unsigned cut=150U-field;
  const uint32_t quantum=UINT32_C(1)<<cut,mask=quantum-1U,guard=quantum>>1;
  const uint32_t fraction=a&mask;rounded=a&~mask;
  if(fraction>guard||(fraction==guard&&(rounded&quantum)!=0))rounded+=quantum;
 }
 bits=sign|rounded;::memcpy(&value,&bits,sizeof bits);return value;
}
inline double rint(double value){return static_cast<double>(::rintf(static_cast<float>(value)));}

extern "C" inline long double fabsl(long double x){return static_cast<long double>(::fabs(static_cast<double>(x)));}
namespace std {
using ::signbit;using ::isfinite;using ::isnan;using ::isinf;
// Exact finite native binary32 args via actual AVR C math; no broad complex
// semantic or performance claim. Existing real AVRSTL complex type is untouched.
template<class T> inline T arg(const complex<T>& z){return static_cast<T>(::atan2(static_cast<double>(z.imag()),static_cast<double>(z.real())));}
}
