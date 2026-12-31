// SPDX-License-Identifier: MIT
// Narrow AVR C++ header compatibility surface for the genuine upstream Eigen
// fixed-size real-scalar Core/LU smoke profile. NOT a complete STL. It is not
// used on STM32/ESP32/desktop. Unsupported dynamic/complex/IO APIs are not proven.
#pragma once
#if !defined(__AVR__) || !defined(CONTROLLIBRARY_EIGEN_AVR_COMPAT_ACTIVE)
#error "AVR Eigen compatibility header is only used through ControlLibraryEigen.h on AVR"
#endif
#include <stddef.h>
#include <stdint.h>
#include <limits.h>
#include <float.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>
#include <errno.h>
#include <new> // Arduino AVR core owns placement new and std::nothrow_t.

// AVR libc provides lrint but not rint/rintf. This local real binary32
// nearest-even operation uses raw bits under the AVR fixed-rounding profile;
// it does not fabricate adjustable floating-environment flags.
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

namespace std {
using ::ptrdiff_t;
using ::uint8_t;using ::int8_t;using ::uint16_t;using ::int16_t;using ::uint32_t;using ::int32_t;using ::uint64_t;using ::int64_t;using ::uintptr_t;using ::intptr_t;
using ::malloc;using ::free;using ::realloc;using ::calloc;using ::abort;using ::rand;using ::srand;
using ::memcpy;using ::memmove;using ::memset;using ::memcmp;using ::strlen;using ::strcmp;
using ::abs;inline long abs(long x){return ::labs(x);}inline float abs(float x){return static_cast<float>(::fabs(static_cast<double>(x)));}inline double abs(double x){return ::fabs(x);}inline long double abs(long double x){return static_cast<long double>(::fabs(static_cast<double>(x)));}
#define CL_EIGEN_MATH_UNARY(fn) using ::fn; inline float fn(float a){return static_cast<float>(::fn(static_cast<double>(a)));} inline long double fn(long double a){return static_cast<long double>(::fn(static_cast<double>(a)));}
CL_EIGEN_MATH_UNARY(sqrt) CL_EIGEN_MATH_UNARY(exp) CL_EIGEN_MATH_UNARY(log) CL_EIGEN_MATH_UNARY(log10)
CL_EIGEN_MATH_UNARY(sin) CL_EIGEN_MATH_UNARY(cos) CL_EIGEN_MATH_UNARY(tan) CL_EIGEN_MATH_UNARY(asin) CL_EIGEN_MATH_UNARY(acos) CL_EIGEN_MATH_UNARY(atan)
CL_EIGEN_MATH_UNARY(sinh) CL_EIGEN_MATH_UNARY(cosh) CL_EIGEN_MATH_UNARY(tanh) CL_EIGEN_MATH_UNARY(floor) CL_EIGEN_MATH_UNARY(ceil) CL_EIGEN_MATH_UNARY(round) CL_EIGEN_MATH_UNARY(fabs)
#undef CL_EIGEN_MATH_UNARY
#define CL_EIGEN_MATH_BINARY(fn) using ::fn; inline float fn(float a,float b){return static_cast<float>(::fn(static_cast<double>(a),static_cast<double>(b)));} inline long double fn(long double a,long double b){return static_cast<long double>(::fn(static_cast<double>(a),static_cast<double>(b)));}
CL_EIGEN_MATH_BINARY(pow) CL_EIGEN_MATH_BINARY(atan2) CL_EIGEN_MATH_BINARY(fmod) CL_EIGEN_MATH_BINARY(hypot)
#undef CL_EIGEN_MATH_BINARY
using ::frexp;inline float frexp(float a,int* e){return static_cast<float>(::frexp(static_cast<double>(a),e));}inline long double frexp(long double a,int* e){return static_cast<long double>(::frexp(static_cast<double>(a),e));}
using ::ldexp;inline float ldexp(float a,int e){return static_cast<float>(::ldexp(static_cast<double>(a),e));}inline long double ldexp(long double a,int e){return static_cast<long double>(::ldexp(static_cast<double>(a),e));}
using ::isfinite;using ::isnan;using ::isinf;using ::signbit;

// C++03-compatible subsets of utility/functional/algorithm required by Eigen.
template<class A,class B> struct pair {A first;B second;pair():first(),second(){}pair(const A& a,const B& b):first(a),second(b){}};
template<class A,class B> inline pair<A,B> make_pair(const A& a,const B& b){return pair<A,B>(a,b);}
struct input_iterator_tag{};struct output_iterator_tag{};struct forward_iterator_tag:input_iterator_tag{};struct bidirectional_iterator_tag:forward_iterator_tag{};struct random_access_iterator_tag:bidirectional_iterator_tag{};
template<class T> inline const T& (min)(const T& a,const T& b){return b<a?b:a;}
template<class T> inline const T& (max)(const T& a,const T& b){return a<b?b:a;}
template<class T> inline void swap(T& a,T& b){T t=a;a=b;b=t;}
template<class I,class O> inline O copy(I a,I b,O o){while(a!=b){*o=*a;++a;++o;}return o;}
template<class I,class O> inline O copy_backward(I a,I b,O o){while(a!=b){--b;--o;*o=*b;}return o;}
template<class I,class J> inline J swap_ranges(I a,I b,J j){while(a!=b){std::swap(*a,*j);++a;++j;}return j;}
template<class I,class N,class T> inline I fill_n(I a,N n,const T& v){for(N i=0;i<n;++i,++a)*a=v;return a;}
template<class I,class T> inline void fill(I a,I b,const T& v){for(;a!=b;++a)*a=v;}
template<class A,class R> struct unary_function {typedef A argument_type;typedef R result_type;};
template<class A,class B,class R> struct binary_function {typedef A first_argument_type;typedef B second_argument_type;typedef R result_type;};
#define CL_EIGEN_BINARY_FUNCTOR(name,op,result) template<class T> struct name:binary_function<T,T,result>{ result operator()(const T& a,const T& b)const{return a op b;} };
CL_EIGEN_BINARY_FUNCTOR(plus,+,T) CL_EIGEN_BINARY_FUNCTOR(minus,-,T) CL_EIGEN_BINARY_FUNCTOR(multiplies,*,T) CL_EIGEN_BINARY_FUNCTOR(divides,/,T)
CL_EIGEN_BINARY_FUNCTOR(equal_to,==,bool) CL_EIGEN_BINARY_FUNCTOR(not_equal_to,!=,bool) CL_EIGEN_BINARY_FUNCTOR(less,<,bool) CL_EIGEN_BINARY_FUNCTOR(greater,>,bool)
CL_EIGEN_BINARY_FUNCTOR(less_equal,<=,bool) CL_EIGEN_BINARY_FUNCTOR(greater_equal,>=,bool) CL_EIGEN_BINARY_FUNCTOR(logical_and,&&,bool) CL_EIGEN_BINARY_FUNCTOR(logical_or,||,bool)
#undef CL_EIGEN_BINARY_FUNCTOR
template<class T>struct negate:unary_function<T,T>{T operator()(const T& a)const{return -a;}};
template<class T>struct logical_not:unary_function<T,bool>{bool operator()(const T& a)const{return !a;}};
template<class Pred>struct unary_negate:unary_function<typename Pred::argument_type,bool>{Pred p;explicit unary_negate(const Pred& q):p(q){}bool operator()(const typename Pred::argument_type& a)const{return !p(a);}};
template<class Pred>struct binary_negate:binary_function<typename Pred::first_argument_type,typename Pred::second_argument_type,bool>{Pred p;explicit binary_negate(const Pred& q):p(q){}bool operator()(const typename Pred::first_argument_type& a,const typename Pred::second_argument_type& b)const{return !p(a,b);}};

// Allocator declaration/standard subset needed by Eigen aligned_allocator. The
// initial AVR profile is expressly fixed-size and aborts on any allocator use.
template<class T> class allocator {
 public:
  typedef T value_type;typedef size_t size_type;typedef ptrdiff_t difference_type;typedef T* pointer;typedef const T* const_pointer;typedef T& reference;typedef const T& const_reference;
  template<class U>struct rebind{typedef allocator<U> other;};
  allocator(){}allocator(const allocator&){}template<class U>allocator(const allocator<U>&){}
  size_type max_size()const{return static_cast<size_type>(PTRDIFF_MAX)/sizeof(T);}
  pointer allocate(size_type,const void* =0){::abort();return 0;}
  void deallocate(pointer p,size_type){::free(p);}
  void construct(pointer p,const T& v){::new(static_cast<void*>(p)) T(v);}void destroy(pointer p){p->~T();}
};

enum float_round_style {round_indeterminate=-1,round_toward_zero=0,round_to_nearest=1,round_toward_infinity=2,round_toward_neg_infinity=3};
enum float_denorm_style {denorm_indeterminate=-1,denorm_absent=0,denorm_present=1};
template<class T>struct numeric_limits {
 static const bool is_specialized=false,is_signed=false,is_integer=false,is_exact=false,has_infinity=false,has_quiet_NaN=false,has_signaling_NaN=false,has_denorm_loss=false,is_iec559=false,is_bounded=false,is_modulo=false,traps=false,tinyness_before=false;
 static const int digits=0,digits10=0,max_digits10=0,radix=0,min_exponent=0,min_exponent10=0,max_exponent=0,max_exponent10=0;
 static const float_denorm_style has_denorm=denorm_absent;static const float_round_style round_style=round_toward_zero;
 static T (min)(){return T();}static T (max)(){return T();}static T lowest(){return T();}static T epsilon(){return T();}static T round_error(){return T();}static T infinity(){return T();}static T quiet_NaN(){return T();}static T signaling_NaN(){return T();}static T denorm_min(){return T();}
};
#define CL_EIGEN_INT_LIMIT(T,LO,HI,SIGNED) template<>struct numeric_limits<T>{ \
 static const bool is_specialized=true,is_signed=SIGNED,is_integer=true,is_exact=true,has_infinity=false,has_quiet_NaN=false,has_signaling_NaN=false,has_denorm_loss=false,is_iec559=false,is_bounded=true,is_modulo=!SIGNED,traps=false,tinyness_before=false; \
 static const int digits=sizeof(T)*CHAR_BIT-(SIGNED?1:0),digits10=(digits*301)/1000,max_digits10=0,radix=2,min_exponent=0,min_exponent10=0,max_exponent=0,max_exponent10=0; \
 static const float_denorm_style has_denorm=denorm_absent;static const float_round_style round_style=round_toward_zero; \
 static T (min)(){return static_cast<T>(LO);}static T (max)(){return static_cast<T>(HI);}static T lowest(){return (min)();}static T epsilon(){return T(0);}static T round_error(){return T(0);}static T infinity(){return T(0);}static T quiet_NaN(){return T(0);}static T signaling_NaN(){return T(0);}static T denorm_min(){return T(0);} \
};
// Use a helper type token for multiword integer types, keeping expressions valid.
typedef signed char cl_schar;typedef unsigned char cl_uchar;typedef unsigned short cl_ushort;typedef unsigned int cl_uint;typedef unsigned long cl_ulong;typedef long long cl_ll;typedef unsigned long long cl_ull;
static_assert(sizeof(cl_ll)*CHAR_BIT==64 && sizeof(cl_ull)*CHAR_BIT==64,
              "Stock AVR integer compatibility requires native 64-bit long long");
CL_EIGEN_INT_LIMIT(char,CHAR_MIN,CHAR_MAX,(CHAR_MIN<0)) CL_EIGEN_INT_LIMIT(cl_schar,SCHAR_MIN,SCHAR_MAX,true) CL_EIGEN_INT_LIMIT(cl_uchar,0,UCHAR_MAX,false)
CL_EIGEN_INT_LIMIT(short,SHRT_MIN,SHRT_MAX,true) CL_EIGEN_INT_LIMIT(cl_ushort,0,USHRT_MAX,false) CL_EIGEN_INT_LIMIT(int,INT_MIN,INT_MAX,true) CL_EIGEN_INT_LIMIT(cl_uint,0,UINT_MAX,false)
CL_EIGEN_INT_LIMIT(long,LONG_MIN,LONG_MAX,true) CL_EIGEN_INT_LIMIT(cl_ulong,0,ULONG_MAX,false) CL_EIGEN_INT_LIMIT(cl_ll,INT64_MIN,INT64_MAX,true) CL_EIGEN_INT_LIMIT(cl_ull,0,UINT64_MAX,false)
#undef CL_EIGEN_INT_LIMIT
template<>struct numeric_limits<bool>{static const bool is_specialized=true,is_signed=false,is_integer=true,is_exact=true,has_infinity=false,has_quiet_NaN=false,has_signaling_NaN=false,has_denorm_loss=false,is_iec559=false,is_bounded=true,is_modulo=false,traps=false,tinyness_before=false;static const int digits=1,digits10=0,max_digits10=0,radix=2,min_exponent=0,min_exponent10=0,max_exponent=0,max_exponent10=0;static const float_denorm_style has_denorm=denorm_absent;static const float_round_style round_style=round_toward_zero;static bool (min)(){return false;}static bool (max)(){return true;}static bool lowest(){return false;}static bool epsilon(){return false;}static bool round_error(){return false;}static bool infinity(){return false;}static bool quiet_NaN(){return false;}static bool signaling_NaN(){return false;}static bool denorm_min(){return false;}};
#define CL_EIGEN_FLOAT_LIMIT(T,P,INF,NAN,DN) template<>struct numeric_limits<T>{ \
 static const bool is_specialized=true,is_signed=true,is_integer=false,is_exact=false,has_infinity=true,has_quiet_NaN=true,has_signaling_NaN=false,has_denorm_loss=false,is_iec559=(FLT_RADIX==2&&P##_MANT_DIG==24&&P##_MAX_EXP==128&&sizeof(T)==4),is_bounded=true,is_modulo=false,traps=false,tinyness_before=false; \
 static const int digits=P##_MANT_DIG,digits10=P##_DIG,max_digits10=2+static_cast<long>(digits)*30103L/100000L,radix=FLT_RADIX,min_exponent=P##_MIN_EXP,min_exponent10=P##_MIN_10_EXP,max_exponent=P##_MAX_EXP,max_exponent10=P##_MAX_10_EXP; \
 static const float_denorm_style has_denorm=denorm_present;static const float_round_style round_style=round_to_nearest; \
 static T (min)(){return P##_MIN;}static T (max)(){return P##_MAX;}static T lowest(){return -P##_MAX;}static T epsilon(){return P##_EPSILON;}static T round_error(){return static_cast<T>(.5);}static T infinity(){return INF;}static T quiet_NaN(){return NAN;}static T signaling_NaN(){return NAN;}static T denorm_min(){return DN;} \
};
CL_EIGEN_FLOAT_LIMIT(float,FLT,__builtin_huge_valf(),__builtin_nanf(""),__FLT_DENORM_MIN__)
CL_EIGEN_FLOAT_LIMIT(double,DBL,__builtin_huge_val(),__builtin_nan(""),__DBL_DENORM_MIN__)
CL_EIGEN_FLOAT_LIMIT(long double,LDBL,__builtin_huge_vall(),__builtin_nanl(""),__LDBL_DENORM_MIN__)
#undef CL_EIGEN_FLOAT_LIMIT
template<class T>struct numeric_limits<const T>:numeric_limits<T>{};template<class T>struct numeric_limits<volatile T>:numeric_limits<T>{};template<class T>struct numeric_limits<const volatile T>:numeric_limits<T>{};

// Restricted basic complex value surface required by Eigen Core declarations.
// Real-scalar fixed-size Core/LU is the smoke contract; do not infer support for
// general complex Eigen operations or complete ISO complex exceptional behavior.
template<class T> class complex {
 T re_,im_;
 public:
 typedef T value_type;
 complex(const T& r=T(),const T& i=T()):re_(r),im_(i){}
 template<class U>complex(const complex<U>& o):re_(static_cast<T>(o.real())),im_(static_cast<T>(o.imag())){}
 T real()const{return re_;}T imag()const{return im_;}void real(T v){re_=v;}void imag(T v){im_=v;}
 complex& operator+=(const complex& z){re_+=z.re_;im_+=z.im_;return *this;}complex& operator-=(const complex& z){re_-=z.re_;im_-=z.im_;return *this;}
 complex& operator*=(const complex& z){const T r=re_*z.re_-im_*z.im_;im_=im_*z.re_+re_*z.im_;re_=r;return *this;}
 complex& operator+=(T s){re_+=s;return *this;}complex& operator-=(T s){re_-=s;return *this;}complex& operator*=(T s){re_*=s;im_*=s;return *this;}complex& operator/=(T s){re_/=s;im_/=s;return *this;}
 complex& operator/=(const complex& z){const T a=re_,b=im_,c=z.re_,d=z.im_;if(std::abs(c)>=std::abs(d)){const T r=d/c,den=c+d*r;re_=(a+b*r)/den;im_=(b-a*r)/den;}else{const T r=c/d,den=d+c*r;re_=(a*r+b)/den;im_=(b*r-a)/den;}return *this;}
};
#define CL_EIGEN_COMPLEX_OP(op) template<class T>inline complex<T>operator op(complex<T>a,const complex<T>&b){a op##=b;return a;}template<class T>inline complex<T>operator op(complex<T>a,const T&b){a op##=b;return a;}template<class T>inline complex<T>operator op(const T&a,const complex<T>&b){complex<T>z(a);z op##=b;return z;}
CL_EIGEN_COMPLEX_OP(+) CL_EIGEN_COMPLEX_OP(-) CL_EIGEN_COMPLEX_OP(*) CL_EIGEN_COMPLEX_OP(/)
#undef CL_EIGEN_COMPLEX_OP
template<class T>inline complex<T> operator-(const complex<T>& z){return complex<T>(-z.real(),-z.imag());}template<class T>inline complex<T> operator+(const complex<T>& z){return z;}
template<class T>inline bool operator==(const complex<T>& a,const complex<T>& b){return a.real()==b.real()&&a.imag()==b.imag();}template<class T>inline bool operator!=(const complex<T>& a,const complex<T>& b){return !(a==b);}template<class T>inline bool operator==(const complex<T>& a,const T& b){return a.real()==b&&a.imag()==T(0);}template<class T>inline bool operator!=(const complex<T>& a,const T& b){return !(a==b);}
template<class T>inline T real(const complex<T>& z){return z.real();}template<class T>inline T imag(const complex<T>& z){return z.imag();}template<class T>inline T real(const T& x){return x;}template<class T>inline T imag(const T&){return T(0);}
template<class T>inline complex<T> conj(const complex<T>& z){return complex<T>(z.real(),-z.imag());}template<class T>inline T norm(const complex<T>&z){return z.real()*z.real()+z.imag()*z.imag();}template<class T>inline T abs(const complex<T>&z){return static_cast<T>(std::hypot(z.real(),z.imag()));}template<class T>inline T arg(const complex<T>&z){return static_cast<T>(std::atan2(z.imag(),z.real()));}template<class T>inline T arg(const T&x){return static_cast<T>(std::atan2(T(0),x));}
// Names needed by dependent Eigen templates; only basic finite-input algebra is
// implemented here. General complex transcendentals are deliberately unsupported.
template<class T> complex<T> sqrt(const complex<T>&) = delete;
template<class T> complex<T> exp(const complex<T>&) = delete;
template<class T> complex<T> log(const complex<T>&) = delete;
template<class T> complex<T> pow(const complex<T>&,const complex<T>&) = delete;
template<class T> complex<T> pow(const complex<T>&,const T&) = delete;
} // namespace std
