// Source-only strict floating-environment harness, separate from method flags.
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0) || defined(_M_FP_FAST)
#error Strict FENV harness required
#endif
#include <control_library/passivity_damping_injection.hpp>
#include <cfenv>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#define PASSIVITY_X64 1
#endif
using namespace control_library;
namespace {
unsigned checks=0;
void require(bool v,const char* why){++checks;if(!v)throw std::runtime_error(why);}
struct Restore {
    std::fenv_t env{};
#ifdef PASSIVITY_X64
    unsigned csr=_mm_getcsr();
#endif
    bool saved=false;
    Restore(){require(std::fegetenv(&env)==0,"save environment");std::fenv_t held{};
        if(std::feholdexcept(&held)!=0){(void)std::fesetenv(&env);
#ifdef PASSIVITY_X64
            _mm_setcsr(csr);
#endif
            throw std::runtime_error("hold floating exceptions");
        }saved=true;
    }
    ~Restore(){if(saved){(void)std::fesetenv(&env);
#ifdef PASSIVITY_X64
        _mm_setcsr(csr);
#endif
    }}
};
int flags(){
    require(std::feclearexcept(FE_ALL_EXCEPT)==0,"clear flags");
    require(std::feraiseexcept(FE_INEXACT|FE_DIVBYZERO)==0,"seed flags");
    const int f=std::fetestexcept(FE_ALL_EXCEPT);
    require((f&(FE_INEXACT|FE_DIVBYZERO))==(FE_INEXACT|FE_DIVBYZERO),"seed flags observed");return f;
}
#ifdef PASSIVITY_X64
constexpr unsigned ftz=1u<<15,daz=1u<<6,rcmask=3u<<13,controls=0xffc0u,masks=0x1f80u;
unsigned mxcsr_mask(){
    alignas(16) unsigned char save[512]{};
#if defined(_MSC_VER)
    _fxsave64(save);
#elif defined(__GNUC__) || defined(__clang__)
    __asm__ volatile("fxsave64 %0":"=m"(save)::"memory");
#else
#error Unknown x64 compiler
#endif
    std::uint32_t m=0;std::memcpy(&m,save+28,sizeof m);return m==0?0x0000ffbfu:m;
}
void probe(unsigned r){
    volatile double x=1.,p=0x1.8p-53,n=-1.,m=-0x1.8p-53;
    volatile double a=x+p,b=n+m;const double hi=0x1.0000000000001p0;
    require(a==((r==0||r==0x4000)?hi:1.)&&b==((r==0||r==0x2000)?-hi:-1.),"strict actual rounding probe");
}
#endif
void nearest(unsigned mask){
    require(std::fesetround(FE_TONEAREST)==0,"set nearest");
#ifdef PASSIVITY_X64
    _mm_setcsr(_mm_getcsr()&~((ftz|daz)&mask));
    require((_mm_getcsr()&rcmask)==0&&(_mm_getcsr()&masks)==masks,"nearest non-stop gradual controls");
    probe(0);
#else
    (void)mask;
#endif
}
PassivityDampingResult invalid_model(bool pure){
    const Matrix J,G;const Vector r,g,gd,shape,d;
    return pure?evaluate_passivity_damping_injection(J,r,G,g,d):evaluate_passivity_damping_injection(J,r,G,g,gd,shape,d);
}
void rejected(int expected_flags,int mode,unsigned csr){
    // Unsupported environment must precede input validation and be identical
    // through both public overloads. No unmasked-exception control is attempted.
    for(const bool pure:{true,false}){
        const auto z=invalid_model(pure);
        require(z.unsupported_floating_environment&&!z.has_candidate&&z.status==NumericalStatus::numerical_failure&&!z.complete()&&z.command.size()==0&&!z.exact_shaping_match&&!z.shaping_matched&&!z.nonincreasing_energy&&!z.strictly_decreasing_energy,"unsupported precheck");
        require(std::fegetround()==mode&&std::fetestexcept(FE_ALL_EXCEPT)==expected_flags,"mode/flags preserved");
#ifdef PASSIVITY_X64
        require((_mm_getcsr()&controls)==(csr&controls),"MXCSR control bits preserved");
#else
        (void)csr;
#endif
    }
}
}
int main(){try{
    Restore restore;unsigned mask=0;
#ifdef PASSIVITY_X64
    mask=mxcsr_mask();require((mask&rcmask)==rcmask&&(mask&ftz)==ftz,"writable rounding/FTZ controls");
#endif
    nearest(mask);const int seeded=flags();
    for(const bool pure:{true,false}){bool invalid=false;try{(void)invalid_model(pure);}catch(const std::invalid_argument&){invalid=true;}
        require(invalid&&std::fetestexcept(FE_ALL_EXCEPT)==seeded&&std::fegetround()==FE_TONEAREST,"supported invalid path");}
    const int dirs[]={FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO};
#ifdef PASSIVITY_X64
    const unsigned bits[]={0x2000u,0x4000u,0x6000u};
#endif
    for(unsigned i=0;i<3;++i){
        nearest(mask);require(std::fesetround(dirs[i])==0,"directed setup");
#ifdef PASSIVITY_X64
        require((_mm_getcsr()&rcmask)==bits[i],"directed bits");probe(bits[i]);
#endif
        const int expected=flags();unsigned csr=0;
#ifdef PASSIVITY_X64
        csr=_mm_getcsr();
#endif
        rejected(expected,dirs[i],csr);
    }
    std::cout<<"STANDARD_MODES PASS 3/3\n";
#ifdef PASSIVITY_X64
    unsigned n=0;
    for(unsigned b:{ftz,daz,ftz|daz}){
        if((b&mask)!=b){std::cout<<"MXCSR_CONTROL SKIP "<<b<<'\n';continue;}
        nearest(mask);(void)flags();const unsigned csr=_mm_getcsr()|b;_mm_setcsr(csr);
        const int expected=std::fetestexcept(FE_ALL_EXCEPT);rejected(expected,FE_TONEAREST,csr);++n;
        std::cout<<"MXCSR_CONTROL PASS "<<b<<'\n';
    }
    require(n>=1,"FTZ actually tested");
    for(unsigned b:bits){
        nearest(mask);_mm_setcsr((_mm_getcsr()&~rcmask)|b);probe(b);const int expected=flags();const unsigned csr=_mm_getcsr();
        require((csr&rcmask)==b,"sticky seeding retained actual directed bits");const int reported=std::fegetround();rejected(expected,reported,csr);
        std::cout<<"MIXED_MXCSR_MODE PASS "<<b<<" CRT="<<reported<<'\n';
    }
#endif
    std::cout<<"Passivity damping independent FENV controls PASS "<<checks<<" checks\n";return 0;
}catch(const std::exception& e){std::cerr<<"Passivity FENV HOLD: "<<e.what()<<'\n';return 1;}}
