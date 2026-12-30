#include <control_library/reference_prefilter.hpp>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
using namespace control_library;
namespace {
std::uint64_t raw(double x){std::uint64_t q{};std::memcpy(&q,&x,sizeof(q));return q;}
void check(bool good,const char* why){if(!good)throw std::runtime_error(why);}
struct Fixture {double current,oldest,newest,expected;std::size_t fallback_midpoints;};
}
int main(){try{
    const double eta=std::numeric_limits<double>::denorm_min();
    const double up=0x1.0000000000001p+0;
    const std::vector<ReferencePrefilterTap> taps{{0,1.,1.},{1,1.,1.},{2,eta,eta}};
    const Fixture cases[]={{1.,.5,up,1.,53},{-1.,-.5,-up,-1.,52},
                           {0.,eta,eta,eta,0},{-0.,-eta,-eta,-eta,0}};
    std::size_t n=0;
    for(const auto& c:cases){Vector history(2);history<<c.oldest,c.newest;
        for(std::size_t budget:{0U,1U,2U}){
            ReferencePrefilterOptions o;o.maximum_local_rounding_cell_checks=budget;
            SampledReferencePrefilter f(taps,history,o);
            const bool fallback=budget<2;
            const auto verify=[&](const ReferencePrefilterStep& r){
                check(raw(r.reference)==raw(c.expected)&&r.sample_index==0,"correct exact RN and index");
                check(r.rounding_cell_checks==budget&&r.used_lattice_fallback==fallback&&
                      r.lattice_midpoints==(fallback?c.fallback_midpoints:0),"local exhaustion/forced/repair diagnostics");
                check(r.minimum_active_input<=r.reference&&r.reference<=r.maximum_active_input,"exact convex hull");++n;
            };
            verify(f.preview(c.current));check(f.sample_index()==0,"preview no mutation");
            verify(f.step(c.current));check(f.sample_index()==1,"step exactly once");
        }
    }
    check(n==24,"complete supplemental scope");
    std::cout<<"Reference prefilter local budget transitions 24 evaluations passed; 4 signed fixtures; budgets 0,1,2\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
