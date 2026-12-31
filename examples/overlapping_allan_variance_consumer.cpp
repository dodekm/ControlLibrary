#include <control_library/overlapping_allan_variance.hpp>
#include <array>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>

int main(){
    const std::vector<double> values{1.,1.,3.,3.,1.,1.};
    const std::array<std::uint64_t,3> variance{
        UINT64_C(0x3fe999999999999a),UINT64_C(0x3ff5555555555555),0U};
    const std::array<std::uint64_t,3> deviation{
        UINT64_C(0x3fec9f25c5bfedd9),UINT64_C(0x3ff279a74590331c),0U};
    const std::array<std::size_t,3> windows{5U,3U,1U};
    const auto bits=[](const double& x){std::uint64_t u{};std::memcpy(&u,&x,sizeof(u));return u;};
    std::cout<<"m,windows,variance_bits,deviation_bits,exact_zero\n";
    for(std::size_t i=0;i<variance.size();++i){
        const auto r=control_library::overlapping_allan_variance(values,i+1U);
        if(!r.computed()||r.window_pairs!=windows[i]||
           bits(r.variance)!=variance[i]||bits(r.deviation)!=deviation[i]||r.exact_zero!=(i==2U))return 1;
        std::cout<<i+1U<<','<<r.window_pairs<<",0x"<<std::hex<<std::setfill('0')<<std::setw(16)<<bits(r.variance)
                 <<",0x"<<std::setw(16)<<bits(r.deviation)<<std::dec<<','<<r.exact_zero<<'\n';
    }
    std::cout<<"OVERLAPPING_ALLAN_VARIANCE_EXAMPLE_PASS\n";
}
