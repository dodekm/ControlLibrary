#include <control_library/overlapping_allan_variance.hpp>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

namespace {
using U=std::uint64_t;
U bits(const double& x){U u{};std::memcpy(&u,&x,sizeof(u));return u;}
double from_bits(U u){double x{};std::memcpy(&x,&u,sizeof(x));return x;}
bool nan_raw(U u){return (u&UINT64_C(0x7ff0000000000000))==UINT64_C(0x7ff0000000000000)&&(u&UINT64_C(0x000fffffffffffff))!=0U;}
}
int main(){
    using namespace control_library;
    const auto ramp=overlapping_allan_variance({0.,1.,2.,3.,4.},1U);
    if(!ramp.computed()||ramp.window_pairs!=4U||ramp.completed_window_pairs!=4U||
       ramp.square_word_products!=4U||!ramp.variance_exact||ramp.deviation_exact||ramp.exact_zero||
       bits(ramp.variance)!=UINT64_C(0x3fe0000000000000)||bits(ramp.deviation)!=UINT64_C(0x3fe6a09e667f3bcd))return 1;
    OverlappingAllanOptions zero_cap;zero_cap.maximum_square_word_products=0U;
    const auto periodic=overlapping_allan_variance({0.,1.,0.,1.,0.,1.},2U,zero_cap);
    if(!periodic.computed()||!periodic.exact_zero||!periodic.variance_exact||!periodic.deviation_exact||
       periodic.completed_window_pairs!=3U||periodic.square_word_products!=0U||
       bits(periodic.variance)!=0U||bits(periodic.deviation)!=0U)return 2;
    const auto tiny=overlapping_allan_variance({0.,from_bits(UINT64_C(0x1e60000000000000))},1U);
    if(!tiny.computed()||tiny.exact_zero||tiny.variance_exact||tiny.deviation_exact||
       bits(tiny.variance)!=0U||bits(tiny.deviation)!=UINT64_C(0x1e56a09e667f3bcd))return 3;
    const auto excess_v=overlapping_allan_variance({from_bits(UINT64_C(0x5ff6a09e667f3bcc)),from_bits(UINT64_C(0xdc932a551f6e2ed0))},1U);
    if(!excess_v.computed()||!excess_v.variance_exceeds_finite_range||excess_v.deviation_exceeds_finite_range||
       excess_v.variance_exact||bits(excess_v.variance)!=UINT64_C(0x7fefffffffffffff)||
       bits(excess_v.deviation)!=UINT64_C(0x5ff0000000000000))return 4;
    const auto excess_d=overlapping_allan_variance({from_bits(UINT64_C(0x7fefffffffffffff)),from_bits(UINT64_C(0xffda827999fcef32))},1U);
    if(!excess_d.computed()||!excess_d.variance_exceeds_finite_range||!excess_d.deviation_exceeds_finite_range||
       excess_d.deviation_exact||bits(excess_d.variance)!=UINT64_C(0x7ff0000000000000)||
       bits(excess_d.deviation)!=UINT64_C(0x7fefffffffffffff))return 5;
    OverlappingAllanOptions short_record;short_record.maximum_observations=1U;
    const auto refused=overlapping_allan_variance({0.,std::numeric_limits<double>::quiet_NaN()},1U,short_record);
    if(refused.status!=OverlappingAllanStatus::observation_limit||refused.computed()||refused.completed_window_pairs!=0U||
       refused.square_word_products!=0U||!nan_raw(bits(refused.variance))||!nan_raw(bits(refused.deviation)))return 6;
    const auto partial=overlapping_allan_variance({0.,0.,0.,1.},1U,zero_cap);
    if(partial.status!=OverlappingAllanStatus::square_work_limit||partial.computed()||partial.window_pairs!=3U||
       partial.completed_window_pairs!=2U||partial.square_word_products!=0U||
       !nan_raw(bits(partial.variance))||!nan_raw(bits(partial.deviation)))return 7;
    std::cout<<"OVERLAPPING_ALLAN_VARIANCE_RELOCATED_CONSUMER_PASS cases=7\n";
    return 0;
}
