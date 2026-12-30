#include <control_library/reference_prefilter.hpp>
int main(){
    using namespace control_library;
    const auto taps=discrete_reference_shaper_taps(2,.5,ReferenceShaperOrder::zero_vibration_derivative);
    ReferencePrefilterOptions o;o.maximum_local_rounding_cell_checks=0;
    auto f=SampledReferencePrefilter::constant_prehistory(taps,0.,o);
    const auto a=f.step(1.),b=f.step(1.),c=f.step(1.),d=f.step(1.),e=f.step(1.);
    return a.reference==4./9.&&b.reference==4./9.&&c.reference==8./9.&&d.reference==8./9.&&e.reference==1.&&
           c.used_lattice_fallback&&f.sample_index()==5&&f.active_taps()==3&&f.history_length()==4?0:1;
}
