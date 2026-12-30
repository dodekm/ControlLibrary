#include <control_library/repetitive_compensator.hpp>
#include <iostream>

int main(){
    using namespace control_library;
    auto d=SampledRepetitiveCompensator::constant_initialization(3,0.,{1.,.5,-2.,2.});
    const auto a=d.preview(1.);if(a.current_correction!=0.||a.scheduled_correction!=.5||d.sample_index()!=0||d.phase_index()!=0)return 1;
    (void)d.advance(1.);if(d.current_correction()!=0.||d.phase_index()!=1)return 2;
    (void)d.advance(-1.);(void)d.advance(.5);
    if(d.current_correction()!=.5||d.phase_index()!=0||d.sample_index()!=3)return 3;
    if(d.advance(.5).scheduled_correction!=.75||d.current_correction()!=-.5)return 4;
    auto clipped=SampledRepetitiveCompensator::constant_initialization(1,1.,{1.,1.,-1.,1.});
    const auto b=clipped.advance(0x1p-54);
    if(b.unconstrained_correction!=1.||b.scheduled_correction!=1.||b.clip!=RepetitiveCorrectionClip::upper)return 5;
    std::cout<<"Repetitive compensator consumer passed\n";return 0;
}
