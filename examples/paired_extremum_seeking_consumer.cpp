#include <control_library/paired_extremum_seeking.hpp>
#include <iostream>

int main(){
    using namespace control_library;
    PairedExtremumSeeker d(0.,{-4.,4.,.5,.25,2.});
    const auto p=d.probes();if(!p.available||p.lower_probe!=-.5||p.upper_probe!=.5||p.iteration!=0)return 1;
    const auto a=d.advance(p,2.25,.25);
    if(a.next_center!=.5||a.secant_gradient_sign!=-1||a.projection!=PairedExtremumProjection::none||d.iteration()!=1)return 2;
    d.reset(0.);if(d.generation()!=1||d.iteration()!=0||d.center()!=0.)return 3;
    PairedExtremumSeeker unavailable(1.,{0.,2.,0x1p-54,1.,1.});
    const auto x=unavailable.probes();if(x.available||x.lower_probe!=1.||x.upper_probe!=1.)return 4;
    std::cout<<"Paired extremum seeking consumer passed\n";return 0;
}
