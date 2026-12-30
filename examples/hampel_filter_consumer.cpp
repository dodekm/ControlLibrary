#include <control_library/hampel_filter.hpp>
#include <iostream>

int main(){
    using namespace control_library;
    auto d=SampledHampelFilter::constant_prehistory(0.,{3,3.,.1});
    const auto a=d.preview(10.);
    if(!a.replaced||a.filtered_sample!=0.||a.median_absolute_deviation!=0.||d.sample_index()!=0)return 1;
    const auto b=d.step(10.),c=d.step(10.);
    if(!b.replaced||c.replaced||c.filtered_sample!=10.||d.sample_index()!=2)return 2;
    SampledHampelFilter exact({-(1.-0x1p-52),0.},{3,1.+0x1p-52,0.});
    const auto x=exact.step(1.);
    if(x.absolute_deviation!=1.||x.threshold!=1.||!x.replaced||x.filtered_sample!=0.)return 3;
    std::cout<<"Hampel filter consumer passed\n";return 0;
}
