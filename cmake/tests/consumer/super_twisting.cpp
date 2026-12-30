#include <control_library/super_twisting.hpp>

int main(){
    using namespace control_library;
    SampledSuperTwisting c({3.,1.,.25},1.);
    const auto a=c.step(1.);
    if(a.control!=-2.||!a.unclamped_control||*a.unclamped_control!=-2.||a.integral_after!=.75||c.integral_state()!=.75)return 1;
    SampledSuperTwisting limited({1.,1.,.5,-1.25,2.,true});
    const auto b=limited.step(1.);
    return b.control==-1.&&b.integration_frozen&&limited.integral_state()==0.?0:2;
}
