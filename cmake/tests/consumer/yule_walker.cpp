#include <control_library/yule_walker.hpp>
#include <iostream>

int main(){
    using namespace control_library;
    // AR(2) with a1=3/8, a2=1/4, supplied normalized covariance [1,1/2,7/16].
    const auto r=fit_yule_walker({1.,.5,.4375});
    if(!r.complete()||r.completed_order!=2||r.coefficients.size()!=2||r.coefficients[0]!=.375||r.coefficients[1]!=.25||
       r.reflection_coefficients[0]!=.5||r.reflection_coefficients[1]!=.25||r.innovation_variance!=.703125||
       !r.represented_equations_within_tolerance||!r.direct_innovation_positive)return 1;
    const auto bad=fit_yule_walker({1.,.5,-.9});
    if(bad.status!=YuleWalkerStatus::nonpositive_innovation||bad.completed_order!=1||!bad.failed_order||*bad.failed_order!=2)return 2;
    std::cout<<"Yule-Walker consumer passed\n";
    return 0;
}
