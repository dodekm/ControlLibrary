#include <control_library/scalar_set_membership.hpp>
#include <iostream>

int main() {
    using namespace control_library;
    ScalarSetMembershipEstimator gain(0.,10.);
    const auto a=gain.observe({2.,1.,4.,6.});
    const auto b=gain.observe({-4.,3.,-5.,-3.});
    const auto s=gain.snapshot();
    if(!a.real_feasible()||!b.real_feasible()||!s.real_feasible()||!s.represented||
       s.represented->lower!=1.5||s.represented->upper!=2.||s.observations!=2)return 1;
    gain.reset(0.,1.);
    if(!gain.observe({3.,0.,1.,1.}).real_feasible())return 2;
    const auto singleton=gain.snapshot();
    if(!singleton.real_feasible()||singleton.represented||!singleton.lower||!singleton.upper||
       !(singleton.lower->floor<singleton.lower->ceiling))return 3;
    std::cout<<"Scalar set-membership consumer passed\n";
    return 0;
}
