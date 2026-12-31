#include <control_library/gaussian_chance_constraint.hpp>
#include <cmath>
#include <iostream>
#include <limits>

int main(){
    using namespace control_library;
    // Purely illustrative, normalized stochastic process output; k is supplied.
    const auto result=gaussian_upper_chance_mean_bound(80.,4.,2.);
    if(!result.complete()||result.maximum_mean!=76.||!result.exact_boundary||
       !gaussian_upper_chance_feasible(76.,80.,4.,2.)||
       gaussian_upper_chance_feasible(std::nextafter(76.,std::numeric_limits<double>::infinity()),80.,4.,2.))return 1;
    std::cout<<"Gaussian chance upper mean="<<result.maximum_mean<<" exact_boundary="<<result.exact_boundary<<"\n";
}
