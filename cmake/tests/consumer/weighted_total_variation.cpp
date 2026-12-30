#include <control_library/weighted_total_variation.hpp>

#include <cmath>

int main() {
    using namespace control_library;
    Vector observations(4),costs(3);
    observations<<0.,4.,9.,13.;
    costs<<1.,0.,1.;
    const auto result=solve_weighted_total_variation(observations,costs);
    if(!result.complete()||result.fitted.size()!=4||result.edge_dual.size()!=3)return 1;
    return std::abs(result.fitted(0)-1.)<1e-12&&std::abs(result.fitted(1)-3.)<1e-12&&
           std::abs(result.fitted(2)-10.)<1e-12&&std::abs(result.fitted(3)-12.)<1e-12&&
           result.edge_dual(1)==0.?0:2;
}
