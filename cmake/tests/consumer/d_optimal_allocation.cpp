#include <control_library/control_library.hpp>
#include <cmath>
int main(){
    control_library::Matrix x(2,2);x<<2.,0.,0.,1.;
    const auto r=control_library::optimize_d_optimal_allocation(x);
    return r.complete()&&r.verified_incumbent&&r.gap_resolved&&
           r.weights.size()==2&&r.weights.sum()==1.&&
           std::abs(r.weights(0)-7./8.)<1e-8&&
           std::abs(r.log_information_gain-std::log(81./16.))<1e-10?0:1;
}
