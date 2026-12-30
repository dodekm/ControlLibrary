#include <control_library/control_library.hpp>
#include <cmath>
#include <limits>
int main(){
    using namespace control_library;
    Vector prior(2);prior<<1.,2.;Matrix C(2,2),x(1,2);
    C<<4.,2.,2.,9.;x<<5.,std::numeric_limits<double>::quiet_NaN();
    GaussianObservationMask observed(1,2);observed<<true,false;
    const auto r=impute_conditional_gaussian(x,observed,prior,C);
    if(!r.complete()||r.conditional_means(0,0)!=5.||std::abs(r.conditional_means(0,1)-4.)>1e-12||
        std::abs(r.patterns.at(r.rows.at(0).pattern_index).conditional_covariance(0,0)-8.)>1e-12)return 1;
    return 0;
}
