#include <control_library/control_library.hpp>
#include <cmath>
int main(){
    using namespace control_library;
    Matrix x(8,2);x<<2.,0.,-2.,0.,2.,0.,-2.,0.,0.,1.,0.,-1.,0.,1.,0.,-1.;
    CovarianceShrinkageOptions o;o.known_mean=Vector::Zero(2);
    const auto r=estimate_covariance_shrinkage(x,o);
    if(!r.complete()||r.degrees_of_freedom!=8||!r.positive_definite_verified||
        std::abs(r.intensity-25./36.)>1e-12||std::abs(r.covariance(0,0)-(11./36.*2.+25./36.*1.25))>1e-12)return 1;
    return 0;
}
