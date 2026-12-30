#include <control_library/control_library.hpp>
#include <cmath>
int main(){
    using namespace control_library;
    const Matrix J=Matrix::Ones(3,1);Vector r(3);r<<1.,-2.,1.;
    SandwichCovarianceOptions o;o.kind=SandwichCovarianceKind::bartlett_hac;o.maximum_lag=1;
    const auto z=estimate_sandwich_covariance(J,r,o);
    return z.complete()&&z.covariance_representable&&std::abs(z.covariance(0,0)-2./9.)<1e-14?0:1;
}
