#include <control_library/control_library.hpp>
#include <cmath>
int main(){
    using namespace control_library;
    Matrix a=Matrix::Zero(7,4);a(0,0)=8.;a(1,1)=4.;a(2,2)=2.;a(3,3)=1.;
    RandomizedSVDOptions o;o.order=2;o.oversampling=2;o.power_iterations=0;o.maximum_relative_frobenius_error=.25;
    const auto r=randomized_svd(a,o);
    if(!r.complete()||!r.verified_approximation||r.retained_order!=2||r.matrix_passes!=5)return 1;
    return std::abs(r.relative_frobenius_error-std::sqrt(5./85.))<1e-12?0:2;
}
