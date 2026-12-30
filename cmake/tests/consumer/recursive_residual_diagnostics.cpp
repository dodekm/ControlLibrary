#include <control_library/control_library.hpp>
#include <cmath>
int main(){
    using namespace control_library;
    const Matrix X=Matrix::Ones(3,1);Vector y(3);y<<1.,3.,5.;
    const auto z=analyze_recursive_residuals(X,y,2);
    return z.complete()&&z.samples.size()==1&&std::abs(z.samples[0].residual.value-3.*std::sqrt(2./3.))<1e-13?0:1;
}
