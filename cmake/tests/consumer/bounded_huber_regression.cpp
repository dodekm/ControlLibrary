#include <control_library/control_library.hpp>
#include <cmath>
int main(){
    using namespace control_library;
    const Matrix A=Matrix::Ones(3,1);Vector y(3);y<<0.,0.,10.;
    BoundedHuberOptions o;o.delta=1.;const auto z=solve_bounded_huber_regression(A,y,{}, {},o);
    return z.complete()&&std::abs(z.coefficients(0)-.5)<1e-7&&z.clipped_rows==1?0:1;
}
