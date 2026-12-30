#include <control_library/control_library.hpp>
#include <cmath>
int main(){
    using namespace control_library;
    Matrix A=Matrix::Identity(3,3);Vector b(3);b<<3.,-2.,1.;
    const auto fit=orthogonal_matching_pursuit(A,b,2);
    if(!fit.complete()||fit.support.size()!=2||fit.support[0]!=0||fit.support[1]!=1||
        fit.coefficients(0)!=3.||fit.coefficients(1)!=-2.||fit.coefficients(2)!=0.||
        std::abs(fit.residual_norm.value-1.)>1e-12)return 1;
    return 0;
}
