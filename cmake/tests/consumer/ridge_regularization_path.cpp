#include <control_library/control_library.hpp>
#include <cmath>
int main(){
    using namespace control_library;
    Matrix A=Matrix::Zero(2,2);A.diagonal()<<3.,4.;Vector b(2);b<<6.,8.;
    const auto path=ridge_regularization_path(A,b,{0.,2.});
    if(!path.complete()||path.decompositions!=1||path.points[0].gcv_available||
        !path.points[1].gcv_available||std::abs(path.points[1].coefficients(0)-18./13.)>1e-12||
        std::abs(path.points[1].coefficients(1)-1.6)>1e-12)return 1;
    return 0;
}
