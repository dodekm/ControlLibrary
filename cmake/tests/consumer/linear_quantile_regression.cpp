#include <control_library/control_library.hpp>
#include <cmath>
int main(){
    using namespace control_library;
    Matrix A=Matrix::Ones(4,1);Vector b(4);b<<0.,1.,2.,3.;
    const auto r=linear_quantile_regression(A,b,{.5,.75});
    if(!r.complete()||r.scalar_sorts!=1||r.decompositions!=0||
        r.points[0].coefficients(0)!=1.||r.points[1].coefficients(0)!=2.||r.points[0].fenchel_gap.value!=0.)return 1;
    return 0;
}
