#include <control_library/control_library.hpp>
#include <cmath>
int main(){
    using namespace control_library;
    Matrix a=Matrix::Zero(4,4);a.topLeftCorner(3,3).setConstant(.4);a(3,3)=2.;
    PrincipalComponentPursuitOptions o;o.sparse_weight=.5;
    const auto r=principal_component_pursuit(a,o);
    if(!r.complete()||!r.verified_certificate)return 1;
    const double upper=std::scalbn(r.scaled_primal_upper,r.objective_exponent+r.data_exponent);
    const double lower=std::scalbn(r.scaled_dual_lower,r.objective_exponent+r.data_exponent);
    return lower<=2.2+1e-12&&upper>=2.2-1e-12&&upper-lower<1e-5?0:2;
}
