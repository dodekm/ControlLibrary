#include <control_library/control_library.hpp>
#include <cmath>
int main() {
    using namespace control_library;
    VariableProjectionModel m;
    m.design.resize(2,1);m.design<<1.,.4;
    m.design_derivatives={Matrix::Zero(2,1)};
    m.design_derivatives[0](1,0)=1.;
    Vector y(2);y<<2.,3.;
    const auto fit=evaluate_variable_projection(m,y);
    return fit.complete()&&std::abs(fit.coefficients(0)-3.2/1.16)<1e-12&&
        fit.jacobian.rows()==2&&fit.jacobian.cols()==1?0:1;
}
