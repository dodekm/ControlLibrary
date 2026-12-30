#include <control_library/control_library.hpp>
#include <cmath>
int main(){
    using namespace control_library;
    Matrix x(3,1),y(3,2);x<<-1.,0.,1.;y<<1.,6.,3.,5.,5.,4.;
    const auto r=fit_simpls_regression(x,y);
    if(!r.complete()||r.components!=1||r.relative_response_error>1e-12)return 1;
    const auto prediction=predict_simpls(r,Vector::Constant(1,2.));
    if(std::abs(prediction(0)-7.)>1e-12||std::abs(prediction(1)-3.)>1e-12)return 1;
    return 0;
}
