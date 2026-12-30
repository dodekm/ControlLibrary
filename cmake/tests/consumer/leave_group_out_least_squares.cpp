#include <control_library/control_library.hpp>
#include <cmath>
int main(){
    using namespace control_library;
    const Matrix X=Matrix::Ones(3,1);Vector y(3);y<<1.,3.,7.;
    const auto z=cross_validate_leave_group_out(X,y,{1,2,3});
    return z.complete()&&z.completed_predictions==3&&std::abs(z.predictions(0)-5.)<1e-12&&std::abs(z.predictions(2)-2.)<1e-12?0:1;
}
