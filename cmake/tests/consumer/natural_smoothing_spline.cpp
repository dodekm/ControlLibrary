#include <control_library/natural_smoothing_spline.hpp>
#include <cmath>
int main(){
    using namespace control_library;
    Vector x(3),y(3);x<<0.,1.,2.;y<<0.,1.,0.;
    const auto s=fit_natural_smoothing_spline(x,y,1.);
    return s.complete()&&std::abs(s.fitted_values(1)-.4)<1e-12&&std::abs(s.evaluate(.5)-59./160.)<1e-12&&
        s.second_derivative(0.)==0.&&s.second_derivative(2.)==0.?0:1;
}
