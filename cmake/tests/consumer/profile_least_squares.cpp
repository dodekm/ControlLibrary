#include <control_library/control_library.hpp>
#include <cmath>
int main() {
    using namespace control_library;
    LeastSquaresProblem p;
    p.residual=[](const Vector& x){Vector r(2);r<<x(1)-2.*x(0),x(0);return r;};
    p.jacobian=[](const Vector&){Matrix J(2,2);J<<-2.,1.,1.,0.;return J;};
    Vector reference=Vector::Zero(2),grid(2);grid<<0.,1.;
    const auto out=profile_nonlinear_least_squares(p,reference,0,grid);
    return out.complete()&&out.points.size()==2&&out.points[1].parameters(0)==1.&&
        std::abs(out.points[1].parameters(1)-2.)<1e-7&&std::abs(out.points[1].delta_sum_squares.value-1.)<1e-13?0:1;
}
