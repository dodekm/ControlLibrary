#include <control_library/control_library.hpp>
#include <cmath>
int main(){
    using namespace control_library;
    LeastSquaresProblem p{
        [](const Vector& x){return Vector::Constant(1,x(0)*x(0)-4.);},
        [](const Vector& x){return Matrix::Constant(1,1,2.*x(0));}};
    const Vector initial=Vector::Constant(1,.2),lower=Vector::Zero(1),upper=Vector::Constant(1,1.5);
    const auto r=solve_box_nonlinear_least_squares(p,initial,lower,upper);
    if(!r.complete()||r.solution(0)!=1.5||std::abs(r.objective.value-.5*1.75*1.75)>1e-12)return 1;
    return 0;
}
