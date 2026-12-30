#include <control_library/control_library.hpp>
int main() {
    using namespace control_library;
    Matrix A=Matrix::Identity(2,2);
    Vector b(2);b<<3.,-4.;
    const auto fit=solve_bounded_least_squares(A,b,Vector::Constant(2,-1.),Vector::Ones(2));
    return fit.complete()&&fit.coefficients(0)==1.&&fit.coefficients(1)==-1.?0:1;
}
