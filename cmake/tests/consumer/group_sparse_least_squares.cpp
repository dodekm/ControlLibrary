#include <control_library/control_library.hpp>
#include <cmath>
int main() {
    using namespace control_library;
    Matrix A=Matrix::Identity(2,2);
    Vector b(2);b<<3.,4.;
    const auto fit=solve_group_sparse_least_squares(A,b,{0,2},Vector::Constant(1,2.));
    return fit.complete()&&std::abs(fit.solution(0)-1.8)<1e-9&&
        std::abs(fit.solution(1)-2.4)<1e-9?0:1;
}
