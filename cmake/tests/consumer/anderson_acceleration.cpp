#include <control_library/control_library.hpp>
#include <cmath>

int main() {
    using namespace control_library;
    auto result=solve_fixed_point_anderson([](const Vector& x){
        return Vector::Constant(1, .9*x(0)+.2);
    },Vector::Zero(1));
    return result.complete() && std::abs(result.solution(0)-2.)<1e-8 &&
        result.accelerated_steps>0 ? 0 : 1;
}
