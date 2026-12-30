#include <control_library/passivity_damping_injection.hpp>
int main() {
    using namespace control_library;
    const Matrix J=Matrix::Zero(1,1),G=Matrix::Ones(1,1);
    const Vector r=Vector::Ones(1),g=Vector::Constant(1,2.),d=Vector::Constant(1,3.);
    const auto out=evaluate_passivity_damping_injection(J,r,G,g,d);
    return out.complete()&&out.command.size()==1&&out.command(0)==-6.&&
        out.exact_shaping_match&&out.strictly_decreasing_energy&&
        out.energy_rate.fraction==-.5&&out.energy_rate.exponent==5?0:1;
}
