#include <control_library/control_library.hpp>
#include <cmath>

int main() {
    using namespace control_library;
    Matrix sensitivity(1,2);
    sensitivity << 1.,1.;
    ParameterEstimabilityOptions options;
    options.contrasts=Matrix::Ones(1,2);
    const auto fit=analyze_parameter_estimability(sensitivity,options);
    if(!fit.complete()||fit.rank!=1||fit.parameters.estimable[0]||fit.parameters.estimable[1]||
       !fit.contrasts.estimable[0]||std::abs(fit.contrasts.standard_error(0)-1.)>1e-12||
       fit.selected_parameters.size()!=1||!fit.conditional_resolves_rank)return 1;
    return 0;
}
