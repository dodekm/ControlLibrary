#include <control_library/control_library.hpp>
#include <cmath>

int main() {
    using namespace control_library;
    Matrix sensitivity(3,2);
    sensitivity << 1.,0., 0.,2., 0.,0.;
    DOptimalMeasurementOptions options;
    options.measurement_count=2;
    const auto fit=select_d_optimal_measurements(sensitivity,options);
    if(!fit.complete()||fit.selected_indices.size()!=2||fit.selected_indices[0]!=1||
       fit.selected_indices[1]!=0||!fit.information_root_available||
       std::abs(fit.total_log_gain-std::log(10.))>1e-12)return 1;
    return 0;
}
