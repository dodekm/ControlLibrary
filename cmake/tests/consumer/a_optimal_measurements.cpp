#include <control_library/control_library.hpp>
#include <cmath>
int main(){
    using namespace control_library;
    Matrix A(2,2);A<<1.,0.,0.,3.;AOptimalMeasurementOptions o;o.measurement_count=1;
    o.prior_information_root=Matrix::Zero(2,2);o.prior_information_root.diagonal()<<1.,2.;
    const auto r=select_a_optimal_measurements(A,o);
    if(!r.complete()||r.selected_indices.size()!=1||r.selected_indices[0]!=0||
        std::abs(r.total_trace_reduction.value-.5)>1e-12||
        std::abs(r.final_trace.value-.75)>1e-12)return 1;
    return 0;
}
