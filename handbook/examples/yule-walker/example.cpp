#include <control_library/yule_walker.hpp>
#include <cmath>
#include <iostream>
#include <vector>

int main() {
    using namespace control_library;
    YuleWalkerOptions exact;
    exact.residual_tolerance = 0.0;
    for (int exponent : {-900, 0, 900}) {
        const double s = std::scalbn(1.0, exponent);
        auto fit = fit_yule_walker(
            {s, 0.5*s, 0.4375*s, (37.0/128.0)*s}, exact);
        if (!fit.complete() || fit.requested_order != 3 ||
            fit.completed_order != 3 || fit.failed_order ||
            fit.coefficients != std::vector<double>{0.375,0.25,0.0} ||
            fit.reflection_coefficients !=
                std::vector<double>{0.5,0.25,0.0} ||
            fit.normalized_innovation_variances !=
                std::vector<double>{1.0,0.75,45.0/64.0,45.0/64.0} ||
            fit.innovation_variance != (45.0/64.0)*s ||
            fit.normalized_direct_innovation != 45.0/64.0 ||
            !fit.direct_innovation_positive ||
            !fit.represented_equations_within_tolerance ||
            fit.max_scaled_equation_residual != 0.0) return 1;
    }
    auto with_floor = exact;
    with_floor.relative_innovation_floor = 45.0/64.0;
    const auto floor = fit_yule_walker({1.0,0.5,0.4375},with_floor);
    const auto pair = fit_yule_walker({1.0,0.5,1.0},exact);
    for (const auto* prefix : {&floor,&pair}) {
        if (prefix->requested_order != 2 || prefix->completed_order != 1 ||
            prefix->failed_order != 2 || prefix->complete() ||
            prefix->coefficients != std::vector<double>{0.5} ||
            prefix->normalized_innovation_variances !=
                std::vector<double>{1.0,0.75}) return 2;
    }
    if (floor.status != YuleWalkerStatus::innovation_floor ||
        pair.status != YuleWalkerStatus::nonpositive_innovation) return 3;
    auto floor_zero = exact;
    floor_zero.relative_innovation_floor = 0.0;
    const auto near_singular =
        fit_yule_walker({1.0,1.0-0x1p-47},floor_zero);
    if (near_singular.status != YuleWalkerStatus::innovation_floor ||
        near_singular.requested_order != 1 ||
        near_singular.completed_order != 0 ||
        near_singular.failed_order != 1 ||
        near_singular.applied_relative_innovation_floor != 0x1p-46)
        return 4;
    std::cout << "YULE_WALKER_HANDBOOK_EXAMPLE_PASS cases=6\n";
}
