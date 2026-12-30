#include <control_library/control_library.hpp>
#include <cmath>
int main() {
    using namespace control_library;
    Vector v(2);v<<1.,1.;
    Vector w(2);w<<1.,3.;
    auto result=project_weighted_capped_simplex(v,1.,w);
    return result.complete()&&result.mass_met&&result.stationarity_met&&
        std::abs(result.projection(0)-.25)<1e-14&&std::abs(result.projection(1)-.75)<1e-14?0:1;
}
