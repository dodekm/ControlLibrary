#include <control_library/scalar_reference_governor.hpp>
int main() {
    using namespace control_library;
    ScalarReferencePolytope p;p.state_coefficients.resize(6,1);
    p.state_coefficients<<1.,-1.,0.,0.,-.5,.5;
    p.reference_coefficients.resize(6);p.reference_coefficients<<0.,0.,1.,-1.,.5,-.5;
    p.upper_bounds.resize(6);p.upper_bounds<<1.,0.,1.,0.,.25,.25;
    Vector x(1);x<<0.;
    const auto r=govern_scalar_reference(p,x,0.,1.);
    return r.complete()&&r.reference==.5&&r.changed&&!r.reached_requested_reference&&r.limiting_row==4&&
           r.next_reference_infeasible_verified&&r.accepted_rows_verified==6?0:1;
}
