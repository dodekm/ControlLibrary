#include <control_library/fixed_gain_compensator.hpp>
int main(){
    using namespace control_library;
    FixedDcGainDesignOptions o;o.maximum_local_rounding_cell_checks=0;
    const auto lead=design_fixed_dc_gain_compensator(1.,1.,{1.5,.5},o);
    const auto lag=design_fixed_dc_gain_compensator(1.,1.,{.75,-.25},o);
    return lead.complete()&&lag.complete()&&lead.compensator->kind==FixedDcGainCompensatorKind::lead&&
        lag.compensator->kind==FixedDcGainCompensatorKind::lag&&lead.compensator->pole_time_constant==1.&&
        lead.compensator->zero_time_constant==2.&&lag.compensator->pole_time_constant==1.&&
        lag.compensator->zero_time_constant==.5&&lead.local_response_error_certified&&lag.local_response_error_certified?0:1;
}
