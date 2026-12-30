#include <control_library/pid_tuning.hpp>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <iostream>
#include <complex>
#include <limits>
#include <stdexcept>

using namespace control_library;
namespace {
void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
void near(double actual,double expected,double relative,const char* message){
    require(std::isfinite(actual)&&std::abs(actual-expected)<=relative*std::abs(expected),message);
}
void throws_invalid(PidTimeDelayModel model,double response){
    bool ok=false;try{(void)tune_pid_time_delay(model,response);}catch(const std::invalid_argument&){ok=true;}
    require(ok,"Invalid model/response must throw invalid_argument");
}
void require_failure(const PidTimeDelayTuningResult& r){
    require(!r.complete()&&r.status==NumericalStatus::numerical_failure&&
            !r.message.empty()&&std::isnan(r.controller_gain)&&std::isnan(r.integral_time)&&
            std::isnan(r.derivative_time)&&std::isnan(r.kp)&&std::isnan(r.ki)&&std::isnan(r.kd),
            "Unrepresentable result cannot expose partial gains");
}
void known_answers(){
    const PidTimeDelayModel thermal{2.,20.,0.,2.};
    const auto simc=tune_pid_time_delay(thermal,2.);
    require(simc.complete()&&simc.controller_gain==2.5&&simc.integral_time==16.&&
            simc.derivative_time==0.&&simc.kp==2.5&&simc.ki==.15625&&simc.kd==0.,
            "Thermal FOPDT analytic SIMC PI gains");
    const auto imc=tune_pid_time_delay(thermal,2.,PidTimeDelayRule::imc_direct_synthesis);
    require(imc.complete()&&imc.controller_gain==2.5&&imc.integral_time==20.&&imc.ki==.125,
            "IMC/direct-synthesis integral time is the dominant lag");
    const PidTimeDelayModel negative{-.5,8.,2.,1.};
    const auto pid=tune_pid_time_delay(negative,1.);
    require(pid.complete()&&pid.controller_gain==-8.&&pid.integral_time==8.&&pid.derivative_time==2.&&
            pid.kp==-10.&&pid.ki==-1.&&pid.kd==-16.,"Negative-gain SOPDT series to parallel feedback gains");
    const auto cap=tune_pid_time_delay({2.,32.,4.,1.},1.);
    require(cap.complete()&&cap.controller_gain==8.&&cap.integral_time==8.&&cap.derivative_time==4.&&
           cap.kp==12.&&cap.ki==1.&&cap.kd==32.,"Capped SIMC SOPDT conversion");
    const auto equal_poles=tune_pid_time_delay({1.,4.,4.,0.},2.);
    require(equal_poles.complete()&&equal_poles.integral_time==4.&&equal_poles.derivative_time==4.&&
            equal_poles.controller_gain==2.&&equal_poles.kp==4.&&equal_poles.ki==.5&&equal_poles.kd==8.,
            "Equal stable lags and zero delay are permitted");
}
void continuous_feedback_equivalence(){
    using C=std::complex<double>;
    // Independent delay-free continuous model, where IMC direct synthesis
    // exactly cancels the real lag poles in the ideal feedback transfer.
    for (double secondary : {0.,2.,8.}) {
        const PidTimeDelayModel model{-2.,8.,secondary,0.};
        const auto r=tune_pid_time_delay(model,2.,PidTimeDelayRule::imc_direct_synthesis);
        require(r.complete(),"Delay-free feedback model must be tunable");
        for(double omega:{.01,.1,1.,10.}) {
            const C s(0.,omega);
            const C plant=model.process_gain/((1.+model.dominant_time_constant*s)*(1.+secondary*s));
            const C series=r.controller_gain*(1.+1./(r.integral_time*s))*(1.+r.derivative_time*s);
            const C parallel=r.kp+r.ki/s+r.kd*s;
            require(std::abs(series-parallel)<=2e-14*std::abs(series),"Independent series expansion equality");
            const C loop=plant*parallel,closed=loop/(1.+loop),expected=1./(1.+2.*s);
            require(std::abs(closed-expected)<=2e-14*std::abs(expected),"Delay-free IMC ideal feedback reference");
        }
    }
}
void unit_conventions(){
    const PidTimeDelayModel original{-4.,32.,8.,2.};
    const auto a=tune_pid_time_delay(original,2.);
    const auto b=tune_pid_time_delay({-4.,256.,64.,16.},16.);
    require(a.complete()&&b.complete()&&a.kp==b.kp&&a.controller_gain==b.controller_gain&&
            b.integral_time==8.*a.integral_time&&b.derivative_time==8.*a.derivative_time&&
            b.ki==a.ki/8.&&b.kd==8.*a.kd,"Scaling all time units changes ki/kd with correct dimensions");
    const auto c=tune_pid_time_delay({8.,32.,8.,2.},2.);
    require(c.complete()&&c.kp==-a.kp/2.&&c.ki==-a.ki/2.&&c.kd==-a.kd/2.,
            "Process gain scaling and sign reverse controller gains consistently");
}
void range_and_validation(){
    const double M=std::numeric_limits<double>::max(),tiny=std::numeric_limits<double>::denorm_min();
    const auto a=tune_pid_time_delay({1.,M,0.,M},M);
    require(a.complete()&&a.controller_gain==.5&&a.integral_time==M&&a.kp==.5&&a.ki==0x1p-1025,
            "An unrepresentable delay-plus-response sum may still yield finite gains");
    const auto b=tune_pid_time_delay({M,M,0.,1.},1.);
    require(b.complete()&&b.controller_gain==.5&&b.integral_time==8.&&b.ki==.0625,
            "Unrepresentable gain-times-time intermediate may still yield finite gains");
    const auto c=tune_pid_time_delay({tiny,1.,0.,0.},M);
    require(c.complete(),"Underflow-prone reciprocal is not formed prematurely");
    near(c.kp,0x1p50,4e-15,"Extreme finite process gain/time cancellation");
    require_failure(tune_pid_time_delay({tiny,tiny,0.,0.},tiny));
    require_failure(tune_pid_time_delay({1.,1.,tiny,0.},M));
    throws_invalid({0.,1.,0.,0.},1.);throws_invalid({1.,0.,0.,0.},1.);
    throws_invalid({1.,1.,2.,0.},1.);throws_invalid({1.,1.,-1.,0.},1.);
    throws_invalid({1.,1.,0.,-1.},1.);throws_invalid({1.,1.,0.,0.},0.);
    throws_invalid({1.,1.,0.,1.},0.);throws_invalid({1.,1.,0.,0.},-1.);
    throws_invalid({std::numeric_limits<double>::infinity(),1.,0.,0.},1.);
    throws_invalid({1.,1.,0.,0.},std::numeric_limits<double>::quiet_NaN());
    bool invalid_rule=false;try{(void)tune_pid_time_delay({1.,1.,0.,0.},1.,static_cast<PidTimeDelayRule>(99));}catch(const std::invalid_argument&){invalid_rule=true;}
    require(invalid_rule,"Unknown tuning rule is rejected");
}

void independent_range_boundaries(){
    // Exact Fraction fixtures. Successful subnormal cases chosen away from
    // ambiguous roundoff (or exact dyadic rounding); failures distinguish
    // Kc, Ki, Kp and Kd instead of only a generic nonfinite answer.
    struct RangeFixture {
        const char* name;
        PidTimeDelayModel model;
        double response;
        PidTimeDelayRule rule;
        bool success;
        std::array<double,6> expected;
    };
    const RangeFixture fixtures[]={
        {"nonzero_minsub_controller_gain",{0x1.0000000000000p+0, 0x0.0000000000001p-1022, 0x0.0p+0, 0x0.0p+0},0x1.0000000000000p+0,PidTimeDelayRule::simc,true,{0x0.0000000000001p-1022, 0x0.0000000000001p-1022, 0x0.0p+0, 0x0.0000000000001p-1022, 0x1.0000000000000p+0, 0x0.0p+0}},
        {"nonzero_minsub_secondary_and_derivative_gain",{0x1.0000000000000p+0, 0x1.0000000000000p+0, 0x0.0000000000001p-1022, 0x0.0p+0},0x1.0000000000000p+0,PidTimeDelayRule::simc,true,{0x1.0000000000000p+0, 0x1.0000000000000p+0, 0x0.0000000000001p-1022, 0x1.0000000000000p+0, 0x1.0000000000000p+0, 0x0.0000000000001p-1022}},
        {"controller_exact_half_minsub_tie",{0x1.0000000000000p+0, 0x0.0000000000001p-1022, 0x0.0p+0, 0x0.0p+0},0x1.0000000000000p+1,PidTimeDelayRule::simc,false,{0.,0.,0.,0.,0.,0.}},
        {"controller_above_half_minsub",{0x1.0000000000000p+0, 0x0.0000000000001p-1022, 0x0.0p+0, 0x0.0p+0},0x1.8000000000000p+0,PidTimeDelayRule::simc,true,{0x0.0000000000001p-1022, 0x0.0000000000001p-1022, 0x0.0p+0, 0x0.0000000000001p-1022, 0x1.5555555555555p-1, 0x0.0p+0}},
        {"integral_gain_minsub",{0x1.0000000000000p+600, 0x1.0000000000000p+100, 0x0.0p+0, 0x0.0p+0},0x1.0000000000000p+474,PidTimeDelayRule::simc,true,{0x1.0000000000000p-974, 0x1.0000000000000p+100, 0x0.0p+0, 0x1.0000000000000p-974, 0x0.0000000000001p-1022, 0x0.0p+0}},
        {"only_integral_gain_half_minsub_tie",{0x1.0000000000000p+600, 0x1.0000000000000p+100, 0x0.0p+0, 0x0.0p+0},0x1.0000000000000p+475,PidTimeDelayRule::simc,false,{0.,0.,0.,0.,0.,0.}},
        {"only_integral_gain_overflow",{0x0.0000000000001p-1022, 0x0.0000000000001p-1022, 0x0.0p+0, 0x0.0p+0},0x1.0000000000000p+0,PidTimeDelayRule::simc,false,{0.,0.,0.,0.,0.,0.}},
        {"only_proportional_gain_overflow",{0x0.8000000000000p-1022, 0x1.0000000000000p+0, 0x1.0000000000000p+0, 0x0.0p+0},0x1.0000000000000p+0,PidTimeDelayRule::simc,false,{0.,0.,0.,0.,0.,0.}},
        {"only_derivative_gain_overflow",{0x1.0000000000000p-1, 0x1.fffffffffffffp+1023, 0x1.fffffffffffffp+1023, 0x0.0p+0},0x1.fffffffffffffp+1023,PidTimeDelayRule::simc,false,{0.,0.,0.,0.,0.,0.}},
        {"only_derivative_gain_below_half_minsub",{0x1.0000000000000p+0, 0x1.0000000000000p+0, 0x0.0000000000001p-1022, 0x0.0p+0},0x1.0000000000000p+2,PidTimeDelayRule::simc,false,{0.,0.,0.,0.,0.,0.}},
        {"nonzero_minsub_controller_gain",{-0x1.0000000000000p+0, 0x0.0000000000001p-1022, 0x0.0p+0, 0x0.0p+0},0x1.0000000000000p+0,PidTimeDelayRule::simc,true,{-0x0.0000000000001p-1022, 0x0.0000000000001p-1022, 0x0.0p+0, -0x0.0000000000001p-1022, -0x1.0000000000000p+0, 0x0.0p+0}},
        {"nonzero_minsub_secondary_and_derivative_gain",{-0x1.0000000000000p+0, 0x1.0000000000000p+0, 0x0.0000000000001p-1022, 0x0.0p+0},0x1.0000000000000p+0,PidTimeDelayRule::simc,true,{-0x1.0000000000000p+0, 0x1.0000000000000p+0, 0x0.0000000000001p-1022, -0x1.0000000000000p+0, -0x1.0000000000000p+0, -0x0.0000000000001p-1022}},
        {"controller_exact_half_minsub_tie",{-0x1.0000000000000p+0, 0x0.0000000000001p-1022, 0x0.0p+0, 0x0.0p+0},0x1.0000000000000p+1,PidTimeDelayRule::simc,false,{0.,0.,0.,0.,0.,0.}},
        {"controller_above_half_minsub",{-0x1.0000000000000p+0, 0x0.0000000000001p-1022, 0x0.0p+0, 0x0.0p+0},0x1.8000000000000p+0,PidTimeDelayRule::simc,true,{-0x0.0000000000001p-1022, 0x0.0000000000001p-1022, 0x0.0p+0, -0x0.0000000000001p-1022, -0x1.5555555555555p-1, 0x0.0p+0}},
        {"integral_gain_minsub",{-0x1.0000000000000p+600, 0x1.0000000000000p+100, 0x0.0p+0, 0x0.0p+0},0x1.0000000000000p+474,PidTimeDelayRule::simc,true,{-0x1.0000000000000p-974, 0x1.0000000000000p+100, 0x0.0p+0, -0x1.0000000000000p-974, -0x0.0000000000001p-1022, 0x0.0p+0}},
        {"only_integral_gain_half_minsub_tie",{-0x1.0000000000000p+600, 0x1.0000000000000p+100, 0x0.0p+0, 0x0.0p+0},0x1.0000000000000p+475,PidTimeDelayRule::simc,false,{0.,0.,0.,0.,0.,0.}},
        {"only_integral_gain_overflow",{-0x0.0000000000001p-1022, 0x0.0000000000001p-1022, 0x0.0p+0, 0x0.0p+0},0x1.0000000000000p+0,PidTimeDelayRule::simc,false,{0.,0.,0.,0.,0.,0.}},
        {"only_proportional_gain_overflow",{-0x0.8000000000000p-1022, 0x1.0000000000000p+0, 0x1.0000000000000p+0, 0x0.0p+0},0x1.0000000000000p+0,PidTimeDelayRule::simc,false,{0.,0.,0.,0.,0.,0.}},
        {"only_derivative_gain_overflow",{-0x1.0000000000000p-1, 0x1.fffffffffffffp+1023, 0x1.fffffffffffffp+1023, 0x0.0p+0},0x1.fffffffffffffp+1023,PidTimeDelayRule::simc,false,{0.,0.,0.,0.,0.,0.}},
        {"only_derivative_gain_below_half_minsub",{-0x1.0000000000000p+0, 0x1.0000000000000p+0, 0x0.0000000000001p-1022, 0x0.0p+0},0x1.0000000000000p+2,PidTimeDelayRule::simc,false,{0.,0.,0.,0.,0.,0.}},
        {"SIMC_exact_cap_adjacent",{0x1.0000000000000p+0, 0x1.0000000000000p+2, 0x1.0000000000000p-1, 0x0.0p+0},0x1.fffffffffffffp-1,PidTimeDelayRule::imc_direct_synthesis,true,{0x1.0000000000001p+2, 0x1.0000000000000p+2, 0x1.0000000000000p-1, 0x1.2000000000001p+2, 0x1.0000000000001p+0, 0x1.0000000000001p+1}},
        {"SIMC_exact_cap_adjacent",{0x1.0000000000000p+0, 0x1.0000000000000p+2, 0x1.0000000000000p-1, 0x0.0p+0},0x1.fffffffffffffp-1,PidTimeDelayRule::simc,true,{0x1.0000000000001p+2, 0x1.fffffffffffffp+1, 0x1.0000000000000p-1, 0x1.2000000000001p+2, 0x1.0000000000001p+0, 0x1.0000000000001p+1}},
        {"SIMC_exact_cap_adjacent",{0x1.0000000000000p+0, 0x1.0000000000000p+2, 0x1.0000000000000p-1, 0x0.0p+0},0x1.0000000000000p+0,PidTimeDelayRule::imc_direct_synthesis,true,{0x1.0000000000000p+2, 0x1.0000000000000p+2, 0x1.0000000000000p-1, 0x1.2000000000000p+2, 0x1.0000000000000p+0, 0x1.0000000000000p+1}},
        {"SIMC_exact_cap_adjacent",{0x1.0000000000000p+0, 0x1.0000000000000p+2, 0x1.0000000000000p-1, 0x0.0p+0},0x1.0000000000000p+0,PidTimeDelayRule::simc,true,{0x1.0000000000000p+2, 0x1.0000000000000p+2, 0x1.0000000000000p-1, 0x1.2000000000000p+2, 0x1.0000000000000p+0, 0x1.0000000000000p+1}},
        {"SIMC_exact_cap_adjacent",{0x1.0000000000000p+0, 0x1.0000000000000p+2, 0x1.0000000000000p-1, 0x0.0p+0},0x1.0000000000001p+0,PidTimeDelayRule::imc_direct_synthesis,true,{0x1.ffffffffffffep+1, 0x1.0000000000000p+2, 0x1.0000000000000p-1, 0x1.1ffffffffffffp+2, 0x1.ffffffffffffep-1, 0x1.ffffffffffffep+0}},
        {"SIMC_exact_cap_adjacent",{0x1.0000000000000p+0, 0x1.0000000000000p+2, 0x1.0000000000000p-1, 0x0.0p+0},0x1.0000000000001p+0,PidTimeDelayRule::simc,true,{0x1.ffffffffffffep+1, 0x1.0000000000000p+2, 0x1.0000000000000p-1, 0x1.1ffffffffffffp+2, 0x1.ffffffffffffep-1, 0x1.ffffffffffffep+0}},
    };
    constexpr double normal_min=std::numeric_limits<double>::min();
    constexpr double relative=8.*std::numeric_limits<double>::epsilon();
    for(const auto& f:fixtures){
        const auto z=tune_pid_time_delay(f.model,f.response,f.rule);
        if(!f.success){require_failure(z);continue;}
        require(z.complete(),f.name);
        const std::array<double,6> actual{{z.controller_gain,z.integral_time,
            z.derivative_time,z.kp,z.ki,z.kd}};
        for(std::size_t i=0;i<actual.size();++i){
            const double b=f.expected[i],a=actual[i];
            require(std::isfinite(a),f.name);
            if(std::abs(b)<normal_min || i==1 || i==2)
                require(a==b,f.name);  // exact dyadic time/robust subnormal fixtures
            else
                require(std::abs(a/b-1.)<=relative,f.name);
        }
    }
    // Independent materialization of both forms; at a subnormal gain the
    // rounded series parameters must not be used to recompute ki.
    const double eta=std::numeric_limits<double>::denorm_min();
    const auto z=tune_pid_time_delay({1.,eta,0.,0.},1.5);
    require(z.complete()&&z.controller_gain==eta&&z.integral_time==eta&&
            z.controller_gain/z.integral_time==1.&&
            std::abs(z.ki-2./3.)<=relative,"Independent subnormal series/parallel materialization");
}
} // namespace
int main(){
    require(std::fegetround()==FE_TONEAREST,"Round-to-nearest native test precondition");
    known_answers();continuous_feedback_equivalence();unit_conventions();range_and_validation();independent_range_boundaries();
    require(std::fegetround()==FE_TONEAREST,"Preserve native round-to-nearest mode");
    std::cout << "PID_TUNING_FOCUS_PASS original_and_peer_ranges=26 groups=5\n";
}
