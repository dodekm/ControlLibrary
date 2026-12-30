#include <control_library/smith_delay_predictor.hpp>
#include "quadratic_cost_accumulator.hpp"
#include <cfenv>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace control_library {
namespace {
using I=Eigen::Index;
using Sum=detail::QuadraticCostAccumulator;

bool supported_environment() {
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0) || defined(_M_FP_FAST)
    return false;
#else
    if(!std::numeric_limits<double>::is_iec559||std::numeric_limits<double>::digits!=53||
       sizeof(double)!=8||std::fegetround()!=FE_TONEAREST)return false;
    std::fexcept_t flags{};
    if(std::fegetexceptflag(&flags,FE_ALL_EXCEPT)!=0)return false;
    volatile double m=std::numeric_limits<double>::denorm_min(),one=1.;
    volatile double normal=std::numeric_limits<double>::min(),half=.5;
    volatile double half_plus=0x1.0000000000001p-1,half_ulp=0x1p-53,three_quarter_ulp=0x1.8p-53;
    // Materialize each volatile result before restoration of standard flags.
    volatile double input_probe=m*one;
    volatile double exact_probe=normal*half;
    volatile double inexact_probe=normal*half_plus;
    volatile double tie_probe=one+half_ulp;
    volatile double above_probe=one+three_quarter_ulp;
    const double input=input_probe,exact=exact_probe,inexact=inexact_probe,tie=tie_probe,above=above_probe;
    const double expected_min=std::numeric_limits<double>::denorm_min(),expected_half=0x1p-1023;
    const double expected_tie=1.,expected_above=0x1.0000000000001p0;
    const bool pass=std::memcmp(&input,&expected_min,sizeof(double))==0&&
        std::memcmp(&exact,&expected_half,sizeof(double))==0&&std::memcmp(&inexact,&expected_half,sizeof(double))==0&&
        std::memcmp(&tie,&expected_tie,sizeof(double))==0&&std::memcmp(&above,&expected_above,sizeof(double))==0;
    const bool restored=std::fesetexceptflag(&flags,FE_ALL_EXCEPT)==0;
    return pass&&restored&&std::fegetround()==FE_TONEAREST;
#endif
}
void require_environment() {
    if(!supported_environment())throw std::runtime_error("Unsupported detected Smith predictor floating environment");
}
void product(Sum& sum,double a,double b) {
    if(a!=0.&&b!=0.)sum.add(Sum::split(a),Sum::split(b),1.,false);
}
void scalar(Sum& sum,double value) {product(sum,value,1.);}
double finite_round(Sum& sum,const char* why) {
    const double value=sum.finish();
    if(!std::isfinite(value))throw std::overflow_error(why);
    return value;
}
void validate_history(const Vector* history,std::size_t delay) {
    if(history&&(static_cast<std::size_t>(history->size())!=delay||!history->allFinite()))
        throw std::invalid_argument("Smith history must contain exactly d finite nominal outputs, oldest first");
}
} // namespace

SmithDelayPredictor::SmithDelayPredictor(const DiscreteStateSpace& nominal,const Vector& initial_state,
    const Vector& history,const SmithDelayPredictorOptions& options) {
    initialize(nominal,initial_state,&history,options);
}
SmithDelayPredictor::SmithDelayPredictor(const DiscreteStateSpace& nominal,const Vector& initial_state,
    const SmithDelayPredictorOptions& options,ConstantHistoryTag) {
    initialize(nominal,initial_state,nullptr,options);
}
SmithDelayPredictor SmithDelayPredictor::constant_prehistory(const DiscreteStateSpace& nominal,
    const Vector& initial_state,const SmithDelayPredictorOptions& options) {
    return SmithDelayPredictor(nominal,initial_state,options,ConstantHistoryTag{});
}
void SmithDelayPredictor::initialize(const DiscreteStateSpace& nominal,const Vector& initial_state,
    const Vector* history,const SmithDelayPredictorOptions& options) {
    require_environment();
    const I n=nominal.A.rows();
    if(n<=0||nominal.A.cols()!=n||nominal.B.rows()!=n||nominal.B.cols()!=1||
       nominal.C.rows()!=1||nominal.C.cols()!=n||nominal.D.rows()!=1||nominal.D.cols()!=1||
       initial_state.size()!=n||!std::isfinite(nominal.sample_time)||!(nominal.sample_time>0.)||nominal.D(0,0)!=0.)
        throw std::invalid_argument("Smith predictor requires a strictly proper discrete finite SISO model and matching state");
    const auto dim=static_cast<std::size_t>(n);
    if(dim>options.maximum_state_dimension||dim>options.maximum_state_matrix_entries/dim||
       options.delay_samples>options.maximum_delay_samples||
       options.delay_samples>static_cast<std::size_t>(std::numeric_limits<I>::max())||
       options.delay_samples>std::numeric_limits<std::size_t>::max()/sizeof(double))
        throw std::length_error("Smith predictor model or delay exceeds configured size cap");
    if(!nominal.A.allFinite()||!nominal.B.allFinite()||!nominal.C.allFinite()||
       !nominal.D.allFinite()||!initial_state.allFinite())
        throw std::invalid_argument("Smith predictor model and initial state must be finite");
    validate_history(history,options.delay_samples);
    // Copy only after cap/shape checks. Strictly proper D=0 is not retained.
    A_=nominal.A;B_=nominal.B.col(0);C_=nominal.C.row(0).transpose();
    delay_=options.delay_samples;sample_time_=nominal.sample_time;
    current_output_=output_of(initial_state);
    state_=initial_state;workspace_.setZero(n); // Fully initialized even if copied before first advance.
    history_.resize(static_cast<I>(delay_));
    if(history)history_=*history;else history_.setConstant(current_output_);
}
void SmithDelayPredictor::require_ready() const {
    const I n=A_.rows();
    if(n<=0||A_.cols()!=n||B_.size()!=n||C_.size()!=n||state_.size()!=n||workspace_.size()!=n||
       static_cast<std::size_t>(history_.size())!=delay_||(delay_?cursor_>=delay_:cursor_!=0))
        throw std::logic_error("Smith predictor is not initialized (possibly moved-from)");
}
double SmithDelayPredictor::output_of(const Vector& state) const {
    Sum sum;
    for(I i=0;i<state.size();++i)product(sum,C_(i),state(i));
    return finite_round(sum,"Smith nominal output is not representable");
}
SmithDelayFeedback SmithDelayPredictor::feedback(double measured_output) const {
    require_environment();require_ready();
    if(!std::isfinite(measured_output))throw std::invalid_argument("Smith measured output must be finite");
    SmithDelayFeedback r;r.sample_index=sample_index_;r.measurement=measured_output;
    r.nominal_current=current_output_;
    r.nominal_delayed=delay_?history_(static_cast<I>(cursor_)):current_output_;
    Sum discrepancy;
    scalar(discrepancy,measured_output);scalar(discrepancy,-r.nominal_delayed);
    if(delay_==0)r.feedback_measurement=measured_output; // Identity, including signed zero.
    else {
        Sum corrected=discrepancy;scalar(corrected,r.nominal_current);
        r.feedback_measurement=finite_round(corrected,"Smith corrected feedback is not representable");
    }
    // Diagnostic may overflow without invalidating the finite corrected signal.
    r.model_discrepancy=discrepancy.finish();
    return r;
}
void SmithDelayPredictor::advance(double applied_input) {
    require_environment();require_ready();
    if(!std::isfinite(applied_input))throw std::invalid_argument("Smith applied input must be finite");
    if(sample_index_==std::numeric_limits<std::size_t>::max())throw std::overflow_error("Smith sample index overflow");
    for(I i=0;i<state_.size();++i) {
        Sum sum;
        for(I j=0;j<state_.size();++j)product(sum,A_(i,j),state_(j));
        product(sum,B_(i),applied_input);
        workspace_(i)=finite_round(sum,"Smith next nominal state is not representable");
    }
    const double next_output=output_of(workspace_);
    // No observable state, history, cursor or index changes before all
    // candidate state rows and its nominal output have been verified finite.
    state_.swap(workspace_);
    if(delay_) {
        history_(static_cast<I>(cursor_))=current_output_;
        ++cursor_;if(cursor_==delay_)cursor_=0;
    }
    current_output_=next_output;++sample_index_;
}
void SmithDelayPredictor::reset(const Vector& initial_state,const Vector& history) {
    reset_impl(initial_state,&history);
}
void SmithDelayPredictor::reset_constant_prehistory(const Vector& initial_state) {
    reset_impl(initial_state,nullptr);
}
void SmithDelayPredictor::reset_impl(const Vector& initial_state,const Vector* history) {
    require_environment();require_ready();
    if(initial_state.size()!=state_.size()||!initial_state.allFinite())
        throw std::invalid_argument("Smith reset state size or values invalid");
    validate_history(history,delay_);
    const double output=output_of(initial_state);
    // Allocate copies before committing, including aliases to current state.
    Vector next_state=initial_state;
    Vector next_history(static_cast<I>(delay_));
    if(history)next_history=*history;else next_history.setConstant(output);
    state_.swap(next_state);history_.swap(next_history);
    current_output_=output;sample_index_=0;cursor_=0;
}

} // namespace control_library
