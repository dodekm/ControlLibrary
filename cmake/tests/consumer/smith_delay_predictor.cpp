#include <control_library/smith_delay_predictor.hpp>
int main(){
    using namespace control_library;
    DiscreteStateSpace p;p.A=Matrix::Constant(1,1,.5);p.B=Matrix::Constant(1,1,.5);
    p.C=Matrix::Ones(1,1);p.D=Matrix::Zero(1,1);p.sample_time=.125;
    SmithDelayPredictorOptions o;o.delay_samples=2;
    auto s=SmithDelayPredictor::constant_prehistory(p,Vector::Zero(1),o);
    s.advance(1.);const auto a=s.feedback(0.);
    s.advance(1.);const auto b=s.feedback(0.);
    s.advance(1.);const auto c=s.feedback(.5);
    return a.feedback_measurement==.5&&b.feedback_measurement==.75&&c.feedback_measurement==.875&&
        c.nominal_delayed==.5&&c.sample_index==3&&s.nominal_state()(0)==.875?0:1;
}
