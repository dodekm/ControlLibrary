#include <control_library/feedback_linearization.hpp>

int main() {
    using namespace control_library;
    // Normalized scalar laboratory thermal model, purely numerical.
    InputAffineSisoModel model;
    model.state_dimension=1;
    model.drift=[](const Vector& x){return Vector::Constant(1,-x(0)*x(0));};
    model.input_field=[](const Vector& x){return Vector::Constant(1,x(0));};
    model.output=[](const Vector& x){return x(0);};
    model.output_gradient=[](const Vector&){return Vector::Ones(1);};
    FeedbackLinearizationReference reference;
    reference.output=1.;
    const auto result=feedback_linearization_track(model,Vector::Constant(1,2.),reference);
    return result.complete()&&result.input==1.5&&result.drift_lie==-4.&&
           result.decoupling_gain==2.&&result.residual_exact_zero?0:1;
}