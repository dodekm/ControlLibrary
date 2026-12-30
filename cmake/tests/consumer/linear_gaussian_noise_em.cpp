#include <control_library/control_library.hpp>
#include <cmath>
#include <limits>

int main(){
    using namespace control_library;
    const DiscreteStateSpace model{Matrix::Constant(1,1,.5),Matrix(1,0),
                                   Matrix::Ones(1,1),Matrix(1,0),1.};
    const Matrix unit=Matrix::Ones(1,1);const Vector prior=Vector::Zero(1);
    LinearGaussianNoiseEmOptions options;
    options.process_variance_floor=Vector::Constant(1,.01);
    options.measurement_variance_floor=Vector::Constant(1,.01);
    options.maximum_iterations=1;options.maximum_e_steps=2;
    options.relative_parameter_tolerance=1e-12;options.relative_likelihood_tolerance=1e-12;
    Matrix y(1,2);y<<1.,2.;
    const auto fit=fit_linear_gaussian_noise_em(model,Matrix(),y,{},prior,unit,unit,unit,options);
    if(!fit.verified_estimate||fit.status!=NumericalStatus::max_iterations||
       fit.accepted_iterations!=1||fit.attempted_e_steps!=2||fit.predictions!=2||fit.corrections!=4||
       fit.likelihood_factorizations!=4||fit.smoother_calls!=2||fit.likelihood_history.size()!=2||
       fit.process_covariance.rows()!=1||fit.measurement_covariance.rows()!=1||
       !std::isfinite(fit.log_likelihood)||fit.likelihood_history.back()!=fit.log_likelihood||
       fit.likelihood_history[1]<fit.likelihood_history[0])return 1;
    if(std::abs(fit.process_covariance(0,0)-349./289.)>1e-12||
       std::abs(fit.measurement_covariance(0,0)-15./17.)>1e-12||
       std::abs(fit.log_likelihood-(-3.497048726967823))>1e-12)return 2;
    // Same public API under a whole missing node and 0-by-N unforced input.
    // The independent joint Gaussian reference uses two process intervals and
    // two observed corrections; the missing payload must never be scored.
    y.resize(1,3);y<<1.,std::numeric_limits<double>::quiet_NaN(),2.;
    const auto masked=fit_linear_gaussian_noise_em(model,Matrix(0,3),y,{true,false,true},prior,unit,unit,unit,options);
    if(!masked.verified_estimate||masked.accepted_iterations!=1||masked.attempted_e_steps!=2||
       masked.observed_count!=2||masked.predictions!=4||masked.corrections!=4||
       masked.process_covariance.rows()!=1||masked.measurement_covariance.rows()!=1||!std::isfinite(masked.log_likelihood))return 3;
    return std::abs(masked.process_covariance(0,0)-6119./5329.)<=1e-12&&
           std::abs(masked.measurement_covariance(0,0)-5031./5329.)<=1e-12&&
           std::abs(masked.log_likelihood-(-3.593888650628017))<=1e-12?0:4;
}
