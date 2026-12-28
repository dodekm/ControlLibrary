#include <control_library/frequency_robustness.hpp>
#include <control_library/robust_output_feedback.hpp>
#include <control_library/robust_state_feedback.hpp>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace control_library;
namespace {
using Clock = std::chrono::steady_clock;
Matrix scalar(double x) { return Matrix::Constant(1,1,x); }
HInfinityOutputFeedbackPlant plant() {
    HInfinityOutputFeedbackPlant p;
    p.A=scalar(1); p.B_control=scalar(1);
    p.B_disturbance=Matrix::Zero(1,2); p.B_disturbance(0,0)=1;
    p.C_performance=Matrix::Zero(2,1); p.C_performance(0,0)=1;
    p.C_measurement=scalar(1); p.D_control=Matrix::Zero(2,1); p.D_control(1,0)=.2;
    p.D_disturbance=Matrix::Zero(2,2); p.D_measurement=Matrix::Zero(1,2); p.D_measurement(0,1)=.2;
    return p;
}
template<class F> void measure(const char* label, F f) {
    constexpr int repetitions=20;
    f(); f();
    std::vector<double> ms;
    for(int i=0;i<repetitions;++i) {
        const auto start=Clock::now(); f();
        ms.push_back(std::chrono::duration<double,std::milli>(Clock::now()-start).count());
    }
    std::sort(ms.begin(),ms.end());
    // Nearest-rank percentiles, including all validation in each timed call.
    std::cout << label << ", n=" << repetitions << ", p50_ms=" << ms[9]
              << ", p95_ms=" << ms[18] << ", max_ms=" << ms.back() << '\n';
}
void output_feedback() {
    const auto r=design_continuous_h_infinity_output_feedback(plant(),2.0);
    if (!r.complete()) throw std::runtime_error("Output-feedback design failed");
    Eigen::EigenSolver<Matrix> eig(r.closed_loop.A,false);
    if(eig.info()!=Eigen::Success || eig.eigenvalues().real().maxCoeff()>=0)
        throw std::runtime_error("Output-feedback pole check failed");
}
void output_search() {
    HInfinityOutputFeedbackOptions options;
    options.max_search_iterations=3;
    const auto r=search_continuous_h_infinity_output_feedback(plant(),2.0,options);
    if (!r.certified || r.performance_bound>2.0 || r.search_iterations!=3)
        throw std::runtime_error("Output gain search did not return a certified candidate");
    Eigen::EigenSolver<Matrix> eig(r.closed_loop.A,false);
    if (eig.info()!=Eigen::Success || eig.eigenvalues().real().maxCoeff()>=0)
        throw std::runtime_error("Output gain search pole check failed");
}
void certificates() {
    const ContinuousStateSpace ct{scalar(-1),scalar(1),scalar(2),scalar(0)};
    const DiscreteStateSpace dt{scalar(.6),scalar(1),scalar(.2),scalar(0),.1};
    const auto c=certify_loop_robustness(ct,scalar(1),1.5);
    const auto d=certify_loop_robustness(dt,scalar(.3),1.3);
    if (!c.complete() || !d.complete() || c.perturbation_radius>2.0/3.0 ||
        c.perturbation_radius<.66 || d.perturbation_radius<.76 ||
        certify_loop_robustness(ct,scalar(1),.9).complete())
        throw std::runtime_error("All-frequency certificate analytical check failed");
}
void mimo_frequencies() {
    Vector grid=Vector::LinSpaced(101,0,3.0);
    ContinuousStateSpace loop{Matrix::Zero(2,2),Matrix::Identity(2,2),
                              Matrix::Zero(2,2),Matrix::Zero(2,2)};
    loop.A.diagonal() << -1,-2;
    loop.C.diagonal() << 1,2;
    const auto r=analyze_frequency_robustness(loop,grid);
    if (!r.gain_crossovers.empty() || !r.phase_crossovers.empty())
        throw std::runtime_error("MIMO crossover list must be empty");
    for (const auto& p:r.points) {
        const double w2=p.angular_frequency*p.angular_frequency;
        const double expected=std::max(std::sqrt((1+w2)/(4+w2)),
                                       std::sqrt((4+w2)/(16+w2)));
        if (p.singular || std::abs(p.sensitivity_max-expected)>1e-10)
            throw std::runtime_error("MIMO sensitivity check failed");
    }
}
void mixed_feedback() {
    MixedH2HInfinityVertex v;
    v.A=scalar(-1); v.B_control=scalar(1);
    v.h2.B_disturbance=scalar(1);
    v.h2.C_performance=Matrix::Zero(2,1); v.h2.C_performance(0,0)=1;
    v.h2.D_control=Matrix::Zero(2,1); v.h2.D_control(1,0)=.2;
    v.h_infinity.B_disturbance=scalar(1);
    v.h_infinity.C_performance=v.h2.C_performance;
    v.h_infinity.D_control=v.h2.D_control;
    v.h_infinity.D_disturbance=Matrix::Zero(2,1);
    const FeedbackCertificateSeed seed{scalar(0),scalar(1)};
    const auto r=design_continuous_mixed_h2_h_infinity_state_feedback({v},2.0,seed);
    if (!r.complete()) throw std::runtime_error("Mixed state feedback design failed");
    const double a=-1-r.gain(0,0);
    if (!(a<0)) throw std::runtime_error("Mixed feedback pole check failed");
    const double actual_h2=std::sqrt((1+.04*r.gain(0,0)*r.gain(0,0))/(-2*a));
    const double actual_hinf=std::sqrt(1+.04*r.gain(0,0)*r.gain(0,0))/(-a);
    if (actual_h2>r.h2_bound+1e-6 || actual_hinf>=2.0)
        throw std::runtime_error("Mixed feedback analytic norm check failed");
}
void frequencies() {
    Vector grid=Vector::LinSpaced(101,0,3.0);
    ContinuousStateSpace ct{scalar(-1),scalar(1),scalar(1),scalar(0)};
    DiscreteStateSpace dt{scalar(.5),scalar(1),scalar(1),scalar(0),1.0};
    const auto c=analyze_frequency_robustness(ct,grid);
    const auto d=analyze_frequency_robustness(dt,grid);
    if (std::abs(c.points.front().sensitivity_max-.5)>1e-10 ||
        std::abs(d.points.front().sensitivity_max-1.0/3)>1e-10)
        throw std::runtime_error("DC sensitivity check failed");
    for (const auto& p : d.points) {
        const double cosine=std::cos(p.angular_frequency);
        const double expected=std::sqrt((1.25-cosine)/(1.25+cosine));
        if (p.singular || std::abs(p.sensitivity_max-expected)>1e-10)
            throw std::runtime_error("Discrete frequency sensitivity check failed");
    }
    for (const auto& p : c.points) {
        const double w=p.angular_frequency;
        const double expected=std::sqrt((1+w*w)/(4+w*w));
        if (p.singular || std::abs(p.sensitivity_max-expected)>1e-10)
            throw std::runtime_error("Continuous frequency sensitivity check failed");
    }
}
}
int main() {
    try {
        std::cout << std::setprecision(9) << "20 repetitions after two warmups; validation is included in timings\n";
        measure("continuous output feedback and pole check",output_feedback);
        measure("three-step output gain search and pole check",output_search);
        measure("mixed H2/H-infinity state feedback and analytic checks",mixed_feedback);
        measure("CT and DT all-frequency certificates and checks",certificates);
        measure("101-point continuous 2x2 grid and analytic checks",mimo_frequencies);
        measure("101-point CT and DT frequency grids and analytical checks",frequencies);
        return 0;
    } catch (const std::exception& e) { std::cerr << "Robust workflow benchmark failed: " << e.what() << '\n'; return 1; }
}



