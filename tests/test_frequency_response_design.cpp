#include <control_library/frequency_response_design.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

using namespace control_library;

namespace {

constexpr double pi = 3.14159265358979323846;

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Scalar>
void near(Scalar actual, Scalar expected, double tolerance, const char* message) {
    check(std::abs(actual - expected) <= tolerance, message);
}

template <typename Function> void rejects(Function call, const char* message) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(message);
}

void test_known_gain_and_delay() {
    constexpr Eigen::Index tone = 5, delay = 3;
    constexpr double sample_time = 0.02, gain = 1.7;
    for (const Eigen::Index length : {32, 33}) {
        Vector x(4 * length), y(x.size());
        const double sampled_frequency = 2 * pi * tone / length;
        for (Eigen::Index k = 0; k < x.size(); ++k) {
            x(k) = 2 + std::cos(sampled_frequency * k);
            y(k) = -3 + gain * std::cos(sampled_frequency * (k - delay));
        }
        WelchFrequencyResponseOptions options;
        options.segment_length = length;
        const auto estimate = estimate_frequency_response(x, y, sample_time, options);
        check(estimate.angular_frequencies.size() == length / 2 + 1,
              "Welch produces a one-sided frequency grid");
        near(estimate.angular_frequencies(tone), sampled_frequency / sample_time, 1e-13,
             "Frequency is in rad/s at the tone");
        near(estimate.angular_frequencies(estimate.angular_frequencies.size() - 1),
             2 * pi * (length / 2) / (length * sample_time), 1e-13, "Last one-sided bin");
        check(estimate.segments == 1 + (x.size() - length) / (length - length / 2),
              "Welch counts overlapping complete segments");
        check(estimate.excited[tone] && !estimate.excited[1], "Welch detects excited tone bins");
        near(estimate.response(tone), std::polar(gain, -sampled_frequency * delay), 2e-14,
             "Welch H1 recovers gain and delay phase");
        near(estimate.coherence(tone), 1.0, 1e-14, "Identical filtered tone has unit coherence");
    }
}

void test_coherence_and_missing_excitation() {
    Vector x(16), y(16);
    x << 1, 0, -1, 0, 1, 0, -1, 0, 1, 0, -1, 0, 1, 0, -1, 0;
    y = x;
    y.tail(8) *= -0.5;
    WelchFrequencyResponseOptions options;
    options.segment_length = 8;
    options.overlap = 0;
    options.window = WelchWindow::rectangular;
    const auto averaged = estimate_frequency_response(x, y, 0.1, options);
    near(averaged.response(2), Complex(0.25, 0), 1e-15, "H1 cross spectra average before division");
    near(averaged.coherence(2), 0.1, 1e-15, "Coherence follows the averaged cross spectrum");
    check(!averaged.excited[1] && std::isnan(averaged.response(1).real()) &&
              std::isnan(averaged.coherence(1)),
          "Unexcited non-tone bin");

    const auto zero_input = estimate_frequency_response(Vector::Zero(16), y, 0.1, options);
    for (Eigen::Index k = 0; k < zero_input.response.size(); ++k) {
        check(!zero_input.excited[k] && std::isnan(zero_input.response(k).real()) &&
                  std::isnan(zero_input.coherence(k)),
              "Zero input has no excited bins");
    }
    const auto zero_output = estimate_frequency_response(x, Vector::Zero(16), 0.1, options);
    check(zero_output.excited[2] && zero_output.response(2) == Complex(0, 0) &&
              std::isnan(zero_output.coherence(2)),
          "Zero output has undefined coherence");

    const auto scaled = estimate_frequency_response(1e-200 * x, 1e-199 * x, 0.1, options);
    near(scaled.response(2), Complex(10, 0), 1e-14, "Scaling avoids spectral underflow");
    near(scaled.coherence(2), 1.0, 1e-14, "Coherence is invariant under scaling");

    options.subtract_segment_mean = false;
    const auto dc =
        estimate_frequency_response(Vector::Ones(16), 2 * Vector::Ones(16), 0.1, options);
    near(dc.response(0), Complex(2, 0), 1e-15, "Mean subtraction can be disabled for DC");
    options.overlap = options.segment_length;
    rejects([&] { estimate_frequency_response(x, y, 0.1, options); }, "Reject invalid overlap");
    rejects([&] { estimate_frequency_response(x, y.head(8), 0.1); }, "Reject unpaired records");
    rejects([&] { estimate_frequency_response(x, y, -0.1); }, "Reject invalid sample period");
}

void test_welch_offsets_and_complete_segments() {
    WelchFrequencyResponseOptions options;
    options.segment_length = 8;
    options.overlap = 0;
    options.window = WelchWindow::rectangular;
    Vector pulse(8);
    pulse << 1, 0, 0, 0, 1, 0, 0, 0;
    const Vector biased = (pulse.array() + 1e12).matrix();
    const auto shifted = estimate_frequency_response(biased, pulse, 0.1, options);
    near(shifted.response(2), Complex(1, 0), 1e-14, "Detrending preserves small changes");
    check(!shifted.excited[0], "Detrended rectangular windows contain no DC");

    Vector x(17), y(17);
    x.head(8).setConstant(1e240);
    x.segment(8, 8) = pulse;
    x(16) = 1e280;
    y = 2 * x;
    const auto mixed = estimate_frequency_response(x, y, 0.1, options);
    check(mixed.segments == 2, "Incomplete segment is discarded");
    near(mixed.response(2), Complex(2, 0), 1e-14, "Large constant segment carries no power");
    near(mixed.coherence(2), 1.0, 1e-14, "Coherence excludes constant offsets");
    options.subtract_segment_mean = false;
    const auto tail = estimate_frequency_response(x.tail(9), y.tail(9), 0.1, options);
    near(tail.response(2), Complex(2, 0), 1e-14, "Discarded suffix cannot affect scaling");

    options.subtract_segment_mean = true;
    const double largest = std::numeric_limits<double>::max();
    Vector extremes(8);
    extremes << largest, -largest, -largest, largest, largest, -largest, -largest, largest;
    const auto wide = estimate_frequency_response(extremes, -extremes, 0.1, options);
    near(wide.response(2), Complex(-1, 0), 1e-14, "Opposite extreme samples cannot overflow");

    options.segment_length = 7;
    options.window = WelchWindow::hann;
    Vector constants(14);
    constants.head(7).setConstant(3);
    constants.tail(7).setConstant(10);
    const auto flat = estimate_frequency_response(constants, constants, 0.1, options);
    for (bool excited : flat.excited) {
        check(!excited, "Constant segments cannot produce excitation after detrending");
    }
}

void test_large_prime_factor_welch() {
    constexpr Eigen::Index delay = 3, low_bin = 17;
    constexpr double gain = -0.75;
    for (const Eigen::Index length : {257, 514}) {
        const Eigen::Index high_bin = length / 2 - 1;
        Vector base(length);
        for (Eigen::Index k = 0; k < length; ++k) {
            base(k) = 0.6 + std::cos(2.0 * pi * low_bin * k / length) +
                      0.37 * std::sin(2.0 * pi * high_bin * k / length);
            if (length % 2 == 0) {
                base(k) += k % 2 == 0 ? 0.23 : -0.23;
            }
        }
        Vector x(3 * length + 4), y(x.size());
        for (Eigen::Index k = 0; k < x.size(); ++k) {
            x(k) = base(k % length);
            y(k) = gain * base((k + length - delay) % length);
        }
        WelchFrequencyResponseOptions options;
        options.segment_length = length;
        options.overlap = length / 3;
        options.window = WelchWindow::rectangular;
        options.subtract_segment_mean = false;
        const auto result = estimate_frequency_response(x, y, 0.1, options);
        check(result.segments == 1 + (x.size() - length) / (length - options.overlap),
              "Large-radix Welch uses only complete segments");
        for (const Eigen::Index k : {Eigen::Index{0}, low_bin, high_bin}) {
            check(result.excited[k], "Large-radix Welch retains the excited modes");
            near(result.response(k), gain * std::polar(1.0, -2.0 * pi * k * delay / length),
                 1e-12, "Large-radix Welch preserves delayed phase and DC");
            near(result.coherence(k), 1.0, 1e-13, "Delayed multitone has unit coherence");
        }
        check(!result.excited[3] && std::isnan(result.response(3).real()),
              "Large-radix transform does not add excitation outside the modes");
        if (length % 2 == 0) {
            check(result.excited.back() && result.response(result.response.size() - 1).imag() == 0.0,
                  "Large-radix Nyquist is real");
            near(result.response(result.response.size() - 1), Complex(-gain, 0.0),
                 1e-13, "Alternating mode gives the exact Nyquist sign");
        }
    }
}

void test_large_radix_weak_output_preserves_native_answer() {
    constexpr Eigen::Index length = 257, tone = 13;
    Vector x(length), y(length);
    for (Eigen::Index k = 0; k < length; ++k) {
        const double signal = std::cos(2.0 * pi * tone * k / length);
        x(k) = signal;
        y(k) = 1.0 + std::ldexp(signal, -48);
    }
    WelchFrequencyResponseOptions options;
    options.segment_length = length;
    options.window = WelchWindow::rectangular;
    options.subtract_segment_mean = false;
    const auto guarded = estimate_frequency_response(x, y, 0.1, options);
    options.relative_input_power_floor = 0.0;
    const auto native = estimate_frequency_response(x, y, 0.1, options);
    check(guarded.excited[tone] && native.excited[tone] &&
              guarded.response(tone) == native.response(tone),
          "Weak output at an excited bin uses the native transform");
    check(guarded.coherence(tone) == native.coherence(tone) ||
              (std::isnan(guarded.coherence(tone)) && std::isnan(native.coherence(tone))),
          "Weak output retains native coherence semantics");
}

void test_large_radix_excitation_threshold() {
    constexpr Eigen::Index length = 257, strong_bin = 7, weak_bin = 19;
    Vector input(length);
    for (Eigen::Index k = 0; k < length; ++k) {
        input(k) = std::cos(2.0 * pi * strong_bin * k / length) +
                   0.125 * std::cos(2.0 * pi * weak_bin * k / length);
    }
    WelchFrequencyResponseOptions options;
    options.segment_length = length;
    options.window = WelchWindow::rectangular;
    options.relative_input_power_floor = (1.0 - 1e-8) / 64.0;
    const auto lower = estimate_frequency_response(input, 2.0 * input, 0.125, options);
    options.relative_input_power_floor = (1.0 + 1e-8) / 64.0;
    const auto upper = estimate_frequency_response(input, 2.0 * input, 0.125, options);
    check(lower.excited[weak_bin] && upper.excited[strong_bin] &&
              !upper.excited[weak_bin] && std::isnan(upper.coherence(weak_bin)),
          "Weak-mode excitation follows both sides of the relative power threshold");
    near(lower.response(weak_bin), Complex(2.0, 0.0), 1e-13,
         "The weak excited bin retains the known gain");
}

void test_lead_compensation() {
    constexpr double w = 12.5;
    const Complex plant = std::polar(0.4, -155 * pi / 180);
    const double margin = 55 * pi / 180;
    const auto lead = design_lead_compensator(plant, w, margin);
    check(lead.gain > 0 && lead.zero_time_constant > lead.pole_time_constant,
          "Lead has positive gain and the expected pole-zero order");
    near(lead.zero_time_constant * lead.pole_time_constant, 1 / (w * w), 2e-16,
         "Lead peak occurs at the crossover");
    near(plant * lead.response(w), std::polar(1.0, margin - pi), 2e-15,
         "Lead achieves target loop phase and magnitude");
    near(frequency_response(lead.state_space(), w)(0, 0), lead.response(w), 1e-14,
         "Lead state-space realization agrees with the transfer function");
    near(lead.response(0), Complex(lead.gain, 0), 1e-15, "Lead gain is the DC gain");

    const auto static_gain = design_lead_compensator(plant, w, pi + std::arg(plant));
    near(static_gain.response(w), Complex(2.5, 0), 2e-15, "Existing margin only needs gain");
    const Complex wrapped = std::polar(1.0, 170 * pi / 180);
    rejects([&] { design_lead_compensator(wrapped, w, margin); },
            "Requires explicit phase winding");
    const auto unwrapped = design_lead_compensator(wrapped, w, margin, -1);
    near(wrapped * unwrapped.response(w), std::polar(1.0, margin - pi), 2e-15,
         "Explicit phase winding selects the local design branch");
    rejects([&] { design_lead_compensator(plant, w, 120 * pi / 180); },
            "Reject phase lead larger than one stage");
    rejects([&] { design_lead_compensator({}, w, margin); }, "Reject zero plant response");
    rejects([&] { design_lead_compensator(plant, 0, margin); }, "Reject zero crossover");
}

void test_lead_response_at_extreme_scales() {
    // The frequency product can underflow while the quadrature response fits.
    const LeadCompensator low{0x1p996, 0x1p-995, 0x1p-996};
    check(low.response(0x1p-332) == Complex(0x1p996, 0x1p-332) &&
              low.response(-0x1p-332) == Complex(0x1p996, -0x1p-332),
          "Lead preserves quadrature after frequency product underflow");

    const LeadCompensator high{1.0, 0x1p960, 0x1p640};
    check(high.response(0x1p640) == Complex(0x1p320, 0x1p-960) &&
              high.response(-0x1p640) == Complex(0x1p320, -0x1p-960),
          "Lead preserves quadrature after frequency product overflow");

    // Both the time-constant ratio and the unweighted real correction are
    // outside double's range. The gain-weighted response remains representable.
    const LeadCompensator wide{0x1p-1022, 0x1p970, 0x1p-1074};
    check(wide.response(0x1p51) == Complex(0x1.4p-1022, 0.5),
          "Lead retains the real correction for subnormal frequency products");
    check(wide.response(0x1p474) == Complex(0x1p-178, 0x1p422),
          "Lead weights the low-frequency correction before squaring can underflow");

    const LeadCompensator close{1.5, std::nextafter(1.0, 2.0), 1.0};
    check(close.response(1.0).imag() == 0x1.8p-53,
          "Lead preserves the phase contribution of adjacent time constants");
}

void test_close_lead_state_space_realization() {
    const auto relative = [](double actual,double expected) {
        return std::isfinite(actual) && std::abs(actual/expected-1.)<5e-15;
    };
    const auto close = [&](const LeadCompensator& lead,double difference) {
        const auto model=lead.state_space();
        const double w=-model.A(0,0);
        // From the represented scalar realization, independent of the
        // frequency_response implementation: B/(-A)=1, and w/(-A)=1.
        const double quadrature=-(model.C(0,0)*(model.B(0,0)/w))*.5;
        check(relative(-model.C(0,0),difference) &&
                  relative(quadrature,difference*.5) &&
                  relative(lead.response(w).imag(),difference*.5) &&
                  relative(lead.response(-w).imag(),-difference*.5),
              "Adjacent pole-zero realization retains the physical dynamic and phase contribution");
        check(relative(model.D(0,0)+model.C(0,0)*(model.B(0,0)/w),lead.gain),
              "Close lead realization remains consistent with DC gain to rounding resolution");
    };
    const LeadCompensator standard{1.5,std::nextafter(1.,2.),1.};
    close(standard,0x1.8p-52);
    close({0x1.8p500,std::nextafter(0x1p-500,1.),0x1p-500},0x1.8p448);
    close({0x1.8p-1000,std::nextafter(1.,2.),1.},0x1.8p-1052);
    const double pole=std::nextafter(2.,1.);
    close({1.,2.,pole},(2.-pole)/pole);
    const auto ss=standard.state_space();
    check(relative(frequency_response(ss,1.)(0,0).imag(),0x1.8p-53),
          "State-space evaluator retains the actual small quadrature component");

    const double tiny=std::numeric_limits<double>::denorm_min();
    const LeadCompensator half{0x1p-1023,std::nextafter(1.,2.),1.};
    check(half.state_space().C(0,0)==0.&&half.response(1.).imag()==0.,
          "A true half-denormal dynamic difference rounds to even zero");
    const LeadCompensator above{std::nextafter(0x1p-1023,1.),std::nextafter(1.,2.),1.};
    check(above.state_space().C(0,0)==-tiny,
          "The adjacent representable dynamic difference above the half-denormal boundary survives");
    auto ordinary=LeadCompensator{2.,4.,1.}.state_space();
    check(ordinary.A(0,0)==-1.&&ordinary.B(0,0)==1.&&ordinary.C(0,0)==-6.&&ordinary.D(0,0)==8.,
          "Ordinary lead realization coefficients unchanged");
    ordinary=LeadCompensator{1.25,1.5,1.}.state_space();
    check(ordinary.C(0,0)==-.625&&ordinary.D(0,0)==1.875,
          "Moderate lead already accurate dynamic coefficient unchanged");
    ordinary=LeadCompensator{1.5,1.,1.}.state_space();
    check(ordinary.C(0,0)==0.&&ordinary.D(0,0)==1.5,"Pure gain keeps no dynamic contribution");
    bool rejected=false;
    try{(void)LeadCompensator{std::numeric_limits<double>::max(),2.,1.}.state_space();}
    catch(const std::overflow_error&){rejected=true;}
    check(rejected,"A truly unrepresentable high-frequency gain remains rejected");
    rejected=false;
    try{(void)LeadCompensator{1.,tiny,tiny}.state_space();}
    catch(const std::overflow_error&){rejected=true;}
    check(rejected,"A truly unrepresentable physical pole remains rejected");
}

void test_welch_flat_output_and_invariant_scale() {
    // Prime, overlapping records exercise the same input FFT dispatch with
    // both a zero output and a constant removed by detrending.
    constexpr Eigen::Index length=257;
    Vector input(3*length+5);
    for(Eigen::Index i=0;i<input.size();++i)
        input(i)=std::sin(0.14*i*i)+0.13*std::cos(0.19*i);
    WelchFrequencyResponseOptions options;
    options.segment_length=length;
    options.overlap=length/2;
    options.relative_input_power_floor=1e-10;
    options.subtract_segment_mean=true;
    const auto zero=estimate_frequency_response(input,Vector::Zero(input.size()),0.2,options);
    const auto flat=estimate_frequency_response(input,Vector::Constant(input.size(),1e200),0.2,options);
    check(zero.excited==flat.excited && zero.angular_frequencies==flat.angular_frequencies &&
          zero.segments==flat.segments,"Flat and zero outputs preserve input excitation and grid");
    bool any=false;
    for(Eigen::Index k=0;k<zero.response.size();++k) {
        if(zero.excited[k]) {
            any=true;
            check(zero.response(k)==Complex(0.0,0.0) && flat.response(k)==Complex(0.0,0.0) &&
                  !std::signbit(zero.response(k).real()) && !std::signbit(zero.response(k).imag()) &&
                  !std::signbit(flat.response(k).real()) && !std::signbit(flat.response(k).imag()) &&
                  std::isnan(zero.coherence(k)) && std::isnan(flat.coherence(k)),
                  "Excited flat-output bin has canonical zero response and undefined coherence");
        } else {
            check(std::isnan(zero.response(k).real()) && std::isnan(flat.response(k).imag()) &&
                  std::isnan(zero.coherence(k)) && std::isnan(flat.coherence(k)),"Unexcited flat bin remains undefined");
        }
    }
    check(any,"Flat output does not erase input excitation");
    // The full scale ratio may be extreme, but a power-of-two response is
    // representable in both directions. Preserve phase and coherence.
    Vector pulse(16);
    for(Eigen::Index i=0;i<pulse.size();++i) pulse(i)=i%2 ? -1.0:1.0;
    options.segment_length=8;
    options.overlap=0;
    options.window=WelchWindow::rectangular;
    for(double gain : {0x1p1000,0x1p-1000}) {
        const auto x=(gain>1.0 ? 0x1p-500 : 0x1p500)*pulse;
        const auto y=(gain>1.0 ? 0x1p500 : 0x1p-500)*pulse;
        const auto estimate=estimate_frequency_response(x,y,0.1,options);
        check(estimate.excited[4] && estimate.response(4).real()/gain==1.0 &&
              estimate.response(4).imag()==0.0 && std::abs(estimate.coherence(4)-1.0)<1e-14,
              "Cached Welch scaling retains extreme representable power-of-two gain");
    }
}

void test_welch_wide_spectral_powers() {
    WelchFrequencyResponseOptions options;
    options.segment_length=2;
    options.overlap=0;
    options.window=WelchWindow::rectangular;
    options.subtract_segment_mean=false;
    options.relative_input_power_floor=0.;
    // Independent two-point DFTs: [1,1] excites DC, [h,-h]
    // excites Nyquist with amplitude 2h, so the exact H1 gain is 2.
    const double h=0x1p-600;
    Vector input(4),output(4);
    input<<1.,1.,h,-h;
    output=2.*input;
    const auto weak=estimate_frequency_response(input,output,1.,options);
    check(weak.excited[1] && weak.response(1)==Complex(2.,0.) && weak.coherence(1)==1.,
          "Welch detects positive spectral power below the binary64 square range");
    options.relative_input_power_floor=1e-12;
    const auto masked=estimate_frequency_response(input,output,1.,options);
    check(masked.excited[0] && !masked.excited[1] && std::isnan(masked.response(1).real()),
          "Wide Welch preserves a positive relative excitation threshold");

    input<<1.,1.,1.,-1.;
    output<<1.,1.,h,-h;
    const auto weak_output=estimate_frequency_response(input,output,1.,options);
    check(weak_output.excited[1] && weak_output.response(1)==Complex(h,0.) &&
          weak_output.coherence(1)==1.,
          "Welch coherence retains a nonzero output spectrum whose squared power underflows");

    options.relative_input_power_floor=0.;
    // This dynamic span would underflow even the normalized amplitude
    // of the second segment if its FFT used the first segment's scale.
    for(double tiny : {0x1p-1000,std::numeric_limits<double>::denorm_min()}) {
        input<<0x1p1000,0x1p1000,tiny,-tiny;
        const auto local=estimate_frequency_response(input,input,1.,options);
        check(local.excited[0] && local.excited[1] &&
              local.response(1)==Complex(1.,0.) && local.coherence(1)==1.,
              "Welch preserves a locally excited segment across a wide dynamic span");
        const auto flat=estimate_frequency_response(input,Vector::Zero(4),1.,options);
        check(flat.excited[1] && flat.response(1)==Complex(0.,0.) &&
              !std::signbit(flat.response(1).real()) && !std::signbit(flat.response(1).imag()) &&
              std::isnan(flat.coherence(1)),
              "Wide Welch preserves flat-output zero response and undefined coherence");
    }

    // The true input power ratio is 2^-1000, and excitation uses strict >.
    input<<1.,1.,0x1p-500,-0x1p-500;
    for(double floor : {std::nextafter(0x1p-1000,0.),0x1p-1000,
                        std::nextafter(0x1p-1000,1.)}) {
        options.relative_input_power_floor=floor;
        const auto result=estimate_frequency_response(input,input,1.,options);
        check(result.excited[1]==(floor<0x1p-1000),
              "Wide Welch retains strict relative power boundary");
    }
    input<<1.,1.,0x1p-537,-0x1p-537;
    options.relative_input_power_floor=std::numeric_limits<double>::denorm_min();
    check(!estimate_frequency_response(input,input,1.,options).excited[1],
          "Wide Welch compares the smallest positive relative floor without rounding it to zero");
    options.relative_input_power_floor=0.;
    check(estimate_frequency_response(input,input,1.,options).excited[1],
          "Zero floor accepts the smallest positive relative power");

    // Four-point DFT oracle with two weak segments and different phase/gain
    // relationships. U=(2h,4h), Y=(-4ih,4ih) at k=1; cross=8ih^2,
    // input power=20h^2, output power=32h^2, H1=.4i, coherence=.1.
    options.segment_length=4;
    Vector x(12),y(12);
    const double t=0x1p-700,H=0x1p700;
    x<<H,H,H,H,t,0.,-t,0.,2.*t,0.,-2.*t,0.;
    y<<H,H,H,H,0.,2.*t,0.,-2.*t,0.,-2.*t,0.,2.*t;
    const auto phase=estimate_frequency_response(x,y,1.,options);
    check(phase.excited[1], "Wide Welch retains weak phase-bearing excitation");
    near(phase.response(1),Complex(0.,.4),2e-15,"Wide Welch averages physical cross spectra");
    near(phase.coherence(1),.1,2e-15,"Wide Welch coherence averages physical auto spectra");

    // Mean-subtracted strong Nyquist and weak interior tone remain distinct.
    x.head(4)<<H,-H,H,-H;
    y=2.*x;
    options.subtract_segment_mean=true;
    const auto detrended=estimate_frequency_response(x,y,1.,options);
    check(!detrended.excited[0] && detrended.excited[1] && detrended.excited[2] &&
          detrended.response(1)==Complex(2.,0.) && detrended.coherence(1)==1.,
          "Locally normalized detrended spectra retain weak and strong modes");

    // Cancellation after a strong, weak, opposite-strong sequence must
    // retain the small represented H1 cross contribution (not just powers).
    options.segment_length=2;options.subtract_segment_mean=false;
    const double r=0x1p-450;
    Vector cancel_x(6),cancel_y(6);
    cancel_x<<1.,-1.,r,-r,1.,-1.;
    cancel_y<<1.,-1.,r,-r,-1.,1.;
    const auto cancel=estimate_frequency_response(cancel_x,cancel_y,1.,options);
    check(cancel.excited[1] && cancel.response(1)==Complex(0x1p-901,0.),
          "Wide compensated cross spectrum preserves a small tail after cancellation");

    // A genuinely nonrepresentable ratio must still fail explicitly.
    options.segment_length=2;options.subtract_segment_mean=false;
    input<<1.,1.,0x1p-1000,-0x1p-1000;
    output<<1.,1.,0x1p1000,-0x1p1000;
    bool overflow=false;
    try{(void)estimate_frequency_response(input,output,1.,options);}
    catch(const std::overflow_error&){overflow=true;}
    check(overflow,"Wide Welch rejects a physical response outside binary64");
}

} // namespace

int main() {
    test_known_gain_and_delay();
    test_coherence_and_missing_excitation();
    test_welch_offsets_and_complete_segments();
    test_welch_flat_output_and_invariant_scale();
    test_welch_wide_spectral_powers();
    test_large_prime_factor_welch();
    test_large_radix_weak_output_preserves_native_answer();
    test_large_radix_excitation_threshold();
    test_lead_compensation();
    test_lead_response_at_extreme_scales();
    test_close_lead_state_space_realization();
}
