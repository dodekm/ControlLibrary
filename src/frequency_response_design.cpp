#include <control_library/frequency_response_design.hpp>

#include <unsupported/Eigen/FFT>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {

constexpr double pi = 3.14159265358979323846;

void require(bool valid, const char* message) {
    if (!valid) {
        throw std::invalid_argument(message);
    }
}

// Hold the scale ratio in exponent form so squaring a record or dividing the
// two scales cannot overflow before a representable gain is recovered.
double scaled_ratio(double value, double numerator, double denominator) {
    int value_exp = 0, numerator_exp = 0, denominator_exp = 0;
    const double value_fraction = std::frexp(value, &value_exp);
    const double numerator_fraction = std::frexp(numerator, &numerator_exp);
    const double denominator_fraction = std::frexp(denominator, &denominator_exp);
    return std::scalbn(value_fraction * numerator_fraction / denominator_fraction,
                       value_exp + numerator_exp - denominator_exp);
}

// Both record scales are constant across all Welch frequency bins. Retain
// their exponent/fraction decomposition, without reassociating the original
// multiply-then-divide (the fractional ratio itself is not precomputed).
class WelchResponseScale {
  public:
    WelchResponseScale(double numerator, double denominator) {
        int numerator_exp, denominator_exp;
        numerator_fraction_ = std::frexp(numerator, &numerator_exp);
        denominator_fraction_ = std::frexp(denominator, &denominator_exp);
        exponent_ = numerator_exp - denominator_exp;
    }

    double apply(double value) const {
        int value_exp;
        const double value_fraction = std::frexp(value, &value_exp);
        return std::scalbn(value_fraction * numerator_fraction_ / denominator_fraction_,
                           value_exp + exponent_);
    }

  private:
    double numerator_fraction_, denominator_fraction_;
    int exponent_;
};

double segment_scale(const Vector& record, Eigen::Index start, Eigen::Index length,
                     bool detrend) {
    const auto block = record.segment(start,length);
    if (!detrend)
        return block.cwiseAbs().maxCoeff();
    const double low=block.minCoeff(), high=block.maxCoeff();
    // Mixed signs can make the full range larger than DBL_MAX.
    return low<0 && high>0 ? std::max(-low,high) : high-low;
}

// Only complete segments participate. With detrending, a disconnected segment
// may have an arbitrarily large constant offset but contribute no power.
// Overlapping segments share samples, so use one range for their union.
double welch_scale(const Vector& record, Eigen::Index used, Eigen::Index length,
                   Eigen::Index overlap, bool detrend) {
    if (!detrend) {
        return record.head(used).cwiseAbs().maxCoeff();
    }
    const auto block_length = overlap == 0 ? length : used;
    double scale = 0;
    for (Eigen::Index start = 0; start < used; start += block_length)
        scale = std::max(scale,segment_scale(record,start,block_length,true));
    return scale;
}

void prepare_segment(Vector& segment, const Vector& record, Eigen::Index start, double scale,
                     bool detrend, const Vector& window) {
    const auto raw = record.segment(start, segment.size());
    if (!detrend) {
        segment = raw.array() / scale;
    } else {
        // Remove the large common offset before division to preserve small changes.
        // For opposite extremes subtract only after scaling to avoid overflow.
        if (scale > std::numeric_limits<double>::max() / 2) {
            segment = raw.array() / scale;
            const double origin = segment(0);
            segment.array() -= origin;
        } else {
            segment = (raw.array() - raw(0)) / scale;
        }
        const double mean = segment.mean();
        segment.array() -= mean;
    }
    segment.array() *= window.array();
}

// Wide binary exponents are needed for spectral *powers*: a nonzero FFT
// amplitude may be representable while its square, cross power, or the final
// product of powers is not. Keep these exponents separate from the binary64
// significands and round only when returning the requested physical ratio.
struct SpectralNumber {
    double fraction{};
    int exponent{};
};

SpectralNumber spectral_number(double value, int exponent=0) {
    if(value==0.)
        return {};
    int shift=0;
    const double fraction=std::frexp(value,&shift);
    return {fraction,exponent+shift};
}

SpectralNumber spectral_product(SpectralNumber a,SpectralNumber b) {
    return spectral_number(a.fraction*b.fraction,a.exponent+b.exponent);
}

SpectralNumber spectral_add(SpectralNumber a,SpectralNumber b) {
    if(a.fraction==0.)return b;
    if(b.fraction==0.)return a;
    if(a.exponent<b.exponent)std::swap(a,b);
    return spectral_number(a.fraction+std::scalbn(b.fraction,b.exponent-a.exponent),
                           a.exponent);
}

SpectralNumber spectral_negative(SpectralNumber a) { return {-a.fraction,a.exponent}; }

bool spectral_greater(SpectralNumber a,SpectralNumber b) {
    // All callers compare nonnegative powers.
    if(a.fraction==0. || b.fraction==0.)
        return a.fraction>b.fraction;
    return a.exponent!=b.exponent ? a.exponent>b.exponent : a.fraction>b.fraction;
}

double spectral_ratio(SpectralNumber a,SpectralNumber b) {
    if(a.fraction==0.)return 0.;
    return std::scalbn(a.fraction/b.fraction,a.exponent-b.exponent);
}

SpectralNumber spectral_norm2(SpectralNumber real,SpectralNumber imag) {
    return spectral_add(spectral_product(real,real),spectral_product(imag,imag));
}

// Keep a compensated signed sum for cross spectra. Auto powers are
// nonnegative, whereas a weak cross contribution may reappear after two
// strong terms cancel. The residual itself retains its independent exponent.
class SpectralSignedSum {
  public:
    void add(SpectralNumber value) {
        if(value.fraction==0.)return;
        if(main_.fraction==0.) { main_=value;return; }
        if(main_.exponent<value.exponent)std::swap(main_,value);
        if(main_.exponent-value.exponent>54) {
            correction_=spectral_add(correction_,value);
            return;
        }
        const double shifted=std::scalbn(value.fraction,value.exponent-main_.exponent);
        const double sum=main_.fraction+shifted;
        const double virtual_value=sum-main_.fraction;
        const double residual=(main_.fraction-(sum-virtual_value))+(shifted-virtual_value);
        correction_=spectral_add(correction_,spectral_number(residual,main_.exponent));
        main_=spectral_number(sum,main_.exponent);
    }

    SpectralNumber value() const { return spectral_add(main_,correction_); }

  private:
    SpectralNumber main_,correction_;
};

struct SpectralBin {
    SpectralNumber input,output;
    SpectralSignedSum cross_real,cross_imag;

    void accumulate(Complex u,Complex y,SpectralNumber input_scale,
                    SpectralNumber output_scale) {
        const auto ur=spectral_product(spectral_number(u.real()),input_scale);
        const auto ui=spectral_product(spectral_number(u.imag()),input_scale);
        const auto yr=spectral_product(spectral_number(y.real()),output_scale);
        const auto yi=spectral_product(spectral_number(y.imag()),output_scale);
        input=spectral_add(input,spectral_norm2(ur,ui));
        output=spectral_add(output,spectral_norm2(yr,yi));
        cross_real.add(spectral_product(yr,ur));
        cross_real.add(spectral_product(yi,ui));
        cross_imag.add(spectral_product(yi,ur));
        cross_imag.add(spectral_negative(spectral_product(yr,ui)));
    }
};

// The ordinary pass uses record-global scales. Detect a dynamic span that
// could zero a separate nonzero segment before its FFT. The conservative
// dispatch headroom also covers subtracting nearby raw samples when detrending.
bool wide_component_range(const double* values,Eigen::Index count,double cutoff) {
    // Use an order-independent bitwise reduction rather than short-circuit
    // scalar branching over each bin. Compilers can vectorize this scan.
    unsigned risk=0;
    for(Eigen::Index i=0;i<count;++i) {
        const double magnitude=std::abs(values[i]);
        risk |= static_cast<unsigned>((magnitude>0.) & (magnitude<cutoff));
    }
    return risk!=0;
}

bool wide_record_range(const Vector& record,Eigen::Index used,double scale) {
    const double cutoff=std::scalbn(scale,-400);
    return cutoff>0. && wide_component_range(record.data(),used,cutoff);
}

bool wide_spectrum_range(const ComplexVector& spectrum) {
    // std::complex<double> arrays provide adjacent real and imaginary
    // components for array-oriented access; no copy or temporary allocation.
    return wide_component_range(reinterpret_cast<const double*>(spectrum.data()),
                                2*spectrum.size(),0x1p-480);
}

// Exceptional range path: normalize each complete segment locally rather
// than erasing a weak segment with a scale set by an unrelated strong one.
// FFTs still operate in ordinary binary64; this does not reconstruct terms
// lost to cancellation/rounding *inside* a single segment's FFT.
FrequencyResponseEstimate range_safe_welch(FrequencyResponseEstimate result,
    const Vector& input,const Vector& output,const Vector& window,
    Eigen::Index step,bool detrend,WelchWindow kind,double relative_floor,
    bool output_has_power) {
    const auto length=window.size(), bins=result.response.size();
    std::vector<SpectralBin> powers(static_cast<std::size_t>(bins));
    Vector input_segment(length),output_segment(output_has_power?length:0);
    ComplexVector u(bins),y(output_has_power?bins:0);
    Eigen::FFT<double> fft;
    fft.SetFlag(Eigen::FFT<double>::HalfSpectrum);
    for(Eigen::Index segment=0;segment<result.segments;++segment) {
        const auto start=segment*step;
        const double su=segment_scale(input,start,length,detrend);
        const double sy=output_has_power?segment_scale(output,start,length,detrend):0.;
        if(su>0.) {
            prepare_segment(input_segment,input,start,su,detrend,window);
            fft.fwd(u,input_segment);
        } else {
            u.setZero();
        }
        if(sy>0.) {
            prepare_segment(output_segment,output,start,sy,detrend,window);
            fft.fwd(y,output_segment);
        } else {
            y.setZero();
        }
        if(detrend && kind==WelchWindow::rectangular)
            u(0)=Complex(0.,0.);
        const auto input_units=spectral_number(su),output_units=spectral_number(sy);
        for(Eigen::Index k=0;k<bins;++k)
            powers[static_cast<std::size_t>(k)].accumulate(u(k),sy>0.?y(k):Complex(0.,0.),
                                                        input_units,output_units);
    }
    SpectralNumber peak;
    for(const auto& bin:powers)
        if(spectral_greater(bin.input,peak))peak=bin.input;
    const auto floor=spectral_product(spectral_number(relative_floor),peak);
    for(Eigen::Index k=0;k<bins;++k) {
        const auto& bin=powers[static_cast<std::size_t>(k)];
        if(!spectral_greater(bin.input,floor))continue;
        const auto cross_real=bin.cross_real.value(),cross_imag=bin.cross_imag.value();
        const Complex response(spectral_ratio(cross_real,bin.input),
                               spectral_ratio(cross_imag,bin.input));
        if(!std::isfinite(response.real())||!std::isfinite(response.imag()))
            throw std::overflow_error("Estimated frequency response is out of range");
        result.response(k)=response;
        result.excited[k]=true;
        if(bin.output.fraction>0.) {
            const auto cross=spectral_norm2(cross_real,cross_imag);
            result.coherence(k)=std::min(1.0,spectral_ratio(cross,
                spectral_product(bin.input,bin.output)));
        }
    }
    return result;
}

Eigen::Index chirp_convolution_length(Eigen::Index length, double relative_floor) {
#if defined(EIGEN_FFTW_DEFAULT) || defined(EIGEN_MKL_DEFAULT)
    // Let an explicitly configured library choose its native FFT strategy.
    (void)length;
    (void)relative_floor;
    return 0;
#else
    // KissFFT's generic butterfly is costly for large prime factors.
    constexpr Eigen::Index large_factor = 127;
    if (length < large_factor || relative_floor < 1e-12) {
        return 0;
    }
    Eigen::Index remaining = length;
    for (Eigen::Index factor = 2; factor < large_factor && factor <= remaining / factor; ++factor) {
        while (remaining % factor == 0) {
            remaining /= factor;
        }
    }
    if (remaining < large_factor) {
        return 0;
    }
    // KissFFT shifts a signed integer to form its plan key.
    constexpr Eigen::Index max_fft = std::numeric_limits<int>::max() / 2;
    const Eigen::Index required = 2 * length - 1;
    Eigen::Index padded = 1;
    while (padded < required) {
        if (padded > max_fft / 2) {
            return 0;
        }
        padded *= 2;
    }
    return padded;
#endif
}

class ChirpTransform {
  public:
    ChirpTransform(Eigen::Index length, Eigen::Index padded)
        : chirp_(length), buffer_(ComplexVector::Zero(padded)) {
        const auto period = 2 * static_cast<std::int64_t>(length);
        for (std::int64_t j = 0; j < length; ++j) {
            const auto residue = (j * j) % period;
            const auto centered = residue > length ? residue - period : residue;
            chirp_(j) = std::polar(1.0, -pi * static_cast<double>(centered) / length);
            buffer_(j) = std::conj(chirp_(j));
            if (j != 0) {
                buffer_(padded - j) = buffer_(j);
            }
        }
        fft_.fwd(kernel_, buffer_);
    }

    void forward(ComplexVector& output, const Vector& segment) {
        const Eigen::Index length = segment.size();
        buffer_.head(length) = segment.cast<Complex>().cwiseProduct(chirp_);
        buffer_.tail(buffer_.size() - length).setZero();
        fft_.fwd(spectrum_, buffer_);
        spectrum_.array() *= kernel_.array();
        fft_.inv(buffer_, spectrum_);
        const auto bins = length / 2 + 1;
        output = buffer_.head(bins).cwiseProduct(chirp_.head(bins));

        // The two self-conjugate bins have real, directly computable sums.
        output(0) = Complex(segment.sum(), 0.0);
        if (length % 2 == 0) {
            double alternating = 0.0;
            for (Eigen::Index j = 0; j < length; j += 2) {
                alternating += segment(j) - segment(j + 1);
            }
            output(bins - 1) = Complex(alternating, 0.0);
        }
    }

  private:
    Eigen::FFT<double> fft_;
    ComplexVector chirp_, buffer_, kernel_, spectrum_;
};

bool needs_native_spectra(const Vector& input_power, const Vector& output_power, double relative_floor,
                           Eigen::Index length, Eigen::Index segments) {
    const double input_peak = input_power.maxCoeff();
    const double output_peak = output_power.size() ? output_power.maxCoeff() : 0.0;
    const double floor = relative_floor * input_peak;
    const double amplitude_floor = std::sqrt(floor);
    // Compare amplitudes near the mask boundary or a nearly cancelled output.
    // This roundoff margin is a conservative dispatch heuristic.
    const double margin = 64.0 * std::numeric_limits<double>::epsilon() *
                          length * std::sqrt(static_cast<double>(segments));
    for (Eigen::Index k = 0; k < input_power.size(); ++k) {
        if (std::abs(std::sqrt(input_power(k)) - amplitude_floor) <= 2.0 * margin ||
            (input_power(k) > floor && output_peak > 0.0 && std::sqrt(output_power(k)) <= margin)) {
            return true;
        }
    }
    return false;
}

double lead_gain(double gain, double time_constant, double pole_time_constant) {
    const double product = gain * (time_constant / pole_time_constant);
    // Keep the exponent-scaled evaluation near the representable endpoints.
    if (product >= 0x1p-1021 && product <= 0x1p1023) {
        return product;
    }
    return scaled_ratio(gain, time_constant, pole_time_constant);
}

double high_frequency_gain(const LeadCompensator& lead) {
    require(std::isfinite(lead.gain) && lead.gain > 0 && std::isfinite(lead.pole_time_constant) &&
                lead.pole_time_constant > 0 && std::isfinite(lead.zero_time_constant) &&
                lead.zero_time_constant >= lead.pole_time_constant,
            "Invalid lead compensator coefficients");
    if (lead.zero_time_constant == lead.pole_time_constant) {
        return lead.gain;
    }
    const double gain = lead_gain(lead.gain, lead.zero_time_constant, lead.pole_time_constant);
    if (!std::isfinite(gain)) {
        throw std::overflow_error("Lead high-frequency gain is out of range");
    }
    return gain;
}

Complex lead_range_correction(double difference, double frequency, double pole, bool reciprocal) {
    int difference_exponent = 0, frequency_exponent = 0, pole_exponent = 0;
    const double numerator = std::frexp(difference, &difference_exponent);
    const double frequency_fraction = std::frexp(frequency, &frequency_exponent);
    const double pole_fraction = std::frexp(pole, &pole_exponent);
    const double fraction = frequency_fraction * pole_fraction;
    const int exponent = frequency_exponent + pole_exponent;
    // In these branches the squared frequency coordinate is below roundoff.
    // Include its contribution to the real part before discarding its scale.
    if (reciprocal) {
        return {0.0, std::scalbn(numerator / fraction, difference_exponent - exponent)};
    }
    return {std::scalbn(numerator * fraction * fraction, difference_exponent + 2 * exponent),
            std::scalbn(numerator * fraction, difference_exponent + exponent)};
}

} // namespace

FrequencyResponseEstimate
estimate_frequency_response(const Vector& input, const Vector& output, double sample_time,
                            const WelchFrequencyResponseOptions& options) {
    require(input.size() >= 2 && input.size() == output.size() && input.allFinite() &&
                output.allFinite(),
            "Welch estimation requires equal-length finite input and output records");
    require(sample_time > 0 && std::isfinite(sample_time),
            "Invalid sample time for Welch estimation");
    const double nyquist = pi / sample_time;
    require(std::isfinite(nyquist), "Welch angular frequency grid is out of range");
    const auto length = options.segment_length == 0 ? std::min<Eigen::Index>(256, input.size())
                                                    : options.segment_length;
    require(length >= 2 && length <= input.size() && length <= std::numeric_limits<int>::max() / 2,
            "Invalid Welch segment length");
    const auto overlap = options.overlap == -1 ? length / 2 : options.overlap;
    require(overlap >= 0 && overlap < length, "Invalid Welch segment overlap");
    require(options.window == WelchWindow::hann || options.window == WelchWindow::rectangular,
            "Invalid Welch window");
    const double relative_floor = options.relative_input_power_floor;
    require(relative_floor >= 0 && relative_floor < 1, "Invalid relative input power floor");
    const auto bins = length / 2 + 1;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const auto step = length - overlap;
    FrequencyResponseEstimate result{Vector(bins), ComplexVector::Constant(bins, Complex(nan, nan)),
                                     Vector::Constant(bins, nan),
                                     std::vector<bool>(static_cast<std::size_t>(bins), false),
                                     1 + (input.size() - length) / step};
    for (Eigen::Index k = 0; k < bins; ++k) {
        result.angular_frequencies(k) = (2.0 * k / length) * nyquist;
    }
    const auto used = length + (result.segments - 1) * step;
    const bool detrend = options.subtract_segment_mean;
    const double input_scale = welch_scale(input, used, length, overlap, detrend);
    if (input_scale == 0) {
        return result;
    }
    const double output_scale = welch_scale(output, used, length, overlap, detrend);
    const bool output_has_power = output_scale > 0.0;
    Vector window = Vector::Ones(length);
    if (options.window == WelchWindow::hann) {
        for (Eigen::Index k = 0; k < length; ++k) {
            const double sine = std::sin(pi * k / length);
            window(k) = sine * sine;
        }
    }
    const auto exceptional = [&] {
        return range_safe_welch(std::move(result),input,output,window,step,detrend,
                                options.window,relative_floor,output_has_power);
    };
    if(wide_record_range(input,used,input_scale) ||
       (output_has_power && wide_record_range(output,used,output_scale)))
        return exceptional();

    Vector input_power = Vector::Zero(bins);
    // A flat detrended (or all-zero) output needs no output FFT. Avoid the
    // corresponding four work buffers; its cross/output powers are zero.
    Vector output_power = Vector::Zero(output_has_power ? bins : 0);
    ComplexVector cross_power = ComplexVector::Zero(output_has_power ? bins : 0);
    Vector input_segment(length), output_segment(output_has_power ? length : 0);
    ComplexVector u(bins), y(output_has_power ? bins : 0);
    Eigen::FFT<double> fft;
    fft.SetFlag(Eigen::FFT<double>::HalfSpectrum);
    std::optional<ChirpTransform> chirp;
    if (const auto padded = chirp_convolution_length(length, relative_floor); padded != 0) {
        chirp.emplace(length, padded);
    }
    bool wide_spectra=false;
    const auto accumulate = [&](ChirpTransform* transform) {
        const auto forward = [&](ComplexVector& spectrum, const Vector& segment) {
            if (transform)
                transform->forward(spectrum, segment);
            else
                fft.fwd(spectrum, segment);
        };
        for (Eigen::Index segment = 0; segment < result.segments; ++segment) {
            const auto start = segment * step;
            prepare_segment(input_segment, input, start, input_scale, detrend, window);
            forward(u, input_segment);
            if(wide_spectrum_range(u)) {
                wide_spectra=true;
                return;
            }
            input_power.array() += u.array().abs2();
            if (output_has_power) {
                prepare_segment(output_segment, output, start, output_scale, detrend, window);
                forward(y, output_segment);
                if(wide_spectrum_range(y)) {
                    wide_spectra=true;
                    return;
                }
                output_power.array() += y.array().abs2();
                cross_power.array() += y.array() * u.array().conjugate();
            }
        }
        if (detrend && options.window == WelchWindow::rectangular) {
            input_power(0) = 0; // Mean subtraction removes DC exactly.
        }
    };
    accumulate(chirp ? &*chirp : nullptr);
    if(wide_spectra)return exceptional();
    if (chirp && needs_native_spectra(input_power, output_power, relative_floor, length, result.segments)) {
        chirp.reset();
        input_power.setZero();
        output_power.setZero();
        cross_power.setZero();
        accumulate(nullptr);
    }
    // The common window normalization and segment count cancel from both ratios.
    const double input_floor = relative_floor * input_power.maxCoeff();
    if(wide_spectra ||
       (output_has_power && wide_component_range(
           reinterpret_cast<const double*>(cross_power.data()),2*cross_power.size(),0x1p-960)) ||
       (relative_floor>0. && input_floor<std::numeric_limits<double>::min()
        && input_power.maxCoeff()>0.))
        return exceptional();
    if (!output_has_power) {
        // Excitation is still determined by input power; response is exactly
        // zero and coherence stays undefined for a flat output.
        for (Eigen::Index k = 0; k < bins; ++k) {
            if (input_power(k) <= input_floor) {
                continue;
            }
            result.response(k) = Complex(0.0, 0.0);
            result.excited[k] = true;
        }
        return result;
    }
    const WelchResponseScale response_scale(output_scale, input_scale);
    for (Eigen::Index k = 0; k < bins; ++k) {
        if (input_power(k) <= input_floor) {
            continue;
        }
        const Complex ratio = cross_power(k) / input_power(k);
        const Complex response(response_scale.apply(ratio.real()), response_scale.apply(ratio.imag()));
        if (!std::isfinite(response.real()) || !std::isfinite(response.imag())) {
            throw std::overflow_error("Estimated frequency response is out of range");
        }
        result.response(k) = response;
        result.excited[k] = true;
        if (output_power(k) > 0) {
            const double coherence_amplitude =
                (std::abs(cross_power(k)) / std::sqrt(input_power(k))) / std::sqrt(output_power(k));
            result.coherence(k) = std::min(1.0, coherence_amplitude * coherence_amplitude);
        }
    }
    return result;
}

Complex LeadCompensator::response(double angular_frequency) const {
    require(std::isfinite(angular_frequency), "Lead angular frequency must be finite");
    const double upper_gain = high_frequency_gain(*this);
    if (angular_frequency == 0.0 || zero_time_constant == pole_time_constant) {
        return {gain, 0.0};
    }
    double difference = upper_gain - gain;
    if (difference <= gain) {
        difference = lead_gain(gain, zero_time_constant - pole_time_constant, pole_time_constant);
    }
    const double x = angular_frequency * pole_time_constant;
    constexpr double normal_min = std::numeric_limits<double>::min();
    if (std::abs(x) <= 1.0) {
        if (std::abs(x) < normal_min) {
            const auto correction = lead_range_correction(difference, angular_frequency,
                                                          pole_time_constant, false);
            return {gain + correction.real(), correction.imag()};
        }
        const double imaginary = (difference * x) / (1.0 + x * x);
        return {gain + x * imaginary, imaginary};
    }
    const double inverse = 1.0 / x;
    if (std::abs(inverse) < normal_min) {
        const auto correction = lead_range_correction(difference, angular_frequency,
                                                      pole_time_constant, true);
        return {upper_gain, correction.imag()};
    }
    const double imaginary = (difference * inverse) / (1.0 + inverse * inverse);
    return {upper_gain - inverse * imaginary, imaginary};
}

ContinuousStateSpace LeadCompensator::state_space() const {
    const double upper_gain = high_frequency_gain(*this);
    const double pole = 1.0 / pole_time_constant;
    if (!std::isfinite(pole)) {
        throw std::overflow_error("Lead pole frequency is out of range");
    }
    double dynamic_gain = gain - upper_gain;
    if (zero_time_constant != pole_time_constant && -dynamic_gain <= gain) {
        // Subtracting separately rounded DC and high-frequency gains can
        // amplify their error into the short dynamic coefficient. Recover
        // the represented pole-zero difference just as response() does.
        // Leave an already accurate ordinary coefficient and D unchanged.
        const double difference =
            lead_gain(gain, zero_time_constant - pole_time_constant, pole_time_constant);
        const double recorded = -dynamic_gain;
        const double peak = std::max(recorded, difference);
        // Compare nonnegative magnitudes on their own scale. This does
        // not form a potentially underflowing absolute tolerance.
        if (recorded < 0.0 ||
            (peak > 0.0 && std::abs(recorded - difference) / peak >
                               4.0 * std::numeric_limits<double>::epsilon()))
            dynamic_gain = -difference;
    }
    return {Matrix::Constant(1, 1, -pole), Matrix::Constant(1, 1, pole),
            Matrix::Constant(1, 1, dynamic_gain), Matrix::Constant(1, 1, upper_gain)};
}

LeadCompensator design_lead_compensator(Complex plant_response, double crossover_angular_frequency,
                                        double target_phase_margin, int plant_phase_winding) {
    require(std::isfinite(plant_response.real()) && std::isfinite(plant_response.imag()) &&
                plant_response != Complex(0, 0),
            "Lead design requires a finite nonzero plant response");
    require(crossover_angular_frequency > 0 && std::isfinite(crossover_angular_frequency),
            "Lead design requires a positive finite crossover frequency");
    require(target_phase_margin > 0 && target_phase_margin < pi,
            "Lead target phase margin must lie in (0, pi)");
    double plant_phase = std::arg(plant_response);
    if (plant_phase >= pi) {
        plant_phase -= 2 * pi;
    }
    plant_phase += 2 * pi * plant_phase_winding;
    const double phase_lead = target_phase_margin - pi - plant_phase;
    constexpr double phase_roundoff = 8 * std::numeric_limits<double>::epsilon();
    require(phase_lead >= -phase_roundoff && phase_lead < pi / 2,
            "The required phase is outside the range of a single lead stage");
    const double root_ratio =
        phase_lead <= phase_roundoff ? 1.0 : std::tan(pi / 4 - 0.5 * phase_lead);
    const double scale = std::max(std::abs(plant_response.real()), std::abs(plant_response.imag()));
    const double normalized_magnitude =
        std::hypot(plant_response.real() / scale, plant_response.imag() / scale);
    const LeadCompensator lead{(root_ratio / normalized_magnitude) / scale,
                               (1.0 / root_ratio) / crossover_angular_frequency,
                               root_ratio / crossover_angular_frequency};
    if (!std::isfinite(lead.gain) || lead.gain <= 0 || !std::isfinite(lead.zero_time_constant) ||
        lead.pole_time_constant <= 0) {
        throw std::overflow_error("Lead compensator coefficients are out of range");
    }
    high_frequency_gain(lead);
    return lead;
}

} // namespace control_library
