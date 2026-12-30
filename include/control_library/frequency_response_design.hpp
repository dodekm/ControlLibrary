/// @file
/// @brief Welch frequency response estimation and local lead design.
/// @ingroup cl_identification

#pragma once

#include <control_library/analysis.hpp>

#include <vector>

namespace control_library {

/// @enum WelchWindow
/// @brief Window applied to each FFT segment.

/// @var WelchWindow::hann
/// Periodic Hann window with sample k equal to sin(pi*k/L)^2 for segment length L.

/// @var WelchWindow::rectangular
/// Uniform weights in the segment.
enum class WelchWindow { hann, rectangular };

/// @brief Segment and excitation settings for the Welch H1 estimate.
struct WelchFrequencyResponseOptions {
    /// @brief Samples per segment. Zero selects the lesser of 256 and the record length.
    Eigen::Index segment_length{0};
    /// @brief Number of samples shared by consecutive segments. -1 selects half the segment length
    /// rounded down.
    Eigen::Index overlap{-1};
    /// @brief Window applied identically to the input and output segments.
    WelchWindow window{WelchWindow::hann};
    /// @brief Remove the arithmetic mean within each segment before windowing.
    bool subtract_segment_mean{true};
    /// @brief Discard bins at or below this fraction of peak input power. Valid range is [0, 1).
    double relative_input_power_floor{1e-12};
};

/// @brief Sampled complex response, coherence and excitation diagnostics.
struct FrequencyResponseEstimate {
    /// @brief One-sided angular frequency grid in rad/s, including DC and, for even segments,
    /// Nyquist.
    Vector angular_frequencies;
    /// @brief H1 estimate, S_yu / S_uu. Unexcited bins contain complex NaNs.
    ComplexVector response;
    /// @brief Magnitude-squared coherence. Bins without sufficient input power or with zero output
    /// power contain NaN.
    Vector coherence;
    /// @brief Whether the input spectrum exceeds the power floor at each bin.
    std::vector<bool> excited;
    /// @brief Number of complete segments used.
    Eigen::Index segments{0};
};

/// @brief Estimate the SISO frequency response from aligned, uniformly sampled real records.
///
/// Only complete segments contribute to the spectrum averages. H1 assumes output noise uncorrelated
/// with the measured input. Feedback can violate this assumption and bias the estimate.
/// The exceptional numerical-range path retains segment scales and spectral powers in binary
/// exponent form. This avoids rejecting weak excitation solely because a squared amplitude
/// underflows; it does not recover information lost inside an individual binary64 FFT.
/// @param input Input samples in chronological order.
/// @param output Output samples aligned with input, of the same length.
/// @param sample_time Positive sample period in seconds.
/// @param options Welch segmentation and spectral masking settings.
/// @return One-sided grid, transfer estimate and quality indicators.
/// @throws std::invalid_argument If records, sample time or estimator settings are invalid.
/// @throws std::overflow_error If an estimated response cannot be represented.
FrequencyResponseEstimate
estimate_frequency_response(const Vector& input, const Vector& output, double sample_time,
                            const WelchFrequencyResponseOptions& options = {});

/// @brief Continuous lead stage C(s) = gain*(1 + zero_time_constant*s)/(1 + pole_time_constant*s).
///
/// Time constants are positive, with zero_time_constant at least pole_time_constant. Equal values
/// give a pure gain.
struct LeadCompensator {
    /// @brief Positive DC gain.
    double gain{1.0};
    /// @brief Numerator time constant in seconds.
    double zero_time_constant{1.0};
    /// @brief Denominator time constant in seconds.
    double pole_time_constant{1.0};

    /// @brief Evaluate the compensator along the imaginary axis.
    /// @param angular_frequency Angular frequency in rad/s.
    /// @return Complex gain of the compensator at the requested frequency.
    Complex response(double angular_frequency) const;
    /// @brief Realize the stage as a one-state continuous system.
    /// @return State-space model including the direct term from the high-frequency gain.
    ContinuousStateSpace state_space() const;
};

/// @brief Place the maximum positive phase contribution at a specified local unity-gain point.
///
/// One stage supplies a phase increase from zero through strictly less than pi/2. The result
/// imposes magnitude and phase at the requested frequency only. Validate other crossovers,
/// stability and margins separately.
/// @param plant_response Finite nonzero plant gain at the target frequency.
/// @param crossover_angular_frequency Positive angular frequency in rad/s.
/// @param target_phase_margin Target phase margin at that frequency in radians, strictly between
/// zero and pi.
/// @param plant_phase_winding Integer number of turns added to the principal plant phase in [-pi,
/// pi).
/// @return Lead stage that meets the local magnitude and phase conditions.
/// @throws std::invalid_argument If the requested lead is outside the domain of a single stage.
LeadCompensator design_lead_compensator(Complex plant_response, double crossover_angular_frequency,
                                        double target_phase_margin, int plant_phase_winding = 0);

}
