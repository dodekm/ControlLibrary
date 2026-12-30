# Frequency-response estimation and lead design

`estimate_frequency_response` estimates the complex response of a single-input, single-output system from aligned real records. Both channels are sampled at the same constant interval \(T_s\). Make the records long enough to contain several usable segments and excite the frequencies where the plant response is needed. The default uses segments of up to 256 samples, a periodic Hann window, half-segment overlap, and subtraction of each segment's mean before windowing. Disable mean subtraction when the excitation at zero frequency is relevant.

## Welch H1 estimate

For each complete segment, the implementation applies the same window to both channels and computes their discrete Fourier transforms \(U_m\) and \(Y_m\). Averaged periodograms give the input and output autospectra \(S_{uu}\) and \(S_{yy}\), and the cross spectrum \(S_{yu}\) uses the product \(Y_m U_m^*\). The returned quantities are

\[
H_1=\frac{S_{yu}}{S_{uu}},\qquad
\gamma^2=\frac{|S_{yu}|^2}{S_{uu} S_{yy}}.
\]

With this convention, a time delay produces negative phase. The common spectral normalization factors cancel in both ratios. For segment length \(L\), the one-sided grid runs from zero to \(2\pi\lfloor L/2\rfloor/(L T_s)\) with spacing \(2\pi/(L T_s)\) in rad/s. An even segment places the last bin at Nyquist. [Welch, *The Use of Fast Fourier Transform for the Estimation of Power Spectra*, 1967, sections on the method and cross spectra](https://doi.org/10.1109/TAU.1967.1161901).

`excited[k]` is true when the input power exceeds the configured fraction of the largest input power across bins. Unexcited bins contain NaNs for both response and coherence. An excited bin with zero output power has zero response and undefined coherence, represented by NaN. Coherence describes the consistency of the linear input–output relation across the selected segments. A single segment with power in both channels gives unit coherence by construction. The H1 interpretation as a plant response assumes the disturbance entering the output is uncorrelated with the measured input.

Ordinary records use the common scaled FFT accumulation. When numeric range
would lose a nonzero segment or spectral power, the exceptional pass normalizes
each complete segment locally, restores its physical scale in binary exponent
form, and accumulates the autospectra and compensated signed cross spectrum
before forming the ratios. This preserves a strict relative excitation mask,
including a zero power floor, and avoids pretending that an underflowed square
is a zero spectrum. The exceptional path still uses ordinary binary64 FFTs;
it is not a guarantee of recovering a component that is already lost inside
one FFT or of exact cancellation for arbitrary cross spectra.

## Local continuous lead compensator

`design_lead_compensator` takes the complex plant response at a chosen positive angular frequency \(\omega_c\) and a target phase margin \(\phi_m\) in radians. Set `plant_phase_winding` so that \(\phi_G=\arg G(j\omega_c)+2\pi k\) represents the plant phase on the branch of interest, with \(\arg\) in \([-\pi,\pi)\). The required lead is \(\phi=\phi_m-\pi-\phi_G\), which must lie in \([0,\pi/2)\) for a single stage. A zero lead reduces the controller to a gain.

For \(C(s)=K(1+\tau_zs)/(1+\tau_ps)\), choose \(r=\tan(\pi/4-\phi/2)\). Then

\[
\tau_z=\frac{1}{r\omega_c},\qquad
\tau_p=\frac{r}{\omega_c},\qquad
K=\frac{r}{|G(j\omega_c)|}.
\]

These settings place the peak phase lead at \(\omega_c=1/\sqrt{\tau_z\tau_p}\), where the loop has unit magnitude and the prescribed phase. Use `response(omega)` for a complex evaluation or `state_space()` for a continuous realization. For nearly coincident pole and zero time constants, the realized dynamic coefficient is checked against the physical difference `-gain*(tau_z-tau_p)/tau_p`. When subtracting the rounded DC and high-frequency gains would significantly distort that small coefficient, it is restored in its original units. The pole and direct high-frequency gain are unchanged. This protects the small quadrature/phase contribution; the independently stored real gain endpoints still have their ordinary binary64 rounding. The one-point design establishes the gain and phase at \(\omega_c\). The full loop response determines any additional crossovers and the closed-loop stability and margins. [Åström and Murray, *Feedback Systems*, Chapter 12, “Feedback Design via Loop Shaping”](https://www.cds.caltech.edu/~murray/books/AM05/pdf/fbs-loopsyn_24Jul2020.pdf).

```cpp
#include <control_library/frequency_response_design.hpp>
#include <stdexcept>

control_library::LeadCompensator design_from_bin(const control_library::Vector& input,
                                                 const control_library::Vector& output,
                                                 double sample_time, Eigen::Index target_bin,
                                                 double target_margin, int plant_phase_winding) {
    using namespace control_library;
    const auto estimate = estimate_frequency_response(input, output, sample_time);
    if (target_bin <= 0 || target_bin >= estimate.response.size() ||
        !estimate.excited[target_bin]) {
        throw std::invalid_argument("The target bin requires input excitation");
    }
    return design_lead_compensator(estimate.response(target_bin),
                                   estimate.angular_frequencies(target_bin), target_margin,
                                   plant_phase_winding);
}
```

The tests recover known gain and delay from bin-centered tones for even and odd segment lengths. An independent two-segment fixture checks the cross-spectrum averaging and coherence. The lead tests evaluate the target loop gain and phase directly, including a wrapped plant phase, and compare the state-space and transfer-function responses.
