/// @file
/// @brief Causal uniformly sampled local polynomial endpoint fit and first derivative.
/// @ingroup cl_identification
#pragma once

#include <cstddef>
#include <vector>

namespace control_library {

/// @brief Local least-squares polynomial degree.
enum class EndpointPolynomialDegree {
    linear=1, ///< Degree one (at least two samples).
    quadratic=2 ///< Degree two (at least three samples).
};

/// @brief Uniform-sampling endpoint polynomial filter settings.
struct PolynomialEndpointFilterOptions {
    std::size_t window_samples{5}; ///< Complete window size N, including current input; degree+1 through 1024.
    EndpointPolynomialDegree degree{EndpointPolynomialDegree::quadratic}; ///< Supported linear or quadratic fit.
    double sample_period{1.}; ///< Finite positive sampling period, converts index slope to physical time slope.
    /// Maximum local exact quotient-cell checks (0 through 8) before bounded
    /// finite-lattice fallback. Zero requests the lattice for interior nonzero
    /// quotients; exact zero, endpoint equality and overflow boundaries are direct.
    std::size_t maximum_local_rounding_cell_checks{8};
};

/// @brief Exact rounding work diagnostics for one least-squares functional.
struct PolynomialEndpointRounding {
    std::size_t local_cells{0}; ///< Local nearest-even cell checks, at most eight.
    bool used_lattice{false}; ///< Whether independent finite ordered-lattice fallback was used.
    std::size_t lattice_midpoints{0}; ///< Number of fallback midpoint sign checks, at most 64.
    bool overflow_midpoint_checked{false}; ///< Exact quotient lies beyond a finite endpoint; checked its overflow rounding midpoint.
};

/// @brief Causal endpoint fit and physical first-derivative display for the current full window.
struct PolynomialEndpointEstimate {
    std::size_t sample_index{0}; ///< Index of the evaluated new sample since initialization/reset.
    /// Correctly rounded endpoint polynomial value. May be signed infinity if the exact quotient rounds beyond finite range.
    double value{0.};
    /// Correctly rounded derivative of that fitted polynomial at the newest sample, in observation units per time unit.
    /// May be signed infinity if the exact quotient rounds beyond finite range.
    double derivative{0.};
    bool finite_value{true}; ///< True iff the returned value display is finite.
    bool finite_derivative{true}; ///< True iff the returned derivative display is finite.
    PolynomialEndpointRounding value_rounding; ///< Value functional exact rounding work.
    PolynomialEndpointRounding derivative_rounding; ///< Derivative functional exact rounding work.
};

/// @brief Causal local least-squares polynomial (endpoint Savitzky-Golay type) sampled filter.
/// @details A fixed linear/quadratic polynomial is fitted in ordinary unconstrained
/// least squares to the N most recent uniformly spaced scalar samples, including
/// the supplied current sample, using their original represented binary64 real
/// values. The object evaluates the fitted polynomial and its first time derivative
/// at the newest node (not the midpoint or a future node). Explicit raw history
/// supplies the N-1 prior samples, oldest first; no partial-window startup or
/// resampling is performed. The method is a fixed-window linear functional in exact
/// arithmetic with signed integer weights derived from centered discrete orthogonal
/// polynomial basis 1,t,3*t^2-(N^2-1), where t=2*i-(N-1), i oldest to newest.
/// Window N<=1024 guarantees all integer coefficients/denominators are represented
/// exactly as binary64. Each functional accumulates signed original raw products
/// exactly, evaluates its rational denominator (physical slope includes the
/// supplied represented sample period), and correctly rounds the exact quotient
/// once to nearest-even binary64, including subnormal/overflow boundaries. A local
/// estimate only seeds certified exact midpoint comparisons; bounded independent
/// lattice fallback obtains the same nearest-even quotient when needed.
/// Exact zero uses +0; a negative nonzero ideal value that rounds to zero uses -0.
/// Infinite displays indicate a quotient rounding outside finite binary64 range,
/// not a finite usable value/derivative. Successful evaluation of a valid sample
/// advances raw history even if one of its displays is infinite, preserving timing.
/// preview() evaluates without changing history or sample index.
///
/// This is a causal local polynomial signal filter/differentiator, not an offline
/// smoothing spline, weighted TV filter, identification of a physical model, a
/// centered/noncausal Savitzky-Golay analysis, derivative of a stochastic noisy
/// process, or an actuator/reference limiter. The exact ideal functionals reproduce
/// samples of polynomials through the chosen degree on the uniform grid, with their
/// corresponding fitted derivative; this does not imply the true signal or the
/// noisy physical derivative is a polynomial. Signed endpoint weights can introduce
/// overshoot/ringing and amplify measurement noise. No statistical confidence,
/// monotonicity, physical derivative, stability, latency, safety or plant output
/// bound is implied. The caller must supply uniform sampling, units, history and
/// valid window/noise assumptions, and separately validate use in any controller.
///
/// Requires ordinary nontrapping IEC 559 binary64 layout, FE_TONEAREST, detected
/// gradual underflow and strict compiler arithmetic for construction, preview/step
/// and reset. No caller mode is forced. Probe standard flags are restored on
/// successful flag handling; normal exact rounding may raise flags (including
/// a display overflow). Unsupported arithmetic or unresolved computation before
/// commit leaves history/index unchanged. Memory O(N) for fixed weights/history,
/// bounded exact arithmetic scratch and at most two bounded quotient searches per
/// evaluation; no per-sample growth. Copies have independent history. Moved-from
/// objects are not usable except destruction/assignment. No internal synchronization.
class SampledPolynomialEndpointFilter {
  public:
    /// @brief Initialize with N-1 explicit uniformly sampled prior raw values, oldest first.
    /// @param history Exactly window_samples-1 finite raw history values.
    /// @param options Fixed degree, window length, sample period and rounding-cell budget.
    /// @throws std::invalid_argument On invalid parameters or history.
    /// @throws std::bad_alloc If bounded weight/history storage cannot be allocated.
    /// @throws std::runtime_error On detected unsupported arithmetic.
    explicit SampledPolynomialEndpointFilter(const std::vector<double>& history,
                                            const PolynomialEndpointFilterOptions& options={});
    /// @brief Initialize all N-1 prior history values to one finite scalar.
    /// @param initial_sample Finite explicitly assumed prior raw sample value.
    /// @param options Fixed degree, window length, sample period and rounding-cell budget.
    /// @return Filter with constant prehistory.
    /// @throws std::invalid_argument On invalid parameters or sample.
    /// @throws std::bad_alloc If bounded weight/history storage cannot be allocated.
    /// @throws std::runtime_error On detected unsupported arithmetic.
    static SampledPolynomialEndpointFilter constant_prehistory(double initial_sample,
                                               const PolynomialEndpointFilterOptions& options={});
    /// @brief Evaluate the current sample without changing raw history or sample index.
    /// @param sample Finite scalar raw sample at the next uniform node.
    /// @return Fitted endpoint value/derivative and exact rounding diagnostics at current index.
    /// @throws std::invalid_argument If the sample is nonfinite.
    /// @throws std::runtime_error On detected unsupported arithmetic or unresolved rounding consistency.
    PolynomialEndpointEstimate preview(double sample) const;
    /// @brief Evaluate then append one finite raw sample; both finite or infinite displays are committed.
    /// @param sample Finite scalar raw sample at the next uniform node.
    /// @return Fitted endpoint value/derivative and exact rounding diagnostics at pre-update index.
    /// @throws std::invalid_argument If the sample is nonfinite.
    /// @throws std::overflow_error If sample count cannot be incremented.
    /// @throws std::runtime_error On detected unsupported arithmetic or unresolved rounding consistency.
    PolynomialEndpointEstimate step(double sample);
    /// @brief Reset with N-1 finite raw prior values, oldest first, keeping the fixed filter settings.
    /// @param history New exact-length finite chronological raw history.
    /// @throws std::invalid_argument On invalid size or values.
    /// @throws std::runtime_error On detected unsupported arithmetic.
    void reset(const std::vector<double>& history);
    /// @brief Reset with constant prior history and sample index zero.
    /// @param initial_sample Finite constant assumed for all prior raw samples.
    /// @throws std::invalid_argument On a nonfinite value.
    /// @throws std::runtime_error On detected unsupported arithmetic.
    void reset_constant(double initial_sample);
    /// @return Complete fixed window length, including the current sample.
    std::size_t window_samples() const noexcept {return options_.window_samples;}
    /// @return Completed sample transitions since initialization/reset.
    std::size_t sample_index() const noexcept {return sample_index_;}
    /// @return Fixed filter options (including sample period) as supplied.
    PolynomialEndpointFilterOptions options() const noexcept {return options_;}
  private:
    struct Weight{double value,slope;};
    struct ConstantHistoryTag{};
    SampledPolynomialEndpointFilter(double initial,const PolynomialEndpointFilterOptions& options,ConstantHistoryTag);
    void initialize_weights();
    void require_ready() const;
    PolynomialEndpointEstimate evaluate(double sample) const;
    PolynomialEndpointFilterOptions options_;
    std::vector<Weight> weights_;
    std::vector<double> history_;
    std::size_t cursor_{0},sample_index_{0};
    double value_denominator_{1.},slope_denominator_{1.};
};

} // namespace control_library
