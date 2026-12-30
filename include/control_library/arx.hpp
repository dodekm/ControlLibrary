/// @file
/// @brief Multi-input, single-output autoregressive models with exogenous inputs.
/// @ingroup cl_identification
#pragma once

#include <control_library/modeling.hpp>

#include <string>
#include <vector>

namespace control_library {

/// @brief Tap count and delay for one input channel.
struct ArxInput {
    /// @brief Positive number of fitted input coefficients.
    Eigen::Index taps{1};
    /// @brief Nonnegative delay in samples. Zero allows direct feedthrough.
    Eigen::Index delay{1};
};

/// @brief Orders and sample time of an ARX model.
struct ArxStructure {
    /// @brief Number of lagged outputs, starting at lag one.
    Eigen::Index output_order{};
    /// @brief Input specifications in channel order.
    std::vector<ArxInput> inputs;
    /// @brief Positive sampling interval.
    double sample_time{1.0};
};

/// @brief ARX model with the sign convention @f$y_k=\sum_{i=1}^{n_a}a_i y_{k-i}+\sum_j\sum_\ell b_{j,\ell}u_{j,k-d_j-\ell}@f$.
/// Remove operating-point offsets from the records externally.
struct ArxModel {
    /// @brief Orders, delays and sample period used to interpret the coefficients.
    ArxStructure structure;
    /// @brief Output coefficients first, then each input channel’s coefficients from most recent to oldest.
    Vector coefficients;
};

/// @brief Regularization and rank settings for identifying an ARX model.
struct ArxFitOptions {
    /// @brief Nonnegative multiplier on the squared coefficient norm added to the squared prediction error.
    double ridge{};
    /// @brief Threshold relative to the largest singular value of the unregularized design matrix.
    double relative_rank_tolerance{1e-10};
};

/// @brief Fitted ARX model and raw regressor diagnostics.
struct ArxFitResult {
    /// @brief Model with the fitted coefficients.
    ArxModel model;
    /// @brief Zero-based first usable sample index.
    Eigen::Index history{};
    /// @brief Measured output minus one-step prediction for usable samples.
    Vector residual;
    /// @brief Singular values of the unregularized regressor in descending order.
    Vector singular_values;
    /// @brief Numerical rank of the unregularized regressor matrix.
    Eigen::Index rank{};
    /// @brief Fit status. Positive ridge can yield success even with deficient unregularized rank.
    NumericalStatus status{NumericalStatus::success};
    /// @brief Diagnostic text when the unregularized fit is rank deficient.
    std::string message;
    /// @brief Report successful completion.
    /// @return True when this operation has success status.
    bool complete() const noexcept {
        return status == NumericalStatus::success;
    }
    /// @brief Check whether all coefficient directions are resolved by the unregularized regressor.
    /// @return True when the unregularized design has full column rank.
    bool full_column_rank() const noexcept {
        return rank > 0 && rank == model.coefficients.size();
    }
};

/// @brief Fit coefficients to one-step prediction errors on uniformly sampled data.
/// For zero ridge, a deficient fit returns a truncated minimum-norm estimate
/// and a numerical failure status. Positive ridge leaves the reported raw rank unchanged.
/// Exactly zero-regressor observations contribute constant objective terms,
/// preserved in the residual but excluded from both SVD/QR right-hand side projections.
/// An extreme, exactly row-disjoint lag design may recover independent singular
/// modes and scalar ridge coefficients in original physical units.
/// @param structure Output order and per-channel input orders and delays.
/// @param inputs One column per sample and one row per input channel.
/// @param outputs Scalar output record aligned with the input columns.
/// @param options Ridge and rank settings.
/// @return Fitted model and diagnostics.
/// @throws std::invalid_argument If the record, structure or settings are invalid.
ArxFitResult fit_arx(const ArxStructure& structure, const Matrix& inputs, const Vector& outputs,
                     const ArxFitOptions& options = {});

/// @brief Predict each usable sample from measured output history and recorded inputs.
/// @param model ARX structure and coefficients.
/// @param inputs Input columns for all samples.
/// @param outputs Measured scalar output for all samples.
/// @return Predictions for samples [H, N), where H is the largest lag among the output order and input delay plus taps minus one.
/// Severe product cancellation and range loss trigger an exact-product reduction.
/// @throws std::runtime_error If a prediction is not representable as a finite double.
Vector predict_arx_one_step(const ArxModel& model, const Matrix& inputs, const Vector& outputs);
/// @brief Generate a free-running scalar output sequence.
/// @param model ARX structure and coefficients.
/// @param inputs Input columns for all samples.
/// @param output_prefix Measured or chosen prefix [0, H) for the largest required lag H.
/// @return Predictions for samples [H, N), using previous predictions after the prefix.
/// Each recursive sample uses the same guarded accumulation as one-step prediction.
/// @throws std::runtime_error If a prediction is not representable as a finite double.
Vector simulate_arx(const ArxModel& model, const Matrix& inputs, const Vector& output_prefix);

/// @brief Build a zero-state equivalent discrete state-space realization.
/// The realization can contain redundant states. A static gain uses one dummy state.
/// @param model ARX structure and coefficients.
/// @param max_states Maximum allowed number of states for the dense realization.
/// @return Discrete realization with the sample period of the ARX model.
/// @throws std::invalid_argument If the model or state budget is invalid.
/// @throws std::runtime_error If a realization coefficient is not representable as a finite double.
DiscreteStateSpace arx_state_space(const ArxModel& model, Eigen::Index max_states = 256);

} // namespace control_library
