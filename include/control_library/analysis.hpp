/// @file
/// @brief Linear-system rank tests and frequency response.
/// @ingroup cl_modeling

#pragma once

#include <control_library/modeling.hpp>

#include <complex>
#include <vector>

namespace control_library {

/// @brief Numerical rank and its absolute singular-value threshold.
struct RankResult {
    /// @brief Number of singular values strictly above the threshold.
    Eigen::Index rank{0};
    /// @brief Row count of the analyzed matrix.
    Eigen::Index rows{0};
    /// @brief Column count of the analyzed matrix.
    Eigen::Index columns{0};
    /// @brief Absolute threshold in input-matrix units, rounded to binary64 (may be
    /// infinite when the analytic Kalman singular magnitudes exceed its range).
    double tolerance{0.0};
};
/// @brief Estimate matrix rank from singular values. Exactly one nonzero per row and
/// column admits direct absolute singular values without numerical SVD.
/// For other dimensions than 2-by-2, disjoint supports of all rows or all
/// columns give orthogonal vectors and singular magnitudes equal to their
/// norms. Strict comparisons of represented squared energies avoid rounded
/// norm ties and loss of nonzero directions; the absolute threshold is an
/// estimated norm-times-multiplier diagnostic, rounded to binary64.
/// Real 2-by-2 matrices additionally use an exact strict relative-rank
/// comparison in the original represented coefficients (determinant and
/// Frobenius energy); their positive absolute threshold diagnostic remains
/// based on the computed largest singular value.
/// @param matrix Finite real matrix. Empty matrices have rank zero.
/// @param relative_tolerance Multiplier of the largest singular value. A negative value selects
/// machine epsilon times the larger matrix dimension.
/// @return Numerical rank and rounded absolute threshold. Comparisons before rounding
/// the multiplier may distinguish a singular value equal to the reported threshold.
/// @throws std::invalid_argument If the matrix or tolerance contains nonfinite values.
RankResult numerical_rank(const Matrix& matrix, double relative_tolerance = -1.0);
/// @brief Form the continuous-time controllability matrix.
/// @param model State-space model with n states.
/// @return Horizontally stacked blocks B, AB, through A^(n-1)B.
Matrix controllability_matrix(const ContinuousStateSpace& model);
/// @brief Form the continuous-time observability matrix.
/// @param model State-space model with n states.
/// @return Vertically stacked blocks C, CA, through CA^(n-1).
Matrix observability_matrix(const ContinuousStateSpace& model);
/// @brief Estimate the rank of the continuous-time controllability matrix.
/// @note Exactly diagonal dynamics and disjoint input supports admit analytic
/// row singular magnitudes, so the rank need not form out-of-range powers.
/// @param model State-space model.
/// @param relative_tolerance Threshold multiplier interpreted by numerical_rank().
/// @return Rank n means full state controllability at the selected tolerance.
RankResult controllability_rank(const ContinuousStateSpace& model,
                                double relative_tolerance = -1.0);
/// @brief Estimate the rank of the continuous-time observability matrix.
/// @note The separated analytic rank shortcut is used for exactly diagonal
/// dynamics with disjoint output supports, by transposing the Kalman matrix.
/// @param model State-space model.
/// @param relative_tolerance Threshold multiplier interpreted by numerical_rank().
/// @return Rank n means full state observability at the selected tolerance.
RankResult observability_rank(const ContinuousStateSpace& model, double relative_tolerance = -1.0);
/// @brief Form the discrete-time controllability matrix.
/// @param model State-space model with n states.
/// @return Horizontally stacked blocks B, AB, through A^(n-1)B.
Matrix controllability_matrix(const DiscreteStateSpace& model);
/// @brief Form the discrete-time observability matrix.
/// @param model State-space model with n states.
/// @return Vertically stacked blocks C, CA, through CA^(n-1).
Matrix observability_matrix(const DiscreteStateSpace& model);
/// @brief Estimate the rank of the discrete-time controllability matrix.
/// @note Uses the same separated diagonal/disjoint-input rank shortcut.
/// @param model State-space model.
/// @param relative_tolerance Threshold multiplier interpreted by numerical_rank().
/// @return Rank n means full state controllability at the selected tolerance.
RankResult controllability_rank(const DiscreteStateSpace& model, double relative_tolerance = -1.0);
/// @brief Estimate the rank of the discrete-time observability matrix.
/// @note Uses the same separated diagonal/disjoint-output rank shortcut.
/// @param model State-space model.
/// @param relative_tolerance Threshold multiplier interpreted by numerical_rank().
/// @return Rank n means full state observability at the selected tolerance.
RankResult observability_rank(const DiscreteStateSpace& model, double relative_tolerance = -1.0);

/// @brief Double-precision complex scalar.
using Complex = std::complex<double>;
/// @brief Dynamically sized dense complex matrix.
using ComplexMatrix = Eigen::MatrixXcd;
/// @brief Dynamically sized dense complex column vector.
using ComplexVector = Eigen::VectorXcd;
/// @brief Evaluate the continuous transfer matrix `C(jwI - A)^(-1)B + D`.
/// @note For diagonal responses, cancellation-sensitive or exceptional-range
/// output components use exact products of represented scalar/complex reciprocal
/// components and physical gains before final rounding. This does not certify
/// arbitrary cancellation of distinct non-binary rational modal gains.
/// @param model Continuous-time state-space model.
/// @param angular_frequency Angular frequency w in rad/s.
/// @return Complex matrix with one row per output and one column per input.
/// @throws std::runtime_error If the shifted state matrix is numerically singular or the result
/// overflows.
ComplexMatrix frequency_response(const ContinuousStateSpace& model, double angular_frequency);
/// @brief Evaluate a continuous transfer matrix at several angular frequencies.
/// @param model Continuous-time state-space model.
/// @param angular_frequencies Frequencies in rad/s; results preserve their input order.
/// @return One complex output-by-input transfer matrix per requested frequency.
/// @throws std::invalid_argument If any frequency is non-finite.
/// @throws std::runtime_error If any shifted state matrix is numerically singular.
/// @throws std::overflow_error If any response is non-finite.
std::vector<ComplexMatrix> frequency_response(const ContinuousStateSpace& model,
                                              const Vector& angular_frequencies);
/// @brief Evaluate the discrete transfer matrix `C(zI - A)^(-1)B + D` at `z = exp(jwTs)`.
/// @param model Discrete-time state-space model with sample period Ts in seconds.
/// @param angular_frequency Angular frequency w in rad/s. Values outside the Nyquist interval are
/// evaluated periodically, using the finite represented angle product and its
/// fused multiplication residual separately to avoid losing the off-band phase.
/// The established in-band and explicit represented Nyquist endpoints are unchanged.
/// @return Complex matrix with one row per output and one column per input.
/// @throws std::runtime_error If the shifted state matrix is numerically singular or the evaluation
/// overflows.
ComplexMatrix frequency_response(const DiscreteStateSpace& model, double angular_frequency);
/// @brief Evaluate a discrete transfer matrix at several angular frequencies.
/// @param model Discrete-time state-space model with sample period Ts in seconds.
/// @param angular_frequencies Frequencies in rad/s; values outside the Nyquist interval are
/// evaluated periodically using the same scalar angle-product residual path,
/// and results preserve their input order.
/// @return One complex output-by-input transfer matrix per requested frequency.
/// @throws std::invalid_argument If any frequency is non-finite.
/// @throws std::overflow_error If a frequency angle or response is non-finite.
/// @throws std::runtime_error If any shifted state matrix is numerically singular.
std::vector<ComplexMatrix> frequency_response(const DiscreteStateSpace& model,
                                              const Vector& angular_frequencies);

}
