#pragma once

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <control_library/types.hpp>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace control_library::detail {

// Express a symmetric weight as D * normalized * D. A single global divisor
// could hide an indefinite block or erase a variance in an unrelated unit.
struct PsdScaling {
    Vector diagonal;
    Matrix normalized;
};

inline PsdScaling scale_psd(const Matrix& value, const char* name) {
    Vector diagonal(value.rows());
    for (Eigen::Index i = 0; i < value.rows(); ++i) {
        const double variance = value(i, i);
        // A zero variance implies an exactly zero row and column.
        if (variance < 0 ||
            (variance == 0 && ((value.row(i).array() != 0).any() ||
                               (value.col(i).array() != 0).any()))) {
            throw std::invalid_argument(std::string(name) + " must be positive semidefinite");
        }
        diagonal(i) = variance == 0 ? 1.0 : std::sqrt(variance);
    }
    const Vector inverse = diagonal.cwiseInverse();
    Matrix normalized = inverse.asDiagonal() * value * inverse.asDiagonal();
    normalized.diagonal() = (value.diagonal().array() > 0).cast<double>();
    return {std::move(diagonal), std::move(normalized)};
}

// Return the original maximum entry magnitude for integral rescaling.
inline double validate_positive_semidefinite(const Matrix& value, const char* name) {
    if (value.rows() != value.cols() || !value.allFinite()) {
        throw std::invalid_argument(std::string(name) + " must be a finite square matrix");
    }
    const double scale = value.size() ? value.cwiseAbs().maxCoeff() : 0;
    if (scale == 0) {
        return 0;
    }
    if (value.isDiagonal(0.0)) {
        if ((value.diagonal().array() < 0.0).any()) {
            throw std::invalid_argument(std::string(name) + " must be positive semidefinite");
        }
        return scale;
    }
    const Matrix normalized = scale_psd(value, name).normalized;
    constexpr double tolerance = 1e-10;
    if (!normalized.allFinite() || normalized.cwiseAbs().maxCoeff() > 1 + tolerance) {
        throw std::invalid_argument(std::string(name) + " must be positive semidefinite");
    }
    if ((normalized - normalized.transpose()).cwiseAbs().maxCoeff() > tolerance) {
        throw std::invalid_argument(std::string(name) + " must be symmetric");
    }
    const Matrix symmetric = 0.5 * normalized + 0.5 * normalized.transpose();
    // A successful Cholesky factorization is a cheaper certificate for the
    // common positive-definite case. Keep the spectral path for semidefinite
    // and near-singular inputs, where the tolerance-based contract matters.
    const Eigen::LLT<Matrix> cholesky(symmetric);
    if (cholesky.info() == Eigen::Success) {
        return scale;
    }
    const Eigen::SelfAdjointEigenSolver<Matrix> eig(symmetric, Eigen::EigenvaluesOnly);
    if (eig.info() != Eigen::Success || !eig.eigenvalues().allFinite() ||
        eig.eigenvalues().minCoeff() < -tolerance) {
        throw std::invalid_argument(std::string(name) + " must be positive semidefinite");
    }
    return scale;
}

} // namespace control_library::detail
