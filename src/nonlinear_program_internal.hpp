#pragma once

#include <control_library/nonlinear_program.hpp>

#include <Eigen/SparseCore>
#include <functional>

namespace control_library::detail {

using SparseConstraintJacobian = Eigen::SparseMatrix<double, Eigen::RowMajor, Eigen::Index>;
struct SparseConstraintEvaluation {
    Vector value;
    SparseConstraintJacobian jacobian;
};
using SparseConstraintCallback = std::function<SparseConstraintEvaluation(const Vector&)>;

// Original row order. These signs seed only the first working-set prediction.
struct NonlinearActiveHint {
    const Vector& constraints;
    const Vector& variables;
};

// Original multiple-shooting row and decision order. Defect and path rows
// use adjacent states and the input from their own interval.
struct ShootingQpLayout {
    Eigen::Index states, inputs, intervals, path_rows;
    Eigen::Index terminal_rows{}, rate_stages{};
};

// Store diagonal and lower off-diagonal blocks of a block-tridiagonal
// curvature matrix from left to right. Each block has diagonal.rows() rows.
struct NonlinearBandedCurvature {
    Matrix diagonal;
    Matrix lower;

    Matrix dense() const {
        const Eigen::Index width = diagonal.rows();
        const Eigen::Index size = diagonal.cols();
        Matrix result = Matrix::Zero(size, size);
        for (Eigen::Index offset = 0; offset < size; offset += width) {
            result.block(offset, offset, width, width) = diagonal.middleCols(offset, width);
            if (offset + width < size) {
                const auto block = lower.middleCols(offset, width);
                result.block(offset + width, offset, width, width) = block;
                result.block(offset, offset + width, width, width) = block.transpose();
            }
        }
        return result;
    }
};

NonlinearProgramResult solve_nonlinear_program_with_hint(
    const NonlinearProgram& problem, const Vector& initial, const NonlinearProgramOptions& options,
    const NonlinearActiveHint* first_hint, const NonlinearBandedCurvature* initial_curvature = nullptr,
    const ShootingQpLayout* shooting_layout = nullptr,
    const SparseConstraintCallback* sparse_constraints = nullptr);

} // namespace control_library::detail
