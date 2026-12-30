#pragma once

#include <control_library/types.hpp>

#include <algorithm>
#include <cmath>

namespace control_library::detail {

// Balance the actual closed-loop matrix by exact radix-two diagonal
// similarities. In a controller canonical realization the coefficient range
// can be many decades even for well-separated moderate poles. Keep the
// original matrix if a candidate scaling would change or lose information.
inline Matrix balanced_pole_matrix(const Matrix& original) {
    Matrix matrix = original;
    const Eigen::Index n = matrix.rows();
    for (int sweep = 0; sweep < 16; ++sweep) {
        bool changed = false;
        for (Eigen::Index i = 0; i < n; ++i) {
            double row = 0.0, col = 0.0;
            for (Eigen::Index j = 0; j < n; ++j) {
                if (i == j)
                    continue;
                row = std::max(row, std::abs(matrix(i, j)));
                col = std::max(col, std::abs(matrix(j, i)));
            }
            if (row == 0.0 || col == 0.0)
                continue;
            const int shift = (std::ilogb(row) - std::ilogb(col)) / 2;
            if (shift == 0)
                continue;
            if (std::max(std::scalbn(row, -shift), std::scalbn(col, shift)) >=
                0.95 * std::max(row, col))
                continue;
            bool reversible = true;
            for (Eigen::Index j = 0; j < n; ++j) {
                if (i == j)
                    continue;
                const double r = std::scalbn(matrix(i, j), -shift);
                const double c = std::scalbn(matrix(j, i), shift);
                if (!std::isfinite(r) || !std::isfinite(c) ||
                    std::scalbn(r, shift) != matrix(i, j) ||
                    std::scalbn(c, -shift) != matrix(j, i)) {
                    reversible = false;
                    break;
                }
            }
            if (!reversible)
                return original;
            for (Eigen::Index j = 0; j < n; ++j) {
                if (i == j)
                    continue;
                matrix(i, j) = std::scalbn(matrix(i, j), -shift);
                matrix(j, i) = std::scalbn(matrix(j, i), shift);
            }
            changed = true;
        }
        if (!changed)
            break;
    }
    return matrix;
}

} // namespace control_library::detail
