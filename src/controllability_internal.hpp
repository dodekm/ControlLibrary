#pragma once

#include <control_library/types.hpp>

namespace control_library::detail {

// Callers validate dimensions. Pole placement supplies BlockWidth=1 to retain
// Eigen's matrix-vector dispatch; general state-space analysis uses dynamic blocks.
template <int BlockWidth = Eigen::Dynamic>
Matrix build_controllability_matrix(const Matrix& a, const Matrix& b) {
    const Eigen::Index n = a.rows();
    const auto width = Eigen::fix<BlockWidth>(b.cols());
    Matrix result(n, n * b.cols());
    if (b.cols() == 0)
        return result;
    result.leftCols(width) = b;
    // Each product reads the preceding block and writes a disjoint block.
    for (Eigen::Index k = 1; k < n; ++k)
        result.middleCols(k * b.cols(), width).noalias() =
            a * result.middleCols((k - 1) * b.cols(), width);
    return result;
}

} // namespace control_library::detail
