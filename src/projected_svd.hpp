#pragma once

#include <control_library/types.hpp>

#include <Eigen/QR>
#include <Eigen/SVD>
#include <limits>
#include <optional>

namespace control_library::detail {

struct ProjectedSvd {
    Vector singular_values;
    Vector projected_observations;
    Matrix right_vectors;
};

inline std::optional<ProjectedSvd>
decompose_tall_design(const Matrix& design, const Eigen::Ref<const Vector>& observations) {
    const Eigen::Index columns = design.cols();
    if (design.rows() / columns < 4)
        return std::nullopt;
    const double scale = design.cwiseAbs().maxCoeff();
    if (scale < std::numeric_limits<double>::min())
        return std::nullopt;

    // For X * P = scale * Q * R, apply the stored reflectors to the
    // observations and take the SVD only of the square triangular factor.
    // The full thin left singular-vector matrix is never formed.
    const Eigen::ColPivHouseholderQR<Matrix> qr(design / scale);
    const Matrix upper = qr.matrixR().topRows(columns).triangularView<Eigen::Upper>();
    const Vector transformed = qr.householderQ().adjoint() * observations;
    if (!transformed.allFinite() || !upper.allFinite())
        return std::nullopt;
    const Eigen::JacobiSVD<Matrix> svd(upper, Eigen::ComputeThinU | Eigen::ComputeThinV);
    if (svd.info() != Eigen::Success)
        return std::nullopt;
    ProjectedSvd decomposition{scale * svd.singularValues(),
                               svd.matrixU().transpose() * transformed.head(columns),
                               qr.colsPermutation() * svd.matrixV()};
    if (!decomposition.singular_values.allFinite() ||
        !decomposition.projected_observations.allFinite())
        return std::nullopt;
    return decomposition;
}

} // namespace control_library::detail
