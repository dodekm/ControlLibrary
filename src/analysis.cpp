#include <control_library/analysis.hpp>

#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {
Matrix ctrb(const Matrix& a, const Matrix& b) {
    const Eigen::Index n = a.rows();
    Matrix result(n, n * b.cols());
    const Eigen::Index width = b.cols();
    if (width == 0)
        return result;
    result.leftCols(width) = b;
    // Adjacent blocks are disjoint. Build only B, AB, ..., A^(n-1) B.
    for (Eigen::Index k = 1; k < n; ++k) {
        result.middleCols(k * width, width).noalias() =
            a * result.middleCols((k - 1) * width, width);
    }
    return result;
}
Matrix obsv(const Matrix& a, const Matrix& c) {
    const Eigen::Index n = a.rows();
    Matrix result(n * c.rows(), n);
    const Eigen::Index height = c.rows();
    if (height == 0)
        return result;
    result.topRows(height) = c;
    for (Eigen::Index k = 1; k < n; ++k) {
        result.middleRows(k * height, height).noalias() =
            result.middleRows((k - 1) * height, height) * a;
    }
    return result;
}
class ResponseWorkspace {
  public:
    ResponseWorkspace(const Matrix& a, const Matrix& b, const Matrix& c, const Matrix& d)
        : state_matrix_(a.cast<Complex>()), input_matrix_(b.cast<Complex>()),
          output_matrix_(c.cast<Complex>()), direct_matrix_(d.cast<Complex>()),
          shifted_state_(a.rows(), a.cols()) {}

    ComplexMatrix evaluate(Complex z) {
        shifted_state_ = -state_matrix_;
        shifted_state_.diagonal().array() += z;
        factorization_.compute(shifted_state_);
        if (!factorization_.isInvertible())
            throw std::runtime_error("frequency response is singular at requested frequency");
        ComplexMatrix result =
            output_matrix_ * factorization_.solve(input_matrix_) + direct_matrix_;
        if (!result.allFinite())
            throw std::overflow_error("frequency response is non-finite");
        return result;
    }

  private:
    ComplexMatrix state_matrix_;
    ComplexMatrix input_matrix_;
    ComplexMatrix output_matrix_;
    ComplexMatrix direct_matrix_;
    ComplexMatrix shifted_state_;
    Eigen::FullPivLU<ComplexMatrix> factorization_;
};

class SchurResponseWorkspace {
  public:
    bool prepare(const Matrix& a, const Matrix& b, const Matrix& c, const Matrix& d) {
        const double norm = a.stableNorm();
        if (!std::isfinite(norm) || norm > std::sqrt(std::numeric_limits<double>::max()) ||
            (norm != 0.0 && norm < std::sqrt(std::numeric_limits<double>::min()))) {
            return false;
        }
        sqrt_size_ = std::sqrt(static_cast<double>(a.rows()));
        roundoff_ = 8.0 * std::numeric_limits<double>::epsilon() * static_cast<double>(a.rows());
        reduction_error_ = roundoff_ * norm;
        if (a.isUpperTriangular(0.0)) {
            shifted_ = -a.cast<Complex>();
            input_ = b.cast<Complex>();
            output_ = c.cast<Complex>();
        } else {
            const Eigen::ComplexSchur<Matrix> schur(a);
            if (schur.info() != Eigen::Success || !schur.matrixT().allFinite() ||
                !schur.matrixU().allFinite()) {
                return false;
            }
            const auto& u = schur.matrixU();
            const double defect = (a.cast<Complex>() * u - u * schur.matrixT()).stableNorm();
            const double orthogonality =
                (u.adjoint() * u - ComplexMatrix::Identity(a.rows(), a.rows())).stableNorm();
            if (!(defect <= 8.0 * roundoff_ * norm && orthogonality <= 8.0 * roundoff_)) {
                return false;
            }
            reduction_error_ += defect + norm * orthogonality;
            shifted_ = -schur.matrixT();
            input_ = u.adjoint() * b.cast<Complex>();
            output_ = c.cast<Complex>() * u;
        }
        diagonal_ = shifted_.diagonal();
        off_diagonal_magnitudes_ = shifted_.cwiseAbs();
        bound_.resize(a.rows());
        direct_ = d.cast<Complex>();
        return input_.allFinite() && output_.allFinite();
    }

    std::optional<ComplexMatrix> evaluate(Complex z) {
        const double magnitude = std::abs(z);
        if (magnitude > std::sqrt(std::numeric_limits<double>::max())) {
            return std::nullopt;
        }
        shifted_.diagonal() = diagonal_.array() + z;
        const double uncertainty = reduction_error_ + roundoff_ * sqrt_size_ * magnitude;
        if (!(uncertainty > 0.0)) {
            return std::nullopt;
        }
        const double limit = 1e-6 / (sqrt_size_ * uncertainty);
        bound_.setOnes();
        // Back substitute on the comparison matrix. Each solved component
        // bounds the corresponding inverse row sum.
        for (Eigen::Index j = diagonal_.size(); j-- > 0;) {
            const double diagonal = std::abs(shifted_(j, j));
            if (diagonal == 0.0) {
                return std::nullopt;
            }
            const double column_bound = bound_(j) / diagonal;
            if (!(column_bound < limit)) {
                return std::nullopt;
            }
            bound_.head(j).noalias() += column_bound * off_diagonal_magnitudes_.col(j).head(j);
        }
        solution_ = input_;
        shifted_.triangularView<Eigen::Upper>().solveInPlace(solution_);
        ComplexMatrix result = direct_;
        result.noalias() += output_ * solution_;
        if (!result.allFinite()) {
            return std::nullopt;
        }
        return result;
    }

  private:
    ComplexMatrix shifted_, input_, output_, direct_, solution_;
    ComplexVector diagonal_;
    Matrix off_diagonal_magnitudes_;
    Vector bound_;
    double sqrt_size_{};
    double roundoff_{};
    double reduction_error_{};
};

ComplexMatrix response(const Matrix& a, const Matrix& b, const Matrix& c, const Matrix& d,
                       Complex z) {
    return ResponseWorkspace(a, b, c, d).evaluate(z);
}

std::vector<ComplexMatrix> response_batch(const Matrix& a, const Matrix& b, const Matrix& c,
                                          const Matrix& d,
                                          const std::vector<Complex>& points) {
    SchurResponseWorkspace schur;
    const bool use_schur = a.rows() >= 8 && points.size() >= 16 && b.cols() && c.rows() &&
                           schur.prepare(a, b, c, d);
    std::optional<ResponseWorkspace> fallback;
    std::vector<ComplexMatrix> result;
    result.reserve(points.size());
    for (const Complex point : points) {
        if (use_schur) {
            if (auto response = schur.evaluate(point)) {
                result.push_back(std::move(*response));
                continue;
            }
        }
        if (!fallback) {
            fallback.emplace(a, b, c, d);
        }
        result.push_back(fallback->evaluate(point));
    }
    return result;
}
} // namespace
RankResult numerical_rank(const Matrix& m, double rel) {
    if (!std::isfinite(rel))
        throw std::invalid_argument("invalid relative_tolerance");
    // A validated model may have no inputs or no outputs. Eigen's JacobiSVD
    // starts with a maximum reduction, which does not admit empty matrices.
    if (m.size() == 0)
        return {0, m.rows(), m.cols(), 0.0};
    const double largest = m.cwiseAbs().maxCoeff<Eigen::PropagateNaN>();
    if (!std::isfinite(largest))
        throw std::invalid_argument("matrix contains non-finite values");
    if (largest == 0.0)
        return {0, m.rows(), m.cols(), 0.0};

    // JacobiSVD rescales its singular values back to the input units. Near
    // the range limits that can overflow or round away a rank distinction.
    // Compare in normalized units there; avoid an extra matrix otherwise.
    using Limits = std::numeric_limits<double>;
    const bool normalize = largest < Limits::min() / Limits::epsilon() ||
                           largest >= Limits::max() / std::sqrt(static_cast<double>(m.size()));
    const double scale = normalize ? largest : 1.0;
    Eigen::JacobiSVD<Matrix> svd;
    if (normalize)
        svd.compute(m / scale);
    else
        svd.compute(m);
    if (svd.info() != Eigen::Success || !svd.singularValues().allFinite())
        throw std::runtime_error("rank singular value decomposition failed");
    const auto& s = svd.singularValues();
    const double relative = rel < 0 ? Limits::epsilon() * std::max(m.rows(), m.cols()) : rel;
    const double threshold = relative * s[0];
    return {(s.array() > threshold).count(), m.rows(), m.cols(), threshold * scale};
}
Matrix controllability_matrix(const ContinuousStateSpace& m) {
    validate(m);
    return ctrb(m.A, m.B);
}
Matrix observability_matrix(const ContinuousStateSpace& m) {
    validate(m);
    return obsv(m.A, m.C);
}
RankResult controllability_rank(const ContinuousStateSpace& m, double r) {
    return numerical_rank(controllability_matrix(m), r);
}
RankResult observability_rank(const ContinuousStateSpace& m, double r) {
    return numerical_rank(observability_matrix(m), r);
}
Matrix controllability_matrix(const DiscreteStateSpace& m) {
    validate(m);
    return ctrb(m.A, m.B);
}
Matrix observability_matrix(const DiscreteStateSpace& m) {
    validate(m);
    return obsv(m.A, m.C);
}
RankResult controllability_rank(const DiscreteStateSpace& m, double r) {
    return numerical_rank(controllability_matrix(m), r);
}
RankResult observability_rank(const DiscreteStateSpace& m, double r) {
    return numerical_rank(observability_matrix(m), r);
}
ComplexMatrix frequency_response(const ContinuousStateSpace& m, double w) {
    validate(m);
    if (!std::isfinite(w))
        throw std::invalid_argument("frequency must be finite");
    return response(m.A, m.B, m.C, m.D, Complex(0.0, w));
}
std::vector<ComplexMatrix> frequency_response(const ContinuousStateSpace& m,
                                              const Vector& frequencies) {
    validate(m);
    if (!frequencies.allFinite())
        throw std::invalid_argument("frequency must be finite");
    if (frequencies.size() == 0)
        return {};
    std::vector<Complex> points;
    points.reserve(static_cast<std::size_t>(frequencies.size()));
    for (Eigen::Index index = 0; index < frequencies.size(); ++index)
        points.emplace_back(0.0, frequencies(index));
    return response_batch(m.A, m.B, m.C, m.D, points);
}
ComplexMatrix frequency_response(const DiscreteStateSpace& m, double w) {
    validate(m);
    if (!std::isfinite(w))
        throw std::invalid_argument("frequency must be finite");
    const double angle = w * m.sample_time;
    if (!std::isfinite(angle))
        throw std::overflow_error("discrete frequency angle is non-finite");
    return response(m.A, m.B, m.C, m.D, std::exp(Complex(0.0, angle)));
}
std::vector<ComplexMatrix> frequency_response(const DiscreteStateSpace& m,
                                              const Vector& frequencies) {
    validate(m);
    if (!frequencies.allFinite())
        throw std::invalid_argument("frequency must be finite");
    if (frequencies.size() == 0)
        return {};
    std::vector<Complex> points;
    points.reserve(static_cast<std::size_t>(frequencies.size()));
    for (Eigen::Index index = 0; index < frequencies.size(); ++index) {
        const double angle = frequencies(index) * m.sample_time;
        if (!std::isfinite(angle))
            throw std::overflow_error("discrete frequency angle is non-finite");
        points.push_back(std::exp(Complex(0.0, angle)));
    }
    return response_batch(m.A, m.B, m.C, m.D, points);
}
} // namespace control_library
