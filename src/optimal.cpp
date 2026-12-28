#include <control_library/optimal.hpp>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

namespace control_library {
namespace {
void check_cost(const Matrix& M, Eigen::Index n, const char* name) {
    if (M.rows() != n || M.cols() != n || !M.allFinite() ||
        (n && (M - M.transpose()).cwiseAbs().maxCoeff() > 1e-10 * M.cwiseAbs().maxCoeff()))
        throw std::invalid_argument(std::string(name) + " must be finite symmetric n-by-n");
}
Matrix sym(const Matrix& M) {
    return 0.5 * M + 0.5 * M.transpose();
}

void symmetrize_in_place(Matrix& value) {
    for (Eigen::Index j = 0; j < value.cols(); ++j) {
        for (Eigen::Index i = 0; i < j; ++i) {
            const double mean = 0.5 * value(i, j) + 0.5 * value(j, i);
            value(i, j) = mean;
            value(j, i) = mean;
        }
    }
}
// Linear terms for tracking. The value gradient s is propagated in place.
struct AffineStage {
    const Vector& c;
    const Vector& q;
    const Vector& r;
    Vector& s;
    Vector& offset;
};

struct RiccatiWorkspace {
    Eigen::Index states{-1};
    Eigen::Index inputs{-1};
    Matrix Btp;
    Matrix control_hessian;
    Matrix gain_rhs;
    Matrix closed_loop;
    Matrix cross_gain;
    Matrix state_closed_loop;
    Matrix input_gain;
    Vector affine_rhs;
    Eigen::LLT<Matrix> factor;

    void prepare(Eigen::Index state_dimension, Eigen::Index input_dimension) {
        if (states == state_dimension && inputs == input_dimension) {
            return;
        }
        states = state_dimension;
        inputs = input_dimension;
        Btp.resize(inputs, states);
        control_hessian.resize(inputs, inputs);
        gain_rhs.resize(inputs, states);
        closed_loop.resize(states, states);
        cross_gain.resize(states, states);
        state_closed_loop.resize(states, states);
        input_gain.resize(inputs, states);
        affine_rhs.resize(inputs);
    }
};

Matrix riccati_step(const Matrix& A, const Matrix& B, const Matrix& Q, const Matrix& R,
                    const Matrix& N, const Matrix& P, Matrix& K, RiccatiWorkspace& workspace,
                    const AffineStage* affine = nullptr) {
    const Eigen::Index states = A.rows();
    const Eigen::Index inputs = B.cols();
    workspace.prepare(states, inputs);
    workspace.Btp.noalias() = B.transpose() * P;
    workspace.control_hessian = R;
    workspace.control_hessian.noalias() += workspace.Btp * B;
    if (!workspace.control_hessian.allFinite())
        throw std::runtime_error("nonfinite Riccati control Hessian");
    workspace.factor.compute(workspace.control_hessian);
    if (workspace.factor.info() != Eigen::Success)
        throw std::runtime_error("R+B'PB is not positive definite");
    workspace.gain_rhs.noalias() = workspace.Btp * A;
    workspace.gain_rhs += N.transpose();
    K.resize(inputs, states);
    K = workspace.gain_rhs;
    workspace.factor.solveInPlace(K);

    // Evaluate the cost on the minimizing policy instead of subtracting
    // nearly equal O(P) terms when the terminal penalty dominates R.
    workspace.closed_loop.noalias() = A - B * K;
    workspace.cross_gain.noalias() = N * K;
    workspace.state_closed_loop.noalias() = P * workspace.closed_loop;
    workspace.input_gain.noalias() = R * K;
    Matrix value = Q;
    value.noalias() += workspace.closed_loop.transpose() * workspace.state_closed_loop;
    value.noalias() += K.transpose() * workspace.input_gain;
    for (Eigen::Index j = 0; j < states; ++j) {
        for (Eigen::Index i = 0; i < states; ++i) {
            value(i, j) -= workspace.cross_gain(i, j) + workspace.cross_gain(j, i);
        }
    }
    for (Eigen::Index j = 0; j < states; ++j) {
        for (Eigen::Index i = 0; i < j; ++i) {
            const double mean = 0.5 * value(i, j) + 0.5 * value(j, i);
            value(i, j) = mean;
            value(j, i) = mean;
        }
    }
    if (!K.allFinite() || !value.allFinite())
        throw std::runtime_error("nonfinite Riccati gain or value");
    if (affine) {
        const auto& [c, q, r, s, d] = *affine;
        const Vector next = P * c + s;
        workspace.affine_rhs.noalias() = B.transpose() * next;
        workspace.affine_rhs += r;
        d.resize(inputs);
        d = workspace.affine_rhs;
        workspace.factor.solveInPlace(d);
        s = q - N * d + K.transpose() * (R * d - r) +
            workspace.closed_loop.transpose() * (next - workspace.Btp.transpose() * d);
        if (!d.allFinite() || !s.allFinite())
            throw std::runtime_error("nonfinite Riccati tracking term");
    }
    return value;
}

bool gershgorin_stable(const Matrix& A, bool discrete) {
    const double limit = discrete ? 1.0 - 1e-10 : -1e-10;
    for (Eigen::Index i = 0; i < A.rows(); ++i) {
        double radius = 0.0;
        for (Eigen::Index j = 0; j < A.cols(); ++j) {
            if (i != j) {
                radius += std::abs(A(i, j));
            }
        }
        const double bound = discrete ? std::abs(A(i, i)) + radius : A(i, i) + radius;
        if (!(bound < limit)) {
            return false;
        }
    }
    return true;
}

bool has_uncontrollable_unstable_mode(const Matrix& A, const Matrix& B, bool discrete) {
    if (gershgorin_stable(A, discrete)) {
        return false;
    }

    Eigen::ComplexEigenSolver<Matrix> eig(A, false);
    if (eig.info() != Eigen::Success)
        return true;
    using CMatrix = Eigen::MatrixXcd;
    for (Eigen::Index i = 0; i < eig.eigenvalues().size(); ++i) {
        const auto lam = eig.eigenvalues()(i);
        if (discrete ? std::abs(lam) < 1.0 - 1e-10 : lam.real() < -1e-10)
            continue;
        CMatrix pbh(A.rows(), A.cols() + B.cols());
        pbh.leftCols(A.cols()) =
            lam * CMatrix::Identity(A.rows(), A.cols()) - A.cast<std::complex<double>>();
        pbh.rightCols(B.cols()) = B.cast<std::complex<double>>();
        Eigen::JacobiSVD<CMatrix> svd(pbh);
        if (svd.rank() < A.rows())
            return true;
    }
    return false;
}

using SquareSvd = Eigen::JacobiSVD<Matrix, Eigen::NoQRPreconditioner>;

std::optional<Matrix> care_graph(const Matrix& basis) {
    const auto upper = basis.topRows(basis.cols());
    const auto lower = basis.bottomRows(basis.cols());
    const SquareSvd svd(upper);
    const auto& singular = svd.singularValues();
    if (svd.info() != Eigen::Success ||
        !(singular(singular.size() - 1) > 1e-12 * singular(0))) {
        return std::nullopt;
    }
    Matrix value = upper.transpose().fullPivLu().solve(lower.transpose()).transpose();
    if (!value.allFinite()) {
        return std::nullopt;
    }
    symmetrize_in_place(value);
    return value;
}

std::optional<Matrix> stable_eigenvector_basis(const Eigen::EigenSolver<Matrix>& eigen,
                                              Eigen::Index n) {
    const auto values = eigen.eigenvalues();
    const auto& pseudo_vectors = eigen.pseudoEigenvectors();
    Matrix basis(2 * n, n);
    Eigen::Index column = 0;
    for (Eigen::Index i = 0; i < values.size();) {
        const Eigen::Index block_size = values(i).imag() == 0.0 ? 1 : 2;
        if (values(i).real() < 0.0) {
            const auto block = pseudo_vectors.middleCols(i, block_size);
            const double norm = block.stableNorm();
            if (!(std::isfinite(norm) && norm > 0.0)) {
                return std::nullopt;
            }
            // The real/imaginary pair with this normalization is a unitary
            // change of basis from the two normalized conjugate eigenvectors.
            basis.middleCols(column, block_size) = (block / norm) *
                                                   std::sqrt(static_cast<double>(block_size));
            column += block_size;
        }
        i += block_size;
    }
    return basis;
}

// The stable projector remains defined for defective eigenvalues. The
// inverse in the scaled matrix-sign iteration is applied by factorization.
std::optional<Matrix> stable_sign_basis(const Matrix& hamiltonian, Eigen::Index n) {
    const Matrix identity = Matrix::Identity(2 * n, 2 * n);
    Matrix current = hamiltonian / hamiltonian.cwiseAbs().maxCoeff();
    const double tolerance = 64.0 * std::numeric_limits<double>::epsilon() *
                             static_cast<double>(identity.rows());
    for (int iteration = 0; iteration < 40; ++iteration) {
        const Eigen::FullPivLU<Matrix> factor(current);
        if (!factor.isInvertible()) {
            return std::nullopt;
        }
        const Matrix inverse = factor.solve(identity);
        const double scale = std::sqrt(inverse.stableNorm()) / std::sqrt(current.stableNorm());
        if (!(std::isfinite(scale) && scale > 0.0)) {
            return std::nullopt;
        }
        Matrix next = (0.5 * scale) * current + (0.5 / scale) * inverse;
        const double magnitude = next.stableNorm();
        const double change = (next - current).stableNorm();
        if (!std::isfinite(magnitude) || !std::isfinite(change)) {
            return std::nullopt;
        }
        current.swap(next);
        if (change <= tolerance * magnitude) {
            const double involution = (current * current - identity).stableNorm();
            if (!std::isfinite(involution) || involution / magnitude / magnitude > tolerance) {
                return std::nullopt;
            }
            const Matrix projector = 0.5 * identity - 0.5 * current;
            const SquareSvd span(projector, Eigen::ComputeFullU);
            const auto& singular = span.singularValues();
            if (span.info() != Eigen::Success || singular(n - 1) <= 1e-10 * singular(0) ||
                singular(n) > 1e-10 * singular(0)) {
                return std::nullopt;
            }
            const Matrix basis = span.matrixU().leftCols(n);
            const Matrix image = hamiltonian * basis;
            const double defect = (image - basis * (basis.transpose() * image)).stableNorm();
            if (!std::isfinite(defect) || defect > 1e-10 * image.stableNorm()) {
                return std::nullopt;
            }
            return basis;
        }
    }
    return std::nullopt;
}

LqrResult verify_care(Matrix value, const ContinuousStateSpace& model, const Matrix& Q,
                      const Matrix& cross, const Eigen::LLT<Matrix>& input_factor,
                      double separation) {
    LqrResult out;
    out.separation = separation;
    out.P = std::move(value);
    out.K = input_factor.solve(model.B.transpose() * out.P + cross.transpose());
    out.iterations = 1;
    const Matrix state_term = out.P * model.A;
    const Matrix input_term = out.P * model.B + cross;
    const Matrix error = state_term.transpose() + state_term - input_term * out.K + Q;
    const double scale = 2.0 * state_term.stableNorm() + input_term.stableNorm() * out.K.stableNorm() +
                         Q.stableNorm();
    out.residual = error.stableNorm() / std::max(1.0, scale);
    if (!out.K.allFinite() || !std::isfinite(scale) || !std::isfinite(out.residual) ||
        out.residual > 1e-7) {
        out.status = NumericalStatus::numerical_failure;
        out.message = "CARE residual exceeds acceptance tolerance";
        return out;
    }
    const Matrix closed_loop = model.A - model.B * out.K;
    if (!gershgorin_stable(closed_loop, false)) {
        const Eigen::EigenSolver<Matrix> closed(closed_loop, false);
        if (closed.info() != Eigen::Success) {
            out.status = NumericalStatus::numerical_failure;
            out.message = "closed-loop eigenvalue computation failed";
            return out;
        }
        if ((closed.eigenvalues().real().array() >= -1e-10).any()) {
            out.status = NumericalStatus::infeasible;
            out.message = "CARE solution does not stabilize the continuous closed loop";
            return out;
        }
    }
    out.status = NumericalStatus::success;
    out.message = "Hamiltonian stable-subspace CARE solution";
    return out;
}
} // namespace

FiniteHorizonLqrResult finite_horizon_dlqr(const DiscreteStateSpace& m, const Matrix& Q,
                                           const Matrix& R, const Matrix& Qf, Eigen::Index horizon,
                                           const Matrix& cross) {
    validate(m);
    const auto n = m.A.rows(), p = m.B.cols();
    check_cost(Q, n, "Q");
    check_cost(Qf, n, "terminal cost");
    check_cost(R, p, "R");
    Matrix N = cross.size() ? cross : Matrix::Zero(n, p);
    if (N.rows() != n || N.cols() != p || !N.allFinite())
        throw std::invalid_argument("N must be finite n-by-m");
    if (horizon < 0)
        throw std::invalid_argument("horizon must be nonnegative");
    FiniteHorizonLqrResult out;
    out.K.resize(static_cast<size_t>(horizon));
    out.P.resize(static_cast<size_t>(horizon + 1));
    out.P[static_cast<size_t>(horizon)] = Qf;
    RiccatiWorkspace workspace;
    for (Eigen::Index k = horizon; k-- > 0;)
        out.P[static_cast<size_t>(k)] = riccati_step(
            m.A, m.B, Q, R, N, out.P[static_cast<size_t>(k + 1)], out.K[static_cast<size_t>(k)],
            workspace);
    return out;
}

FiniteHorizonLqrResult finite_horizon_tracking_lqr(const FiniteHorizonTrackingProblem& p) {
    const Eigen::Index horizon = static_cast<Eigen::Index>(p.A.size());
    if (p.B.size() != p.A.size() || p.Q.size() != p.A.size() || p.R.size() != p.A.size())
        throw std::invalid_argument("A, B, Q, and R must have equal horizon length");
    const auto optional_length = [horizon](size_t n) {
        return n == 0 || n == static_cast<size_t>(horizon);
    };
    if (!optional_length(p.N.size()) || !optional_length(p.affine.size()) ||
        !optional_length(p.state_reference.size()) || !optional_length(p.input_reference.size()))
        throw std::invalid_argument(
            "optional tracking arrays must be empty or have horizon length");
    if (horizon == 0) {
        if (p.terminal_cost.rows() == 0 || p.terminal_cost.rows() != p.terminal_cost.cols())
            throw std::invalid_argument("terminal cost must be square and nonempty");
    }
    const Eigen::Index n = p.terminal_cost.rows();
    if (n <= 0)
        throw std::invalid_argument("terminal cost must be nonempty");
    check_cost(p.terminal_cost, n, "terminal cost");
    Vector xN = p.terminal_state_reference.size() ? p.terminal_state_reference : Vector::Zero(n);
    if (xN.size() != n || !xN.allFinite())
        throw std::invalid_argument("terminal reference must be finite n-vector");
    FiniteHorizonLqrResult out;
    out.K.resize(static_cast<size_t>(horizon));
    out.feedforward.resize(static_cast<size_t>(horizon));
    out.P.resize(static_cast<size_t>(horizon + 1));
    out.P.back() = p.terminal_cost;
    Vector s = -p.terminal_cost * xN;
    RiccatiWorkspace workspace;
    for (Eigen::Index k = horizon; k-- > 0;) {
        const Matrix& A = p.A[static_cast<size_t>(k)];
        const Matrix& B = p.B[static_cast<size_t>(k)];
        if (A.rows() != n || A.cols() != n || B.rows() != n || B.cols() == 0 || !A.allFinite() ||
            !B.allFinite())
            throw std::invalid_argument("stage A/B dimensions or values are invalid");
        const Eigen::Index m = B.cols();
        check_cost(p.Q[static_cast<size_t>(k)], n, "stage Q");
        check_cost(p.R[static_cast<size_t>(k)], m, "stage R");
        Matrix N = p.N.empty() ? Matrix::Zero(n, m) : p.N[static_cast<size_t>(k)];
        if (N.rows() != n || N.cols() != m || !N.allFinite())
            throw std::invalid_argument("stage N must be finite n-by-m");
        Vector c = p.affine.empty() ? Vector::Zero(n) : p.affine[static_cast<size_t>(k)];
        Vector xr =
            p.state_reference.empty() ? Vector::Zero(n) : p.state_reference[static_cast<size_t>(k)];
        Vector ur =
            p.input_reference.empty() ? Vector::Zero(m) : p.input_reference[static_cast<size_t>(k)];
        if (c.size() != n || xr.size() != n || ur.size() != m || !c.allFinite() ||
            !xr.allFinite() || !ur.allFinite())
            throw std::invalid_argument(
                "stage affine term or references have invalid dimensions or values");
        const auto i = static_cast<size_t>(k);
        const Vector q = -p.Q[i] * xr - N * ur;
        const Vector r = -N.transpose() * xr - p.R[i] * ur;
        const AffineStage affine{c, q, r, s, out.feedforward[i]};
        out.P[i] = riccati_step(A, B, p.Q[i], p.R[i], N, out.P[i + 1], out.K[i], workspace,
                                &affine);
    }
    return out;
}

ContinuousFiniteHorizonLqrResult finite_horizon_clqr(const ContinuousStateSpace& m, const Matrix& Q,
                                                     const Matrix& R, const Matrix& Qf, double T,
                                                     Eigen::Index steps, const Matrix& cross) {
    validate(m);
    const auto n = m.A.rows(), p = m.B.cols();
    check_cost(Q, n, "Q");
    check_cost(Qf, n, "terminal cost");
    check_cost(R, p, "R");
    Matrix N = cross.size() ? cross : Matrix::Zero(n, p);
    if (N.rows() != n || N.cols() != p || !N.allFinite())
        throw std::invalid_argument("N must be finite n-by-m");
    if (!(T > 0.0) || !std::isfinite(T) || steps <= 0)
        throw std::invalid_argument("terminal_time and steps must be positive");
    const double h = T / static_cast<double>(steps);
    if (steps == std::numeric_limits<Eigen::Index>::max() || h == 0.0)
        throw std::invalid_argument("continuous Riccati time grid is not representable");
    Eigen::LLT<Matrix> llt(R);
    if (llt.info() != Eigen::Success)
        throw std::invalid_argument("R must be positive definite");
    const Matrix whitened_B = llt.matrixL().solve(m.B.transpose());
    const Matrix whitened_N = llt.matrixL().solve(N.transpose());
    const Matrix Abar = m.A - whitened_B.transpose() * whitened_N;
    Matrix Qbar = Q - whitened_N.transpose() * whitened_N;
    if (!Abar.allFinite() || !Qbar.allFinite())
        throw std::runtime_error("continuous Riccati cost completion is nonfinite");
    symmetrize_in_place(Qbar);

    // Keep at most n rows in the quadratic factor for wide input matrices.
    // Scale columns before QR so unrelated state units do not share a divisor.
    Matrix compressed;
    if (p > n) {
        const Vector scales = whitened_B.cwiseAbs().colwise().maxCoeff().transpose();
        Matrix scaled = whitened_B;
        for (Eigen::Index j = 0; j < n; ++j) {
            if (scales(j) != 0.0)
                scaled.col(j) /= scales(j);
        }
        const Eigen::HouseholderQR<Matrix> qr(scaled);
        compressed = qr.matrixQR().topRows(n).triangularView<Eigen::Upper>();
        compressed.array().rowwise() *= scales.transpose().array();
    }
    const Matrix& quadratic_factor =
        compressed.size() && compressed.allFinite() ? compressed : whitened_B;

    Matrix k1(n, n), k2(n, n), k3(n, n), k4(n, n), stage(n, n);
    Matrix linear(n, n), feedback(n, quadratic_factor.rows());
    const bool symmetric_terminal = (Qf.array() == Qf.transpose().array()).all();
    Vector channel_norms;
    if (Abar.isDiagonal(0.0) && Qbar.isDiagonal(0.0) && Qf.isDiagonal(0.0)) {
        bool independent = true;
        for (Eigen::Index i = 0; i < whitened_B.rows(); ++i) {
            if ((whitened_B.row(i).array() != 0.0).count() > 1) {
                independent = false;
                break;
            }
        }
        if (independent) {
            channel_norms = whitened_B.colwise().stableNorm().transpose();
            if (!channel_norms.allFinite())
                channel_norms.resize(0);
        }
    }
    // Scale derivatives first on a subnormal grid, so h/2 and h/6
    // do not round away weights before they multiply a finite derivative.
    constexpr double normal_min = std::numeric_limits<double>::min();
    const double slope_scale = h < normal_min ? normal_min : 1.0;
    const double step = h / slope_scale;
    Matrix feedback_right;
    const auto evaluate_rhs = [&](const Matrix& P, Matrix& value, bool symmetric) {
        if (channel_norms.size()) {
            for (Eigen::Index i = 0; i < n; ++i) {
                const double state = P(i, i);
                const double drift = state * Abar(i, i);
                const double input = state * channel_norms(i);
                value(i, i) = Qbar(i, i) + drift + drift - input * input;
            }
        } else {
            linear.noalias() = P * Abar;
            feedback.noalias() = P * quadratic_factor.transpose();
            if (symmetric) {
                value = Qbar + linear + linear.transpose();
                value.selfadjointView<Eigen::Lower>().rankUpdate(feedback, -1.0);
                for (Eigen::Index j = 1; j < n; ++j)
                    value.col(j).head(j) = value.row(j).head(j).transpose();
            } else {
                // A terminal cost within the symmetry tolerance can retain a skew
                // part until the first accepted step, just as in the full equation.
                value = Qbar + linear;
                value.noalias() += Abar.transpose() * P;
                feedback_right.noalias() = quadratic_factor * P;
                value.noalias() -= feedback * feedback_right;
                symmetrize_in_place(value);
            }
        }
        if (slope_scale != 1.0)
            value *= slope_scale;
    };
    if (channel_norms.size()) {
        k1.setZero();
        k2.setZero();
        k3.setZero();
        k4.setZero();
    }
    ContinuousFiniteHorizonLqrResult out;
    out.step_size = h;
    out.P.resize(static_cast<size_t>(steps + 1));
    out.K.resize(static_cast<size_t>(steps + 1));
    for (auto& value : out.P) {
        value.resize(n, n);
    }
    out.P[static_cast<size_t>(steps)] = Qf;
    for (Eigen::Index j = steps; j-- > 0;) {
        const Matrix& P = out.P[static_cast<size_t>(j + 1)];
        const bool symmetric = symmetric_terminal || j < steps - 1;
        evaluate_rhs(P, k1, symmetric);
        stage = P;
        stage.noalias() += (0.5 * step) * k1;
        evaluate_rhs(stage, k2, symmetric);
        stage = P;
        stage.noalias() += (0.5 * step) * k2;
        evaluate_rhs(stage, k3, symmetric);
        stage = P;
        stage.noalias() += step * k3;
        evaluate_rhs(stage, k4, symmetric);
        Matrix& next = out.P[static_cast<size_t>(j)];
        next = P;
        next.noalias() += (step / 6.0) * k1;
        next.noalias() += (step / 3.0) * k2;
        next.noalias() += (step / 3.0) * k3;
        next.noalias() += (step / 6.0) * k4;
        symmetrize_in_place(next);
        if (!next.allFinite())
            throw std::runtime_error("continuous Riccati RK4 produced nonfinite value");
    }
    for (Eigen::Index j = 0; j <= steps; ++j) {
        Matrix& gain = out.K[static_cast<size_t>(j)];
        gain = whitened_N;
        gain.noalias() += whitened_B * out.P[static_cast<size_t>(j)];
        llt.matrixU().solveInPlace(gain);
        if (!gain.allFinite())
            throw std::runtime_error("continuous Riccati gain is nonfinite");
    }
    return out;
}

LqrResult dlqr(const DiscreteStateSpace& m, const Matrix& Q, const Matrix& R, const Matrix& cross,
               const RiccatiOptions& o) {
    validate(m);
    const auto n = m.A.rows(), p = m.B.cols();
    check_cost(Q, n, "Q");
    check_cost(R, p, "R");
    Matrix N = cross.size() ? cross : Matrix::Zero(n, p);
    if (N.rows() != n || N.cols() != p || !N.allFinite())
        throw std::invalid_argument("N must be finite n-by-m");
    if (o.maximum_iterations <= 0 || !(o.tolerance > 0) || !std::isfinite(o.tolerance))
        throw std::invalid_argument("invalid Riccati options");
    if (has_uncontrollable_unstable_mode(m.A, m.B, true))
        return {Matrix(), Matrix(), NumericalStatus::infeasible,        0,
                0.0,      0.0,      "system has an unstabilizable mode"};
    LqrResult out;
    Eigen::LLT<Matrix> rllt(R);
    if (rllt.info() != Eigen::Success)
        throw std::invalid_argument("R must be positive definite");
    // Complete the square for the cross-cost, then apply the structure-preserving
    // doubling iteration to the discrete Riccati equation.
    const Matrix RinvNt = rllt.solve(N.transpose());
    const Matrix Abar = m.A - m.B * RinvNt;
    const Matrix Qbar = sym(Q - N * RinvNt);
    Matrix Ak = Abar;
    Matrix Gk = sym(m.B * rllt.solve(m.B.transpose()));
    Matrix P = Qbar;
    Matrix W(n, n), X(n, n), solved_G(n, n), next_A(n, n), next_G(n, n), next_P(n, n),
        product(n, n), difference(n, n);
    Eigen::FullPivLU<Matrix> wlu;
    bool converged = false;
    try {
        for (Eigen::Index i = 0; i < o.maximum_iterations; ++i) {
            W.setIdentity();
            W.noalias() += Gk * P;
            wlu.compute(W);
            if (!wlu.isInvertible())
                throw std::runtime_error("doubling linear solve is singular");
            // (I + P G)^-1 P = P (I + G P)^-1. Reuse this one solve
            // for both updates, without forming an inverse or factoring W'.
            X = wlu.solve(Ak);
            next_A.noalias() = Ak * X;
            solved_G = wlu.solve(Gk);
            product.noalias() = Ak * solved_G;
            next_G = Gk;
            next_G.noalias() += product * Ak.transpose();
            symmetrize_in_place(next_G);
            product.noalias() = P * X;
            next_P = P;
            next_P.noalias() += Ak.transpose() * product;
            symmetrize_in_place(next_P);
            if (!next_A.allFinite() || !next_G.allFinite() || !next_P.allFinite())
                throw std::runtime_error("doubling iteration produced nonfinite values");
            // A common rescaling of all costs cannot change the optimal gain.
            // Avoid an absolute floor and squared-norm underflow/overflow.
            const double scale = std::max(next_P.stableNorm(), P.stableNorm());
            difference.noalias() = next_P - P;
            out.residual = scale == 0 ? 0 : difference.stableNorm() / scale;
            Ak.swap(next_A);
            Gk.swap(next_G);
            P.swap(next_P);
            out.iterations = i + 1;
            if (out.residual <= o.tolerance) {
                converged = true;
                break;
            }
        }
        out.P = P;
        Matrix closed_rhs = m.B.transpose() * P * m.A + N.transpose();
        Eigen::LLT<Matrix> gain_llt(R + m.B.transpose() * P * m.B);
        if (gain_llt.info() != Eigen::Success)
            throw std::runtime_error("R+B'PB is not positive definite");
        out.K = gain_llt.solve(closed_rhs);
        const Matrix propagated = m.A.transpose() * P * m.A;
        const Matrix correction = closed_rhs.transpose() * out.K;
        const Matrix dare = sym(Q + propagated - P - correction);
        const double scale = std::max({Q.stableNorm(), propagated.stableNorm(), P.stableNorm(),
                                       correction.stableNorm()});
        out.residual = scale == 0 ? 0 : dare.stableNorm() / scale;
        out.status = converged ? NumericalStatus::success : NumericalStatus::max_iterations;
        out.message = converged ? "Structure-preserving doubling converged"
                                : "Structure-preserving doubling iteration limit reached";
        if (converged) {
            Eigen::EigenSolver<Matrix> eig(m.A - m.B * out.K, false);
            if (eig.info() != Eigen::Success) {
                out.status = NumericalStatus::numerical_failure;
                out.message = "closed-loop eigenvalue computation failed";
            } else if ((eig.eigenvalues().cwiseAbs().array() >= 1.0 - 1e-10).any()) {
                out.status = NumericalStatus::infeasible;
                out.message = "doubling solution is not stabilizing (closed-loop pole on or near "
                              "unit circle)";
            } else if (converged && (!std::isfinite(out.residual) ||
                                     out.residual > std::max(1e-8, 100.0 * o.tolerance))) {
                out.status = NumericalStatus::numerical_failure;
                out.message = "scaled DARE residual exceeds acceptance tolerance";
            }
        }
    } catch (const std::exception& e) {
        out.status = NumericalStatus::numerical_failure;
        out.message = e.what();
        return out;
    }
    return out;
}

LqrResult care(const ContinuousStateSpace& m, const Matrix& Q, const Matrix& R,
               const Matrix& cross) {
    validate(m);
    const auto n = m.A.rows(), p = m.B.cols();
    check_cost(Q, n, "Q");
    check_cost(R, p, "R");
    Matrix N = cross.size() ? cross : Matrix::Zero(n, p);
    if (N.rows() != n || N.cols() != p || !N.allFinite())
        throw std::invalid_argument("N must be finite n-by-m");
    if (has_uncontrollable_unstable_mode(m.A, m.B, false))
        return {Matrix(), Matrix(), NumericalStatus::infeasible,        0,
                0.0,      0.0,      "system has an unstabilizable mode"};
    LqrResult out;
    Eigen::LLT<Matrix> rllt(R);
    if (rllt.info() != Eigen::Success)
        throw std::invalid_argument("R must be positive definite");
    Matrix RinvBtr = rllt.solve(m.B.transpose());
    Matrix RinvNtr = rllt.solve(N.transpose());
    Matrix abar = m.A - m.B * RinvNtr;
    Matrix qbar = Q - N * RinvNtr;
    Matrix G = m.B * RinvBtr;
    Matrix H = Matrix::Zero(2 * n, 2 * n);
    H.topLeftCorner(n, n) = abar;
    H.topRightCorner(n, n) = -G;
    H.bottomLeftCorner(n, n) = -qbar;
    H.bottomRightCorner(n, n) = -abar.transpose();
    if (!H.allFinite()) {
        out.message = "Hamiltonian is nonfinite";
        return out;
    }
    const Eigen::EigenSolver<Matrix> es(H);
    if (es.info() != Eigen::Success || !es.eigenvalues().allFinite()) {
        out.status = NumericalStatus::numerical_failure;
        out.message = "Hamiltonian eigensolve failed";
        return out;
    }
    const auto vals = es.eigenvalues();
    const double scale = std::max(1.0, H.stableNorm());
    double gap = std::numeric_limits<double>::infinity();
    Eigen::Index stable = 0;
    for (Eigen::Index i = 0; i < vals.size(); ++i) {
        gap = std::min(gap, std::abs(vals(i).real()) / scale);
        if (vals(i).real() < 0.0)
            ++stable;
    }
    out.separation = gap;
    if (stable != n || gap < 1e-10) {
        out.status = NumericalStatus::infeasible;
        out.message = "Hamiltonian lacks an adequately separated n-dimensional stable subspace";
        return out;
    }
    out.message = "stable subspace is not a well-conditioned graph over the state coordinates";
    if (const auto basis = stable_eigenvector_basis(es, n)) {
        if (auto value = care_graph(*basis)) {
            out = verify_care(std::move(*value), m, Q, N, rllt, gap);
            // A stabilizing graph can still lose digits under weak control.
            // Try the projector as a second basis when the residual is large.
            if (out.complete() && out.residual <= 1e-12) {
                return out;
            }
        }
    }
    if (const auto basis = stable_sign_basis(H, n)) {
        if (auto value = care_graph(*basis)) {
            auto verified = verify_care(std::move(*value), m, Q, N, rllt, gap);
            if (verified.complete() && (!out.complete() || verified.residual < out.residual)) {
                verified.message = "Hamiltonian matrix-sign CARE solution";
                return verified;
            }
        }
    }
    return out;
}
} // namespace control_library
