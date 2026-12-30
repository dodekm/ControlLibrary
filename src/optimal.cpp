#include <control_library/optimal.hpp>

#include "quadratic_cost_accumulator.hpp"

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

// A scalar stage has an exact signed product-sum Hessian, even when the
// physical scalar H=R+B'PB is not representable. The same small accumulator
// handles affine tracking and policy cost without rounding the products
// before cancellation. General matrix stages keep their existing LLT path.
using ScalarRiccatiSum=detail::QuadraticCostAccumulator;
using ScalarRiccatiScaled=ScalarRiccatiSum::Scaled;

void add_scalar_riccati(ScalarRiccatiSum& sum,double a,double b=1.0,double weight=1.0) {
    if (a!=0.0 && b!=0.0 && weight!=0.0)
        sum.add(ScalarRiccatiSum::split(a),ScalarRiccatiSum::split(b),weight,false);
}

// A diagonal continuous Riccati RHS can be finite after cancellation even
// when its separately formed linear and quadratic terms overflow. Replay
// only a nonfinite ordinary RHS, and only when P*norm has a finite high
// part and an exactly representable FMA residual (or structural zero).
// A binary64 product needs at most 106 significand bits; above 2^-960 its
// residual quantum is above the subnormal floor. Squaring the two terms
// uses exact represented products without forming either overflowing square.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
double independent_continuous_rhs(double q,double a,double state,double norm,
                                  double input,double ordinary) {
    if (!std::isfinite(state) || !std::isfinite(input)) return ordinary;
    if (input==0.0 ? (state!=0.0 && norm!=0.0) : std::abs(input)<0x1p-960)
        return ordinary;
    const double residual=std::fma(state,norm,-input);
    ScalarRiccatiSum sum;
    add_scalar_riccati(sum,q);
    add_scalar_riccati(sum,state,a,2.0);
    add_scalar_riccati(sum,input,input,-1.0);
    add_scalar_riccati(sum,input,residual,-2.0);
    add_scalar_riccati(sum,residual,residual,-1.0);
    return sum.finish();
}

ScalarRiccatiScaled scalar_riccati_scaled(double value,int exponent=0) {
    int adjustment=0;
    const double fraction=std::frexp(value,&adjustment);
    return {fraction,exponent+adjustment};
}

double scalar_riccati_relative(ScalarRiccatiScaled a,ScalarRiccatiScaled b) {
    if (a.fraction==0.0 && b.fraction==0.0)
        return 0.0;
    if (a.fraction==0.0 || b.fraction==0.0)
        return 1.0;
    const int exponent=std::max(a.exponent,b.exponent);
    const double l=std::scalbn(a.fraction,a.exponent-exponent),r=std::scalbn(b.fraction,b.exponent-exponent);
    return std::abs(l-r)/(std::abs(l)+std::abs(r));
}

constexpr double scalar_riccati_tolerance=64.0*std::numeric_limits<double>::epsilon();

double scalar_riccati_physical(ScalarRiccatiSum sum,const char* name) {
    auto reference=sum;
    const auto exact=reference.finish_scaled();
    const double physical=sum.finish();
    if (!std::isfinite(physical) || scalar_riccati_relative(exact,scalar_riccati_scaled(physical))>
                                      scalar_riccati_tolerance)
        throw std::runtime_error(std::string("Scalar Riccati ")+name+" exceeds resolvable physical range");
    return physical;
}

double scalar_riccati_ratio(ScalarRiccatiScaled numerator,ScalarRiccatiScaled hessian,const char* name) {
    const double result=std::scalbn(numerator.fraction/hessian.fraction,numerator.exponent-hessian.exponent);
    if (!std::isfinite(result))
        throw std::runtime_error(std::string("Scalar Riccati ")+name+" exceeds numerical range");
    const auto represented=scalar_riccati_scaled(result);
    const auto action=scalar_riccati_scaled(hessian.fraction*represented.fraction,
                                             hessian.exponent+represented.exponent);
    if (scalar_riccati_relative(numerator,action)>scalar_riccati_tolerance)
        throw std::runtime_error(std::string("Scalar Riccati ")+name+" is not resolved in physical units");
    return result;
}

Matrix scalar_riccati_step(double a,double b,double q,double r,double n,double p,
                           Matrix& K,const AffineStage* affine) {
    if (!std::isfinite(p) || (affine && (!affine->c.allFinite() || !affine->q.allFinite() ||
            !affine->r.allFinite() || !affine->s.allFinite())))
        throw std::runtime_error("Nonfinite scalar Riccati value or tracking input");
    ScalarRiccatiSum hessian_sum,rhs_sum;
    add_scalar_riccati(hessian_sum,r);
    add_scalar_riccati(hessian_sum,b,b,p);
    const auto hessian=hessian_sum.finish_scaled();
    if (!(hessian.fraction>0.0))
        throw std::runtime_error("R+B'PB is not positive definite");
    add_scalar_riccati(rhs_sum,b,a,p);
    add_scalar_riccati(rhs_sum,n);
    const double k=scalar_riccati_ratio(rhs_sum.finish_scaled(),hessian,"gain");

    ScalarRiccatiSum dynamics;
    add_scalar_riccati(dynamics,a);
    add_scalar_riccati(dynamics,b,k,-1.0);
    const double closed=scalar_riccati_physical(dynamics,"closed-loop coefficient");
    // Evaluate the minimizing policy, not q+a^2*p-rhs^2/H,
    // whose large nearly equal terms can erase a small finite stage value.
    ScalarRiccatiSum value;
    add_scalar_riccati(value,q);
    add_scalar_riccati(value,closed,closed,p);
    add_scalar_riccati(value,k,k,r);
    add_scalar_riccati(value,n,k,-1.0);
    add_scalar_riccati(value,n,k,-1.0);
    const double next=scalar_riccati_physical(value,"value");

    if (affine) {
        const auto& [c,q_linear,r_linear,s,offset]=*affine;
        ScalarRiccatiSum feed_rhs;
        add_scalar_riccati(feed_rhs,b,c(0),p);
        add_scalar_riccati(feed_rhs,b,s(0));
        add_scalar_riccati(feed_rhs,r_linear(0));
        const double d=scalar_riccati_ratio(feed_rhs.finish_scaled(),hessian,"feedforward");
        ScalarRiccatiSum affine_dynamics;
        add_scalar_riccati(affine_dynamics,c(0));
        add_scalar_riccati(affine_dynamics,b,d,-1.0);
        const double shifted=scalar_riccati_physical(affine_dynamics,"affine closed-loop coefficient");
        // q_linear - n*d + k*(r*d-r_linear) + closed*(p*(c-b*d)+s)
        ScalarRiccatiSum gradient;
        add_scalar_riccati(gradient,q_linear(0));
        add_scalar_riccati(gradient,n,d,-1.0);
        add_scalar_riccati(gradient,k,d,r);
        add_scalar_riccati(gradient,k,r_linear(0),-1.0);
        add_scalar_riccati(gradient,closed,shifted,p);
        add_scalar_riccati(gradient,closed,s(0));
        const double next_s=scalar_riccati_physical(gradient,"tracking gradient");
        offset=Vector::Constant(1,d);
        s(0)=next_s;
    }
    K=Matrix::Constant(1,1,k);
    return Matrix::Constant(1,1,next);
}

bool scalar_riccati_range_risk(double value) {
    const double magnitude=std::abs(value);
    // Any product of up to three normal factors within this conservative
    // range is itself normal. Outside it, verify via the exact scalar path.
    return !std::isfinite(magnitude) || (magnitude!=0.0 &&
           (magnitude<0x1p-300 || magnitude>0x1p300));
}

bool scalar_riccati_cancellation(double result,double left,double right) {
    return left!=0.0 && right!=0.0 && std::abs(result)<=std::max(std::abs(left),std::abs(right))/32.0;
}

// Scalar stages need no matrix factorization or matrix temporaries. Use the
// same minimizing-policy recurrence with direct division by positive H;
// send only range/cancellation-sensitive cases to the exact scalar kernel.
Matrix ordinary_scalar_riccati(double a,double b,double q,double r,double n,double p,
                                Matrix& K,const AffineStage* affine) {
    const auto exact=[&](){return scalar_riccati_step(a,b,q,r,n,p,K,affine);};
    if (scalar_riccati_range_risk(a) || scalar_riccati_range_risk(b) || scalar_riccati_range_risk(q) ||
            scalar_riccati_range_risk(r) || scalar_riccati_range_risk(n) || scalar_riccati_range_risk(p) ||
            (affine && (scalar_riccati_range_risk(affine->c(0)) || scalar_riccati_range_risk(affine->q(0)) ||
                        scalar_riccati_range_risk(affine->r(0)) || scalar_riccati_range_risk(affine->s(0)))))
        return exact();
    const double bp=b*p,curvature=bp*b,hessian=r+curvature,linear=bp*a,rhs=linear+n;
    if (!(hessian>0.0 && std::isfinite(hessian)) || !std::isfinite(rhs) ||
            scalar_riccati_cancellation(hessian,r,curvature) || scalar_riccati_cancellation(rhs,n,linear))
        return exact();
    const double k=rhs/hessian,bk=b*k,closed=a-bk;
    if (scalar_riccati_range_risk(k) || scalar_riccati_range_risk(closed) ||
            (k==0.0 && rhs!=0.0) || scalar_riccati_cancellation(closed,a,-bk))
        return exact();
    const double state_cost=closed*(p*closed),input_cost=k*(r*k),cross=n*k;
    const double value=q+state_cost+input_cost-(cross+cross);
    const double magnitude=std::abs(q)+std::abs(state_cost)+std::abs(input_cost)+2.0*std::abs(cross);
    if (scalar_riccati_range_risk(value) || (magnitude>0.0 && std::abs(value)<=magnitude/32.0))
        return exact();
    if (affine) {
        const auto& [c,q_linear,r_linear,s,offset]=*affine;
        const double pc=p*c(0),next=pc+s(0),bn=b*next,feed_rhs=bn+r_linear(0);
        if (scalar_riccati_range_risk(next) || scalar_riccati_range_risk(feed_rhs) ||
            scalar_riccati_cancellation(next,pc,s(0)) || scalar_riccati_cancellation(feed_rhs,bn,r_linear(0)))
            return exact();
        const double d=feed_rhs/hessian;
        if (scalar_riccati_range_risk(d) || (d==0.0 && feed_rhs!=0.0))
            return exact();
        const double rd=r*d-r_linear(0),shifted=next-bp*d;
        const double next_s=q_linear(0)-n*d+k*rd+closed*shifted;
        if (scalar_riccati_range_risk(next_s) || scalar_riccati_range_risk(rd) ||
                scalar_riccati_range_risk(shifted) || scalar_riccati_cancellation(shifted,next,-bp*d) ||
                scalar_riccati_cancellation(rd,r*d,-r_linear(0)))
            return exact();
        offset=Vector::Constant(1,d);
        s(0)=next_s;
    }
    K=Matrix::Constant(1,1,k);
    return Matrix::Constant(1,1,value);
}

Matrix riccati_step(const Matrix& A, const Matrix& B, const Matrix& Q, const Matrix& R,
                    const Matrix& N, const Matrix& P, Matrix& K, RiccatiWorkspace& workspace,
                    const AffineStage* affine = nullptr) {
    const Eigen::Index states = A.rows();
    const Eigen::Index inputs = B.cols();
    if (states==1 && inputs==1)
        return ordinary_scalar_riccati(A(0,0),B(0,0),Q(0,0),R(0,0),N(0,0),P(0,0),K,affine);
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
    const double error_norm = error.stableNorm();
    // An absolute floor can certify a zero or badly rounded value merely
    // because the actual equation terms have tiny cost magnitudes.
    out.residual = scale == 0.0 ? (error_norm == 0.0 ? 0.0 : std::numeric_limits<double>::infinity())
                                : error_norm / scale;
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
        if (A.rows() != n || A.cols() != n || B.rows() != n || !A.allFinite() ||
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
        if (m == 0) {
            // No decision is present in this interval. Substitute the
            // affine autonomous transition directly into the next value
            // function instead of factorizing an empty control Hessian.
            // The input/cross/reference dimensions were checked above.
            out.K[i].resize(0, n);
            out.feedforward[i].resize(0);
            const Matrix& P = out.P[i + 1];
            const Matrix propagated = P * A;
            Matrix value = p.Q[i];
            value.noalias() += A.transpose() * propagated;
            symmetrize_in_place(value);
            const Vector next = P * c + s;
            s = -p.Q[i] * xr + A.transpose() * next;
            if (!value.allFinite() || !s.allFinite())
                throw std::runtime_error("nonfinite autonomous tracking value or gradient");
            out.P[i] = std::move(value);
            continue;
        }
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
                const double ordinary = Qbar(i, i) + drift + drift - input * input;
                value(i, i) = std::isfinite(ordinary) ? ordinary :
                    independent_continuous_rhs(Qbar(i,i),Abar(i,i),state,channel_norms(i),input,ordinary);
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

namespace {
// Shared exact dyadic cost normalization used by CARE and DARE.
bool normalize_riccati_cost(const Matrix& original,int exponent,Matrix& normalized);

void verify_dare_value(LqrResult& out,const Matrix& P,const DiscreteStateSpace& m,
                       const Matrix& Q,const Matrix& R,const Matrix& N,
                       const RiccatiOptions& o,bool converged) {
    out.P=P;
    const Matrix closed_rhs=m.B.transpose()*P*m.A+N.transpose();
    const Matrix hessian=R+m.B.transpose()*P*m.B;
    if (!closed_rhs.allFinite() || !hessian.allFinite())
        throw std::runtime_error("nonfinite algebraic Riccati control Hessian or right-hand side");
    const Eigen::LLT<Matrix> gain_llt(hessian);
    if (gain_llt.info()!=Eigen::Success)
        throw std::runtime_error("R+B'PB is not positive definite");
    out.K=gain_llt.solve(closed_rhs);
    if (!out.K.allFinite())
        throw std::runtime_error("nonfinite algebraic Riccati gain");
    const Matrix propagated=m.A.transpose()*P*m.A;
    const Matrix correction=closed_rhs.transpose()*out.K;
    const Matrix dare=sym(Q+propagated-P-correction);
    const double scale=std::max({Q.stableNorm(),propagated.stableNorm(),P.stableNorm(),
                                 correction.stableNorm()});
    out.residual=scale==0.0 ? 0.0 : dare.stableNorm()/scale;
    out.status=converged ? NumericalStatus::success : NumericalStatus::max_iterations;
    out.message=converged ? "Structure-preserving doubling converged"
                          : "Structure-preserving doubling iteration limit reached";
    if (converged) {
        Eigen::EigenSolver<Matrix> eig(m.A-m.B*out.K,false);
        if (eig.info()!=Eigen::Success) {
            out.status=NumericalStatus::numerical_failure;
            out.message="closed-loop eigenvalue computation failed";
        } else if ((eig.eigenvalues().cwiseAbs().array()>=1.0-1e-10).any()) {
            out.status=NumericalStatus::infeasible;
            out.message="doubling solution is not stabilizing (closed-loop pole on or near unit circle)";
        } else if (!std::isfinite(out.residual) || out.residual>std::max(1e-8,100.0*o.tolerance)) {
            out.status=NumericalStatus::numerical_failure;
            out.message="scaled DARE residual exceeds acceptance tolerance";
        }
    }
}

LqrResult dlqr_in_cost_units(const DiscreteStateSpace& m,const Matrix& Q,const Matrix& R,
                            const Matrix& N,const RiccatiOptions& o) {
    const auto n=m.A.rows();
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
            bool directions_converged = true;
            if (out.residual <= o.tolerance && o.tolerance < 1.0 && scale > 0) {
                // In exact arithmetic the Riccati increment is PSD. Certify the
                // relative step in every state direction: increment <= tolerance * next_P.
                // Recompute the increment before addition: next_P - P may have rounded to zero.
                difference.noalias() = Ak.transpose() * product;
                difference = o.tolerance * next_P - difference;
                symmetrize_in_place(difference);
                const double bound = difference.cwiseAbs().maxCoeff();
                if (bound > 0) {
                    difference /= bound;
                    const Eigen::LLT<Matrix> certificate(difference);
                    if (certificate.info() != Eigen::Success) {
                        // Allow rank-deficient costs and roundoff near the cone boundary.
                        const Eigen::SelfAdjointEigenSolver<Matrix> spectral(difference,
                                                                            Eigen::EigenvaluesOnly);
                        const double slack = 32 * static_cast<double>(n) *
                                             std::numeric_limits<double>::epsilon();
                        directions_converged = spectral.info() == Eigen::Success &&
                                               spectral.eigenvalues().minCoeff() >= -slack;
                    }
                }
            }
            Ak.swap(next_A);
            Gk.swap(next_G);
            P.swap(next_P);
            out.iterations = i + 1;
            if (out.residual <= o.tolerance && directions_converged) {
                converged = true;
                break;
            }
        }
        verify_dare_value(out,P,m,Q,R,N,o,converged);
    } catch (const std::exception& e) {
        out.status = NumericalStatus::numerical_failure;
        out.message = e.what();
        return out;
    }
    return out;
}


LqrResult restore_dare_cost_units(LqrResult solution,const DiscreteStateSpace& model,
                                  const Matrix& q,const Matrix& r,const Matrix& cross,
                                  int exponent,const RiccatiOptions& options) {
    const bool converged=solution.complete();
    if (solution.P.size()==0)
        return solution;
    Matrix physical(solution.P.rows(),solution.P.cols());
    Matrix represented(solution.P.rows(),solution.P.cols());
    bool exactly_recovered=true;
    for (Eigen::Index k=0;k<solution.P.size();++k) {
        physical.data()[k]=std::scalbn(solution.P.data()[k],exponent);
        represented.data()[k]=std::scalbn(physical.data()[k],-exponent);
        if (!std::isfinite(physical.data()[k]) || !std::isfinite(represented.data()[k])) {
            solution.P.resize(0,0);
            solution.K.resize(0,0);
            solution.status=NumericalStatus::numerical_failure;
            solution.message="DARE value matrix exceeds the original cost-unit range";
            return solution;
        }
        exactly_recovered=exactly_recovered && represented.data()[k]==solution.P.data()[k];
    }
    if (!exactly_recovered && converged) {
        // A rounded subnormal physical P can no longer be assumed to have
        // the normalized solution's residual or gain. Verify its actual
        // representable entries again in normalized cost units, preserving
        // the same stability and algebraic residual acceptance thresholds.
        try {
            verify_dare_value(solution,represented,model,q,r,cross,options,true);
        } catch (const std::exception& error) {
            solution.status=NumericalStatus::numerical_failure;
            solution.message=error.what();
        }
        if (!solution.complete())
            solution.message="DARE restored value failed verification: "+solution.message;
    }
    solution.P=std::move(physical);
    if (solution.complete())
        solution.message="DARE solved in reversible dyadic cost units: "+solution.message;
    return solution;
}
} // namespace

namespace {
LqrResult dlqr_common_cost_units(const DiscreteStateSpace& m,const Matrix& Q,const Matrix& R,
                                 const Matrix& N,const RiccatiOptions& o) {
    // A common positive cost multiplier leaves K invariant. In exceptional
    // units the inverse input cost, doubling G, or final control Hessian
    // may leave binary64 before a finite P and K are obtained. Normalize
    // when the common scale approaches the squared-range limits; keep the
    // ordinary path and refuse normalization that would discard any cost.
    const double reference=R.size() ? R.cwiseAbs().maxCoeff() : Q.cwiseAbs().maxCoeff();
    const int exponent=reference==0.0 ? 0 : std::ilogb(reference);
    if (std::abs(exponent)<=512)
        return dlqr_in_cost_units(m,Q,R,N,o);
    Matrix q,r,normalized_cross;
    if (!normalize_riccati_cost(Q,exponent,q) || !normalize_riccati_cost(R,exponent,r) ||
            !normalize_riccati_cost(N,exponent,normalized_cross))
        return dlqr_in_cost_units(m,Q,R,N,o);
    LqrResult normalized;
    try {
        normalized=dlqr_in_cost_units(m,q,r,normalized_cross,o);
    } catch (const std::invalid_argument&) {
        return dlqr_in_cost_units(m,Q,R,N,o);
    }
    if (!normalized.complete() && normalized.status!=NumericalStatus::max_iterations &&
            normalized.iterations<o.maximum_iterations) {
        // If a reversible scale worsens a nonuniform problem, retain the
        // previous physical-unit fallback, without exceeding the caller's
        // total doubling-iteration budget across the two attempts.
        RiccatiOptions remaining=o;
        remaining.maximum_iterations-=normalized.iterations;
        auto original=dlqr_in_cost_units(m,Q,R,N,remaining);
        original.iterations+=normalized.iterations;
        return original;
    }
    return restore_dare_cost_units(std::move(normalized),m,q,r,normalized_cross,exponent,o);
}

// Exact powers of two in x'=Sx*x and u'=Su*u. Choose coordinate scales
// from the diagonal costs to bring each positive diagonal into [1,4).
// This is an invertible coordinate transformation, not a change of costs
// or a relaxation of the Riccati/stabilizability checks.
int half_cost_exponent(double value) {
    if (value==0.0)
        return 0;
    const int exponent=std::ilogb(value);
    return exponent>=0 ? exponent/2 : (exponent-1)/2;
}

template<class Shift>
bool scale_coordinates(const Matrix& original,Matrix& scaled,Shift shift) {
    scaled.resize(original.rows(),original.cols());
    for (Eigen::Index j=0;j<original.cols();++j) {
        for (Eigen::Index i=0;i<original.rows();++i) {
            const int exponent=shift(i,j);
            const double value=original(i,j),mapped=std::scalbn(value,exponent);
            if (!std::isfinite(mapped) || std::scalbn(mapped,-exponent)!=value)
                return false;
            scaled(i,j)=mapped;
        }
    }
    return true;
}

struct DareCoordinateUnits {
    DiscreteStateSpace model;
    Matrix q,r,cross;
    std::vector<int> state,input;
};

std::optional<DareCoordinateUnits> dare_coordinate_units(const DiscreteStateSpace& m,const Matrix& Q,
                                                         const Matrix& R,const Matrix& N) {
    const Eigen::Index n=m.A.rows(),p=m.B.cols();
    DareCoordinateUnits units;
    units.state.resize(static_cast<std::size_t>(n));
    units.input.resize(static_cast<std::size_t>(p));
    int minimum=std::numeric_limits<int>::max(),maximum=std::numeric_limits<int>::min();
    for (Eigen::Index i=0;i<n;++i) {
        if (Q(i,i)<0.0)
            return std::nullopt;
        const int exponent=half_cost_exponent(Q(i,i));
        units.state[static_cast<std::size_t>(i)]=exponent;
        minimum=std::min(minimum,exponent);
        maximum=std::max(maximum,exponent);
    }
    for (Eigen::Index i=0;i<p;++i) {
        if (!(R(i,i)>0.0))
            return std::nullopt;
        const int exponent=half_cost_exponent(R(i,i));
        units.input[static_cast<std::size_t>(i)]=exponent;
        minimum=std::min(minimum,exponent);
        maximum=std::max(maximum,exponent);
    }
    // Equal exponents are merely a common cost scale; that fallback has
    // already been tried. Do not retry the same problem under a new name.
    if (minimum==maximum)
        return std::nullopt;
    const auto sx=[&](Eigen::Index i){return units.state[static_cast<std::size_t>(i)];};
    const auto su=[&](Eigen::Index i){return units.input[static_cast<std::size_t>(i)];};
    if (!scale_coordinates(m.A,units.model.A,[&](Eigen::Index i,Eigen::Index j){return sx(i)-sx(j);}) ||
            !scale_coordinates(m.B,units.model.B,[&](Eigen::Index i,Eigen::Index j){return sx(i)-su(j);}) ||
            !scale_coordinates(Q,units.q,[&](Eigen::Index i,Eigen::Index j){return -sx(i)-sx(j);}) ||
            !scale_coordinates(R,units.r,[&](Eigen::Index i,Eigen::Index j){return -su(i)-su(j);}) ||
            !scale_coordinates(N,units.cross,[&](Eigen::Index i,Eigen::Index j){return -sx(i)-su(j);}))
        return std::nullopt;
    // LQR uses only state and input dynamics, not output matrices. The
    // equivalent internal realization does not need to rescale unused C,D.
    units.model.C.resize(0,n);
    units.model.D.resize(0,p);
    units.model.sample_time=m.sample_time;
    return units;
}

LqrResult restore_dare_coordinates(LqrResult solution,const DareCoordinateUnits& units) {
    const Eigen::Index n=units.model.A.rows(),p=units.model.B.cols();
    Matrix value,gain;
    const auto sx=[&](Eigen::Index i){return units.state[static_cast<std::size_t>(i)];};
    const auto su=[&](Eigen::Index i){return units.input[static_cast<std::size_t>(i)];};
    // Reversibility of the returned P and K means that the verified
    // normalized equation and closed-loop similarity refer to the actual
    // physical entries, not an ideal unrepresentable gain. Reject lost bits
    // rather than claim a stability certificate for a different controller.
    if (solution.P.rows()!=n || solution.P.cols()!=n || solution.K.rows()!=p || solution.K.cols()!=n ||
            !scale_coordinates(solution.P,value,[&](Eigen::Index i,Eigen::Index j){return sx(i)+sx(j);}) ||
            !scale_coordinates(solution.K,gain,[&](Eigen::Index i,Eigen::Index j){return sx(j)-su(i);})) {
        solution.P.resize(0,0);
        solution.K.resize(0,0);
        if (solution.complete()) {
            solution.status=NumericalStatus::numerical_failure;
            solution.message="DARE value or gain cannot be mapped reversibly to physical coordinate units";
        }
        return solution;
    }
    solution.P=std::move(value);
    solution.K=std::move(gain);
    if (solution.complete())
        solution.message="DARE solved in reversible state/input units: "+solution.message;
    return solution;
}
} // namespace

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
    LqrResult original;
    if (has_uncontrollable_unstable_mode(m.A,m.B,true)) {
        original.status=NumericalStatus::infeasible;
        original.message="system has an unstabilizable mode";
    } else {
        original=dlqr_common_cost_units(m,Q,R,N,o);
    }
    if (original.complete() || original.status==NumericalStatus::max_iterations ||
            original.iterations>=o.maximum_iterations)
        return original;
    const auto balanced=dare_coordinate_units(m,Q,R,N);
    if (!balanced || has_uncontrollable_unstable_mode(balanced->model.A,balanced->model.B,true))
        return original;
    RiccatiOptions remaining=o;
    remaining.maximum_iterations-=original.iterations;
    LqrResult result;
    try {
        result=dlqr_common_cost_units(balanced->model,balanced->q,balanced->r,balanced->cross,remaining);
    } catch (const std::invalid_argument&) {
        return original;
    }
    // Both attempts share the caller's total doubling budget. A failed
    // transformed solve is reported as such, never promoted to success.
    result.iterations+=original.iterations;
    return restore_dare_coordinates(std::move(result),*balanced);
}

namespace {
// Cancellation-free scalar positive Riccati root used as a fallback when a
// numerical stable graph loses a small but physically represented value.
// Products/quotients of extreme cost magnitudes are kept in scaled form.
std::optional<Matrix> scalar_care_value(double a,double g,double q) {
    if (!(g>=0.0 && q>=0.0))
        return std::nullopt;
    double value=0.0;
    if (g==0.0) {
        if (!(a<0.0))
            return std::nullopt;
        int qe=0, ae=0;
        const double qf=std::frexp(q,&qe), af=std::frexp(-a,&ae);
        value=std::scalbn((qf/af)*0.5,qe-ae);
    } else {
        const double root=std::hypot(a,std::sqrt(g)*std::sqrt(q));
        if (!(root>0.0 && std::isfinite(root)))
            return std::nullopt;
        const double peak=std::max(root,std::abs(a));
        const double factor=root/peak+std::abs(a)/peak;
        int pe=0, ve=0;
        const double pf=std::frexp(peak,&pe);
        if (a<0.0) {
            // q/(sqrt(a^2+gq)-a) rather than the difference of two close
            // numbers in (a+sqrt(a^2+gq))/g. Do not materialize 2*root.
            const double qf=std::frexp(q,&ve);
            value=std::scalbn((qf/pf)/factor,ve-pe);
        } else {
            const double gf=std::frexp(g,&ve);
            value=std::scalbn((pf/gf)*factor,pe-ve);
        }
    }
    if (!std::isfinite(value))
        return std::nullopt;
    return Matrix::Constant(1,1,value);
}

LqrResult care_in_cost_units(const ContinuousStateSpace& m,const Matrix& Q,const Matrix& R,
                             const Matrix& N) {
    const auto n=m.A.rows();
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
    if (n==1) {
        if (auto value=scalar_care_value(abar(0,0),G(0,0),qbar(0,0))) {
            auto verified=verify_care(std::move(*value),m,Q,N,rllt,gap);
            if (verified.complete() && (!out.complete() || verified.residual<out.residual)) {
                verified.message="Cancellation-free scalar CARE solution";
                return verified;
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

// A common positive objective scale cannot change the optimal feedback.
// A dyadic normalization is exactly reversible whenever all supplied cost
// entries survive it; it prevents the reciprocal Hamiltonian off-diagonal
// scales G and Qbar from becoming numerically disconnected solely through
// a choice of cost units. Do not silently remove entries if the cost range
// cannot itself be represented in the normalized units.
bool normalize_riccati_cost(const Matrix& original,int exponent,Matrix& normalized) {
    normalized.resize(original.rows(),original.cols());
    for (Eigen::Index k=0; k<original.size(); ++k) {
        const double value=original.data()[k];
        const double scaled=std::scalbn(value,-exponent);
        if (!std::isfinite(scaled) || std::scalbn(scaled,exponent)!=value)
            return false;
        normalized.data()[k]=scaled;
    }
    return true;
}

LqrResult restore_care_cost_units(LqrResult solution,const ContinuousStateSpace& model,
                                  const Matrix& q,const Matrix& r,const Matrix& cross,int exponent) {
    Matrix physical(solution.P.rows(),solution.P.cols());
    Matrix represented(solution.P.rows(),solution.P.cols());
    bool exactly_recovered=true;
    for (Eigen::Index k=0; k<solution.P.size(); ++k) {
        physical.data()[k]=std::scalbn(solution.P.data()[k],exponent);
        represented.data()[k]=std::scalbn(physical.data()[k],-exponent);
        if (!std::isfinite(physical.data()[k]) || !std::isfinite(represented.data()[k])) {
            solution.P.resize(0,0);
            solution.K.resize(0,0);
            solution.status=NumericalStatus::numerical_failure;
            solution.message="CARE value matrix exceeds the original cost-unit range";
            return solution;
        }
        exactly_recovered=exactly_recovered && represented.data()[k]==solution.P.data()[k];
    }
    if (!exactly_recovered) {
        // A subnormal original-unit value may round during restoration. Check
        // the equation and gain using the *actual* returned value, re-expressed
        // in the normalized cost units. A tiny absolute original residual
        // is not evidence that an essential value entry survived rounding.
        const Eigen::LLT<Matrix> factor(r);
        solution=verify_care(std::move(represented),model,q,cross,factor,solution.separation);
        if (!solution.complete())
            solution.message="CARE restored value failed verification: "+solution.message;
    }
    solution.P=std::move(physical);
    return solution;
}
} // namespace

LqrResult care(const ContinuousStateSpace& m, const Matrix& Q, const Matrix& R,
               const Matrix& cross) {
    validate(m);
    const auto n = m.A.rows(), p = m.B.cols();
    check_cost(Q, n, "Q");
    check_cost(R, p, "R");
    const Matrix N = cross.size() ? cross : Matrix::Zero(n, p);
    if (N.rows() != n || N.cols() != p || !N.allFinite())
        throw std::invalid_argument("N must be finite n-by-m");
    if (has_uncontrollable_unstable_mode(m.A, m.B, false))
        return {Matrix(), Matrix(), NumericalStatus::infeasible,        0,
                0.0,      0.0,      "system has an unstabilizable mode"};

    const double reference=R.size() ? R.cwiseAbs().maxCoeff() : Q.cwiseAbs().maxCoeff();
    const int exponent=reference==0.0 ? 0 : std::ilogb(reference);
    if (exponent==0)
        return care_in_cost_units(m,Q,R,N);
    Matrix q,r,normalized_cross;
    if (!normalize_riccati_cost(Q,exponent,q) || !normalize_riccati_cost(R,exponent,r) ||
            !normalize_riccati_cost(N,exponent,normalized_cross))
        return care_in_cost_units(m,Q,R,N);

    // A successful original-coordinate solve must not be lost if the
    // normalized costate graph happens to be less well conditioned for a
    // particular non-uniform problem. The original solver is the fallback.
    LqrResult normalized;
    try {
        normalized=care_in_cost_units(m,q,r,normalized_cross);
    } catch (const std::invalid_argument&) {
        return care_in_cost_units(m,Q,R,N);
    }
    if (!normalized.complete())
        return care_in_cost_units(m,Q,R,N);
    return restore_care_cost_units(std::move(normalized),m,q,r,normalized_cross,exponent);
}
} // namespace control_library
