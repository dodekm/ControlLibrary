#include <control_library/frequency_robustness.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <stdexcept>
#include <vector>

namespace control_library {
namespace {
constexpr double pi = 3.14159265358979323846;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

void validate_grid(const Vector& grid) {
    require(grid.size() > 0 && grid.allFinite() && grid(0) >= 0,
            "Frequency grid must be nonempty, finite and nonnegative");
    for (Eigen::Index k = 1; k < grid.size(); ++k) {
        require(grid(k) > grid(k - 1), "Frequency grid must be strictly increasing");
    }
}

bool exactly_diagonal_loop(const ComplexMatrix& loop) {
    // Never use a relative matrix scale to suppress a weak physical coupling.
    for (Eigen::Index j = 0; j < loop.cols(); ++j) {
        for (Eigen::Index i = 0; i < j; ++i)
            if (loop(i,j) != Complex(0.0,0.0)) return false;
        for (Eigen::Index i = j+1; i < loop.rows(); ++i)
            if (loop(i,j) != Complex(0.0,0.0)) return false;
    }
    return true;
}

// Exact real scalar ambiguous comparison; no singular-value or complex
// magnitude reconstruction. The ordinary ratio guard remains a small path.
bool exact_real_scalar_singular(double l,double tolerance) {
    // TwoSum of 1+l and 1+|l|: these finite sums have exact remainders.
    const auto two_sum=[](double a,double b){
        const double s=a+b,z=s-a;
        return std::pair<double,double>{s,(a-(s-z))+(b-z)};
    };
    const double sign=l>=-1.0?1.0:-1.0;
    const auto [difference,difference_error]=two_sum(1.0,l);
    const auto [scale,scale_error]=two_sum(1.0,std::abs(l));
    // At an ambiguous real non-singular boundary the threshold is normal
    // (the smallest nonzero |1+l| is 2^-53). With tolerance >=2^-60
    // and scale>=1 an exact nonzero difference of these represented
    // products is on a binary grid no finer than 2^-164: the FMA sign,
    // including zero, is exact even at cancellation. Resolve simple
    // cases without a general exact accumulator.
    if(tolerance>=0x1p-60) {
        const double high=std::fma(-tolerance,scale,sign*difference);
        if(difference_error==0.0 && scale_error==0.0)return high<=0.0;
        if(high==0.0) {
            if(difference_error==0.0)return scale_error>=0.0;
            if(scale_error==0.0)return sign*difference_error<=0.0;
        }
    }
    using Sum=detail::QuadraticCostAccumulator;
    Sum exact;
    const auto one=Sum::split(1.0),value=Sum::split(l);
    exact.add(one,one,sign,false);
    exact.add(value,one,sign,false);
    exact.add(one,one,-tolerance,false);
    exact.add(Sum::split(std::abs(l)),one,-tolerance,false);
    return exact.finish_scaled().fraction<=0.0;
}

double gain_margin(double magnitude) {
    const double margin = 1 / magnitude;
    if (!std::isfinite(margin)) {
        throw std::overflow_error("Gain margin is out of range");
    }
    return margin;
}

// Measure the angle directly relative to the negative real axis. Adding
// pi to arg(L) first can round a genuine signed, tiny phase margin to zero.
double margin_phase(Complex loop) {
    if (loop.imag() == 0.0 && loop.real() > 0.0)
        return pi; // preserve the convention at the positive real endpoint
    return std::atan2(-loop.imag(), -loop.real());
}

// Positive angular distance in binary units for a sample in the negative
// real half-plane. If atan2 is subnormal, its small-angle ratio retains
// the relative distance without level snapping.
double scaled_phase_distance(Complex value, double phase, int& exponent) {
    if (std::abs(phase) >= std::numeric_limits<double>::min())
        return std::frexp(std::abs(phase), &exponent);
    int numerator = 0, denominator = 0, adjustment = 0;
    const double y = std::frexp(std::abs(value.imag()), &numerator);
    const double x = std::frexp(-value.real(), &denominator);
    const double fraction = std::frexp(y / x, &adjustment);
    exponent = numerator - denominator + adjustment;
    return fraction;
}

// The two angles straddle the negative real axis. Recover their usual
// interpolation fraction even when both angular distances underflow.
double straddling_phase_fraction(Complex a, Complex b, double pa, double pb) {
    int ea = 0, eb = 0;
    const double fa = scaled_phase_distance(a, pa, ea);
    const double fb = scaled_phase_distance(b, pb, eb);
    const int scale = std::max(ea, eb);
    const double aa = std::scalbn(fa, ea - scale), bb = std::scalbn(fb, eb - scale);
    return aa / (aa + bb);
}

void append_crossing(std::vector<FrequencyCrossover>& crossings, double frequency, double margin) {
    if (crossings.empty() || crossings.back().angular_frequency != frequency) {
        crossings.push_back({frequency, margin});
    }
}

struct BinaryGap {
    double fraction{};
    int exponent{};
};

struct GainSample {
    Complex value{};
    double magnitude{};
    int level{}; // strict sign of |value|-1
    bool exact_gap{};
    BinaryGap gap{}; // absolute signed level distance, exponent separated
};

BinaryGap squared_level(Complex value) {
    using Sum=detail::QuadraticCostAccumulator;
    const auto x=Sum::split(value.real()),y=Sum::split(value.imag()),one=Sum::split(1.);
    Sum square;
    square.add(x,x,1.,false);square.add(y,y,1.,false);square.add(one,one,-1.,false);
    const auto level=square.finish_scaled();
    return {level.fraction,level.exponent};
}

BinaryGap exact_magnitude_gap(BinaryGap square,double magnitude) {
    if(square.fraction==0.)return {};
    // |m_true-1|=|x²+y²-1|/(m_true+1). The rounded magnitude is
    // safe in the denominator, even when its level gap is zero.
    // Normalize both terms before division, including a huge m+1.
    int e=0,denominator_exponent=0;
    const double denominator=std::frexp(magnitude+1.,&denominator_exponent);
    const double f=std::frexp(std::abs(square.fraction)/denominator,&e);
    return {f,square.exponent-denominator_exponent+e};
}

bool nonaxial(Complex value) {
    return value.real()!=0.&&value.imag()!=0.;
}

GainSample gain_sample(Complex value) {
    const double m=std::abs(value);
    if(!std::isfinite(m))throw std::overflow_error("Loop magnitude is out of range");
    GainSample out{value,m,(m>1.)-(m<1.),false,{}};
    // An axial magnitude is already exact. Otherwise, a rounded hypot
    // near one cannot establish equality or even an accurate level gap.
    // Preserve the usual ordinary-grid path away from cancellation.
    constexpr double guard=64.*std::numeric_limits<double>::epsilon();
    if(std::abs(m-1.)>guard||!nonaxial(value))return out;
    const auto square=squared_level(value);
    out.level=(square.fraction>0.)-(square.fraction<0.);
    out.exact_gap=true;
    out.gap=exact_magnitude_gap(square,m);
    return out;
}

BinaryGap gain_gap(const GainSample& sample) {
    if(sample.exact_gap)return sample.gap;
    if(nonaxial(sample.value))
        return exact_magnitude_gap(squared_level(sample.value),sample.magnitude);
    // Axis-aligned magnitudes and their unit gap need only ordinary
    // subtraction (exact in the cancellation-prone Sterbenz interval).
    BinaryGap gap;
    gap.fraction=std::frexp(std::abs(sample.magnitude-1.),&gap.exponent);
    return gap;
}

BinaryGap gain_fraction(const GainSample& a,const GainSample& b) {
    const auto x=gain_gap(a),y=gain_gap(b);
    const int e=std::max(x.exponent,y.exponent);
    const double denominator=std::scalbn(x.fraction,x.exponent-e)
                            +std::scalbn(y.fraction,y.exponent-e);
    // Numerator and denominator cannot simultaneously vanish for an
    // actual strict bracket. Do not form an underflowing physical t.
    return {x.fraction/denominator,x.exponent-e};
}

double scaled_multiply(BinaryGap fraction,double value) {
    int exponent=0;
    const double m=std::frexp(value,&exponent);
    return std::scalbn(fraction.fraction*m,fraction.exponent+exponent);
}

struct AnchoredPhaseWeight {
    BinaryGap weight;
    bool from_left{};
};

// A strict negative-half-plane phase bracket exists even if the usual
// fraction rounds to an endpoint or a low-precision subnormal. Retain the
// smaller angular weight in binary units and anchor at the closer sample.
AnchoredPhaseWeight small_phase_weight(Complex a,Complex b,double pa,double pb) {
    int ea=0,eb=0;
    const double fa=scaled_phase_distance(a,pa,ea),fb=scaled_phase_distance(b,pb,eb);
    const int scale=std::max(ea,eb);
    const double denominator=std::scalbn(fa,ea-scale)+std::scalbn(fb,eb-scale);
    const bool left=ea<eb||(ea==eb&&fa<=fb);
    return {{(left?fa:fb)/denominator,(left?ea:eb)-scale},left};
}

// Interpolate magnitude and the shortest local phase arc. A sampled zero has
// no defined phase, so it cannot delimit a phase interpolation interval.
void siso_crossings(const Vector& grid, const std::vector<ComplexMatrix>& loop,
                    FrequencyRobustnessResult& result) {
    // Reuse adjacent magnitude and level computations. In particular a
    // near-unit sample should not run the exact gap reduction twice.
    GainSample current=gain_sample(loop.front()(0,0));
    int previous_level=2;
    for (Eigen::Index k = 0; k < grid.size(); ++k) {
        const Complex a=current.value;
        const double ma=current.magnitude;
        const bool has_next=k+1<grid.size();
        const GainSample next=has_next?gain_sample(loop[static_cast<std::size_t>(k+1)](0,0)):GainSample{};
        if(current.level==0) {
            const bool flat_before=k>0&&previous_level==0;
            const bool flat_after=has_next&&next.level==0;
            if(!flat_before&&!flat_after)
                append_crossing(result.gain_crossovers,grid(k),margin_phase(a));
        }
        if (a.imag() == 0 && a.real() < 0) {
            const auto on_axis = [&](Eigen::Index i) {
                const Complex z = loop[static_cast<std::size_t>(i)](0, 0);
                return z.imag() == 0 && z.real() < 0;
            };
            if (!(k > 0 && on_axis(k - 1)) && !(k + 1 < grid.size() && on_axis(k + 1))) {
                append_crossing(result.phase_crossovers, grid(k), gain_margin(ma));
            }
        }
        if(!has_next)break;
        const Complex b=next.value;
        const double mb=next.magnitude;
        const GainSample interval_start=current;
        previous_level=current.level;
        current=next;
        if(ma==0||mb==0)continue;
        const double pa = margin_phase(a), pb = margin_phase(b);
        double dp = std::remainder(pb - pa, 2 * pi);
        // An antipodal pair has two shortest arcs; keep the old tie convention.
        if (std::abs(dp) == pi)
            dp = std::remainder(std::arg(b) - std::arg(a), 2 * pi);
        if(interval_start.level*next.level<0) {
            // The sign filter above is deliberately narrow; interpolation
            // also needs relative accuracy in a *nonzero* cancelled gap.
            // If either nonaxial bracket endpoint is close to one, recover
            // both distances before taking their ratio. No extra exact
            // work for non-crossing ordinary samples.
            constexpr double interpolation_guard=0x1p-5;
            const bool exact_gap=interval_start.exact_gap||next.exact_gap||
                (std::abs(ma-1.)<=interpolation_guard&&nonaxial(a))||
                (std::abs(mb-1.)<=interpolation_guard&&nonaxial(b));
            const double ordinary_t=exact_gap?0.:(1-ma)/(mb-ma);
            if(exact_gap||!std::isnormal(ordinary_t)) {
                const auto fraction=gain_fraction(interval_start,next);
                const double t=std::scalbn(fraction.fraction,fraction.exponent);
                const double frequency=std::clamp(grid(k)+scaled_multiply(fraction,grid(k+1)-grid(k)),
                                                  grid(k),grid(k+1));
                const double phase=std::isnormal(t)?std::fma(t,dp,pa):pa+scaled_multiply(fraction,dp);
                append_crossing(result.gain_crossovers,frequency,std::remainder(phase,2*pi));
            } else {
                append_crossing(result.gain_crossovers, grid(k) + ordinary_t * (grid(k + 1) - grid(k)),
                                std::remainder(std::fma(ordinary_t, dp, pa), 2 * pi));
            }
        }
        // Endpoints on the negative real axis are handled above.
        if (!(a.imag() == 0 && a.real() < 0) &&
            !(b.imag() == 0 && b.real() < 0)) {
            const bool straddles = a.real() < 0.0 && b.real() < 0.0 &&
                ((a.imag() < 0.0 && b.imag() > 0.0) ||
                 (a.imag() > 0.0 && b.imag() < 0.0));
            const bool subnormal_angle = std::min(std::abs(pa), std::abs(pb)) <
                                         std::numeric_limits<double>::min();
            const double t = straddles && subnormal_angle
                                 ? straddling_phase_fraction(a, b, pa, pb)
                                 : (dp != 0.0 ? -pa / dp : -1.0);
            if (straddles && !(t >= std::numeric_limits<double>::min() && t < 1.0)) {
                const auto local=small_phase_weight(a,b,pa,pb);
                const double delta=scaled_multiply(local.weight,grid(k+1)-grid(k));
                const double frequency=std::clamp(local.from_left?grid(k)+delta:grid(k+1)-delta,
                                                  grid(k),grid(k+1));
                const double anchor=local.from_left?ma:mb,other=local.from_left?mb:ma;
                const double magnitude=anchor+scaled_multiply(local.weight,other-anchor);
                // The original samples still strictly straddle. A rounded
                // endpoint frequency is a valid represented crossing; the
                // existing equal-frequency deduplication remains in force.
                append_crossing(result.phase_crossovers,frequency,gain_margin(magnitude));
            } else if (t > 0 && t < 1) {
                const double magnitude = (1 - t) * ma + t * mb;
                append_crossing(result.phase_crossovers, grid(k) + t * (grid(k + 1) - grid(k)),
                                gain_margin(magnitude));
            }
        }
    }
}

double scaled_slack(const Matrix& supply, const Matrix& dynamics, const Matrix& output) {
    const double scale = std::max({supply.cwiseAbs().maxCoeff(), dynamics.cwiseAbs().maxCoeff(),
                                   output.cwiseAbs().maxCoeff()});
    if (!(scale > 0.0) || !supply.allFinite() || !dynamics.allFinite() || !output.allFinite()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const Matrix defect = supply / scale - dynamics / scale - output / scale;
    const Eigen::SelfAdjointEigenSolver<Matrix> eig(defect, Eigen::EigenvaluesOnly);
    if (eig.info() != Eigen::Success || !eig.eigenvalues().allFinite()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return eig.eigenvalues().minCoeff();
}

// Severe feedback cancellation can conceal an unstable nominal pole.
// Only authorize a corrected exceptional realization when the original
// return difference and its solves are exact for the represented inputs.
using CertificateSum = detail::QuadraticCostAccumulator;

void certificate_add(CertificateSum& sum, double a, double b = 1.0, double c = 1.0) {
    if (a != 0.0 && b != 0.0 && c != 0.0)
        sum.add(CertificateSum::split(a), CertificateSum::split(b), c, false);
}

bool exact_matrix_equation(const Matrix& left, const Matrix& solution, const Matrix& rhs) {
    for (Eigen::Index j = 0; j < rhs.cols(); ++j)
        for (Eigen::Index i = 0; i < rhs.rows(); ++i) {
            CertificateSum residual;
            for (Eigen::Index k = 0; k < left.cols(); ++k)
                certificate_add(residual, left(i,k), solution(k,j));
            certificate_add(residual, -rhs(i,j));
            if (residual.finish_scaled().fraction != 0.0) return false;
        }
    return true;
}

bool exact_return_difference_solve(const Matrix& feedthrough, const Matrix& direct,
                                   const Matrix& inverse, const Matrix& identity,
                                   const Matrix& solution, const Matrix& rhs) {
    if (feedthrough.isZero(0.0))
        return inverse == identity && solution == rhs;
    for (Eigen::Index i = 0; i < direct.rows(); ++i) {
        CertificateSum residual;
        certificate_add(residual, direct(i,i));
        certificate_add(residual, -feedthrough(i,i));
        certificate_add(residual, -1.0);
        if (residual.finish_scaled().fraction != 0.0) return false;
    }
    return exact_matrix_equation(direct, inverse, identity) &&
           exact_matrix_equation(direct, solution, rhs);
}

// The exact sum is rounded only after subtraction of all terms. A
// rounded-but-inexact intermediate does not suffice for this fallback.
bool exact_represented_sum(CertificateSum& sum, double& value) {
    CertificateSum residual = sum;
    value = sum.finish();
    if (!std::isfinite(value)) return false;
    certificate_add(residual, -value);
    return residual.finish_scaled().fraction == 0.0;
}

bool exact_affine_product(const Matrix& left, const Matrix& right,
                          Matrix& result, const Matrix* offset = nullptr) {
    result.resize(left.rows(), right.cols());
    for (Eigen::Index j = 0; j < result.cols(); ++j)
        for (Eigen::Index i = 0; i < result.rows(); ++i) {
            CertificateSum sum;
            if (offset) certificate_add(sum, (*offset)(i,j));
            for (Eigen::Index k = 0; k < left.cols(); ++k)
                certificate_add(sum, left(i,k), right(k,j), offset ? -1.0 : 1.0);
            if (!exact_represented_sum(sum, result(i,j))) return false;
        }
    return true;
}

bool feedback_cancellation_risk(const Matrix& b, const Matrix& x, const Eigen::Ref<const Matrix>& closed) {
    // Route severe cancellation, not harmless tiny feedback on a
    // normally scaled state. The original slack tolerance is unchanged.
    constexpr double cancellation = 0x1p-16;
    const auto suspect = [](double magnitude, double local) {
        return !std::isfinite(local) || magnitude <= local * cancellation ||
               (local < std::numeric_limits<double>::min() &&
                magnitude < std::numeric_limits<double>::min());
    };
    if (b.size() == 1 && x.size() == 1) {
        if (b(0,0) == 0.0 || x(0,0) == 0.0) return false;
        const double magnitude = std::abs(closed(0,0));
        return !std::isfinite(magnitude) || suspect(magnitude, std::abs(b(0,0)*x(0,0)));
    }
    const double b_max = b.cwiseAbs().maxCoeff(), x_max = x.cwiseAbs().maxCoeff();
    if (b_max == 0.0 || x_max == 0.0) return false;
    // A conservative screen for the usual range, followed by local
    // support tests so structural zero entries do not trigger recovery.
    const double bound = (b_max * x_max) * double(b.cols());
    const double cutoff = bound * cancellation;
    const bool normal_cutoff = std::isnormal(cutoff);
    if (normal_cutoff && closed.cwiseAbs().minCoeff() > cutoff)
        return !closed.allFinite();
    // Build a row's support only on its first suspect entry. In an
    // independent-channel realization this avoids cubic zero-product checks.
    std::vector<Eigen::Index> support;
    support.reserve(static_cast<std::size_t>(b.cols()));
    for (Eigen::Index i = 0; i < closed.rows(); ++i) {
        bool have_support = false;
        for (Eigen::Index j = 0; j < closed.cols(); ++j) {
            const double magnitude = std::abs(closed(i,j));
            if (!std::isfinite(magnitude)) return true;
            if (normal_cutoff && magnitude > cutoff) continue;
            if (!have_support) {
                support.clear();
                for (Eigen::Index k = 0; k < b.cols(); ++k)
                    if (b(i,k) != 0.0) support.push_back(k);
                have_support = true;
            }
            double local = 0.0;
            bool active = false;
            for (Eigen::Index k : support) {
                if (x(k,j) != 0.0) {
                    active = true;
                    local += std::abs(b(i,k)) * std::abs(x(k,j));
                }
            }
            if (active && suspect(magnitude, local)) return true;
        }
    }
    return false;
}

bool exact_normalized_block(const Matrix& unscaled, const Eigen::Ref<const Matrix>& normalized, double gain) {
    for (Eigen::Index j = 0; j < unscaled.cols(); ++j)
        for (Eigen::Index i = 0; i < unscaled.rows(); ++i) {
            if (!std::isfinite(normalized(i,j))) return false;
            CertificateSum residual;
            certificate_add(residual, normalized(i,j), gain);
            certificate_add(residual, -unscaled(i,j));
            if (residual.finish_scaled().fraction != 0.0) return false;
        }
    return true;
}

bool exact_complementary_direct(const Matrix& identity, const Matrix& inverse, Matrix& result) {
    result.resizeLike(identity);
    for (Eigen::Index j = 0; j < result.cols(); ++j)
        for (Eigen::Index i = 0; i < result.rows(); ++i) {
            CertificateSum sum;
            certificate_add(sum, identity(i,j));
            certificate_add(sum, -inverse(i,j));
            if (!exact_represented_sum(sum, result(i,j))) return false;
        }
    return true;
}

// The exceptional realization and storage product must be exact.
// Accumulate the resulting symmetric dissipation entries with one
// final rounding, rather than losing a second cancellation in GEMM.
bool exact_dissipation_products(const Matrix& equations, const Matrix& storage,
                                const Matrix& performance, bool discrete,
                                Matrix& dynamics, Matrix& output) {
    Matrix rate;
    if (!exact_affine_product(storage, equations, rate)) return false;
    const Eigen::Index n = storage.rows(), d = equations.cols();
    dynamics.resize(d,d);
    output.resize(d,d);
    for (Eigen::Index j = 0; j < d; ++j)
        for (Eigen::Index i = 0; i <= j; ++i) {
            CertificateSum dynamic_sum, output_sum;
            if (discrete) {
                for (Eigen::Index k = 0; k < n; ++k)
                    certificate_add(dynamic_sum, equations(k,i), rate(k,j));
            } else {
                if (i < n) certificate_add(dynamic_sum, rate(i,j));
                if (j < n) certificate_add(dynamic_sum, rate(j,i));
            }
            for (Eigen::Index k = 0; k < performance.rows(); ++k)
                certificate_add(output_sum, performance(k,i), performance(k,j));
            const double a = dynamic_sum.finish(), b = output_sum.finish();
            if (!std::isfinite(a) || !std::isfinite(b)) return false;
            dynamics(i,j) = dynamics(j,i) = a;
            output(i,j) = output(j,i) = b;
        }
    return true;
}

template <typename Model>
LoopRobustnessCertificate certify(const Model& loop, const Matrix& storage, double gain_bound,
                                  LoopPerturbation perturbation, bool discrete) {
    validate(loop);
    const Eigen::Index n = loop.A.rows(), m = loop.B.cols();
    require(m > 0 && loop.C.rows() == m, "Loop model must be nonempty and square");
    require(storage.rows() == n && storage.cols() == n && storage.allFinite() &&
                storage.isApprox(storage.transpose(), 1e-13),
            "Storage must be finite and symmetric with the loop state dimensions");
    require(gain_bound > 0.0 && std::isfinite(gain_bound), "Gain bound must be positive and finite");
    require(perturbation == LoopPerturbation::additive ||
                perturbation == LoopPerturbation::output_multiplicative,
            "Invalid loop perturbation type");

    LoopRobustnessCertificate result;
    const Matrix identity = Matrix::Identity(m, m);
    const Matrix direct = identity + loop.D;
    const Eigen::FullPivLU<Matrix> factor(direct);
    if (!factor.isInvertible()) {
        return result;
    }
    const Matrix inverse = factor.solve(identity);
    const Matrix solved_output = factor.solve(loop.C);
    const double tolerance = 64.0 * std::numeric_limits<double>::epsilon() * (n + m);
    if (!inverse.allFinite() || !solved_output.allFinite() ||
        !(factor.rcond() > tolerance) ||
        !((direct * inverse - identity).cwiseAbs().maxCoeff() <= tolerance)) {
        result.status = NumericalStatus::numerical_failure;
        return result;
    }
    const Matrix physical_storage = (0.5 * storage + 0.5 * storage.transpose()).eval();
    const Matrix zero = Matrix::Zero(n, n);
    const double storage_margin = scaled_slack(physical_storage, zero, zero);
    if (!std::isfinite(storage_margin)) {
        result.status = NumericalStatus::numerical_failure;
        return result;
    }
    result.minimum_scaled_eigenvalue = storage_margin;
    if (storage_margin <= tolerance) {
        return result;
    }

    // Scale the exogenous input by the reciprocal gain before forming the supply rate.
    const auto normalize = [gain_bound](double value) { return value / gain_bound; };
    Matrix equations(n, n + m), performance(m, n + m);
    equations.leftCols(n) = loop.A - loop.B * solved_output;
    bool corrected_closure = false;
    if (feedback_cancellation_risk(loop.B, solved_output, equations.leftCols(n))) {
        Matrix exact_closed;
        if (!exact_return_difference_solve(loop.D, direct, inverse, identity, solved_output, loop.C) ||
            !exact_affine_product(loop.B, solved_output, exact_closed, &loop.A)) {
            result.status = NumericalStatus::numerical_failure;
            return result;
        }
        corrected_closure = exact_closed != equations.leftCols(n);
        equations.leftCols(n) = exact_closed;
    }
    Matrix input_to_state;
    if (corrected_closure) {
        if (!exact_affine_product(loop.B, inverse, input_to_state)) {
            result.status = NumericalStatus::numerical_failure;
            return result;
        }
    } else {
        input_to_state.noalias() = loop.B * inverse;
    }
    equations.rightCols(m) = input_to_state.unaryExpr(normalize);
    if (corrected_closure &&
        !exact_normalized_block(input_to_state, equations.rightCols(m), gain_bound)) {
        result.status = NumericalStatus::numerical_failure;
        return result;
    }
    if (perturbation == LoopPerturbation::additive) {
        performance << -solved_output, inverse.unaryExpr(normalize);
        if (corrected_closure &&
            !exact_normalized_block(inverse, performance.rightCols(m), gain_bound)) {
            result.status = NumericalStatus::numerical_failure;
            return result;
        }
    } else if (corrected_closure) {
        Matrix complementary;
        if (!exact_complementary_direct(identity, inverse, complementary)) {
            result.status = NumericalStatus::numerical_failure;
            return result;
        }
        performance << solved_output, complementary.unaryExpr(normalize);
        if (!exact_normalized_block(complementary, performance.rightCols(m), gain_bound)) {
            result.status = NumericalStatus::numerical_failure;
            return result;
        }
    } else {
        performance << solved_output, (identity - inverse).unaryExpr(normalize);
    }
    Matrix supply = Matrix::Zero(n + m, n + m);
    supply.diagonal().tail(m).setOnes();
    if (discrete) supply.topLeftCorner(n, n) = physical_storage;
    Matrix dynamics, output;
    if (corrected_closure) {
        if (!exact_dissipation_products(equations, physical_storage, performance,
                                        discrete, dynamics, output)) {
            result.status = NumericalStatus::numerical_failure;
            return result;
        }
    } else {
        if (discrete) {
            dynamics = equations.transpose() * physical_storage * equations;
        } else {
            Matrix rate = Matrix::Zero(n + m, n + m);
            rate.topRows(n).noalias() = physical_storage * equations;
            dynamics = rate + rate.transpose();
        }
        output = performance.transpose() * performance;
    }
    const double dissipation_margin = scaled_slack(supply, dynamics, output);
    if (!std::isfinite(dissipation_margin)) {
        result.status = NumericalStatus::numerical_failure;
        return result;
    }
    result.minimum_scaled_eigenvalue = std::min(storage_margin, dissipation_margin);
    if (dissipation_margin > tolerance) {
        result.status = NumericalStatus::success;
        result.perturbation_radius = std::nextafter(1.0 / gain_bound, 0.0);
    }
    return result;
}
} // namespace

FrequencyRobustnessResult analyze_frequency_robustness(
    const Vector& angular_frequencies, const std::vector<ComplexMatrix>& loop_response,
    double relative_singular_tolerance) {
    validate_grid(angular_frequencies);
    require(std::isfinite(relative_singular_tolerance), "Singular tolerance must be finite");
    require(loop_response.size() == static_cast<std::size_t>(angular_frequencies.size()),
            "One loop matrix is required per frequency");
    const Eigen::Index n = loop_response.front().rows();
    require(n > 0 && loop_response.front().cols() == n, "Loop matrices must be nonempty and square");
    const double tolerance = relative_singular_tolerance < 0
                                 ? std::numeric_limits<double>::epsilon() * n
                                 : relative_singular_tolerance;
    // For a real scalar loop, the nonzero relative difference is normal
    // and its rounded evaluation has only a small fixed number of
    // arithmetic errors. A wrong-sign comparison with tolerance would
    // place the exact and rounded quotients on opposite sides of that
    // threshold, so their difference is bounded relative to tolerance
    // itself. This conservative guard need be computed only once.
    const double real_scalar_tie_guard=64.0*std::numeric_limits<double>::epsilon()*tolerance;
    FrequencyRobustnessResult result;
    result.points.reserve(loop_response.size());
    const ComplexMatrix identity = ComplexMatrix::Identity(n, n);
    for (Eigen::Index k = 0; k < angular_frequencies.size(); ++k) {
        const ComplexMatrix& loop = loop_response[static_cast<std::size_t>(k)];
        require(loop.rows() == n && loop.cols() == n && loop.allFinite(),
                "Loop matrices must have consistent square dimensions and finite entries");
        const ComplexMatrix difference = identity + loop;
        const double physical_scale = 1 + loop.stableNorm();
        if (!difference.allFinite()) {
            throw std::overflow_error("Return difference is out of range");
        }
        // ||L||_F may exceed binary64 while every returned singular value
        // is representable. Keep the rank-test denominator in scaled units
        // instead of rejecting an otherwise valid MIMO response.
        double normalizer = 1.0;
        double scale = physical_scale;
        if (!std::isfinite(physical_scale)) {
            normalizer = std::max(loop.real().cwiseAbs().maxCoeff(),
                                  loop.imag().cwiseAbs().maxCoeff());
            if (!(normalizer > 0.0) || !std::isfinite(normalizer))
                throw std::overflow_error("Return difference scale is out of range");
            double frobenius = 0.0;
            for (Eigen::Index i = 0; i < loop.size(); ++i) {
                const Complex value = loop.data()[i];
                frobenius = std::hypot(frobenius, value.real() / normalizer,
                                        value.imag() / normalizer);
            }
            scale = 1.0 / normalizer + frobenius;
        }
        FrequencyRobustnessPoint point;
        point.angular_frequency = angular_frequencies(k);
        Eigen::JacobiSVD<ComplexMatrix> svd;
        Vector restored_singular_values;
        const Vector* singular_values = nullptr;
        const bool independent_channels = n == 1 || exactly_diagonal_loop(loop);
        if (independent_channels) {
            // Exactly diagonal return differences have independent scalar
            // singular values. A global SVD scale can round a finite tiny
            // direction to zero when another channel is enormous.
            point.return_difference_min = std::numeric_limits<double>::infinity();
            point.return_difference_max = 0.0;
            for (Eigen::Index i = 0; i < n; ++i) {
                const double magnitude = std::abs(difference(i,i));
                point.return_difference_min = std::min(point.return_difference_min,magnitude);
                point.return_difference_max = std::max(point.return_difference_max,magnitude);
            }
        } else {
            if (normalizer == 1.0) {
                svd.compute(difference, Eigen::ComputeFullU | Eigen::ComputeFullV);
            } else {
                const ComplexMatrix normalized = difference.unaryExpr([normalizer](Complex z) {
                    return Complex(z.real() / normalizer, z.imag() / normalizer);
                });
                svd.compute(normalized, Eigen::ComputeFullU | Eigen::ComputeFullV);
            }
            if (svd.info() != Eigen::Success) {
                throw std::overflow_error("Return difference SVD failed");
            }
            singular_values = &svd.singularValues();
            if (normalizer != 1.0) {
                restored_singular_values = *singular_values * normalizer;
                singular_values = &restored_singular_values;
            }
            point.return_difference_min = (*singular_values)(n - 1);
            point.return_difference_max = (*singular_values)(0);
        }
        if (!std::isfinite(point.return_difference_min) ||
            !std::isfinite(point.return_difference_max)) {
            throw std::overflow_error("Return difference singular values are out of range");
        }
        if (tolerance==0.0)point.singular=point.return_difference_min==0.0;
        else {
            const double relative_difference=(point.return_difference_min/normalizer)/scale;
            point.singular=relative_difference<=tolerance;
            if(n==1 && loop(0,0).imag()==0.0 && std::abs(relative_difference-tolerance)<=real_scalar_tie_guard) {
                // Only real SISO avoids a square root or SVD in the
                // threshold's exact original represented inequality.
                const double l=loop(0,0).real();
                if(l>=0.0)point.singular=tolerance>=1.0;
                else if(l==-1.0 || tolerance>=1.0)point.singular=true;
                else point.singular=exact_real_scalar_singular(l,tolerance);
            }
        }
        if (!point.singular) {
            point.sensitivity_max = 1.0 / point.return_difference_min;
            if (independent_channels) {
                // T is diagonal too. Use each channel's own denominator;
                // subtracting from identity via a globally scaled inverse can
                // erase a representable small loop gain. No matrix product or
                // second SVD is needed for independent channels.
                point.complementary_sensitivity_max = 0.0;
                for (Eigen::Index i = 0; i < n; ++i)
                    point.complementary_sensitivity_max = std::max(point.complementary_sensitivity_max,
                        std::abs(loop(i,i))/std::abs(difference(i,i)));
            } else {
                // Avoid multiplying a large nonnormal L by S. For small L, use L*S to
                // preserve the small complementary sensitivity without subtracting from I.
                const ComplexMatrix sensitivity = svd.matrixV() *
                    singular_values->cwiseInverse().asDiagonal() * svd.matrixU().adjoint();
                ComplexMatrix complementary;
                if (!std::isfinite(physical_scale) || physical_scale >= 2.0) {
                    complementary = identity - sensitivity;
                } else {
                    complementary.noalias() = loop * sensitivity;
                }
                if (!complementary.allFinite()) {
                    throw std::overflow_error("Complementary sensitivity is out of range");
                }
                const Eigen::JacobiSVD<ComplexMatrix> t_svd(complementary);
                if (t_svd.info() != Eigen::Success) {
                    throw std::overflow_error("Complementary sensitivity SVD failed");
                }
                point.complementary_sensitivity_max = t_svd.singularValues()(0);
            }
            if (!std::isfinite(point.sensitivity_max) ||
                !std::isfinite(point.complementary_sensitivity_max)) {
                throw std::overflow_error("Sensitivity singular values are out of range");
            }
        }
        result.peak_sensitivity = std::max(result.peak_sensitivity, point.sensitivity_max);
        result.peak_complementary_sensitivity =
            std::max(result.peak_complementary_sensitivity, point.complementary_sensitivity_max);
        result.minimum_return_difference =
            std::min(result.minimum_return_difference, point.return_difference_min);
        result.points.push_back(point);
    }
    if (n == 1) {
        siso_crossings(angular_frequencies, loop_response, result);
    }
    return result;
}

FrequencyRobustnessResult analyze_frequency_robustness(
    const ContinuousStateSpace& loop, const Vector& angular_frequencies,
    double relative_singular_tolerance) {
    validate_grid(angular_frequencies);
    validate(loop);
    require(loop.C.rows() == loop.B.cols(), "Loop model must be square");
    return analyze_frequency_robustness(angular_frequencies, frequency_response(loop, angular_frequencies),
                                        relative_singular_tolerance);
}

FrequencyRobustnessResult analyze_frequency_robustness(
    const DiscreteStateSpace& loop, const Vector& angular_frequencies,
    double relative_singular_tolerance) {
    validate_grid(angular_frequencies);
    validate(loop);
    require(loop.C.rows() == loop.B.cols(), "Loop model must be square");
    require(angular_frequencies(angular_frequencies.size() - 1) <= pi / loop.sample_time,
            "Discrete frequencies must lie in the Nyquist interval");
    return analyze_frequency_robustness(angular_frequencies, frequency_response(loop, angular_frequencies),
                                        relative_singular_tolerance);
}

LoopRobustnessCertificate certify_loop_robustness(
    const ContinuousStateSpace& loop, const Matrix& storage, double gain_bound,
    LoopPerturbation perturbation) {
    return certify(loop, storage, gain_bound, perturbation, false);
}

LoopRobustnessCertificate certify_loop_robustness(
    const DiscreteStateSpace& loop, const Matrix& storage, double gain_bound,
    LoopPerturbation perturbation) {
    return certify(loop, storage, gain_bound, perturbation, true);
}

} // namespace control_library

