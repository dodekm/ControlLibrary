#include <control_library/nonlinear_system_newton.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <Eigen/QR>
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {
using Sum = detail::QuadraticCostAccumulator;
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double eps = std::numeric_limits<double>::epsilon();
constexpr double tiny = std::numeric_limits<double>::denorm_min();

struct Point {
    Vector x;
    ValueJacobian evaluation;
    Vector scaled_residual;
};
enum class EvaluationState { valid, invalid, exhausted };
struct Evaluation {
    EvaluationState state{EvaluationState::invalid};
    std::optional<Point> point;
};
Evaluation evaluate(const std::function<ValueJacobian(const Vector&)>& function, const Vector& scales,
                    Vector x, std::size_t budget, std::size_t& calls) {
    if (calls == budget) return {EvaluationState::exhausted, std::nullopt};
    ++calls;
    ValueJacobian value;
    try {
        value = function(x);
    } catch (const std::domain_error&) {
        return {EvaluationState::invalid, std::nullopt};
    } catch (const NonfiniteEvaluation&) {
        return {EvaluationState::invalid, std::nullopt};
    }
    if (value.value.size() != x.size() || value.jacobian.rows() != x.size() ||
        value.jacobian.cols() != x.size()) {
        throw std::invalid_argument("Newton root finder requires a square residual and Jacobian");
    }
    if (!value.value.allFinite() || !value.jacobian.allFinite()) {
        return {EvaluationState::invalid, std::nullopt};
    }
    Vector r(x.size());
    for (Eigen::Index i = 0; i < r.size(); ++i) r(i) = value.value(i) / scales(i);
    if (!r.allFinite()) return {EvaluationState::invalid, std::nullopt};
    return {EvaluationState::valid, Point{std::move(x), std::move(value), std::move(r)}};
}

// Compare physical residual against the exact represented tolerance product,
// avoiding a falsely accepted rounded-down residual ratio near a threshold.
bool residual_met(const Vector& value, const Vector& scales, double tolerance) {
    for (Eigen::Index i = 0; i < value.size(); ++i) {
        const double magnitude = std::abs(value(i));
        if (scales(i) == 1.) {
            if (magnitude > tolerance) return false;
            continue;
        }
        const double threshold = tolerance * scales(i);
        const double margin = magnitude - threshold;
        const double error = 16. * eps * (magnitude + threshold) + 16. * tiny;
        if (std::isfinite(margin) && std::isfinite(error)) {
            if (margin < -error) continue;
            if (margin > error) return false;
        }
        Sum sum;
        sum.add(Sum::split(magnitude), Sum::split(1.), 1., false);
        sum.add(Sum::split(tolerance), Sum::split(scales(i)), -1., false);
        if (sum.finish_scaled().fraction > 0.) return false;
    }
    return true;
}

struct Equilibrated {
    Matrix B;
    Vector q;
    std::vector<int> column_exponents;
    int residual_exponent{};
};

// J_ij/scale_i may overflow even though a normalized column is representable.
// Form B_ij = J_ij/scale_i * 2^(-column_exponents[j]) via the mantissas and
// exponents separately. The Newton variable z represents
// p_j=z_j*2^(residual_exponent-column_exponents[j]), and B z=-q.
std::optional<Equilibrated> equilibrate(const Point& point, const Vector& scales) {
    const Eigen::Index n = point.x.size();
    Equilibrated system{Matrix::Zero(n,n), Vector(n), std::vector<int>(static_cast<std::size_t>(n)), 0};
    const double rmax = point.scaled_residual.cwiseAbs().maxCoeff();
    if (!(rmax > 0.)) return std::nullopt;
    system.residual_exponent = std::ilogb(rmax);
    std::vector<int> scale_exponents(static_cast<std::size_t>(n));
    Vector scale_fractions(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        scale_fractions(i) = std::frexp(scales(i), &scale_exponents[static_cast<std::size_t>(i)]);
        system.q(i) = std::scalbn(point.scaled_residual(i), -system.residual_exponent);
    }
    const Matrix& J = point.evaluation.jacobian;
    for (Eigen::Index j = 0; j < n; ++j) {
        int column_exponent = -4096;
        for (Eigen::Index i = 0; i < n; ++i) {
            if (J(i,j) == 0.) continue;
            int je = 0; std::frexp(J(i,j), &je);
            column_exponent = std::max(column_exponent, je - scale_exponents[static_cast<std::size_t>(i)]);
        }
        if (column_exponent == -4096) column_exponent = 0;
        system.column_exponents[static_cast<std::size_t>(j)] = column_exponent;
        for (Eigen::Index i = 0; i < n; ++i) {
            if (J(i,j) == 0.) continue;
            int je = 0; const double jf = std::frexp(J(i,j), &je);
            const double b = std::scalbn(jf / scale_fractions(i),
                                        je - scale_exponents[static_cast<std::size_t>(i)] - column_exponent);
            // Do not silently drop nonzero coefficients spanning a range
            // larger than the equilibrated binary64 column can encode.
            if (b == 0. || !std::isfinite(b)) return std::nullopt;
            system.B(i,j) = b;
        }
    }
    return system;
}

// Apply the same normalized defect screen as the existing QR route.
bool verified_linear_step(const Matrix& B, const Vector& q, const Vector& z) {
    if (!z.allFinite()) return false;
    const Vector defect = B*z+q;
    const double scale = B.norm()*z.norm()+q.norm();
    const double threshold = 64.*eps*static_cast<double>(q.size())*scale;
    return defect.allFinite() && std::isfinite(threshold) && defect.norm() <= threshold &&
           defect.norm() <= 1e-8 * q.norm();
}

// An exactly diagonal, well-conditioned equilibrated Jacobian needs no
// orthogonal factorization. Resolve each represented equation separately:
// a pivoting Householder transformation can otherwise round away a small
// independent right-hand-side component. No dependent or approximately
// diagonal direction is admitted, and the original full-rank and defect
// criteria still screen the step. Explicit rank thresholds and forced SVD
// do not enter this path.
std::optional<Vector> diagonal_linear_step(const Matrix& B, const Vector& q) {
    const Eigen::Index n = q.size();
    double largest = 0., smallest = inf;
    for (Eigen::Index j=0;j<n;++j) {
        const double magnitude = std::abs(B(j,j));
        if (!(magnitude > 0.) || !std::isfinite(magnitude)) return std::nullopt;
        largest = std::max(largest, magnitude);
        smallest = std::min(smallest, magnitude);
        for (Eigen::Index i=0;i<j;++i) if (B(i,j)!=0.) return std::nullopt;
        for (Eigen::Index i=j+1;i<n;++i) if (B(i,j)!=0.) return std::nullopt;
    }
    // Eigen's default pivoted QR rank threshold on these equilibrated
    // columns is eps*n times the largest pivot (strict comparison), in
    // addition to our existing conservative smallest/largest QR screen.
    if (!(smallest > largest * (eps * static_cast<double>(n))) ||
        !(smallest / largest >= 1e-7)) return std::nullopt;
    Vector z = -q.cwiseQuotient(B.diagonal());
    if (!verified_linear_step(B,q,z)) return std::nullopt;
    return z;
}

std::optional<Vector> linear_step(const Equilibrated& system, const NonlinearSystemNewtonOptions& options,
                                  NonlinearSystemNewtonResult& result) {
    const Matrix& B = system.B;
    const Vector& q = system.q;
    const Eigen::Index n = q.size();
    if (!options.force_svd && options.rank_tolerance < 0.) {
        if (auto diagonal = diagonal_linear_step(B,q)) {
            result.last_linear_rank = n;
            return diagonal;
        }
        ++result.qr_factorizations;
        Eigen::ColPivHouseholderQR<Matrix> qr(B);
        const auto pivots = qr.matrixR().diagonal().cwiseAbs().eval();
        const double largest = pivots.maxCoeff(), smallest = pivots.minCoeff();
        // Rank-deficient, ill-conditioned, or otherwise dubious QR factors
        // are not treated as a full-rank solve. Explicit cutoffs use SVD.
        if (qr.rank() == n && largest > 0. && smallest / largest >= 1e-7) {
            Vector z = qr.solve(-q);
            if (verified_linear_step(B,q,z)) {
                result.last_linear_rank = n;
                return z;
            }
        }
    }
    ++result.svd_factorizations;
    Eigen::JacobiSVD<Matrix> svd(B, Eigen::ComputeThinU | Eigen::ComputeThinV);
    if (svd.info() != Eigen::Success || !svd.singularValues().allFinite()) return std::nullopt;
    if (options.rank_tolerance >= 0.) svd.setThreshold(options.rank_tolerance);
    result.last_linear_rank = svd.rank();
    Vector z = svd.solve(-q);
    if (!z.allFinite()) return std::nullopt;
    return z;
}

// Represent the physical direction, optionally scaling all coordinates down
// together if the undamped Newton direction is larger than binary64 range.
std::optional<Vector> physical_direction(const Equilibrated& system, const Vector& z) {
    int shift = 0;
    constexpr int largest_exponent = std::numeric_limits<double>::max_exponent - 2;
    for (Eigen::Index j = 0; j < z.size(); ++j) {
        if (z(j) == 0.) continue;
        const int exponent = std::ilogb(std::abs(z(j))) + system.residual_exponent -
                             system.column_exponents[static_cast<std::size_t>(j)];
        shift = std::max(shift, exponent - largest_exponent);
    }
    Vector p(z.size());
    for (Eigen::Index j = 0; j < z.size(); ++j) {
        p(j) = std::scalbn(z(j), system.residual_exponent -
                            system.column_exponents[static_cast<std::size_t>(j)] - shift);
    }
    if (!p.allFinite() || p.isZero(0.)) return std::nullopt;
    return p;
}

// Compute physical J*p/scale with a signed binary sum in the exceptional
// range/cancellation case; a raw row product need not be representable.
std::optional<Vector> linear_image(const Point& point, const Vector& scales, const Vector& p) {
    const Matrix& J = point.evaluation.jacobian;
    const double n = static_cast<double>(p.size());
    Vector image(p.size());
    for (Eigen::Index i = 0; i < p.size(); ++i) {
        const double value = J.row(i).dot(p);
        const double magnitude = J.row(i).cwiseAbs().dot(p.cwiseAbs());
        const double factor = (8.*n+16.)*eps;
        const double error = factor < .125 ? factor*magnitude+(4.*n+16.)*tiny : inf;
        if (std::isfinite(value) && std::isfinite(error) && std::abs(value)>error) {
            image(i)=value/scales(i);
            if (std::isfinite(image(i)) && image(i)!=0.) continue;
        }
        Sum sum;
        for (Eigen::Index j=0;j<p.size();++j) sum.add(Sum::split(J(i,j)), Sum::split(p(j)),1.,false);
        const auto dot=sum.finish_scaled();
        int se=0;const double sf=std::frexp(scales(i),&se);
        image(i)=std::scalbn(dot.fraction/sf,dot.exponent-se);
        if (!std::isfinite(image(i))) return std::nullopt;
    }
    return image;
}

bool descent(const Vector& r, const Vector& image) {
    const double n=static_cast<double>(r.size());
    const double factor=(8.*n+16.)*eps;
    const double slope=r.dot(image);
    const double error=factor<.125 ? factor*r.cwiseAbs().dot(image.cwiseAbs())+(4.*n+16.)*tiny : inf;
    if (std::isfinite(slope)&&std::isfinite(error)) {
        if (slope < -error) return true;
        if (slope > error) return false;
    }
    Sum sum;
    for (Eigen::Index i=0;i<r.size();++i) sum.add(Sum::split(r(i)),Sum::split(image(i)),1.,false);
    return sum.finish_scaled().fraction < 0.;
}

bool sufficient_decrease(const Vector& r, const Vector& trial, const Vector& image,
                         double alpha, double coefficient) {
    const double weight=coefficient*alpha;
    if (weight < std::numeric_limits<double>::min()) {
        // alpha is a positive binary power of two from backtracking. Compare
        // (new merit - old merit)/alpha against coefficient*slope, rather
        // than rounding coefficient*alpha to a subnormal or zero first.
        // Shift one exact square factor up by at most 1074 binary exponents;
        // the accumulator already has range for this and the number of terms.
        const int inverse_alpha_exponent = -std::ilogb(alpha);
        Sum sum;
        for (Eigen::Index i=0;i<r.size();++i) {
            const auto before = Sum::split(r(i));
            const auto after = Sum::split(trial(i));
            auto scaled_before = before;
            auto scaled_after = after;
            scaled_before.exponent += inverse_alpha_exponent;
            scaled_after.exponent += inverse_alpha_exponent;
            sum.add(after, scaled_after, .5, false);
            sum.add(before, scaled_before, -.5, false);
            sum.add(before, Sum::split(image(i)), -coefficient, false);
        }
        return sum.finish_scaled().fraction <= 0.;
    }
    const double n=static_cast<double>(r.size());
    const double old_cost=.5*r.squaredNorm(), new_cost=.5*trial.squaredNorm();
    const double work=weight*r.dot(image);
    const double margin=(new_cost-old_cost)-work;
    const double factor=(16.*n+32.)*eps;
    const double error=factor<.125 ? factor*(std::abs(old_cost)+std::abs(new_cost)+
                         weight*r.cwiseAbs().dot(image.cwiseAbs()))+(8.*n+32.)*tiny : inf;
    if (std::isfinite(margin)&&std::isfinite(error)) {
        if (margin < -error) return true;
        if (margin > error) return false;
    }
    // Per-equation squared residual changes preserve small represented
    // decreases instead of subtracting rounded, possibly overflowing totals.
    Sum sum;
    for (Eigen::Index i=0;i<r.size();++i) {
        sum.add(Sum::split(trial(i)),Sum::split(trial(i)), .5,false);
        sum.add(Sum::split(r(i)),Sum::split(r(i)),-.5,false);
        sum.add(Sum::split(r(i)),Sum::split(image(i)),-weight,false);
    }
    return sum.finish_scaled().fraction <= 0.;
}

struct LineResult {
    std::optional<Point> point;
    NumericalStatus status{NumericalStatus::tolerance_not_met};
};
LineResult line_search(const std::function<ValueJacobian(const Vector&)>& function, const Point& base,
                       const Vector& scales, const Vector& p, const NonlinearSystemNewtonOptions& options,
                       std::size_t& calls) {
    const auto image=linear_image(base,scales,p);
    if (!image) return {std::nullopt,NumericalStatus::numerical_failure};
    if (!descent(base.scaled_residual,*image)) return {};
    bool had_valid=false,had_invalid=false;
    double alpha=1.;
    for (std::size_t tries=0;tries<options.maximum_line_search_trials&&calls<options.maximum_evaluations;++tries) {
        Vector x(p.size());
        for (Eigen::Index i=0;i<p.size();++i) x(i)=std::fma(alpha,p(i),base.x(i));
        if (!x.allFinite()) {
            had_invalid=true;
        } else if ((x.array()==base.x.array()).all()) {
            break;
        } else {
            auto trial=evaluate(function,scales,std::move(x),options.maximum_evaluations,calls);
            if (trial.state==EvaluationState::valid) {
                had_valid=true;
                // A verified root is acceptable even if rounding the merit
                // or its derivative prevents the sufficient-decrease test.
                if (residual_met(trial.point->evaluation.value,scales,options.residual_tolerance) ||
                    sufficient_decrease(base.scaled_residual,trial.point->scaled_residual,*image,
                                        alpha,options.armijo_coefficient)) {
                    return {std::move(trial.point),NumericalStatus::success};
                }
            } else if (trial.state==EvaluationState::invalid) {
                had_invalid=true;
            }
        }
        alpha*=.5;
        if (alpha==0.) break;
    }
    return {std::nullopt,calls==options.maximum_evaluations?NumericalStatus::max_iterations:
                    (had_invalid&&!had_valid?NumericalStatus::numerical_failure:NumericalStatus::tolerance_not_met)};
}

bool valid_options(const NonlinearSystemNewtonOptions& o,Eigen::Index n) {
    return o.maximum_evaluations>0&&o.maximum_line_search_trials>0&&
           std::isfinite(o.residual_tolerance)&&o.residual_tolerance>0.&&
           std::isfinite(o.armijo_coefficient)&&o.armijo_coefficient>0.&&o.armijo_coefficient<1.&&
           (o.rank_tolerance==-1.||(std::isfinite(o.rank_tolerance)&&o.rank_tolerance>=0.&&o.rank_tolerance<1.))&&
           (o.residual_scales.size()==0||(o.residual_scales.size()==n&&o.residual_scales.allFinite()&&o.residual_scales.minCoeff()>0.));
}
} // namespace

NonlinearSystemNewtonResult solve_nonlinear_system_newton(
    const std::function<ValueJacobian(const Vector&)>& function,const Vector& initial,
    const NonlinearSystemNewtonOptions& options) {
    const Eigen::Index n=initial.size();
    if(!function||n==0||!initial.allFinite()||!valid_options(options,n)) {
        throw std::invalid_argument("Invalid nonlinear Newton root problem or options");
    }
    const Vector scales=options.residual_scales.size()==0?Vector::Ones(n):options.residual_scales;
    NonlinearSystemNewtonResult result;result.solution=initial;
    auto initial_evaluation=evaluate(function,scales,initial,options.maximum_evaluations,result.evaluations);
    if(initial_evaluation.state!=EvaluationState::valid)return result;
    Point current=std::move(*initial_evaluation.point);
    const auto publish=[&]() {
        result.solution=current.x;
        result.residual=current.evaluation.value;
        result.scaled_residual_norm=current.scaled_residual.cwiseAbs().maxCoeff();
    };
    for(;;) {
        if(residual_met(current.evaluation.value,scales,options.residual_tolerance)) {
            publish();result.status=NumericalStatus::success;return result;
        }
        if(result.iterations==options.maximum_iterations||result.evaluations==options.maximum_evaluations) {
            publish();result.status=NumericalStatus::max_iterations;return result;
        }
        const auto system=equilibrate(current,scales);
        if(!system) {publish();return result;}
        const auto z=linear_step(*system,options,result);
        LineResult line;
        if(z) {
            if(auto p=physical_direction(*system,*z)) {
                line=line_search(function,current,scales,*p,options,result.evaluations);
            }
        } else {
            line.status=NumericalStatus::numerical_failure;
        }
        if(!line.point&&result.evaluations<options.maximum_evaluations) {
            // Least-squares merit descent in the equilibrated variable metric.
            // Do not terminate successfully merely because this direction is zero.
            // The squared Frobenius norm is a conservative Lipschitz bound
            // for the equilibrated linearized residual-merit gradient.
            const double curvature_bound=system->B.squaredNorm();
            if(curvature_bound>0.&&std::isfinite(curvature_bound)) {
                const Vector gradient_step=-(system->B.transpose()*system->q)/curvature_bound;
                if(gradient_step.allFinite()) {
                    if(auto p=physical_direction(*system,gradient_step)) {
                        ++result.gradient_fallbacks;
                        line=line_search(function,current,scales,*p,options,result.evaluations);
                    }
                }
            }
        }
        if(!line.point) {publish();result.status=line.status;return result;}
        current=std::move(*line.point);
        ++result.iterations;
    }
}
} // namespace control_library
