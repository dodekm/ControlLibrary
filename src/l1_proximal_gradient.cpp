#include <control_library/l1_proximal_gradient.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <algorithm>
#include <cmath>
#include <cfenv>
#include <optional>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {
using Sum = detail::QuadraticCostAccumulator;
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double eps = std::numeric_limits<double>::epsilon();
constexpr double tiny = std::numeric_limits<double>::denorm_min();

struct Point {
    Vector x;
    ObjectiveEvaluation value;
};
enum class EvaluationState { valid, invalid, exhausted };
struct Evaluation {
    EvaluationState state{EvaluationState::invalid};
    std::optional<Point> point;
};
Evaluation evaluate(const std::function<ObjectiveEvaluation(const Vector&)>& objective,
                    Vector x, std::size_t budget, std::size_t& calls) {
    if (calls == budget) return {EvaluationState::exhausted, std::nullopt};
    ++calls;
    ObjectiveEvaluation value;
    try {
        value = objective(x);
    } catch (const std::domain_error&) {
        return {EvaluationState::invalid, std::nullopt};
    } catch (const NonfiniteEvaluation&) {
        return {EvaluationState::invalid, std::nullopt};
    }
    if (value.gradient.size() != x.size()) {
        throw std::invalid_argument("L1 proximal-gradient objective gradient dimension changed");
    }
    if (!std::isfinite(value.value) || !value.gradient.allFinite()) {
        return {EvaluationState::invalid, std::nullopt};
    }
    return {EvaluationState::valid, Point{std::move(x), std::move(value)}};
}

struct Stationarity {
    double norm{};
    bool met{true};
};
Stationarity stationarity(const Point& point, const Vector& penalties, double tolerance,
                         Vector* subgradient = nullptr) {
    Stationarity result;
    for (Eigen::Index i = 0; i < point.x.size(); ++i) {
        const double g = point.value.gradient(i), penalty = penalties(i);
        const double s = point.x(i) > 0. ? penalty : (point.x(i) < 0. ? -penalty :
                                                       std::clamp(-g, -penalty, penalty));
        if (subgradient) (*subgradient)(i) = s;
        const double residual = g+s;
        const double magnitude = std::abs(residual);
        result.norm = std::max(result.norm, magnitude);
        if (magnitude > tolerance) {
            result.met = false;
        } else if (magnitude == tolerance) {
            // Correct rounding can tie a threshold although the exact sum
            // is slightly outside it. Check the original represented terms.
            const double sign = std::signbit(residual) ? -1. : 1.;
            Sum sum;
            const auto one = Sum::split(1.);
            sum.add(Sum::split(g), one, sign, false);
            sum.add(Sum::split(s), one, sign, false);
            sum.add(Sum::split(tolerance), one, -1., false);
            if (sum.finish_scaled().fraction > 0.) result.met = false;
        }
    }
    return result;
}

// Soft-thresholding can be written as two signed branches:
// q+ = x-alpha*D*(g+lambda), q- = x-alpha*D*(g-lambda).
// If q+>0 take it, else if q-<0 take it, else return zero. In exceptional
// range/cancellation cases evaluate the signed three-factor sum directly,
// never forming overflowing alpha*D or a rounded-away gradient+penalty.
template<bool Exact=false>
double branch(double x, double g, double penalty, double diagonal, double alpha, double sign) {
    if constexpr (!Exact) {
        const double scale = alpha * diagonal;
        const double derivative = std::fma(sign, penalty, g);
        if (std::isfinite(scale) && scale >= std::numeric_limits<double>::min() &&
            std::isfinite(derivative)) {
            const double candidate = std::fma(-scale, derivative, x);
            const double bound = 16. * eps * (std::abs(x) + scale * (std::abs(g) + penalty)) +
                                 16. * tiny * (1. + std::abs(derivative));
            if (std::isfinite(candidate) && std::isfinite(bound) && std::abs(candidate) > bound) {
                return candidate;
            }
        }
    }
    Sum sum;
    sum.add(Sum::split(x), Sum::split(1.), 1., false);
    const auto a = Sum::split(alpha), d = Sum::split(diagonal);
    sum.add(a, d, -g, false);
    sum.add(a, d, -sign * penalty, false);
    return sum.finish();
}

template<bool Exact=false>
Vector proximal_target(const Point& base, const Vector& penalties, const Vector& diagonal, double alpha) {
    Vector q(base.x.size());
    for (Eigen::Index i = 0; i < q.size(); ++i) {
        const double x = base.x(i), g = base.value.gradient(i), penalty = penalties(i);
        const double scale = diagonal.size() == 0 ? 1. : diagonal(i);
        if ((x == 0. && std::abs(g) <= penalty) || (x > 0. && g == -penalty) ||
            (x < 0. && g == penalty)) {
            q(i) = x;
            continue;
        }
        if (penalty == 0.) {
            q(i) = scale == 1. ? std::fma(-alpha, g, x) : branch<Exact>(x, g, 0., scale, alpha, 1.);
            continue;
        }
        const double positive = branch<Exact>(x, g, penalty, scale, alpha, 1.);
        if (positive > 0.) q(i) = positive;
        else q(i) = std::min(0., branch<Exact>(x, g, penalty, scale, alpha, -1.));
    }
    return q;
}

void add_gradient_displacement(Sum& sum, const Vector& g, const Vector& a, const Vector& b, double weight) {
    for (Eigen::Index i = 0; i < g.size(); ++i) {
        const auto factor = Sum::split(g(i));
        sum.add(factor, Sum::split(b(i)), weight, false);
        sum.add(factor, Sum::split(a(i)), -weight, false);
    }
}
void add_penalty_change(Sum& sum, const Vector& penalties, const Vector& a, const Vector& b, double weight) {
    for (Eigen::Index i = 0; i < penalties.size(); ++i) {
        const auto factor = Sum::split(penalties(i));
        sum.add(factor, Sum::split(std::abs(b(i))), weight, false);
        sum.add(factor, Sum::split(std::abs(a(i))), -weight, false);
    }
}

// Monotone composite Armijo on the actual represented proximal displacement:
// Delta = g^T(q-x)+h(q)-h(x) < 0 and F(q)-F(x) <= c1*Delta.
// Compare changes directly instead of rounding two potentially huge totals.
bool armijo(const Point& base, const Point& trial, const Vector& penalties, double coefficient) {
    const Vector& g = base.value.gradient;
    const Vector displacement = trial.x - base.x;
    const Vector abs_change = trial.x.cwiseAbs()-base.x.cwiseAbs();
    if (displacement.allFinite()) {
        const double n = static_cast<double>(g.size());
        const double penalty_diff = penalties.dot(abs_change);
        const double model = g.dot(displacement)+penalty_diff;
        const double magnitude = g.cwiseAbs().dot(displacement.cwiseAbs())+
                                 penalties.dot(abs_change.cwiseAbs());
        const double factor = (16. * n + 32.) * eps;
        const double error = factor < .125 ? factor*magnitude+(8.*n+32.)*
                (tiny+tiny*g.cwiseAbs().maxCoeff()+tiny*penalties.maxCoeff()) : inf;
        if (std::isfinite(model) && std::isfinite(error)) {
            if (model > error) return false;
            if (model < -error) {
                const double margin = (trial.value.value-base.value.value)+penalty_diff-coefficient*model;
                const double bound = (1.+coefficient)*error+16.*eps*
                        (std::abs(base.value.value)+std::abs(trial.value.value)+std::abs(penalty_diff)+
                         std::abs(coefficient*model))+16.*tiny;
                if (std::isfinite(margin) && std::isfinite(bound)) {
                    if (margin < -bound) return true;
                    if (margin > bound) return false;
                }
            }
        }
    }
    Sum delta;
    add_gradient_displacement(delta,g,base.x,trial.x,1.);
    add_penalty_change(delta,penalties,base.x,trial.x,1.);
    if (delta.finish_scaled().fraction >= 0.) return false;
    Sum margin;
    const auto one = Sum::split(1.);
    margin.add(Sum::split(trial.value.value),one,1.,false);
    margin.add(Sum::split(-base.value.value),one,1.,false);
    add_penalty_change(margin,penalties,base.x,trial.x,1.);
    add_penalty_change(margin,penalties,base.x,trial.x,-coefficient);
    add_gradient_displacement(margin,g,base.x,trial.x,-coefficient);
    return margin.finish_scaled().fraction <= 0.;
}

std::optional<double> spectral_step(const Point& old, const Point& next, const Vector& scale_sqrt,
                                    bool bb2, const L1ProximalGradientOptions& options) {
    Vector s = next.x-old.x, y = next.value.gradient-old.value.gradient;
    if (!s.allFinite() || !y.allFinite()) return std::nullopt;
    if (scale_sqrt.size() != 0) {
        for (Eigen::Index i = 0; i < s.size(); ++i) {
            const double a = s(i)/scale_sqrt(i), b = y(i)*scale_sqrt(i);
            if ((s(i)!=0.&&a==0.)||(y(i)!=0.&&b==0.)) return std::nullopt;
            s(i)=a; y(i)=b;
        }
        if (!s.allFinite() || !y.allFinite()) return std::nullopt;
    }
    const double smax=s.cwiseAbs().maxCoeff(), ymax=y.cwiseAbs().maxCoeff();
    if (smax==0. || ymax==0.) return std::nullopt;
    s=s.unaryExpr([=](double x){return x/smax;});
    y=y.unaryExpr([=](double x){return x/ymax;});
    const double curvature=s.dot(y);
    const double minimum=std::max(1e-12,(8.*static_cast<double>(s.size())+16.)*eps)*s.norm()*y.norm();
    if (!(curvature>minimum)) return std::nullopt;
    const double factor=bb2?curvature/y.squaredNorm():s.squaredNorm()/curvature;
    int se=0,ye=0;
    const double sf=std::frexp(smax,&se),yf=std::frexp(ymax,&ye);
    const double alpha=std::scalbn((sf/yf)*factor,se-ye);
    if (std::isnan(alpha)||alpha<0.) return std::nullopt;
    return std::clamp(alpha,options.minimum_step,options.maximum_step);
}
bool valid_options(const L1ProximalGradientOptions& o, Eigen::Index n) {
    return o.maximum_evaluations>0 && o.maximum_line_search_trials>0 &&
           std::isfinite(o.stationarity_tolerance)&&o.stationarity_tolerance>0.&&
           std::isfinite(o.minimum_step)&&o.minimum_step>0.&&
           std::isfinite(o.maximum_step)&&o.maximum_step>=o.minimum_step&&
           std::isfinite(o.initial_step)&&o.initial_step>=o.minimum_step&&o.initial_step<=o.maximum_step&&
           std::isfinite(o.armijo_coefficient)&&o.armijo_coefficient>0.&&o.armijo_coefficient<1.&&
           (o.inverse_hessian_diagonal.size()==0||(o.inverse_hessian_diagonal.size()==n&&
            o.inverse_hessian_diagonal.allFinite()&&o.inverse_hessian_diagonal.minCoeff()>0.));
}
// Only called before an otherwise terminal no-motion proposal in an untouched
// search. Keep this recovery out of the ordinary moving-proposal code path.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
bool recover_terminal_motion(const Point& base,const Vector& penalties,const Vector& diagonal,
                             double alpha,Vector& q) {
    if (std::fegetround()!=FE_TONEAREST) return false;
    const double max_penalty=penalties.maxCoeff();
    // With no penalties and alpha=1, every nonstationary derivative and
    // alpha*D are exact: the existing path is one RN FMA or its exact range
    // fallback, and the unit diagonal already uses a single RN FMA at any alpha.
    if (max_penalty==0.&&(alpha==1.||diagonal.size()==0||(diagonal.array()==1.).all())) return false;

    const double min_x=base.x.cwiseAbs().minCoeff();
    const double max_term=std::max(base.value.gradient.cwiseAbs().maxCoeff(),max_penalty);
    const double max_diagonal=diagonal.size()==0?1.:diagonal.maxCoeff();
    // No speculative floating products, ratios or threshold scaling. For
    // nonzero finite bounds, |alpha*D_i*(g_i +/- lambda_i)| is strictly less
    // than 2^(ilogb(alpha)+ilogb(maxD)+ilogb(maxTerm)+4). The minimum half
    // adjacent spacing at a nonzero x is at least 2^max(-1075,ilogb(|x|)-54),
    // including the smaller spacing below a binade boundary and subnormals.
    // A strict upper bound no larger than this half spacing proves the exact
    // nearest-rounded target unchanged, on both soft-threshold branches.
    if (min_x>0.&&max_term>0.&&max_diagonal>0.&&alpha>0.&&std::isfinite(min_x)&&
        std::isfinite(max_term)&&std::isfinite(max_diagonal)&&std::isfinite(alpha)) {
        constexpr int half_subnormal=std::numeric_limits<double>::min_exponent-
                                       std::numeric_limits<double>::digits-1;
        constexpr int half_binade=std::numeric_limits<double>::digits+1;
        const int displacement_bound=std::ilogb(alpha)+std::ilogb(max_diagonal)+std::ilogb(max_term)+4;
        const int half_spacing=std::max(half_subnormal,std::ilogb(min_x)-half_binade);
        if (displacement_bound<=half_spacing) return false;
    }
    Vector exact=proximal_target<true>(base,penalties,diagonal,alpha);
    if (!exact.allFinite()||(exact.array()==base.x.array()).all()) return false;
    q=std::move(exact);
    return true;
}
struct LineResult {
    std::optional<Point> point;
    double step{};
    NumericalStatus status{NumericalStatus::tolerance_not_met};
};
LineResult line_search(const std::function<ObjectiveEvaluation(const Vector&)>& objective,
                       const Point& base, const Vector& penalties, double initial_alpha,
                       const L1ProximalGradientOptions& options, std::size_t& calls) {
    double alpha=initial_alpha;
    bool had_valid=false,had_invalid=false,had_motion=false;
    for(std::size_t i=0;i<options.maximum_line_search_trials&&calls<options.maximum_evaluations;++i) {
        Vector q=proximal_target(base,penalties,options.inverse_hessian_diagonal,alpha);
        if (!q.allFinite()) {
            had_invalid=true;
        } else {
            if ((q.array()==base.x.array()).all()) {
                if (had_motion || had_invalid) break;
                // First grow the projection step when no move occurred, as
                // before. Only before otherwise terminating an untouched
                // search, replay the signed original branches in nearest
                // rounding: a rounded scale or derivative can hide the
                // half-ULP displacement even far from the zero threshold.
                const double next=std::min(options.maximum_step,alpha*2.);
                // A genuine rounded-away move stays an ordinary stall. The
                // replay spends no extra proposal/callback unless it finds
                // a finite represented motion for this same proposal.
                if (!((!(next>alpha)||i+1==options.maximum_line_search_trials)&&
                      recover_terminal_motion(base,penalties,options.inverse_hessian_diagonal,alpha,q))) {
                    if (!(next>alpha)) break;
                    alpha=next;
                    continue;
                }
            }
            had_motion=true;
            auto trial=evaluate(objective,std::move(q),options.maximum_evaluations,calls);
            if (trial.state==EvaluationState::valid) {
                had_valid=true;
                if (armijo(base,*trial.point,penalties,options.armijo_coefficient)) {
                    return {std::move(trial.point),alpha,NumericalStatus::success};
                }
            } else if (trial.state==EvaluationState::invalid) {
                had_invalid=true;
            }
        }
        const double next=std::max(options.minimum_step,alpha*.5);
        if (!(next<alpha)) break;
        alpha=next;
    }
    return {std::nullopt,0.,calls==options.maximum_evaluations?NumericalStatus::max_iterations:
                    (had_invalid&&!had_valid?NumericalStatus::numerical_failure:NumericalStatus::tolerance_not_met)};
}
} // namespace

L1ProximalGradientResult solve_l1_proximal_gradient(
    const std::function<ObjectiveEvaluation(const Vector&)>& objective, const Vector& initial,
    const Vector& penalties, const L1ProximalGradientOptions& options) {
    const Eigen::Index n=initial.size();
    if (!objective||n==0||!initial.allFinite()||penalties.size()!=n||!penalties.allFinite()||
        penalties.minCoeff()<0.||!valid_options(options,n)) {
        throw std::invalid_argument("Invalid L1 proximal-gradient problem or options");
    }
    L1ProximalGradientResult result;result.solution=initial;
    auto initial_evaluation=evaluate(objective,initial,options.maximum_evaluations,result.evaluations);
    if(initial_evaluation.state!=EvaluationState::valid)return result;
    Point current=std::move(*initial_evaluation.point);
    const Vector scale_sqrt=options.inverse_hessian_diagonal.cwiseSqrt();
    double alpha=options.initial_step;
    const auto publish=[&]() {
        result.solution=current.x;
        result.smooth_gradient=current.value.gradient;
        result.smooth_objective=current.value.value;
        result.penalty_subgradient.resize(n);
        result.stationarity_residual=stationarity(current,penalties,options.stationarity_tolerance,
                                                  &result.penalty_subgradient).norm;
        Sum penalty_sum, objective_sum;
        objective_sum.add(Sum::split(result.smooth_objective),Sum::split(1.),1.,false);
        for(Eigen::Index i=0;i<n;++i) {
            const auto p=Sum::split(penalties(i)), x=Sum::split(std::abs(current.x(i)));
            penalty_sum.add(p,x,1.,false);
            objective_sum.add(p,x,1.,false);
        }
        result.l1_penalty=penalty_sum.finish();
        result.objective=objective_sum.finish();
    };
    for (;;) {
        if(stationarity(current,penalties,options.stationarity_tolerance).met) {
            publish();result.status=NumericalStatus::success;return result;
        }
        if(result.iterations==options.maximum_iterations||result.evaluations==options.maximum_evaluations) {
            publish();result.status=NumericalStatus::max_iterations;return result;
        }
        auto line=line_search(objective,current,penalties,alpha,options,result.evaluations);
        if(!line.point) {publish();result.status=line.status;return result;}
        Point next=std::move(*line.point);
        if(options.use_spectral_step) {
            const auto step=spectral_step(current,next,scale_sqrt,(result.iterations%2)!=0,options);
            if(step) {alpha=*step;++result.spectral_updates;}
            else {alpha=line.step;++result.skipped_spectral_updates;}
        } else {
            alpha=options.initial_step;
        }
        current=std::move(next);
        ++result.iterations;
    }
}

L1ProximalGradientResult solve_l1_proximal_gradient(
    const std::function<ObjectiveEvaluation(const Vector&)>& objective, const Vector& initial,
    double penalty, const L1ProximalGradientOptions& options) {
    if (!std::isfinite(penalty)||penalty<0.) throw std::invalid_argument("Invalid uniform L1 penalty");
    return solve_l1_proximal_gradient(objective,initial,Vector::Constant(initial.size(),penalty),options);
}
} // namespace control_library
