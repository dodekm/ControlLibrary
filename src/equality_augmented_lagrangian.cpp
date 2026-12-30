#include <control_library/equality_augmented_lagrangian.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {
using Sum=detail::QuadraticCostAccumulator;
constexpr double inf=std::numeric_limits<double>::infinity();
constexpr double eps=std::numeric_limits<double>::epsilon();
constexpr double tiny=std::numeric_limits<double>::denorm_min();

struct Point {
    Vector x;
    ObjectiveEvaluation objective;
    ValueJacobian equality;
    Vector scaled_equalities;
};
enum class EvaluationState {valid,invalid,exhausted};
struct Evaluation {
    EvaluationState state{EvaluationState::invalid};
    std::optional<Point> point;
};

bool set_scaled_equalities(Point& point,const Vector& scales) {
    point.scaled_equalities.resize(scales.size());
    for (Eigen::Index i=0;i<scales.size();++i) point.scaled_equalities(i)=point.equality.value(i)/scales(i);
    return point.scaled_equalities.allFinite();
}
Evaluation evaluate(const EqualityConstrainedProblem& problem,Vector x,Eigen::Index expected_m,
                    const Vector& scales,std::size_t budget,std::size_t& calls) {
    if (calls==budget) return {EvaluationState::exhausted,std::nullopt};
    ++calls;
    ObjectiveEvaluation objective;
    ValueJacobian equality;
    try {
        objective=problem.objective(x);
        equality=problem.equalities(x);
    } catch (const std::domain_error&) {
        return {EvaluationState::invalid,std::nullopt};
    } catch (const NonfiniteEvaluation&) {
        return {EvaluationState::invalid,std::nullopt};
    }
    const Eigen::Index m=equality.value.size();
    if (objective.gradient.size()!=x.size()||m==0||(expected_m>=0&&m!=expected_m)||
        equality.jacobian.rows()!=m||equality.jacobian.cols()!=x.size()) {
        throw std::invalid_argument("Invalid equality augmented-Lagrangian callback dimensions");
    }
    if (!std::isfinite(objective.value)||!objective.gradient.allFinite()||!equality.value.allFinite()||
        !equality.jacobian.allFinite()) return {EvaluationState::invalid,std::nullopt};
    Point point{std::move(x),std::move(objective),std::move(equality),{}};
    if (scales.size()!=0&&!set_scaled_equalities(point,scales)) return {EvaluationState::invalid,std::nullopt};
    return {EvaluationState::valid,std::move(point)};
}

bool feasible(const Vector& c,const Vector& scales,double tolerance) {
    for (Eigen::Index i=0;i<c.size();++i) {
        const double magnitude=std::abs(c(i));
        if (scales(i)==1.) {if (magnitude>tolerance) return false;continue;}
        const double threshold=tolerance*scales(i),margin=magnitude-threshold;
        const double error=16.*eps*(magnitude+threshold)+16.*tiny;
        if (std::isfinite(margin)&&std::isfinite(error)) {
            if (margin < -error) continue;
            if (margin > error) return false;
        }
        Sum sum;
        sum.add(Sum::split(magnitude),Sum::split(1.),1.,false);
        sum.add(Sum::split(tolerance),Sum::split(scales(i)),-1.,false);
        if (sum.finish_scaled().fraction>0.) return false;
    }
    return true;
}

std::optional<Vector> physical_multipliers(const Vector& normalized,const Vector& scales) {
    Vector lambda(normalized.size());
    for (Eigen::Index i=0;i<lambda.size();++i) {
        lambda(i)=normalized(i)/scales(i);
        if (!std::isfinite(lambda(i))||(normalized(i)!=0.&&lambda(i)==0.)) return std::nullopt;
    }
    return lambda;
}
std::optional<Vector> multiplier_update(const Vector& mu,const Vector& scaled_c,double rho) {
    Vector next(mu.size());
    for(Eigen::Index i=0;i<mu.size();++i) next(i)=std::fma(rho,scaled_c(i),mu(i));
    if (!next.allFinite()) return std::nullopt;
    return next;
}
void add_gradient(Sum& sum,const Point& point,const Vector& lambda,Eigen::Index j,double sign) {
    sum.add(Sum::split(point.objective.gradient(j)),Sum::split(1.),sign,false);
    for(Eigen::Index i=0;i<lambda.size();++i) {
        sum.add(Sum::split(point.equality.jacobian(i,j)),Sum::split(lambda(i)),sign,false);
    }
}
struct Gradient {
    Vector value;
    double norm{};
    bool met{true};
};
// Compute in physical coordinates. For ambiguous reductions use the original
// represented g,J and published physical multipliers, including exact ties
// against the requested threshold; no scaled inner residual implies success.
Gradient gradient(const Point& point,const Vector& lambda,double tolerance) {
    const Matrix& J=point.equality.jacobian;
    Gradient out{Vector(point.x.size()),0.,true};
    const Vector product=J.transpose()*lambda;
    const Vector magnitude=J.cwiseAbs().transpose()*lambda.cwiseAbs();
    const double m=static_cast<double>(lambda.size());
    const double factor=(8.*m+16.)*eps;
    for(Eigen::Index j=0;j<out.value.size();++j) {
        const double g=point.objective.gradient(j), approx=g+product(j);
        const double error=factor<.125?factor*(std::abs(g)+magnitude(j))+(4.*m+16.)*tiny:inf;
        if (std::isfinite(approx)&&std::isfinite(error)&&std::abs(approx)>error&&
            (tolerance==0.||std::abs(std::abs(approx)-tolerance)>error)) {
            out.value(j)=approx;
            if (std::abs(approx)>tolerance) out.met=false;
        } else {
            Sum sum;
            add_gradient(sum,point,lambda,j,1.);
            out.value(j)=sum.finish();
            const double abs_value=std::abs(out.value(j));
            if (abs_value>tolerance) out.met=false;
            else if (tolerance>0.&&abs_value==tolerance) {
                Sum cmp;
                add_gradient(cmp,point,lambda,j,std::signbit(out.value(j))?-1.:1.);
                cmp.add(Sum::split(tolerance),Sum::split(1.),-1.,false);
                if (cmp.finish_scaled().fraction>0.) out.met=false;
            }
        }
        out.norm=std::max(out.norm,std::abs(out.value(j)));
    }
    if (!out.value.allFinite()) out.met=false;
    return out;
}

// Shift each inner objective by the constant augmented objective at its
// starting point. Exact represented terms preserve changes hidden by huge
// fixed equality or multiplier contributions; callbacks' own rounding cannot
// be reversed. The gradient is the physical gradient of the unshifted AL.
double augmented_change(const Point& base,const Point& point,const Vector& mu,double rho) {
    Sum sum;
    const auto one=Sum::split(1.);
    sum.add(Sum::split(point.objective.value),one,1.,false);
    sum.add(Sum::split(-base.objective.value),one,1.,false);
    for(Eigen::Index i=0;i<mu.size();++i) {
        const auto a=Sum::split(point.scaled_equalities(i)),b=Sum::split(base.scaled_equalities(i));
        const auto l=Sum::split(mu(i));
        sum.add(l,a,1.,false);sum.add(l,b,-1.,false);
        sum.add(a,a,rho,true);sum.add(b,b,-rho,true);
    }
    return sum.finish();
}

bool valid_inner(const LbfgsOptions& o,Eigen::Index n) {
    return o.memory>0&&o.maximum_iterations>0&&o.maximum_evaluations>=2&&o.maximum_line_search_trials>0&&
           std::isfinite(o.gradient_tolerance)&&o.gradient_tolerance>0.&&std::isfinite(o.initial_step)&&o.initial_step>0.&&
           std::isfinite(o.armijo_coefficient)&&o.armijo_coefficient>0.&&std::isfinite(o.wolfe_coefficient)&&
           o.wolfe_coefficient>o.armijo_coefficient&&o.wolfe_coefficient<1.&&
           (o.initial_inverse_hessian_diagonal.size()==0||(o.initial_inverse_hessian_diagonal.size()==n&&
            o.initial_inverse_hessian_diagonal.allFinite()&&o.initial_inverse_hessian_diagonal.minCoeff()>0.));
}
bool valid_options(const EqualityAugmentedLagrangianOptions& o,Eigen::Index n) {
    return o.maximum_evaluations>0&&std::isfinite(o.feasibility_tolerance)&&o.feasibility_tolerance>0.&&
           std::isfinite(o.optimality_tolerance)&&o.optimality_tolerance>0.&&
           std::isfinite(o.initial_penalty)&&o.initial_penalty>0.&&
           std::isfinite(o.penalty_growth)&&o.penalty_growth>1.&&std::isfinite(o.maximum_penalty)&&o.maximum_penalty>=o.initial_penalty&&
           std::isfinite(o.feasibility_contraction)&&o.feasibility_contraction>0.&&o.feasibility_contraction<1.&&
           (o.constraint_scales.size()==0||(o.constraint_scales.allFinite()&&o.constraint_scales.minCoeff()>0.))&&
           o.initial_multipliers.allFinite()&&valid_inner(o.inner,n);
}
bool same_point(const Vector& a,const Vector& b) {return (a.array()==b.array()).all();}
} // namespace

EqualityAugmentedLagrangianResult solve_equality_augmented_lagrangian(
    const EqualityConstrainedProblem& problem,const Vector& initial,const EqualityAugmentedLagrangianOptions& options) {
    const Eigen::Index n=initial.size();
    if (!problem.objective||!problem.equalities||n==0||!initial.allFinite()||!valid_options(options,n)) {
        throw std::invalid_argument("Invalid equality augmented-Lagrangian problem or options");
    }
    EqualityAugmentedLagrangianResult result;
    result.solution=initial;
    result.penalty=options.initial_penalty;
    auto initial_evaluation=evaluate(problem,initial,-1,Vector(),options.maximum_evaluations,result.evaluations);
    if (initial_evaluation.state!=EvaluationState::valid) return result;
    Point current=std::move(*initial_evaluation.point);
    const Eigen::Index m=current.equality.value.size();
    if ((options.constraint_scales.size()!=0&&options.constraint_scales.size()!=m)||
        (options.initial_multipliers.size()!=0&&options.initial_multipliers.size()!=m)) {
        throw std::invalid_argument("Equality scale or initial multiplier has wrong dimension");
    }
    const Vector scales=options.constraint_scales.size()==0?Vector::Ones(m):options.constraint_scales;
    const Vector initial_lambda=options.initial_multipliers.size()==0?Vector::Zero(m):options.initial_multipliers;
    result.equalities=current.equality.value;
    result.objective=current.objective.value;
    result.multipliers=initial_lambda;
    const auto initial_certificate=gradient(current,initial_lambda,options.optimality_tolerance);
    result.stationarity_residual=initial_certificate.norm;
    if (!set_scaled_equalities(current,scales)) return result;
    result.feasibility_residual=current.scaled_equalities.cwiseAbs().maxCoeff();
    // A verified physical initial KKT point does not need any normalized
    // multiplier representation (which may overflow in extreme row units).
    if (initial_certificate.met&&feasible(current.equality.value,scales,options.feasibility_tolerance)) {
        result.status=NumericalStatus::success;
        return result;
    }
    // With no outer update or physical model call left, the initial physical
    // check is the entire authorized computation. Do not silently round-trip
    // the supplied multipliers through normalized units (or refuse a range
    // conversion that is not needed) before reporting budget exhaustion.
    if (options.maximum_outer_iterations==0||result.evaluations==options.maximum_evaluations) {
        result.status=NumericalStatus::max_iterations;
        return result;
    }
    Vector mu=initial_lambda.cwiseProduct(scales);
    if (!mu.allFinite()) return result;
    for(Eigen::Index i=0;i<m;++i) if(initial_lambda(i)!=0.&&mu(i)==0.) return result;
    auto lambda=physical_multipliers(mu,scales);
    if (!lambda) return result;
    double rho=options.initial_penalty;
    const auto publish=[&]() {
        result.solution=current.x;
        result.equalities=current.equality.value;
        result.multipliers=*lambda;
        result.objective=current.objective.value;
        result.feasibility_residual=current.scaled_equalities.cwiseAbs().maxCoeff();
        result.stationarity_residual=gradient(current,*lambda,options.optimality_tolerance).norm;
        result.penalty=rho;
    };
    for (;;) {
        const double previous_feasibility=current.scaled_equalities.cwiseAbs().maxCoeff();
        const auto certificate=gradient(current,*lambda,options.optimality_tolerance);
        if(feasible(current.equality.value,scales,options.feasibility_tolerance)&&certificate.met) {
            publish();result.status=NumericalStatus::success;return result;
        }
        if(result.outer_iterations==options.maximum_outer_iterations||result.evaluations==options.maximum_evaluations) {
            publish();result.status=NumericalStatus::max_iterations;return result;
        }
        std::optional<Point> cache;
        const auto augmented=[&](const Vector& x)->ObjectiveEvaluation {
            const Point* point=&current;
            if(!same_point(x,current.x)) {
                if(!cache||!same_point(x,cache->x)) {
                    auto evaluated=evaluate(problem,x,m,scales,options.maximum_evaluations,result.evaluations);
                    if(evaluated.state!=EvaluationState::valid) throw std::domain_error("Invalid augmented-Lagrangian evaluation");
                    cache=std::move(evaluated.point);
                }
                point=&*cache;
            }
            const auto effective=multiplier_update(mu,point->scaled_equalities,rho);
            if(!effective) throw std::domain_error("Unrepresentable augmented multiplier");
            const auto physical=physical_multipliers(*effective,scales);
            if(!physical) throw std::domain_error("Unrepresentable physical augmented multiplier");
            auto g=gradient(*point,*physical,0.).value;
            const double value=augmented_change(current,*point,mu,rho);
            if(!std::isfinite(value)||!g.allFinite()) throw std::domain_error("Nonfinite augmented objective or gradient");
            return {value,std::move(g)};
        };
        LbfgsOptions inner=options.inner;
        const std::size_t remaining=options.maximum_evaluations-result.evaluations;
        // Initial inner evaluation reuses current. Reserve one physical model
        // call for a final accepted point that is no longer in the last cache.
        inner.maximum_evaluations=std::min(inner.maximum_evaluations,remaining>=2?remaining:std::size_t{2});
        const double lower_tolerance=std::max(std::numeric_limits<double>::denorm_min(),.25*options.optimality_tolerance);
        inner.gradient_tolerance=std::min(options.inner.gradient_tolerance,
                                         std::max(lower_tolerance,.1*previous_feasibility));
        auto fit=solve_lbfgs(augmented,current.x,inner);
        result.inner_iterations+=fit.iterations;
        result.inner_evaluations+=fit.evaluations;
        result.last_inner_status=fit.status;
        const bool moved=!same_point(fit.solution,current.x);
        std::optional<Point> candidate;
        if(moved) {
            if(cache&&same_point(fit.solution,cache->x)) candidate=std::move(cache);
            else {
                auto evaluated=evaluate(problem,fit.solution,m,scales,options.maximum_evaluations,result.evaluations);
                if(evaluated.state!=EvaluationState::valid) {
                    publish();result.status=evaluated.state==EvaluationState::exhausted?NumericalStatus::max_iterations:NumericalStatus::numerical_failure;
                    return result;
                }
                candidate=std::move(evaluated.point);
            }
        } else if (fit.status==NumericalStatus::numerical_failure) {
            publish();result.status=NumericalStatus::numerical_failure;return result;
        }
        const Point& next=candidate?*candidate:current;
        auto next_mu=multiplier_update(mu,next.scaled_equalities,rho);
        const auto next_lambda=next_mu?physical_multipliers(*next_mu,scales):std::nullopt;
        if(!next_mu||!next_lambda) {publish();result.status=NumericalStatus::numerical_failure;return result;}
        const bool changed_multiplier=!same_point(*next_mu,mu);
        if(candidate)current=std::move(*candidate);
        mu=std::move(*next_mu);lambda=next_lambda;
        ++result.outer_iterations;
        const double new_feasibility=current.scaled_equalities.cwiseAbs().maxCoeff();
        const bool equality_met=feasible(current.equality.value,scales,options.feasibility_tolerance);
        bool increased=false;
        if(!equality_met&&new_feasibility>options.feasibility_contraction*previous_feasibility) {
            const double new_penalty=std::min(options.maximum_penalty,rho*options.penalty_growth);
            if(new_penalty>rho){rho=new_penalty;++result.penalty_updates;increased=true;}
        }
        if(!moved&&!changed_multiplier&&!increased) {
            publish();result.status=equality_met&&gradient(current,*lambda,options.optimality_tolerance).met?
                                   NumericalStatus::success:NumericalStatus::tolerance_not_met;
            return result;
        }
    }
}
} // namespace control_library
