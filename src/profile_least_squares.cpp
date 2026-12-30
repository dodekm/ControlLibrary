#include <control_library/profile_least_squares.hpp>
#include <control_library/differentiation.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {
using Sum=detail::QuadraticCostAccumulator;
constexpr double inf=std::numeric_limits<double>::infinity();
constexpr double nan=std::numeric_limits<double>::quiet_NaN();

struct BudgetExhausted {};

bool valid(const NonlinearLeastSquaresOptions& o) {
    const auto positive=[](double x){return std::isfinite(x)&&x>0.;};
    return o.max_iterations>=1&&positive(o.gradient_tolerance)&&positive(o.step_tolerance)&&
        positive(o.initial_damping)&&positive(o.difference_step);
}
bool same(const Vector& a,const Vector& b) {
    if(a.size()!=b.size()||!(a.array()==b.array()).all())return false;
    // Preserve the actual represented callback argument, including a signed
    // zero at the fixed coordinate. Do not silently reuse the other side.
    for(Eigen::Index i=0;i<a.size();++i)if(a(i)==0.&&std::signbit(a(i))!=std::signbit(b(i)))return false;
    return true;
}
void square_term(Sum& sum,double x,double sign) {
    if(x!=0.){const auto v=Sum::split(x);sum.add(v,v,sign,false);}
}
Sum squared_difference(const Vector& a,const Vector& b) {
    Sum sum;
    for(Eigen::Index i=0;i<a.size();++i) {
        // Exactly identical squares need not enter either accumulator side.
        if(std::abs(a(i))==std::abs(b(i)))continue;
        square_term(sum,a(i),1.);square_term(sum,b(i),-1.);
    }
    return sum;
}
int compare_cost(const Vector& a,const Vector& b) {
    auto sum=squared_difference(a,b);const auto s=sum.finish_scaled();
    return(s.fraction>0.)-(s.fraction<0.);
}
ProfileScaledSum output(Sum sum) {
    auto copy=sum;const auto s=copy.finish_scaled();
    return {sum.finish(),s.fraction,s.exponent};
}
ProfileScaledSum squared_sum(const Vector& v) {
    Sum sum;for(Eigen::Index i=0;i<v.size();++i)square_term(sum,v(i),1.);
    return output(sum);
}

struct Candidate {
    Vector parameters,residual;
    double gradient{inf};
    bool finite{false},gradient_available{false},stationary{false};
};

bool better(const Candidate& a,const Candidate& b) {
    if(!a.finite)return false;
    if(!b.finite)return true;
    // Always compare actual signed square differences, not two rounded norms.
    // A lower unresolved residual is genuine evidence against a higher
    // stationary candidate's optimality, and must not disappear.
    const int cost=compare_cost(a.residual,b.residual);
    if(cost!=0)return cost<0;
    return (a.stationary&&!b.stationary)||
        (!b.stationary&&a.gradient_available&&(!b.gradient_available||a.gradient<b.gradient));
}
void consider(Candidate& best,const Candidate& next) {
    if(better(next,best))best=next;
}

void certify(Candidate& c,const Matrix& J,double tolerance) {
    c.gradient_available=true;c.stationary=true;c.gradient=0.;
    for(Eigen::Index j=0;j<J.cols();++j) {
        Sum sum;
        for(Eigen::Index i=0;i<J.rows();++i)if(J(i,j)!=0.&&c.residual(i)!=0.)
            sum.add(Sum::split(J(i,j)),Sum::split(c.residual(i)),1.,false);
        auto copy=sum;const auto scaled=copy.finish_scaled();
        if(scaled.fraction==0.)continue;
        auto magnitude=sum;
        c.gradient=std::max(c.gradient,std::abs(magnitude.finish()));
        // Compare the exact signed sum to the original absolute tolerance,
        // so a rounded gradient on the wrong side of the threshold cannot
        // be reported as a verified nuisance stationary result.
        sum.add(Sum::split(tolerance),Sum::split(1.),scaled.fraction>0.?-1.:1.,false);
        const auto d=sum.finish_scaled();
        if((scaled.fraction>0.&&d.fraction>0.)||(scaled.fraction<0.&&d.fraction<0.))c.stationary=false;
    }
}

struct EvaluationContext {
    const LeastSquaresProblem& problem;
    const LeastSquaresProfileOptions& options;
    const Vector& reference;
    const Vector& reference_residual;
    const Eigen::Index fixed;
    LeastSquaresProfileResult& total;
    LeastSquaresProfilePoint& point;
    std::optional<Candidate> last,linearized;
    Matrix cached_jacobian;
    Candidate best;

    void check_budget() const {
        if(total.residual_evaluations+total.jacobian_evaluations>=options.maximum_callback_evaluations||
            point.residual_evaluations+point.jacobian_evaluations>=options.maximum_point_callback_evaluations)
            throw BudgetExhausted{};
    }
    void invalid() {++point.invalid_evaluations;++total.invalid_evaluations;}
    Vector free(const Vector& full) const {
        Vector x(full.size()-1);
        x.head(fixed)=full.head(fixed);x.tail(x.size()-fixed)=full.tail(x.size()-fixed);return x;
    }
    Vector full(const Vector& x) const {
        Vector y(x.size()+1);
        y.head(fixed)=x.head(fixed);y(fixed)=point.fixed_value;
        y.tail(x.size()-fixed)=x.tail(x.size()-fixed);return y;
    }
    Matrix free_jacobian(const Matrix& J) const {
        Matrix a(J.rows(),J.cols()-1);
        a.leftCols(fixed)=J.leftCols(fixed);a.rightCols(a.cols()-fixed)=J.rightCols(a.cols()-fixed);return a;
    }
    Candidate residual(const Vector& p) {
        if(last&&same(p,last->parameters))return *last;
        if(linearized&&same(p,linearized->parameters))return *linearized;
        Candidate c;c.parameters=p;
        if(same(p,reference)) {c.residual=reference_residual;c.finite=true;}
        else {
            check_budget();++point.residual_evaluations;++total.residual_evaluations;
            try {
                c.residual=problem.residual(p);
                if(c.residual.size()!=reference_residual.size())
                    throw std::invalid_argument("Profile residual dimension changed");
                c.finite=c.residual.allFinite();
            } catch(const std::domain_error&) {
                c.finite=false;
            } catch(const NonfiniteEvaluation&) {
                c.finite=false;
            }
            if(!c.finite)invalid();
        }
        if(!c.finite)c.residual=Vector::Constant(reference_residual.size(),nan);
        if(c.finite&&p.size()==1){c.gradient=0.;c.gradient_available=true;c.stationary=true;}
        last=c;consider(best,c);return c;
    }
    Matrix jacobian(Candidate c) {
        if(!c.finite)return Matrix::Constant(reference_residual.size(),reference.size()-1,nan);
        if(linearized&&same(c.parameters,linearized->parameters))return cached_jacobian;
        check_budget();++point.jacobian_evaluations;++total.jacobian_evaluations;
        Matrix J;bool finite=false;
        try {
            const Matrix raw=problem.jacobian(c.parameters);
            if(raw.rows()!=reference_residual.size()||raw.cols()!=reference.size())
                throw std::invalid_argument("Profile Jacobian dimension mismatch");
            // Fixed-coordinate derivatives are not used in the optimization,
            // but the supplied full analytic callback must still be finite.
            finite=raw.allFinite();
            if(finite)J=free_jacobian(raw);
        } catch(const std::domain_error&) {
            finite=false;
        } catch(const NonfiniteEvaluation&) {
            finite=false;
        }
        if(!finite) {
            invalid();J=Matrix::Constant(reference_residual.size(),reference.size()-1,nan);
        } else {
            certify(c,J,options.nuisance.gradient_tolerance);
        }
        // Retain original derivative evidence at this exact evaluated point.
        if(last&&same(c.parameters,last->parameters))last=c;
        if(best.finite&&same(c.parameters,best.parameters))best=c;
        else consider(best,c);
        linearized=std::move(c);cached_jacobian=std::move(J);return cached_jacobian;
    }
};

struct Attempt {
    Candidate best;
    NumericalStatus status{NumericalStatus::numerical_failure};
    bool budget{false};
};

Attempt try_start(EvaluationContext& ctx,const Vector& start) {
    ctx.last.reset();ctx.linearized.reset();ctx.cached_jacobian.resize(0,0);ctx.best={};
    Attempt attempt;
    try {
        if(start.size()==1) {
            const auto v=ctx.residual(start);
            attempt.status=v.finite?NumericalStatus::success:NumericalStatus::numerical_failure;
        } else {
            LeastSquaresProblem local;
            local.residual=[&](const Vector& x){return ctx.residual(ctx.full(x)).residual;};
            local.jacobian=[&](const Vector& x){return ctx.jacobian(ctx.residual(ctx.full(x)));};
            const auto fit=solve_nonlinear_least_squares(local,ctx.free(start),ctx.options.nuisance);
            attempt.status=fit.status;
            // A budget/step exit can occur after an accepted residual and
            // before a Jacobian at exactly that candidate. Reuse its residual
            // and obtain a physical derivative only if the actual budget allows.
            if(ctx.best.finite&&!ctx.best.gradient_available) {
                const Candidate candidate=ctx.best;
                (void)ctx.jacobian(candidate);
            }
            if(ctx.best.stationary)attempt.status=NumericalStatus::success;
            else if(attempt.status==NumericalStatus::success)attempt.status=NumericalStatus::tolerance_not_met;
        }
    } catch(const BudgetExhausted&) {
        attempt.budget=true;attempt.status=NumericalStatus::max_iterations;
    }
    attempt.best=std::move(ctx.best);return attempt;
}

LeastSquaresProfilePoint evaluate_point(const LeastSquaresProblem& problem,const Vector& reference,
    const Vector& reference_residual,Eigen::Index fixed,double value,const Vector& warm,const Matrix& starts,
    const LeastSquaresProfileOptions& o,LeastSquaresProfileResult& total) {
    LeastSquaresProfilePoint point;point.fixed_value=value;
    EvaluationContext ctx{problem,o,reference,reference_residual,fixed,total,point,{},{},{},{}};
    Candidate best;NumericalStatus best_status=NumericalStatus::numerical_failure;
    std::vector<Vector> attempted;
    const auto run=[&](Vector x) {
        x(fixed)=value;
        if(std::any_of(attempted.begin(),attempted.end(),[&](const Vector& y){return same(x,y);}))return true;
        attempted.push_back(x);++point.starts_attempted;
        auto a=try_start(ctx,x);
        if(a.best.stationary)++point.starts_stationary;
        else if(a.best.finite)++point.starts_unresolved;
        else ++point.starts_invalid;
        const bool stationary=a.best.stationary;
        if(better(a.best,best)) {best=std::move(a.best);best_status=a.status;}
        point.budget_exhausted|=a.budget;
        return !a.budget&&stationary;
    };
    const bool warm_available=o.warm_start&&warm.size()!=0;
    bool first_ok=run(warm_available?warm:reference);
    if(!point.budget_exhausted&&warm_available&&(o.always_try_reference||!first_ok))(void)run(reference);
    for(Eigen::Index j=0;j<starts.cols()&&!point.budget_exhausted;++j)(void)run(starts.col(j));
    point.search_complete=!point.budget_exhausted;
    point.has_evaluation=best.finite;point.stationary=best.stationary;
    if(best.finite) {
        point.parameters=std::move(best.parameters);point.nuisance_gradient_norm=best.gradient;
        point.sum_squares=squared_sum(best.residual);
        point.delta_sum_squares=output(squared_difference(best.residual,reference_residual));
    }
    point.status=point.budget_exhausted?NumericalStatus::max_iterations:
        best.stationary?NumericalStatus::success:best_status;
    return point;
}

} // namespace

LeastSquaresProfileResult profile_nonlinear_least_squares(const LeastSquaresProblem& problem,
    const Vector& reference,Eigen::Index fixed_coordinate,const Vector& grid,const Matrix& additional_starts,
    const LeastSquaresProfileOptions& options) {
    if(!problem.residual||reference.size()==0||!reference.allFinite()||fixed_coordinate<0||
        fixed_coordinate>=reference.size()||(reference.size()>1&&!problem.jacobian)||grid.size()==0||
        !grid.allFinite()||(additional_starts.cols()>0&&(additional_starts.rows()!=reference.size()||
        !additional_starts.allFinite()))||!valid(options.nuisance)||options.maximum_callback_evaluations==0||
        options.maximum_point_callback_evaluations==0)
        throw std::invalid_argument("Invalid nonlinear least-squares profile problem or options");
    for(Eigen::Index j=1;j<grid.size();++j)if(!(grid(j)>grid(j-1)))
        throw std::invalid_argument("Profile grid must be strictly increasing");
    LeastSquaresProfileResult result;result.reference_parameters=reference;
    result.points.resize(static_cast<std::size_t>(grid.size()));
    for(Eigen::Index j=0;j<grid.size();++j)result.points[static_cast<std::size_t>(j)].fixed_value=grid(j);
    Vector r0;++result.residual_evaluations;
    try {
        r0=problem.residual(reference);
        if(r0.size()==0)throw std::invalid_argument("Profile residual must be nonempty");
        result.reference_available=r0.allFinite();
    } catch(const std::domain_error&) {
        result.reference_available=false;
    } catch(const NonfiniteEvaluation&) {
        result.reference_available=false;
    }
    if(!result.reference_available){
        ++result.invalid_evaluations;
        for(auto& p:result.points)p.status=NumericalStatus::numerical_failure;
        return result;
    }
    result.reference_sum_squares=squared_sum(r0);
    const auto evaluate=[&](Eigen::Index j,const Vector& warm) {
        auto& point=result.points[static_cast<std::size_t>(j)];
        // Unvisited due to a global callback cap: keep explicit empty status.
        if(result.residual_evaluations+result.jacobian_evaluations>=options.maximum_callback_evaluations&&
            !(reference.size()==1&&grid(j)==reference(fixed_coordinate))) {
            point.budget_exhausted=true;return;
        }
        point=evaluate_point(problem,reference,r0,fixed_coordinate,grid(j),warm,additional_starts,options,result);
        if(point.complete())++result.completed_points;
    };
    // Center, then alternate outward (lower, upper) along separate branches.
    // Results remain in caller grid order. No distance subtraction may
    // overflow even when the profile spans extreme parameter values.
    const double center=reference(fixed_coordinate);
    const auto* middle=std::lower_bound(grid.data(),grid.data()+grid.size(),center);
    Eigen::Index high=middle-grid.data(),low=high-1;
    Vector warm_low,warm_high;
    if(high<grid.size()&&grid(high)==center) {
        evaluate(high,{});
        const auto& c=result.points[static_cast<std::size_t>(high)];
        if(c.stationary){warm_low=c.parameters;warm_high=c.parameters;}
        ++high;
    }
    while(low>=0||high<grid.size()) {
        if(low>=0) {
            evaluate(low,warm_low);
            const auto& c=result.points[static_cast<std::size_t>(low)];
            if(c.stationary)warm_low=c.parameters;
            --low;
        }
        if(high<grid.size()) {
            evaluate(high,warm_high);
            const auto& c=result.points[static_cast<std::size_t>(high)];
            if(c.stationary)warm_high=c.parameters;
            ++high;
        }
    }
    if(result.completed_points==result.points.size())result.status=NumericalStatus::success;
    else if(std::any_of(result.points.begin(),result.points.end(),[](const auto& p){return p.status==NumericalStatus::max_iterations;}))
        result.status=NumericalStatus::max_iterations;
    else if(std::any_of(result.points.begin(),result.points.end(),[](const auto& p){return !p.has_evaluation||p.status==NumericalStatus::numerical_failure;}))
        result.status=NumericalStatus::numerical_failure;
    else result.status=NumericalStatus::tolerance_not_met;
    return result;
}

} // namespace control_library
