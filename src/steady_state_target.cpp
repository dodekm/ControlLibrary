#include <control_library/steady_state_target.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {

using Eigen::Index;
constexpr double infinity = std::numeric_limits<double>::infinity();

void check_vector(const Vector& value, Index size) {
    if (value.size() != size || !value.allFinite()) {
        throw std::invalid_argument("Invalid steady-state target vector");
    }
}

void check_optional(const Vector& value, Index size) {
    if (value.size() != 0) {
        check_vector(value, size);
    }
}

void set_bounds(Vector& lower, Vector& upper, Index start, Index size, const Vector& lo,
                const Vector& hi) {
    if ((lo.size() != 0 && lo.size() != size) || (hi.size() != 0 && hi.size() != size)) {
        throw std::invalid_argument("Incorrect steady-state bound dimensions");
    }
    for (Index i = 0; i < size; ++i) {
        const double l = lo.size() ? lo(i) : -infinity;
        const double u = hi.size() ? hi(i) : infinity;
        if (!(l <= u) || l == infinity || u == -infinity) {
            throw std::invalid_argument("Invalid steady-state bounds");
        }
        lower(start + i) = l;
        upper(start + i) = u;
    }
}

// Accumulate the original represented physical products before rounding.
// A QP constraint row can lose a small residual when its large terms cancel,
// and forming I-A itself can erase the identity contribution for a large A.
using PhysicalSum=detail::QuadraticCostAccumulator;

void add_product(PhysicalSum& sum,double a,double b,double sign=1.0) {
    if (a!=0.0 && b!=0.0)
        sum.add(PhysicalSum::split(a),PhysicalSum::split(b),sign,false);
}

// finish() consumes its accumulator; keep the original output sum to assess
// the reference, the QP output, and a potentially active box independently.
double difference(PhysicalSum sum,double target=0.0) {
    add_product(sum,target,1.0,-1.0);
    return sum.finish();
}

struct PhysicalEstimate {
    double value=0.0,magnitude=0.0;
    std::size_t terms=0;
    bool unsafe=false;

    void add(double a,double b,double sign=1.0) {
        if (a==0.0 || b==0.0)
            return;
        ++terms;
        const double product=a*b;
        if (!std::isnormal(product)) {
            unsafe=true; // individual product lost binary64 range
            return;
        }
        value+=sign*product;
        magnitude+=std::abs(product);
    }

    double uncertainty() const {
        constexpr double eps=std::numeric_limits<double>::epsilon();
        const double count=static_cast<double>(terms)+2.0;
        if (unsafe || !std::isfinite(value) || !std::isfinite(magnitude) || count*eps>=0.125)
            return infinity;
        if (terms==0)
            return 0.0;
        // Bound both rounded products and a sequential sum by a conservative
        // multiple of gamma_n times the computed absolute-product sum. The
        // denormal floor accounts for rounding of tiny intermediate sums.
        return 8.0*eps*count*magnitude+8.0*count*std::numeric_limits<double>::denorm_min();
    }
};

bool insufficient_accuracy(double uncertainty,const QuadraticProgramOptions& options) {
    // Keep diagnostics accurate on the requested absolute scale, even when
    // a large relative allowance otherwise makes the decision unambiguous.
    return !std::isfinite(uncertainty) || uncertainty>options.absolute_tolerance/16.0;
}

bool uncertain_comparison(double residual,double a,double b,double uncertainty,
                          const QuadraticProgramOptions& options) {
    const double tolerance=options.absolute_tolerance+
                           options.relative_tolerance*std::max(std::abs(a),std::abs(b));
    // Perturbation affects both the residual and the relative tolerance
    // scale. A guard around either acceptance boundary triggers the exact
    // original-product calculation instead of making a rounded decision.
    constexpr double eps=std::numeric_limits<double>::epsilon();
    const double arithmetic=4.0*eps*std::abs(a)+4.0*eps*std::abs(b)+
                            4.0*eps*std::abs(tolerance)+4.0*eps*std::abs(residual);
    const double guard=4.0*(1.0+options.relative_tolerance)*uncertainty+arithmetic;
    return !std::isfinite(residual) || !std::isfinite(tolerance) ||
           std::abs(std::abs(residual)-tolerance)<=guard;
}

bool close_residual(double residual,double a,double b,const QuadraticProgramOptions& options) {
    const double tolerance=options.absolute_tolerance+
                           options.relative_tolerance*std::max(std::abs(a),std::abs(b));
    return std::isfinite(tolerance) && std::abs(residual)<=tolerance;
}

} // namespace

PreparedSteadyStateTarget::PreparedProblem
PreparedSteadyStateTarget::prepare(const DiscreteStateSpace& model, const Vector& wy,
                                   const Vector& wu, const SteadyStateBounds& bounds,
                                   const QuadraticProgramOptions& options) {
    validate(model);
    const Index n = model.A.rows(), m = model.B.cols(), p = model.C.rows();
    check_vector(wy, p);
    check_optional(wu, m);
    if (p == 0 || (wy.array() < 0.).any() || wy.maxCoeff() == 0. ||
        (wu.array() < 0.).any()) {
        throw std::invalid_argument("Invalid steady-state model or weights");
    }

    // Keeping y explicit avoids forming normal equations with [C D] and
    // permits changing nearest/exact tracking by updating bounds alone.
    const Index dim = n + m + p;
    Matrix cost = Matrix::Zero(dim, dim);
    cost.diagonal().tail(p) = wy;
    if (wu.size()) {
        cost.diagonal().segment(n, m) = wu;
    }
    Vector physical_lower(n + m), physical_upper(n + m);
    set_bounds(physical_lower, physical_upper, 0, n, bounds.state_lower, bounds.state_upper);
    set_bounds(physical_lower, physical_upper, n, m, bounds.input_lower, bounds.input_upper);
    const auto bounded = physical_lower.array().isFinite() || physical_upper.array().isFinite();
    const Index bounded_count = bounded.count();
    Vector lower = Vector::Zero(n + p + bounded_count + p);
    Vector upper = lower;
    set_bounds(lower, upper, n + p + bounded_count, p, bounds.output_lower, bounds.output_upper);

    Matrix constraints = Matrix::Zero(lower.size(), dim);
    constraints.topLeftCorner(n, n) = Matrix::Identity(n, n) - model.A;
    constraints.block(0, n, n, m) = -model.B;
    constraints.block(n, 0, p, n) = -model.C;
    constraints.block(n, n, p, m) = -model.D;
    constraints.block(n, n + m, p, p).setIdentity();
    Vector unbounded_identity;
    if (bounded_count != n + m) {
        unbounded_identity = Vector::Zero(dim);
    }
    Index row = n + p;
    for (Index i = 0; i < n + m; ++i) {
        if (bounded(i)) {
            constraints(row, i) = 1.0;
            lower(row) = physical_lower(i);
            upper(row) = physical_upper(i);
            ++row;
        } else {
            unbounded_identity(i) = 1.0;
        }
    }
    // Every output can acquire an equality in exact mode.
    constraints.bottomRightCorner(p, p).setIdentity();
    return {std::move(physical_lower), std::move(physical_upper), std::move(lower), std::move(upper),
            PreparedQuadraticProgram(std::move(cost), std::move(constraints), options,
                                     std::move(unbounded_identity))};
}

PreparedSteadyStateTarget::PreparedSteadyStateTarget(
    DiscreteStateSpace model, Vector output_weights, SteadyStateBounds bounds, Vector input_weights,
    QuadraticProgramOptions options)
    : model_(std::move(model)), output_weights_(std::move(output_weights)),
      input_weights_(std::move(input_weights)), options_(options),
      problem_(prepare(model_, output_weights_, input_weights_, bounds, options_)) {}

SteadyStateTargetResult
PreparedSteadyStateTarget::solve(const SteadyStateTargetRequest& request) const {
    const Index n = model_.A.rows(), m = model_.B.cols(), p = model_.C.rows();
    check_vector(request.reference, p);
    check_optional(request.state_offset, n);
    check_optional(request.output_offset, p);
    check_optional(request.preferred_input, m);

    SteadyStateTargetResult result;
    Vector lower = problem_.lower, upper = problem_.upper;
    if (request.state_offset.size()) {
        lower.head(n) = request.state_offset;
    }
    if (request.output_offset.size()) {
        lower.segment(n, p) = request.output_offset;
    }
    upper.head(n + p) = lower.head(n + p);
    if (request.mode == SteadyStateTargetMode::exact) {
        if ((request.reference.array() < lower.tail(p).array()).any() ||
            (request.reference.array() > upper.tail(p).array()).any()) {
            result.status = NumericalStatus::infeasible;
            return result;
        }
        lower.tail(p) = request.reference;
        upper.tail(p) = request.reference;
    } else if (request.mode != SteadyStateTargetMode::nearest) {
        throw std::invalid_argument("Invalid steady-state target mode");
    }

    Vector q = Vector::Zero(n + m + p);
    q.tail(p) = -output_weights_.cwiseProduct(request.reference);
    if (input_weights_.size() && request.preferred_input.size()) {
        q.segment(n, m) = -input_weights_.cwiseProduct(request.preferred_input);
    }
    if (!q.allFinite()) {
        return result;
    }
    auto fit = problem_.qp.solve(q, lower, upper);
    result.iterations = fit.iterations;
    if (fit.status != NumericalStatus::success) {
        result.status = fit.status;
        return result;
    }
    if (!fit.primal.allFinite()) {
        return result;
    }

    // Clamp only the small bound violations allowed by the solver, then
    // independently re-evaluate the physical equations and output boxes.
    const auto& boxes = problem_.physical_lower;
    const auto& caps = problem_.physical_upper;
    OperatingPoint point;
    point.state = fit.primal.head(n).cwiseMax(boxes.head(n)).cwiseMin(caps.head(n));
    point.input =
        fit.primal.segment(n, m).cwiseMax(boxes.tail(m)).cwiseMin(caps.tail(m));
    // Reassess the original physical equations after projection, not the
    // rounded products used by the QP. Keep the existing two tolerance
    // scales (balance vs offset, next state vs state), but use one signed
    // physical residual in both comparisons. The residual is not scaled by
    // unrelated states or cancelled products and is evaluated before rounding.
    bool verified=true;
    result.equilibrium_residual=0.0;
    for (Index i=0;i<n;++i) {
        auto terms=[&](auto add) {
            add(point.state(i),1.0,1.0);
            for (Index j=0;j<n;++j)
                add(model_.A(i,j),point.state(j),-1.0);
            for (Index j=0;j<m;++j)
                add(model_.B(i,j),point.input(j),-1.0);
            add(lower(i),1.0,-1.0);
        };
        PhysicalEstimate ordinary;
        terms([&](double l,double r,double sign){ordinary.add(l,r,sign);});
        const double uncertainty=ordinary.uncertainty();
        double residual=ordinary.value,balance=lower(i)+residual,next=point.state(i)-residual;
        if (insufficient_accuracy(uncertainty,options_) ||
            uncertain_comparison(residual,balance,lower(i),uncertainty,options_) ||
            uncertain_comparison(residual,next,point.state(i),uncertainty,options_)) {
            PhysicalSum exact;
            terms([&](double l,double r,double sign){add_product(exact,l,r,sign);});
            residual=exact.finish();
            balance=lower(i)+residual;
            next=point.state(i)-residual;
        }
        if (!std::isfinite(residual) || !std::isfinite(balance) || !std::isfinite(next)) {
            result.equilibrium_residual=infinity;
            return result;
        }
        result.equilibrium_residual=std::max(result.equilibrium_residual,std::abs(residual));
        verified=verified && close_residual(residual,balance,lower(i),options_) &&
                             close_residual(residual,next,point.state(i),options_);
    }
    result.output_error=0.0;
    point.output.resize(p);
    for (Index i=0;i<p;++i) {
        auto terms=[&](auto add) {
            for (Index j=0;j<n;++j)
                add(model_.C(i,j),point.state(j));
            for (Index j=0;j<m;++j)
                add(model_.D(i,j),point.input(j));
            add(lower(n+i),1.0);
        };
        PhysicalEstimate ordinary;
        terms([&](double l,double r){ordinary.add(l,r);});
        const double uncertainty=ordinary.uncertainty();
        const double fitted=fit.primal(n+m+i),lo=lower.tail(p)(i),hi=upper.tail(p)(i);
        double y=ordinary.value,error=y-request.reference(i),fitted_gap=y-fitted,
               lower_gap=y-lo,upper_gap=y-hi;
        // Besides the tolerance screen, recover a cancellation-sensitive
        // *returned output* even if the comparison would permit the loss.
        const bool cancelled=ordinary.magnitude>0.0 && std::abs(y)<=ordinary.magnitude/32.0;
        if (cancelled || insufficient_accuracy(uncertainty,options_) || !std::isfinite(error) ||
            uncertain_comparison(fitted_gap,y,fitted,uncertainty,options_) ||
            (std::isfinite(lo) && uncertain_comparison(lower_gap,y,lo,uncertainty,options_)) ||
            (std::isfinite(hi) && uncertain_comparison(upper_gap,y,hi,uncertainty,options_))) {
            PhysicalSum exact;
            terms([&](double l,double r){add_product(exact,l,r);});
            y=difference(exact);
            error=difference(exact,request.reference(i));
            fitted_gap=difference(exact,fitted);
            if (std::isfinite(lo))
                lower_gap=difference(exact,lo);
            if (std::isfinite(hi))
                upper_gap=difference(exact,hi);
        }
        if (!std::isfinite(y) || !std::isfinite(error)) {
            result.output_error=infinity;
            return result;
        }
        point.output(i)=y;
        result.output_error=std::max(result.output_error,std::abs(error));
        verified=verified && close_residual(fitted_gap,y,fitted,options_);
        if (std::isfinite(lo) && lower_gap<0.0)
            verified=verified && close_residual(lower_gap,y,lo,options_);
        if (std::isfinite(hi) && upper_gap>0.0)
            verified=verified && close_residual(upper_gap,y,hi,options_);
    }
    result.status=NumericalStatus::tolerance_not_met;
    if (!verified)
        return result;
    result.target = std::move(point);
    result.status = NumericalStatus::success;
    return result;
}

} // namespace control_library
