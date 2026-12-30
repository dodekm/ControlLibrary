#include <control_library/equality_constrained_least_squares.hpp>

#include "quadratic_cost_accumulator.hpp"
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {
using Sum = detail::QuadraticCostAccumulator;
using Scaled = Sum::Scaled;

Scaled scaled(double x) {
    int exponent = 0;
    const double fraction = std::frexp(x, &exponent);
    return {fraction, exponent};
}
Scaled magnitude(Scaled x) { x.fraction = std::abs(x.fraction); return x; }

bool less_magnitude(Scaled a, Scaled b) {
    if (a.fraction == 0.) return b.fraction != 0.;
    if (b.fraction == 0.) return false;
    return a.exponent == b.exponent ? std::abs(a.fraction) < std::abs(b.fraction)
                                    : a.exponent < b.exponent;
}
Scaled max_magnitude(Scaled a, Scaled b) {
    return magnitude(less_magnitude(a, b) ? b : a);
}
Scaled add_positive(Scaled a, Scaled b) {
    if (a.fraction == 0.) return b;
    if (b.fraction == 0.) return a;
    if (a.exponent < b.exponent) std::swap(a, b);
    Scaled sum = scaled(a.fraction + std::scalbn(b.fraction, b.exponent-a.exponent));
    sum.exponent += a.exponent;
    return sum;
}
Scaled product_positive(Scaled a, Scaled b) {
    if (a.fraction == 0. || b.fraction == 0.) return {};
    Scaled product = scaled(a.fraction*b.fraction);
    product.exponent += a.exponent+b.exponent;
    return product;
}
double relative(Scaled numerator, Scaled denominator) {
    if (numerator.fraction == 0.) return 0.;
    if (denominator.fraction == 0.) return std::numeric_limits<double>::infinity();
    return std::scalbn(std::abs(numerator.fraction / denominator.fraction),
                       numerator.exponent - denominator.exponent);
}
void add_product(Sum& sum, double a, double b, double sign = 1.) {
    if (a != 0. && b != 0.) sum.add(Sum::split(a), Sum::split(b), sign, false);
}
void add_scaled_product(Sum& sum, Scaled a, Scaled b) {
    if (a.fraction == 0. || b.fraction == 0.) return;
    auto fa = Sum::split(a.fraction), fb = Sum::split(b.fraction);
    fa.exponent += a.exponent;
    fb.exponent += b.exponent;
    sum.add(fa, fb, 1., false);
}
Scaled dot(const Eigen::Ref<const Vector>& a, const Eigen::Ref<const Vector>& b) {
    Sum sum;
    for (Eigen::Index i=0; i<a.size(); ++i) add_product(sum,a(i),b(i));
    return sum.finish_scaled();
}

// A binary power-of-two change of units, accepted only if no data were lost.
// This also permits an exact proportional-row contradiction check later.
bool change_units(double x, int exponent, double& out) {
    out = std::scalbn(x, -exponent);
    return std::isfinite(out) && std::scalbn(out, exponent) == x;
}

bool rank_tolerance(double t) { return std::isfinite(t) && t >= 0. && t < 1.; }
bool error_tolerance(double t) { return std::isfinite(t) && t > 0. && t < 1.; }

// The rounded relative product is decisive except at an equal positive
// represented singular value. Resolve only that tie from the original
// binary64 factors, without rounding away a subnormal signed margin.
// This helper is cold so the ordinary rank loop needs no exact-sum workspace.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
bool positive_relative_cutoff_alias(double cutoff, double tolerance, double maximum) {
    Sum margin;
    add_product(margin,cutoff,1.);
    add_product(margin,tolerance,maximum,-1.);
    return margin.finish_scaled().fraction > 0.;
}
Eigen::Index retained_rank(const Vector& singular, double tolerance, double noise_floor = 0.) {
    const double cutoff = std::max(tolerance*singular(0),noise_floor);
    Eigen::Index rank = 0;
    while (rank < singular.size() && singular(rank) > cutoff) ++rank;
    // The independently imposed projection floor is still strictly exclusive.
    if (rank < singular.size() && cutoff > noise_floor && singular(rank) == cutoff &&
        positive_relative_cutoff_alias(cutoff,tolerance,singular(0))) {
        do { ++rank; } while (rank < singular.size() && singular(rank) == cutoff);
    }
    return rank;
}

// Use the original residual rather than a residual computed in scaled units;
// signed exponent-separated sums handle overflow/cancellation in products.
struct RowError { Scaled residual, absolute_terms; double row_scale{}; };
RowError row_error(const Matrix& a, const Vector& b, const Vector& x, Eigen::Index i) {
    Sum residual, absolute;
    double row_scale = 0.;
    add_product(residual,b(i),1.,-1.);
    add_product(absolute,std::abs(b(i)),1.);
    for (Eigen::Index j=0; j<a.cols(); ++j) {
        const double v = a(i,j);
        row_scale = std::max(row_scale,std::abs(v));
        add_product(residual,v,x(j));
        add_product(absolute,std::abs(v),std::abs(x(j)));
    }
    return {residual.finish_scaled(),absolute.finish_scaled(),row_scale};
}

double equality_error(const Matrix& c, const Vector& d, const Vector& x) {
    double error = 0.;
    for (Eigen::Index i=0; i<c.rows(); ++i) {
        const auto row = row_error(c,d,x,i);
        error = std::max(error,relative(row.residual,
            max_magnitude(row.absolute_terms,scaled(row.row_scale))));
    }
    return error;
}

// Equilibration used exact reversible powers of two. Identical/opposite
// equilibrated rows really are proportional original equations. This is a
// proof of a structural contradiction, not an inference from a tiny SVD value.
bool contradictory_rows(const Matrix& c, const Vector& d) {
    for (Eigen::Index i=0; i<c.rows(); ++i) {
        for (Eigen::Index j=0; j<i; ++j) {
            if ((c.row(i).array() == c.row(j).array()).all() && d(i) != d(j)) return true;
            if ((c.row(i).array() == -c.row(j).array()).all() && d(i) != -d(j)) return true;
        }
    }
    return false;
}

// Explicit retained SVD coordinates with a range-safe numerator/division.
// Neither a reciprocal of a tiny singular value nor a huge intermediate dot
// product is needed. The result is the minimum-norm coefficient vector in
// the retained orthonormal right-singular space.
bool truncated_solution(const Eigen::JacobiSVD<Matrix>& svd, Eigen::Index rank,
                        const Vector& rhs, Vector& x) {
    Vector coordinates(rank);
    for (Eigen::Index j=0; j<rank; ++j) {
        const Scaled numerator = dot(svd.matrixU().col(j),rhs);
        const Scaled denominator = scaled(svd.singularValues()(j));
        coordinates(j) = std::scalbn(numerator.fraction / denominator.fraction,
                                     numerator.exponent - denominator.exponent);
        if (!std::isfinite(coordinates(j))) return false;
    }
    x.resize(svd.matrixV().rows());
    for (Eigen::Index i=0; i<x.size(); ++i) {
        Sum sum;
        for (Eigen::Index j=0; j<rank; ++j)
            add_product(sum,svd.matrixV()(i,j),coordinates(j));
        x(i) = sum.finish();
        if (!std::isfinite(x(i))) return false;
    }
    return true;
}

// Refine in the retained row space using recomputed residuals. A tiny but
// retained singular mode may yield a huge coefficient; roundoff in its
// back-transformation can spoil an unrelated, well-scaled constraint. The
// correction reuses the same factorization and is accepted only if the
// original physical backward error improves.
void refine_particular(const Eigen::JacobiSVD<Matrix>& factor, Eigen::Index rank,
                       const Matrix& normalized_c, const Vector& normalized_d,
                       const Matrix& c, const Vector& d, double tolerance,
                       Vector& particular, double& error) {
    for (int pass=0; pass<4 && rank!=0 && error>tolerance; ++pass) {
        Vector rhs(normalized_d.size());
        for (Eigen::Index i=0; i<rhs.size(); ++i) {
            const auto r=row_error(normalized_c,normalized_d,particular,i).residual;
            rhs(i)=-std::scalbn(r.fraction,r.exponent);
        }
        if (!rhs.allFinite()) break;
        Vector correction;
        if (!truncated_solution(factor,rank,rhs,correction)) break;
        Vector trial=particular+correction;
        if (!trial.allFinite()) break;
        const double next=equality_error(c,d,trial);
        if (!(next<error)) break;
        particular=std::move(trial);
        error=next;
    }
}

struct Projection { Scaled value, absolute_terms; bool approximate{}; };
Projection project_entry(const Matrix& a, Eigen::Index row, const Matrix& z,
                         Eigen::Index column, bool identity_basis) {
    if (identity_basis) {
        const auto value=scaled(a(row,column));
        return {value,magnitude(value)};
    }
    Sum value, absolute;
    for (Eigen::Index j=0; j<a.cols(); ++j) {
        add_product(value,a(row,j),z(j,column));
        add_product(absolute,std::abs(a(row,j)),std::abs(z(j,column)));
    }
    return {value.finish_scaled(),absolute.finish_scaled(),false};
}

// The ordinary dense path uses two BLAS-style products on a reversible power-
// of-two rescaling of the design. Only well-resolved entries are accepted;
// cancellation, extreme input ranges, or demanding certificate tolerances
// retain the signed exact-product accumulator. With ordinary binary64
// operations, at most n products and n additions per dot, the generous bound
// below covers both the value and absolute-products reductions. The range
// admission keeps all nonzero individual products far from underflow.
struct DenseProjection {
    Matrix values, absolute_terms;
    int exponent{};
    double error_bound{};
    double minimum_relative_dot{};
    bool active{};
};
DenseProjection dense_projection(const Matrix& a, const Matrix& z, double tolerance) {
    DenseProjection fast;
    if (a.rows()<8 || a.cols()<4 || z.cols()==0) return fast;
    fast.error_bound=16.*std::numeric_limits<double>::epsilon()*static_cast<double>(a.cols());
    if (!(8.*fast.error_bound<tolerance)) return fast;
    fast.minimum_relative_dot=std::max(1./64.,8.*fast.error_bound/tolerance);
    const double largest=a.cwiseAbs().maxCoeff();
    if (largest==0.) return fast;
    fast.exponent=std::ilogb(largest);
    for (Eigen::Index j=0; j<z.cols(); ++j) for (Eigen::Index i=0; i<z.rows(); ++i)
        if (z(i,j)!=0. && std::abs(z(i,j))<0x1p-400) return fast;
    for (Eigen::Index i=0; i<a.size(); ++i)
        if (a.data()[i]!=0. && std::ilogb(std::abs(a.data()[i]))<fast.exponent-400) return fast;
    Matrix normalized=a.unaryExpr([&](double v){return std::scalbn(v,-fast.exponent);});
    fast.values.noalias()=normalized*z;
    fast.absolute_terms.noalias()=normalized.cwiseAbs()*z.cwiseAbs();
    fast.active=fast.values.allFinite()&&fast.absolute_terms.allFinite();
    return fast;
}

Projection choose_projection(const DenseProjection& fast, const Matrix& a,
                             Eigen::Index i, const Matrix& z, Eigen::Index j,
                             bool identity_basis) {
    if (fast.active) {
        const double v=fast.values(i,j), p=fast.absolute_terms(i,j);
        if (p==0.) return {}; // exact disjoint product support, admitted normal range
        if (std::abs(v)>=fast.minimum_relative_dot*p) {
            auto value=scaled(v), absolute=scaled(p);
            value.exponent+=fast.exponent;
            absolute.exponent+=fast.exponent;
            return {value,absolute,true};
        }
    }
    return project_entry(a,i,z,j,identity_basis);
}

} // namespace

EqualityConstrainedLeastSquaresResult solve_equality_constrained_least_squares(
    const Matrix& a, const Vector& b, const Matrix& c, const Vector& d,
    const EqualityConstrainedLeastSquaresOptions& options) {
    const Eigen::Index n = a.cols(), m = a.rows(), p = c.rows();
    if (n < 1 || b.size() != m || c.cols() != n || d.size() != p ||
        !a.allFinite() || !b.allFinite() || !c.allFinite() || !d.allFinite() ||
        !rank_tolerance(options.constraint_rank_tolerance) ||
        !rank_tolerance(options.objective_rank_tolerance) ||
        !error_tolerance(options.feasibility_tolerance) ||
        !error_tolerance(options.stationarity_tolerance))
        throw std::invalid_argument("Invalid equality-constrained least-squares problem or options");
    EqualityConstrainedLeastSquaresResult result;
    Matrix normalized_c = c;
    Vector normalized_d = d;
    Eigen::Index nonzero_rows = 0;
    for (Eigen::Index i=0; i<p; ++i) {
        const double scale = c.row(i).cwiseAbs().maxCoeff();
        if (scale == 0.) {
            if (d(i) != 0.) {
                result.status = NumericalStatus::infeasible;
                result.message = "A zero equality row has a nonzero target";
                return result;
            }
            continue;
        }
        ++nonzero_rows;
        const int e = std::ilogb(scale);
        for (Eigen::Index j=0; j<n; ++j) {
            if (!change_units(c(i,j),e,normalized_c(i,j))) {
                result.message = "Equality row range cannot be represented after equilibration";
                return result;
            }
        }
        if (!change_units(d(i),e,normalized_d(i))) {
            result.message = "Equality target range cannot be represented after equilibration";
            return result;
        }
    }
    Vector particular = Vector::Zero(n);
    Matrix z;
    bool identity_basis = nonzero_rows == 0;
    if (!identity_basis) {
        Eigen::JacobiSVD<Matrix> factor(normalized_c, Eigen::ComputeThinU | Eigen::ComputeFullV);
        if (factor.info() != Eigen::Success || !factor.singularValues().allFinite() ||
            !factor.matrixU().allFinite() || !factor.matrixV().allFinite()) {
            result.message = "Equality SVD failed";
            return result;
        }
        result.constraint_rank = retained_rank(factor.singularValues(),options.constraint_rank_tolerance);
        if (!truncated_solution(factor,result.constraint_rank,normalized_d,particular)) {
            result.message = "Particular equality solution is outside numerical range";
            return result;
        }
        result.relative_feasibility = equality_error(c,d,particular);
        refine_particular(factor,result.constraint_rank,normalized_c,normalized_d,c,d,
                          options.feasibility_tolerance,particular,result.relative_feasibility);
        if (result.relative_feasibility > options.feasibility_tolerance) {
            if (contradictory_rows(normalized_c,normalized_d)) {
                result.status = NumericalStatus::infeasible;
                result.message = "Proportional equality rows have incompatible targets";
            } else {
                result.message = "Equality equations are incompatible at the retained rank or numerically unresolved";
            }
            return result;
        }
        z = factor.matrixV().rightCols(n-result.constraint_rank);
    }
    const Eigen::Index free = n-result.constraint_rank;
    Vector coordinates = Vector::Zero(free);
    // Scale *after* orthogonal projection. An enormous objective coefficient in
    // a fully constrained direction must not erase a weak, informative free one.
    std::vector<Projection> projected(static_cast<std::size_t>(m*free));
    const auto projection = [&](Eigen::Index i, Eigen::Index j) -> Projection& {
        return projected[static_cast<std::size_t>(j*m+i)];
    };
    Scaled largest{}, largest_products{};
    double projection_error_bound=0.;
    {
        const DenseProjection fast=identity_basis ? DenseProjection{} :
            dense_projection(a,z,options.stationarity_tolerance);
        projection_error_bound=fast.active ? fast.error_bound : 0.;
        for (Eigen::Index j=0; j<free; ++j) for (Eigen::Index i=0; i<m; ++i) {
            auto& entry = projection(i,j);
            entry = choose_projection(fast,a,i,z,j,identity_basis);
            largest = max_magnitude(largest,entry.value);
            largest_products = max_magnitude(largest_products,entry.absolute_terms);
        }
    }
    Matrix reduced;
    if (largest.fraction != 0.) {
        // Largest projected coefficient has magnitude between 1/2 and 1.
        reduced.resize(m,free);
        for (Eigen::Index j=0; j<free; ++j) for (Eigen::Index i=0; i<m; ++i) {
            const auto v = projection(i,j).value;
            reduced(i,j) = std::scalbn(v.fraction,v.exponent-largest.exponent);
            if (v.fraction != 0. && reduced(i,j) == 0.) {
                result.message = "Projected objective has an unrepresentable scale separation";
                return result;
            }
        }
        Eigen::JacobiSVD<Matrix> factor(reduced,Eigen::ComputeThinU | Eigen::ComputeThinV);
        if (factor.info() != Eigen::Success || !factor.singularValues().allFinite() ||
            !factor.matrixU().allFinite() || !factor.matrixV().allFinite()) {
            result.message = "Reduced least-squares SVD failed";
            return result;
        }
        // A projected row lying in the equality row space is constant. Roundoff
        // in an orthogonal basis can otherwise make its residual appear to be a
        // tiny but full-rank design and manufacture a huge spurious free step.
        // The floor uses actual absolute projected products rather than ||A||;
        // exact coordinate constraints therefore do not hide weak free modes.
        const double roundoff = 8.*std::numeric_limits<double>::epsilon()*
                                static_cast<double>(std::max<Eigen::Index>(1,n));
        const auto noise = product_positive(largest_products,scaled(roundoff));
        const double noise_floor = identity_basis ? 0. :
            std::scalbn(noise.fraction,noise.exponent-largest.exponent);
        result.reduced_rank = retained_rank(factor.singularValues(),options.objective_rank_tolerance,
                                            noise_floor);
        if (result.reduced_rank != 0) {
            Vector rhs = Vector::Zero(m);
            for (Eigen::Index i=0; i<m; ++i) {
                // A constant row cannot affect the solution. Keep its residual in
                // diagnostics but not in the SVD RHS, even for enormous offsets.
                if (reduced.row(i).isZero(0.)) continue;
                auto r = row_error(a,b,particular,i).residual;
                rhs(i) = -std::scalbn(r.fraction,r.exponent-largest.exponent);
                if (!std::isfinite(rhs(i)) || (r.fraction != 0. && rhs(i) == 0.)) {
                    result.message = "Reduced least-squares target is outside numerical range";
                    return result;
                }
            }
            if (!truncated_solution(factor,result.reduced_rank,rhs,coordinates)) {
                result.message = "Reduced least-squares solution is outside numerical range";
                return result;
            }
        }
    }
    result.numerically_unique = result.reduced_rank == free;
    Vector x = particular;
    if (identity_basis) x = coordinates;
    else for (Eigen::Index i=0; i<n; ++i) {
        Sum sum;
        add_product(sum,particular(i),1.);
        for (Eigen::Index j=0; j<free; ++j) add_product(sum,z(i,j),coordinates(j));
        x(i) = sum.finish();
    }
    if (!x.allFinite()) {
        result.message = "Physical coefficient vector is outside numerical range";
        return result;
    }
    result.relative_feasibility = equality_error(c,d,x);
    if (result.relative_feasibility > options.feasibility_tolerance) {
        result.message = "Final physical equality certificate failed";
        return result;
    }
    Vector residual(m);
    std::vector<RowError> errors(static_cast<std::size_t>(m));
    for (Eigen::Index i=0; i<m; ++i) {
        auto& row = errors[static_cast<std::size_t>(i)];
        row = row_error(a,b,x,i);
        residual(i) = std::scalbn(row.residual.fraction,row.residual.exponent);
        if (!std::isfinite(residual(i))) {
            result.message = "Original observation residual is outside numerical range";
            return result;
        }
    }
    result.relative_stationarity = 0.;
    if (largest.fraction != 0.) for (Eigen::Index j=0; j<free; ++j) {
        const auto certificate = [&](bool exact) {
            Sum gradient;
            Scaled denominator{};
            bool approximate=false;
            for (Eigen::Index i=0; i<m; ++i) {
                const auto& row = errors[static_cast<std::size_t>(i)];
                const auto entry = exact && projection(i,j).approximate ?
                    project_entry(a,i,z,j,identity_basis) : projection(i,j);
                approximate=approximate||entry.approximate;
                auto value=entry.value, products=entry.absolute_terms;
                value.exponent-=largest.exponent;
                products.exponent-=largest.exponent;
                add_scaled_product(gradient,value,row.residual);
                denominator = add_positive(denominator,product_positive(products,
                    max_magnitude(row.absolute_terms,scaled(row.row_scale))));
            }
            const double error=relative(gradient.finish_scaled(),denominator);
            // The original residual magnitude cannot exceed the absolute row
            // forward scale. Hence the projected-value roundoff contribution
            // to the numerator is at most gamma times the denominator; the
            // denominator itself has the corresponding relative uncertainty.
            return approximate ? (error+2.*projection_error_bound)/
                                  (1.-2.*projection_error_bound) : error;
        };
        double error=certificate(false);
        if (error>options.stationarity_tolerance && projection_error_bound>0.)
            error=certificate(true);
        result.relative_stationarity=std::max(result.relative_stationarity,error);
    }
    if (result.relative_stationarity > options.stationarity_tolerance) {
        result.message = "Projected-gradient certificate failed; objective may have unresolved directions";
        return result;
    }
    result.coefficients = std::move(x);
    result.residual = std::move(residual);
    result.status = NumericalStatus::success;
    return result;
}

} // namespace control_library
