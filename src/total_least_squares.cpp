#include <control_library/total_least_squares.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {

double scaled_product(double a, double b, double c, double d, int shift) {
    if (a == 0.0 || b == 0.0 || c == 0.0 || d == 0.0)
        return 0.0;
    int ea = 0, eb = 0, ec = 0, ed = 0;
    const double ma = std::frexp(a, &ea);
    const double mb = std::frexp(b, &eb);
    const double mc = std::frexp(c, &ec);
    const double md = std::frexp(d, &ed);
    return std::scalbn((ma * mb) * (mc * md), ea + eb + ec + ed + shift);
}

double ratio_of_products(double a, double b, double c, double d) {
    if (a == 0.0)
        return 0.0;
    int ea = 0, eb = 0, ec = 0, ed = 0;
    const double ma = std::frexp(a, &ea);
    const double mb = std::frexp(b, &eb);
    const double mc = std::frexp(c, &ec);
    const double md = std::frexp(d, &ed);
    return std::scalbn((ma * mb) / (mc * md), ea + eb - ec - ed);
}

struct ScaledData {
    Matrix whitened;
    Vector centers;
    int shift{};
    bool representable{true};
    bool centroid_range_loss{false};
};

// Center in each channel's own binary scale before whitening, so a large
// constant offset does not dominate the norm used to scale small variations.
// The first-sample reference also makes exactly constant columns exactly zero.
ScaledData whiten(const Matrix& design, const Vector& observations,
                  const Vector& sigma, bool fit_intercept) {
    const Eigen::Index n = design.cols(), m = design.rows();
    ScaledData out;
    out.whitened.resize(m, n + 1);
    out.whitened.leftCols(n) = design;
    out.whitened.col(n) = observations;
    out.centers = Vector::Zero(n + 1);
    std::vector<int> shifts(static_cast<std::size_t>(n + 1), 0);
    if (fit_intercept) {
        for (Eigen::Index j = 0; j <= n; ++j) {
            auto column = out.whitened.col(j);
            const double peak = column.cwiseAbs().maxCoeff();
            int& exponent = shifts[static_cast<std::size_t>(j)];
            std::frexp(peak, &exponent);
            for (Eigen::Index i = 0; i < m; ++i) {
                const double original = column(i);
                column(i) = std::scalbn(original, -exponent);
                if (original != 0.0 && column(i) == 0.0) {
                    out.representable = false;
                    return out;
                }
            }
            const double reference = column(0);
            column.array() -= reference;
            const double correction = column.mean();
            const double center = reference + correction;
            const double cutoff = 8.0 * std::numeric_limits<double>::epsilon() *
                                  static_cast<double>(m) *
                                  column.cwiseAbs().maxCoeff();
            if (peak != 0.0 && std::abs(center) <= cutoff) {
                // Referring all samples to a huge first value can lose a small
                // nonzero mean when opposite-signed large terms cancel. Recover
                // it from actual data, not from already rounded differences.
                using Sum = detail::QuadraticCostAccumulator;
                Sum sum;
                const auto one = Sum::split(1.0);
                for (Eigen::Index i = 0; i < m; ++i) {
                    const double original = j < n ? design(i, j) : observations(i);
                    if (original != 0.0)
                        sum.add(Sum::split(original), one, 1.0, false);
                }
                const auto mean = sum.finish_scaled();
                const double fraction = mean.fraction / static_cast<double>(m);
                const double scaled_center = std::scalbn(fraction, mean.exponent - exponent);
                out.centers(j) = std::scalbn(fraction, mean.exponent);
                if(fraction!=0.0 && std::abs(out.centers(j))<std::numeric_limits<double>::min() &&
                   std::scalbn(out.centers(j),-mean.exponent)!=fraction)
                    out.centroid_range_loss=true;
                for (Eigen::Index i = 0; i < m; ++i) {
                    const double original = j < n ? design(i, j) : observations(i);
                    column(i) = std::scalbn(original, -exponent) - scaled_center;
                }
            } else {
                column.array() -= correction;
                out.centers(j) = std::scalbn(center, exponent);
                if(center!=0.0 && std::abs(out.centers(j))<std::numeric_limits<double>::min() &&
                   std::scalbn(out.centers(j),-exponent)!=center)
                    out.centroid_range_loss=true;
            }
            if (!std::isfinite(out.centers(j))) {
                out.representable = false;
                return out;
            }
        }
    }

    // One common (not independent per-column) scale preserves the singular
    // vectors and the noise metric. It is determined without ever forming an
    // out-of-range whitened datum.
    int global = std::numeric_limits<int>::min();
    for (Eigen::Index j = 0; j <= n; ++j) {
        const double peak = out.whitened.col(j).cwiseAbs().maxCoeff();
        if (peak != 0.0) {
            int a = 0, b = 0;
            std::frexp(peak, &a);
            std::frexp(sigma(j), &b);
            global = std::max(global, a + shifts[static_cast<std::size_t>(j)] - b);
        }
    }
    out.shift = global == std::numeric_limits<int>::min() ? 0 : global;
    for (Eigen::Index j = 0; j <= n; ++j) {
        int b = 0;
        const double noise = std::frexp(sigma(j), &b);
        for (Eigen::Index i = 0; i < m; ++i) {
            const double value = out.whitened(i, j);
            int a = 0;
            const double mantissa = std::frexp(value, &a);
            const double normalized = std::scalbn(
                mantissa / noise, a + shifts[static_cast<std::size_t>(j)] - b - out.shift);
            if (!std::isfinite(normalized) || (value != 0.0 && normalized == 0.0)) {
                out.representable = false;
                return out;
            }
            out.whitened(i, j) = normalized;
        }
    }
    return out;
}

using Sum = detail::QuadraticCostAccumulator;

// Add an integer row count times a proposed quotient or half-gap exactly.
// Splitting the count avoids rounding it even above binary64's integer range.
void subtract_count_product(Sum& sum,std::uint64_t count,double value,bool half) {
    const auto v=Sum::split(value);
    const std::uint64_t low=count&0xffffffffULL,high=count>>32;
    if(low!=0)sum.add(Sum::split(static_cast<double>(low)),v,-1.0,half);
    if(high!=0)sum.add(Sum::split(std::scalbn(static_cast<double>(high),32)),v,-1.0,half);
}
bool odd_significand(double value) {
    const double x=std::abs(value);
    if(x<std::numeric_limits<double>::min())
        return (static_cast<std::uint64_t>(x/std::numeric_limits<double>::denorm_min())&1U)!=0;
    int exponent=0;
    const double fraction=std::frexp(x,&exponent);
    return (static_cast<std::uint64_t>(std::scalbn(fraction,std::numeric_limits<double>::digits))&1U)!=0;
}

// Divide the entire signed residual sum by the count. The scaled quotient
// is merely a starting guess: exact numerator comparisons certify rounding
// at neighboring binary64 midpoints, including subnormal and overflow ties.
double rounded_residual_mean(const Sum& sum,std::uint64_t count) {
    auto copy=sum;
    const auto value=copy.finish_scaled();
    if(value.fraction==0.0)return 0.0;
    double q=std::scalbn(value.fraction/static_cast<double>(count),value.exponent);
    const double inf=std::numeric_limits<double>::infinity();
    const double max=std::numeric_limits<double>::max();
    const double end_gap=std::scalbn(1.0,std::numeric_limits<double>::max_exponent-
                                       std::numeric_limits<double>::digits);
    if(!std::isfinite(q))q=std::copysign(max,value.fraction);
    for(int attempt=0;attempt<8;++attempt) {
        const double upper=std::nextafter(q,inf),lower=std::nextafter(q,-inf);
        const bool odd=odd_significand(q);
        const auto compare=[&](double gap){
            auto difference=sum;
            subtract_count_product(difference,count,q,false);
            subtract_count_product(difference,count,gap,true);
            return difference.finish_scaled().fraction;
        };
        const double above=compare(std::isfinite(upper)?upper-q:end_gap);
        if(above>0.0 || (above==0.0&&odd)) {
            if(!std::isfinite(upper))return upper;
            q=upper;continue;
        }
        const double below=compare(std::isfinite(lower)?lower-q:-end_gap);
        if(below<0.0 || (below==0.0&&odd)) {
            if(!std::isfinite(lower))return lower;
            q=lower;continue;
        }
        return q;
    }
    return std::numeric_limits<double>::quiet_NaN();
}

double addition_error(double a,double b,double sum) {
    return std::abs(a)>=std::abs(b)?b-(sum-a):a-(sum-b);
}

// Often the whole column sum is exactly representable in two components.
// This is an error-free reduction, not a compensation heuristic; if either
// addition loses information or overflows, replay that column entrywise.
// Exact linearity then multiplies the unrounded column sum by its slope.
template<class Column>
void add_column_product(Sum& sum,const Column& column,double coefficient,double sign) {
    if(coefficient==0.0)return;
    const auto c=Sum::split(coefficient);
    double hi=0.0,lo=0.0;
    bool exact=true;
    for(Eigen::Index i=0;i<column.size();++i) {
        const double v=column(i),next=hi+v;
        if(!std::isfinite(next)){exact=false;break;}
        const double e=addition_error(hi,v,next),low=lo+e;
        if(!std::isfinite(low)||addition_error(lo,e,low)!=0.0){exact=false;break;}
        hi=next;lo=low;
    }
    if(exact) {
        if(hi!=0.0)sum.add(Sum::split(hi),c,sign,false);
        if(lo!=0.0)sum.add(Sum::split(lo),c,sign,false);
    } else {
        for(Eigen::Index i=0;i<column.size();++i)
            if(column(i)!=0.0)sum.add(Sum::split(column(i)),c,sign,false);
    }
}

double original_residual_mean(const Matrix& design,const Vector& observations,const Vector& coefficients) {
    Sum sum;
    add_column_product(sum,observations,1.0,1.0);
    for(Eigen::Index j=0;j<coefficients.size();++j)
        add_column_product(sum,design.col(j),coefficients(j),-1.0);
    return rounded_residual_mean(sum,static_cast<std::uint64_t>(design.rows()));
}

double fit_intercept(const ScaledData& data,const Matrix& design,const Vector& observations,
                     const Vector& coefficients) {
    const Vector& center=data.centers;
    const Eigen::Index n=coefficients.size();
    Sum sum;
    double magnitude=std::abs(center(n));
    if(center(n)!=0.0)sum.add(Sum::split(center(n)),Sum::split(1.0),1.0,false);
    for(Eigen::Index j=0;j<n;++j) {
        if(center(j)==0.0||coefficients(j)==0.0)continue;
        sum.add(Sum::split(center(j)),Sum::split(coefficients(j)),-1.0,false);
        magnitude=std::max(magnitude,std::abs(center(j)*coefficients(j)));
    }
    const double ordinary=sum.finish();
    // Physically rounding a subnormal centroid can destroy a contribution
    // before multiplication by a large slope. Normal centroid rounding can
    // also dominate a strongly cancelling intercept. Recover the mean of the
    // original exact residuals in those cases, for the actual rounded slope.
    const double bound=64.0*std::numeric_limits<double>::epsilon()*
                       static_cast<double>(design.rows())*static_cast<double>(n+1)*magnitude;
    if(data.centroid_range_loss||!std::isfinite(ordinary)||
       (magnitude>0.0&&std::abs(ordinary)<=bound))
        return original_residual_mean(design,observations,coefficients);
    return ordinary;
}

// A fused threshold remainder equal to the represented smallest singular
// value is ambiguous. Resolve the exact signed gap of the represented
// spectrum on that boundary only; the SVD and displayed separation stay
// unchanged.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
bool strict_represented_gap(double design_min, double augmented_min,
                            double largest, double tolerance) {
    Sum gap;
    const auto one = Sum::split(1.0);
    if (design_min != 0.0) gap.add(Sum::split(design_min), one, 1.0, false);
    if (augmented_min != 0.0) gap.add(Sum::split(augmented_min), one, -1.0, false);
    if (tolerance != 0.0) gap.add(Sum::split(largest), Sum::split(tolerance), -1.0, false);
    return gap.finish_scaled().fraction > 0.0;
}

} // namespace

TotalLeastSquaresResult total_least_squares(const Matrix& design, const Vector& observations,
                                             const TotalLeastSquaresOptions& options) {
    const Eigen::Index n = design.cols(), m = design.rows();
    if (n < 1 || m <= n || observations.size() != m || !design.allFinite() ||
        !observations.allFinite() || !std::isfinite(options.relative_gap_tolerance) ||
        options.relative_gap_tolerance < 0.0 || options.relative_gap_tolerance >= 1.0 ||
        (options.channel_standard_deviations.size() != 0 &&
         options.channel_standard_deviations.size() != n + 1))
        throw std::invalid_argument("Invalid total least-squares data or options");
    const Vector sigma = options.channel_standard_deviations.size()
                             ? options.channel_standard_deviations
                             : Vector::Ones(n + 1);
    if (!sigma.allFinite() || (sigma.array() <= 0.0).any())
        throw std::invalid_argument("Total least-squares channel scales must be positive and finite");

    TotalLeastSquaresResult result;
    const auto fail = [&](const char* message) {
        result.message = message;
        return std::move(result);
    };
    const ScaledData data = whiten(design, observations, sigma, options.fit_intercept);
    if (!data.representable)
        return fail("Whitened total least-squares data exceed common finite scale");
    const Matrix& a = data.whitened;
    const Eigen::JacobiSVD<Matrix> augmented(a, Eigen::ComputeThinU | Eigen::ComputeFullV);
    if (augmented.info() != Eigen::Success || !augmented.singularValues().allFinite())
        return fail("Augmented total least-squares SVD failed");

    const double largest = augmented.singularValues()(0);
    const double smallest = augmented.singularValues()(n);
    if (!(largest > 0.0)) {
        result.relative_separation = 0.0;
        result.relative_correction_norm = 0.0;
        result.whitened_correction_norm = 0.0;
        return fail("Zero centered or uncentered data do not determine a unique fit");
    }
    result.whitened_correction_norm = std::scalbn(smallest, data.shift);
    result.relative_correction_norm = smallest / a.norm();

    // TLS is unique and finite when sigma_min(A_design) > sigma_min(A_aug).
    // An individually nonzero last right-vector component is not a sufficient
    // uniqueness check: degenerate minimum directions can rotate arbitrarily.
    const Eigen::JacobiSVD<Matrix> design_svd(a.leftCols(n));
    if (design_svd.info() != Eigen::Success || !design_svd.singularValues().allFinite())
        return fail("Design total least-squares SVD failed");
    const double design_min = design_svd.singularValues()(n - 1);
    result.relative_separation = std::max(0.0, (design_min - smallest) / largest);
    // The displayed quotient has two rounding steps (subtraction, then
    // division). Instead compare the single fused remainder with the
    // represented smallest singular value. Monotonic rounding makes an
    // unequal comparison decisive for the exact represented gap; only
    // fused equality needs the exact signed product reduction.
    const double threshold_remainder = std::fma(-largest, options.relative_gap_tolerance, design_min);
    if (!(threshold_remainder > smallest) &&
        (threshold_remainder != smallest ||
         !strict_represented_gap(design_min, smallest, largest, options.relative_gap_tolerance)))
        return fail("Total least-squares fit is vertical, nonunique, or below the requested uniqueness margin");

    const Vector normal = augmented.matrixV().col(n);
    const double last = normal(n);
    if (last == 0.0 || !normal.allFinite())
        return fail("Total least-squares normal does not define a finite graph");
    Vector coefficients(n);
    for (Eigen::Index j = 0; j < n; ++j) {
        coefficients(j) = ratio_of_products(-normal(j), sigma(n), last, sigma(j));
        if (!std::isfinite(coefficients(j)) || (normal(j) != 0.0 && coefficients(j) == 0.0))
            return fail("Total least-squares coefficient exceeds finite range");
    }
    const double intercept = options.fit_intercept ? fit_intercept(data,design,observations,coefficients) : 0.0;
    if (!std::isfinite(intercept))
        return fail("Total least-squares intercept exceeds finite range");

    // Eckart-Young nearest rank-n correction: -s_min u_min v_min^T.
    // Restore physical units using exponent arithmetic rather than first
    // constructing unscaled whitened corrections that might overflow.
    const Vector left = augmented.matrixU().col(n);
    Matrix dx(m, n);
    Vector dy(m);
    for (Eigen::Index j = 0; j <= n; ++j) {
        for (Eigen::Index i = 0; i < m; ++i) {
            const double correction =
                scaled_product(-smallest, left(i), normal(j), sigma(j), data.shift);
            if (!std::isfinite(correction))
                return fail("Total least-squares data correction exceeds finite range");
            if (j < n)
                dx(i, j) = correction;
            else
                dy(i) = correction;
        }
    }

    result.coefficients = std::move(coefficients);
    result.intercept = intercept;
    result.design_correction = std::move(dx);
    result.observation_correction = std::move(dy);
    result.status = NumericalStatus::success;
    return result;
}

} // namespace control_library
