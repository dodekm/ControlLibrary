#include <control_library/square_root_recursive_least_squares.hpp>

#include "quadratic_cost_accumulator.hpp"
#include "covariance_boundary.hpp"

#include <Eigen/Cholesky>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {

bool positive_finite(double x) {
    return x > 0.0 && std::isfinite(x);
}

bool valid_forgetting(double forgetting_factor) {
    return positive_finite(forgetting_factor) && forgetting_factor <= 1.0;
}

constexpr double normal_min = std::numeric_limits<double>::min();

// Calculate x*y/z even if the quotient x/z underflows. The rare scaled branch
// matters when a Givens rotation has a coefficient much smaller than binary64's
// range but acts on a large entry. The common path uses one multiplication.
double ratio_times(double x, double z, double y, double ratio) {
    if (std::abs(ratio) >= normal_min || x == 0.0 || y == 0.0)
        return ratio * y;
    int a = 0, b = 0, c = 0;
    const double xa = std::frexp(x, &a);
    const double yb = std::frexp(y, &b);
    const double zc = std::frexp(z, &c);
    return std::scalbn((xa / zc) * yb, a + b - c);
}

// A Givens component is one quotient of a signed sum of two products.
// A separately rounded rotation coefficient and product can erase almost
// all of that sum after cancellation, even when the final quotient is finite.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
double exact_rotation_sum(double a, double top, double b, double lower, double norm) {
    using Sum = detail::QuadraticCostAccumulator;
    Sum sum;
    if (a != 0.0 && top != 0.0)
        sum.add(Sum::split(a), Sum::split(top), 1.0, false);
    if (b != 0.0 && lower != 0.0)
        sum.add(Sum::split(b), Sum::split(lower), 1.0, false);
    const auto numerator = sum.finish_scaled();
    if (numerator.fraction == 0.0) return 0.0;
    int exponent = 0;
    const double fraction = std::frexp(norm, &exponent);
    return std::scalbn(numerator.fraction / fraction, numerator.exponent - exponent);
}

// Keep the existing ordinary c*top + s*lower operation and its range-scaled
// individual products. Only near cancellation or the subnormal/overflow
// boundary, recompute the raw numerator and divide by the same stored norm.
double rotation_sum(double a, double top, double b, double lower, double norm,
                    double c, double s) {
    if (top == 0.0 && lower == 0.0) return 0.0;
    const double left = ratio_times(a, norm, top, c);
    const double right = ratio_times(b, norm, lower, s);
    const double value = left + right;
    const double peak = std::max(std::abs(left), std::abs(right));
    const double magnitude = std::abs(value);
    if (std::isfinite(value) && magnitude >= 2.0 * normal_min &&
        magnitude > (16.0 * std::numeric_limits<double>::epsilon()) * peak)
        return value;
    return exact_rotation_sum(a, top, b, lower, norm);
}

double divide_by_product(double x, double a, double b) {
    if (x == 0.0)
        return 0.0;
    int ex = 0, ea = 0, eb = 0;
    const double mx = std::frexp(x, &ex);
    const double ma = std::frexp(a, &ea);
    const double mb = std::frexp(b, &eb);
    return std::scalbn(mx / (ma * mb), ex - ea - eb);
}

// Dot and triangular back-substitution share an ordinary reduction and a rare
// exact signed binary fallback to preserve cancellation and avoid intermediate
// overflow/underflow. The division is delayed until the scaled numerator is
// available, so a finite quotient can survive an out-of-range numerator.
double upper_row_reduction(const Matrix& r, Eigen::Index i, Eigen::Index first,
                           const Vector& x, double rhs, double sign, double divisor,
                           bool reject_underflow = false) {
    double sum = rhs;
    double peak = std::abs(rhs);
    bool unusual_range = false;
    for (Eigen::Index j = first; j < r.cols(); ++j) {
        const double a = r(i, j);
        const double b = x(j);
        const double term = a * b;
        peak = std::max(peak, std::abs(term));
        sum += sign * term;
        unusual_range = unusual_range ||
                        (a != 0.0 && b != 0.0 && std::abs(term) < normal_min);
    }
    const double cutoff = (8.0 * std::numeric_limits<double>::epsilon() *
                           static_cast<double>(r.cols() - first + 1)) * peak;
    if (!unusual_range && std::isfinite(sum) &&
        (peak == 0.0 || std::abs(sum) > cutoff)) {
        return sum / divisor;
    }

    using ExactSum = detail::QuadraticCostAccumulator;
    ExactSum exact;
    const auto one = ExactSum::split(1.0);
    if (rhs != 0.0)
        exact.add(ExactSum::split(rhs), one, 1.0, false);
    for (Eigen::Index j = first; j < r.cols(); ++j) {
        if (r(i, j) != 0.0 && x(j) != 0.0)
            exact.add(ExactSum::split(r(i, j)), ExactSum::split(x(j)), sign, false);
    }
    if (divisor == 1.0 && !reject_underflow)
        return exact.finish();
    const auto residual = exact.finish_scaled();
    if (residual.fraction == 0.0)
        return 0.0;
    int exponent = 0;
    const double fraction = std::frexp(divisor, &exponent);
    const double result =
        std::scalbn(residual.fraction / fraction, residual.exponent - exponent);
    if (reject_underflow && result == 0.0)
        return std::numeric_limits<double>::quiet_NaN();
    return result;
}

// A rounded zero innovation alone is not an equilibrium certificate.  Only
// exact zero of the signed represented products qualifies.  The scaled sum
// distinguishes an actual nonzero tail even below binary64's subnormal range.
// This proof is needed only while the original centered prior is still exact.
bool exactly_modeled_row(const Vector& row, const Vector& theta, double observation) {
    double residual = observation;
    double peak = std::abs(observation);
    bool unusual_range = false;
    for (Eigen::Index j = 0; j < row.size(); ++j) {
        const double a = row(j), b = theta(j), term = a * b;
        residual -= term;
        peak = std::max(peak, std::abs(term));
        unusual_range = unusual_range || (a != 0. && b != 0. && std::abs(term) < normal_min);
    }
    // Bound the error of n rounded products and n additions by a
    // conservative multiple of n^2*epsilon*peak. This preliminary rejection
    // may never classify an exact zero as nonzero just because running
    // partial sums grew to n*peak. Large/overflowing bounds trigger proof.
    const double length=static_cast<double>(row.size()+1);
    const double cutoff=(8.*std::numeric_limits<double>::epsilon()*length*length)*peak;
    if (!unusual_range && std::isfinite(residual) && std::abs(residual) > cutoff)
        return false;
    if (!unusual_range && peak == 0.) return true;
    // Cheap sufficient proof for exact dyadic products and additions. A
    // product of two binary64 significands has at most 106 significant bits;
    // above 2^-960 a nonzero FMA remainder is itself representable (never
    // rounded away below minsub). TwoSum then proves each subtraction exact.
    // Any uncertain product/addition, overflow or tiny term uses raw replay.
    if (!unusual_range && std::isfinite(residual)) {
        double exact_running = observation;
        bool proved = true;
        for (Eigen::Index j = 0; j < row.size(); ++j) {
            const double a = row(j), b = theta(j);
            if (a == 0. || b == 0.) continue;
            const double term = a*b;
            if (!std::isfinite(term) || std::abs(term) < 0x1p-960 ||
                std::fma(a,b,-term) != 0.) { proved = false; break; }
            const double next = exact_running-term;
            const double v = next-exact_running;
            const double tail = (exact_running-(next-v))+(-term-v);
            if (!std::isfinite(next) || tail != 0.) { proved = false; break; }
            exact_running = next;
        }
        if (proved) return exact_running == 0.;
    }
    using Sum = detail::QuadraticCostAccumulator;
    Sum exact;
    if (observation != 0.) exact.add(Sum::split(observation), Sum::split(1.), 1., false);
    for (Eigen::Index j = 0; j < row.size(); ++j)
        if (row(j) != 0. && theta(j) != 0.)
            exact.add(Sum::split(row(j)), Sum::split(theta(j)), -1., false);
    return exact.finish_scaled().fraction == 0.;
}

bool solve_upper(const Matrix& r, const Vector& rhs, Vector& x) {
    x.resize(rhs.size());
    for (Eigen::Index i = rhs.size(); i-- > 0;) {
        const double value = upper_row_reduction(r, i, i + 1, x, rhs(i), -1.0, r(i, i));
        if (!std::isfinite(value))
            return false;
        x(i) = value;
    }
    return true;
}

Matrix information_from_covariance(const Matrix& covariance) {
    const Eigen::Index n = covariance.rows();
    if (n == 0 || covariance.cols() != n || !covariance.allFinite() ||
        (covariance.diagonal().array() <= 0.0).any())
        throw std::invalid_argument("Prior covariance must be finite and positive definite");

    const Vector deviations = covariance.diagonal().cwiseSqrt();
    Matrix normalized = Matrix::Identity(n, n);
    for (Eigen::Index j = 0; j < n; ++j) {
        for (Eigen::Index i = 0; i < j; ++i) {
            const double a = divide_by_product(covariance(i, j), deviations(i), deviations(j));
            const double b = divide_by_product(covariance(j, i), deviations(i), deviations(j));
            if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a - b) > 1e-12 ||
                std::abs(a) > 1.0 || std::abs(b) > 1.0)
                throw std::invalid_argument("Prior covariance must be symmetric positive definite");
            normalized(j, i) = normalized(i, j) = 0.5 * a + 0.5 * b;
        }
    }

    // P = D L L^T D. QR-factor L^{-1} in correlation units first;
    // R = triangular(QR(L^{-1})) D^{-1}. This neither squares the condition
    // number nor requires a global scale across heterogeneous parameters.
    const Eigen::LLT<Matrix> llt(normalized);
    if (llt.info() != Eigen::Success)
        throw std::invalid_argument("Prior covariance must be positive definite");
    // Individually rounded standard deviations can turn a singular
    // original covariance into a spuriously positive correlation pivot.
    // In this cold constructor, certify original-data Sylvester minors for
    // all exactly symmetric coupled two/three-coordinate priors. Positive
    // diagonal covariances already meet the exact criterion. Reuse the
    // shared determinant proof with zero RHS columns; do not reconstruct or
    // alter a successful factor when the represented covariance is SPD.
    if ((n == 2 || n == 3) && !covariance.isDiagonal(0.0) &&
        covariance == covariance.transpose()) {
        Matrix no_rhs(n, 0);
        try {
            detail::covariance_boundary::exact_small_covariance_whitening(covariance, no_rhs);
        } catch (const std::invalid_argument&) {
            throw std::invalid_argument("Prior covariance must have strictly positive exact principal minors");
        }
    }
    Matrix inverse_lower = llt.matrixL().solve(Matrix::Identity(n, n));
    if (!inverse_lower.allFinite())
        throw std::runtime_error("Prior covariance whitening exceeded finite range");
    Eigen::HouseholderQR<Matrix> qr(inverse_lower);
    Matrix r = qr.matrixQR().triangularView<Eigen::Upper>();
    for (Eigen::Index i = 0; i < n; ++i) {
        if (r(i, i) < 0.0)
            r.row(i).tail(n - i) *= -1.0;
    }
    r.array().rowwise() /= deviations.transpose().array();
    if (!r.allFinite() || (r.diagonal().array() <= 0.0).any())
        throw std::runtime_error("Prior information factor exceeded finite range");
    return r;
}

// A normal finite result has a nonzero, non-all-ones binary64 exponent.
// This inexpensive check replaces the ordinary finite-result guard. The
// portable fallback has the same semantics, without assuming serialization.
bool ordinary_factor_component(double x) {
    if constexpr(std::numeric_limits<double>::is_iec559&&sizeof(double)==sizeof(std::uint64_t)&&
                 std::numeric_limits<double>::digits==53&&std::numeric_limits<double>::max_exponent==1024) {
        std::uint64_t bits;
        std::memcpy(&bits,&x,sizeof bits);
        constexpr std::uint64_t mask=0x7ff0000000000000ULL;
        constexpr std::uint64_t unit=0x0010000000000000ULL;
        return ((bits&mask)-unit)<mask-unit;
    }
    return std::isnormal(x);
}
bool odd_factor_significand(double value) {
    const double x=std::abs(value);
    if(x<normal_min)return (static_cast<std::uint64_t>(x/std::numeric_limits<double>::denorm_min())&1U)!=0;
    int exponent=0;
    const double f=std::frexp(x,&exponent);
    return (static_cast<std::uint64_t>(std::scalbn(f,std::numeric_limits<double>::digits))&1U)!=0;
}

// Only zero/subnormal/nonfinite factor results are replayed. A rounded zero
// can actually hide a normal cancellation residual; independently rounded
// subnormal products can create or lose a whole quantum. The underlying
// numerator and stored Givens norm determine the exact adjacent-double
// midpoint comparisons. This is separate from the existing RHS evaluator.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
double exact_factor_boundary(double a,double top,double b,double lower,double norm) {
    using Sum=detail::QuadraticCostAccumulator;
    Sum sum;
    if(a!=0.&&top!=0.)sum.add(Sum::split(a),Sum::split(top),1.,false);
    if(b!=0.&&lower!=0.)sum.add(Sum::split(b),Sum::split(lower),1.,false);
    auto copy=sum;
    const auto value=copy.finish_scaled();
    if(value.fraction==0.)return 0.;
    int exponent=0;
    const double f=std::frexp(norm,&exponent);
    double q=std::scalbn(value.fraction/f,value.exponent-exponent);
    const double inf=std::numeric_limits<double>::infinity(),max=std::numeric_limits<double>::max();
    const double end_gap=std::scalbn(1.,std::numeric_limits<double>::max_exponent-
                                       std::numeric_limits<double>::digits);
    if(!std::isfinite(q))q=std::copysign(max,value.fraction);
    const auto denominator=Sum::split(norm);
    for(int attempt=0;attempt<8;++attempt) {
        const double up=std::nextafter(q,inf),down=std::nextafter(q,-inf);
        const bool odd=odd_factor_significand(q);
        const auto compare=[&](double gap){
            auto difference=sum;
            if(q!=0.)difference.add(denominator,Sum::split(q),-1.,false);
            difference.add(denominator,Sum::split(gap),-1.,true);
            return difference.finish_scaled().fraction;
        };
        const double above=compare(std::isfinite(up)?up-q:end_gap);
        if(above>0.||(above==0.&&odd)) {
            if(!std::isfinite(up))return up;
            q=up;continue;
        }
        const double below=compare(std::isfinite(down)?down-q:-end_gap);
        if(below<0.||(below==0.&&odd)) {
            if(!std::isfinite(down))return down;
            q=down;continue;
        }
        return q;
    }
    return std::numeric_limits<double>::quiet_NaN();
}

// Absorb one whitened observation row. Rotating the same two right-hand
// sides preserves the weighted sum of squares apart from a constant independent
// of the parameters. The final eliminated residual is not stored.
template <bool TransformRhs = true>
bool absorb_row(Matrix& r, Vector& z, Vector& row, double observation) {
    const Eigen::Index n = row.size();
    for (Eigen::Index i = 0; i < n; ++i) {
        const double a = r(i, i), b = row(i);
        if (b == 0.0)
            continue;
        const double norm = std::hypot(a, b);
        if (!positive_finite(norm))
            return false;
        // The range-certified factor-only path relies on the actual stored
        // norm not being below either represented input. If that is not
        // established, abandon it and replay the original RHS rotations.
        if constexpr (!TransformRhs) {
            if (std::abs(a)>norm || std::abs(b)>norm) return false;
        }
        const double c = a / norm, s = b / norm;
        r(i, i) = norm;
        for (Eigen::Index j = i + 1; j < n; ++j) {
            const double top = r(i, j), lower = row(j);
            double new_top = ratio_times(a, norm, top, c) +
                             ratio_times(b, norm, lower, s);
            double new_lower = ratio_times(-b, norm, top, -s) +
                               ratio_times(a, norm, lower, c);
            const bool top_normal=ordinary_factor_component(new_top);
            const bool lower_normal=ordinary_factor_component(new_lower);
            if(!(top_normal&&lower_normal)) {
                // A zero-zero input pair has no contribution to recover.
                if(top!=0.||lower!=0.) {
                    if(!top_normal)new_top=exact_factor_boundary(a,top,b,lower,norm);
                    if(!lower_normal)new_lower=exact_factor_boundary(-b,top,a,lower,norm);
                }
                if(!std::isfinite(new_top)||!std::isfinite(new_lower))return false;
            }
            r(i, j) = new_top;
            row(j) = new_lower;
        }
        if constexpr (TransformRhs) {
            const double top_rhs = z(i);
            z(i) = rotation_sum(a, top_rhs, b, observation, norm, c, s);
            if (!std::isfinite(z(i)))
                return false;
            if (i + 1 < n) {
                observation = rotation_sum(-b, top_rhs, a, observation, norm, -s, c);
                if (!std::isfinite(observation))
                    return false;
            }
        }
    }
    return true;
}

} // namespace

SquareRootRecursiveLeastSquares::SquareRootRecursiveLeastSquares(
    Vector prior_mean, Matrix upper_information_factor, double forgetting_factor)
    : parameters_(std::move(prior_mean)), information_factor_(std::move(upper_information_factor)),
      forgetting_factor_(forgetting_factor) {
    const Eigen::Index n = parameters_.size();
    if (n == 0 || information_factor_.rows() != n || information_factor_.cols() != n ||
        !parameters_.allFinite() || !information_factor_.allFinite() ||
        (information_factor_.diagonal().array() <= 0.0).any() ||
        !valid_forgetting(forgetting_factor_))
        throw std::invalid_argument("Invalid initial square-root recursive least-squares estimate");
    for (Eigen::Index j = 0; j < n; ++j) {
        if ((information_factor_.col(j).tail(n - j - 1).array() != 0.0).any())
            throw std::invalid_argument("Information factor must be upper triangular");
    }
    // An extra zero slot marks that the criterion is still centered exactly
    // at the initial parameters.  The first n entries retain the absolute
    // transformed RHS for existing range checks and the eventual ordinary
    // update.  This changes no public object layout or accessors.
    transformed_rhs_.resize(n + 1);
    transformed_rhs_(n) = 0.;
    for (Eigen::Index i = 0; i < n; ++i)
        transformed_rhs_(i) =
            upper_row_reduction(information_factor_, i, i, parameters_, 0.0, 1.0, 1.0, true);
    if (!transformed_rhs_.allFinite())
        throw std::runtime_error("Initial transformed estimate exceeds finite range");
}

SquareRootRecursiveLeastSquares SquareRootRecursiveLeastSquares::from_covariance(
    Vector prior_mean, const Matrix& prior_covariance, double forgetting_factor) {
    if (prior_mean.size() != prior_covariance.rows() || !prior_mean.allFinite() ||
        !valid_forgetting(forgetting_factor))
        throw std::invalid_argument("Invalid initial square-root recursive least-squares estimate");
    return SquareRootRecursiveLeastSquares(
        std::move(prior_mean), information_from_covariance(prior_covariance), forgetting_factor);
}

NumericalStatus SquareRootRecursiveLeastSquares::update(
    const Vector& regressor, double observation, double observation_standard_deviation) {
    if (regressor.size() != parameters_.size() || !regressor.allFinite() ||
        !std::isfinite(observation) || !positive_finite(observation_standard_deviation))
        throw std::invalid_argument("Invalid square-root recursive least-squares observation");

    const double discount = std::sqrt(forgetting_factor_);
    Matrix next_r = discount * information_factor_;
    Vector next_z = discount * transformed_rhs_;
    if ((next_r.diagonal().array() <= 0.0).any() ||
        ((transformed_rhs_.array() != 0.0) && (next_z.array() == 0.0)).any())
        return NumericalStatus::numerical_failure;

    // A zero-design sample adds only an irrelevant constant to the criterion.
    // Avoid whitening its observation or perturbing its parameter estimate.
    if ((regressor.array() == 0.0).all()) {
        information_factor_.swap(next_r);
        transformed_rhs_.swap(next_z);
        return NumericalStatus::success;
    }

    Vector row(regressor.size());
    // Divide entrywise rather than multiply by a potentially infinite inverse.
    for (Eigen::Index i = 0; i < row.size(); ++i)
        row(i) = regressor(i) / observation_standard_deviation;
    const double whitened_observation = observation / observation_standard_deviation;
    if (!row.allFinite() || !std::isfinite(whitened_observation) ||
        ((regressor.array() != 0.0) && (row.array() == 0.0)).any() ||
        (observation != 0.0 && whitened_observation == 0.0))
        return NumericalStatus::numerical_failure;
    const bool exact_center = transformed_rhs_.size() == parameters_.size() + 1;
    // Certify both raw and represented whitened observations, so retaining the
    // exact prior center cannot suppress a nonzero objective contribution.
    const bool retain_center = exact_center && exactly_modeled_row(regressor, parameters_, observation) &&
        (observation_standard_deviation == 1. || exactly_modeled_row(row, parameters_, whitened_observation));
    bool absorbed = false;
    // For a retained exact center the old absolute rotations are used solely
    // for their range-check contract. If every RHS component is at most
    // max/8^(n+1), n successive rotations with |a|,|b| <= stored norm cannot
    // overflow: each component is a sum of two unit-or-smaller products,
    // and the factor-eight slack covers their rounding (including scaled
    // division/replay). The prior discount/whitening checks already ran;
    // the final refreshed absolute RHS is still checked below.
    const Eigen::Index n = row.size();
    if (retain_center && n <= 330 &&
        std::max(next_z.cwiseAbs().maxCoeff(),std::abs(whitened_observation)) <=
            std::scalbn(std::numeric_limits<double>::max(),-3*static_cast<int>(n+1))) {
        absorbed = absorb_row<false>(next_r,next_z,row,whitened_observation);
        if (!absorbed) {
            next_r = discount*information_factor_;
            for (Eigen::Index i=0;i<n;++i) row(i)=regressor(i)/observation_standard_deviation;
        }
    }
    if (!absorbed && !absorb_row(next_r, next_z, row, whitened_observation))
        return NumericalStatus::numerical_failure;

    if (retain_center) {
        // The entire criterion is still minimized at the unchanged center.
        // Recreate the absolute transformed RHS for subsequent ordinary
        // updates instead of allowing independent rotation rounding to drift
        // away from that center.  Keep the original absolute-range checks.
        for (Eigen::Index i = 0; i < parameters_.size(); ++i) {
            next_z(i) = upper_row_reduction(next_r, i, i, parameters_, 0., 1., 1., true);
            if (!std::isfinite(next_z(i))) return NumericalStatus::numerical_failure;
        }
        information_factor_.swap(next_r);
        transformed_rhs_.swap(next_z);
        return NumericalStatus::success;
    }
    if (exact_center) next_z.conservativeResize(parameters_.size());
    Vector next_parameters;
    if (!solve_upper(next_r, next_z, next_parameters))
        return NumericalStatus::numerical_failure;
    information_factor_.swap(next_r);
    transformed_rhs_.swap(next_z);
    parameters_.swap(next_parameters);
    return NumericalStatus::success;
}

Matrix SquareRootRecursiveLeastSquares::covariance_factor() const {
    const Eigen::Index n = parameters_.size();
    Matrix root(n, n);
    Vector rhs = Vector::Zero(n), column;
    for (Eigen::Index j = 0; j < n; ++j) {
        rhs(j) = 1.0;
        if (!solve_upper(information_factor_, rhs, column) || column(j) <= 0.0)
            throw std::runtime_error("Covariance root is out of range");
        root.col(j) = column;
        rhs(j) = 0.0;
    }
    return root;
}

} // namespace control_library
