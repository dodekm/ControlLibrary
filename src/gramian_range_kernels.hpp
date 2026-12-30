#pragma once

// Shared internal range-safe square-root and binary transition-power kernels.
// This header is implementation-only, not part of the public interface.
#include <control_library/types.hpp>
#include "quadratic_cost_accumulator.hpp"
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace control_library::detail::gramian {
inline void require_finite(const Matrix& value) {
    if (!value.allFinite())
        throw std::overflow_error("Gramian factor intermediate is out of range");
}

struct BinaryTerm {
    double fraction;
    int exponent;
};

inline BinaryTerm binary_ratio(double numerator, double scaled_denominator, int denominator_exponent) {
    int ne = 0, de = 0;
    const double nf = std::frexp(numerator, &ne), df = std::frexp(scaled_denominator, &de);
    return {nf/df, ne-de-denominator_exponent};
}

inline BinaryTerm binary_product(BinaryTerm coefficient, double value) {
    int exponent = 0;
    const double fraction = std::frexp(value, &exponent);
    return {coefficient.fraction*fraction, coefficient.exponent+exponent};
}

inline double rotation_sum(BinaryTerm a, double x, BinaryTerm b, double y) {
    const auto left = binary_product(a,x), right = binary_product(b,y);
    if (left.fraction == 0.0)
        return std::scalbn(right.fraction,right.exponent);
    if (right.fraction == 0.0)
        return std::scalbn(left.fraction,left.exponent);
    const int exponent = std::max(left.exponent,right.exponent);
    return std::scalbn(std::scalbn(left.fraction,left.exponent-exponent) +
                       std::scalbn(right.fraction,right.exponent-exponent), exponent);
}

// Rare fallback when a single state column has extreme internal dynamic
// range. A tiny rotation coefficient may be unrepresentable by itself but
// its product with a large entry in another column may be ordinary. Keep
// rotation coefficients and products in separate binary exponents; no
// premature tiny-coefficient zero or unrepresentable column normalization.
inline Matrix givens_root(Matrix& rows) {
    const Eigen::Index n = rows.cols();
    for (Eigen::Index j = 0; j < n; ++j) {
        for (Eigen::Index i = j+1; i < rows.rows(); ++i) {
            const double a = rows(j,j), b = rows(i,j);
            if (b == 0.0)
                continue;
            if (a == 0.0) {
                rows.row(j).segment(j,n-j).swap(rows.row(i).segment(j,n-j));
                continue;
            }
            double radius=std::hypot(a,b);
            if (!std::isfinite(radius))
                throw std::overflow_error("Gramian QR column norm exceeds numerical range");
            int exponent=0;
            double scaled_a=a,scaled_b=b,scaled_radius=radius;
            if (!std::isnormal(radius)) {
                // A rounded subnormal radius cannot define orthogonal
                // coefficients accurately; keep the radius in normal units.
                std::frexp(std::max(std::abs(a),std::abs(b)),&exponent);
                scaled_a=std::scalbn(a,-exponent);
                scaled_b=std::scalbn(b,-exponent);
                scaled_radius=std::hypot(scaled_a,scaled_b);
                radius=std::scalbn(scaled_radius,exponent);
            }
            const double c_fast=scaled_a/scaled_radius,z_fast=scaled_b/scaled_radius;
            // Givens is a rare range-sensitive fallback, but most rotations
            // inside it may still be entirely ordinary. Use inexpensive
            // products when both coefficients and every nonzero term are
            // normal. Retain the exponent-aware calculation on *actual*
            // risk, including a tiny coefficient times a large trailing entry.
            const bool normal_coefficients=std::isnormal(scaled_a) && std::isnormal(scaled_b) &&
                std::isnormal(c_fast) && std::isnormal(z_fast);
            const double floor=normal_coefficients ? std::numeric_limits<double>::min()/
                                  std::min(std::abs(c_fast),std::abs(z_fast)) : 0.0;
            bool binary_ready=false;
            BinaryTerm c{},z{};
            for (Eigen::Index k = j+1; k < n; ++k) {
                const double x=rows(j,k), y=rows(i,k);
                if (x==0.0 && y==0.0)
                    continue;
                double top=0.0,bottom=0.0;
                bool top_ready=false,bottom_ready=false;
                if (normal_coefficients) {
                    top=c_fast*x+z_fast*y;
                    bottom=c_fast*y-z_fast*x;
                    const bool safe_products=(x==0.0 || std::abs(x)>=floor) &&
                                             (y==0.0 || std::abs(y)>=floor);
                    // If the result itself is normal, absolute error from
                    // rounded-underflow products is at most a denormal
                    // quantum (one relative ulp or less). The other output
                    // can independently need exponent-aware cancellation.
                    top_ready=std::isfinite(top) && (safe_products || std::isnormal(top));
                    bottom_ready=std::isfinite(bottom) && (safe_products || std::isnormal(bottom));
                }
                // Normal coefficients can also produce a subnormal result.
                // Lift both products by an exact power of two, sum before
                // restoring the physical units, and accept only when the
                // lifted products have no range loss. This avoids separate
                // mantissa/exponent bookkeeping on ordinary tiny rotations.
                if (normal_coefficients && (!top_ready || !bottom_ready)) {
                    constexpr double lift=0x1p512, restore=0x1p-512;
                    const double c_lift=c_fast*lift,z_lift=z_fast*lift;
                    auto try_lifted=[&](double l,double lv,double r,double rv,double& result) {
                        const double left=l*lv,right=r*rv;
                        if ((lv!=0.0 && !std::isnormal(left)) ||
                                (rv!=0.0 && !std::isnormal(right)))
                            return false;
                        const double sum=left+right;
                        if (!std::isfinite(sum))
                            return false;
                        result=sum*restore;
                        return true;
                    };
                    if (!top_ready)
                        top_ready=try_lifted(c_lift,x,z_lift,y,top);
                    if (!bottom_ready)
                        bottom_ready=try_lifted(-z_lift,x,c_lift,y,bottom);
                }
                if (!top_ready || !bottom_ready) {
                    if (!binary_ready) {
                        c=binary_ratio(a,scaled_radius,exponent);
                        z=binary_ratio(b,scaled_radius,exponent);
                        binary_ready=true;
                    }
                    const BinaryTerm negative_z{-z.fraction,z.exponent};
                    if (!top_ready)
                        top=rotation_sum(c,x,z,y);
                    if (!bottom_ready)
                        bottom=rotation_sum(negative_z,x,c,y);
                }
                if (!std::isfinite(top) || !std::isfinite(bottom))
                    throw std::overflow_error("Gramian Givens QR intermediate exceeds numerical range");
                rows(j,k)=top;
                rows(i,k)=bottom;
            }
            rows(j,j)=radius;
            rows(i,j)=0.0;
        }
    }
    Matrix root = rows.topRows(n).transpose().triangularView<Eigen::Lower>();
    require_finite(root);
    return root;
}

// Compress the rows of X to R without forming X^T X or factoring a possibly
// singular Gramian. The resulting root is R^T. A common scale is fast for
// ordinary dynamic ranges, but can erase a physically represented column.
// When input coefficients would enter the squared-underflow range, normalize
// each state column independently by an exact power of two: X = Y D,
// Y = Q R_y, hence X^T X = (D R_y^T)(D R_y^T)^T. The factor restores the
// original state units row by row, before any reachability/observability
// products combine complementary state scales.
inline Matrix qr_root(Matrix& rows) {
    const Eigen::Index n = rows.cols();
    require_finite(rows);
    const double scale = rows.cwiseAbs().maxCoeff();
    if (scale == 0.0)
        return Matrix::Zero(n, n);
    double minimum = scale;
    for (Eigen::Index k = 0; k < rows.size(); ++k) {
        const double magnitude = std::abs(rows.data()[k]);
        if (magnitude != 0.0)
            minimum = std::min(minimum, magnitude);
    }
    if (minimum / scale >= std::sqrt(std::numeric_limits<double>::min())) {
        rows /= scale;
        const Eigen::HouseholderQR<Eigen::Ref<Matrix>> qr(rows);
        Matrix root = qr.matrixQR().topRows(n).transpose().triangularView<Eigen::Lower>();
        root *= scale;
        require_finite(root);
        return root;
    }

    std::vector<int> exponents(static_cast<std::size_t>(n));
    const double square_root_min = std::sqrt(std::numeric_limits<double>::min());
    // Decide the fallback before mutating any column. This also keeps
    // squared-norm underflow from silently suppressing a Givens rotation.
    for (Eigen::Index j = 0; j < n; ++j) {
        const double maximum = rows.col(j).cwiseAbs().maxCoeff();
        double column_minimum = maximum;
        for (Eigen::Index i = 0; i < rows.rows(); ++i) {
            const double magnitude = std::abs(rows(i,j));
            if (magnitude != 0.0)
                column_minimum = std::min(column_minimum,magnitude);
        }
        if (maximum != 0.0 && column_minimum/maximum < square_root_min)
            return givens_root(rows);
        std::frexp(maximum,&exponents[static_cast<std::size_t>(j)]);
    }
    for (Eigen::Index j = 0; j < n; ++j)
        for (Eigen::Index i = 0; i < rows.rows(); ++i)
            rows(i,j) = std::scalbn(rows(i,j),-exponents[static_cast<std::size_t>(j)]);
    const Eigen::HouseholderQR<Eigen::Ref<Matrix>> qr(rows);
    Matrix root = qr.matrixQR().topRows(n).transpose().triangularView<Eigen::Lower>();
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j <= i; ++j)
            root(i,j) = std::scalbn(root(i,j), exponents[static_cast<std::size_t>(i)]);
    require_finite(root);
    return root;
}

// A finite signed-64-bit sample horizon has up to 63 power bits.
// A binary64 transition exponent times that horizon can exceed int64_t,
// even for a harmless decaying mode alongside an integrator. Store a signed
// high limb and a nonnegative low limb (radix 2^32); exact exponent comparison,
// addition and subtraction are portable without compiler-specific int128.
struct WideExponent {
    static constexpr std::int64_t radix=std::int64_t{1}<<32;
    std::int64_t high=0;
    std::uint32_t low=0;
    WideExponent()=default;
    WideExponent(std::int64_t value) {
        high=value/radix;
        auto remainder=value%radix;
        if (remainder<0) { --high; remainder+=radix; }
        low=static_cast<std::uint32_t>(remainder);
    }
    friend bool operator==(WideExponent a,WideExponent b) {return a.high==b.high && a.low==b.low;}
    friend bool operator!=(WideExponent a,WideExponent b) {return !(a==b);}
    friend bool operator<(WideExponent a,WideExponent b) {
        return a.high<b.high || (a.high==b.high && a.low<b.low);
    }
    friend bool operator>(WideExponent a,WideExponent b) {return b<a;}
    friend bool operator<=(WideExponent a,WideExponent b) {return !(b<a);}
    friend WideExponent operator+(WideExponent a,WideExponent b) {
        if ((b.high>0 && a.high>std::numeric_limits<std::int64_t>::max()-b.high) ||
            (b.high<0 && a.high<std::numeric_limits<std::int64_t>::min()-b.high))
            throw std::overflow_error("Gramian exceptional power exponent is out of range");
        WideExponent result;
        const std::uint64_t digits=static_cast<std::uint64_t>(a.low)+b.low;
        result.high=a.high+b.high;
        if (digits>>32) {
            if (result.high==std::numeric_limits<std::int64_t>::max())
                throw std::overflow_error("Gramian exceptional power exponent is out of range");
            ++result.high;
        }
        result.low=static_cast<std::uint32_t>(digits);
        return result;
    }
    friend WideExponent operator-(WideExponent a,WideExponent b) {
        if ((b.high>0 && a.high<std::numeric_limits<std::int64_t>::min()+b.high) ||
            (b.high<0 && a.high>std::numeric_limits<std::int64_t>::max()+b.high))
            throw std::overflow_error("Gramian exceptional power exponent is out of range");
        WideExponent result;
        result.high=a.high-b.high;
        if (a.low<b.low) {
            if (result.high==std::numeric_limits<std::int64_t>::min())
                throw std::overflow_error("Gramian exceptional power exponent is out of range");
            --result.high;
        }
        result.low=static_cast<std::uint32_t>(static_cast<std::uint64_t>(a.low)+radix-b.low);
        return result;
    }
    int small_int() const {
        if (high==0 && low<=static_cast<std::uint32_t>(std::numeric_limits<int>::max()))
            return static_cast<int>(low);
        if (high==-1 && static_cast<std::int64_t>(low)-radix>=std::numeric_limits<int>::min())
            return static_cast<int>(static_cast<std::int64_t>(low)-radix);
        throw std::overflow_error("Gramian exceptional power exponent difference out of range");
    }
};

struct PowerValue {
    double fraction = 0.0;
    WideExponent exponent{};
};

inline PowerValue power_value(double value) {
    int exponent = 0;
    const double fraction = std::frexp(value,&exponent);
    return {fraction,exponent};
}

inline PowerValue product_value(PowerValue a, PowerValue b) {
    int shift = 0;
    const double fraction = std::frexp(a.fraction*b.fraction,&shift);
    return {fraction,a.exponent+b.exponent+shift};
}

inline bool magnitude_less(PowerValue a, PowerValue b) {
    if (a.fraction == 0.0 || b.fraction == 0.0)
        return a.fraction == 0.0 && b.fraction != 0.0;
    return a.exponent < b.exponent ||
           (a.exponent == b.exponent && std::abs(a.fraction) < std::abs(b.fraction));
}

inline double represented_value(PowerValue value) {
    if (value.fraction == 0.0 || value.exponent < -1074)
        return 0.0;
    if (value.exponent > std::numeric_limits<double>::max_exponent)
        throw std::overflow_error("Gramian propagated root exceeds numerical range");
    const double result = std::scalbn(value.fraction,value.exponent.small_int());
    if (!std::isfinite(result))
        throw std::overflow_error("Gramian propagated root exceeds numerical range");
    return result;
}

// Exact signed accumulation of the current (rounded, binary mantissa) power
// entries. Rebase exponents within a local dot-product window; the existing
// exact product accumulator avoids materializing oversized products. A wide
// exponent window is handled by separated groups. Each nonzero exact sum of
// a group is at least 2^(its smallest product exponent - 106), because the
// product of two binary64 significands has at most 106 bits. With the gap
// below, all remaining terms together are less than 2^-64 relative to that
// nonzero sum. Such terms cannot change its order/meaning, although an exact
// midpoint tie in binary64 rounding may differ by one last bit. If the high
// group cancels exactly, *always* process the lower group. A connected span
// exceeding the accumulator's safe 6000-bit window explicitly fails.
inline void add_power_term(QuadraticCostAccumulator& sum,PowerValue a,PowerValue b,WideExponent reference) {
    auto af=QuadraticCostAccumulator::split(a.fraction);
    af.exponent+=(a.exponent+b.exponent-reference).small_int();
    sum.add(af,QuadraticCostAccumulator::split(b.fraction),1.0,false);
}

struct PowerDotTerm {
    PowerValue a,b;
    WideExponent exponent;
};

inline PowerValue separated_power_dot(std::vector<PowerDotTerm>& terms,Eigen::Index count) {
    std::sort(terms.begin(),terms.end(),[](const auto& a,const auto& b){return a.exponent>b.exponent;});
    int ceiling_log2=0;
    for (auto k=count-1;k>0;k/=2)
        ++ceiling_log2;
    const int gap_limit=170+ceiling_log2;
    for (std::size_t first=0;first<terms.size();) {
        std::size_t last=first+1;
        while (last<terms.size() && terms[last-1].exponent-terms[last].exponent<=gap_limit)
            ++last;
        const auto span=terms[first].exponent-terms[last-1].exponent;
        if (span>6000)
            throw std::overflow_error("Gramian exceptional power dot-product connected exponent span unresolved");
        const auto reference=terms[last-1].exponent+span.small_int()/2;
        QuadraticCostAccumulator sum;
        for (std::size_t k=first;k<last;++k)
            add_power_term(sum,terms[k].a,terms[k].b,reference);
        const auto group=sum.finish_scaled();
        if (group.fraction!=0.0)
            return {group.fraction,reference+group.exponent};
        first=last;
    }
    return {};
}

template <typename Left,typename Right>
PowerValue scaled_power_dot(Eigen::Index count,Left left,Right right) {
    WideExponent low,high;
    Eigen::Index nonzero = 0;
    PowerValue a_single, b_single;
    for (Eigen::Index k=0; k<count; ++k) {
        const auto a=left(k), b=right(k);
        if (a.fraction==0.0 || b.fraction==0.0)
            continue;
        const auto exponent=a.exponent+b.exponent;
        if (nonzero++==0) {
            low=high=exponent;
            a_single=a; b_single=b;
        } else {
            low=std::min(low,exponent); high=std::max(high,exponent);
        }
    }
    if (nonzero==0)
        return {};
    if (nonzero==1)
        return product_value(a_single,b_single);
    const auto span=high-low;
    if (span>6000) {
        std::vector<PowerDotTerm> terms;
        terms.reserve(static_cast<std::size_t>(nonzero));
        for (Eigen::Index k=0;k<count;++k) {
            const auto a=left(k),b=right(k);
            if (a.fraction!=0.0 && b.fraction!=0.0)
                terms.push_back({a,b,a.exponent+b.exponent});
        }
        return separated_power_dot(terms,count);
    }
    const auto reference=low+span.small_int()/2;
    QuadraticCostAccumulator sum;
    for (Eigen::Index k=0;k<count;++k) {
        const auto a=left(k),b=right(k);
        if (a.fraction!=0.0 && b.fraction!=0.0)
            add_power_term(sum,a,b,reference);
    }
    const auto exact=sum.finish_scaled();
    return {exact.fraction,exact.fraction==0.0 ? WideExponent{} : reference+exact.exponent};
}

struct ExtendedPower {
    Matrix fraction;
    std::vector<WideExponent> exponent;

    ExtendedPower(Eigen::Index rows,Eigen::Index cols) : fraction(rows,cols),
        exponent(static_cast<std::size_t>(fraction.size())) {}
    explicit ExtendedPower(const Matrix& matrix) : ExtendedPower(matrix.rows(),matrix.cols()) {
        for (Eigen::Index j=0; j<matrix.cols(); ++j)
            for (Eigen::Index i=0; i<matrix.rows(); ++i)
                set(i,j,power_value(matrix(i,j)));
    }
    PowerValue at(Eigen::Index i,Eigen::Index j) const {
        return {fraction(i,j),exponent[static_cast<std::size_t>(j*fraction.rows()+i)]};
    }
    void set(Eigen::Index i,Eigen::Index j,PowerValue value) {
        fraction(i,j)=value.fraction;
        exponent[static_cast<std::size_t>(j*fraction.rows()+i)]=value.exponent;
    }
    PowerValue peak() const {
        PowerValue maximum;
        for (Eigen::Index j=0; j<fraction.cols(); ++j)
            for (Eigen::Index i=0; i<fraction.rows(); ++i)
                if (magnitude_less(maximum,at(i,j)))
                    maximum=at(i,j);
        return maximum;
    }
    // If a power's entries share a safe binary range, its common exponent
    // can remain separate while Eigen multiplies ordinary mantissas. Limit
    // nonzero entries to a 500-bit span, so every nonzero mantissa product
    // is normal (including squares). Otherwise keep per-entry exponents.
    bool common_scale(Matrix& scaled,WideExponent& reference) const {
        const auto maximum=peak();
        reference=maximum.exponent;
        scaled.resize(fraction.rows(),fraction.cols());
        for (Eigen::Index j=0;j<fraction.cols();++j) {
            for (Eigen::Index i=0;i<fraction.rows();++i) {
                const auto value=at(i,j);
                if (value.fraction==0.0) {
                    scaled(i,j)=0.0;
                    continue;
                }
                const auto difference=value.exponent-reference;
                if (difference < -500)
                    return false;
                scaled(i,j)=std::scalbn(value.fraction,difference.small_int());
            }
        }
        return true;
    }

    ExtendedPower square() const {
        const Eigen::Index n=fraction.rows();
        ExtendedPower squared(n,n);
        Matrix scaled;
        WideExponent reference;
        if (common_scale(scaled,reference)) {
            const Matrix product=scaled*scaled;
            const Matrix bound=scaled.cwiseAbs()*scaled.cwiseAbs();
            const auto common_exponent=reference+reference;
            // Each bound entry sums the *actual* nonnegative product
            // magnitudes. Moderately conditioned dots preserve ordinary
            // matrix-multiply accuracy (roundoff amplified by at most 32).
            // Ill-conditioned, nonfinite or cancelling-to-zero dots are
            // independently recomputed with the exact binary accumulator.
            for (Eigen::Index j=0;j<n;++j) {
                for (Eigen::Index i=0;i<n;++i) {
                    const double value=product(i,j), magnitude=bound(i,j);
                    if (magnitude==0.0 && value==0.0) {
                        squared.set(i,j,{}); // no nonzero normal products
                    } else if (std::isfinite(value) && std::isfinite(magnitude) &&
                               std::abs(value)>=magnitude/32.0 && value!=0.0) {
                        auto item=power_value(value);
                        item.exponent=item.exponent+common_exponent;
                        squared.set(i,j,item);
                    } else {
                        squared.set(i,j,scaled_power_dot(n,[&](Eigen::Index k){return at(i,k);},
                                                           [&](Eigen::Index k){return at(k,j);}));
                    }
                }
            }
            return squared;
        }
        for (Eigen::Index j=0; j<n; ++j)
            for (Eigen::Index i=0; i<n; ++i)
                squared.set(i,j,scaled_power_dot(n,[&](Eigen::Index k){return at(i,k);},
                                                   [&](Eigen::Index k){return at(k,j);}));
        return squared;
    }
    Matrix propagate(const Matrix& root,bool transpose) const {
        const Eigen::Index n=fraction.rows();
        Matrix shifted(n,root.cols()),scaled;
        WideExponent reference;
        if (common_scale(scaled,reference)) {
            // Normalize each root column separately; different physical state
            // units or a tiny trailing factor cannot force a common root scale.
            // Temporary tiny products/entries may underflow in these units,
            // so include an absolute bound on that omitted roundoff before
            // trusting a dot, and restore only a normally represented result.
            Matrix normalized=root;
            std::vector<int> exponents(static_cast<std::size_t>(root.cols()));
            std::vector<unsigned char> zero(static_cast<std::size_t>(root.cols()));
            for (Eigen::Index j=0;j<root.cols();++j) {
                const double maximum=root.col(j).cwiseAbs().maxCoeff();
                int exponent=0;
                std::frexp(maximum,&exponent);
                exponents[static_cast<std::size_t>(j)]=exponent;
                zero[static_cast<std::size_t>(j)]=static_cast<unsigned char>(maximum==0.0);
                for (Eigen::Index i=0;i<n;++i)
                    normalized(i,j)=std::scalbn(root(i,j),-exponent);
            }
            Matrix product,bound;
            if (transpose) {
                product=scaled.transpose()*normalized;
                bound=scaled.transpose().cwiseAbs()*normalized.cwiseAbs();
            } else {
                product=scaled*normalized;
                bound=scaled.cwiseAbs()*normalized.cwiseAbs();
            }
            const double underflow_floor=8.0*static_cast<double>(n)*std::numeric_limits<double>::min();
            for (Eigen::Index j=0;j<root.cols();++j) {
                const auto common_exponent=reference+exponents[static_cast<std::size_t>(j)];
                for (Eigen::Index i=0;i<n;++i) {
                    if (zero[static_cast<std::size_t>(j)]) {
                        shifted(i,j)=0.0;
                        continue;
                    }
                    const double value=product(i,j),magnitude=bound(i,j);
                    if (std::isfinite(value) && std::isfinite(magnitude) &&
                            std::abs(value)>std::max(magnitude/32.0,underflow_floor)) {
                        auto item=power_value(value);
                        item.exponent=item.exponent+common_exponent;
                        if (std::numeric_limits<double>::min_exponent<=item.exponent &&
                                item.exponent<=std::numeric_limits<double>::max_exponent) {
                            shifted(i,j)=represented_value(item);
                            continue;
                        }
                        // A well-conditioned scaled dot below a quarter of
                        // the denormal quantum necessarily rounds to zero.
                        // Keep a full extra factor-of-two guard against the
                        // ordinary reduction error; borderline subnormals
                        // and half-quantum ties still use the exact dot.
                        constexpr int safely_zero=std::numeric_limits<double>::min_exponent-
                            std::numeric_limits<double>::digits-2;
                        if (item.exponent<=safely_zero &&
                                64.0*static_cast<double>(n)*std::numeric_limits<double>::epsilon()<0.125) {
                            shifted(i,j)=0.0;
                            continue;
                        }
                    }
                    // Recover cancellation, temporary underflow, borderline
                    // restoration and overflowing products from original
                    // represented factors, not the normalized temporary.
                    shifted(i,j)=represented_value(scaled_power_dot(n,
                        [&](Eigen::Index k){return transpose ? at(k,i) : at(i,k);},
                        [&](Eigen::Index k){return power_value(root(k,j));}));
                }
            }
            return shifted;
        }
        const ExtendedPower input(root);
        for (Eigen::Index j=0; j<root.cols(); ++j)
            for (Eigen::Index i=0; i<n; ++i)
                shifted(i,j)=represented_value(scaled_power_dot(n,
                    [&](Eigen::Index k){return transpose ? at(k,i) : at(i,k);},
                    [&](Eigen::Index k){return input.at(k,j);}));
        return shifted;
    }
};

inline bool unsafe_square(const Matrix& power,double magnitude,double safe) {
    if (magnitude>=safe)
        return true;
    // Any nonzero factors below sqrt(min normal) can have a subnormal or
    // unrepresentable power entry, even though its subsequent propagation
    // into a root may be ordinary. Do not equate underflow with exact zero.
    const double tiny=std::sqrt(std::numeric_limits<double>::min());
    for (Eigen::Index k=0; k<power.size(); ++k)
        if (power.data()[k]!=0.0 && std::abs(power.data()[k])<tiny)
            return true;
    return false;
}

} // namespace control_library::detail::gramian
