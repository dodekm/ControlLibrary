#include <control_library/model_reduction.hpp>

#include "gramian_range_kernels.hpp"

#include <Eigen/QR>
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {
constexpr double eps = std::numeric_limits<double>::epsilon();

void require_finite(const Matrix& value) {
    if (!value.allFinite())
        throw std::runtime_error("model reduction produced a non-finite intermediate");
}

using detail::gramian::qr_root;
using detail::gramian::ExtendedPower;
using detail::gramian::power_value;
using detail::gramian::magnitude_less;
using detail::gramian::unsafe_square;

template <typename Initial>
Matrix initial_root(const Eigen::MatrixBase<Initial>& root) {
    if (root.cols() <= root.rows())
        return root;
    Matrix rows = root.transpose();
    return qr_root(rows);
}

Matrix square_root(Matrix root) {
    if (root.cols() == root.rows())
        return root;
    Matrix square = Matrix::Zero(root.rows(), root.rows());
    square.leftCols(root.cols()) = root;
    return square;
}

template <typename Transition>
void double_root(Matrix& root, const Eigen::MatrixBase<Transition>& transition, Matrix& rows,
                 bool& triangular) {
    const Eigen::Index n = root.rows(), width = root.cols();
    if (width == 0)
        return;
    if (width <= n / 2) {
        // F F^T + A^k F F^T (A^k)^T is represented by [F, A^k F].
        Matrix expanded(n, 2 * width);
        expanded.leftCols(width) = root;
        expanded.rightCols(width).noalias() = transition * root;
        require_finite(expanded);
        root.swap(expanded);
        triangular = false;
        return;
    }
    rows.resize(2 * width, n);
    rows.topRows(width) = root.transpose();
    if (triangular)
        rows.bottomRows(width).noalias() =
            root.transpose().triangularView<Eigen::Upper>() * transition.transpose();
    else
        rows.bottomRows(width).noalias() = rows.topRows(width) * transition.transpose();
    root = qr_root(rows);
    triangular = true;
}

void double_extended_root(Matrix& root,const ExtendedPower& power,Matrix& rows,bool transpose,
                          bool& triangular) {
    const Eigen::Index n=root.rows(),width=root.cols();
    if (width==0)
        return;
    const Matrix shifted=power.propagate(root,transpose);
    if (width<=n/2) {
        Matrix expanded(n,2*width);
        expanded.leftCols(width)=root;
        expanded.rightCols(width)=shifted;
        root.swap(expanded);
        triangular=false;
        return;
    }
    rows.resize(2*width,n);
    rows.topRows(width)=root.transpose();
    rows.bottomRows(width)=shifted.transpose();
    root=qr_root(rows);
    triangular=true;
}

// For the original represented real two-state matrix, the strict Jury
// conditions are 1-tr(A)+det(A)>0, 1+tr(A)+det(A)>0, 1-det(A)>0.
// A rounded sequence of squared powers may decay for a genuinely unstable
// near-defective matrix; an exact two-state sign screen must precede it.
bool strictly_schur_two_by_two(const Matrix& a) {
    const double x=a(0,0),y=a(0,1),z=a(1,0),w=a(1,1);
    // Strict rounded row (or column) contractions imply strict physical
    // contractions by monotonic rounding around the exactly represented 1.
    const double peak=std::max({std::abs(x),std::abs(y),std::abs(z),std::abs(w)});
    if(peak<1.0 && ((std::abs(x)+std::abs(y)<1.0 && std::abs(z)+std::abs(w)<1.0) ||
                    (std::abs(x)+std::abs(z)<1.0 && std::abs(y)+std::abs(w)<1.0)))return true;
    // Exact trace-zero matched factors (or zero diagonal and one zero
    // offdiagonal) imply det=0, hence both eigenvalues zero. Avoid three
    // large-range accumulations for these exactly nilpotent pure delays
    // and cancelling power examples. The decay method still runs.
    if(x==-w && ((x==0.0 && (y==0.0 || z==0.0)) ||
                 (x==y && w==z) || (x==z && w==y) ||
                 (x==-y && w==-z) || (x==-z && w==-y)))return true;
    if(peak<=0x1p400) {
        // Bounded ordinary products, trace and all three sums cannot overflow.
        // A conservative absolute rounding enclosure is 64*eps times the
        // sum of the magnitudes of 1, x, w and the two rounded products.
        // The small fixed number of operations has error well below this
        // enclosure; its unit term also dominates any subnormal rounding.
        // No tolerance is applied to an ambiguous Jury sign.
        const double p=x*w,q=y*z,det=p-q,trace=x+w;
        const double scale=1.0+std::abs(x)+std::abs(w)+std::abs(p)+std::abs(q);
        const double guard=64.0*eps*scale;
        const double first=(1.0-trace)+det,second=(1.0+trace)+det,third=1.0-det;
        if(first>guard && second>guard && third>guard)return true;
        if(first<-guard || second<-guard || third<-guard)return false;
    }
    using Sum=detail::QuadraticCostAccumulator;
    const auto one=Sum::split(1.0),sx=Sum::split(x),sy=Sum::split(y),sz=Sum::split(z),sw=Sum::split(w);
    const auto positive=[&](double trace_sign,double determinant_sign) {
        Sum sum;sum.add(one,one,1.0,false);
        if(trace_sign!=0.0){sum.add(sx,one,trace_sign,false);sum.add(sw,one,trace_sign,false);}
        sum.add(sx,sw,determinant_sign,false);sum.add(sy,sz,-determinant_sign,false);
        return sum.finish_scaled().fraction>0.0;
    };
    // Original dyadic values, not the rounded physical determinant or trace.
    return positive(-1.0,1.0) && positive(1.0,1.0) && positive(0.0,-1.0);
}

// At entry to an iteration, power = A^k and both roots contain the first k
// samples. Doubling concatenates the next k contributions. Use the transition
// itself for the stop test: a zero input/output must not hide an unstable mode.
void double_until_decay(Matrix power, DiscreteGramianFactors* factors,
                        bool reachability_triangular = false, bool observability_triangular = false) {
    const Eigen::Index n = power.rows();
    if(n==2 && !strictly_schur_two_by_two(power))
        throw std::runtime_error("Non-Schur represented two-state dynamics");
    const double cutoff = 32.0 * eps / static_cast<double>(n);
    const auto scaled_cutoff=power_value(cutoff);
    const double safe = std::sqrt(std::numeric_limits<double>::max() / static_cast<double>(n));
    Matrix rows, next_power;
    std::optional<ExtendedPower> extended;
    Eigen::Index samples = 1;
    for (int step = 0; step <= 48; ++step) {
        if (!extended) {
            const double magnitude = power.cwiseAbs().maxCoeff();
            // A small power certifies decay, but need not mean that all observable
            // or reachable directions have arrived in the factors. By Cayley-Hamilton,
            // n samples include every Krylov direction; an exact zero power has no tail.
            if (magnitude == 0.0 || (magnitude <= cutoff && (!factors || samples == n)))
                return;
            if (step==48)
                break;
            if (unsafe_square(power,magnitude,safe))
                extended.emplace(power);
        }
        if (extended) {
            const auto peak=extended->peak();
            if (peak.fraction==0.0 || (!magnitude_less(scaled_cutoff,peak) && (!factors || samples==n)))
                return;
            if (step==48)
                break;
            if (factors) {
                double_extended_root(factors->reachability, *extended, rows, false, reachability_triangular);
                double_extended_root(factors->observability, *extended, rows, true, observability_triangular);
            }
            *extended=extended->square();
        } else {
            if (factors) {
                double_root(factors->reachability, power, rows, reachability_triangular);
                double_root(factors->observability, power.transpose(), rows, observability_triangular);
            }
            next_power.noalias() = power * power;
            // A rounded all-zero power is not necessarily exact nilpotency
            // (nor is a nonfinite product necessarily unrepresentable after
            // signed cancellation). Recheck these rare results before using
            // them for a decay decision. Roots have already been doubled.
            if (!next_power.allFinite() || next_power.isZero(0.0))
                extended.emplace(ExtendedPower(power).square());
            else
                power.swap(next_power);
        }
        samples += std::min(samples, n - samples); // min(2*samples, n), without overflow
    }
    throw std::runtime_error("strict Schur stability not established by matrix-power decay");
}

using Spectrum = Eigen::JacobiSVD<Matrix, Eigen::NoQRPreconditioner>;

// The factors may each be representable while their cross product loses
// a surviving observable/reachable direction to cancellation or range
// rounding. Only exceptional dot products of the computed factors are
// recomputed here; the SVD and its numerical-rank criterion are unchanged.
struct CrossColumn {
    double maximum{};
    Eigen::Index first{},last{-1};
};

std::vector<CrossColumn> cross_columns(const Matrix& root) {
    std::vector<CrossColumn> columns(static_cast<std::size_t>(root.cols()));
    for(Eigen::Index j=0;j<root.cols();++j) {
        auto& column=columns[static_cast<std::size_t>(j)];
        for(Eigen::Index i=0;i<root.rows();++i) {
            const double value=std::abs(root(i,j));
            if(value==0.0)continue;
            if(column.last<0)column.first=i;
            column.last=i;
            column.maximum=std::max(column.maximum,value);
        }
    }
    return columns;
}

bool cross_dot_suspect(double value,double magnitude_o,double magnitude_r,double rows) {
    if(magnitude_o==0.0 || magnitude_r==0.0)return false;
    if(!std::isnormal(value))return true;
    const double product=magnitude_o*magnitude_r;
    if(!std::isnormal(product))return true;
    const double bound=rows*product;
    return !std::isfinite(bound) || std::abs(value)<=0x1p-16*bound;
}

double exact_cross_dot(const Matrix& o,const Matrix& r,Eigen::Index i,Eigen::Index j,
                       Eigen::Index first,Eigen::Index last,double ordinary) {
    // Refine the upper bound using actual overlapping products, avoiding
    // expensive exact sums for structural zeros or well-resolved entries.
    Eigen::Index nonzero=0;
    bool range_risk=!std::isnormal(ordinary);
    double bound=0.0,single_product=0.0;
    for(Eigen::Index k=first;k<=last;++k) {
        const double a=o(k,i),b=r(k,j);
        if(a==0.0 || b==0.0)continue;
        ++nonzero;
        single_product=a*b;
        const double product=std::abs(single_product);
        if(!std::isnormal(product))range_risk=true;
        bound+=product;
    }
    if(nonzero==0)return ordinary;
    if(nonzero==1)return single_product;
    if(!range_risk && std::isfinite(bound) && std::abs(ordinary)>0x1p-16*bound)
        return ordinary;
    using Sum=detail::QuadraticCostAccumulator;
    Sum sum;
    for(Eigen::Index k=first;k<=last;++k) {
        if(o(k,i)!=0.0 && r(k,j)!=0.0)
            sum.add(Sum::split(o(k,i)),Sum::split(r(k,j)),1.0,false);
    }
    return sum.finish();
}

// Generalize the single-product diagonal path to exact monomial factors.
// The map identifies the sole factor column of each state row; a repeated
// row or column would require a genuine dot product and rejects the shortcut.
std::optional<std::vector<Eigen::Index>> monomial_state_ports(const Matrix& root) {
    std::vector<Eigen::Index> ports(static_cast<std::size_t>(root.rows()),-1);
    for(Eigen::Index j=0;j<root.cols();++j) {
        Eigen::Index row=-1;
        for(Eigen::Index i=0;i<root.rows();++i) {
            if(root(i,j)==0.0)continue;
            if(row>=0 || ports[static_cast<std::size_t>(i)]>=0)return std::nullopt;
            row=i;
            ports[static_cast<std::size_t>(i)]=j;
        }
    }
    return ports;
}

Matrix hankel_cross(const DiscreteGramianFactors& factors) {
    const auto& o=factors.observability;
    const auto& r=factors.reachability;
    if(o.isDiagonal(0.0) && r.isDiagonal(0.0)) {
        // Each nonzero cross entry is a single product, already rounded
        // once. Avoid a dense multiply and cancellation scan entirely.
        Matrix cross=Matrix::Zero(o.cols(),r.cols());
        cross.diagonal()=o.diagonal().cwiseProduct(r.diagonal());
        require_finite(cross);
        return cross;
    }
    if(const auto op=monomial_state_ports(o)) {
        if(const auto rp=monomial_state_ports(r)) {
            Matrix cross=Matrix::Zero(o.cols(),r.cols());
            for(Eigen::Index k=0;k<o.rows();++k) {
                const auto i=(*op)[static_cast<std::size_t>(k)],j=(*rp)[static_cast<std::size_t>(k)];
                if(i>=0 && j>=0)cross(i,j)=o(k,i)*r(k,j);
            }
            require_finite(cross);
            return cross;
        }
    }
    Matrix cross=o.transpose()*r;
    const double om=o.cwiseAbs().maxCoeff(),rm=r.cwiseAbs().maxCoeff();
    if(om==0.0 || rm==0.0)return cross;
    const double product=om*rm,rows=static_cast<double>(o.rows());
    const double bound=rows*product;
    if(std::isnormal(product) && std::isfinite(bound)) {
        // Factor-two margin over the refined entry cutoff. If only a few
        // entries are suspect, refine those dots directly: a full support
        // and scale scan of both factors would be more work than necessary.
        const double cutoff=0x1p-15*bound;
        if(cross.allFinite()) {
            const double smallest=cross.cwiseAbs().minCoeff();
            if(std::isnormal(smallest) && smallest>cutoff)return cross;
        }
        const auto suspect=[&](double value) {
            return !std::isnormal(value) || std::abs(value)<=cutoff;
        };
        std::vector<Eigen::Index> positions;
        bool many=false;
        for(Eigen::Index k=0;k<cross.size();++k) {
            if(!suspect(cross.data()[k]))continue;
            if(positions.size()==static_cast<std::size_t>(o.rows())) {many=true;break;}
            positions.push_back(k);
        }
        if(!many) {
            for(const auto k:positions) {
                const Eigen::Index i=k%cross.rows(), j=k/cross.rows();
                cross(i,j)=exact_cross_dot(o,r,i,j,0,o.rows()-1,cross(i,j));
            }
            require_finite(cross);
            return cross;
        }
    }
    const auto oc=cross_columns(o),rc=cross_columns(r);
    for(Eigen::Index j=0;j<cross.cols();++j) {
        const auto cj=rc[static_cast<std::size_t>(j)];
        for(Eigen::Index i=0;i<cross.rows();++i) {
            const auto ci=oc[static_cast<std::size_t>(i)];
            const auto first=std::max(ci.first,cj.first),last=std::min(ci.last,cj.last);
            if(first>last || !cross_dot_suspect(cross(i,j),ci.maximum,cj.maximum,
                                             static_cast<double>(last-first+1)))
                continue;
            cross(i,j)=exact_cross_dot(o,r,i,j,first,last,cross(i,j));
        }
    }
    require_finite(cross);
    return cross;
}

Spectrum decompose(const DiscreteGramianFactors& factors, unsigned int options) {
    const Matrix cross=hankel_cross(factors);
    Spectrum svd(cross, options);
    if (svd.info() != Eigen::Success || !svd.singularValues().allFinite())
        throw std::runtime_error("Hankel singular value decomposition failed");
    return svd;
}
struct BinaryNorm {
    double fraction;
    int exponent;
};

// The row norm itself may exceed the finite double range, even when its
// product with the corresponding dual row norm is representable.
BinaryNorm row_norm(const Matrix& root, Eigen::Index k) {
    const double scale = root.row(k).cwiseAbs().maxCoeff();
    int exponent = 0;
    const double fraction = std::frexp(scale, &exponent);
    if (scale == 0.0)
        return {0.0, 0};
    double sum = 0.0;
    for (Eigen::Index j = 0; j < root.cols(); ++j) {
        const double ratio = root(k,j) / scale;
        sum += ratio*ratio;
    }
    return {fraction*std::sqrt(sum), exponent};
}

// O^T R = sum_k (O.row(k))^T R.row(k). A normwise multiplication-error
// bound is governed by |O|^T |R|, whose Frobenius norm is no larger than
// sum_k ||O.row(k)||_2 ||R.row(k)||_2. This bound includes cancellation
// (unlike ||O^T R||), but avoids multiplying unrelated large state-unit
// scales. Accumulate in exponent-balanced units, including the roundoff
// factor before restoring each product's exponent.
double hankel_rank_tolerance(const DiscreteGramianFactors& factors) {
    const Eigen::Index n = factors.reachability.rows();
    const double coefficient = 16.0*eps*static_cast<double>(n);
    double tolerance = 0.0;
    for (Eigen::Index k = 0; k < n; ++k) {
        const auto o = row_norm(factors.observability, k);
        const auto r = row_norm(factors.reachability, k);
        if (o.fraction != 0.0 && r.fraction != 0.0) {
            double term = std::scalbn(coefficient*o.fraction*r.fraction, o.exponent+r.exponent);
            // A positive exact term rounded below the smallest positive
            // double cannot justify a zero rank tolerance.
            if (term == 0.0)
                term = std::numeric_limits<double>::denorm_min();
            tolerance += term;
        }
    }
    if (!std::isfinite(tolerance))
        throw std::runtime_error("Hankel rank threshold overflow");
    return tolerance;
}

} // namespace

DiscreteGramianFactors discrete_gramian_factors(const DiscreteStateSpace& model) {
    validate(model);
    DiscreteGramianFactors factors{initial_root(model.B), initial_root(model.C.transpose())};
    double_until_decay(model.A, &factors, model.B.cols() > model.B.rows(),
                       model.C.rows() > model.C.cols());
    return {square_root(std::move(factors.reachability)),
            square_root(std::move(factors.observability))};
}

Vector discrete_hankel_singular_values(const DiscreteStateSpace& model) {
    return decompose(discrete_gramian_factors(model), 0).singularValues();
}

BalancedTruncationResult balanced_truncation(const DiscreteStateSpace& model, Eigen::Index order) {
    const Eigen::Index n = model.A.rows();
    if (order < 1 || order > n)
        throw std::invalid_argument("balanced truncation requires an order in [1, n]");
    const auto factors = discrete_gramian_factors(model);
    const auto svd = decompose(factors, Eigen::ComputeFullU | Eigen::ComputeFullV);
    BalancedTruncationResult result;
    result.hankel_singular_values = svd.singularValues();
    const Vector& hsv = result.hankel_singular_values;

    const double tolerance = hankel_rank_tolerance(factors);
    result.numerical_rank = (hsv.array() > tolerance).count();
    if (order > result.numerical_rank)
        throw std::invalid_argument("requested order exceeds the resolved Hankel rank");
    if (order < n && hsv(order - 1) - hsv(order) <= tolerance)
        throw std::invalid_argument("requested order splits an unresolved Hankel cluster");

    const Vector inverse_roots = hsv.head(order).cwiseSqrt().cwiseInverse();
    result.lift = factors.reachability * svd.matrixV().leftCols(order) * inverse_roots.asDiagonal();
    result.project = inverse_roots.asDiagonal() * svd.matrixU().leftCols(order).transpose() *
                     factors.observability.transpose();
    require_finite(result.lift);
    require_finite(result.project);
    const Matrix defect = result.project * result.lift - Matrix::Identity(order, order);
    if (!defect.allFinite() || defect.norm() > 1e-8)
        throw std::runtime_error("balanced projections lost biorthogonality");

    result.model = {result.project * model.A * result.lift, result.project * model.B,
                    model.C * result.lift, model.D, model.sample_time};
    require_finite(result.model.A);
    require_finite(result.model.B);
    require_finite(result.model.C);
    double_until_decay(result.model.A, nullptr);
    result.error_bound = 2.0 * hsv.tail(n - order).sum();
    if (!std::isfinite(result.error_bound))
        throw std::runtime_error("balanced truncation error bound overflow");
    return result;
}

} // namespace control_library
