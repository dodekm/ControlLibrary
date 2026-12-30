#include <control_library/finite_horizon_gramians.hpp>

#include "gramian_range_kernels.hpp"

#include <Eigen/QR>

#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {

void require_finite(const Matrix& matrix) {
    if (!matrix.allFinite())
        throw std::overflow_error("Finite-horizon Gramian intermediate is out of range");
}

using detail::gramian::ExtendedPower;
using detail::gramian::qr_root;
using detail::gramian::unsafe_square;

// Find the smallest nonzero magnitude without interpreting represented
// subnormals as a zero channel.
double minimum_magnitude(const Matrix& matrix) {
    double minimum=std::numeric_limits<double>::infinity();
    for (Eigen::Index k=0; k<matrix.size(); ++k) {
        const double magnitude=std::abs(matrix.data()[k]);
        if (magnitude!=0.0)
            minimum=std::min(minimum,magnitude);
    }
    return minimum;
}

// A represented signed permutation has exactly one +1 or -1 in each
// row and column. Its powers and propagation are permutations/sign flips,
// with no numerical rank tolerance or potentially rounded identity test.
struct SignedPermutation {
    std::vector<Eigen::Index> column;
    std::vector<double> sign;

    static std::optional<SignedPermutation> detect(const Matrix& a) {
        const Eigen::Index n=a.rows();
        SignedPermutation p{std::vector<Eigen::Index>(static_cast<std::size_t>(n),-1),
                            std::vector<double>(static_cast<std::size_t>(n))};
        for (Eigen::Index j=0;j<n;++j) {
            bool found=false;
            for (Eigen::Index i=0;i<n;++i) {
                const double value=a(i,j);
                if (value==0.0)
                    continue;
                const auto row=static_cast<std::size_t>(i);
                if (found || p.column[row]!=-1 || (value!=1.0 && value!=-1.0))
                    return std::nullopt;
                found=true;
                p.column[row]=j;
                p.sign[row]=value;
            }
            if (!found)
                return std::nullopt;
        }
        return p;
    }

    bool unit_identity() const {
        for (std::size_t i=0;i<column.size();++i)
            if (column[i]!=static_cast<Eigen::Index>(i) || sign[i]!=sign[0])
                return false;
        return true;
    }
    Matrix propagate(const Matrix& root,bool transpose) const {
        Matrix shifted(root.rows(),root.cols());
        for (std::size_t i=0;i<column.size();++i) {
            const auto row=static_cast<Eigen::Index>(i);
            if (transpose)
                shifted.row(column[i])=sign[i]*root.row(row);
            else
                shifted.row(row)=sign[i]*root.row(column[i]);
        }
        return shifted;
    }
    void square() {
        auto next_column=column;
        auto next_sign=sign;
        for (std::size_t i=0;i<column.size();++i) {
            const auto j=static_cast<std::size_t>(column[i]);
            next_column[i]=column[j];
            next_sign[i]=sign[i]*sign[j];
        }
        column.swap(next_column);
        sign.swap(next_sign);
    }
};

class FinitePower {
  public:
    explicit FinitePower(Matrix initial) : ordinary_(std::move(initial)),
        permutation_(SignedPermutation::detect(ordinary_)) {
        if (!permutation_)
            refresh_bounds();
    }

    bool unit_identity() const { return permutation_ && permutation_->unit_identity(); }

    bool no_representable_tail() const {
        if (permutation_)
            return false;
        if (!extended_)
            return maximum_==0.0;
        const auto peak=extended_->peak();
        if (peak.fraction==0.0)
            return true;
        // Bound the *whole propagated root* norm using at most n^2
        // entries/products: n^2*max(abs(P))*max(abs(F)) < 2^-1077,
        // even at the largest finite represented factor magnitude.
        // Later powers contract geometrically, so no finite represented
        // root can gain a direction from this tail. This is a representable-
        // range cutoff, not a rank/stability tolerance; a whole-tail norm
        // bound also accounts for aggregation of individually tiny entries.
        int ceiling_log2=0;
        for (auto k=ordinary_.rows()-1; k>0; k/=2)
            ++ceiling_log2;
        constexpr int tail_exponent=std::numeric_limits<double>::min_exponent-
            std::numeric_limits<double>::digits-3-std::numeric_limits<double>::max_exponent;
        return peak.exponent<=tail_exponent-2*ceiling_log2;
    }

    Matrix propagate(const Matrix& root,bool transpose) const {
        if (permutation_)
            return permutation_->propagate(root,transpose);
        if (extended_)
            return extended_->propagate(root,transpose);
        const double root_minimum=minimum_magnitude(root);
        // Finite products can also underflow before their sum is formed (for
        // example two half-denormal products add to a represented denormal).
        // Switch before such multiplication rather than retry only infinities.
        if (minimum_<=std::numeric_limits<double>::min()/root_minimum)
            return ExtendedPower(ordinary_).propagate(root,transpose);
        Matrix shifted;
        if (transpose)
            shifted=ordinary_.transpose()*root;
        else
            shifted=ordinary_*root;
        // An ordinary all-zero image may also be rounded cancellation,
        // even when the individual products are in the normal range.
        if (!shifted.allFinite() || shifted.cwiseAbs().maxCoeff()==0.0)
            shifted=ExtendedPower(ordinary_).propagate(root,transpose);
        require_finite(shifted);
        return shifted;
    }

    void square() {
        if (permutation_) {
            permutation_->square();
            return;
        }
        if (extended_) {
            *extended_=extended_->square();
            return;
        }
        const double safe=std::sqrt(std::numeric_limits<double>::max()/
                                    static_cast<double>(ordinary_.rows()));
        if (unsafe_square(ordinary_,maximum_,safe)) {
            extended_.emplace(ExtendedPower(ordinary_).square());
            return;
        }
        Matrix next=ordinary_*ordinary_;
        // As for the infinite-horizon solver, a rounded zero is not proof
        // that the represented binary transition power had no tail.
        if (!next.allFinite() || next.cwiseAbs().maxCoeff()==0.0) {
            extended_.emplace(ExtendedPower(ordinary_).square());
            return;
        }
        ordinary_.swap(next);
        refresh_bounds();
    }

  private:
    void refresh_bounds() {
        maximum_=ordinary_.cwiseAbs().maxCoeff();
        minimum_=minimum_magnitude(ordinary_);
    }
    Matrix ordinary_;
    std::optional<SignedPermutation> permutation_;
    std::optional<ExtendedPower> extended_;
    double minimum_=0.0;
    double maximum_=0.0;
};

// Shared QR kernel retains the ordinary Householder path and uses column
// equilibration / exponent-aware rotations only when binary range requires it.
Matrix compact_root(Matrix root) {
    require_finite(root);
    const Eigen::Index n = root.rows();
    if (root.cols() == 0 || root.isZero(0.0))
        return Matrix(n, 0);
    if (root.cols() <= n)
        return root;
    Matrix rows = root.transpose();
    return qr_root(rows);
}

Matrix merge_roots(const Matrix& first,const Matrix& second) {
    if (second.cols()==0 || second.isZero(0.0))
        return first;
    if (first.cols()==0)
        return second;
    if (first.cols()>std::numeric_limits<Eigen::Index>::max()-second.cols())
        throw std::overflow_error("Finite-horizon Gramian factor width is out of range");
    Matrix joined(first.rows(),first.cols()+second.cols());
    joined.leftCols(first.cols())=first;
    joined.rightCols(second.cols())=second;
    return compact_root(std::move(joined));
}

// Combine the first p contributions and a block of q contributions translated
// by A^p (or its transpose). Both inputs are already thin roots.
Matrix append_block(const Matrix& first,const Matrix& second,const FinitePower& power,bool transpose) {
    if (second.cols()==0)
        return first;
    return merge_roots(first,power.propagate(second,transpose));
}

Matrix repeat_root(const Matrix& root,std::uint64_t count) {
    Matrix repeated=std::sqrt(static_cast<double>(count))*root;
    require_finite(repeated);
    return repeated;
}

// Disconnected structural components with neither an input nor an output
// contribute exactly zero to both Gramians. Exclude those components from
// power arithmetic (not by a numerical tolerance or a stability test).
Matrix active_transition(const DiscreteStateSpace& model) {
    const Eigen::Index n = model.A.rows();
    std::vector<unsigned char> used(static_cast<std::size_t>(n), 0);
    std::vector<Eigen::Index> queue;
    queue.reserve(static_cast<std::size_t>(n));
    for (Eigen::Index i = 0; i < n; ++i) {
        if ((model.B.cols() && (model.B.row(i).array() != 0.0).any()) ||
            (model.C.rows() && (model.C.col(i).array() != 0.0).any())) {
            used[static_cast<std::size_t>(i)] = 1;
            queue.push_back(i);
        }
    }
    for (std::size_t k = 0; k < queue.size() && queue.size() < used.size(); ++k) {
        const auto j = queue[k];
        for (Eigen::Index i = 0; i < n; ++i) {
            auto& flag = used[static_cast<std::size_t>(i)];
            if (!flag && (model.A(i, j) != 0.0 || model.A(j, i) != 0.0)) {
                flag = 1;
                queue.push_back(i);
            }
        }
    }
    Matrix power = model.A;
    if (queue.size() != used.size()) {
        for (Eigen::Index i = 0; i < n; ++i) {
            if (!used[static_cast<std::size_t>(i)]) {
                power.row(i).setZero();
                power.col(i).setZero();
            }
        }
    }
    return power;
}

} // namespace

FiniteHorizonGramianFactors finite_horizon_gramian_factors(const DiscreteStateSpace& model,
                                                          std::int64_t samples) {
    validate(model);
    if (samples < 0)
        throw std::invalid_argument("Finite-horizon Gramian sample count must be nonnegative");

    const Eigen::Index n = model.A.rows();
    FiniteHorizonGramianFactors result{Matrix(n, 0), Matrix(n, 0)};
    if (samples == 0)
        return result;

    FiniteHorizonGramianFactors block{compact_root(model.B),
                                     compact_root(model.C.transpose())};
    if (block.reachability.cols() == 0 && block.observability.cols() == 0)
        return block;

    auto remaining = static_cast<std::uint64_t>(samples);
    FinitePower power(active_transition(model));
    bool have_prefix = false;
    while (remaining != 0) {
        // An exact zero or a tail below the representable-factor range
        // cannot change the returned square roots at a later horizon.
        if (power.no_representable_tail())
            return block;
        if (power.unit_identity()) {
            // A^p=+/-I is exact here because the original transition was a
            // represented signed permutation. Every subsequent p-sample
            // block has the same Gramian. Sum all remaining whole blocks
            // by sqrt(count) on their roots and merge any earlier prefix
            // once; no repeated numerical QR of rank-deficient copies.
            FiniteHorizonGramianFactors repeated{repeat_root(block.reachability,remaining),
                                                repeat_root(block.observability,remaining)};
            if (have_prefix) {
                repeated.reachability=merge_roots(repeated.reachability,result.reachability);
                repeated.observability=merge_roots(repeated.observability,result.observability);
            }
            return repeated;
        }
        // At this bit, block contains the contributions for p=2^k samples,
        // and power=A^p on the relevant components. Prepend the block to the
        // accumulated shorter horizon so only this one transition is needed.
        if (remaining & 1u) {
            if (!have_prefix) {
                result = block;
                have_prefix = true;
            } else {
                result.reachability =
                    append_block(block.reachability, result.reachability, power, false);
                result.observability =
                    append_block(block.observability, result.observability, power, true);
            }
        }
        remaining >>= 1;
        if (remaining == 0)
            break;

        block.reachability = append_block(block.reachability, block.reachability, power, false);
        block.observability =
            append_block(block.observability, block.observability, power, true);
        // When the horizon is exactly a power of two, the last Gramian block
        // is all that will be used. Do not square a transition no one needs.
        if (remaining != 1 || have_prefix)
            power.square();
    }
    return result;
}

} // namespace control_library
