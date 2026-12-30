#include <control_library/analysis.hpp>

#include "controllability_internal.hpp"
#include "quadratic_cost_accumulator.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/SVD>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {
Matrix obsv(const Matrix& a, const Matrix& c) {
    const Eigen::Index n = a.rows();
    Matrix result(n * c.rows(), n);
    const Eigen::Index height = c.rows();
    if (height == 0)
        return result;
    result.topRows(height) = c;
    for (Eigen::Index k = 1; k < n; ++k) {
        result.middleRows(k * height, height).noalias() =
            result.middleRows((k - 1) * height, height) * a;
    }
    return result;
}
// A finite component represented without prematurely rounding its exponent
// into the binary64 value range. The mantissa is normalized by frexp.
struct BinaryTerm {
    double fraction;
    int exponent;
};

BinaryTerm binary_term(double value, int exponent = 0) {
    int adjustment = 0;
    const double fraction = std::frexp(value, &adjustment);
    return {fraction, exponent + adjustment};
}

BinaryTerm product(BinaryTerm a, BinaryTerm b) {
    return binary_term(a.fraction * b.fraction, a.exponent + b.exponent);
}

void append_term(std::vector<BinaryTerm>& terms, BinaryTerm term) {
    if (term.fraction != 0.0)
        terms.push_back(term);
}

// Combine similarly scaled contributions first and keep a compensated sum.
// Terms (including direct feedthrough) can have exponents beyond the output
// range; only the final response is rounded into that range.
double sum_terms(std::vector<BinaryTerm>& terms) {
    std::sort(terms.begin(), terms.end(), [](BinaryTerm a, BinaryTerm b) {
        return a.exponent > b.exponent;
    });
    double sum = 0.0, residual = 0.0;
    int exponent = 0;
    for (const BinaryTerm term : terms) {
        const double magnitude = std::max(std::abs(sum), std::abs(residual));
        if (magnitude == 0.0) {
            exponent = term.exponent;
        } else {
            int adjustment = 0;
            std::frexp(magnitude, &adjustment);
            const int next_exponent = std::max(exponent + adjustment, term.exponent);
            sum = std::scalbn(sum, exponent - next_exponent);
            residual = std::scalbn(residual, exponent - next_exponent);
            exponent = next_exponent;
        }
        const double value = std::scalbn(term.fraction, term.exponent - exponent);
        const double next = sum + value;
        residual += std::abs(sum) >= std::abs(value) ? (sum - next) + value
                                                      : (value - next) + sum;
        const double combined = next + residual;
        residual = std::abs(next) >= std::abs(residual) ? (next - combined) + residual
                                                       : (residual - combined) + next;
        sum = combined;
    }
    return std::scalbn(sum + residual, exponent);
}

// A real-axis diagonal response uses one reciprocal per independent mode.
// Products of represented gains may cancel beyond binary64's mantissa,
// even if every individual mode and the final output are in range. For
// significant cancellation (or an exceptional final range), recompute
// directly from the original factors rather than adding rounded modal gains.
bool needs_exact_real_sum(double value,const std::vector<BinaryTerm>& terms) {
    if (terms.empty())
        return false;
    if (!std::isnormal(value))
        return true;
    // sum_terms sorts the nonzero terms by descending exponent. Bound their
    // total magnitude by the leading exponent times the number of terms,
    // and screen sums subject to substantial cancellation. Exponents are
    // used to avoid overflowing the screen itself.
    int count_exponent=0;
    for (auto k=terms.size()-1;k>0;k/=2)
        ++count_exponent;
    return binary_term(value).exponent<=terms.front().exponent+count_exponent-5;
}

// The complex reciprocal can have an exceptionally small quadrature:
// its exponent may reach about -3122 even though A and z are binary64.
// A signed modal product can therefore need a much wider low range than
// the common quadratic-cost accumulator. Keep that extension local to the
// exceptional complex-response path, with no change to the shared sum.
class WideModalProductSum {
    using Word=std::uint32_t;
    using Carry=std::uint64_t;
    static constexpr int word_bits=32;
    static constexpr int precision=std::numeric_limits<double>::digits;
    static constexpr int base=-5504;
    static constexpr int limit=3392;
    static constexpr int rounding_cutoff=-2048;
    static constexpr std::size_t count=(limit-base)/word_bits;
    using Words=std::array<Word,count>;

  public:
    void add(BinaryTerm term) {
        if(term.fraction==0.0)return;
        const int offset=term.exponent-precision-base;
        if(offset<0 || static_cast<std::size_t>(offset/word_bits)+3>count)
            throw std::overflow_error("complex modal product accumulation is out of range");
        auto& words=std::signbit(term.fraction)?negative_:positive_;
        const Carry significand=static_cast<Carry>(std::scalbn(std::abs(term.fraction),precision));
        const Word digits[]={static_cast<Word>(significand),static_cast<Word>(significand>>word_bits)};
        auto index=static_cast<std::size_t>(offset/word_bits);
        const int shift=offset%word_bits;
        Carry carry=0;
        for(Word digit:digits) {
            const Carry total=(static_cast<Carry>(digit)<<shift)+words[index]+carry;
            words[index++]=static_cast<Word>(total);
            carry=total>>word_bits;
        }
        while(carry!=0) {
            if(index==count)throw std::overflow_error("complex modal product sum is out of range");
            const Carry total=words[index]+carry;
            words[index++]=static_cast<Word>(total);
            carry=total>>word_bits;
        }
    }

    // Error-free product expansions in normalized mantissa units. Products
    // and FMA residuals are normal or zero here, even when their physical
    // exponents are beyond binary64. The four pieces sum to the exact
    // triple product of the represented input, output and reciprocal.
    void add_product(BinaryTerm a,BinaryTerm b,BinaryTerm c) {
        if(a.fraction==0.0 || b.fraction==0.0 || c.fraction==0.0)return;
        const int exponent=a.exponent+b.exponent+c.exponent;
        const double ab=a.fraction*b.fraction;
        const double remainder=std::fma(a.fraction,b.fraction,-ab);
        const auto append=[&](double value) {
            if(value==0.0)return;
            const double p=value*c.fraction;
            add(binary_term(p,exponent));
            add(binary_term(std::fma(value,c.fraction,-p),exponent));
        };
        append(ab);
        append(remainder);
    }

    double finish() {
        std::size_t used=count;
        while(used!=0 && positive_[used-1]==negative_[used-1])--used;
        if(used==0)return 0.0;
        const bool negative=negative_[used-1]>positive_[used-1];
        auto& magnitude=negative?negative_:positive_;
        const auto& smaller=negative?positive_:negative_;
        Carry borrow=0;
        for(std::size_t i=0;i<used;++i) {
            const Carry left=magnitude[i],right=static_cast<Carry>(smaller[i])+borrow;
            magnitude[i]=static_cast<Word>(left-right);
            borrow=left<right;
        }
        while(used!=0 && magnitude[used-1]==0)--used;
        if(used==0)return 0.0;
        const int highest=base+static_cast<int>(used-1)*word_bits+
                          std::ilogb(static_cast<double>(magnitude[used-1]));
        if(highest>=std::numeric_limits<double>::max_exponent)
            return negative?-std::numeric_limits<double>::infinity():
                             std::numeric_limits<double>::infinity();
        // Reuse the common exact final rounding, including subnormal ties.
        // Every binary64 rounding boundary is a multiple of 2^-1075.
        // The retained words are multiples of 2^-2048; any strictly positive
        // omitted remainder is smaller than that quantum. Replace it with
        // a single sticky bit below the quantum, after subtracting signs
        // exactly. This preserves the relation to every rounding boundary.
        using Sum=detail::QuadraticCostAccumulator;
        Sum rounded;
        const auto one=Sum::split(1.0);
        constexpr auto first=static_cast<std::size_t>((rounding_cutoff-base)/word_bits);
        bool sticky=false;
        for(std::size_t i=0;i<used;++i) {
            if(magnitude[i]==0)continue;
            if(i<first) {
                sticky=true;
            } else {
                auto factor=Sum::split(static_cast<double>(magnitude[i]));
                factor.exponent+=base+static_cast<int>(i)*word_bits;
                rounded.add(factor,one,1.0,false);
            }
        }
        if(sticky) {
            auto bit=one;
            bit.exponent+=rounding_cutoff-1;
            rounded.add(bit,one,1.0,false);
        }
        const double result=rounded.finish();
        return negative?-result:result;
    }

  private:
    // The full triple-product bit span is bounded by approximately
    // [-5427,3123]; the upper headroom also covers summing all state terms.
    static_assert(precision==53 && std::numeric_limits<double>::radix==2,
                  "complex modal products require binary64");
    Words positive_{},negative_{};
};

bool needs_exact_complex_sum(double value,const std::vector<BinaryTerm>& terms) {
    if(terms.empty())return false;
    if(!std::isnormal(value))return true;
    int count_exponent=0;
    for(auto k=terms.size()-1;k>0;k/=2)++count_exponent;
    // Screen for significant cancellation of the rounded modal products;
    // this is a dispatch criterion, not a rank or output tolerance.
    return binary_term(value).exponent<=terms.front().exponent+count_exponent-16;
}

class DiagonalResponseWorkspace {
  public:
    DiagonalResponseWorkspace(const Matrix& a, const Matrix& b, const Matrix& c, const Matrix& d)
        : a_(a), b_(b), c_(c), d_(d), inverse_real_(a.rows()), inverse_imag_(a.rows()) {
        real_terms_.reserve(static_cast<std::size_t>(a.rows() + 1));
        imag_terms_.reserve(static_cast<std::size_t>(a.rows()));
    }

    ComplexMatrix evaluate(Complex z) {
        const Eigen::Index n = a_.rows();
        const bool real_axis=z.imag()==0.0;
        // Scalar denominators are independent. An unrelated fast or slow
        // pole must not set the singularity threshold for another mode.
        for (Eigen::Index k = 0; k < n; ++k) {
            const double re = z.real() - a_(k, k), im = z.imag();
            const double largest = std::max(std::abs(re), std::abs(im));
            if (largest == 0.0)
                throw std::runtime_error("frequency response is singular at requested frequency");
            int exponent = 0;
            std::frexp(largest, &exponent);
            const double r = std::scalbn(re, -exponent), v = std::scalbn(im, -exponent);
            if (real_axis) {
                // Direct reciprocal avoids squaring a real scalar and keeps
                // its binary exponent separate, even for a subnormal pole.
                inverse_real_[k]=binary_term(1.0/r,-exponent);
                inverse_imag_[k]={0.0,0};
            } else {
                const double squared = r * r + v * v;
                // Keep each numerator part in its own units. Dividing the
                // complex denominator globally could erase a small quadrature
                // component which is significant once physical gains are restored.
                const BinaryTerm nr = binary_term(re), ni = binary_term(-im);
                inverse_real_[k] = binary_term(nr.fraction / squared, nr.exponent - 2 * exponent);
                inverse_imag_[k] = binary_term(ni.fraction / squared, ni.exponent - 2 * exponent);
            }
        }
        ComplexMatrix result(d_.rows(), d_.cols());
        for (Eigen::Index j = 0; j < b_.cols(); ++j) {
            for (Eigen::Index i = 0; i < c_.rows(); ++i) {
                real_terms_.clear();
                imag_terms_.clear();
                append_term(real_terms_, binary_term(d_(i, j)));
                for (Eigen::Index k = 0; k < n; ++k) {
                    if (b_(k, j) == 0.0 || c_(i, k) == 0.0)
                        continue;
                    const BinaryTerm gain = product(binary_term(b_(k, j)), binary_term(c_(i, k)));
                    append_term(real_terms_, product(gain, inverse_real_[k]));
                    if (!real_axis)
                        append_term(imag_terms_, product(gain, inverse_imag_[k]));
                }
                double real=sum_terms(real_terms_);
                if(real_axis) {
                    if(needs_exact_real_sum(real,real_terms_))
                        real=exact_real_sum(i,j);
                    result(i,j)=Complex(real,0.0);
                } else {
                    double imag=sum_terms(imag_terms_);
                    if(needs_exact_complex_sum(real,real_terms_))
                        real=exact_complex_sum(i,j,false);
                    if(needs_exact_complex_sum(imag,imag_terms_))
                        imag=exact_complex_sum(i,j,true);
                    result(i,j)=Complex(real,imag);
                }
            }
        }
        if (!result.allFinite())
            throw std::overflow_error("frequency response is non-finite");
        return result;
    }

  private:
    double exact_real_sum(Eigen::Index i,Eigen::Index j) const {
        using Sum=detail::QuadraticCostAccumulator;
        Sum sum;
        if (d_(i,j)!=0.0)
            sum.add(Sum::split(d_(i,j)),Sum::split(1.0),1.0,false);
        for (Eigen::Index k=0;k<a_.rows();++k) {
            if (b_(k,j)==0.0 || c_(i,k)==0.0)
                continue;
            const BinaryTerm inverse=inverse_real_[k];
            auto input=Sum::split(b_(k,j));
            // A real reciprocal of a finite nonzero binary64 denominator
            // has frexp exponent in [-1023,1075]. The input and output factors
            // plus its normalized fraction fit the accumulator's three-
            // factor exponent range, including the extra reciprocal bits.
            // No intermediate rounded B*C (or physical reciprocal) is formed.
            input.exponent+=inverse.exponent;
            sum.add(input,Sum::split(c_(i,k)),inverse.fraction,false);
        }
        return sum.finish();
    }
    double exact_complex_sum(Eigen::Index i,Eigen::Index j,bool imaginary) const {
        WideModalProductSum sum;
        if(!imaginary)sum.add(binary_term(d_(i,j)));
        const auto& inverses=imaginary?inverse_imag_:inverse_real_;
        for(Eigen::Index k=0;k<a_.rows();++k) {
            if(b_(k,j)==0.0 || c_(i,k)==0.0)continue;
            sum.add_product(binary_term(b_(k,j)),binary_term(c_(i,k)),inverses[k]);
        }
        return sum.finish();
    }
    const Matrix& a_;
    const Matrix& b_;
    const Matrix& c_;
    const Matrix& d_;
    std::vector<BinaryTerm> inverse_real_, inverse_imag_, real_terms_, imag_terms_;
};

enum class StateTriangle { none, upper, lower };

StateTriangle exact_triangle(const Matrix& a) {
    bool upper = true, lower = true;
    for (Eigen::Index j = 0; j < a.cols(); ++j) {
        if (lower && (a.col(j).head(j).array() != 0.0).any()) lower = false;
        if (upper && (a.col(j).tail(a.rows() - j - 1).array() != 0.0).any()) upper = false;
        if (!upper && !lower) return StateTriangle::none;
    }
    return upper ? StateTriangle::upper : StateTriangle::lower;
}

using ExactResponseSum = detail::QuadraticCostAccumulator;

void add_exact_response_product(ExactResponseSum& sum, double a, double b, double sign = 1.0) {
    if (a != 0.0 && b != 0.0)
        sum.add(ExactResponseSum::split(a), ExactResponseSum::split(b), sign, false);
}

void add_residual_product(ExactResponseSum& residual, ExactResponseSum& scale,
                          double a, double b, double sign = 1.0) {
    add_exact_response_product(residual, a, b, sign);
    add_exact_response_product(scale, std::abs(a), std::abs(b));
}

bool small_exact_residual(ExactResponseSum::Scaled residual, ExactResponseSum::Scaled scale,
                          double tolerance) {
    if (residual.fraction == 0.0) return true;
    if (!(scale.fraction > 0.0)) return false;
    const double ratio = std::scalbn(std::abs(residual.fraction) / scale.fraction,
                                     residual.exponent - scale.exponent);
    return ratio <= tolerance;
}

// A weak equation can be lost in a global residual norm dominated by a
// fast mode. Verify the computed triangular solution component by component,
// including both quadratures, with exact binary products and a scaled
// absolute-product sum. This is a backward-error guard, not a forward-error
// guarantee for arbitrarily ill-conditioned models.
bool triangular_backward_residual(const ComplexMatrix& shifted, const ComplexMatrix& solution,
                                  const ComplexMatrix& rhs) {
    const double tolerance = 64.0 * std::numeric_limits<double>::epsilon() *
                             static_cast<double>(shifted.rows());
    for (Eigen::Index j = 0; j < rhs.cols(); ++j) {
        for (Eigen::Index i = 0; i < rhs.rows(); ++i) {
            ExactResponseSum real, imag, real_scale, imag_scale;
            const Complex target = rhs(i, j);
            add_residual_product(real, real_scale, target.real(), 1.0, -1.0);
            add_residual_product(imag, imag_scale, target.imag(), 1.0, -1.0);
            for (Eigen::Index k = 0; k < shifted.cols(); ++k) {
                const Complex a = shifted(i, k), x = solution(k, j);
                add_residual_product(real, real_scale, a.real(), x.real());
                add_residual_product(real, real_scale, a.imag(), x.imag(), -1.0);
                add_residual_product(imag, imag_scale, a.real(), x.imag());
                add_residual_product(imag, imag_scale, a.imag(), x.real());
            }
            if (!small_exact_residual(real.finish_scaled(), real_scale.finish_scaled(), tolerance) ||
                !small_exact_residual(imag.finish_scaled(), imag_scale.finish_scaled(), tolerance))
                return false;
        }
    }
    return true;
}

// After the rare triangular fallback, accumulate the output in original
// units without introducing an additional unrepresentable intermediate
// product or erasing an exactly representable sum of computed state terms.
ComplexMatrix accumulated_response(const ComplexMatrix& output, const ComplexMatrix& solution,
                                   const ComplexMatrix& direct) {
    ComplexMatrix result(direct.rows(), direct.cols());
    for (Eigen::Index j = 0; j < direct.cols(); ++j) {
        for (Eigen::Index i = 0; i < direct.rows(); ++i) {
            ExactResponseSum real, imag;
            const Complex feedthrough = direct(i, j);
            add_exact_response_product(real, feedthrough.real(), 1.0);
            add_exact_response_product(imag, feedthrough.imag(), 1.0);
            for (Eigen::Index k = 0; k < output.cols(); ++k) {
                const Complex c = output(i, k), x = solution(k, j);
                add_exact_response_product(real, c.real(), x.real());
                add_exact_response_product(real, c.imag(), x.imag(), -1.0);
                add_exact_response_product(imag, c.real(), x.imag());
                add_exact_response_product(imag, c.imag(), x.real());
            }
            result(i, j) = Complex(real.finish(), imag.finish());
        }
    }
    return result;
}

class ResponseWorkspace {
  public:
    ResponseWorkspace(const Matrix& a, const Matrix& b, const Matrix& c, const Matrix& d)
        : state_matrix_(a.cast<Complex>()), input_matrix_(b.cast<Complex>()),
          output_matrix_(c.cast<Complex>()), direct_matrix_(d.cast<Complex>()),
          shifted_state_(a.rows(), a.cols()), triangle_(exact_triangle(a)) {}

    ComplexMatrix evaluate(Complex z) {
        shifted_state_ = -state_matrix_;
        shifted_state_.diagonal().array() += z;
        if (triangle_ != StateTriangle::none) {
            for (Eigen::Index i = 0; i < shifted_state_.rows(); ++i)
                if (shifted_state_(i, i) == Complex(0.0, 0.0))
                    throw std::runtime_error("frequency response is singular at requested frequency");
        }
        factorization_.compute(shifted_state_);
        if (!factorization_.isInvertible()) {
            // Triangular structure certifies exact nonsingularity through
            // nonzero diagonal entries, independently of a global pivot
            // threshold. Try substitution only after the general LU rejects
            // this structurally resolvable shift.
            if (triangle_ != StateTriangle::none) return triangular_fallback();
            throw std::runtime_error("frequency response is singular at requested frequency");
        }
        ComplexMatrix result =
            output_matrix_ * factorization_.solve(input_matrix_) + direct_matrix_;
        if (!result.allFinite())
            throw std::overflow_error("frequency response is non-finite");
        return result;
    }

  private:
    ComplexMatrix triangular_fallback() const {
        ComplexMatrix solution = input_matrix_;
        if (triangle_ == StateTriangle::upper)
            shifted_state_.triangularView<Eigen::Upper>().solveInPlace(solution);
        else
            shifted_state_.triangularView<Eigen::Lower>().solveInPlace(solution);
        if (!solution.allFinite())
            throw std::overflow_error("triangular frequency response state solution is non-finite");
        if (!triangular_backward_residual(shifted_state_, solution, input_matrix_))
            throw std::runtime_error("triangular frequency response numerical residual is unresolved");
        ComplexMatrix result = accumulated_response(output_matrix_, solution, direct_matrix_);
        if (!result.allFinite())
            throw std::overflow_error("frequency response is non-finite");
        return result;
    }

    ComplexMatrix state_matrix_;
    ComplexMatrix input_matrix_;
    ComplexMatrix output_matrix_;
    ComplexMatrix direct_matrix_;
    ComplexMatrix shifted_state_;
    Eigen::FullPivLU<ComplexMatrix> factorization_;
    StateTriangle triangle_;
};

class SchurResponseWorkspace {
  public:
    bool prepare(const Matrix& a, const Matrix& b, const Matrix& c, const Matrix& d) {
        const double norm = a.stableNorm();
        if (!std::isfinite(norm) || norm > std::sqrt(std::numeric_limits<double>::max()) ||
            (norm != 0.0 && norm < std::sqrt(std::numeric_limits<double>::min()))) {
            return false;
        }
        sqrt_size_ = std::sqrt(static_cast<double>(a.rows()));
        roundoff_ = 8.0 * std::numeric_limits<double>::epsilon() * static_cast<double>(a.rows());
        reduction_error_ = roundoff_ * norm;
        if (a.isUpperTriangular(0.0)) {
            shifted_ = -a.cast<Complex>();
            input_ = b.cast<Complex>();
            output_ = c.cast<Complex>();
        } else {
            const Eigen::ComplexSchur<Matrix> schur(a);
            if (schur.info() != Eigen::Success || !schur.matrixT().allFinite() ||
                !schur.matrixU().allFinite()) {
                return false;
            }
            const auto& u = schur.matrixU();
            const double defect = (a.cast<Complex>() * u - u * schur.matrixT()).stableNorm();
            const double orthogonality =
                (u.adjoint() * u - ComplexMatrix::Identity(a.rows(), a.rows())).stableNorm();
            if (!(defect <= 8.0 * roundoff_ * norm && orthogonality <= 8.0 * roundoff_)) {
                return false;
            }
            reduction_error_ += defect + norm * orthogonality;
            shifted_ = -schur.matrixT();
            input_ = u.adjoint() * b.cast<Complex>();
            output_ = c.cast<Complex>() * u;
        }
        diagonal_ = shifted_.diagonal();
        off_diagonal_magnitudes_ = shifted_.cwiseAbs();
        bound_.resize(a.rows());
        direct_ = d.cast<Complex>();
        return input_.allFinite() && output_.allFinite();
    }

    std::optional<ComplexMatrix> evaluate(Complex z) {
        const double magnitude = std::abs(z);
        if (magnitude > std::sqrt(std::numeric_limits<double>::max())) {
            return std::nullopt;
        }
        shifted_.diagonal() = diagonal_.array() + z;
        const double uncertainty = reduction_error_ + roundoff_ * sqrt_size_ * magnitude;
        if (!(uncertainty > 0.0)) {
            return std::nullopt;
        }
        const double limit = 1e-6 / (sqrt_size_ * uncertainty);
        bound_.setOnes();
        // Back substitute on the comparison matrix. Each solved component
        // bounds the corresponding inverse row sum.
        for (Eigen::Index j = diagonal_.size(); j-- > 0;) {
            const double diagonal = std::abs(shifted_(j, j));
            if (diagonal == 0.0) {
                return std::nullopt;
            }
            const double column_bound = bound_(j) / diagonal;
            if (!(column_bound < limit)) {
                return std::nullopt;
            }
            bound_.head(j).noalias() += column_bound * off_diagonal_magnitudes_.col(j).head(j);
        }
        solution_ = input_;
        shifted_.triangularView<Eigen::Upper>().solveInPlace(solution_);
        ComplexMatrix result = direct_;
        result.noalias() += output_ * solution_;
        if (!result.allFinite()) {
            return std::nullopt;
        }
        return result;
    }

  private:
    ComplexMatrix shifted_, input_, output_, direct_, solution_;
    ComplexVector diagonal_;
    Matrix off_diagonal_magnitudes_;
    Vector bound_;
    double sqrt_size_{};
    double roundoff_{};
    double reduction_error_{};
};

// Honor the representable API endpoints +/-pi/Ts exactly.  Do not snap their
// neighboring floating-point frequencies, even if w*Ts rounds to pi as well.
Complex discrete_point(double w, double sample_time) {
    const double angle = w * sample_time;
    if (!std::isfinite(angle))
        throw std::overflow_error("discrete frequency angle is non-finite");
    constexpr double pi = 3.14159265358979323846;
    // The cheap guard also avoids overflowing pi/Ts for very small periods.
    const double distance_from_nyquist=std::abs(angle)-pi;
    if (std::abs(distance_from_nyquist) <= 2 * std::numeric_limits<double>::epsilon() * pi &&
        std::abs(w) == pi / sample_time)
        return {-1.0, 0.0};
    // Preserve the established in-band path and the explicit Nyquist
    // endpoints above. Outside it, a large but finite rounded w*Ts may
    // have lost more than a full turn. For this normal product the fused
    // residual gives an exact TwoProduct tail of the represented factors:
    // exact w*Ts = angle + tail. Do not add them in binary64 again.
    if(distance_from_nyquist<=0.)return std::exp(Complex(0.,angle));
    const double tail=std::fma(w,sample_time,-angle);
    if(tail==0.)return std::exp(Complex(0.,angle));
    const Complex principal=std::exp(Complex(0.,angle));
    // Very small tails have sin(tail) rounded to tail and cos(tail) to
    // one. FMA rotation avoids another libm call and retains a tiny
    // correction near a periodic axis. For arbitrary finite tails the
    // math library reduces each argument separately before composition.
    if(std::abs(tail)<=0x1p-27)
        return {std::fma(-principal.imag(),tail,principal.real()),
                std::fma(principal.real(),tail,principal.imag())};
    const Complex correction=std::exp(Complex(0.,tail));
    return {std::fma(principal.real(),correction.real(),-principal.imag()*correction.imag()),
            std::fma(principal.real(),correction.imag(), principal.imag()*correction.real())};
}

ComplexMatrix response(const Matrix& a, const Matrix& b, const Matrix& c, const Matrix& d,
                       Complex z) {
    if (a.isDiagonal(0.0))
        return DiagonalResponseWorkspace(a, b, c, d).evaluate(z);
    return ResponseWorkspace(a, b, c, d).evaluate(z);
}

std::vector<ComplexMatrix> response_batch(const Matrix& a, const Matrix& b, const Matrix& c,
                                          const Matrix& d,
                                          const std::vector<Complex>& points) {
    if (a.isDiagonal(0.0)) {
        DiagonalResponseWorkspace diagonal(a, b, c, d);
        std::vector<ComplexMatrix> result;
        result.reserve(points.size());
        for (const Complex point : points)
            result.push_back(diagonal.evaluate(point));
        return result;
    }
    SchurResponseWorkspace schur;
    const bool use_schur = a.rows() >= 8 && points.size() >= 16 && b.cols() && c.rows() &&
                           schur.prepare(a, b, c, d);
    std::optional<ResponseWorkspace> fallback;
    std::vector<ComplexMatrix> result;
    result.reserve(points.size());
    for (const Complex point : points) {
        if (use_schur) {
            if (auto response = schur.evaluate(point)) {
                result.push_back(std::move(*response));
                continue;
            }
        }
        if (!fallback) {
            fallback.emplace(a, b, c, d);
        }
        result.push_back(fallback->evaluate(point));
    }
    return result;
}
} // namespace
namespace {
bool above_rank_threshold(double singular,double largest,double relative,double threshold) {
    if (singular!=threshold)
        return singular>threshold;
    if (singular==0.0 || relative>=1.0 || relative==0.0)
        return false;
    // The rounded product may tie a represented singular value although
    // the true product is smaller. Resolve only that ambiguous comparison.
    using Sum=detail::QuadraticCostAccumulator;
    Sum difference;
    difference.add(Sum::split(singular),Sum::split(1.0),1.0,false);
    difference.add(Sum::split(relative),Sum::split(largest),-1.0,false);
    return difference.finish_scaled().fraction>0.0;
}

// For a nonzero real 2x2 matrix, let d=|det M| and S=||M||_F^2.
// With q=sigma_min/sigma_max, d/S=q/(1+q^2) is increasing on [0,1].
// Therefore for 0<=r<1 the second singular value is strictly retained iff
// d*(1+r*r)>r*S. Neither a computed tiny SVD value nor rounding the
// absolute threshold can decide this equality in the original coefficients.
using RankSum=detail::QuadraticCostAccumulator;
int exact_determinant_sign(const Matrix& m) {
    RankSum determinant;
    determinant.add(RankSum::split(m(0,0)),RankSum::split(m(1,1)),1.,false);
    determinant.add(RankSum::split(m(0,1)),RankSum::split(m(1,0)),-1.,false);
    const double sign=determinant.finish_scaled().fraction;
    return (sign>0.)-(sign<0.);
}

bool exact_two_by_two_ratio(const Matrix& m,double r) {
    const double a=m(0,0),b=m(0,1),c=m(1,0),d=m(1,1);
    const double p=a*d,q=b*c;
    if(r==0.) {
        // Monotone rounding: unequal rounded products cannot correspond
        // to identical exact products, including subnormal/overflow cases.
        // Equal rounded products need an exact signed determinant.
        return p!=q||exact_determinant_sign(m)!=0;
    }
    const double determinant=std::abs(p-q);
    const double lhs=determinant*(1.+r*r);
    const double rhs=r*(a*a+b*b+c*c+d*d);
    const double margin=lhs-rhs;
    // IEEE roundoff filter for a small fixed number of additions and
    // products with 0<r<1. Use the *sum of product magnitudes*, not the
    // potentially cancelled determinant, and an absolute underflow bound.
    // Nonfinite intermediates, tiny determinants and near ties use replay.
    using Limits=std::numeric_limits<double>;
    const double envelope=64.*Limits::epsilon()*(std::abs(p)+std::abs(q)+lhs+rhs)
                        +64.*Limits::denorm_min();
    if(std::isfinite(margin)&&std::isfinite(envelope)&&std::abs(margin)>envelope)
        return margin>0.;

    const int sign=exact_determinant_sign(m);
    if(sign==0)return false;

    // Expand the represented r^2 exactly as two normalized products. A
    // common binary shift fits the entire signed degree-four comparison
    // into the existing three-factor accumulator, avoiding physical
    // overflow/underflow. Each nonzero term has two matrix factors and
    // one represented weight; the residual exponent lives on factor a.
    struct Term {
        RankSum::Factor a,b;
        double weight;
    };
    std::array<Term,10> terms{};
    std::size_t count=0;
    int first=std::numeric_limits<int>::max(),last=std::numeric_limits<int>::min();
    const auto append=[&](double x,double y,double weight,int shift=0) {
        if(x==0.||y==0.||weight==0.)return;
        auto fx=RankSum::split(x),fy=RankSum::split(y);
        fx.exponent+=shift;
        const int offset=fx.exponent+fy.exponent+RankSum::split(weight).exponent;
        terms[count++]={fx,fy,weight};
        first=std::min(first,offset);last=std::max(last,offset);
    };
    append(a,d,sign);append(b,c,-sign);
    int exponent=0;
    const double f=std::frexp(r,&exponent),hi=f*f,lo=std::fma(f,f,-hi);
    append(a,d,sign*hi,2*exponent);append(b,c,-sign*hi,2*exponent);
    append(a,d,sign*lo,2*exponent);append(b,c,-sign*lo,2*exponent);
    for(double x:{a,b,c,d})append(x,x,-r);

    // Mirror the accumulator's exact supported raw exponent bounds. The
    // 3*p bits per product and four carry bits cover ten signed terms.
    // Guard before calling the raw Factor API; do not address outside its
    // storage even if a future platform changes that range.
    constexpr int pbits=Limits::digits;
    constexpr int low=3*(Limits::min_exponent+1-2*pbits)-1;
    constexpr int high=3*Limits::max_exponent+3*std::numeric_limits<std::size_t>::digits+2;
    constexpr int carry=3*pbits+4;
    constexpr int word_bits=std::numeric_limits<std::uint32_t>::digits;
    constexpr int words=(high-low+word_bits-1)/word_bits;
    // The accumulator visits all six raw product limbs (even leading
    // zeros). Leave those indices and a carry word in allocated storage
    // as well as bounding the true signed sum's occupied high bits.
    constexpr int max_offset=std::min(high-carry-1,
                                      low+(words-7)*word_bits+word_bits-1);
    int shift=std::max(0,low-first);
    if(last+shift>max_offset)shift=max_offset-last;
    if(first+shift<low||last+shift>max_offset)
        throw std::runtime_error("2x2 rank threshold comparison exceeds exact binary range");
    RankSum difference;
    for(std::size_t i=0;i<count;++i) {
        auto term=terms[i];
        term.a.exponent+=shift;
        difference.add(term.a,term.b,term.weight,false);
    }
    return difference.finish_scaled().fraction>0.;
}

RankResult disjoint_support_rank(const Matrix& m,bool columns,double relative);

std::optional<RankResult> structured_rank(const Matrix& m,double largest,double relative) {
    const double threshold=relative*largest;
    std::vector<unsigned char> used_rows(static_cast<std::size_t>(m.rows()),0);
    Eigen::Index rank=0,nonzero_rows=0,nonzero_columns=0;
    bool columns_disjoint=true,rows_disjoint=true;
    const bool two_by_two=m.rows()==2&&m.cols()==2;
    for (Eigen::Index j=0;j<m.cols();++j) {
        bool used_column=false;
        for (Eigen::Index i=0;i<m.rows();++i) {
            const double magnitude=std::abs(m(i,j));
            if (magnitude==0.0)
                continue;
            const auto row=static_cast<std::size_t>(i);
            if (used_column || used_rows[row]) {
                // The existing 2-by-2 exact decision and absolute SVD
                // diagnostic retain their established behavior.
                if(two_by_two)return std::nullopt;
                if(used_column)rows_disjoint=false;
                if(used_rows[row])columns_disjoint=false;
                if(!rows_disjoint&&!columns_disjoint)return std::nullopt;
            }
            if(!used_column)++nonzero_columns;
            if(!used_rows[row])++nonzero_rows;
            used_column=true;
            used_rows[row]=1;
            if (rows_disjoint&&columns_disjoint&&
                above_rank_threshold(magnitude,largest,relative,threshold))
                ++rank;
        }
    }
    // Preserve the original exact monomial comparison and its diagnostic.
    if(rows_disjoint&&columns_disjoint)
        return RankResult{rank,m.rows(),m.cols(),threshold};
    // Disjoint coordinate supports give orthogonal nonzero vectors. Their
    // exact algebraic rank is the number of such vectors, independent of
    // any representable ratio or norm.
    if(relative==0.)return RankResult{columns_disjoint?nonzero_columns:nonzero_rows,
                                      m.rows(),m.cols(),0.};
    return disjoint_support_rank(m,columns_disjoint,relative);
}

// Singular magnitudes of an explicit Kalman matrix can exceed binary64,
// even though a relative rank and its absolute threshold are meaningful.
// Keep normalized mantissas and wide signed integer exponents separately.
struct RankMagnitude {
    double fraction=0.0;
    std::int64_t exponent=0;
};

RankMagnitude rank_magnitude(double value,std::int64_t exponent=0) {
    if (value==0.0)
        return {};
    int adjustment=0;
    const double fraction=std::frexp(value,&adjustment);
    if ((adjustment>0 && exponent>std::numeric_limits<std::int64_t>::max()-adjustment) ||
            (adjustment<0 && exponent<std::numeric_limits<std::int64_t>::min()-adjustment))
        throw std::overflow_error("Kalman rank exponent exceeds numerical range");
    return {fraction,exponent+adjustment};
}

RankMagnitude rank_product(RankMagnitude a,RankMagnitude b) {
    if (a.fraction==0.0 || b.fraction==0.0)
        return {};
    if ((b.exponent>0 && a.exponent>std::numeric_limits<std::int64_t>::max()-b.exponent) ||
            (b.exponent<0 && a.exponent<std::numeric_limits<std::int64_t>::min()-b.exponent))
        throw std::overflow_error("Kalman rank exponent exceeds numerical range");
    return rank_magnitude(a.fraction*b.fraction,a.exponent+b.exponent);
}

bool rank_less(RankMagnitude a,RankMagnitude b) {
    if (a.fraction==0.0 || b.fraction==0.0)
        return a.fraction<b.fraction;
    return a.exponent<b.exponent || (a.exponent==b.exponent && a.fraction<b.fraction);
}

RankMagnitude rank_power(double value,Eigen::Index power) {
    auto result=rank_magnitude(1.0),base=rank_magnitude(value);
    while (power>0) {
        if (power%2!=0)
            result=rank_product(result,base);
        power/=2;
        if (power>0)
            base=rank_product(base,base);
    }
    return result;
}

RankMagnitude modal_power_norm(double pole,Eigen::Index count) {
    const double r=std::abs(pole);
    if (count==1 || r==0.0)
        return rank_magnitude(1.0);
    if (r==1.0)
        return rank_magnitude(std::sqrt(static_cast<double>(count)));
    // For r>1 factor out r^(count-1), leaving the reciprocal geometric
    // series. For r<1 use the geometric series directly. expm1 avoids
    // subtracting nearly equal powers at poles close to |r|=1.
    const double logarithm=std::abs((r>0.5 && r<1.5) ? std::log1p(r-1.0) : std::log(r));
    const double square_log=-2.0*logarithm;
    const double factor=std::sqrt(std::expm1(static_cast<double>(count)*square_log)/
                                  std::expm1(square_log));
    const auto scaled=rank_magnitude(factor);
    return r>1.0 ? rank_product(rank_power(r,count-1),scaled) : scaled;
}

struct ScaledRowNorm {
    double scale=0.0,squares=0.0;
    void add(double magnitude) {
        if (magnitude>scale) {
            const double ratio=scale/magnitude;
            squares=1.0+squares*ratio*ratio;
            scale=magnitude;
        } else {
            const double ratio=magnitude/scale;
            squares+=ratio*ratio;
        }
    }
    RankMagnitude norm() const {
        return rank_product(rank_magnitude(scale),rank_magnitude(std::sqrt(squares)));
    }
};

bool exceeds_rank_magnitude(RankMagnitude singular,RankMagnitude largest,RankMagnitude relative,
                            RankMagnitude threshold) {
    if (rank_less(threshold,singular))
        return true;
    if (singular.fraction==0.0 || rank_less(singular,threshold))
        return false;
    // Same rounded wide magnitude. Align its mantissa with the *unrounded*
    // product of the two threshold mantissas and retain the existing exact
    // strict-comparison semantics. The alignment is at most one binary bit.
    const auto shift=singular.exponent-largest.exponent-relative.exponent;
    const double aligned=std::scalbn(singular.fraction,static_cast<int>(shift));
    return above_rank_threshold(aligned,largest.fraction,relative.fraction,
                                largest.fraction*relative.fraction);
}

double reported_rank_threshold(RankMagnitude largest,RankMagnitude multiplier,RankMagnitude value) {
    if (value.fraction==0.0)
        return 0.0;
    constexpr int high=std::numeric_limits<double>::max_exponent;
    constexpr int low=std::numeric_limits<double>::min_exponent;
    if (value.exponent>high+1)
        return std::numeric_limits<double>::infinity();
    if (value.exponent<low-std::numeric_limits<double>::digits-1)
        return 0.0;
    if (value.exponent>=low && value.exponent<=high)
        return std::scalbn(value.fraction,static_cast<int>(value.exponent));
    // Round the original threshold product exactly once at the physical
    // subnormal/overflow boundary, rather than first rounding its mantissa.
    // The exponent sum was checked by rank_product and is now bounded near
    // binary64's range, irrespective of the individual wide magnitudes.
    using Sum=detail::QuadraticCostAccumulator;
    Sum exact;
    auto factor=Sum::split(largest.fraction);
    factor.exponent+=static_cast<int>(largest.exponent+multiplier.exponent);
    exact.add(factor,Sum::split(multiplier.fraction),1.0,false);
    return exact.finish();
}

// Accumulate positive squared vector energy in binary-scaled units. Power
// of two rescaling is exact except for harmless subnormal tails; the largest
// contribution in the final scale is at least 1/4. No physical norm need
// be representable. One FMA per nonzero plus the rescale bounds the forward
// energy error by a small multiple of vector length times machine epsilon.
struct SupportEnergy {
    int exponent=0;
    double sum=0.;
    void add(double x) {
        if(x==0.)return;
        int e=0;
        double f=std::frexp(x,&e);
        if(sum==0.) { exponent=e;sum=f*f;return; }
        if(e>exponent) {
            sum=std::scalbn(sum,2*(exponent-e));exponent=e;
        } else f=std::scalbn(f,e-exponent);
        sum=std::fma(f,f,sum);
    }
    RankMagnitude energy() const { return rank_magnitude(sum,2*exponent); }
};

double support_value(const Matrix& m,bool columns,Eigen::Index vector,Eigen::Index k) {
    return columns?m(k,vector):m(vector,k);
}

bool exact_support_energy_greater(const Matrix& m,bool columns,Eigen::Index length,
                                  Eigen::Index a,Eigen::Index b,double relative) {
    // Compare sum(a_k^2) > relative^2 * sum(b_k^2) on represented
    // coefficients. Expand the normalized relative^2 by an error-free
    // product. The common shift makes even min-subnormal^4 admissible in
    // the existing three-factor signed accumulator without changing its
    // sign. Binary64 split exponents of matrix factors are >= -1126;
    // each nonzero part of the represented relative^2 (0<r<=1) has no
    // occupied bit below -2148, hence its raw split >= -2200. With shift
    // 1074 the minimum raw offset is -3378 (base -3379); maximum is 2964
    // (three full significands and size_t carry bits fit below limit).
    static_assert(std::numeric_limits<double>::digits==53 &&
                  std::numeric_limits<double>::min_exponent==-1021 &&
                  std::numeric_limits<double>::max_exponent==1024,
                  "Support rank exact alignment requires binary64");
    constexpr int shift=1074;
    int exponent=0;
    const double f=std::frexp(relative,&exponent),hi=f*f,lo=std::fma(f,f,-hi);
    RankSum difference;
    for(Eigen::Index k=0;k<length;++k) {
        const double x=support_value(m,columns,a,k),y=support_value(m,columns,b,k);
        if(x!=0.) {
            const auto original=RankSum::split(x);
            auto shifted=original;shifted.exponent+=shift;
            difference.add(shifted,original,1.,false);
        }
        if(y!=0.) {
            const auto original=RankSum::split(y);
            auto shifted=original;shifted.exponent+=shift+2*exponent;
            difference.add(shifted,original,-hi,false);
            if(lo!=0.)difference.add(shifted,original,-lo,false);
        }
    }
    return difference.finish_scaled().fraction>0.;
}

bool support_energy_greater(const Matrix& m,bool columns,Eigen::Index length,
                            const std::vector<RankMagnitude>& energies,Eigen::Index a,
                            Eigen::Index b,double relative,RankMagnitude relative_square) {
    const auto left=energies[static_cast<std::size_t>(a)];
    const auto right=rank_product(energies[static_cast<std::size_t>(b)],relative_square);
    if(left.fraction==0.)return false;
    if(right.fraction==0.)return true;
    // Each positive scaled accumulation involves at most one FMA and one
    // possibly subnormal binary rescale per term; lost tiny contributions
    // are bounded by length*denorm_min in the final scale. The conservative
    // envelope also covers the two rounded relative/energy products and
    // the aligned subtraction. Only a strictly separated sign is accepted.
    const double bound=32.*std::numeric_limits<double>::epsilon()*(static_cast<double>(length)+2.);
    if(bound<.25) {
        const auto scale=std::max(left.exponent,right.exponent);
        const double x=std::scalbn(left.fraction,static_cast<int>(left.exponent-scale));
        const double y=std::scalbn(right.fraction,static_cast<int>(right.exponent-scale));
        const double difference=x-y;
        if(std::abs(difference)>bound*(x+y))return difference>0.;
    }
    return exact_support_energy_greater(m,columns,length,a,b,relative);
}

RankResult disjoint_support_rank(const Matrix& m,bool columns,double relative) {
    const Eigen::Index count=columns?m.cols():m.rows(),length=columns?m.rows():m.cols();
    std::vector<RankMagnitude> energies(static_cast<std::size_t>(count));
    Eigen::Index largest=0;
    for(Eigen::Index j=0;j<count;++j) {
        SupportEnergy energy;
        for(Eigen::Index k=0;k<length;++k)energy.add(support_value(m,columns,j,k));
        energies[static_cast<std::size_t>(j)]=energy.energy();
        if(j!=0 && support_energy_greater(m,columns,length,energies,j,largest,1.,rank_magnitude(1.)))
            largest=j;
    }
    const auto energy=energies[static_cast<std::size_t>(largest)];
    // Restore only the rounded diagnostic norm and physical multiplier.
    // Rank decisions use squared energies, never this square root.
    const bool odd=energy.exponent%2!=0;
    const auto magnitude=rank_magnitude(std::sqrt(odd?2.*energy.fraction:energy.fraction),
                                        (energy.exponent-static_cast<int>(odd))/2);
    const auto multiplier=rank_magnitude(relative);
    const auto threshold=rank_product(magnitude,multiplier);
    Eigen::Index rank=0;
    if(relative<1.) {
        const auto square=rank_product(multiplier,multiplier);
        for(Eigen::Index j=0;j<count;++j) {
            if(j==largest || support_energy_greater(m,columns,length,energies,j,largest,relative,square))
                ++rank;
        }
    }
    return {rank,m.rows(),m.cols(),reported_rank_threshold(magnitude,multiplier,threshold)};
}

template<class Ports>
std::optional<RankResult> separated_kalman_rank(const Matrix& a,const Eigen::MatrixBase<Ports>& b,
                                               double rel) {
    if (!std::isfinite(rel))
        throw std::invalid_argument("invalid relative_tolerance");
    const Eigen::Index n=a.rows(),p=b.cols();
    if (p!=0 && n>std::numeric_limits<Eigen::Index>::max()/p)
        throw std::overflow_error("Kalman matrix dimensions exceed numerical range");
    const Eigen::Index columns=n*p;
    if (p==0)
        return RankResult{0,n,columns,0.0};
    // Exact structural separation only, never a tolerance for the coupling.
    for (Eigen::Index j=0;j<n;++j)
        if ((a.col(j).head(j).array()!=0.0).any() || (a.col(j).tail(n-j-1).array()!=0.0).any())
            return std::nullopt;
    std::vector<ScaledRowNorm> rows(static_cast<std::size_t>(n));
    for (Eigen::Index j=0;j<p;++j) {
        bool used=false;
        for (Eigen::Index i=0;i<n;++i) {
            const double magnitude=std::abs(b(i,j));
            if (magnitude==0.0)
                continue;
            if (used)
                return std::nullopt; // shared input direction: rows not necessarily orthogonal
            used=true;
            rows[static_cast<std::size_t>(i)].add(magnitude);
        }
    }
    // Each distinct state row has disjoint input support for every A^k B.
    // Its singular magnitude is ||B_i||*sqrt(sum_{k=0}^{n-1}|A_ii|^(2k)).
    // This is the same Kalman matrix singular-value test, not a PBH or
    // tolerance-dependent change in controllability semantics.
    std::vector<RankMagnitude> singular(static_cast<std::size_t>(n));
    RankMagnitude largest;
    for (Eigen::Index i=0;i<n;++i) {
        const auto row=rows[static_cast<std::size_t>(i)].norm();
        if (row.fraction==0.0)
            continue;
        const auto value=rank_product(row,modal_power_norm(a(i,i),n));
        singular[static_cast<std::size_t>(i)]=value;
        if (rank_less(largest,value))
            largest=value;
    }
    const double relative=rel<0.0 ? std::numeric_limits<double>::epsilon()*std::max(n,columns) : rel;
    const auto multiplier=rank_magnitude(relative),threshold=rank_product(largest,multiplier);
    Eigen::Index rank=0;
    if (relative<1.0) {
        for (const auto value : singular)
            if (exceeds_rank_magnitude(value,largest,multiplier,threshold))
                ++rank;
    }
    return RankResult{rank,n,columns,reported_rank_threshold(largest,multiplier,threshold)};
}

} // namespace

RankResult numerical_rank(const Matrix& m, double rel) {
    if (!std::isfinite(rel))
        throw std::invalid_argument("invalid relative_tolerance");
    // A validated model may have no inputs or no outputs. Eigen's JacobiSVD
    // starts with a maximum reduction, which does not admit empty matrices.
    if (m.size() == 0)
        return {0, m.rows(), m.cols(), 0.0};
    const double largest = m.cwiseAbs().maxCoeff<Eigen::PropagateNaN>();
    if (!std::isfinite(largest))
        throw std::invalid_argument("matrix contains non-finite values");
    if (largest == 0.0)
        return {0, m.rows(), m.cols(), 0.0};

    using Limits=std::numeric_limits<double>;
    const double relative=rel<0 ? Limits::epsilon()*std::max(m.rows(),m.cols()) : rel;
    if (const auto exact=structured_rank(m,largest,relative))
        return *exact;
    const bool two_by_two=m.rows()==2&&m.cols()==2;
    if(two_by_two&&relative==0.) {
        // The absolute threshold is exactly zero; no SVD is needed to
        // distinguish a represented rank-one matrix from a nonzero det.
        return {Eigen::Index(1+exact_two_by_two_ratio(m,relative)),2,2,relative};
    }

    // JacobiSVD rescales its singular values back to the input units. Near
    // the range limits that can overflow or round away a rank distinction.
    // Compare in normalized units there; avoid an extra matrix otherwise.
    const bool normalize = largest < Limits::min() / Limits::epsilon() ||
                           largest >= Limits::max() / std::sqrt(static_cast<double>(m.size()));
    const double scale = normalize ? largest : 1.0;
    Eigen::JacobiSVD<Matrix> svd;
    if (normalize)
        svd.compute(m / scale);
    else
        svd.compute(m);
    if (svd.info() != Eigen::Success || !svd.singularValues().allFinite())
        throw std::runtime_error("rank singular value decomposition failed");
    const auto& s = svd.singularValues();
    const double threshold=relative*s[0];
    Eigen::Index rank=0;
    if(two_by_two) {
        if(relative<1.)rank=1+exact_two_by_two_ratio(m,relative);
    } else for (Eigen::Index k=0;k<s.size();++k)
        if (above_rank_threshold(s[k],s[0],relative,threshold))
            ++rank;
    // Retain the same estimated largest-singular-value diagnostic. The
    // exact 2x2 rank decision is a ratio in the original matrix units.
    double original_threshold=threshold;
    if (normalize) {
        // In normalized units relative*s[0] can itself overflow before a
        // tiny original scale restores the finite diagnostic threshold.
        using Sum=detail::QuadraticCostAccumulator;
        Sum exact_threshold;
        exact_threshold.add(Sum::split(relative),Sum::split(s[0]),scale,false);
        original_threshold=exact_threshold.finish();
    }
    return {rank,m.rows(),m.cols(),original_threshold};
}
Matrix controllability_matrix(const ContinuousStateSpace& m) {
    validate(m);
    return detail::build_controllability_matrix(m.A, m.B);
}
Matrix observability_matrix(const ContinuousStateSpace& m) {
    validate(m);
    return obsv(m.A, m.C);
}
RankResult controllability_rank(const ContinuousStateSpace& m, double r) {
    validate(m);
    if (const auto exact=separated_kalman_rank(m.A,m.B,r))
        return *exact;
    return numerical_rank(detail::build_controllability_matrix(m.A,m.B),r);
}
RankResult observability_rank(const ContinuousStateSpace& m, double r) {
    validate(m);
    // For diagonal A, the transposed observability matrix is a Kalman
    // matrix with the same diagonal dynamics and C^T in place of B.
    if (auto exact=separated_kalman_rank(m.A,m.C.transpose(),r)) {
        std::swap(exact->rows,exact->columns);
        return *exact;
    }
    return numerical_rank(obsv(m.A,m.C),r);
}
Matrix controllability_matrix(const DiscreteStateSpace& m) {
    validate(m);
    return detail::build_controllability_matrix(m.A, m.B);
}
Matrix observability_matrix(const DiscreteStateSpace& m) {
    validate(m);
    return obsv(m.A, m.C);
}
RankResult controllability_rank(const DiscreteStateSpace& m, double r) {
    validate(m);
    if (const auto exact=separated_kalman_rank(m.A,m.B,r))
        return *exact;
    return numerical_rank(detail::build_controllability_matrix(m.A,m.B),r);
}
RankResult observability_rank(const DiscreteStateSpace& m, double r) {
    validate(m);
    // For diagonal A, the transposed observability matrix is a Kalman
    // matrix with the same diagonal dynamics and C^T in place of B.
    if (auto exact=separated_kalman_rank(m.A,m.C.transpose(),r)) {
        std::swap(exact->rows,exact->columns);
        return *exact;
    }
    return numerical_rank(obsv(m.A,m.C),r);
}
ComplexMatrix frequency_response(const ContinuousStateSpace& m, double w) {
    validate(m);
    if (!std::isfinite(w))
        throw std::invalid_argument("frequency must be finite");
    return response(m.A, m.B, m.C, m.D, Complex(0.0, w));
}
std::vector<ComplexMatrix> frequency_response(const ContinuousStateSpace& m,
                                              const Vector& frequencies) {
    validate(m);
    if (!frequencies.allFinite())
        throw std::invalid_argument("frequency must be finite");
    if (frequencies.size() == 0)
        return {};
    std::vector<Complex> points;
    points.reserve(static_cast<std::size_t>(frequencies.size()));
    for (Eigen::Index index = 0; index < frequencies.size(); ++index)
        points.emplace_back(0.0, frequencies(index));
    return response_batch(m.A, m.B, m.C, m.D, points);
}
ComplexMatrix frequency_response(const DiscreteStateSpace& m, double w) {
    validate(m);
    if (!std::isfinite(w))
        throw std::invalid_argument("frequency must be finite");
    return response(m.A, m.B, m.C, m.D, discrete_point(w, m.sample_time));
}
std::vector<ComplexMatrix> frequency_response(const DiscreteStateSpace& m,
                                              const Vector& frequencies) {
    validate(m);
    if (!frequencies.allFinite())
        throw std::invalid_argument("frequency must be finite");
    if (frequencies.size() == 0)
        return {};
    std::vector<Complex> points;
    points.reserve(static_cast<std::size_t>(frequencies.size()));
    for (Eigen::Index index = 0; index < frequencies.size(); ++index)
        points.push_back(discrete_point(frequencies(index), m.sample_time));
    return response_batch(m.A, m.B, m.C, m.D, points);
}
} // namespace control_library
