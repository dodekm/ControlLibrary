#include <control_library/fir.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {
using Index = Eigen::Index;
constexpr Index index_limit = std::numeric_limits<Index>::max();
constexpr int no_exponent = std::numeric_limits<int>::min();

struct Layout {
    Index channels{};
    Index terms{};
    Index history{};
};

Layout layout(const FirStructure& structure) {
    if (structure.inputs.empty() || structure.inputs.size() > static_cast<std::size_t>(index_limit) ||
        !std::isfinite(structure.sample_time) || structure.sample_time <= 0.0)
        throw std::invalid_argument("Invalid FIR input count or sample time");
    Layout size{static_cast<Index>(structure.inputs.size()), 0, 0};
    for (const auto& channel : structure.inputs) {
        if (channel.taps <= 0 || channel.delay < 0 || channel.taps > index_limit - size.terms ||
            channel.taps - 1 > index_limit - channel.delay)
            throw std::invalid_argument("Invalid or unrepresentable FIR tap count or delay");
        size.terms += channel.taps;
        size.history = std::max(size.history, channel.delay + (channel.taps-1));
    }
    return size;
}

std::size_t matrix_entries(Index rows, Index cols, std::size_t budget) {
    if (rows <= 0 || cols <= 0 || rows > index_limit/cols ||
        static_cast<std::size_t>(rows) > std::numeric_limits<std::size_t>::max()/sizeof(double)/static_cast<std::size_t>(cols) ||
        static_cast<std::size_t>(rows) > budget/static_cast<std::size_t>(cols))
        throw std::invalid_argument("FIR matrix exceeds its element budget or representable dimensions");
    return static_cast<std::size_t>(rows)*static_cast<std::size_t>(cols);
}

Layout checked_model(const FirModel& model, double* peak = nullptr) {
    auto size = layout(model.structure);
    if (model.coefficients.rows() <= 0 || model.coefficients.cols() != size.terms)
        throw std::invalid_argument("Invalid FIR coefficient matrix");
    // Prediction needs an absolute bound anyway. Propagate every NaN in the
    // reduction rather than separately scanning the same finite matrix twice.
    if (peak && size.terms > 1) {
        *peak = model.coefficients.cwiseAbs().maxCoeff<Eigen::PropagateNaN>();
        if (!std::isfinite(*peak)) throw std::invalid_argument("Invalid FIR coefficient matrix");
    } else if (!model.coefficients.allFinite()) {
        throw std::invalid_argument("Invalid FIR coefficient matrix");
    }
    return size;
}

void check_inputs(const Layout& size, const Matrix& inputs, double* peak = nullptr) {
    if (inputs.rows() != size.channels || inputs.cols() <= size.history)
        throw std::invalid_argument("Invalid FIR input record or insufficient history");
    if (peak && size.terms > 1) {
        *peak = inputs.cwiseAbs().maxCoeff<Eigen::PropagateNaN>();
        if (!std::isfinite(*peak)) throw std::invalid_argument("Invalid FIR input record or insufficient history");
    } else if (!inputs.allFinite()) {
        throw std::invalid_argument("Invalid FIR input record or insufficient history");
    }
}

// Iterate in the single public coefficient/lag convention.
template <class Emit>
void each_tap(const FirStructure& structure, Emit emit) {
    Index term = 0;
    for (Index j = 0; j < static_cast<Index>(structure.inputs.size()); ++j) {
        const auto& channel = structure.inputs[static_cast<std::size_t>(j)];
        for (Index i = 0; i < channel.taps; ++i)
            emit(term++, j, channel.delay + i);
    }
}

// Isolate the large-record traversal from the established full-record
// Eigen loop, so ineligible small/single/very-wide output shapes retain
// that compact path. Eligible tiles still visit every original term.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
void accumulate_fir_tiles(const FirModel& model,const Matrix& inputs,Index history,
                          Index rows,Index tile,Matrix& predicted){
    for(Index begin=0;begin<rows;){
        const Index count=std::min(tile,rows-begin);
        auto block=predicted.middleCols(begin,count);
        each_tap(model.structure,[&](Index term,Index j,Index lag){
            block.noalias()+=model.coefficients.col(term)*inputs.row(j).segment(history-lag+begin,count);
        });
        begin+=count;
    }
}

int value_exponent(double magnitude) {
    return magnitude == 0.0 ? no_exponent : std::ilogb(magnitude);
}

void scale_power_of_two(Matrix& matrix, int shift) {
    if (shift == 0) return;
    matrix = matrix.unaryExpr([shift](double value){ return std::scalbn(value, shift); });
}

// Compare strict against the exact product of the represented tolerance
// and largest singular value. The ordinary rounded product comparison is
// decisive except at a positive rounded tie. Reuse the signed binary sum
// to decide whether that tied represented singular value is truly above
// the cutoff, without changing true equality or zero-mode handling.
bool positive_cutoff_alias(double cutoff,double tolerance,double maximum) {
    if (!(cutoff>0.0))return false;
    using Sum=detail::QuadraticCostAccumulator;
    Sum margin;
    margin.add(Sum::split(cutoff),Sum::split(1.0),1.0,false);
    margin.add(Sum::split(tolerance),Sum::split(maximum),-1.0,false);
    return margin.finish_scaled().fraction>0.0;
}

Index numerical_rank(const Vector& normalized, double tolerance) {
    const double cut = tolerance * normalized(0);
    Index rank=(normalized.array()>cut).count();
    if(rank<normalized.size()&&normalized(rank)==cut&&
       positive_cutoff_alias(cut,tolerance,normalized(0)))
        while(rank<normalized.size()&&normalized(rank)==cut)++rank;
    return rank;
}

// Keep singular-mode quotients in mantissa/exponent form until the right
// singular vectors have mapped them to physical coefficients. A mode can
// exceed max-double even though every coefficient in the original basis is
// finite (for example a large minimum-norm fit shared by duplicate inputs).
int quotient_mantissa(double& value, double divisor, int shift) {
    if (value == 0.0) return no_exponent;
    int a, b, q;
    const double ma = std::frexp(value, &a);
    const double mb = std::frexp(divisor, &b);
    value = std::frexp(ma/mb, &q);
    return a-b+q+shift;
}

// The ordinary outer-product sum remains unchanged. Its componentwise
// forward-error bound is O(terms^2 * epsilon * maxabs(product)), including
// rounding in individual products and accumulation. An absolute denormal
// floor also covers the sum of products rounded away below normal range.
struct FirPredictionScreen {
    double factor, floor;
    explicit FirPredictionScreen(Index terms) {
        const double count = static_cast<double>(terms) + 1.0;
        factor = (8.0 * std::numeric_limits<double>::epsilon() * count) * count;
        floor = (8.0 * count) * std::numeric_limits<double>::denorm_min();
    }
    double cutoff(double peak) const { return factor * peak + floor; }
};

// Exceptional cells are independent. Screen in their actual physical units
// before doing any exact products; a large unrelated output/input channel
// must not discard a well-resolved prediction. Keep this recovery outside
// the ordinary vectorized accumulation path.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
void repair_fir_predictions(const FirModel& model, const Matrix& inputs, Index history,
                            double input_peak, const FirPredictionScreen& screen,
                            Matrix& predicted) {
    constexpr double normal_min = std::numeric_limits<double>::min();
    // Long zero-input intervals are common in identification records. Where
    // many of the output columns are identically zero, use a conservative
    // activity map: every declared tap of sample k is inside [k-history,k].
    // If that whole window is zero across all channels, there is nothing to
    // recover. A nonzero anywhere in the window only means "inspect normally";
    // cancellation and gaps in the actual lag layout are not approximated.
    std::vector<unsigned char> active;
    if (predicted.cols() >= 64 &&
        (predicted.cwiseAbs().colwise().maxCoeff().array() == 0.0).count() > predicted.cols() / 8) {
        active.resize(static_cast<std::size_t>(predicted.cols()));
        Index most_recent_nonzero = -1;
        for (Index k = 0; k < inputs.cols(); ++k) {
            if ((inputs.col(k).array() != 0.0).any()) most_recent_nonzero = k;
            if (k >= history)
                active[static_cast<std::size_t>(k - history)] = most_recent_nonzero >= k - history;
        }
    }
    for (Index output = 0; output < predicted.rows(); ++output) {
        const double coefficient_peak = model.coefficients.row(output).cwiseAbs().maxCoeff();
        if (coefficient_peak == 0.0) continue;
        const double row_cutoff = screen.cutoff(coefficient_peak * input_peak);
        for (Index column = 0; column < predicted.cols(); ++column) {
            if (!active.empty() && !active[static_cast<std::size_t>(column)]) continue;
            double& value = predicted(output, column);
            if (std::isfinite(value) && std::abs(value) > row_cutoff) continue;
            const Index sample = history + column;
            double peak = 0.0;
            bool active = false, unusual = false;
            each_tap(model.structure, [&](Index term, Index j, Index lag) {
                const double a = model.coefficients(output, term), b = inputs(j, sample - lag);
                if (a == 0.0 || b == 0.0) return;
                active = true;
                const double product = std::abs(a * b);
                peak = std::max(peak, product);
                unusual = unusual || !std::isfinite(product) || product < normal_min;
            });
            if (!active) continue;
            if (!unusual && std::isfinite(value) && std::abs(value) > screen.cutoff(peak)) continue;
            // Sum represented binary64 products before rounding to physical
            // units. Individual products may exceed range or be subnormal.
            using Sum = detail::QuadraticCostAccumulator;
            Sum sum;
            each_tap(model.structure, [&](Index term, Index j, Index lag) {
                const double a = model.coefficients(output, term), b = inputs(j, sample - lag);
                if (a != 0.0 && b != 0.0)
                    sum.add(Sum::split(a), Sum::split(b), 1.0, false);
            });
            value = sum.finish();
        }
    }
}

// Exactly disjoint input support proves X^T X is diagonal without computing
// (or approximating) any cross moment. A globally scaled tall QR can lose a
// weak column norm when its squared entries underflow, even if the physical
// singular value and coefficient are representable. Work only in this
// proven independent extreme case, including a diagonal ridge penalty.
// Leave overlapping supports and smoothness-penalized factorizations unchanged.
bool disjoint_fir_support(const Matrix& design) {
    for (Index i = 0; i < design.rows(); ++i) {
        bool found = false;
        for (Index j = 0; j < design.cols(); ++j) {
            if (design(i,j) == 0.0) continue;
            if (found) return false;
            found = true;
        }
    }
    return true;
}

// Only the new ridge-dominant independent route needs this exact boundary
// certificate. A rounded denominator may discard a nonzero data square that
// lies on the decisive side of a coefficient rounding midpoint. The initial
// scaled quotient is a guess; compare the unrounded original numerator with
// (q + half_gap) times the complete positive denominator.
double certify_dominant_ridge_quotient(const detail::QuadraticCostAccumulator& numerator,
                                       const Eigen::Ref<const Vector>& column,
                                       double ridge, double q) {
    using Sum = detail::QuadraticCostAccumulator;
    const double inf = std::numeric_limits<double>::infinity();
    const double max = std::numeric_limits<double>::max();
    const double end_gap = std::scalbn(1.0, std::numeric_limits<double>::max_exponent -
                                          std::numeric_limits<double>::digits);
    if (!std::isfinite(q)) q = std::copysign(max,q);
    for (int attempt = 0; attempt < 8; ++attempt) {
        const double upper = std::nextafter(q,inf), lower = std::nextafter(q,-inf);
        const double magnitude = std::abs(q);
        int exponent = 0;
        const double mantissa = std::frexp(magnitude,&exponent);
        const bool odd = magnitude < std::numeric_limits<double>::min()
            ? (static_cast<std::uint64_t>(magnitude/std::numeric_limits<double>::denorm_min()) & 1U) != 0
            : (static_cast<std::uint64_t>(std::scalbn(mantissa,std::numeric_limits<double>::digits)) & 1U) != 0;
        const auto compare = [&](double gap) {
            auto difference = numerator;
            const auto one = Sum::split(1.0), penalty = Sum::split(ridge);
            if (q != 0.0) difference.add(penalty,one,-q,false);
            difference.add(penalty,one,-gap,true);
            for (Index i = 0; i < column.size(); ++i) if (column(i) != 0.0) {
                const auto x = Sum::split(column(i));
                if (q != 0.0) difference.add(x,x,-q,false);
                difference.add(x,x,-gap,true);
            }
            return difference.finish_scaled().fraction;
        };
        const double above = compare(std::isfinite(upper) ? upper-q : end_gap);
        if (above > 0.0 || (above == 0.0 && odd)) {
            if (!std::isfinite(upper)) return upper;
            q = upper; continue;
        }
        const double below = compare(std::isfinite(lower) ? lower-q : -end_gap);
        if (below < 0.0 || (below == 0.0 && odd)) {
            if (!std::isfinite(lower)) return lower;
            q = lower; continue;
        }
        return q;
    }
    return std::numeric_limits<double>::quiet_NaN();
}

FirFitResult fit_disjoint_fir(const FirStructure& structure, const Matrix& inputs,
                              const Matrix& outputs, const Matrix& design, Index history,
                              double tolerance, double ridge, bool certify_quotient = false) {
    using Sum = detail::QuadraticCostAccumulator;
    const Index n = design.cols(), rows = design.rows();
    FirFitResult result;
    result.history = history;
    result.model.structure = structure;
    result.model.coefficients = Matrix::Zero(outputs.rows(), n);
    Vector norms(n), penalized_norms(ridge > 0.0 ? n : 0);
    std::vector<Sum::Scaled> squares(static_cast<std::size_t>(n));
    const auto physical_norm = [](Sum::Scaled square) {
        if (square.exponent % 2 != 0) {
            --square.exponent;
            square.fraction *= 2.0;
        }
        return std::scalbn(std::sqrt(square.fraction), square.exponent / 2);
    };
    for (Index j = 0; j < n; ++j) {
        Sum sum;
        for (Index i = 0; i < rows; ++i) {
            const double x = design(i,j);
            if (x != 0.0) {
                const auto f = Sum::split(x);
                sum.add(f,f,1.0,false);
            }
        }
        if (ridge > 0.0) {
            // Disjoint aligned support plus a diagonal ridge penalty still
            // proves exact independence. Accumulate the represented physical
            // squared column norm and the actual objective weight lambda
            // before rounding, rather than losing either in a global QR/SVD.
            auto penalized = sum;
            penalized.add(Sum::split(ridge), Sum::split(1.0), 1.0, false);
            const auto square = penalized.finish_scaled();
            squares[static_cast<std::size_t>(j)] = square;
            penalized_norms(j) = physical_norm(square);
        }
        const auto square = sum.finish_scaled();
        if (ridge == 0.0) squares[static_cast<std::size_t>(j)] = square;
        norms(j) = physical_norm(square);
    }
    if (!norms.allFinite())
        throw std::runtime_error("FIR raw singular values are not representable");
    if (ridge > 0.0 && !penalized_norms.allFinite())
        throw std::runtime_error("FIR penalized singular values are not representable");
    // Strict cutoff, as in numerical_rank(), separately for the data and
    // augmented systems. Only retained penalized directions determine the
    // coefficients; a ridge-resolved zero column is still unidentifiable.
    const double raw_maximum=norms.maxCoeff();
    const double penalized_maximum=ridge>0.0?penalized_norms.maxCoeff():raw_maximum;
    const double cutoff=tolerance*raw_maximum;
    const double penalized_cutoff=tolerance*penalized_maximum;
    // Raw/penalized independent physical modes use the same represented
    // strict cutoff as the sorted SVD. Resolve a tied cutoff once for each
    // system, retaining existing exact quotient and residual calculation.
    std::optional<bool> raw_alias,penalized_alias;
    const auto retained=[&](double value,double cut,double maximum,std::optional<bool>& alias) {
        if(value>cut)return true;
        if(value!=cut||!(cut>0.0))return false;
        if(!alias)alias=positive_cutoff_alias(cut,tolerance,maximum);
        return *alias;
    };
    for (Index j = 0; j < n; ++j) {
        const bool raw_retained=retained(norms(j),cutoff,raw_maximum,raw_alias);
        if(raw_retained)++result.rank;
        const bool penalized_retained=ridge>0.0?
            retained(penalized_norms(j),penalized_cutoff,penalized_maximum,penalized_alias):raw_retained;
        if(!penalized_retained)continue;
        ++result.penalized_rank;
        const auto square = squares[static_cast<std::size_t>(j)];
        for (Index o = 0; o < outputs.rows(); ++o) {
            Sum sum;
            for (Index i = 0; i < rows; ++i) {
                const double x = design(i,j), y = outputs(o,history+i);
                if (x != 0.0 && y != 0.0)
                    sum.add(Sum::split(x),Sum::split(y),1.0,false);
            }
            // The finish operation mutates its accumulator. Preserve the
            // complete numerator only for the new exact midpoint comparison.
            const auto numerator = certify_quotient ? Sum(sum).finish_scaled() : sum.finish_scaled();
            if (numerator.fraction != 0.0) {
                double q = std::scalbn(numerator.fraction / square.fraction,
                                       numerator.exponent - square.exponent);
                if (certify_quotient)
                    q = certify_dominant_ridge_quotient(sum,design.col(j),ridge,q);
                result.model.coefficients(o,j) = q;
            }
        }
    }
    result.singular_values = std::move(norms);
    std::sort(result.singular_values.data(),result.singular_values.data()+n,
              [](double a,double b){return a>b;});
    if (!result.model.coefficients.allFinite())
        throw std::runtime_error("FIR coefficients are not representable");
    result.residual = outputs.rightCols(rows) - predict_fir(result.model,inputs);
    if (!result.residual.allFinite())
        throw std::runtime_error("FIR residuals are not representable");
    if (!result.full_column_rank())
        result.message = "FIR data do not determine all coefficients at the selected cutoff";
    if (result.penalized_rank != n) {
        result.status = NumericalStatus::numerical_failure;
        result.message = "FIR penalized design is rank deficient at the selected cutoff; truncated estimate returned";
    }
    return result;
}

} // namespace

Matrix predict_fir(const FirModel& model, const Matrix& inputs) {
    double input_peak = 0.0, coefficient_peak = 0.0;
    const auto size = checked_model(model, &coefficient_peak);
    check_inputs(size, inputs, &input_peak);
    const Index rows = inputs.cols()-size.history;
    matrix_entries(model.coefficients.rows(), rows, std::numeric_limits<std::size_t>::max());
    Matrix predicted = Matrix::Zero(model.coefficients.rows(), rows);
    // Large records otherwise sweep the entire prediction for every tap.
    // Retain a modest output tile in cache and traverse *all* original
    // taps in the same declared order for each of its output/sample cells.
    // A multiple of 64 sample columns keeps packet alignment at tile
    // boundaries even for odd output counts. No lag, product, or repair
    // decision is changed, and there is no additional matrix allocation.
    constexpr Index tile_entries=32768,alignment_columns=64;
    const Index outputs=model.coefficients.rows();
    const Index tile=size.terms>=8&&outputs>1&&outputs<=tile_entries/alignment_columns?
        (tile_entries/outputs/alignment_columns)*alignment_columns:0;
    if(tile>0&&rows>tile){
        accumulate_fir_tiles(model,inputs,size.history,rows,tile,predicted);
    }else{
        each_tap(model.structure, [&](Index term, Index j, Index lag) {
            predicted.noalias() += model.coefficients.col(term) * inputs.row(j).segment(size.history-lag, rows);
        });
    }
    // A single product is already rounded once; there is no reduction to
    // recover. A completely zero record or coefficient matrix is likewise
    // exact. Otherwise screen the ordinary result before any cell repair.
    if (size.terms > 1) {
        if (input_peak == 0.0 || coefficient_peak == 0.0) return predicted;
        const FirPredictionScreen screen(size.terms);
        // An overflowing global product bound gives an infinite cutoff;
        // the subsequent cell screen uses only the actual tap products.
        const double cutoff = screen.cutoff(coefficient_peak * input_peak);
        if ((predicted.array().isFinite() && (predicted.array().abs() > cutoff)).all())
            return predicted;
        repair_fir_predictions(model, inputs, size.history, input_peak, screen, predicted);
    }
    if (!predicted.allFinite())
        throw std::runtime_error("FIR predictions are not representable");
    return predicted;
}

std::vector<Matrix> fir_markov_parameters(const FirModel& model, std::size_t max_entries) {
    const auto size = checked_model(model);
    const std::size_t per_lag = matrix_entries(model.coefficients.rows(), size.channels, max_entries);
    if (size.history == index_limit || static_cast<std::size_t>(size.history) >= max_entries/per_lag)
        throw std::invalid_argument("FIR Markov response exceeds its element budget");
    const auto lags = static_cast<std::size_t>(size.history)+1;
    if (lags > std::vector<Matrix>().max_size())
        throw std::invalid_argument("FIR Markov response lag count is not representable");
    std::vector<Matrix> response(lags, Matrix::Zero(model.coefficients.rows(), size.channels));
    each_tap(model.structure, [&](Index term, Index j, Index lag) {
        response[static_cast<std::size_t>(lag)].col(j) = model.coefficients.col(term);
    });
    return response;
}

FirFitResult fit_fir(const FirStructure& structure, const Matrix& inputs, const Matrix& outputs,
                     const FirFitOptions& options) {
    const auto size = layout(structure);
    check_inputs(size, inputs);
    if (outputs.rows() <= 0 || outputs.cols() != inputs.cols() || !outputs.allFinite() ||
        !std::isfinite(options.ridge) || options.ridge < 0.0 ||
        !std::isfinite(options.smoothness) || options.smoothness < 0.0 ||
        (options.difference_order != 1 && options.difference_order != 2) ||
        !std::isfinite(options.relative_rank_tolerance) || options.relative_rank_tolerance < 0.0 ||
        options.relative_rank_tolerance >= 1.0 || options.max_design_entries == 0)
        throw std::invalid_argument("Invalid FIR outputs, regularization or rank settings");
    const Index rows = inputs.cols()-size.history;
    const bool tall = rows/size.terms >= 4;
    const Index reduced_rows = tall ? size.terms : rows;
    Index penalty_rows = options.ridge > 0.0 ? size.terms : 0;
    if (options.smoothness > 0.0) {
        for (const auto& channel : structure.inputs) {
            const Index count = std::max<Index>(0, channel.taps-options.difference_order);
            if (count > index_limit-penalty_rows)
                throw std::invalid_argument("FIR penalty row count is not representable");
            penalty_rows += count;
        }
    }
    if (penalty_rows > index_limit-reduced_rows)
        throw std::invalid_argument("FIR penalized design row count is not representable");
    const Index augmented_rows = reduced_rows+penalty_rows;
    matrix_entries(rows, size.terms, options.max_design_entries);
    matrix_entries(rows, outputs.rows(), options.max_design_entries);
    matrix_entries(augmented_rows, size.terms, options.max_design_entries);
    matrix_entries(augmented_rows, outputs.rows(), options.max_design_entries);
    matrix_entries(outputs.rows(), size.terms, options.max_design_entries);

    Matrix design(rows, size.terms);
    const bool examine_disjoint = tall && size.terms > 1 && options.smoothness == 0.0;
    Vector magnitudes(examine_disjoint ? size.terms : 0);
    each_tap(structure, [&](Index term, Index j, Index lag) {
        design.col(term) = inputs.row(j).segment(size.history-lag, rows).transpose();
        if (examine_disjoint) magnitudes(term) = design.col(term).cwiseAbs().maxCoeff();
    });
    const double design_peak = examine_disjoint ? magnitudes.maxCoeff() : design.cwiseAbs().maxCoeff();
    const double ridge = std::sqrt(options.ridge);
    // Even equally sized data columns can disappear from a globally scaled
    // augmented problem when the ridge root dominates all data. The signed
    // original data moment need not disappear: a large response can leave a
    // finite nonzero regularized coefficient (or a truly overflowing one).
    // Only the independent Gram case proves this coordinatewise remedy.
    if (rows >= size.terms && options.smoothness == 0.0 && design_peak > 0.0 &&
        ridge > design_peak && design_peak / ridge < 0x1p-511 &&
        (size.terms == 1 || disjoint_fir_support(design)))
        return fit_disjoint_fir(structure,inputs,outputs,design,size.history,
                                options.relative_rank_tolerance,options.ridge,true);
    if (examine_disjoint && design_peak > 0.0) {
        double smallest = std::numeric_limits<double>::infinity();
        bool zero_column = false;
        for (Index j = 0; j < magnitudes.size(); ++j) {
            if (magnitudes(j) > 0.0) smallest = std::min(smallest,magnitudes(j));
            else zero_column = true;
        }
        // A relative magnitude below 2^-511 has a square in the subnormal
        // range. A tiny ridge can likewise be lost on a zero data column.
        // Test exact support, not approximate zero cross correlation.
        bool extreme = smallest / design_peak < 0x1p-511;
        if (!extreme && zero_column && options.ridge > 0.0) {
            extreme = ridge / std::max(design_peak, ridge) < 0x1p-511;
        }
        if (extreme && disjoint_fir_support(design))
            return fit_disjoint_fir(structure,inputs,outputs,design,size.history,
                                    options.relative_rank_tolerance,options.ridge);
    }
    // Exact all-zero regressors add a constant objective term. Exclude them
    // from RHS scaling/projection so an unrelated large residual cannot drown
    // the informative samples; retain original observations for final residuals.
    Matrix rhs = outputs.rightCols(rows).transpose();
    for (Index i = 0; i < rows; ++i)
        if ((design.row(i).array() == 0.0).all()) rhs.row(i).setZero();
    std::vector<int> rhs_exponents(static_cast<std::size_t>(outputs.rows()));
    for (Index j = 0; j < outputs.rows(); ++j) {
        const int e = value_exponent(rhs.col(j).cwiseAbs().maxCoeff());
        rhs_exponents[static_cast<std::size_t>(j)] = e == no_exponent ? 0 : e;
        if (e != no_exponent && e != 0)
            rhs.col(j) = rhs.col(j).unaryExpr([e](double value){ return std::scalbn(value,-e); });
    }
    const int raw_e = value_exponent(design_peak);
    const int data_e = raw_e == no_exponent ? 0 : raw_e;
    scale_power_of_two(design, -data_e);
    if (tall) {
        // X*P=Q*R. Drop the orthogonal constant-residual rows and undo the
        // column permutation on R before appending penalties in original units.
        Eigen::ColPivHouseholderQR<Matrix> qr(design);
        Matrix upper = qr.matrixR().topRows(size.terms).triangularView<Eigen::Upper>();
        Matrix reduced = upper * qr.colsPermutation().transpose();
        rhs.applyOnTheLeft(qr.householderQ().adjoint());
        Matrix retained_rhs = rhs.topRows(size.terms);
        design.swap(reduced);
        rhs.swap(retained_rhs);
    }
    if (!design.allFinite() || !rhs.allFinite())
        throw std::runtime_error("FIR orthogonal reduction is not representable");

    FirFitResult result;
    result.history = size.history;
    result.model.structure = structure;
    const double smoothness = std::sqrt(options.smoothness);
    int solve_e = data_e;
    if (penalty_rows != 0) {
        const Eigen::JacobiSVD<Matrix> raw_svd(design);
        if (raw_svd.info() != Eigen::Success || !raw_svd.singularValues().allFinite())
            throw std::runtime_error("FIR raw design SVD failed");
        result.singular_values = raw_svd.singularValues();
        result.rank = numerical_rank(result.singular_values,options.relative_rank_tolerance);
        const int reduced_e = value_exponent(design.cwiseAbs().maxCoeff());
        const int smooth_e = penalty_rows > (ridge > 0.0 ? size.terms : 0)
            ? std::ilogb(smoothness) + (options.difference_order == 2 ? 1 : 0) : no_exponent;
        solve_e = std::max({reduced_e == no_exponent ? no_exponent : reduced_e + data_e,
                            value_exponent(ridge), smooth_e});
        Matrix augmented = Matrix::Zero(augmented_rows,size.terms);
        scale_power_of_two(design,data_e-solve_e);
        augmented.topRows(reduced_rows) = design;
        Index row = reduced_rows;
        if (ridge > 0.0) {
            augmented.middleRows(row,size.terms).diagonal().setConstant(std::scalbn(ridge,-solve_e));
            row += size.terms;
        }
        if (smoothness > 0.0) {
            const double weight = std::scalbn(smoothness,-solve_e);
            Index offset = 0;
            for (const auto& channel : structure.inputs) {
                for (Index i = 0; i < channel.taps-options.difference_order; ++i) {
                    augmented(row,offset+i) = weight;
                    if (options.difference_order == 1) augmented(row,offset+i+1) = -weight;
                    else {
                        augmented(row,offset+i+1) = -2.0*weight;
                        augmented(row,offset+i+2) = weight;
                    }
                    ++row;
                }
                offset += channel.taps;
            }
        }
        Matrix augmented_rhs = Matrix::Zero(augmented_rows,outputs.rows());
        augmented_rhs.topRows(reduced_rows) = rhs;
        design.swap(augmented);
        rhs.swap(augmented_rhs);
    }

    const Eigen::JacobiSVD<Matrix> svd(design,Eigen::ComputeThinU | Eigen::ComputeThinV);
    if (svd.info() != Eigen::Success || !svd.singularValues().allFinite())
        throw std::runtime_error("FIR penalized design SVD failed");
    const auto& singular = svd.singularValues();
    result.penalized_rank = numerical_rank(singular,options.relative_rank_tolerance);
    if (penalty_rows == 0) {
        result.singular_values = singular;
        result.rank = result.penalized_rank;
    }
    for (Index i = 0; i < result.singular_values.size(); ++i) {
        result.singular_values(i) = std::scalbn(result.singular_values(i), data_e);
        if (i < result.rank && result.singular_values(i) == 0.0)
            throw std::runtime_error("FIR retained raw singular value underflows binary64");
    }
    if (!result.singular_values.allFinite())
        throw std::runtime_error("FIR raw singular values are not representable");

    Matrix projected = svd.matrixU().transpose()*rhs;
    std::vector<int> mode_exponents(static_cast<std::size_t>(singular.size()));
    std::vector<int> coefficient_exponents(static_cast<std::size_t>(outputs.rows()));
    for (Index j = 0; j < outputs.rows(); ++j) {
        const int shift = rhs_exponents[static_cast<std::size_t>(j)]-solve_e;
        int largest = no_exponent;
        for (Index i = 0; i < result.penalized_rank; ++i) {
            const int e = quotient_mantissa(projected(i,j),singular(i),shift);
            mode_exponents[static_cast<std::size_t>(i)] = e;
            largest = std::max(largest,e);
        }
        coefficient_exponents[static_cast<std::size_t>(j)] = largest == no_exponent ? 0 : largest;
        for (Index i = 0; i < result.penalized_rank; ++i) {
            const int e = mode_exponents[static_cast<std::size_t>(i)];
            if (e != no_exponent) projected(i,j) = std::scalbn(projected(i,j),e-largest);
        }
        projected.col(j).tail(singular.size()-result.penalized_rank).setZero();
    }
    result.model.coefficients.noalias() = (svd.matrixV()*projected).transpose();
    for (Index j = 0; j < outputs.rows(); ++j) {
        const int e = coefficient_exponents[static_cast<std::size_t>(j)];
        if (e != 0) result.model.coefficients.row(j) = result.model.coefficients.row(j).unaryExpr(
            [e](double value){ return std::scalbn(value,e); });
    }
    if (!result.model.coefficients.allFinite())
        throw std::runtime_error("FIR coefficients are not representable");
    result.residual = predict_fir(result.model,inputs);
    result.residual = outputs.rightCols(rows)-result.residual;
    if (!result.residual.allFinite())
        throw std::runtime_error("FIR residuals are not representable");
    if (!result.full_column_rank())
        result.message = "FIR data do not determine all coefficients at the selected cutoff";
    if (result.penalized_rank != size.terms) {
        result.status = NumericalStatus::numerical_failure;
        result.message = "FIR penalized design is rank deficient at the selected cutoff; truncated estimate returned";
    }
    return result;
}

} // namespace control_library
