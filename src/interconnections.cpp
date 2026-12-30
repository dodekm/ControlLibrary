#include <control_library/interconnections.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <Eigen/LU>

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace control_library {
namespace {

void validate_pair(const ContinuousStateSpace& first, const ContinuousStateSpace& second) {
    validate(first);
    validate(second);
}

void validate_pair(const DiscreteStateSpace& first, const DiscreteStateSpace& second) {
    validate(first);
    validate(second);
    const double scale = std::max(first.sample_time, second.sample_time);
    const double tolerance = 64.0 * std::numeric_limits<double>::epsilon() * scale;
    if (std::abs(first.sample_time - second.sample_time) > tolerance)
        throw std::invalid_argument("discrete interconnection requires equal sample times");
}

ContinuousStateSpace result_like(const ContinuousStateSpace&) {
    return {};
}

DiscreteStateSpace result_like(const DiscreteStateSpace& first) {
    DiscreteStateSpace result;
    result.sample_time = first.sample_time;
    return result;
}

template <class Derived>
void require_finite(const Eigen::MatrixBase<Derived>& block, const char* message) {
    if (!block.allFinite())
        throw std::invalid_argument(message);
}

using CascadeSum = detail::QuadraticCostAccumulator;

#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
double exact_cascade_dot(const Matrix& left, const Matrix& right,
                         Eigen::Index row, Eigen::Index column) {
    CascadeSum sum;
    for (Eigen::Index k = 0; k < left.cols(); ++k)
        if (left(row,k) != 0.0 && right(k,column) != 0.0)
            sum.add(CascadeSum::split(left(row,k)), CascadeSum::split(right(k,column)),
                    1.0, false);
    return sum.finish();
}

struct CascadeRowSupport {
    std::vector<Eigen::Index> offsets, indices;

    explicit CascadeRowSupport(const Matrix& matrix, Eigen::Index nonzeros) {
        offsets.reserve(static_cast<std::size_t>(matrix.rows() + 1));
        indices.reserve(static_cast<std::size_t>(nonzeros));
        offsets.push_back(0);
        for (Eigen::Index i = 0; i < matrix.rows(); ++i) {
            for (Eigen::Index k = 0; k < matrix.cols(); ++k)
                if (matrix(i,k) != 0.0) indices.push_back(k);
            offsets.push_back(static_cast<Eigen::Index>(indices.size()));
        }
    }

    template<class Function> void visit(Eigen::Index row, Function f) const {
        for (Eigen::Index i = offsets[static_cast<std::size_t>(row)];
             i < offsets[static_cast<std::size_t>(row+1)]; ++i)
            f(indices[static_cast<std::size_t>(i)]);
    }
};

double cascade_peak(const Matrix& matrix) {
    return matrix.size() ? matrix.cwiseAbs().maxCoeff() : 0.0;
}

struct CascadeTwoRows {
    struct Row {
        std::array<Eigen::Index,2> column{};
        unsigned count{};
    };
    std::vector<Row> rows;
};

std::optional<CascadeTwoRows> cascade_two_rows(const Matrix& matrix, bool try_sparse) {
    if (!try_sparse) return std::nullopt;
    CascadeTwoRows result;
    for (Eigen::Index i = 0; i < matrix.rows(); ++i) {
        CascadeTwoRows::Row row;
        for (Eigen::Index j = 0; j < matrix.cols(); ++j) {
            if (matrix(i,j) == 0.0) continue;
            // A dense row exits after the third entry, before allocating the
            // row map for ordinary dense operands.
            if (row.count == row.column.size()) return std::nullopt;
            row.column[row.count++] = j;
        }
        if (result.rows.empty()) result.rows.reserve(static_cast<std::size_t>(matrix.rows()));
        result.rows.push_back(row);
    }
    return result;
}

double cascade_cutoff(double term_peak, Eigen::Index terms) {
    const double count = static_cast<double>(terms);
    return std::sqrt(std::numeric_limits<double>::epsilon()) * count * term_peak +
           8.0 * count * std::numeric_limits<double>::denorm_min();
}

// If both operands have at most two exactly nonzero entries per row, each
// output row has at most four actual multiplication paths. Enumerate these
// paths instead of computing a dense multiplication full of structural zeros.
// Each coefficient has at most two active products, and overlapping suspect
// terms have the same exact recovery as the general path.
void cascade_two_product(Eigen::Ref<Matrix> result, const Matrix& left, const Matrix& right,
                         const CascadeTwoRows& left_two, const CascadeTwoRows& right_two,
                         const char* message) {
    result.setZero();
    for (Eigen::Index i = 0; i < result.rows(); ++i) {
        const auto& row = left_two.rows[static_cast<std::size_t>(i)];
        std::array<Eigen::Index,4> touched;
        std::array<unsigned,4> count{};
        std::array<double,4> peak{};
        std::size_t used = 0;
        for (unsigned a = 0; a < row.count; ++a) {
            const Eigen::Index k = row.column[a];
            const auto& other = right_two.rows[static_cast<std::size_t>(k)];
            for (unsigned b = 0; b < other.count; ++b) {
                const Eigen::Index j = other.column[b];
                std::size_t pos = 0;
                while (pos < used && touched[pos] != j) ++pos;
                if (pos == used) touched[used++] = j;
                const double term = left(i,k) * right(k,j);
                result(i,j) += term;
                ++count[pos];
                peak[pos] = std::max(peak[pos],std::abs(term));
            }
        }
        for (std::size_t pos = 0; pos < used; ++pos) {
            if (count[pos] <= 1) continue;
            double& value = result(i,touched[pos]);
            if (!std::isfinite(value) || std::abs(value) <= cascade_cutoff(peak[pos],count[pos]))
                value = exact_cascade_dot(left,right,i,touched[pos]);
        }
    }
    require_finite(result, message);
}

// Keep the ordinary Eigen matrix product. A computed coefficient may,
// however, be finite and inaccurate after strong cancellation, or nonfinite
// even when opposite products have a representable aggregate. Screen the
// actual result and recover the original signed products only where needed.
void cascade_product(Eigen::Ref<Matrix> result, const Matrix& left, const Matrix& right,
                     double left_peak, double right_peak,
                     const std::optional<CascadeTwoRows>& left_two,
                     const std::optional<CascadeTwoRows>& right_two, const char* message) {
    if (left_two && right_two) {
        cascade_two_product(result,left,right,*left_two,*right_two,message);
        return;
    }
    result.noalias() = left * right;
    if (result.size() == 0) return;
    if (left.cols() <= 1) {
        require_finite(result, message);
        return;
    }
    if (left_peak == 0.0 || right_peak == 0.0) return;
    const double global = cascade_cutoff(left_peak * right_peak, left.cols());
    if ((result.array().isFinite() && (result.array().abs() > global)).all()) return;

    const Eigen::Matrix<Eigen::Index,Eigen::Dynamic,1> row_support =
        (left.array() != 0.0).rowwise().count();
    const Eigen::Matrix<Eigen::Index,Eigen::Dynamic,1> column_support =
        (right.array() != 0.0).colwise().count().transpose();
    if (row_support.maxCoeff() <= 1 || column_support.maxCoeff() <= 1) {
        require_finite(result, message);
        return;
    }
    const Eigen::Index left_nonzeros = row_support.sum(), right_nonzeros = column_support.sum();
    const bool sparse_left = left.cols() >= 16 && left_nonzeros <= left.size()/4;
    const bool sparse_right = left.cols() >= 16 && right_nonzeros <= right.size()/4;
    std::optional<CascadeRowSupport> left_rows, right_rows;
    if (sparse_left) left_rows.emplace(left,left_nonzeros);
    if (sparse_left && sparse_right) right_rows.emplace(right,right_nonzeros);
    Vector row_peak, column_peak;
    if (!right_rows) {
        row_peak = left.cwiseAbs().rowwise().maxCoeff();
        column_peak = right.cwiseAbs().colwise().maxCoeff().transpose();
    }
    const auto recover_cell = [&](Eigen::Index i, Eigen::Index j) {
        double& value = result(i,j);
        if (row_support(i) <= 1 || column_support(j) <= 1 ||
            (std::isfinite(value) && std::abs(value) > global)) return;
        if (!right_rows) {
            const Eigen::Index possible = std::min(row_support(i), column_support(j));
            const double local = cascade_cutoff(row_peak(i) * column_peak(j), possible);
            if (std::isfinite(value) && std::abs(value) > local) return;
        }
        double peak = 0.0;
        Eigen::Index active = 0;
        bool unusual = false;
        const auto inspect = [&](Eigen::Index k) {
            if (left(i,k) == 0.0 || right(k,j) == 0.0) return;
            ++active;
            const double term = std::abs(left(i,k) * right(k,j));
            peak = std::max(peak, term);
            unusual |= !std::isnormal(term);
        };
        if (left_rows) left_rows->visit(i, inspect);
        else for (Eigen::Index k = 0; k < left.cols(); ++k) inspect(k);
        if (active <= 1) return;
        if (!unusual && std::isfinite(value) && std::abs(value) > cascade_cutoff(peak, active))
            return;
        value = exact_cascade_dot(left, right, i, j);
    };
    if (right_rows) {
        // With two sparse operands, enumerate only coefficients whose
        // original support paths meet at least twice. This avoids scanning
        // the whole inner dimension for every disjoint structural zero.
        std::vector<unsigned char> count(static_cast<std::size_t>(result.cols()), 0);
        std::vector<Eigen::Index> touched;
        for (Eigen::Index i = 0; i < result.rows(); ++i) {
            if (row_support(i) <= 1) continue;
            touched.clear();
            left_rows->visit(i, [&](Eigen::Index k) {
                right_rows->visit(k, [&](Eigen::Index j) {
                    auto& active = count[static_cast<std::size_t>(j)];
                    if (active == 0) touched.push_back(j);
                    if (active < 2) ++active;
                });
            });
            for (Eigen::Index j : touched) {
                auto& active = count[static_cast<std::size_t>(j)];
                if (active == 2) recover_cell(i,j);
                active = 0;
            }
        }
    } else {
        for (Eigen::Index j = 0; j < result.cols(); ++j) {
            if (column_support(j) <= 1) continue;
            for (Eigen::Index i = 0; i < result.rows(); ++i) recover_cell(i,j);
        }
    }
    require_finite(result, message);
}

template <class System> System cascade_impl(const System& first, const System& second) {
    validate_pair(first, second);
    if (first.C.rows() != second.B.cols())
        throw std::invalid_argument(
            "cascade requires first output dimension to match second input dimension");
    const Eigen::Index n1 = first.A.rows(), n2 = second.A.rows();
    const bool multiple = first.C.rows() > 1;
    // The same four operands form all four products; scan their magnitude
    // only once, not once for every pair.
    const double bp = multiple ? cascade_peak(second.B) : 0.0;
    const double dp = multiple ? cascade_peak(second.D) : 0.0;
    const double cp = multiple ? cascade_peak(first.C) : 0.0;
    const double fp = multiple ? cascade_peak(first.D) : 0.0;
    const bool structural = first.C.rows() >= 16;
    const auto b_two = cascade_two_rows(second.B,structural);
    const auto d_two = cascade_two_rows(second.D,structural);
    const auto c_two = cascade_two_rows(first.C,structural);
    const auto f_two = cascade_two_rows(first.D,structural);
    System result = result_like(first);
    result.A.resize(n1 + n2, n1 + n2);
    result.A.topLeftCorner(n1, n1) = first.A;
    result.A.topRightCorner(n1, n2).setZero();
    cascade_product(result.A.bottomLeftCorner(n2, n1), second.B, first.C, bp, cp, b_two, c_two,
                    "A contains non-finite values");
    result.A.bottomRightCorner(n2, n2) = second.A;
    result.B.resize(n1 + n2, first.B.cols());
    result.B.topRows(n1) = first.B;
    cascade_product(result.B.bottomRows(n2), second.B, first.D, bp, fp, b_two, f_two,
                    "B contains non-finite values");
    result.C.resize(second.C.rows(), n1 + n2);
    cascade_product(result.C.leftCols(n1), second.D, first.C, dp, cp, d_two, c_two,
                    "C contains non-finite values");
    result.C.rightCols(n2) = second.C;
    result.D.resize(second.D.rows(), first.D.cols());
    cascade_product(result.D, second.D, first.D, dp, fp, d_two, f_two, "D contains non-finite values");
    return result;
}

template <class System> System parallel_impl(const System& first, const System& second) {
    validate_pair(first, second);
    if (first.B.cols() != second.B.cols() || first.C.rows() != second.C.rows())
        throw std::invalid_argument("parallel sum requires matching input and output dimensions");
    const Eigen::Index n1 = first.A.rows(), n2 = second.A.rows();
    System result = result_like(first);
    result.A.resize(n1 + n2, n1 + n2);
    result.A.topLeftCorner(n1, n1) = first.A;
    result.A.topRightCorner(n1, n2).setZero();
    result.A.bottomLeftCorner(n2, n1).setZero();
    result.A.bottomRightCorner(n2, n2) = second.A;
    result.B.resize(n1 + n2, first.B.cols());
    result.B.topRows(n1) = first.B;
    result.B.bottomRows(n2) = second.B;
    result.C.resize(first.C.rows(), n1 + n2);
    result.C.leftCols(n1) = first.C;
    result.C.rightCols(n2) = second.C;
    result.D = first.D + second.D;
    require_finite(result.D, "D contains non-finite values");
    return result;
}

// Measure Y + Dp*(Dc*Y) = Cp one column at a time in the original coordinates.
// The denominator includes absolute terms from both dot products and an
// absolute allowance for underflow propagated through Dp.
std::optional<double> output_residual_in_roundoff(
    const Matrix& Dp, const Matrix& Dc, const Matrix& abs_Dp, const Matrix& abs_Dc,
    const Vector& underflow, double roundoff, Eigen::Ref<const Vector> source,
    Eigen::Ref<const Vector> output) {
    const Vector inner = Dc * output;
    const Vector inner_scale = abs_Dc * output.cwiseAbs();
    if (!inner.allFinite() || !inner_scale.allFinite())
        return std::nullopt;
    const Vector loop_term = Dp * inner;
    const Vector loop_scale = abs_Dp * inner_scale;
    if (!loop_term.allFinite() || !loop_scale.allFinite())
        return std::nullopt;

    double worst = 0.0;
    for (Eigen::Index row = 0; row < source.size(); ++row) {
        const double scale = std::max({std::abs(source(row)), std::abs(output(row)),
                                       loop_scale(row), std::abs(loop_term(row))});
        if (scale == 0.0)
            continue;
        const double rhs = source(row) / scale;
        const double value = output(row) / scale;
        const double term = loop_term(row) / scale;
        const double allowance = roundoff * (std::abs(rhs) + std::abs(value) +
                                              std::max(std::abs(term), loop_scale(row) / scale)) +
                                 underflow(row) / scale;
        if (!(allowance > 0.0) || !std::isfinite(allowance))
            return std::nullopt;
        const double ratio = std::abs((rhs - term) - value) / allowance;
        if (!std::isfinite(ratio))
            return std::nullopt;
        worst = std::max(worst, ratio);
    }
    return worst;
}

void refine_attenuated_output(const Matrix& Dp, const Matrix& Dc, const Matrix& Cp, const Matrix& Bc,
                              Eigen::Ref<Matrix> output, Eigen::Ref<Matrix> state_coupling) {
    const double epsilon = std::numeric_limits<double>::epsilon();
    const double cancellation = std::sqrt(epsilon);
    const double roundoff = 8.0 * epsilon * static_cast<double>(Dp.cols() + Dc.cols() + 6);
    Matrix abs_Dp, abs_Dc;
    Vector underflow, row_scale;
    Eigen::FullPivLU<Matrix> factor;
    for (Eigen::Index col = 0; col < output.cols(); ++col) {
        const auto source = Cp.col(col);
        const auto previous = output.col(col);
        if (!((source.array() != 0.0) &&
              (previous.array().abs() <= cancellation * source.array().abs())).any())
            continue;

        if (underflow.size() == 0) {
            abs_Dp = Dp.cwiseAbs();
            abs_Dc = Dc.cwiseAbs();
            const double tiny = std::numeric_limits<double>::min();
            underflow = (tiny * static_cast<double>(abs_Dc.cols() + 2)) *
                            abs_Dp.rowwise().sum().array() +
                        tiny * static_cast<double>(abs_Dp.cols() + 4);
            if (!underflow.allFinite())
                return;
        }
        const auto old_error = output_residual_in_roundoff(
            Dp, Dc, abs_Dp, abs_Dc, underflow, roundoff, source, previous);
        if (!old_error || *old_error <= 8.0)
            continue;

        if (row_scale.size() == 0) {
            Matrix output_loop = Dp * Dc;
            output_loop.diagonal().array() += 1.0;
            if (!output_loop.allFinite())
                return;
            row_scale = output_loop.cwiseAbs().rowwise().maxCoeff();
            if ((row_scale.array() == 0.0).any())
                return;
            for (Eigen::Index row = 0; row < output_loop.rows(); ++row)
                output_loop.row(row).array() /= row_scale(row);
            factor.compute(output_loop);
            if (!factor.matrixLU().allFinite() || !factor.isInvertible())
                return;
            const double rcond = factor.rcond();
            if (!std::isfinite(rcond) || rcond < cancellation)
                return;
            // Screen for cancellation in the formation of the row-scaled loop.
            const Vector row_mass = abs_Dp * abs_Dc.rowwise().sum();
            const Vector estimated_error = (roundoff * (1.0 + row_mass.array()) /
                                            row_scale.array()).matrix();
            if (!estimated_error.allFinite() || estimated_error.maxCoeff() > cancellation * rcond)
                return;
        }

        const Vector scaled_source = source.cwiseQuotient(row_scale);
        if (!scaled_source.allFinite())
            continue;
        Vector candidate = factor.solve(scaled_source);
        if (!candidate.allFinite())
            continue;
        const auto new_error = output_residual_in_roundoff(
            Dp, Dc, abs_Dp, abs_Dc, underflow, roundoff, source, candidate);
        if (!new_error || *new_error > 1.0)
            continue;
        // Keep the explicit identity term in the residual, even if it
        // rounded away when forming a much larger diagonal of the loop.
        const Vector residual = (source - Dp * (Dc * candidate)) - candidate;
        const Vector scaled_residual = residual.cwiseQuotient(row_scale);
        if (scaled_residual.allFinite()) {
            const Vector corrected = candidate + factor.solve(scaled_residual);
            if (corrected.allFinite()) {
                const auto corrected_error = output_residual_in_roundoff(
                    Dp, Dc, abs_Dp, abs_Dc, underflow, roundoff, source, corrected);
                if (corrected_error && *corrected_error <= 1.0)
                    candidate = corrected;
            }
        }
        const Vector candidate_coupling = Bc * candidate;
        if (candidate_coupling.allFinite()) {
            output.col(col) = candidate;
            state_coupling.col(col) = candidate_coupling;
        }
    }
}

// A mantissa/exponent representation of the SISO algebraic loop and its
// final coefficients. Intermediate solved signals need not be representable
// in the component coordinates as long as the assembled coefficients are.
struct BinaryCoefficient {
    double mantissa;
    int exponent;
};

BinaryCoefficient binary_coefficient(double value, int exponent = 0) {
    int adjustment = 0;
    const double mantissa = std::frexp(value, &adjustment);
    return {mantissa, exponent + adjustment};
}

BinaryCoefficient coefficient_product(BinaryCoefficient denominator,
                                      std::initializer_list<double> factors) {
    double mantissa = 1.0;
    int exponent = 0;
    for (double value : factors) {
        if (value == 0.0)
            return {0.0, 0};
        const auto factor = binary_coefficient(value);
        mantissa *= factor.mantissa;
        exponent += factor.exponent;
    }
    return binary_coefficient(mantissa / denominator.mantissa,
                              exponent - denominator.exponent);
}

double restore_coefficient(BinaryCoefficient coefficient) {
    return std::scalbn(coefficient.mantissa, coefficient.exponent);
}

// Do not overflow a state correction before subtracting it from A.
double subtract_coefficient(double original, BinaryCoefficient correction) {
    if (correction.mantissa == 0.0)
        return original;
    if (original == 0.0)
        return -restore_coefficient(correction);
    const auto left = binary_coefficient(original);
    const int exponent = std::max(left.exponent, correction.exponent);
    return std::scalbn(std::scalbn(left.mantissa, left.exponent - exponent) -
                          std::scalbn(correction.mantissa, correction.exponent - exponent),
                      exponent);
}

// Four factors and an inverse in this envelope cannot overflow or
// underflow even before a channel sum. Preserve the vectorized
// ordinary products without using scaled scalar operations everywhere.
bool ordinary_factor(double value) {
    const double magnitude = std::abs(value);
    return value == 0.0 || (magnitude >= 0x1p-128 && magnitude <= 0x1p128);
}

bool ordinary_block(const Matrix& block) {
    for (Eigen::Index i = 0; i < block.size(); ++i)
        if (!ordinary_factor(block.data()[i]))
            return false;
    return true;
}

template <class System> System scalar_feedback(const System& plant, const System& controller) {
    const double dp = plant.D(0, 0), dc = controller.D(0, 0);
    // Fused evaluation is essential when the separately rounded product is
    // -1 although the exact product of the supplied doubles differs from -1.
    const double fused = std::fma(dp, dc, 1.0);
    if (fused == 0.0)
        throw std::runtime_error("negative feedback direct-feedthrough loop is singular");
    BinaryCoefficient denominator;
    if (std::isfinite(fused)) {
        denominator = binary_coefficient(fused);
    } else {
        // The product exceeds the floating-point range; adding one makes
        // no difference at its scale. Retain the product exponent instead.
        denominator = coefficient_product({1.0, 0}, {dp, dc});
    }
    const auto ratio = [denominator](std::initializer_list<double> factors) {
        return coefficient_product(denominator, factors);
    };
    const auto value = [&ratio](std::initializer_list<double> factors) {
        return restore_coefficient(ratio(factors));
    };

    // u=(r-Cc*xc-dc*Cp*xp)/denominator,
    // y=(Cp*xp-dp*Cc*xc+dp*r)/denominator.
    // Apply each expression directly to each final block, not to an
    // intermediate inverse, state solution, or rounded output coefficient.
    const Eigen::Index np = plant.A.rows(), nc = controller.A.rows();
    System result = result_like(plant);
    result.A.resize(np + nc, np + nc);
    result.B.resize(np + nc, 1);
    result.C.resize(1, np + nc);

    // In the ordinary range, each product or quotient has at most four
    // factors from [2^-128,2^128] (or zero), so all intermediate nonzero
    // magnitudes remain normal. Preserve the vectorized outer products.
    if (ordinary_factor(fused) && ordinary_factor(dp) && ordinary_factor(dc) &&
        ordinary_block(plant.B) && ordinary_block(plant.C) &&
        ordinary_block(controller.B) && ordinary_block(controller.C)) {
        const Matrix controller_output = controller.C / fused;
        result.A.topLeftCorner(np, np) = plant.A;
        result.A.bottomRightCorner(nc, nc) = controller.A;
        result.B.topRows(np) = plant.B / fused;
        result.C.leftCols(np) = plant.C / fused;
        result.C.rightCols(nc) = -dp * controller_output;
        result.D = Matrix::Constant(1, 1, dp / fused);
        result.A.topLeftCorner(np, np).noalias() -=
            (dc * plant.B) * result.C.leftCols(np);
        result.A.topRightCorner(np, nc).noalias() = -plant.B * controller_output;
        result.A.bottomLeftCorner(nc, np).noalias() = controller.B * result.C.leftCols(np);
        result.A.bottomRightCorner(nc, nc).noalias() += controller.B * result.C.rightCols(nc);
        result.B.bottomRows(nc).noalias() = controller.B * result.D;
        validate(result);
        return result;
    }

    result.D = Matrix::Constant(1, 1, value({dp}));
    for (Eigen::Index i = 0; i < np; ++i) {
        const double bp = plant.B(i, 0);
        result.B(i, 0) = value({bp});
        for (Eigen::Index j = 0; j < np; ++j)
            result.A(i, j) = subtract_coefficient(
                plant.A(i, j), ratio({bp, dc, plant.C(0, j)}));
        for (Eigen::Index j = 0; j < nc; ++j)
            result.A(i, np + j) = -value({bp, controller.C(0, j)});
    }
    for (Eigen::Index i = 0; i < nc; ++i) {
        const double bc = controller.B(i, 0);
        result.B(np + i, 0) = value({bc, dp});
        for (Eigen::Index j = 0; j < np; ++j)
            result.A(np + i, j) = value({bc, plant.C(0, j)});
        for (Eigen::Index j = 0; j < nc; ++j)
            result.A(np + i, np + j) = subtract_coefficient(
                controller.A(i, j), ratio({bc, dp, controller.C(0, j)}));
    }
    for (Eigen::Index j = 0; j < np; ++j)
        result.C(0, j) = value({plant.C(0, j)});
    for (Eigen::Index j = 0; j < nc; ++j)
        result.C(0, np + j) = -value({dp, controller.C(0, j)});
    validate(result);
    return result;
}

// Diagonal feedthrough means each instantaneous signal loop is scalar,
// even if the state-space dynamics connect every state and port. The
// conditioning of one channel must not depend on the units of another.
// This ordinary-range path never forms a full inverse or reconstructs
// the small closed plant output by subtracting nearly equal signals.
// Outside the proven product range retain the established general path.
template <class System>
bool independent_feedback(const System& plant, const System& controller, System& result) {
    if (!plant.D.isDiagonal(0.0) || !controller.D.isDiagonal(0.0))
        return false;
    const Eigen::Index m = plant.D.rows();
    const Eigen::Index np = plant.A.rows(), nc = controller.A.rows();
    Vector inverse(m), input_gain(m), output_gain(m);
    for (Eigen::Index j = 0; j < m; ++j) {
        const double dp = plant.D(j, j), dc = controller.D(j, j);
        const double denominator = std::fma(dp, dc, 1.0);
        if (denominator == 0.0)
            throw std::runtime_error("negative feedback direct-feedthrough loop is singular");
        if (!ordinary_factor(dp) || !ordinary_factor(dc) || !ordinary_factor(denominator))
            return false;
        inverse(j) = 1.0 / denominator;
        input_gain(j) = dc / denominator;
        output_gain(j) = dp / denominator;
    }
    if (!ordinary_block(plant.B) || !ordinary_block(plant.C) ||
        !ordinary_block(controller.B) || !ordinary_block(controller.C))
        return false;

    const Matrix input_from_plant = input_gain.asDiagonal() * plant.C;
    const Matrix input_from_controller = inverse.asDiagonal() * controller.C;
    result.C.leftCols(np).noalias() = inverse.asDiagonal() * plant.C;
    result.C.rightCols(nc).noalias() = -(output_gain.asDiagonal() * controller.C);
    result.A.topLeftCorner(np, np).noalias() -= plant.B * input_from_plant;
    result.A.topRightCorner(np, nc).noalias() = -plant.B * input_from_controller;
    result.A.bottomLeftCorner(nc, np).noalias() = controller.B * result.C.leftCols(np);
    result.A.bottomRightCorner(nc, nc).noalias() += controller.B * result.C.rightCols(nc);
    result.B.topRows(np).noalias() = plant.B * inverse.asDiagonal();
    result.B.bottomRows(nc).noalias() = controller.B * output_gain.asDiagonal();
    result.D = output_gain.asDiagonal();
    validate(result);
    return true;
}

template <class System> System feedback_impl(const System& plant, const System& controller) {
    validate_pair(plant, controller);
    const Eigen::Index np = plant.A.rows(), nc = controller.A.rows();
    const Eigen::Index m = plant.B.cols(), p = plant.C.rows();
    if (m != controller.C.rows() || p != controller.B.cols())
        throw std::invalid_argument("negative feedback dimensions are incompatible: controller "
                                    "must map plant outputs to plant inputs");
    if (m == 1 && p == 1)
        return scalar_feedback(plant, controller);

    System result = result_like(plant);
    result.A.resize(np + nc, np + nc);
    result.B.resize(np + nc, m);
    result.C.resize(p, np + nc);
    result.A.topLeftCorner(np, np) = plant.A;
    result.A.bottomRightCorner(nc, nc) = controller.A;
    result.C.leftCols(np) = plant.C;

    const bool plant_feedthrough = m > 0 && p > 0 && !plant.D.isZero(0);
    const bool controller_feedthrough = m > 0 && p > 0 && !controller.D.isZero(0);
    Matrix alternate_feedthrough;
    if (plant_feedthrough && controller_feedthrough) {
        if (m == p && independent_feedback(plant, controller, result))
            return result;
        Matrix loop = controller.D * plant.D;
        loop.diagonal().array() += 1.0;
        if (!loop.allFinite())
            throw std::runtime_error(
                "negative feedback direct-feedthrough loop contains non-finite values");
        Eigen::FullPivLU<Matrix> factor(loop);
        factor.setThreshold(64.0 * std::numeric_limits<double>::epsilon() * static_cast<double>(m));
        if (!factor.isInvertible())
            throw std::runtime_error("negative feedback direct-feedthrough loop is singular or "
                                     "numerically rank deficient");

        Matrix rhs(m, m + np + nc);
        rhs.leftCols(m).setIdentity();
        rhs.middleCols(m, np).noalias() = -controller.D * plant.C;
        rhs.rightCols(nc) = -controller.C;
        const Matrix solved = factor.solve(rhs);
        if (!solved.allFinite())
            throw std::runtime_error(
                "negative feedback algebraic-loop solve produced non-finite values");

        result.A.topLeftCorner(np, np).noalias() += plant.B * solved.middleCols(m, np);
        result.A.topRightCorner(np, nc).noalias() = plant.B * solved.rightCols(nc);
        result.B.topRows(np).noalias() = plant.B * solved.leftCols(m);
        result.C.leftCols(np).noalias() += plant.D * solved.middleCols(m, np);
        result.C.rightCols(nc).noalias() = plant.D * solved.rightCols(nc);
        result.D.noalias() = plant.D * solved.leftCols(m);
        if (m == p && controller.D.isDiagonal(0.0) &&
            (controller.D.diagonal().array() != 0.0).all() &&
            solved.leftCols(m).cwiseAbs().maxCoeff() <
                std::sqrt(std::numeric_limits<double>::epsilon())) {
            // Dc*Dclosed = I - inverse(I + Dc*Dp). The off-diagonal
            // entries then need no cancellation-prone matrix product.
            alternate_feedthrough = -solved.leftCols(m);
            alternate_feedthrough.diagonal().array() += 1.0;
            for (Eigen::Index row = 0; row < m; ++row)
                alternate_feedthrough.row(row).array() /= controller.D(row, row);
        }
    } else {
        // If either block is strictly proper, u=r-Cc*xc-Dc*Cp*xp.
        // Do not construct or factor an m-by-m identity in this common case.
        if (controller_feedthrough) {
            const Matrix input_from_state = controller.D * plant.C;
            result.A.topLeftCorner(np, np).noalias() -= plant.B * input_from_state;
        }
        result.A.topRightCorner(np, nc).noalias() = -plant.B * controller.C;
        result.B.topRows(np) = plant.B;
        if (plant_feedthrough)
            result.C.rightCols(nc).noalias() = -plant.D * controller.C;
        else
            result.C.rightCols(nc).setZero();
        result.D = plant.D;
    }

    // Use the already closed plant output blocks. This avoids repeating its
    // products and avoids overflowing Bc*Dp before a small loop gain is applied.
    result.A.bottomLeftCorner(nc, np).noalias() = controller.B * result.C.leftCols(np);
    if (plant_feedthrough) {
        result.A.bottomRightCorner(nc, nc).noalias() += controller.B * result.C.rightCols(nc);
        result.B.bottomRows(nc).noalias() = controller.B * result.D;
    } else {
        result.B.bottomRows(nc).setZero();
    }
    validate(result);
    if (alternate_feedthrough.size() != 0 && alternate_feedthrough.allFinite()) {
        const Matrix candidate_coupling = controller.B * alternate_feedthrough;
        if (candidate_coupling.allFinite()) {
            result.D.swap(alternate_feedthrough);
            result.B.bottomRows(nc) = candidate_coupling;
        }
    }
    if (plant_feedthrough && controller_feedthrough && (m != 1 || p != 1))
        refine_attenuated_output(plant.D, controller.D, plant.C, controller.B, result.C.leftCols(np),
                                 result.A.bottomLeftCorner(nc, np));
    return result;
}

} // namespace

ContinuousStateSpace cascade(const ContinuousStateSpace& first,
                             const ContinuousStateSpace& second) {
    return cascade_impl(first, second);
}

DiscreteStateSpace cascade(const DiscreteStateSpace& first, const DiscreteStateSpace& second) {
    return cascade_impl(first, second);
}

ContinuousStateSpace parallel_sum(const ContinuousStateSpace& first,
                                  const ContinuousStateSpace& second) {
    return parallel_impl(first, second);
}

DiscreteStateSpace parallel_sum(const DiscreteStateSpace& first, const DiscreteStateSpace& second) {
    return parallel_impl(first, second);
}

ContinuousStateSpace negative_feedback(const ContinuousStateSpace& plant,
                                       const ContinuousStateSpace& controller) {
    return feedback_impl(plant, controller);
}

DiscreteStateSpace negative_feedback(const DiscreteStateSpace& plant,
                                     const DiscreteStateSpace& controller) {
    return feedback_impl(plant, controller);
}

} // namespace control_library
