#include <control_library/robust_state_feedback.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace control_library {
namespace {

constexpr double infinity = std::numeric_limits<double>::infinity();

void require(bool valid, const char* message) {
    if (!valid) {
        throw std::invalid_argument(message);
    }
}

bool shaped(const Matrix& value, Eigen::Index rows, Eigen::Index columns) {
    return value.rows() == rows && value.cols() == columns && value.allFinite();
}

Matrix weight_root(const Matrix& weight, Eigen::Index size, bool definite) {
    require(shaped(weight, size, size) && weight.isApprox(weight.transpose(), 1e-12),
            "LQ cost weight must be finite and symmetric with the model dimensions");
    const Eigen::SelfAdjointEigenSolver<Matrix> factor(weight);
    require(factor.info() == Eigen::Success && (definite ? factor.eigenvalues().minCoeff() > 0.
                                                         : factor.eigenvalues().minCoeff() >= 0.),
            "Invalid LQ cost weight definiteness");
    return factor.eigenvalues().cwiseSqrt().asDiagonal() * factor.eigenvectors().transpose();
}

struct FeedbackVariables {
    Matrix X;
    Matrix Y;
    double bound;
    Vector auxiliary;
};

struct Packing {
    Eigen::Index n, m;
    Eigen::Index auxiliary_size{0};
    Eigen::Index storage_size() const {
        return n * (n + 1) / 2;
    }
    Eigen::Index size() const {
        return storage_size() + m * n + auxiliary_size + 1;
    }

    template <typename Visit> void each_storage_entry(Visit visit) const {
        Eigen::Index k = 0;
        for (Eigen::Index col = 0; col < n; ++col) {
            for (Eigen::Index row = col; row < n; ++row) {
                visit(k++, row, col);
            }
        }
    }

    Vector pack(const FeedbackVariables& variables) const {
        Vector result(size());
        each_storage_entry([&](Eigen::Index k, Eigen::Index row, Eigen::Index col) {
            result(k) = variables.X(row, col);
        });
        result.segment(storage_size(), m * n) = Eigen::Map<const Vector>(variables.Y.data(), m * n);
        result.segment(storage_size() + m * n, auxiliary_size) = variables.auxiliary;
        result(size() - 1) = variables.bound;
        return result;
    }

    FeedbackVariables unpack(const Vector& value) const {
        Matrix X(n, n);
        each_storage_entry([&](Eigen::Index k, Eigen::Index row, Eigen::Index col) {
            X(row, col) = X(col, row) = value(k);
        });
        return {std::move(X), Eigen::Map<const Matrix>(value.data() + storage_size(), m, n),
                value(size() - 1), value.segment(storage_size() + m * n, auxiliary_size)};
    }
};

FeedbackVariables initialize(const FeedbackCertificateSeed& seed, const Packing& packing,
                             double bound) {
    require(shaped(seed.gain, packing.m, packing.n) && shaped(seed.storage, packing.n, packing.n) &&
                seed.storage.isApprox(seed.storage.transpose(), 1e-12) && bound > 0. &&
                std::isfinite(bound),
            "Invalid common state-feedback certificate seed");
    const Eigen::LLT<Matrix> factor(seed.storage);
    require(factor.info() == Eigen::Success, "Seed storage must be positive definite");
    const Matrix X = factor.solve(Matrix::Identity(packing.n, packing.n));
    require(X.allFinite(), "Seed storage solve returned a nonfinite matrix");
    return {0.5 * (X + X.transpose()), -seed.gain * X, bound, Vector::Zero(packing.auxiliary_size)};
}

SemidefiniteBlock make_block(const Packing& packing, Matrix constant) {
    const Eigen::Index order = constant.rows();
    SemidefiniteBlock block{std::move(constant), {}};
    block.coefficients.reserve(packing.size());
    for (Eigen::Index k = 0; k < packing.size(); ++k) {
        block.coefficients.emplace_back(Matrix::Zero(order, order));
    }
    return block;
}

void symmetric_entry(Matrix& matrix, Eigen::Index offset, Eigen::Index row, Eigen::Index col) {
    matrix(offset + row, offset + col) = matrix(offset + col, offset + row) = 1.0;
}

SemidefiniteBlock feedback_block(const Packing& packing, Matrix constant, Eigen::Index stack_row,
                                const Matrix& state_product, const Matrix& input_product) {
    auto block = make_block(packing, std::move(constant));
    const Eigen::Index height = state_product.rows();
    const auto write_column = [&](Matrix& coefficient, Eigen::Index index, const auto& column) {
        coefficient.block(stack_row, index, height, 1) = column;
        coefficient.block(index, stack_row, 1, height) = column.transpose();
    };
    // A symmetric basis for X selects at most two columns of the state product.
    // A column-major basis for Y selects one column of the input product.
    packing.each_storage_entry([&](Eigen::Index k, Eigen::Index row, Eigen::Index col) {
        Matrix& coefficient = block.coefficients[k];
        symmetric_entry(coefficient, 0, row, col);
        symmetric_entry(coefficient, stack_row, row, col);
        write_column(coefficient, col, state_product.col(row));
        if (row != col)
            write_column(coefficient, row, state_product.col(col));
    });
    Eigen::Index k = packing.storage_size();
    for (Eigen::Index col = 0; col < packing.n; ++col) {
        for (Eigen::Index row = 0; row < packing.m; ++row)
            write_column(block.coefficients[k++], col, input_product.col(row));
    }
    return block;
}

SemidefiniteBlock continuous_feedback_block(const Packing& packing, Matrix constant,
                                           Eigen::Index stack_row, const Matrix& A,
                                           const Matrix& B, const Matrix& C, const Matrix& D) {
    auto block = make_block(packing, std::move(constant));
    const auto write_column = [&](Matrix& coefficient, Eigen::Index index, const auto& dynamics,
                                  const auto& performance) {
        coefficient.col(index).head(packing.n) -= dynamics;
        coefficient.row(index).head(packing.n) -= dynamics.transpose();
        coefficient.col(index).segment(stack_row, C.rows()) = performance;
        coefficient.row(index).segment(stack_row, C.rows()) = performance.transpose();
    };
    packing.each_storage_entry([&](Eigen::Index k, Eigen::Index row, Eigen::Index col) {
        auto& coefficient = block.coefficients[k];
        write_column(coefficient, col, A.col(row), C.col(row));
        if (row != col) {
            write_column(coefficient, row, A.col(col), C.col(col));
        }
    });
    Eigen::Index k = packing.storage_size();
    for (Eigen::Index col = 0; col < packing.n; ++col) {
        for (Eigen::Index row = 0; row < packing.m; ++row) {
            write_column(block.coefficients[k++], col, B.col(row), D.col(row));
        }
    }
    return block;
}

SemidefiniteBlock storage_block(const Packing& packing) {
    auto block = make_block(packing, Matrix::Zero(packing.n, packing.n));
    packing.each_storage_entry([&](Eigen::Index k, Eigen::Index row, Eigen::Index col) {
        symmetric_entry(block.coefficients[k], 0, row, col);
    });
    return block;
}

SemidefiniteBlock continuous_bounded_real_block(const Packing& packing, const Matrix& A,
                                               const Matrix& B, const Matrix& disturbance,
                                               const Matrix& C, const Matrix& D,
                                               const Matrix& feedthrough, bool variable_bound) {
    const Eigen::Index n = packing.n, w = disturbance.cols(), z = C.rows();
    Matrix constant = Matrix::Zero(n + w + z, n + w + z);
    constant.diagonal().tail(z).setOnes();
    constant.block(0, n, n, w) = -disturbance;
    constant.block(n, 0, w, n) = -disturbance.transpose();
    constant.block(n + w, n, z, w) = -feedthrough;
    constant.block(n, n + w, w, z) = -feedthrough.transpose();
    if (!variable_bound) {
        constant.diagonal().segment(n, w).setOnes();
    }
    auto block = continuous_feedback_block(packing, std::move(constant), n + w, A, B, -C, -D);
    if (variable_bound) {
        block.coefficients.back().diagonal().segment(n, w).setOnes();
    }
    return block;
}

void append_continuous_h2_blocks(std::vector<SemidefiniteBlock>& blocks, const Packing& packing,
                                 const Matrix& A, const Matrix& B, const Matrix& disturbance,
                                 const Matrix& C, const Matrix& D, Eigen::Index auxiliary_offset,
                                 const Matrix& zero_state, const Matrix& zero_input) {
    const Eigen::Index n = packing.n, w = disturbance.cols(), z = C.rows();
    Matrix dynamics = Matrix::Zero(n + w, n + w);
    dynamics.topRightCorner(n, w) = disturbance;
    dynamics.bottomLeftCorner(w, n) = disturbance.transpose();
    dynamics.diagonal().tail(w).setOnes();
    blocks.push_back(continuous_feedback_block(packing, std::move(dynamics), n, A, B,
                                               zero_state, zero_input));
    auto output = make_block(packing, Matrix::Zero(n + z, n + z));
    const auto write_output = [&](Matrix& coefficient, Eigen::Index column, const auto& entry) {
        coefficient.col(column).tail(z) = entry;
        coefficient.row(column).tail(z) = entry.transpose();
    };
    packing.each_storage_entry([&](Eigen::Index k, Eigen::Index row, Eigen::Index col) {
        auto& coefficient = output.coefficients[k];
        symmetric_entry(coefficient, 0, row, col);
        write_output(coefficient, col, C.col(row));
        if (row != col) {
            write_output(coefficient, row, C.col(col));
        }
    });
    Eigen::Index k = packing.storage_size();
    for (Eigen::Index col = 0; col < n; ++col) {
        for (Eigen::Index row = 0; row < packing.m; ++row) {
            write_output(output.coefficients[k++], col, D.col(row));
        }
    }
    auto epigraph = make_block(packing, Matrix::Zero(1, 1));
    k += auxiliary_offset;
    for (Eigen::Index col = 0; col < z; ++col) {
        for (Eigen::Index row = col; row < z; ++row) {
            symmetric_entry(output.coefficients[k], n, row, col);
            if (row == col) {
                epigraph.coefficients[k](0, 0) = -1.0;
            }
            ++k;
        }
    }
    epigraph.coefficients.back()(0, 0) = 1.0;
    blocks.push_back(std::move(output));
    blocks.push_back(std::move(epigraph));
}

void set_h2_output_seed(FeedbackVariables& initial, Eigen::Index start, const Matrix& loop_output) {
    Matrix seed_output = loop_output * initial.X * loop_output.transpose();
    seed_output = (0.5 * seed_output + 0.5 * seed_output.transpose()).eval();
    seed_output.diagonal().array() += std::max(1.0, seed_output.cwiseAbs().maxCoeff());
    const double seed_trace = seed_output.trace();
    initial.bound = std::max(initial.bound, seed_trace + std::max(1.0, seed_trace));
    for (Eigen::Index col = 0; col < seed_output.cols(); ++col) {
        for (Eigen::Index row = col; row < seed_output.rows(); ++row) {
            initial.auxiliary(start++) = seed_output(row, col);
        }
    }
}

// The physical feedback product can hide an unstable mode when a rounded
// B*K cancels A. The SDP's transformed feasibility cannot certify a
// different, rounded physical realization. Resolve severely cancelled
// entries in the represented original coordinates before issuing a bound.
using FeedbackSum = detail::QuadraticCostAccumulator;
void feedback_add(FeedbackSum& sum, double a, double b = 1.0, double weight = 1.0) {
    if (a != 0.0 && b != 0.0)
        sum.add(FeedbackSum::split(a), FeedbackSum::split(b), weight, false);
}

bool exact_feedback_entry(const Matrix& direct, const Matrix& input, const Matrix& gain,
                          Eigen::Index i, Eigen::Index j, double& value) {
    FeedbackSum sum;
    feedback_add(sum, direct(i,j));
    for (Eigen::Index k = 0; k < input.cols(); ++k)
        feedback_add(sum, input(i,k), gain(k,j), -1.0);
    FeedbackSum residual = sum;
    value = sum.finish();
    if (!std::isfinite(value)) return false;
    feedback_add(residual, -value);
    return residual.finish_scaled().fraction == 0.0;
}

enum class FeedbackCheck { ordinary, corrected, unresolved };
FeedbackCheck checked_feedback(const Matrix& direct, const Matrix& input, const Matrix& gain,
                               Matrix& closed) {
    closed = direct - input * gain;
    if (!input.allFinite() || !gain.allFinite() || !direct.allFinite())
        return FeedbackCheck::unresolved;
    const double b_max = input.cwiseAbs().maxCoeff(), k_max = gain.cwiseAbs().maxCoeff();
    if (b_max == 0.0 || k_max == 0.0) return FeedbackCheck::ordinary;
    constexpr double cancellation = 0x1p-16;
    const double cutoff = (b_max * k_max) * double(input.cols()) * cancellation;
    const bool normal_cutoff = std::isnormal(cutoff);
    if (normal_cutoff && closed.cwiseAbs().minCoeff() > cutoff && closed.allFinite())
        return FeedbackCheck::ordinary;
    bool corrected = false;
    std::vector<Eigen::Index> support;
    support.reserve(static_cast<std::size_t>(input.cols()));
    for (Eigen::Index i = 0; i < closed.rows(); ++i) {
        bool have_support = false;
        for (Eigen::Index j = 0; j < closed.cols(); ++j) {
            const double magnitude = std::abs(closed(i,j));
            if (std::isfinite(magnitude) && normal_cutoff && magnitude > cutoff) continue;
            if (!have_support) {
                support.clear();
                for (Eigen::Index k = 0; k < input.cols(); ++k)
                    if (input(i,k) != 0.0) support.push_back(k);
                have_support = true;
            }
            double local = 0.0;
            bool active = false;
            for (Eigen::Index k : support) if (gain(k,j) != 0.0) {
                active = true;
                local += std::abs(input(i,k)) * std::abs(gain(k,j));
            }
            const bool risky = !std::isfinite(magnitude) ||
                (active && (!std::isfinite(local) || magnitude <= local * cancellation ||
                            (local < std::numeric_limits<double>::min() &&
                             magnitude < std::numeric_limits<double>::min())));
            if (!risky) continue;
            double exact = 0.0;
            if (!exact_feedback_entry(direct,input,gain,i,j,exact))
                return FeedbackCheck::unresolved;
            corrected |= exact != closed(i,j);
            closed(i,j) = exact;
        }
    }
    if (!corrected) return FeedbackCheck::ordinary;
    // A changed physical feedback matrix must be representable in its
    // entirety; do not combine corrected entries with unknown exact tails.
    for (Eigen::Index j = 0; j < closed.cols(); ++j)
        for (Eigen::Index i = 0; i < closed.rows(); ++i)
            if (!exact_feedback_entry(direct,input,gain,i,j,closed(i,j)))
                return FeedbackCheck::unresolved;
    return FeedbackCheck::corrected;
}

bool exact_inverse(const Matrix& storage, const Matrix& inverse) {
    if (storage != storage.transpose() || inverse != inverse.transpose()) return false;
    for (Eigen::Index j = 0; j < storage.cols(); ++j)
        for (Eigen::Index i = 0; i < storage.rows(); ++i) {
            FeedbackSum residual;
            for (Eigen::Index k = 0; k < storage.cols(); ++k)
                feedback_add(residual,storage(i,k),inverse(k,j));
            if (i == j) feedback_add(residual,-1.0);
            if (residual.finish_scaled().fraction != 0.0) return false;
        }
    return true;
}

// The analytically corrected path evaluates the symmetric physical rate
// and noise/output Gram entries with one rounding after signed summation.
// For H2 (gramian=true), dynamics is square and the rate is Acl*X;
// otherwise the rate has P*[Acl, Bw] in its state rows.
bool exact_continuous_dissipation(const Matrix& dynamics, const Matrix& storage,
                                  const Matrix& output, bool gramian,
                                  Matrix& rate, Matrix& cost) {
    const Eigen::Index n = storage.rows(), d = dynamics.cols();
    if (storage != storage.transpose() || !storage.allFinite() ||
        !dynamics.allFinite() || !output.allFinite()) return false;
    rate.resize(d,d); cost.resize(d,d);
    for (Eigen::Index j = 0; j < d; ++j)
        for (Eigen::Index i = 0; i <= j; ++i) {
            FeedbackSum r, c;
            if (gramian) {
                for (Eigen::Index k = 0; k < n; ++k) {
                    feedback_add(r,dynamics(i,k),storage(k,j));
                    feedback_add(r,dynamics(j,k),storage(k,i));
                }
                for (Eigen::Index k = 0; k < output.cols(); ++k)
                    feedback_add(c,output(i,k),output(j,k));
            } else {
                for (Eigen::Index k = 0; k < n; ++k) {
                    if (i < n) feedback_add(r,storage(i,k),dynamics(k,j));
                    if (j < n) feedback_add(r,storage(j,k),dynamics(k,i));
                }
                for (Eigen::Index k = 0; k < output.rows(); ++k)
                    feedback_add(c,output(k,i),output(k,j));
            }
            // Normal entries have the usual one-rounding error. At the
            // subnormal boundary refuse a nonrepresentable rate or energy
            // instead of treating a rounded zero as an exact constraint.
            FeedbackSum r_residual = r, c_residual = c;
            const double a = r.finish(), b = c.finish();
            if (!std::isfinite(a) || !std::isfinite(b)) return false;
            if (std::abs(a) < std::numeric_limits<double>::min()) {
                feedback_add(r_residual,-a);
                if (r_residual.finish_scaled().fraction != 0.0) return false;
            }
            if (std::abs(b) < std::numeric_limits<double>::min()) {
                feedback_add(c_residual,-b);
                if (c_residual.finish_scaled().fraction != 0.0) return false;
            }
            rate(i,j)=rate(j,i)=a;
            cost(i,j)=cost(j,i)=b;
        }
    return true;
}

bool verify_dissipation(StateFeedbackDesignResult& result, const Matrix& stored, const Matrix& next,
                        const Matrix& cost) {
    const double scale = std::max(
        {stored.cwiseAbs().maxCoeff(), next.cwiseAbs().maxCoeff(), cost.cwiseAbs().maxCoeff()});
    if (!(scale > 0.) || !std::isfinite(scale)) {
        return false;
    }
    const Matrix defect = stored / scale - next / scale - cost / scale;
    const Eigen::SelfAdjointEigenSolver<Matrix> spectrum(defect, Eigen::EigenvaluesOnly);
    if (spectrum.info() != Eigen::Success || !spectrum.eigenvalues().allFinite()) {
        return false;
    }
    const double margin = spectrum.eigenvalues().minCoeff();
    result.minimum_certificate_eigenvalue =
        std::min(result.minimum_certificate_eigenvalue, scale * margin);
    return margin >
           64. * static_cast<double>(defect.rows()) * std::numeric_limits<double>::epsilon();
}

Matrix evaluate_block(const SemidefiniteBlock& block, const Vector& decision) {
    Matrix slack = block.constant;
    for (Eigen::Index j = 0; j < decision.size(); ++j) {
        slack += decision(j) * block.coefficients[j];
    }
    return slack;
}

bool strictly_feasible(const std::vector<SemidefiniteBlock>& blocks, const Vector& decision) {
    if (!decision.allFinite()) {
        return false;
    }
    for (const auto& block : blocks) {
        const Matrix slack = evaluate_block(block, decision);
        const double scale = slack.cwiseAbs().maxCoeff();
        if (!slack.allFinite() || !(scale > 0.0) ||
            Eigen::LLT<Matrix>(slack / scale).info() != Eigen::Success) {
            return false;
        }
    }
    return true;
}

std::optional<Vector> find_strict_seed(const SemidefiniteProgram& program, Vector candidate,
                                       const SemidefiniteProgramOptions& options,
                                       StateFeedbackDesignResult& result) {
    if (strictly_feasible(program.blocks, candidate)) {
        return candidate;
    }
    SemidefiniteProgram phase{
        Vector::Unit(candidate.size() + 1, candidate.size()), program.blocks};
    double lift = 1.0;
    for (auto& block : phase.blocks) {
        const Matrix slack = evaluate_block(block, candidate);
        const double scale = slack.cwiseAbs().maxCoeff();
        if (!slack.allFinite()) {
            result.optimization.status = NumericalStatus::numerical_failure;
            result.optimization.message = "Phase I initial LMI could not be evaluated";
            return std::nullopt;
        }
        // The infinity norm bounds the magnitude of the most negative eigenvalue.
        // Headroom keeps the shifted block strictly positive in floating point.
        if (scale > 0.0) {
            const double row_norm = (slack.array().abs() / scale).rowwise().sum().maxCoeff();
            lift = std::max(lift, (2.0 * row_norm) * scale);
        }
        block.coefficients.push_back(Matrix::Identity(slack.rows(), slack.cols()));
    }
    if (!std::isfinite(lift)) {
        result.optimization.status = NumericalStatus::numerical_failure;
        result.optimization.message = "Phase I shift is outside the floating-point range";
        return std::nullopt;
    }
    // Bound the artificial objective below. A negative shift still certifies the
    // original LMIs when checked without the lift.
    SemidefiniteBlock floor{Matrix::Ones(1, 1),
                            std::vector<Matrix>(static_cast<std::size_t>(phase.objective.size()),
                                                Matrix::Zero(1, 1))};
    floor.coefficients.back()(0, 0) = 1.0;
    phase.blocks.push_back(std::move(floor));
    // Bound the Phase I search in directions that can otherwise increase the
    // barrier volume indefinitely without reducing the artificial objective.
    const double radius = 64.0 * std::max(1.0, candidate.cwiseAbs().maxCoeff());
    for (Eigen::Index j = 0; j < candidate.size(); ++j) {
        for (double side : {-1.0, 1.0}) {
            SemidefiniteBlock bound{
                Matrix::Constant(1, 1, radius - side * candidate(j)),
                std::vector<Matrix>(static_cast<std::size_t>(phase.objective.size()),
                                    Matrix::Zero(1, 1))};
            bound.coefficients[j](0, 0) = side;
            phase.blocks.push_back(std::move(bound));
        }
    }
    Vector start(candidate.size() + 1);
    start.head(candidate.size()) = candidate;
    start(candidate.size()) = lift;
    auto& search = result.initialization.emplace(solve_semidefinite_program(phase, start, options));
    if (search.solution.size() == start.size() && search.solution.allFinite()) {
        candidate = search.solution.head(candidate.size());
        if (strictly_feasible(program.blocks, candidate)) {
            return candidate;
        }
    }
    result.optimization.status = search.complete() ? NumericalStatus::tolerance_not_met
                                                   : search.status;
    result.optimization.message = "Phase I did not produce a verified strict certificate";
    return std::nullopt;
}

bool permits_analytic_search(const SemidefiniteProgramOptions& options) {
    return options.initial_barrier_parameter > 0.0 &&
           std::isfinite(options.initial_barrier_parameter) && options.barrier_growth > 1.0 &&
           std::isfinite(options.barrier_growth) && options.duality_gap_tolerance > 0.0 &&
           std::isfinite(options.duality_gap_tolerance) && options.newton_decrement_tolerance > 0.0 &&
           std::isfinite(options.newton_decrement_tolerance) && options.max_newton_iterations > 0 &&
           options.max_outer_iterations > 0;
}

bool exact_output_cancellation(const HInfinityVertex& vertex, const Matrix& gain) {
    using Accumulator = detail::QuadraticCostAccumulator;
    const auto one = Accumulator::split(1.0);
    for (Eigen::Index col = 0; col < gain.cols(); ++col) {
        for (Eigen::Index row = 0; row < vertex.C_performance.rows(); ++row) {
            Accumulator residual;
            residual.add(Accumulator::split(vertex.C_performance(row, col)), one, -1.0, false);
            for (Eigen::Index j = 0; j < gain.rows(); ++j) {
                residual.add(Accumulator::split(vertex.D_control(row, j)),
                             Accumulator::split(gain(j, col)), 1.0, false);
            }
            if (residual.finish_scaled().fraction != 0.0) {
                return false;
            }
        }
    }
    return true;
}

std::optional<StateFeedbackDesignResult> exact_cancellation_design(
    const std::vector<HInfinityVertex>& vertices, const FeedbackCertificateSeed* seed,
    const Packing& packing, const std::optional<FeedbackVariables>& initial,
    const std::vector<SemidefiniteBlock>& blocks, double tolerance, bool h2) {
    const Eigen::Index n = packing.n, w = vertices.front().B_disturbance.cols();
    const Eigen::Index z = vertices.front().C_performance.rows();
    Matrix inputs(z * static_cast<Eigen::Index>(vertices.size()), packing.m);
    Matrix outputs(inputs.rows(), n);
    for (std::size_t i = 0; i < vertices.size(); ++i) {
        const auto row = z * static_cast<Eigen::Index>(i);
        inputs.middleRows(row, z) = vertices[i].D_control;
        outputs.middleRows(row, z) = vertices[i].C_performance;
    }
    const Matrix gain = inputs.fullPivLu().solve(outputs);
    if (!gain.allFinite() ||
        !std::all_of(vertices.begin(), vertices.end(), [&](const HInfinityVertex& vertex) {
            return exact_output_cancellation(vertex, gain);
        })) {
        return std::nullopt;
    }
    if (initial && !strictly_feasible(blocks, packing.pack(*initial))) {
        // Defer to the regular solver's documented invalid-seed handling.
        return std::nullopt;
    }

    // The gain is fixed by exact output cancellation. Check each physical
    // closure once, independently of the subsequent storage scale search.
    std::vector<Matrix> loops(vertices.size());
    std::vector<bool> corrected(vertices.size());
    for (std::size_t i = 0; i < vertices.size(); ++i) {
        const auto check = checked_feedback(vertices[i].A,vertices[i].B_control,gain,loops[i]);
        if (check == FeedbackCheck::unresolved) return std::nullopt;
        corrected[i] = check == FeedbackCheck::corrected;
    }

    double lower = 0.0, bound = 0.0, verified_bound = 0.0, gap = 0.0;
    if (!h2) {
        using Accumulator = detail::QuadraticCostAccumulator;
        for (const auto& vertex : vertices) {
            for (Eigen::Index j = 0; j < w; ++j) {
                Accumulator energy;
                for (Eigen::Index i = 0; i < z; ++i) {
                    const auto value = Accumulator::split(vertex.D_disturbance(i, j));
                    energy.add(value, value, 1.0, false);
                }
                const double nearest = energy.finish();
                if (!std::isfinite(nearest)) {
                    return std::nullopt;
                }
                lower = std::max(lower, std::nextafter(nearest, 0.0));
            }
        }
        // A feedthrough column energy is a lower bound on squared induced gain.
        // Test a nearby upper bound, rounding the two squared endpoints outwards.
        bound = std::sqrt(lower + 0.5 * tolerance);
        const double square = bound * bound;
        verified_bound = std::nextafter(square, 0.0);
        gap = std::nextafter(std::nextafter(square, infinity) - lower, infinity);
        if (!std::isfinite(gap) || !(verified_bound > 0.0) || gap > tolerance) {
            return std::nullopt;
        }
    }

    const Matrix identity = Matrix::Identity(n, n);
    for (const Matrix* base : {seed ? &seed->storage : &identity, &identity}) {
        for (int exponent = 0; exponent >= -96; exponent -= 4) {
            StateFeedbackDesignResult result;
            result.gain = gain;
            result.storage = base->unaryExpr([exponent](double value) {
                return std::scalbn(value, exponent);
            });
            const Eigen::LLT<Matrix> storage(result.storage);
            if (!result.storage.allFinite() || storage.info() != Eigen::Success) {
                continue;
            }
            result.minimum_certificate_eigenvalue = infinity;
            result.certified = true;
            if (h2) {
                const Matrix gramian = storage.solve(identity);
                if (!gramian.allFinite()) {
                    continue;
                }
                for (std::size_t i = 0; i < vertices.size(); ++i) {
                    const auto& vertex = vertices[i];
                    if (corrected[i]) {
                        Matrix rate, noise;
                        result.certified &= exact_inverse(result.storage,gramian) &&
                            exact_continuous_dissipation(loops[i],gramian,vertex.B_disturbance,
                                                          true,rate,noise) &&
                            verify_dissipation(result,Matrix::Zero(n,n),rate,noise);
                    } else {
                        const Matrix rate = loops[i] * gramian;
                        const Matrix noise = vertex.B_disturbance * vertex.B_disturbance.transpose();
                        result.certified &= verify_dissipation(result, Matrix::Zero(n, n),
                                                              rate + rate.transpose(), noise);
                    }
                }
            } else {
                Matrix supply = Matrix::Zero(n + w, n + w);
                supply.diagonal().tail(w).setConstant(verified_bound);
                for (std::size_t i = 0; i < vertices.size(); ++i) {
                    const auto& vertex = vertices[i];
                    Matrix loop(n, n + w);
                    loop << loops[i], vertex.B_disturbance;
                    Matrix output = Matrix::Zero(z, n + w);
                    output.rightCols(w) = vertex.D_disturbance;
                    if (corrected[i]) {
                        Matrix rate, cost;
                        result.certified &= exact_continuous_dissipation(loop,result.storage,output,
                                                                         false,rate,cost) &&
                            verify_dissipation(result,supply,rate,cost);
                    } else {
                        Matrix derivative = Matrix::Zero(n + w, n + w);
                        derivative.topRows(n).noalias() = result.storage * loop;
                        const Matrix cost = output.transpose() * output;
                        result.certified &= verify_dissipation(result, supply,
                                                              derivative + derivative.transpose(), cost);
                    }
                }
            }
            if (result.certified) {
                result.performance_bound = bound;
                result.analytic_optimality = StateFeedbackAnalyticOptimality{lower, gap};
                result.optimization.status = NumericalStatus::tolerance_not_met;
                result.optimization.message = "No SDP run: common exact output cancellation certified";
                return result;
            }
        }
        if (!seed) {
            break;
        }
    }
    return std::nullopt;
}

StateFeedbackDesignResult solve(const Packing& packing,
                                const std::optional<FeedbackVariables>& initial,
                                std::vector<SemidefiniteBlock> blocks,
                                const SemidefiniteProgramOptions& options, bool square_root_bound) {
    const SemidefiniteProgram program{Vector::Unit(packing.size(), packing.size() - 1),
                                      std::move(blocks)};
    StateFeedbackDesignResult result;
    auto decision = initial
                        ? std::optional<Vector>(packing.pack(*initial))
                        : find_strict_seed(program,
                                           packing.pack({Matrix::Identity(packing.n, packing.n),
                                                         Matrix::Zero(packing.m, packing.n), 1.0,
                                                         Vector::Zero(packing.auxiliary_size)}),
                                           options, result);
    if (!decision) {
        return result;
    }
    result.optimization = solve_semidefinite_program(program, *decision, options);
    if (result.optimization.solution.size() != packing.size() ||
        !result.optimization.solution.allFinite()) {
        return result;
    }
    const auto variables = packing.unpack(result.optimization.solution);
    const Eigen::LLT<Matrix> factor(variables.X);
    if (factor.info() != Eigen::Success || !(variables.bound > 0.)) {
        return result;
    }
    result.gain = -factor.solve(variables.Y.transpose()).transpose();
    result.storage = factor.solve(Matrix::Identity(packing.n, packing.n));
    result.storage = (0.5 * (result.storage + result.storage.transpose())).eval();
    result.performance_bound = square_root_bound ? std::sqrt(variables.bound) : variables.bound;
    result.minimum_certificate_eigenvalue = std::numeric_limits<double>::infinity();
    for (const auto& block : program.blocks) {
        const Matrix slack = evaluate_block(block, result.optimization.solution);
        const Eigen::SelfAdjointEigenSolver<Matrix> spectrum(slack, Eigen::EigenvaluesOnly);
        if (spectrum.info() != Eigen::Success || !spectrum.eigenvalues().allFinite()) {
            return result;
        }
        result.minimum_certificate_eigenvalue =
            std::min(result.minimum_certificate_eigenvalue, spectrum.eigenvalues().minCoeff());
    }
    result.certified = result.minimum_certificate_eigenvalue > 0. && result.gain.allFinite() &&
                       result.storage.allFinite() && std::isfinite(result.performance_bound);
    return result;
}

void restore_lq_cost_scale(StateFeedbackDesignResult& result, int exponent, double tolerance) {
    auto& optimization = result.optimization;
    optimization.barrier_gap_bound = std::scalbn(optimization.barrier_gap_bound, exponent);
    optimization.objective = std::scalbn(optimization.objective, exponent);
    result.performance_bound = std::scalbn(result.performance_bound, exponent);
    if (optimization.solution.size()) {
        const Eigen::Index last = optimization.solution.size() - 1;
        optimization.solution(last) = std::scalbn(optimization.solution(last), exponent);
        if (!std::isfinite(optimization.solution(last))) {
            optimization.solution.resize(0);
            optimization.status = NumericalStatus::numerical_failure;
            optimization.message = "Physical LQ bound is outside the floating-point range";
            result.certified = false;
            return;
        }
    }
    if (optimization.complete() && optimization.barrier_gap_bound > tolerance) {
        optimization.status = NumericalStatus::tolerance_not_met;
        optimization.message = "Normalized LQ solve did not meet the physical cost gap tolerance";
    }
}

StateFeedbackDesignResult design_lq(const RobustLqProblem& problem,
                                    const FeedbackCertificateSeed* seed,
                                    const SemidefiniteProgramOptions& options, bool continuous) {
    require(!problem.vertices.empty(), "Guaranteed-cost design needs at least one vertex");
    const Packing packing{problem.vertices.front().A.rows(), problem.vertices.front().B.cols()};
    const auto n = packing.n;
    const auto m = packing.m;
    require(n > 0 && m > 0 && problem.initial_state.size() == n &&
                problem.initial_state.allFinite() && (!seed || shaped(seed->storage, n, n)),
            "Invalid guaranteed-cost design dimensions");
    const Matrix Q = weight_root(problem.state_cost, n, false);
    const Matrix R = weight_root(problem.input_cost, m, true);
    const double state_magnitude = problem.initial_state.cwiseAbs().maxCoeff();
    // At this scale the cost can approach the range where squaring its
    // reciprocal loses the epigraph's barrier curvature.
    int state_exponent = state_magnitude >= 0x1p256 ? std::ilogb(state_magnitude) : 0;
    Vector scaled_state;
    SemidefiniteProgramOptions solve_options = options;
    if (state_exponent != 0) {
        scaled_state.resize(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            scaled_state(i) = std::scalbn(problem.initial_state(i), -state_exponent);
            if (std::scalbn(scaled_state(i), state_exponent) != problem.initial_state(i)) {
                state_exponent = 0;
                break;
            }
        }
        if (state_exponent != 0 && options.duality_gap_tolerance > 0. &&
            std::isfinite(options.duality_gap_tolerance)) {
            const double scaled_gap = std::scalbn(options.duality_gap_tolerance, -2 * state_exponent);
            // Use a working tolerance in the normalized solve when the
            // requested physical tolerance is too small in these units.
            const double working_gap = std::min(options.duality_gap_tolerance,
                                               SemidefiniteProgramOptions{}.duality_gap_tolerance);
            solve_options.duality_gap_tolerance = std::max(scaled_gap, working_gap);
        }
    }
    const Vector& cost_state = state_exponent == 0 ? problem.initial_state : scaled_state;
    std::optional<FeedbackVariables> initial;
    if (seed) {
        const double initial_cost = cost_state.dot(seed->storage * cost_state);
        initial = initialize(*seed, packing, initial_cost + std::max(1., std::abs(initial_cost)));
    }
    std::vector<SemidefiniteBlock> blocks;
    blocks.reserve(problem.vertices.size() + 1);
    const Eigen::Index state_rows = continuous ? n + m : 2 * n + m;
    Matrix state_product(state_rows, n), input_product(state_rows, m);
    state_product.middleRows(continuous ? 0 : n, n) = Q;
    state_product.bottomRows(m).setZero();
    input_product.middleRows(continuous ? 0 : n, n).setZero();
    input_product.bottomRows(m) = R;
    for (const auto& vertex : problem.vertices) {
        require(shaped(vertex.A, n, n) && shaped(vertex.B, n, m), "Invalid guaranteed-cost vertex");
        Matrix constant = Matrix::Zero(n + state_rows, n + state_rows);
        constant.diagonal().tail(n + m).setOnes();
        if (continuous) {
            blocks.push_back(continuous_feedback_block(packing, std::move(constant), n,
                                                       vertex.A, vertex.B, state_product, input_product));
        } else {
            state_product.topRows(n) = vertex.A;
            input_product.topRows(n) = vertex.B;
            blocks.push_back(feedback_block(packing, std::move(constant), n, state_product,
                                            input_product));
        }
    }
    Matrix constant = Matrix::Zero(n + 1, n + 1);
    constant.bottomLeftCorner(n, 1) = cost_state;
    constant.topRightCorner(1, n) = cost_state.transpose();
    auto epigraph = make_block(packing, std::move(constant));
    packing.each_storage_entry([&](Eigen::Index k, Eigen::Index row, Eigen::Index col) {
        symmetric_entry(epigraph.coefficients[k], 1, row, col);
    });
    epigraph.coefficients.back()(0, 0) = 1.0;
    blocks.push_back(std::move(epigraph));
    auto result = solve(packing, initial, std::move(blocks), solve_options, false);
    if (continuous && result.certified) {
        result.certified = Eigen::LLT<Matrix>(result.storage).info() == Eigen::Success;
    }
    if (result.certified) {
        const Matrix cost =
            problem.state_cost + result.gain.transpose() * problem.input_cost * result.gain;
        for (const auto& vertex : problem.vertices) {
            Matrix loop;
            if (checked_feedback(vertex.A,vertex.B,result.gain,loop) != FeedbackCheck::ordinary) {
                result.certified = false;
                break;
            }
            if (continuous) {
                const Matrix derivative = result.storage * loop;
                result.certified &= verify_dissipation(result, Matrix::Zero(n, n),
                                                      derivative + derivative.transpose(), cost);
            } else {
                const Matrix propagated = loop.transpose() * result.storage * loop;
                result.certified &= verify_dissipation(result, result.storage, propagated, cost);
            }
        }
        const double storage_cost = cost_state.dot(result.storage * cost_state);
        result.certified &= std::isfinite(storage_cost) && result.performance_bound >= storage_cost;
    }
    if (state_exponent != 0)
        restore_lq_cost_scale(result, 2 * state_exponent, options.duality_gap_tolerance);
    return result;
}

StateFeedbackDesignResult design_h_infinity(
    const std::vector<HInfinityVertex>& vertices, const FeedbackCertificateSeed* seed,
    double strict_initial_gain_bound, const SemidefiniteProgramOptions& options, bool continuous) {
    require(!vertices.empty() && (!seed || (strict_initial_gain_bound > 0. &&
                std::isfinite(strict_initial_gain_bound))),
            "H-infinity design requires vertices and a positive strict seed gain bound");
    const Packing packing{vertices.front().A.rows(), vertices.front().B_control.cols()};
    const auto n = packing.n;
    const auto m = packing.m;
    const auto w = vertices.front().B_disturbance.cols();
    const auto z = vertices.front().C_performance.rows();
    require(n > 0 && m > 0 && w > 0 && z > 0, "H-infinity model dimensions must be positive");
    std::optional<FeedbackVariables> initial;
    if (seed) {
        initial = initialize(*seed, packing, strict_initial_gain_bound * strict_initial_gain_bound);
    }
    std::vector<SemidefiniteBlock> blocks;
    blocks.reserve(vertices.size() + static_cast<std::size_t>(continuous));
    if (continuous) {
        blocks.push_back(storage_block(packing));
    }
    Matrix state_product(n + z, n), input_product(n + z, m);
    for (const auto& vertex : vertices) {
        require(shaped(vertex.A, n, n) && shaped(vertex.B_control, n, m) &&
                    shaped(vertex.B_disturbance, n, w) && shaped(vertex.C_performance, z, n) &&
                    shaped(vertex.D_control, z, m) && shaped(vertex.D_disturbance, z, w),
                "Invalid H-infinity vertex dimensions or data");
        if (continuous) {
            blocks.push_back(continuous_bounded_real_block(
                packing, vertex.A, vertex.B_control, vertex.B_disturbance,
                vertex.C_performance, vertex.D_control, vertex.D_disturbance, true));
        } else {
            state_product.topRows(n) = vertex.A;
            state_product.bottomRows(z) = vertex.C_performance;
            input_product.topRows(n) = vertex.B_control;
            input_product.bottomRows(z) = vertex.D_control;
            Matrix constant = Matrix::Zero(2 * n + w + z, 2 * n + w + z);
            constant.diagonal().tail(z).setOnes();
            constant.block(n + w, n, n, w) = vertex.B_disturbance;
            constant.block(2 * n + w, n, z, w) = vertex.D_disturbance;
            constant.block(n, n + w, w, n + z) = constant.block(n + w, n, n + z, w).transpose();
            auto block = feedback_block(packing, std::move(constant), n + w,
                                        state_product, input_product);
            block.coefficients.back().diagonal().segment(n, w).setOnes();
            blocks.push_back(std::move(block));
        }
    }
    if (continuous && permits_analytic_search(options)) {
        if (auto result = exact_cancellation_design(vertices, seed, packing, initial, blocks,
                                                    options.duality_gap_tolerance, false)) {
            return std::move(*result);
        }
    }
    auto result = solve(packing, initial, std::move(blocks), options, true);
    if (continuous && result.certified) {
        result.certified = Eigen::LLT<Matrix>(result.storage).info() == Eigen::Success;
    }
    if (result.certified) {
        Matrix limit = Matrix::Zero(n + w, n + w);
        if (!continuous) {
            limit.topLeftCorner(n, n) = result.storage;
        }
        limit.diagonal().tail(w).setConstant(result.performance_bound * result.performance_bound);
        for (const auto& vertex : vertices) {
            Matrix closed, output;
            if (checked_feedback(vertex.A,vertex.B_control,result.gain,closed) != FeedbackCheck::ordinary ||
                checked_feedback(vertex.C_performance,vertex.D_control,result.gain,output) != FeedbackCheck::ordinary) {
                result.certified = false;
                break;
            }
            Matrix loop(n, n + w), performance(z, n + w);
            loop << closed, vertex.B_disturbance;
            performance << output, vertex.D_disturbance;
            const Matrix cost = performance.transpose() * performance;
            if (continuous) {
                Matrix derivative = Matrix::Zero(n + w, n + w);
                derivative.topRows(n).noalias() = result.storage * loop;
                result.certified &= verify_dissipation(result, limit,
                                                      derivative + derivative.transpose(), cost);
            } else {
                const Matrix propagated = loop.transpose() * result.storage * loop;
                result.certified &= verify_dissipation(result, limit, propagated, cost);
            }
        }
    }
    return result;
}

StateFeedbackDesignResult design_continuous_h2(
    const std::vector<HInfinityVertex>& vertices, const FeedbackCertificateSeed* seed,
    const SemidefiniteProgramOptions& options) {
    require(!vertices.empty(), "H2 design requires at least one vertex");
    const auto n = vertices.front().A.rows();
    const auto m = vertices.front().B_control.cols();
    const auto w = vertices.front().B_disturbance.cols();
    const auto z = vertices.front().C_performance.rows();
    require(n > 0 && m > 0 && w > 0 && z > 0, "H2 model dimensions must be positive");
    const auto output_size = z * (z + 1) / 2;
    const Packing packing{n, m, output_size * static_cast<Eigen::Index>(vertices.size())};
    std::optional<FeedbackVariables> initial;
    if (seed) {
        initial = initialize(*seed, packing, 1.0);
    }

    std::vector<SemidefiniteBlock> blocks;
    blocks.reserve(3 * vertices.size());
    const Matrix zero_state = Matrix::Zero(w, n);
    const Matrix zero_input = Matrix::Zero(w, m);
    for (std::size_t i = 0; i < vertices.size(); ++i) {
        const auto& vertex = vertices[i];
        require(shaped(vertex.A, n, n) && shaped(vertex.B_control, n, m) &&
                    shaped(vertex.B_disturbance, n, w) &&
                    shaped(vertex.C_performance, z, n) && shaped(vertex.D_control, z, m) &&
                    shaped(vertex.D_disturbance, z, w) &&
                    (vertex.D_disturbance.array() == 0.0).all(),
                "H2 vertices must be finite and dimensionally valid with zero disturbance feedthrough");
        const Eigen::Index start = output_size * static_cast<Eigen::Index>(i);
        append_continuous_h2_blocks(blocks, packing, vertex.A, vertex.B_control, vertex.B_disturbance,
                                    vertex.C_performance, vertex.D_control, start, zero_state, zero_input);
        if (initial) {
            set_h2_output_seed(*initial, start, vertex.C_performance - vertex.D_control * seed->gain);
        }
    }
    if (permits_analytic_search(options)) {
        if (auto result = exact_cancellation_design(vertices, seed, packing, initial, blocks,
                                                    options.duality_gap_tolerance, true)) {
            return std::move(*result);
        }
    }
    auto result = solve(packing, initial, std::move(blocks), options, true);
    if (!result.certified) {
        return result;
    }
    const Eigen::LLT<Matrix> factor(result.storage);
    if (factor.info() != Eigen::Success) {
        result.certified = false;
        return result;
    }
    const Matrix X = factor.solve(Matrix::Identity(n, n));
    result.certified = X.allFinite();
    const Matrix zero = Matrix::Zero(n, n);
    for (const auto& vertex : vertices) {
        Matrix loop, output;
        if (checked_feedback(vertex.A,vertex.B_control,result.gain,loop) != FeedbackCheck::ordinary ||
            checked_feedback(vertex.C_performance,vertex.D_control,result.gain,output) != FeedbackCheck::ordinary) {
            result.certified = false;
            break;
        }
        const Matrix rate = loop * X;
        const Matrix disturbance = vertex.B_disturbance * vertex.B_disturbance.transpose();
        result.certified &= verify_dissipation(result, zero, rate + rate.transpose(), disturbance);
        const double energy = (output * X * output.transpose()).trace();
        result.certified &= std::isfinite(energy) && energy >= 0.0 &&
                            result.optimization.objective >= energy &&
                            result.performance_bound >= std::sqrt(energy);
    }
    return result;
}

bool mixed_certificate(StateFeedbackDesignResult& result, const MixedH2HInfinityVertex& vertex,
                       const Matrix& gramian, double bound, int output_exponent) {
    const Eigen::Index n = vertex.A.rows(), w = vertex.h_infinity.B_disturbance.cols();
    Matrix closed_loop, physical_h2, physical_hinf;
    if (checked_feedback(vertex.A,vertex.B_control,result.gain,closed_loop) != FeedbackCheck::ordinary ||
        checked_feedback(vertex.h2.C_performance,vertex.h2.D_control,result.gain,physical_h2) != FeedbackCheck::ordinary ||
        checked_feedback(vertex.h_infinity.C_performance,vertex.h_infinity.D_control,result.gain,physical_hinf) != FeedbackCheck::ordinary)
        return false;
    const Matrix gramian_rate = closed_loop * gramian;
    const Matrix covariance = vertex.h2.B_disturbance * vertex.h2.B_disturbance.transpose();
    if (!verify_dissipation(result, Matrix::Zero(n, n), gramian_rate + gramian_rate.transpose(),
                            covariance)) {
        return false;
    }

    const auto normalize_h2 = [output_exponent](double value) { return std::scalbn(value, -output_exponent); };
    const Matrix output_h2 = vertex.h2.C_performance.unaryExpr(normalize_h2) -
                             vertex.h2.D_control.unaryExpr(normalize_h2) * result.gain;
    const double squared_h2 = (output_h2 * gramian * output_h2.transpose()).trace();
    if (!std::isfinite(squared_h2) || squared_h2 < 0.0 ||
        !(squared_h2 < result.optimization.objective)) {
        return false;
    }

    const auto normalize_hinf = [bound](double value) { return value / bound; };
    Matrix dynamics(n, n + w), performance(vertex.h_infinity.C_performance.rows(), n + w);
    dynamics << closed_loop, vertex.h_infinity.B_disturbance.unaryExpr(normalize_hinf);
    performance << physical_hinf, vertex.h_infinity.D_disturbance.unaryExpr(normalize_hinf);
    Matrix supply = Matrix::Zero(n + w, n + w);
    supply.diagonal().tail(w).setOnes();
    Matrix storage_rate = Matrix::Zero(n + w, n + w);
    storage_rate.topRows(n).noalias() = result.storage * dynamics;
    return verify_dissipation(result, supply, storage_rate + storage_rate.transpose(),
                              performance.transpose() * performance);
}

MixedStateFeedbackDesignResult design_mixed(
    const std::vector<MixedH2HInfinityVertex>& vertices, double h_infinity_bound,
    const FeedbackCertificateSeed* seed, const SemidefiniteProgramOptions& options) {
    require(!vertices.empty() && h_infinity_bound > 0.0 && std::isfinite(h_infinity_bound),
            "Mixed design requires a nonempty plant polytope and a positive finite H-infinity bound");
    require(permits_analytic_search(options), "Invalid mixed design semidefinite solver settings");
    const auto& first = vertices.front();
    const Eigen::Index n = first.A.rows(), m = first.B_control.cols();
    const Eigen::Index w2 = first.h2.B_disturbance.cols(), z2 = first.h2.C_performance.rows();
    const Eigen::Index wi = first.h_infinity.B_disturbance.cols(), zi = first.h_infinity.C_performance.rows();
    require(n > 0 && m > 0 && w2 > 0 && z2 > 0 && wi > 0 && zi > 0,
            "Mixed design signal dimensions must be positive");
    const Eigen::Index output_size = z2 * (z2 + 1) / 2;
    const Packing packing{n, m, output_size * static_cast<Eigen::Index>(vertices.size())};
    std::optional<FeedbackVariables> initial;
    if (seed) {
        initial = initialize(*seed, packing, 1.0);
    }

    double output_max = 0.0, feedthrough_max = 0.0;
    for (const auto& vertex : vertices) {
        const auto& h2 = vertex.h2;
        const auto& hinf = vertex.h_infinity;
        require(shaped(vertex.A, n, n) && shaped(vertex.B_control, n, m) &&
                    shaped(h2.B_disturbance, n, w2) && shaped(h2.C_performance, z2, n) &&
                    shaped(h2.D_control, z2, m) && shaped(hinf.B_disturbance, n, wi) &&
                    shaped(hinf.C_performance, zi, n) && shaped(hinf.D_control, zi, m) &&
                    shaped(hinf.D_disturbance, zi, wi),
                "Invalid mixed plant vertex dimensions or data");
        output_max = std::max({output_max, h2.C_performance.cwiseAbs().maxCoeff(),
                               h2.D_control.cwiseAbs().maxCoeff()});
        feedthrough_max = std::max(feedthrough_max, hinf.D_disturbance.cwiseAbs().maxCoeff());
    }

    MixedStateFeedbackDesignResult result;
    result.h_infinity_bound = h_infinity_bound;
    if (feedthrough_max >= h_infinity_bound) {
        require(!seed, "The strict mixed seed bound must exceed the H-infinity feedthrough lower bound");
        result.optimization.status = NumericalStatus::infeasible;
        result.optimization.message = "An H-infinity feedthrough entry reaches or exceeds the strict bound";
        return result;
    }

    const int output_exponent = output_max > 0.0 ? std::ilogb(output_max) : 0;
    result.h2_output_scale_exponent = output_exponent;
    const auto normalize_h2 = [output_exponent](double value) { return std::scalbn(value, -output_exponent); };
    const auto normalize_hinf = [h_infinity_bound](double value) { return value / h_infinity_bound; };
    const auto usable_scale = [](const Matrix& physical, const Matrix& scaled) {
        return scaled.allFinite() && !((physical.array() != 0.0) && (scaled.array() == 0.0)).any();
    };
    std::vector<SemidefiniteBlock> blocks;
    blocks.reserve(1 + 4 * vertices.size());
    blocks.push_back(storage_block(packing));
    const Matrix zero_state = Matrix::Zero(w2, n);
    const Matrix zero_input = Matrix::Zero(w2, m);
    for (std::size_t i = 0; i < vertices.size(); ++i) {
        const auto& vertex = vertices[i];
        const auto& hinf = vertex.h_infinity;
        const Matrix C2 = vertex.h2.C_performance.unaryExpr(normalize_h2);
        const Matrix D2 = vertex.h2.D_control.unaryExpr(normalize_h2);
        const Matrix Bi = hinf.B_disturbance.unaryExpr(normalize_hinf);
        const Matrix Di = hinf.D_disturbance.unaryExpr(normalize_hinf);
        if (!usable_scale(vertex.h2.C_performance, C2) || !usable_scale(vertex.h2.D_control, D2) ||
            !usable_scale(hinf.B_disturbance, Bi) || !usable_scale(hinf.D_disturbance, Di)) {
            result.optimization.status = NumericalStatus::numerical_failure;
            result.optimization.message = "Mixed channel normalization exceeds the floating-point range";
            return result;
        }
        const Eigen::Index offset = static_cast<Eigen::Index>(i) * output_size;
        append_continuous_h2_blocks(blocks, packing, vertex.A, vertex.B_control, vertex.h2.B_disturbance,
                                    C2, D2, offset, zero_state, zero_input);
        blocks.push_back(continuous_bounded_real_block(packing, vertex.A, vertex.B_control, Bi,
                                                      hinf.C_performance, hinf.D_control, Di, false));
        if (initial) {
            set_h2_output_seed(*initial, offset, C2 - D2 * seed->gain);
        }
    }

    auto solved = solve(packing, initial, std::move(blocks), options, true);
    if (solved.certified) {
        const Eigen::LLT<Matrix> factor(solved.storage);
        solved.certified = factor.info() == Eigen::Success;
        if (solved.certified) {
            const Matrix X = factor.solve(Matrix::Identity(n, n));
            solved.certified = X.allFinite() &&
                std::all_of(vertices.begin(), vertices.end(), [&](const auto& vertex) {
                    return mixed_certificate(solved, vertex, X, h_infinity_bound, output_exponent);
                });
        }
    }
    result.h2_bound = std::scalbn(solved.performance_bound, output_exponent);
    result.certified = solved.certified && std::isfinite(result.h2_bound) && result.h2_bound > 0.0;
    if (solved.optimization.complete() && !result.certified) {
        solved.optimization.status = NumericalStatus::numerical_failure;
        solved.optimization.message = "Recovered mixed certificate failed the physical numerical checks";
    }
    result.gain = std::move(solved.gain);
    result.storage = std::move(solved.storage);
    result.optimization = std::move(solved.optimization);
    result.initialization = std::move(solved.initialization);
    return result;
}

} // namespace

StateFeedbackDesignResult design_robust_lq(const RobustLqProblem& problem,
                                         const FeedbackCertificateSeed& seed,
                                         const SemidefiniteProgramOptions& options) {
    return design_lq(problem, &seed, options, false);
}

StateFeedbackDesignResult design_robust_lq(const RobustLqProblem& problem,
                                         const SemidefiniteProgramOptions& options) {
    return design_lq(problem, nullptr, options, false);
}

StateFeedbackDesignResult design_h_infinity_state_feedback(
    const std::vector<HInfinityVertex>& vertices, const FeedbackCertificateSeed& seed,
    double strict_initial_gain_bound, const SemidefiniteProgramOptions& options) {
    return design_h_infinity(vertices, &seed, strict_initial_gain_bound, options, false);
}

StateFeedbackDesignResult design_h_infinity_state_feedback(
    const std::vector<HInfinityVertex>& vertices, const SemidefiniteProgramOptions& options) {
    return design_h_infinity(vertices, nullptr, 0.0, options, false);
}

StateFeedbackDesignResult design_continuous_robust_lq(
    const RobustLqProblem& problem, const FeedbackCertificateSeed& seed,
    const SemidefiniteProgramOptions& options) {
    return design_lq(problem, &seed, options, true);
}

StateFeedbackDesignResult design_continuous_robust_lq(
    const RobustLqProblem& problem, const SemidefiniteProgramOptions& options) {
    return design_lq(problem, nullptr, options, true);
}

StateFeedbackDesignResult design_continuous_h_infinity_state_feedback(
    const std::vector<HInfinityVertex>& vertices, const FeedbackCertificateSeed& seed,
    double strict_initial_gain_bound, const SemidefiniteProgramOptions& options) {
    return design_h_infinity(vertices, &seed, strict_initial_gain_bound, options, true);
}

StateFeedbackDesignResult design_continuous_h_infinity_state_feedback(
    const std::vector<HInfinityVertex>& vertices, const SemidefiniteProgramOptions& options) {
    return design_h_infinity(vertices, nullptr, 0.0, options, true);
}

StateFeedbackDesignResult design_continuous_h2_state_feedback(
    const std::vector<HInfinityVertex>& vertices, const FeedbackCertificateSeed& seed,
    const SemidefiniteProgramOptions& options) {
    return design_continuous_h2(vertices, &seed, options);
}

StateFeedbackDesignResult design_continuous_h2_state_feedback(
    const std::vector<HInfinityVertex>& vertices, const SemidefiniteProgramOptions& options) {
    return design_continuous_h2(vertices, nullptr, options);
}

MixedStateFeedbackDesignResult design_continuous_mixed_h2_h_infinity_state_feedback(
    const std::vector<MixedH2HInfinityVertex>& vertices, double h_infinity_bound,
    const SemidefiniteProgramOptions& options) {
    return design_mixed(vertices, h_infinity_bound, nullptr, options);
}

MixedStateFeedbackDesignResult design_continuous_mixed_h2_h_infinity_state_feedback(
    const std::vector<MixedH2HInfinityVertex>& vertices, double h_infinity_bound,
    const FeedbackCertificateSeed& seed, const SemidefiniteProgramOptions& options) {
    return design_mixed(vertices, h_infinity_bound, &seed, options);
}

} // namespace control_library
