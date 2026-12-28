#include <control_library/arx.hpp>

#include "projected_svd.hpp"

#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {

using Index = Eigen::Index;

struct Layout {
    Index history;
    Index terms;
    Index channels;
};

Layout layout(const ArxStructure& structure) {
    constexpr Index limit = std::numeric_limits<Index>::max();
    if (structure.output_order < 0 || structure.inputs.empty() ||
        structure.inputs.size() > static_cast<std::size_t>(limit) ||
        !std::isfinite(structure.sample_time) || structure.sample_time <= 0.0)
        throw std::invalid_argument("Invalid ARX output order, channel count or sample time");

    Layout size{structure.output_order, structure.output_order,
                static_cast<Index>(structure.inputs.size())};
    for (const auto& channel : structure.inputs) {
        if (channel.taps <= 0 || channel.delay < 0 || channel.taps > limit - size.terms ||
            channel.taps - 1 > limit - channel.delay)
            throw std::invalid_argument("Invalid or unrepresentable ARX tap count or delay");
        size.terms += channel.taps;
        size.history = std::max(size.history, channel.delay + (channel.taps - 1));
    }
    return size;
}

Layout checked_model(const ArxModel& model) {
    const auto size = layout(model.structure);
    if (model.coefficients.size() != size.terms || !model.coefficients.allFinite())
        throw std::invalid_argument("Invalid ARX model coefficients");
    return size;
}

void check_record(const Layout& size, const Matrix& inputs, const Vector& outputs, bool free_run) {
    if (inputs.rows() != size.channels || inputs.cols() <= size.history ||
        outputs.size() != (free_run ? size.history : inputs.cols()) || !inputs.allFinite() ||
        !outputs.allFinite())
        throw std::invalid_argument("Invalid ARX record, insufficient samples or wrong history");
}

void check_dense_size(Index rows, Index cols) {
    if (rows > std::numeric_limits<Index>::max() / cols ||
        static_cast<std::size_t>(rows) > std::numeric_limits<std::size_t>::max() /
                                             sizeof(double) / static_cast<std::size_t>(cols))
        throw std::invalid_argument("ARX dense allocation size is not representable");
}

// Keep the sample convention identical for fitting and both forecast modes.
template <class OutputAt, class Emit>
void features(const ArxStructure& structure, const Matrix& inputs, Index k, OutputAt output_at,
              Emit emit) {
    Index term = 0;
    for (Index i = 0; i < structure.output_order; ++i)
        emit(term++, output_at(k - 1 - i));
    for (Index j = 0; j < inputs.rows(); ++j) {
        const auto& channel = structure.inputs[static_cast<std::size_t>(j)];
        for (Index i = 0; i < channel.taps; ++i)
            emit(term++, inputs(j, k - channel.delay - i));
    }
}

Vector forecast(const ArxModel& model, const Matrix& inputs, const Vector& outputs, bool free_run) {
    const auto size = checked_model(model);
    check_record(size, inputs, outputs, free_run);
    Vector predictions(inputs.cols() - size.history);
    const auto output_at = [&](Index t) {
        return free_run && t >= size.history ? predictions(t - size.history) : outputs(t);
    };
    for (Index k = size.history; k < inputs.cols(); ++k) {
        double prediction = 0.0;
        features(model.structure, inputs, k, output_at,
                 [&](Index i, double value) { prediction += model.coefficients(i) * value; });
        if (!std::isfinite(prediction))
            throw std::runtime_error("ARX prediction is not representable");
        predictions(k - size.history) = prediction;
    }
    return predictions;
}

// Evaluate p*s/(s*s+lambda) without squaring an unscaled singular value or
// forming a potentially unrepresentable intermediate reciprocal.
double ridge_component(double p, double s, double lambda) {
    if (s == 0.0 || p == 0.0)
        return 0.0;
    int ep, es, scale;
    const double mp = std::frexp(p, &ep);
    const double ms = std::frexp(s, &es);
    std::frexp(std::max(s, std::sqrt(lambda)), &scale);
    const double scaled = std::ldexp(s, -scale);
    const double denominator = scaled * scaled + std::ldexp(lambda, -2 * scale);
    return std::ldexp(mp * ms / denominator, ep + es - 2 * scale);
}

detail::ProjectedSvd decompose_design(const Matrix& design,
                                      const Eigen::Ref<const Vector>& observations) {
    if (auto tall = detail::decompose_tall_design(design, observations))
        return std::move(*tall);
    const Eigen::JacobiSVD<Matrix> svd(design, Eigen::ComputeThinU | Eigen::ComputeThinV);
    if (svd.info() != Eigen::Success || !svd.singularValues().allFinite())
        throw std::runtime_error("ARX singular value decomposition failed");
    return {svd.singularValues(), svd.matrixU().transpose() * observations, svd.matrixV()};
}

} // namespace

ArxFitResult fit_arx(const ArxStructure& structure, const Matrix& inputs, const Vector& outputs,
                     const ArxFitOptions& options) {
    const auto size = layout(structure);
    check_record(size, inputs, outputs, false);
    if (!std::isfinite(options.ridge) || options.ridge < 0.0 ||
        !std::isfinite(options.relative_rank_tolerance) || options.relative_rank_tolerance < 0.0 ||
        options.relative_rank_tolerance >= 1.0)
        throw std::invalid_argument("Invalid ARX regularization or rank tolerance");

    const Index rows = inputs.cols() - size.history;
    check_dense_size(rows, size.terms);
    Matrix design(rows, size.terms);
    for (Index k = size.history; k < inputs.cols(); ++k) {
        features(structure, inputs, k, [&](Index t) { return outputs(t); },
                 [&](Index i, double value) { design(k - size.history, i) = value; });
    }
    auto decomposition = decompose_design(design, outputs.tail(rows));

    ArxFitResult result;
    result.history = size.history;
    result.model.structure = structure;
    result.singular_values = std::move(decomposition.singular_values);
    const double cutoff = options.relative_rank_tolerance * result.singular_values(0);
    Vector& components = decomposition.projected_observations;
    if (!components.allFinite())
        throw std::runtime_error("ARX projected observations are not representable");
    for (Index i = 0; i < components.size(); ++i) {
        const double s = result.singular_values(i);
        if (s > cutoff)
            ++result.rank;
        if (options.ridge > 0.0)
            components(i) = ridge_component(components(i), s, options.ridge);
        else
            components(i) = s > cutoff ? components(i) / s : 0.0;
    }
    result.model.coefficients.noalias() = decomposition.right_vectors * components;
    result.residual = outputs.tail(rows) - design * result.model.coefficients;
    if (!result.model.coefficients.allFinite() || !result.residual.allFinite())
        throw std::runtime_error("ARX fit is not representable");
    if (!result.full_column_rank()) {
        result.message = "ARX design is rank deficient; data do not determine all coefficients";
        if (options.ridge == 0.0)
            result.status = NumericalStatus::numerical_failure;
    }
    return result;
}

Vector predict_arx_one_step(const ArxModel& model, const Matrix& inputs, const Vector& outputs) {
    return forecast(model, inputs, outputs, false);
}

Vector simulate_arx(const ArxModel& model, const Matrix& inputs, const Vector& output_prefix) {
    return forecast(model, inputs, output_prefix, true);
}

DiscreteStateSpace arx_state_space(const ArxModel& model, Index max_states) {
    const auto size = checked_model(model);
    const Index n = std::max<Index>(1, size.history);
    if (n > max_states)
        throw std::invalid_argument("ARX realization exceeds the state budget");
    check_dense_size(n, n);
    check_dense_size(n, size.channels);
    DiscreteStateSpace system{Matrix::Zero(n, n), Matrix::Zero(n, size.channels),
                              Matrix::Zero(1, n), Matrix::Zero(1, size.channels),
                              model.structure.sample_time};

    // Transposed companion: y = x0 + D*u and
    // x_i(next) = x_(i+1) + a_(i+1)*y + sum_j b_(j,i+1)*u_j.
    system.C(0, 0) = 1.0;
    if (n > 1)
        system.A.diagonal(1).setOnes();
    Index term = model.structure.output_order;
    system.A.col(0).head(term) = model.coefficients.head(term);
    for (Index j = 0; j < size.channels; ++j) {
        const auto& channel = model.structure.inputs[static_cast<std::size_t>(j)];
        for (Index i = 0; i < channel.taps; ++i) {
            const Index lag = channel.delay + i;
            if (lag == 0)
                system.D(0, j) = model.coefficients(term++);
            else
                system.B(lag - 1, j) = model.coefficients(term++);
        }
        system.B.col(j) += system.A.col(0) * system.D(0, j);
    }
    if (!system.B.allFinite())
        throw std::runtime_error("ARX state-space realization is not representable");
    return system;
}

} // namespace control_library
