#include <control_library/analysis.hpp>
#include <control_library/model_reduction.hpp>

#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

struct Workload {
    DiscreteStateSpace model;
    Matrix exact_reachability;
    Matrix exact_observability;
    Vector poles;
    Vector gains;
    Vector hankel_singular_values;
    Eigen::Index order;
};

struct Timing {
    double median_ms;
    double minimum_ms;
    double maximum_ms;
};

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

Workload make_workload(Eigen::Index n) {
    Matrix seed(n, n);
    for (Eigen::Index row = 0; row < n; ++row) {
        for (Eigen::Index column = 0; column < n; ++column) {
            const double i = static_cast<double>(row + 1);
            const double j = static_cast<double>(column + 1);
            seed(row, column) = std::sin(0.017 * i * (j + 2.0)) +
                                0.1 * std::cos(0.031 * (i + 1.0) * j);
        }
        seed(row, row) += 2.0;
    }
    const Eigen::HouseholderQR<Matrix> qr(seed);
    const Matrix rotation = qr.householderQ() * Matrix::Identity(n, n);

    Vector poles(n), gains(n), hsv(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        poles[i] = 0.45 + 0.002 * static_cast<double>(i);
        gains[i] = std::pow(0.92, static_cast<double>(i));
        hsv[i] = gains[i] * gains[i] / (1.0 - poles[i] * poles[i]);
    }
    const Matrix pole_matrix = poles.asDiagonal();
    const Matrix gain_matrix = gains.asDiagonal();
    const Matrix reachability = rotation * (hsv.asDiagonal()) * rotation.transpose();
    const Matrix observability = reachability;
    const Matrix a = rotation * pole_matrix * rotation.transpose();
    const Matrix b = rotation * gain_matrix;
    const Matrix c = gain_matrix * rotation.transpose();
    const Matrix d = Matrix::Zero(n, n);
    return {{a, b, c, d, 0.05}, reachability, observability, std::move(poles),
            std::move(gains), std::move(hsv), n / 2};
}

template <typename Calculate, typename Validate>
Timing measure(Calculate calculate, Validate validate) {
    constexpr int repetitions = 9;
    double expected_witness = validate(calculate());
    for (int warmup = 0; warmup < 2; ++warmup) {
        if (std::abs(validate(calculate()) - expected_witness) >
            1e-10 * std::max(1.0, std::abs(expected_witness))) {
            throw std::runtime_error("Model-reduction warmup changed its witness");
        }
    }

    std::vector<double> timings;
    timings.reserve(repetitions);
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = Clock::now();
        auto result = calculate();
        const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        timings.push_back(elapsed);
        const double witness = validate(result);
        if (std::abs(witness - expected_witness) >
            1e-10 * std::max(1.0, std::abs(expected_witness))) {
            throw std::runtime_error("Repeated model-reduction result changed");
        }
    }
    return {median(timings), *std::min_element(timings.begin(), timings.end()),
            *std::max_element(timings.begin(), timings.end())};
}

void benchmark_dimension(Eigen::Index n) {
    const Workload workload = make_workload(n);
    const auto validate_factors = [&workload](const DiscreteGramianFactors& factors) {
        const double reach_error =
            (factors.reachability * factors.reachability.transpose() - workload.exact_reachability)
                .stableNorm();
        const double observe_error =
            (factors.observability * factors.observability.transpose() - workload.exact_observability)
                .stableNorm();
        const double scale = std::max(1.0, workload.exact_reachability.stableNorm());
        if (!factors.reachability.allFinite() || !factors.observability.allFinite() ||
            reach_error > 2e-9 * scale || observe_error > 2e-9 * scale) {
            throw std::runtime_error("Gramian factors disagree with the analytic Gramians");
        }
        return factors.reachability.sum() + factors.observability.sum();
    };
    const auto validate_hsv = [&workload](const Vector& hsv) {
        if (hsv.size() != workload.hankel_singular_values.size() || !hsv.allFinite() ||
            (hsv - workload.hankel_singular_values).norm() >
                2e-9 * std::max(1.0, workload.hankel_singular_values.norm())) {
            throw std::runtime_error("Hankel singular values disagree with the analytic reference");
        }
        return hsv.sum();
    };
    const auto validate_reduction = [&workload, n](const BalancedTruncationResult& result) {
        const Vector& hsv = result.hankel_singular_values;
        const double bound = 2.0 * workload.hankel_singular_values.tail(n - workload.order).sum();
        if (result.model.A.rows() != workload.order || result.numerical_rank != n ||
            !hsv.allFinite() ||
            (hsv - workload.hankel_singular_values).norm() >
                2e-9 * std::max(1.0, workload.hankel_singular_values.norm()) ||
            std::abs(result.error_bound - bound) > 2e-10 * std::max(1.0, bound) ||
            std::abs(result.model.sample_time - workload.model.sample_time) != 0.0) {
            throw std::runtime_error("Balanced truncation diagnostics disagree with references");
        }
        for (double frequency : {0.0, 3.0, 20.0, 55.0}) {
            const Complex z = std::exp(Complex(0.0, frequency * workload.model.sample_time));
            ComplexMatrix exact = ComplexMatrix::Zero(n, n);
            for (Eigen::Index i = 0; i < workload.order; ++i) {
                exact(i, i) = workload.gains[i] * workload.gains[i] / (z - workload.poles[i]);
            }
            const double scale = std::max(1.0, exact.stableNorm());
            if ((frequency_response(result.model, frequency) - exact).stableNorm() > 2e-8 * scale) {
                throw std::runtime_error("Reduced transfer response differs from retained channels");
            }
        }
        return result.model.A.sum() + result.model.B.sum() + result.model.C.sum();
    };

    const Timing factors = measure([&] { return discrete_gramian_factors(workload.model); },
                                   validate_factors);
    const Timing hsv = measure([&] { return discrete_hankel_singular_values(workload.model); },
                               validate_hsv);
    const Timing reduction =
        measure([&] { return balanced_truncation(workload.model, workload.order); },
                validate_reduction);
    std::cout << "Discrete balanced truncation, n=" << n << ", order=" << workload.order
              << ", dense ports=" << n << ", median of 9 calls after two warmups\n"
              << std::setprecision(10) << "Gramian factors " << factors.median_ms << " ms ["
              << factors.minimum_ms << ", " << factors.maximum_ms << "]\n"
              << "Hankel singular values " << hsv.median_ms << " ms [" << hsv.minimum_ms << ", "
              << hsv.maximum_ms << "]\n"
              << "Balanced truncation " << reduction.median_ms << " ms ["
              << reduction.minimum_ms << ", " << reduction.maximum_ms << "]\n";
}

void benchmark_narrow(Eigen::Index n, Eigen::Index inputs, Eigen::Index outputs) {
    Matrix rotation = Matrix::Ones(1, 1);
    for (Eigen::Index width = 1; width < n; width *= 2) {
        Matrix doubled(2 * width, 2 * width);
        doubled << rotation, rotation, rotation, -rotation;
        rotation.swap(doubled);
    }
    rotation /= std::sqrt(static_cast<double>(n));
    Vector poles(n);
    Matrix b(n, inputs), c(outputs, n);
    for (Eigen::Index i = 0; i < n; ++i) {
        poles(i) = i < 4 ? 1.0 - std::ldexp(1.0, -11 + static_cast<int>(i))
                         : 0.41 + 0.56 * static_cast<double>(i) / n;
        for (Eigen::Index j = 0; j < inputs; ++j) {
            b(i, j) = 0.2 * std::sin(0.17 * (i + 1) * (j + 2));
        }
        for (Eigen::Index j = 0; j < outputs; ++j) {
            c(j, i) = 0.18 * std::cos(0.13 * (i + 2) * (j + 1));
        }
    }
    const DiscreteStateSpace model{rotation * poles.asDiagonal() * rotation.transpose(),
                                   rotation * b, c * rotation.transpose(),
                                   Matrix::Zero(outputs, inputs), 0.1};
    Matrix reach = b * b.transpose(), observe = c.transpose() * c;
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < n; ++j) {
            const double denominator = (1.0 - poles(i)) + poles(i) * (1.0 - poles(j));
            reach(i, j) /= denominator;
            observe(i, j) /= denominator;
        }
    }
    const auto root = [](const Matrix& gramian) -> Matrix {
        const Eigen::SelfAdjointEigenSolver<Matrix> spectrum(gramian);
        if (spectrum.info() != Eigen::Success || spectrum.eigenvalues().minCoeff() < -1e-10) {
            throw std::runtime_error("Analytic modal Gramian failed its PSD check");
        }
        return spectrum.eigenvectors() *
               spectrum.eigenvalues().cwiseMax(0.0).cwiseSqrt().asDiagonal();
    };
    const Matrix cross = root(observe).transpose() * root(reach);
    const Vector exact_hsv = Eigen::JacobiSVD<Matrix>(cross).singularValues();
    const Matrix exact_reach = rotation * reach * rotation.transpose();
    const Matrix exact_observe = rotation * observe * rotation.transpose();
    constexpr Eigen::Index order = 4;
    const auto check_hsv = [&](const Vector& result) {
        if (result.size() != n || !result.allFinite() ||
            (result - exact_hsv).stableNorm() > 5e-9 * exact_hsv.stableNorm()) {
            throw std::runtime_error("Narrow-port Hankel spectrum missed the modal reference");
        }
        return result.sum();
    };
    const Timing factors = measure([&] { return discrete_gramian_factors(model); },
                                   [&](const DiscreteGramianFactors& result) {
        const auto check = [n](const Matrix& factor, const Matrix& expected) {
            return factor.rows() == n && factor.cols() == n && factor.allFinite() &&
                   (factor * factor.transpose() - expected).stableNorm() <
                       1e-9 * expected.stableNorm();
        };
        if (!check(result.reachability, exact_reach) || !check(result.observability, exact_observe)) {
            throw std::runtime_error("Narrow-port Gramian factors missed the modal reference");
        }
        return result.reachability.squaredNorm() + result.observability.squaredNorm();
    });
    const Timing hsv = measure([&] { return discrete_hankel_singular_values(model); }, check_hsv);
    const Timing reduction = measure([&] { return balanced_truncation(model, order); },
                                     [&](const BalancedTruncationResult& result) {
        const double checksum = check_hsv(result.hankel_singular_values);
        if (std::abs(result.error_bound - 2.0 * exact_hsv.tail(n - order).sum()) > 1e-6 ||
            (result.project * result.lift - Matrix::Identity(order, order)).norm() > 1e-9) {
            throw std::runtime_error("Narrow-port projection or tail-bound check failed");
        }
        for (const double w : {0.0, 0.005, 0.03, 0.1, 0.5, 2.0, 10.0, 25.0}) {
            const auto z = std::exp(Complex(0.0, w * model.sample_time));
            const ComplexMatrix diagonal =
                (z - poles.cast<Complex>().array()).inverse().matrix().asDiagonal();
            const ComplexMatrix exact = c.cast<Complex>() * diagonal * b.cast<Complex>();
            if ((exact - frequency_response(result.model, w)).norm() > result.error_bound + 1e-8) {
                throw std::runtime_error("Narrow-port response exceeds the discarded tail bound");
            }
        }
        return checksum;
    });
    std::cout << "Narrow balanced truncation, n=" << n << ", inputs=" << inputs
              << ", outputs=" << outputs << ", order=" << order << '\n'
              << std::setprecision(10) << "Gramian factors " << factors.median_ms << " ms ["
              << factors.minimum_ms << ", " << factors.maximum_ms << "]\n"
              << "Hankel singular values " << hsv.median_ms << " ms ["
              << hsv.minimum_ms << ", " << hsv.maximum_ms << "]\n"
              << "Balanced truncation " << reduction.median_ms << " ms ["
              << reduction.minimum_ms << ", " << reduction.maximum_ms << "]\n";
}

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct NonnormalWorkload {
    DiscreteStateSpace model;
    Matrix triangular, rotation;
    Vector input_gain, output_gain;
};

NonnormalWorkload make_nonnormal_model(Eigen::Index n) {
    Matrix rotation = Matrix::Ones(1, 1);
    for (Eigen::Index width = 1; width < n; width *= 2) {
        Matrix next(2 * width, 2 * width);
        next << rotation, rotation, rotation, -rotation;
        rotation.swap(next);
    }
    rotation /= std::sqrt(static_cast<double>(n));
    Matrix triangular = Matrix::Zero(n, n);
    for (Eigen::Index i = 0; i < n; ++i) {
        const double magnitude = 0.25 + 0.55 * ((17 * i + 3) % n) / (n - 1.0);
        triangular(i, i) = (i % 3 == 0 ? -1.0 : 1.0) * magnitude;
        for (Eigen::Index j = i + 1; j < n; ++j)
            triangular(i, j) = 0.12 * std::sin(0.31 * (i + 1) * (j + 2)) / (j - i);
    }
    Vector input_gain(n), output_gain(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        input_gain(i) = std::pow(0.97, static_cast<double>(i));
        output_gain(i) = std::pow(0.96, static_cast<double>(i));
    }
    return {{rotation * triangular * rotation.transpose(), rotation * input_gain.asDiagonal(),
             output_gain.asDiagonal() * rotation.transpose(), Matrix::Zero(n, n), 0.1},
            triangular, rotation, input_gain, output_gain};
}

// Solve X = T X T^T + Q by triangular back-substitution, independently
// of the public square-root doubling implementation.
Matrix triangular_lyapunov(const Matrix& t, const Matrix& q) {
    const Eigen::Index n = t.rows();
    Matrix x = Matrix::Zero(n, n), w = Matrix::Zero(n, n);
    for (Eigen::Index i = n; i-- > 0;) {
        for (Eigen::Index j = n; j-- > 0;) {
            double a = 0.0, b = 0.0;
            for (Eigen::Index k = i + 1; k < n; ++k) a += t(i, k) * x(k, j);
            for (Eigen::Index l = j + 1; l < n; ++l) b += w(i, l) * t(j, l);
            x(i, j) = (q(i, j) + t(j, j) * a + b) / (1.0 - t(i, i) * t(j, j));
            w(i, j) = t(i, i) * x(i, j) + a;
        }
    }
    return x;
}

double scaled_residual(const Matrix& lhs, const Matrix& propagated, const Matrix& forcing) {
    return (lhs - propagated - forcing).norm() /
           std::max(1.0, lhs.norm() + propagated.norm() + forcing.norm());
}

std::pair<double, double> validate_factors(const DiscreteStateSpace& model, const DiscreteGramianFactors& factors) {
    const Matrix reach = factors.reachability * factors.reachability.transpose();
    const Matrix observe = factors.observability * factors.observability.transpose();
    const Matrix rp = model.A * reach * model.A.transpose();
    const Matrix op = model.A.transpose() * observe * model.A;
    const double rr = scaled_residual(reach, rp, model.B * model.B.transpose());
    const double ro = scaled_residual(observe, op, model.C.transpose() * model.C);
    require(std::isfinite(rr) && std::isfinite(ro) && rr < 1e-10 && ro < 1e-10,
            "Discrete Lyapunov residual failed");
    return {rr, ro};
}

ComplexMatrix response(const DiscreteStateSpace& model, double angle) {
    const auto z = std::exp(std::complex<double>(0.0, angle));
    ComplexMatrix system = z * ComplexMatrix::Identity(model.A.rows(), model.A.rows());
    system -= model.A.cast<std::complex<double>>();
    Eigen::FullPivLU<ComplexMatrix> lu(system);
    require(lu.isInvertible(), "Frequency response system singular");
    return model.C.cast<std::complex<double>>() * lu.solve(model.B.cast<std::complex<double>>()) +
           model.D.cast<std::complex<double>>();
}

template <typename Calculate>
double time_calls(Calculate calculate) {
    for (int i = 0; i < 2; ++i) calculate();
    std::vector<double> samples;
    for (int i = 0; i < 9; ++i) {
        const auto start = Clock::now();
        calculate();
        samples.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void benchmark_nonnormal(Eigen::Index n) {
    const auto workload = make_nonnormal_model(n);
    const auto& model = workload.model;
    const auto factors = discrete_gramian_factors(model);
    const auto residuals = validate_factors(model, factors);
    const Matrix reach_ref = workload.rotation *
        triangular_lyapunov(workload.triangular, workload.input_gain.array().square().matrix().asDiagonal()) *
        workload.rotation.transpose();
    const Matrix reverse = Matrix::Identity(n, n).rowwise().reverse();
    const Matrix reversed_t = reverse * workload.triangular.transpose() * reverse;
    const Matrix reversed_q = reverse * workload.output_gain.array().square().matrix().asDiagonal() * reverse;
    const Matrix observe_ref = workload.rotation * reverse * triangular_lyapunov(reversed_t, reversed_q) *
                               reverse * workload.rotation.transpose();
    const double reach_error = (factors.reachability * factors.reachability.transpose() - reach_ref).norm() /
                               reach_ref.norm();
    const double observe_error = (factors.observability * factors.observability.transpose() - observe_ref).norm() /
                                 observe_ref.norm();
    require(std::isfinite(reach_error) && std::isfinite(observe_error) && reach_error < 1e-10 &&
                observe_error < 1e-10, "Triangular Lyapunov forward reference failed");
    const Vector hsv = discrete_hankel_singular_values(model);
    require(hsv.size() == n && hsv.allFinite(), "Invalid Hankel spectrum");
    // Choose a resolved gap near the middle; fail rather than splitting a cluster.
    Eigen::Index order = n / 2;
    double best_gap = -1.0;
    for (Eigen::Index i = n / 4; i <= 3 * n / 4; ++i) {
        const double gap = hsv(i - 1) - hsv(i);
        if (gap > best_gap) { best_gap = gap; order = i; }
    }
    const auto result = balanced_truncation(model, order);
    require((result.project * result.lift - Matrix::Identity(order, order)).norm() < 1e-8,
            "Projection lost biorthogonality");
    const auto relative = [](const Matrix& actual, const Matrix& expected) {
        return (actual - expected).norm() / std::max(1.0, expected.norm());
    };
    require(relative(result.model.A, result.project * model.A * result.lift) < 1e-11 &&
                relative(result.model.B, result.project * model.B) < 1e-11 &&
                relative(result.model.C, model.C * result.lift) < 1e-11 &&
                relative(result.model.D, model.D) < 1e-11,
            "Reduced model projection mismatch");
    require(std::abs(result.error_bound - 2.0 * hsv.tail(n - order).sum()) <
                1e-10 * (1.0 + result.error_bound), "Hankel tail bound mismatch");
    double maximum_error = 0.0;
    for (int k = 0; k <= 64; ++k) {
        const double angle = std::acos(-1.0) * k / 64.0;
        const ComplexMatrix error = response(model, angle) - response(result.model, angle);
        const Eigen::JacobiSVD<ComplexMatrix> svd(error);
        maximum_error = std::max(maximum_error, svd.singularValues()(0));
    }
    require(maximum_error <= result.error_bound + 1e-8 * (1.0 + result.error_bound),
            "Sampled transfer error exceeds Hankel tail bound");
    // These are nested public-call totals, not exclusive phase timings.
    double witness = 0.0;
    const double factor_time = time_calls([&] { witness += discrete_gramian_factors(model).reachability.norm(); });
    const double hsv_time = time_calls([&] { witness += discrete_hankel_singular_values(model).sum(); });
    const double reduction_time = time_calls([&] { witness += balanced_truncation(model, order).error_bound; });
    std::cout << "n=" << n << " order=" << order << " factors_ms=" << factor_time
              << " hsv_ms=" << hsv_time << " reduction_ms=" << reduction_time
              << " reach_residual=" << residuals.first << " observe_residual=" << residuals.second
              << " reach_error=" << reach_error << " observe_error=" << observe_error
              << " max_sampled_error=" << maximum_error << " bound=" << result.error_bound
              << " witness=" << witness << '\n';
}
} // namespace

int main(int argc, char** argv) {
    std::cout << std::fixed;
    if (argc == 2 && std::string_view(argv[1]) == "--nonnormal") {
        std::cout << std::scientific << std::setprecision(10);
        for (Eigen::Index n : {16, 32, 64}) benchmark_nonnormal(n);
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--narrow") {
        benchmark_narrow(32, 1, 3);
        benchmark_narrow(64, 2, 4);
        benchmark_narrow(128, 3, 5);
        return 0;
    }
    if (argc != 1) {
        throw std::invalid_argument("Expected no arguments, --narrow, or --nonnormal");
    }
    benchmark_dimension(16);
    benchmark_dimension(32);
    benchmark_dimension(64);
    benchmark_dimension(128);
}
