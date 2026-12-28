#include <control_library/robust_state_feedback.hpp>

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace control_library;

namespace {

using Clock = std::chrono::steady_clock;

Matrix scalar(double value) { return Matrix::Constant(1,1,value); }

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

double lqr_storage(double a) {
    constexpr double q = 1.0;
    constexpr double r = 0.5;
    const double linear = r * (1.0 - a * a) - q;
    return (-linear + std::sqrt(linear * linear + 4.0 * q * r)) / 2.0;
}

template <typename Solve, typename Validate>
void benchmark_case(const char* label, Eigen::Index dimension, Solve solve, Validate validate) {
    constexpr int batch_size = 8;
    constexpr int repetitions = 9;
    for (int warmup = 0; warmup < 2; ++warmup) {
        std::vector<StateFeedbackDesignResult> results;
        results.reserve(batch_size);
        for (int sample = 0; sample < batch_size; ++sample) {
            results.push_back(solve());
        }
        for (const auto& result : results) {
            validate(result);
        }
    }
    std::vector<double> timings;
    timings.reserve(repetitions);
    int iterations = 0;
    bool iterations_initialized = false;
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        std::vector<StateFeedbackDesignResult> results;
        results.reserve(batch_size);
        const auto start = Clock::now();
        for (int sample = 0; sample < batch_size; ++sample) {
            results.push_back(solve());
        }
        timings.push_back(
            std::chrono::duration<double, std::milli>(Clock::now() - start).count() / batch_size);
        for (const auto& result : results) {
            validate(result);
            if (!iterations_initialized) {
                iterations = result.optimization.iterations;
                iterations_initialized = true;
            } else if (result.optimization.iterations != iterations) {
                throw std::runtime_error("Robust feedback iteration count changed across repeats");
            }
        }
    }
    std::cout << label << ", states=" << dimension << ", median per design from 9 batches of "
              << batch_size << " designs after two warmup batches\n"
              << std::setprecision(10) << "Median " << median(timings) << " ms, range "
              << *std::min_element(timings.begin(), timings.end()) << " to "
              << *std::max_element(timings.begin(), timings.end()) << " ms\n"
              << "Barrier Newton iterations " << iterations << '\n';
}

void benchmark_robust_lq(Eigen::Index states) {
    RobustLqProblem problem;
    problem.state_cost = Matrix::Identity(states, states);
    problem.input_cost = 0.5 * Matrix::Identity(states, states);
    problem.initial_state = Vector::Ones(states);
    Matrix easier_a = Matrix::Zero(states, states);
    Matrix worst_a = Matrix::Zero(states, states);
    for (Eigen::Index i = 0; i < states; ++i) {
        easier_a(i, i) = 1.05 + 0.03 * static_cast<double>(i);
        worst_a(i, i) = easier_a(i, i) + 0.05;
    }
    problem.vertices = {{easier_a, Matrix::Identity(states, states)},
                        {worst_a, Matrix::Identity(states, states)}};
    const FeedbackCertificateSeed seed{Matrix::Identity(states, states),
                                       4.0 * Matrix::Identity(states, states)};

    Vector expected_gain(states);
    double expected_bound = 0.0;
    for (Eigen::Index i = 0; i < states; ++i) {
        const double p = lqr_storage(worst_a(i, i));
        expected_gain(i) = worst_a(i, i) * p / (0.5 + p);
        expected_bound += p;
    }
    Matrix expected_gain_matrix = Matrix::Zero(states, states);
    expected_gain_matrix.diagonal() = expected_gain;
    const auto validate = [&](const StateFeedbackDesignResult& result) {
        const bool scalar_gain_missed =
            states == 1 && (result.gain - expected_gain_matrix).stableNorm() > 2e-3;
        if (!result.complete() || !result.gain.allFinite() || !result.storage.allFinite() ||
            scalar_gain_missed ||
            std::abs(result.performance_bound - expected_bound) > 3e-3) {
            std::cerr << "Robust LQ benchmark states=" << states
                      << ", status=" << static_cast<int>(result.optimization.status)
                      << ", certified=" << result.certified << ", bound="
                      << result.performance_bound << ", expected=" << expected_bound
                      << ", gain error=" << (result.gain - expected_gain_matrix).norm()
                      << ", message=" << result.optimization.message << '\n';
            throw std::runtime_error(
                "Guaranteed-cost design missed its decoupled Riccati reference");
        }
        const Matrix cost = problem.state_cost +
                            result.gain.transpose() * problem.input_cost * result.gain;
        for (const auto& vertex : problem.vertices) {
            const Matrix loop = vertex.A - vertex.B * result.gain;
            const Matrix slack = result.storage - loop.transpose() * result.storage * loop - cost;
            const Eigen::SelfAdjointEigenSolver<Matrix> spectrum(slack, Eigen::EigenvaluesOnly);
            if (spectrum.info() != Eigen::Success || spectrum.eigenvalues().minCoeff() <= 0.0) {
                throw std::runtime_error("Guaranteed-cost physical dissipation check failed");
            }
        }
    };
    SemidefiniteProgramOptions options;
    options.duality_gap_tolerance = 1e-4;
    const auto solve = [&] { return design_robust_lq(problem, seed, options); };
    benchmark_case("Guaranteed-cost robust LQ", states, solve, validate);
}

void benchmark_h_infinity(Eigen::Index states) {
    HInfinityVertex vertex;
    vertex.A = Matrix::Zero(states, states);
    for (Eigen::Index i = 0; i < states; ++i) {
        vertex.A(i, i) = 0.55 + 0.05 * static_cast<double>(i);
    }
    vertex.B_control = Matrix::Identity(states, states);
    vertex.B_disturbance = Matrix::Identity(states, states);
    vertex.C_performance = Matrix::Identity(states, states);
    vertex.D_control = Matrix::Zero(states, states);
    vertex.D_disturbance = Matrix::Zero(states, states);
    const FeedbackCertificateSeed seed{0.3 * Matrix::Identity(states, states),
                                       2.0 * Matrix::Identity(states, states)};

    const auto validate = [&](const StateFeedbackDesignResult& result) {
        if (!result.complete() || !result.gain.allFinite() || !result.storage.allFinite() ||
            (result.gain - vertex.A).stableNorm() > 2e-3 ||
            std::abs(result.performance_bound - 1.0) > 2e-4) {
            throw std::runtime_error("H-infinity design missed its deadbeat unit-gain reference");
        }
        Matrix limit = Matrix::Zero(2 * states, 2 * states);
        limit.topLeftCorner(states, states) = result.storage;
        limit.bottomRightCorner(states, states) =
            result.performance_bound * result.performance_bound * Matrix::Identity(states, states);
        Matrix loop(states, 2 * states);
        loop << vertex.A - result.gain, vertex.B_disturbance;
        Matrix performance = Matrix::Zero(states, 2 * states);
        performance.leftCols(states).setIdentity();
        const Matrix slack = limit - loop.transpose() * result.storage * loop -
                             performance.transpose() * performance;
        const Eigen::SelfAdjointEigenSolver<Matrix> spectrum(slack, Eigen::EigenvaluesOnly);
        if (spectrum.info() != Eigen::Success || spectrum.eigenvalues().minCoeff() <= 0.0) {
            throw std::runtime_error("H-infinity physical bounded-real check failed");
        }
    };
    SemidefiniteProgramOptions options;
    options.duality_gap_tolerance = 1e-4;
    const auto solve = [&] {
        return design_h_infinity_state_feedback({vertex}, seed, 3.0, options);
    };
    benchmark_case("H-infinity state feedback", states, solve, validate);
}

double minimum_eigenvalue(const Matrix& matrix) {
    const Eigen::SelfAdjointEigenSolver<Matrix> eigen(0.5 * (matrix + matrix.transpose()),
                                                      Eigen::EigenvaluesOnly);
    if (eigen.info() != Eigen::Success || !eigen.eigenvalues().allFinite())
        throw std::runtime_error("Physical certificate eigensolve failed");
    return eigen.eigenvalues().minCoeff();
}

void benchmark_coupled(Eigen::Index n, bool hinfinity) {
    const Matrix identity = Matrix::Identity(n, n);
    Matrix a1 = 0.4 * identity, a2 = 0.3 * identity;
    a1(0, 1) = 0.15; a2(1, 0) = -0.12;
    if (n == 3) { a1(1, 2) = -0.08; a2(2, 0) = 0.07; }
    if ((a1 * a2 - a2 * a1).norm() < 1e-4)
        throw std::runtime_error("Coupled vertices unexpectedly commute");
    const Matrix seed_p = (hinfinity ? 2.0 : 4.0) * identity;
    const FeedbackCertificateSeed seed{Matrix::Zero(n, n), seed_p};
    const Vector initial = Vector::LinSpaced(n, -0.5, 1.0);
    const auto physical_slack = [&](const Matrix& a, const Matrix& gain, const Matrix& storage,
                                    double bound) -> Matrix {
        const Matrix loop = a - gain;
        if (!hinfinity)
            return storage - loop.transpose() * storage * loop - identity -
                   0.5 * gain.transpose() * gain;
        Matrix limit = Matrix::Zero(2 * n, 2 * n);
        limit.topLeftCorner(n, n) = storage;
        limit.bottomRightCorner(n, n) = bound * bound * identity;
        Matrix dynamics(n, 2 * n), output = Matrix::Zero(n, 2 * n);
        dynamics << loop, identity;
        output.leftCols(n) = identity;
        return limit - dynamics.transpose() * storage * dynamics - output.transpose() * output;
    };
    for (double mix : {0.0, 0.25, 0.5, 0.75, 1.0}) {
        const Matrix a = mix * a1 + (1.0 - mix) * a2;
        if (minimum_eigenvalue(physical_slack(a, seed.gain, seed.storage, 3.0)) <= 1e-6)
            throw std::runtime_error("Coupled seed is not strictly feasible");
    }
    RobustLqProblem lq{{{a1, identity}, {a2, identity}}, identity, 0.5 * identity, initial};
    const auto make_vertex = [&](const Matrix& a) {
        return HInfinityVertex{a, identity, identity, identity, Matrix::Zero(n, n), Matrix::Zero(n, n)};
    };
    const std::vector<HInfinityVertex> vertices{make_vertex(a1), make_vertex(a2)};
    SemidefiniteProgramOptions options;
    options.duality_gap_tolerance = 1e-4;
    const auto solve = [&] {
        return hinfinity ? design_h_infinity_state_feedback(vertices, seed, 3.0, options)
                         : design_robust_lq(lq, seed, options);
    };
    const auto validate = [&](const StateFeedbackDesignResult& result) {
        if (!result.complete() || !result.gain.allFinite() || !result.storage.allFinite() ||
            !std::isfinite(result.performance_bound) ||
            (result.storage - result.storage.transpose()).norm() > 1e-10 * (1.0 + result.storage.norm()) ||
            minimum_eigenvalue(result.storage) <= 0.0 ||
            result.optimization.barrier_gap_bound > options.duality_gap_tolerance)
            throw std::runtime_error("Coupled design failed status or storage checks");
        if (!hinfinity && result.performance_bound + 1e-10 < initial.dot(result.storage * initial))
            throw std::runtime_error("Coupled LQ bound is below physical storage");
        for (double mix : {0.0, 0.25, 0.5, 0.75, 1.0}) {
            const Matrix a = mix * a1 + (1.0 - mix) * a2;
            if (minimum_eigenvalue(physical_slack(a, result.gain, result.storage,
                                                  result.performance_bound)) <= 0.0)
                throw std::runtime_error("Coupled physical dissipation check failed");
        }
    };
    validate(solve());
    std::vector<double> times;
    StateFeedbackDesignResult result;
    for (int repeat = 0; repeat < 5; ++repeat) {
        const auto start = Clock::now();
        result = solve();
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        validate(result);
    }
    std::cout << "Coupled " << (hinfinity ? "H-infinity" : "LQ") << ", states=" << n
              << ", median ms=" << median(times) << ", status="
              << static_cast<int>(result.optimization.status) << ", iterations="
              << result.optimization.iterations << ", gap=" << result.optimization.barrier_gap_bound
              << ", objective=" << result.performance_bound << '\n';
}

void benchmark_continuous(int vertices_count, int method, bool automatic) {
    const Matrix C = (Matrix(2, 1) << 1.0, 0.0).finished();
    const Matrix Du = (Matrix(2, 1) << 0.0, 1.0).finished();
    const Matrix zero = Matrix::Zero(2, 1);
    std::vector<StateFeedbackVertex> lq_vertices{{scalar(.5),scalar(1)}};
    std::vector<HInfinityVertex> h2_vertices{{scalar(-1),scalar(1),scalar(1),C,Du,zero}};
    if (vertices_count == 2) {
        lq_vertices.push_back({scalar(.25),scalar(1)});
        h2_vertices.push_back({scalar(-1.5),scalar(1),scalar(1),C,Du,zero});
    }
    Matrix Cinf(3,1), Dinf(3,1), Winf(3,1);
    Cinf << 1,0,0; Dinf << 0,1,0; Winf << 0,0,.5;
    std::vector<HInfinityVertex> hinf_vertices{{scalar(-1),scalar(1),scalar(1),Cinf,Dinf,Winf}};
    if (vertices_count == 2)
        hinf_vertices.push_back({scalar(-1.5),scalar(1),scalar(1),Cinf,Dinf,Winf});
    const RobustLqProblem lq{lq_vertices,scalar(1),scalar(1),Vector::Ones(1)};
    SemidefiniteProgramOptions options;
    options.duality_gap_tolerance = 1e-4;
    const auto solve = [&]() {
        if (method == 0)
            return automatic ? design_continuous_robust_lq(lq,options)
                             : design_continuous_robust_lq(lq,{scalar(2),scalar(4)},options);
        if (method == 1)
            return automatic ? design_continuous_h_infinity_state_feedback(hinf_vertices,options)
                             : design_continuous_h_infinity_state_feedback(hinf_vertices,{scalar(.5),scalar(2)},3.,options);
        return automatic ? design_continuous_h2_state_feedback(h2_vertices,options)
                         : design_continuous_h2_state_feedback(h2_vertices,{scalar(0),scalar(1)},options);
    };
    const auto validate = [&](const StateFeedbackDesignResult& r) {
        if (!r.complete() || r.gain.rows()!=1 || r.gain.cols()!=1 || r.storage.rows()!=1 ||
            !r.gain.allFinite() || !r.storage.allFinite() || !(r.storage(0,0)>0) ||
            !std::isfinite(r.performance_bound) ||
            (automatic != r.initialization.has_value()))
            throw std::runtime_error("Continuous robust design status or initialization failed");
        const double k=r.gain(0,0), storage=r.storage(0,0);
        if (method==0) {
            const double optimum=.5+std::sqrt(1.25);
            if (std::abs(k-optimum)>.02 || std::abs(r.performance_bound-optimum)>.002 ||
                r.performance_bound+1e-10<storage)
                throw std::runtime_error("Continuous LQ differs from scalar CARE reference");
            for (double a : {.25,.375,.5}) {
                const double closed=a-k, cost=1+k*k;
                if (!(closed<0 && -2*storage*closed-cost>0 &&
                      r.performance_bound+1e-10>=cost/(-2*closed)))
                    throw std::runtime_error("Continuous LQ physical dissipation failed");
            }
        } else if (method==1) {
            const double gamma=r.performance_bound;
            if (std::abs(k-1)>.02 || std::abs(gamma-std::sqrt(.75))>.002)
                throw std::runtime_error("Continuous H-infinity scalar reference failed");
            for (double a : {-1.,-1.25,-1.5}) {
                const double closed=a-k, s11=-2*storage*closed-1-k*k, s22=gamma*gamma-.25;
                if (!(closed<0 && s11>0 && s22>0 && s11*s22-storage*storage>0 &&
                      gamma+1e-10>=std::sqrt((1+k*k)/(closed*closed)+.25)))
                    throw std::runtime_error("Continuous H-infinity physical certificate failed");
            }
        } else {
            const double optimum=std::sqrt(2.)-1., gramian=1./storage;
            if (std::abs(k-optimum)>.02 || std::abs(r.optimization.objective-optimum)>.002)
                throw std::runtime_error("Continuous H2 scalar reference failed");
            for (double a : {-1.,-1.25,-1.5}) {
                const double closed=a-k;
                if (!(closed<0 && -2*closed*gramian>1 &&
                      r.performance_bound*r.performance_bound+1e-10 >= (1+k*k)/(-2*closed)))
                    throw std::runtime_error("Continuous H2 physical Gramian check failed");
            }
        }
    };
    validate(solve());
    std::vector<double> times;
    StateFeedbackDesignResult result;
    double checksum=0;
    for (int repeat=0;repeat<5;++repeat) {
        const auto start=Clock::now();
        result=solve();
        times.push_back(std::chrono::duration<double,std::milli>(Clock::now()-start).count());
        validate(result);
        checksum+=result.gain(0,0)+result.performance_bound;
    }
    std::cout << "continuous,method=" << (method==0?"lq":method==1?"hinf":"h2")
              << ",vertices=" << vertices_count << ",initialization=" << (automatic?"phase1":"supplied")
              << ",repeats=5,median_ms=" << median(times)
              << ",min_ms=" << *std::min_element(times.begin(),times.end())
              << ",max_ms=" << *std::max_element(times.begin(),times.end())
              << ",iterations=" << result.optimization.iterations
              << ",phase1_iterations=" << (result.initialization?result.initialization->iterations:0)
              << ",phase1_status=" << (result.initialization?static_cast<int>(result.initialization->status):-1)
              << ",gap=" << result.optimization.barrier_gap_bound << ",gain=" << result.gain(0,0)
              << ",bound=" << result.performance_bound << ",checksum=" << checksum << '\n';
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--continuous") {
        std::cout << std::scientific << std::setprecision(9);
        for (int vertices : {1,2})
            for (int method : {0,1,2})
                for (bool automatic : {false,true}) benchmark_continuous(vertices,method,automatic);
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--coupled") {
        for (Eigen::Index states : {Eigen::Index{2}, Eigen::Index{3}}) {
            benchmark_coupled(states, false);
            benchmark_coupled(states, true);
        }
        return 0;
    }
    if (argc != 1) throw std::invalid_argument("Expected no arguments, --coupled, or --continuous");
    for (Eigen::Index states : {Eigen::Index{1}, Eigen::Index{2}, Eigen::Index{3}}) {
        benchmark_robust_lq(states);
        benchmark_h_infinity(states);
    }
}
