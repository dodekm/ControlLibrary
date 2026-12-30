#include <control_library/nonlinear_system_newton.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace control_library;

namespace {
Matrix rotated(Eigen::Index n, int seed) {
    Matrix Q = Matrix::Identity(n, n);
    for (Eigen::Index i = 0; i < 3*n; ++i) {
        const Eigen::Index a = i % n;
        Eigen::Index b = (i + 1 + seed % static_cast<int>(n-1)) % n;
        if (a == b) b = (b+1) % n;
        const double angle = .017 * static_cast<double>(i+1) * static_cast<double>(seed+3);
        const double c = std::cos(angle), s = std::sin(angle);
        const Vector qa = Q.col(a), qb = Q.col(b);
        Q.col(a) = c*qa + s*qb;
        Q.col(b) = -s*qa + c*qb;
    }
    return Q;
}

struct Batch {
    double milliseconds{};
    std::size_t calls{}, iterations{}, factorizations{};
    double worst_residual{}, worst_root_error{};
};

Batch measure(const std::function<ValueJacobian(const Vector&)>& equations, const Vector& initial,
              const Vector& target, bool force_svd, std::size_t repetitions) {
    NonlinearSystemNewtonOptions options;
    options.force_svd = force_svd;
    Batch batch;
    const auto beginning = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < repetitions; ++i) {
        const auto result = solve_nonlinear_system_newton(equations, initial, options);
        const double error = (result.solution-target).norm();
        if (!result.complete() || error > 1e-9 || result.scaled_residual_norm > 1e-10 ||
            (force_svd ? result.qr_factorizations != 0 : result.svd_factorizations != 0)) {
            throw std::runtime_error("Paired Newton benchmark failed analytical root or route check");
        }
        batch.calls += result.evaluations;
        batch.iterations += result.iterations;
        batch.factorizations += result.qr_factorizations + result.svd_factorizations;
        batch.worst_residual = std::max(batch.worst_residual, result.scaled_residual_norm);
        batch.worst_root_error = std::max(batch.worst_root_error, error);
    }
    batch.milliseconds = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now()-beginning).count() / static_cast<double>(repetitions);
    if (batch.calls % repetitions || batch.iterations % repetitions || batch.factorizations % repetitions) {
        throw std::runtime_error("Identical benchmark inputs yielded unequal work counts");
    }
    batch.calls /= repetitions;
    batch.iterations /= repetitions;
    batch.factorizations /= repetitions;
    return batch;
}
}

int main() {
    constexpr Eigen::Index dimension=64;
    const Matrix Q=rotated(dimension,31), R=rotated(dimension,45);
    Vector d(dimension),target(dimension),initial(dimension);
    for (Eigen::Index i=0;i<dimension;++i) {
        const double index=static_cast<double>(i);
        d(i)=1.+.05*index;
        target(i)=std::sin(.1*index);
        initial(i)=3.*std::cos(.07*index);
    }
    const auto equations=[&](const Vector& x) {
        const Vector z=R.transpose()*(x-target);
        const Vector f=d.cwiseProduct((z.array()+.1*z.array().cube()).matrix());
        const Vector jd=d.cwiseProduct((1.+.3*z.array().square()).matrix());
        return ValueJacobian{Vector(Q*f),Matrix(Q*jd.asDiagonal()*R.transpose())};
    };
    constexpr std::size_t batches=7,repetitions=8;
    measure(equations,initial,target,false,2);
    measure(equations,initial,target,true,2);
    std::vector<double> qr_times,svd_times;
    Batch qr,svd;
    for (std::size_t i=0;i<batches;++i) {
        if (i%2==0) {
            qr=measure(equations,initial,target,false,repetitions);
            svd=measure(equations,initial,target,true,repetitions);
        } else {
            svd=measure(equations,initial,target,true,repetitions);
            qr=measure(equations,initial,target,false,repetitions);
        }
        qr_times.push_back(qr.milliseconds);
        svd_times.push_back(svd.milliseconds);
    }
    std::sort(qr_times.begin(),qr_times.end());
    std::sort(svd_times.begin(),svd_times.end());
    std::cout << "n=" << dimension << ", batches=" << batches << ", solves_per_batch=" << repetitions
              << '\n';
    std::cout << "QR median_ms=" << qr_times[batches/2] << ", range=" << qr_times.front() << ".." << qr_times.back()
              << ", residual=" << qr.worst_residual << ", root_error=" << qr.worst_root_error
              << ", calls=" << qr.calls << ", iterations=" << qr.iterations
              << ", factorizations=" << qr.factorizations << '\n';
    std::cout << "SVD median_ms=" << svd_times[batches/2] << ", range=" << svd_times.front() << ".." << svd_times.back()
              << ", residual=" << svd.worst_residual << ", root_error=" << svd.worst_root_error
              << ", calls=" << svd.calls << ", iterations=" << svd.iterations
              << ", factorizations=" << svd.factorizations << '\n';
    std::cout << "SVD/QR median ratio=" << svd_times[batches/2]/qr_times[batches/2] << '\n';
}
