#include <control_library/control_library.hpp>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>
using namespace control_library;

int main() {
    std::cout << std::setprecision(17);
    for (int k = 0; k < 24; ++k) {
        const int n = 17 + 4 * k;
        Vector diagonal(n), w(n), rhs(n);
        for (int i = 0; i < n; ++i) {
            w(i) = std::ldexp(1.0, (i + k) % 9 - 4);
            diagonal(i) = 2.3 + 0.02 * ((i + 2 * k) % 23);
            rhs(i) = w(i) * ((i * 19 + k * 11) % 41 - 20) / 13.0;
        }
        const KrylovOperator op = [&](const Vector& in, Vector& out) {
            for (int i = 0; i < n; ++i) {
                double y = diagonal(i) * w(i) * in(i);
                if (i > 0) y -= 0.45 * w(i - 1) * in(i - 1);
                if (i + 1 < n) y -= 0.45 * w(i + 1) * in(i + 1);
                out(i) = w(i) * y;
            }
        };
        ConjugateGradientOptions options;
        options.relative_tolerance = 1e-11;
        options.maximum_iterations = 200;
        options.inverse_preconditioner = [&](const Vector& in, Vector& out) {
            out.array() = in.array() / (diagonal.array() * w.array().square());
        };
        const auto result = conjugate_gradient(op, rhs, options);
        std::cout << "G " << k << ' ' << result.complete() << ' ' << result.iterations
                  << ' ' << result.residual_norm << ' ';
        for (int i = 0; i < n; ++i) std::cout << result.solution(i) << ' ';
        std::cout << '\n';
    }
    for (int k = 0; k < 16; ++k) {
        Matrix A(3, 3), B(3, 2), C(2, 3);
        A << .45+.02*k, .12, -.04, 0., .62+.01*k, .15, 0., 0., .79-.01*k;
        B << 1., .3, -.25, .6, .18+.03*k, .1;
        C << .90, .15+.01*k, .45, .36, -.20, .53;
        const DiscreteStateSpace model{A,B,C,Matrix::Zero(2,2),1.0};
        const auto result = balanced_truncation(model,2);
        std::cout << "M " << k << ' ' << result.error_bound << ' '
                  << result.hankel_singular_values.transpose() << '\n';
    }
    constexpr int n = 8;
    for (int k = 0; k < 20; ++k) {
        std::vector<EstimatorResult> online;
        std::vector<RtsInterval> intervals;
        double mu = .12, v = .7;
        for (int i = 0; i < n; ++i) {
            if (i > 0) {
                const double a = .6 + .025*i + .01*(k % 3);
                const double q = .05 + .02*(i % 4);
                const double off = .1*(i % 3) - .08;
                intervals.push_back({Matrix::Constant(1,1,a), Matrix::Constant(1,1,q),
                                     Vector::Constant(1,off)});
                mu = a*mu+off;
                v = a*a*v+q;
            }
            const double noise = .2 + .05*((i+k)%3);
            const double m = ((i*11+k*7)%29-14)/9.;
            const double gain = v/(v+noise);
            mu += gain*(m-mu);
            v = (1-gain)*(1-gain)*v+gain*gain*noise;
            online.push_back({Vector::Constant(1,mu), Matrix::Constant(1,1,v)});
        }
        const auto result = smooth_rts(online, intervals);
        std::cout << "S " << k << ' ' << result.complete() << ' ';
        for (const auto& estimate : result.smoothed)
            std::cout << estimate.state(0) << ' ' << estimate.covariance(0,0) << ' ';
        for (const auto& cov : result.lag_one_covariances) std::cout << cov(0,0) << ' ';
        std::cout << '\n';
    }
}
