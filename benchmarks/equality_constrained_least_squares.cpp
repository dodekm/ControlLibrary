#include <control_library/equality_constrained_least_squares.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

using namespace control_library;
int main() {
    constexpr Eigen::Index n=48, p=12, rows=160;
    constexpr int repetitions=4, trials=7;
    Matrix A(2*rows,n), C(p,n);
    Vector x(n), b(2*rows);
    std::mt19937_64 generator(0x500dULL);
    std::uniform_real_distribution<double> random(-1.,1.);
    for (Eigen::Index j=0;j<n;++j) x(j)=random(generator);
    for (Eigen::Index i=0;i<rows;++i) {
        for (Eigen::Index j=0;j<n;++j) A(2*i,j)=random(generator);
        A.row(2*i+1)=A.row(2*i);
        const double center=A.row(2*i).dot(x), noise=.1*random(generator);
        b(2*i)=center+noise; b(2*i+1)=center-noise;
    }
    for (Eigen::Index j=0;j<n;++j) for (Eigen::Index i=0;i<p;++i) C(i,j)=random(generator);
    const Vector d=C*x;
    const auto run=[&](){return solve_equality_constrained_least_squares(A,b,C,d);};
    double error=0., feasibility=0., stationarity=0.;
    const auto check=[&](const EqualityConstrainedLeastSquaresResult& fit) {
        if (!fit.complete()||fit.constraint_rank!=p||fit.reduced_rank!=n-p||!fit.numerically_unique||
            (fit.coefficients-x).stableNorm()>1e-10||fit.relative_feasibility>1e-10||
            fit.relative_stationarity>1e-10) {
            std::cerr << "Equality least-squares fixture failed: " << fit.message << '\n'; std::exit(1);
        }
        error=std::max(error,(fit.coefficients-x).stableNorm());
        feasibility=std::max(feasibility,fit.relative_feasibility);
        stationarity=std::max(stationarity,fit.relative_stationarity);
    };
    check(run());
    std::vector<double> milliseconds;
    for (int trial=0;trial<trials;++trial) {
        const auto start=std::chrono::steady_clock::now();
        for (int i=0;i<repetitions;++i) check(run());
        const auto stop=std::chrono::steady_clock::now();
        milliseconds.push_back(std::chrono::duration<double,std::milli>(stop-start).count()/repetitions);
    }
    std::sort(milliseconds.begin(),milliseconds.end());
    std::cout << std::setprecision(9) << "equality-ls n=" << n << " equality_rows=" << p
              << " observation_rows=" << 2*rows << " median_ms_per_solve=" << milliseconds[trials/2]
              << " max_x_error=" << error << " feasibility=" << feasibility
              << " stationarity=" << stationarity << '\n';
}
