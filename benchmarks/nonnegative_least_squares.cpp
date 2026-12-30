#include <control_library/nonnegative_least_squares.hpp>

#include <Eigen/Core>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

using namespace control_library;
int main() {
    constexpr Eigen::Index n=48;
    constexpr int repetitions=4,trials=7;
    std::mt19937_64 random(0xb24e1ULL);
    std::uniform_real_distribution<double> value(-.15,.15);
    Matrix A=Matrix::Identity(n,n);Vector x(n),g(n);
    for(Eigen::Index i=0;i<n;++i) {
        for(Eigen::Index j=i+1;j<n;++j)A(i,j)=value(random);
        x(i)=i%3==0?.5+std::abs(value(random)):0.;
        g(i)=x(i)==0.?.125+std::abs(value(random)):0.;
    }
    const Vector r=A.transpose().triangularView<Eigen::Lower>().solve(g);
    const Vector b=A*x-r;
    NonnegativeLeastSquaresOptions cold,warm;
    // Same support as a nearby fitting problem, but not the target optimum.
    warm.initial=.9*x;
    const auto run=[&](const NonnegativeLeastSquaresOptions& options){return solve_nonnegative_least_squares(A,b,options);};
    struct Evidence{int solves{},factorizations{},activations{};double error{},kkt{};};
    const auto check=[&](const NonnegativeLeastSquaresResult& fit,Evidence& evidence){
        if(!fit.complete()||fit.support_size!=16||(fit.coefficients-x).stableNorm()>1e-10||
           (fit.residual-r).stableNorm()>1e-10||fit.relative_kkt>1e-10){
            std::cerr<<"NNLS analytic benchmark failed: "<<fit.message<<'\n';std::exit(1);
        }
        evidence.solves=fit.passive_solves;evidence.factorizations=fit.factorizations;
        evidence.activations=fit.activations;evidence.error=std::max(evidence.error,(fit.coefficients-x).stableNorm());
        evidence.kkt=std::max(evidence.kkt,fit.relative_kkt);
    };
    Evidence c,w;
    check(run(cold),c);check(run(warm),w);
    const auto time=[&](const NonnegativeLeastSquaresOptions& options,Evidence& e){
        const auto start=std::chrono::steady_clock::now();
        for(int i=0;i<repetitions;++i)check(run(options),e);
        const auto finish=std::chrono::steady_clock::now();
        return std::chrono::duration<double,std::milli>(finish-start).count()/repetitions;
    };
    std::vector<double> ct,wt;
    for(int trial=0;trial<trials;++trial) {
        if(trial%2==0){ct.push_back(time(cold,c));wt.push_back(time(warm,w));}
        else{wt.push_back(time(warm,w));ct.push_back(time(cold,c));}
    }
    std::sort(ct.begin(),ct.end());std::sort(wt.begin(),wt.end());
    std::cout<<std::setprecision(9)<<"NNLS n="<<n<<" support=16 cold_ms="<<ct[trials/2]
             <<" warm_ms="<<wt[trials/2]<<" cold_solves="<<c.solves<<" warm_solves="<<w.solves
             <<" cold_svd="<<c.factorizations<<" warm_svd="<<w.factorizations
             <<" cold_activations="<<c.activations<<" warm_activations="<<w.activations
             <<" x_error="<<std::max(c.error,w.error)<<" kkt="<<std::max(c.kkt,w.kkt)<<'\n';
}
