#include <control_library/anderson_acceleration.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace control_library;

int main() {
    constexpr Eigen::Index n=128;
    // Independent known fixed point; symmetric contraction A constructed
    // from a normalized Hadamard basis and four replicated eigenvalues.
    Matrix Q(1,1);Q(0,0)=1.;
    while(Q.rows()<n) {
        const Eigen::Index d=Q.rows();Matrix next(2*d,2*d);
        next<<Q,Q,Q,-Q;Q=std::move(next);
    }
    Q/=std::sqrt(static_cast<double>(n));
    Vector lambda(n),target(n),initial(n);
    const double modes[]={.94,.97,.99,.995};
    for(Eigen::Index i=0;i<n;++i) {
        lambda(i)=modes[i%4];target(i)=std::sin(.17*(i+1));initial(i)=std::cos(.29*(i+1));
    }
    const Matrix A=Q*lambda.asDiagonal()*Q.transpose();
    AndersonAccelerationOptions base;base.maximum_iterations=10000;
    base.maximum_evaluations=20000;base.residual_tolerance=1e-10;base.history_depth=8;
    const auto run=[&](bool accelerate){
        auto o=base;if(!accelerate)o.history_depth=0;
        std::size_t calls=0;
        const auto map=[&](const Vector& x){++calls;return Vector(target+A*(x-target));};
        auto result=solve_fixed_point_anderson(map,initial,o);
        const Vector actual=target+A*(result.solution-target);
        const double error=(result.solution-target).cwiseAbs().maxCoeff();
        if(!result.complete()||calls!=result.evaluations||
            (actual-result.solution).cwiseAbs().maxCoeff()>o.residual_tolerance||
            !(error<3e-7)|| !(result.map_value-actual).isZero(0.))
            throw std::runtime_error("Fixed-point reference or accuracy failed");
        return result;
    };
    const auto p=run(false),a=run(true);
    std::vector<double> picard,anderson;
    constexpr int batches=7,repeats=5;
    const auto timed=[&](bool accelerate){
        const auto start=std::chrono::steady_clock::now();
        for(int repeat=0;repeat<repeats;++repeat) {
            const auto r=run(accelerate);
            if(r.evaluations!=(accelerate?a.evaluations:p.evaluations))
                throw std::runtime_error("Nonreproducible map count");
        }
        return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/repeats;
    };
    for(int b=0;b<batches;++b) {
        if(b%2==0){picard.push_back(timed(false));anderson.push_back(timed(true));}
        else {anderson.push_back(timed(true));picard.push_back(timed(false));}
    }
    std::sort(picard.begin(),picard.end());std::sort(anderson.begin(),anderson.end());
    std::cout<<std::setprecision(12)
        <<"Picard ms "<<picard[batches/2]<<" calls "<<p.evaluations<<" residual "<<p.scaled_residual_norm
        <<" true_error "<<(p.solution-target).cwiseAbs().maxCoeff()<<'\n'
        <<"Anderson ms "<<anderson[batches/2]<<" calls "<<a.evaluations<<" residual "<<a.scaled_residual_norm
        <<" true_error "<<(a.solution-target).cwiseAbs().maxCoeff()<<" accelerated "<<a.accelerated_steps
        <<" restarts "<<a.restarts<<" rankdef "<<a.rank_deficient_histories<<'\n'
        <<"Elapsed ratio "<<picard[batches/2]/anderson[batches/2]<<" call ratio "
        <<static_cast<double>(p.evaluations)/a.evaluations<<'\n';
}
