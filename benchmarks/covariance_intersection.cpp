#include <control_library/covariance_intersection.hpp>
#include <Eigen/Cholesky>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace control_library;
int main() {
    for(const Eigen::Index n:{4,16,32}) {
        Matrix p=Matrix::Identity(n,n),q=p;
        Vector x(n),y(n);
        for(Eigen::Index i=0;i<n;++i){p(i,i)=.3+.06*static_cast<double>(i+1);q(i,i)=.3+.06*static_cast<double>(n-i);x(i)=std::sin(.1*static_cast<double>(i));y(i)=std::cos(.2*static_cast<double>(i));}
        p.array()+=.02;q.array()+=.03;
        const Matrix eye=Matrix::Identity(n,n),ip=p.llt().solve(eye),iq=q.llt().solve(eye);
        CovarianceIntersectionOptions options;options.criterion=CovarianceIntersectionCriterion::fixed_weight;options.first_weight=.37;
        const Matrix oracle=(.37*ip+.63*iq).llt().solve(eye);
        const Vector truth=oracle*(.37*ip*x+.63*iq*y);
        std::vector<double> times;
        for(int repeat=0;repeat<12;++repeat) {
            const auto start=std::chrono::steady_clock::now();
            const auto r=covariance_intersection(x,p,y,q,options);
            const double elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            if(!r.complete()||!r.covariance.isApprox(oracle,1e-11)||!r.state.isApprox(truth,1e-11))throw std::runtime_error("CI benchmark independent reference mismatch");
            if(repeat>=3) times.push_back(elapsed);
        }
        std::sort(times.begin(),times.end());
        const auto start=std::chrono::steady_clock::now();
        const auto optimized=covariance_intersection(x,p,y,q);
        const double elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        if(!optimized.complete())throw std::runtime_error("CI optimized benchmark failed");
        std::cout<<n<<" states: fixed median "<<times[times.size()/2]<<" ms; logdet search "<<elapsed<<" ms ("<<optimized.evaluations<<" evaluations)\n";
    }
}
