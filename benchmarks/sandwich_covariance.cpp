#include <control_library/sandwich_covariance.hpp>
#include <Eigen/Cholesky>
#include <Eigen/QR>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace control_library;
int main(){
    constexpr Eigen::Index rows=4096,p=16,lag=256;
    Matrix J(rows,p);Vector y(rows);
    for(Eigen::Index i=0;i<rows;++i){
        const double t=static_cast<double>(i+1)/rows;
        y(i)=(.2+.8*t)*std::sin(.041*i)+.1*std::cos(.013*i)+.05*std::sin(.57*i);
        for(Eigen::Index j=0;j<p;++j)J(i,j)=std::sin(3.14159265358979323846*t*(j+1))+.07*std::cos(.027*(i+3)*(j+1));
    }
    const Vector r=y-J*J.colPivHouseholderQr().solve(y);
    SandwichCovarianceOptions o;o.kind=SandwichCovarianceKind::bartlett_hac;o.maximum_lag=lag;
    // Independent ordinary-range direct lag reference. Normal equations are
    // used ONLY in this well-conditioned reference, not production.
    const auto direct=[&](){
        const Matrix H=J.transpose()*J;
        Matrix score=H.ldlt().solve(J.transpose()).transpose();
        score.array().colwise()*=r.array();
        Matrix C=score.transpose()*score;
        for(Eigen::Index l=1;l<=lag;++l){const Matrix cross=score.bottomRows(rows-l).transpose()*score.topRows(rows-l);
            C+=(1.-static_cast<double>(l)/(lag+1))*(cross+cross.transpose());}
        return C;
    };
    const Matrix expected=direct();
    const auto eval=[&](){const auto z=estimate_sandwich_covariance(J,r,o);
        if(!z.complete()||!z.covariance_representable||!z.standard_errors_representable||z.rank!=p||
            (z.covariance-expected).cwiseAbs().maxCoeff()>1e-11||
            (z.standard_errors-expected.diagonal().cwiseSqrt()).cwiseAbs().maxCoeff()>1e-10)
            throw std::runtime_error("Bartlett covariance benchmark reference mismatch");
        return z;};
    const auto result=eval();constexpr int batches=7;std::vector<double> rolling_times,direct_times;
    const auto time=[&](bool rolling){const auto begin=std::chrono::steady_clock::now();
        if(rolling){const auto v=eval();if(v.guarded_gram_pairs!=result.guarded_gram_pairs||v.exact_gram_pairs!=result.exact_gram_pairs)
            throw std::runtime_error("Changed covariance route");}
        else{const auto v=direct();if((v-expected).cwiseAbs().maxCoeff()>1e-12)throw std::runtime_error("Changed direct reference");}
        return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();};
    for(int k=0;k<batches;++k){if(k%2==0){rolling_times.push_back(time(true));direct_times.push_back(time(false));}
        else{direct_times.push_back(time(false));rolling_times.push_back(time(true));}}
    std::sort(rolling_times.begin(),rolling_times.end());std::sort(direct_times.begin(),direct_times.end());
    std::cout<<std::setprecision(12)<<"Rolling ms "<<rolling_times[batches/2]<<" Direct lag ms "<<direct_times[batches/2]
        <<" ratio "<<direct_times[batches/2]/rolling_times[batches/2]
        <<" windows "<<result.score_windows<<" guarded/exact pairs "<<result.guarded_gram_pairs<<'/'<<result.exact_gram_pairs
        <<" covariance error "<<(result.covariance-expected).cwiseAbs().maxCoeff()
        <<" SE error "<<(result.standard_errors-expected.diagonal().cwiseSqrt()).cwiseAbs().maxCoeff()
        <<" checksum "<<result.covariance.trace()<<'\n';
}
