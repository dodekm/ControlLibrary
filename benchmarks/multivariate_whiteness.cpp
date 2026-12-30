#include <control_library/multivariate_whiteness.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

using namespace control_library;
int main(){
    constexpr Eigen::Index n=6144,d=6,h=768;
    constexpr int trials=5;
    Matrix residuals(n,d);std::mt19937_64 random(0xb26dULL);
    std::uniform_real_distribution<double> value(-1.,1.);
    for(Eigen::Index j=0;j<d;++j){
        double previous=0.;
        for(Eigen::Index i=0;i<n;++i){previous=.25*previous+value(random);residuals(i,j)=previous;}
        if(j>0)residuals.col(j)+=.3*residuals.col(j-1);
    }
    MultivariateWhitenessOptions direct;direct.maximum_lag=h;direct.compute_asymptotic_tail=false;
    direct.correlation_method=ResidualCorrelationMethod::direct;
    auto accelerated=direct;accelerated.correlation_method=ResidualCorrelationMethod::fft;
    const auto reference=analyze_multivariate_whiteness(residuals,direct);
    if(!reference.complete()||reference.covariance_rank!=d)std::exit(1);
    double max_lag_difference=0.,max_q_difference=0.;
    const auto check=[&](const MultivariateWhitenessResult& fit,bool fft){
        if(!fit.complete()||fit.covariance_rank!=d||fit.used_fft_whitened!=fft||fit.used_fft_channels!=fft||
           fit.channel_lag_correlations.size()!=static_cast<std::size_t>(h+1)||
           fit.whitened_lag_correlations.size()!=static_cast<std::size_t>(h+1))std::exit(1);
        const double qdiff=std::abs(reference.statistic-fit.statistic);
        max_q_difference=std::max(max_q_difference,qdiff);
        if(qdiff>1e-9*std::max(1.,reference.statistic)){std::cerr<<"Portmanteau benchmark mismatch\n";std::exit(1);}
        for(std::size_t k=0;k<fit.channel_lag_correlations.size();++k){
            const double error=std::max((fit.channel_lag_correlations[k]-reference.channel_lag_correlations[k]).cwiseAbs().maxCoeff(),
                                        (fit.whitened_lag_correlations[k]-reference.whitened_lag_correlations[k]).cwiseAbs().maxCoeff());
            max_lag_difference=std::max(max_lag_difference,error);
            if(error>1e-10){std::cerr<<"Lag benchmark mismatch\n";std::exit(1);}
        }
    };
    check(analyze_multivariate_whiteness(residuals,accelerated),true);
    const auto time=[&](const MultivariateWhitenessOptions& options){
        const auto start=std::chrono::steady_clock::now();
        const auto fit=analyze_multivariate_whiteness(residuals,options);
        const auto stop=std::chrono::steady_clock::now();
        check(fit,options.correlation_method==ResidualCorrelationMethod::fft);
        return std::chrono::duration<double,std::milli>(stop-start).count();
    };
    std::vector<double> a,b;
    for(int trial=0;trial<trials;++trial){
        if(trial%2==0){a.push_back(time(direct));b.push_back(time(accelerated));}
        else{b.push_back(time(accelerated));a.push_back(time(direct));}
    }
    std::sort(a.begin(),a.end());std::sort(b.begin(),b.end());
    std::cout<<std::setprecision(9)<<"multivariate whiteness N="<<n<<" channels="<<d<<" max_lag="<<h
             <<" q="<<reference.statistic<<" direct_ms="<<a[trials/2]<<" fft_ms="<<b[trials/2]
             <<" max_lag_difference="<<max_lag_difference<<" max_q_difference="<<max_q_difference<<'\n';
}
