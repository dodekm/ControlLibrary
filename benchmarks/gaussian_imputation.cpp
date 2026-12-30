#include <control_library/gaussian_imputation.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace control_library;
namespace {
using Clock=std::chrono::steady_clock;
struct Trial{GaussianImputationResult result;double milliseconds;};
Trial run(const Matrix& x,const GaussianObservationMask& mask,const Vector& mean,const Matrix& C,bool cache){
    GaussianImputationOptions o;o.cache_patterns=cache;
    const auto start=Clock::now();
    auto r=impute_conditional_gaussian(x,mask,mean,C,o);
    const auto finish=Clock::now();
    if(!r.complete())throw std::runtime_error("imputation did not finish");
    return {std::move(r),std::chrono::duration<double,std::milli>(finish-start).count()};
}
double median(std::vector<double> x){std::sort(x.begin(),x.end());return x[x.size()/2];}
void compare(const GaussianImputationResult& a,const GaussianImputationResult& b){
    if(a.conditional_means!=b.conditional_means||a.patterns.size()!=b.patterns.size()||a.rows.size()!=b.rows.size())throw std::runtime_error("unmatched means");
    for(std::size_t i=0;i<a.patterns.size();++i)if(a.patterns[i].conditional_covariance!=b.patterns[i].conditional_covariance||
        a.patterns[i].conditional_root!=b.patterns[i].conditional_root)throw std::runtime_error("unmatched conditional covariance");
    for(std::size_t i=0;i<a.rows.size();++i)if(a.rows[i].observed_log_likelihood!=b.rows[i].observed_log_likelihood)throw std::runtime_error("unmatched observed likelihood");
}
}
int main(){try{
    constexpr Eigen::Index p=32,n=1024;
    std::mt19937_64 gen(0xb69a7);std::normal_distribution<double> normal(0.,1.);
    Matrix A(p+12,p);for(Eigen::Index i=0;i<A.size();++i)A.data()[i]=normal(gen);
    Matrix C=A.transpose()*A+2.*Matrix::Identity(p,p);C=(.5*(C+C.transpose())).eval();
    Matrix x(n,p);Vector mean(p);GaussianObservationMask mask(n,p);
    for(Eigen::Index j=0;j<p;++j)mean(j)=.1*normal(gen);
    for(Eigen::Index i=0;i<n;++i)for(Eigen::Index j=0;j<p;++j){
        mask(i,j)=((j+i%8)%11)<6;x(i,j)=mask(i,j)?normal(gen):std::numeric_limits<double>::quiet_NaN();}
    const auto warm=run(x,mask,mean,C,true),cold=run(x,mask,mean,C,false);
    compare(warm.result,cold.result);
    if(warm.result.pattern_factorizations!=8||cold.result.pattern_factorizations!=1024||
        warm.result.cached_pattern_reuses!=1016)throw std::runtime_error("unexpected factorization count");
    std::vector<double> cached,uncached,ratios;
    for(int repeat=0;repeat<9;++repeat){
        const auto first=run(x,mask,mean,C,repeat%2==0),second=run(x,mask,mean,C,repeat%2!=0);
        const auto& a=repeat%2==0?first:second;const auto& b=repeat%2==0?second:first;
        compare(a.result,b.result);cached.push_back(a.milliseconds);uncached.push_back(b.milliseconds);ratios.push_back(b.milliseconds/a.milliseconds);
    }
    const auto lo=*std::min_element(ratios.begin(),ratios.end()),hi=*std::max_element(ratios.begin(),ratios.end());
    std::cout<<std::setprecision(9)<<"rows="<<n<<" dimensions="<<p<<" patterns="<<warm.result.patterns.size()
        <<" cached_factors="<<warm.result.pattern_factorizations<<" uncached_factors="<<cold.result.pattern_factorizations
        <<" cached_hits="<<warm.result.cached_pattern_reuses<<" identical means/root/covariance/likelihood, checksum="<<warm.result.conditional_means.sum()
        <<"\nmedian_cached_ms="<<median(cached)<<" median_uncached_ms="<<median(uncached)
        <<" ratio_of_medians="<<median(uncached)/median(cached)<<" paired_ratio_range=["<<lo<<","<<hi<<"]\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
