#include <control_library/linear_quantile_regression.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace control_library;
namespace {
using Clock=std::chrono::steady_clock;
struct Timed{QuantileRegressionResult result;double ms;};
Timed run(const Matrix& A,const Vector& b,const std::vector<double>& tau,QuantileRegressionOptions o,bool polish,bool warm){
    o.warm_start=warm;if(!polish)o.maximum_polish_attempts=0;
    const auto start=Clock::now();
    auto r=linear_quantile_regression(A,b,tau,o);
    const auto finish=Clock::now();
    if(!r.complete()){
        std::cerr<<"variant polish="<<polish<<" warm="<<warm<<"\n";
        for(const auto& q:r.points)if(!q.complete())std::cerr<<"incomplete tau="<<q.quantile<<" iterations="<<q.iterations<<" gap="<<q.fenchel_gap.value<<'\n';
        throw std::runtime_error("quantile benchmark did not complete");
    }
    return {std::move(r),std::chrono::duration<double,std::milli>(finish-start).count()};
}
double median(std::vector<double> x){std::sort(x.begin(),x.end());return x[x.size()/2];}
double compare(const Timed& a,const Timed& b){
    if(a.result.points.size()!=b.result.points.size()||a.result.decompositions!=1||b.result.decompositions!=1)
        throw std::runtime_error("unmatched path work");
    double error=0.;
    for(std::size_t i=0;i<a.result.points.size();++i){const auto& x=a.result.points[i];const auto& y=b.result.points[i];
        const double e=std::abs(x.loss.value-y.loss.value);
        if(e>3e-6*(1.+std::abs(x.loss.value))||!x.complete()||!y.complete()||x.dual_box_violation!=0.||y.dual_box_violation!=0.)
            throw std::runtime_error("unmatched objective/certificate");
        error=std::max(error,e);}
    return error;
}
}
int main(){try{
    constexpr Eigen::Index n=96,p=5;constexpr std::size_t count=17;
    std::mt19937_64 gen(0x75b9ad);std::normal_distribution<double> normal(0.,1.);Matrix A(n,p);Vector b(n);
    QuantileRegressionOptions o;o.weights.resize(n);o.maximum_iterations=100000;o.maximum_total_iterations=2000000;
    for(Eigen::Index i=0;i<A.size();++i)A.data()[i]=normal(gen);
    for(Eigen::Index i=0;i<n;++i){A(i,0)=1.;b(i)=.6*normal(gen)+.3*A(i,1)-.7*A(i,2);o.weights(i)=.75+.5*std::abs(normal(gen));}
    std::vector<double> tau(count);for(std::size_t i=0;i<count;++i)tau[i]=.1+.8*i/(count-1);
    const auto warm=run(A,b,tau,o,true,true),plain=run(A,b,tau,o,false,true),cold=run(A,b,tau,o,true,false);
    double error=std::max(compare(warm,plain),compare(warm,cold));
    std::vector<double> fast,unpolished,cold_times,ratios,cold_ratios;
    for(int repeat=0;repeat<9;++repeat){
        const auto first=run(A,b,tau,o,repeat%2==0,true),second=run(A,b,tau,o,repeat%2!=0,true);
        const auto& a=repeat%2==0?first:second;const auto& z=repeat%2==0?second:first;
        const auto c=run(A,b,tau,o,true,false);
        error=std::max({error,compare(a,z),compare(a,c)});fast.push_back(a.ms);unpolished.push_back(z.ms);cold_times.push_back(c.ms);
        ratios.push_back(z.ms/a.ms);cold_ratios.push_back(c.ms/a.ms);
    }
    const auto [lo,hi]=std::minmax_element(ratios.begin(),ratios.end());const auto [clo,chi]=std::minmax_element(cold_ratios.begin(),cold_ratios.end());
    std::cout<<std::setprecision(9)<<"rows="<<n<<" cols="<<p<<" quantiles="<<count<<" shared_SVD_each=1"
        <<" warm_polished_iterations="<<warm.result.total_iterations<<" warm_unpolished_iterations="<<plain.result.total_iterations
        <<" cold_polished_iterations="<<cold.result.total_iterations<<" warm_polish_attempts="<<warm.result.total_polish_attempts
        <<" cold_polish_attempts="<<cold.result.total_polish_attempts<<" maximum_matched_loss_difference="<<error
        <<"\nmedian_warm_polished_ms="<<median(fast)<<" median_warm_unpolished_ms="<<median(unpolished)<<" median_cold_polished_ms="<<median(cold_times)
        <<" ratio_of_medians_polish="<<median(unpolished)/median(fast)<<" paired_polish_range=["<<*lo<<","<<*hi<<"]"
        <<" ratio_of_medians_warm="<<median(cold_times)/median(fast)<<" paired_warm_range=["<<*clo<<","<<*chi<<"]\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
