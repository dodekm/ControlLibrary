#include <control_library/covariance_shrinkage.hpp>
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
struct Timed{CovarianceShrinkageResult result;double ms;};
Timed run(const Matrix& x,CovarianceShrinkageOptions o,bool exact){
    o.force_exact_covariance=exact;const auto start=Clock::now();
    auto r=estimate_covariance_shrinkage(x,o);
    const auto finish=Clock::now();
    if(!r.complete()||!r.positive_definite_verified||!r.covariance_representable)
        throw std::runtime_error("covariance shrinkage benchmark unresolved");
    return {std::move(r),std::chrono::duration<double,std::milli>(finish-start).count()};
}
double median(std::vector<double> x){std::sort(x.begin(),x.end());return x[x.size()/2];}
struct Errors{double raw{},shrunk{},alpha{},root{};};
Errors compare(const Timed& fast,const Timed& exact,const Matrix& independent,double alpha){
    const auto& a=fast.result;const auto& b=exact.result;
    if(a.fast_pairs+a.exact_pairs!=b.exact_pairs||b.fast_pairs!=0||a.mean!=b.mean)
        throw std::runtime_error("unmatched covariance work/mean");
    Errors e;
    e.raw=(a.empirical_covariance-b.empirical_covariance).cwiseAbs().maxCoeff();
    e.shrunk=std::max({(a.covariance-b.covariance).cwiseAbs().maxCoeff(),(a.covariance-independent).cwiseAbs().maxCoeff(),
        (b.covariance-independent).cwiseAbs().maxCoeff()});
    e.alpha=std::max({std::abs(a.intensity-b.intensity),std::abs(a.intensity-alpha),std::abs(b.intensity-alpha)});
    e.root=std::max((a.physical_root*a.physical_root.transpose()-a.covariance).cwiseAbs().maxCoeff(),
        (b.physical_root*b.physical_root.transpose()-b.covariance).cwiseAbs().maxCoeff());
    if(e.raw>1e-10||e.shrunk>1e-10||e.alpha>1e-12||e.root>1e-10)throw std::runtime_error("unmatched covariance estimates");
    return e;
}
void merge(Errors& a,const Errors& b){a.raw=std::max(a.raw,b.raw);a.shrunk=std::max(a.shrunk,b.shrunk);a.alpha=std::max(a.alpha,b.alpha);a.root=std::max(a.root,b.root);}
}
int main(){try{
    constexpr Eigen::Index n=768,p=32;
    std::mt19937_64 gen(0x67b5e);std::normal_distribution<double> normal(0.,1.);Matrix G(n,p),mix(p,p);
    for(Eigen::Index i=0;i<G.size();++i)G.data()[i]=normal(gen);
    for(Eigen::Index i=0;i<mix.size();++i)mix.data()[i]=.15*normal(gen);
    mix.diagonal().array()+=1.;Matrix x=G*mix;
    CovarianceShrinkageOptions o;o.variable_scales.resize(p);
    for(Eigen::Index j=0;j<p;++j){x.col(j).array()+=normal(gen)*2.;o.variable_scales(j)=std::exp(.3*normal(gen));}
    // Independent long-double centered outer products and original formula.
    using LD=long double;using LM=Eigen::Matrix<LD,Eigen::Dynamic,Eigen::Dynamic>;using LV=Eigen::Matrix<LD,Eigen::Dynamic,1>;
    const LV mean=x.cast<LD>().colwise().mean().transpose(),scale=o.variable_scales.cast<LD>();LM S=LM::Zero(p,p);
    for(Eigen::Index i=0;i<n;++i){const LV d=x.row(i).transpose().cast<LD>()-mean;S+=d*d.transpose();}
    S/=static_cast<LD>(n-1);const LM C=scale.cwiseInverse().asDiagonal()*S*scale.cwiseInverse().asDiagonal();
    const LD T=C.trace(),Q=C.squaredNorm(),shape=Q-T*T/p,alpha=std::min(1.L,((1.L-2.L/p)*Q+T*T)/((n-2.L/p)*shape));
    const Matrix reference=(scale.asDiagonal()*((1.L-alpha)*C+alpha*T/p*LM::Identity(p,p))*scale.asDiagonal()).cast<double>();
    const auto warm=run(x,o,false),forced=run(x,o,true);
    Errors error=compare(warm,forced,reference,static_cast<double>(alpha));std::vector<double> fast,exact,ratios;
    for(int repeat=0;repeat<9;++repeat){
        const auto first=run(x,o,repeat%2!=0),second=run(x,o,repeat%2==0);
        const auto& a=repeat%2==0?first:second;const auto& b=repeat%2==0?second:first;
        merge(error,compare(a,b,reference,static_cast<double>(alpha)));fast.push_back(a.ms);exact.push_back(b.ms);ratios.push_back(b.ms/a.ms);
    }
    const auto [low,high]=std::minmax_element(ratios.begin(),ratios.end());
    std::cout<<std::setprecision(9)<<"rows="<<n<<" cols="<<p<<" intensity="<<warm.result.intensity
        <<" fast_gram_pairs="<<warm.result.fast_pairs<<" guarded_exact_pairs="<<warm.result.exact_pairs<<" forced_exact_pairs="<<forced.result.exact_pairs
        <<" max_raw_difference="<<error.raw<<" max_shrunk_reference_difference="<<error.shrunk<<" max_intensity_difference="<<error.alpha<<" max_root_error="<<error.root
        <<"\nmedian_guarded_ms="<<median(fast)<<" median_forced_exact_ms="<<median(exact)
        <<" ratio_of_medians="<<median(exact)/median(fast)<<" paired_range=["<<*low<<","<<*high<<"]\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
