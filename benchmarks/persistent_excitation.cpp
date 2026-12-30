#include <control_library/persistent_excitation.hpp>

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
    constexpr int trials=5;
    Matrix inputs(2,2400);
    std::mt19937_64 random(0xb25eULL);std::uniform_real_distribution<double> value(-1.,1.);
    for(Eigen::Index i=0;i<inputs.size();++i)inputs.data()[i]=value(random);
    PersistentExcitationOptions compressed;compressed.lag_order=6;compressed.window_samples=768;
    compressed.window_stride=5;compressed.minimum_rms_singular_value=.25;
    auto direct=compressed;direct.reuse_block_qr=false;
    const auto reference=analyze_persistent_excitation(inputs,direct);
    if(!reference.complete()||!reference.all_windows_meet_target)std::exit(1);
    double error=0.;Eigen::Index reused=0,blocks=0;
    const auto validate=[&](const PersistentExcitationResult& fit,bool use_cache){
        if(!fit.complete()||fit.windows.size()!=reference.windows.size()||!fit.all_windows_meet_target){
            std::cerr<<"PE benchmark result failed: "<<fit.message<<'\n';std::exit(1);
        }
        for(std::size_t i=0;i<fit.windows.size();++i){
            const auto& a=fit.windows[i];const auto& b=reference.windows[i];
            const double delta=std::max(std::abs(a.smallest_rms_singular_value-b.smallest_rms_singular_value),
                                        std::abs(a.largest_rms_singular_value-b.largest_rms_singular_value));
            if(a.first_sample!=b.first_sample||a.rank!=b.rank||a.meets_target!=b.meets_target||delta>1e-10){
                std::cerr<<"PE matched spectrum/rank failed\n";std::exit(1);
            }
            error=std::max(error,delta);
        }
        if(use_cache){reused=fit.compressed_svd_windows;blocks=fit.cached_blocks;if(reused==0)std::exit(1);}
    };
    validate(analyze_persistent_excitation(inputs,compressed),true);
    const auto time=[&](const PersistentExcitationOptions& o){
        const auto start=std::chrono::steady_clock::now();
        const auto fit=analyze_persistent_excitation(inputs,o);
        const auto stop=std::chrono::steady_clock::now();
        validate(fit,o.reuse_block_qr);
        return std::chrono::duration<double,std::milli>(stop-start).count();
    };
    std::vector<double> a,b;
    for(int trial=0;trial<trials;++trial){
        if(trial%2==0){a.push_back(time(direct));b.push_back(time(compressed));}
        else{b.push_back(time(compressed));a.push_back(time(direct));}
    }
    std::sort(a.begin(),a.end());std::sort(b.begin(),b.end());
    std::cout<<std::setprecision(9)<<"PE channels=2 lag=6 window=768 stride=5 windows="<<reference.windows.size()
             <<" cached_blocks="<<blocks<<" compressed_windows="<<reused<<" direct_ms="<<a[trials/2]
             <<" compressed_ms="<<b[trials/2]<<" max_spectrum_difference="<<error<<'\n';
}
