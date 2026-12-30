#include <control_library/persistent_excitation.hpp>

#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

using namespace control_library;
namespace {
using Index=Eigen::Index;
void require(bool ok,const char* msg){if(!ok){std::cerr<<msg<<'\n';std::exit(1);}}
void success(const PersistentExcitationResult& fit,const char* label){
    if(!fit.complete()){std::cerr<<label<<": "<<fit.message<<'\n';std::exit(1);}
    require(fit.weakest_window>=0&&fit.weakest_window<static_cast<Index>(fit.windows.size()),"Valid weakest index");
    require(std::abs(fit.weakest_direction.stableNorm()-1.)<2e-13,"Unit weakest direction");
}
void near(double got,double expected,double tolerance,const char* label){
    if(!(std::abs(got-expected)<=tolerance)){std::cerr<<label<<": "<<got<<" expected "<<expected<<'\n';std::exit(1);}
}
Matrix lag_reference(const Matrix& u,Index lag,Index first,Index count,const Vector& scales={}){
    Matrix H(count,u.rows()*lag);
    for(Index i=0;i<count;++i)for(Index j=0;j<lag;++j)for(Index c=0;c<u.rows();++c)
        H(i,j*u.rows()+c)=u(c,first+i-j)/(scales.size()==0?1.:scales(c));
    return H;
}
void compare_reference(const Matrix& u,const PersistentExcitationOptions& options,
                       const PersistentExcitationResult& fit){
    const Index count=options.window_samples==0?u.cols()-options.lag_order+1:options.window_samples;
    const Index p=u.rows()*options.lag_order;
    double minimum=std::numeric_limits<double>::infinity(),error=0.,normalized_error=0.;
    for(const auto& window:fit.windows){
        const Matrix H=lag_reference(u,options.lag_order,window.first_sample,count,options.channel_scales);
        Eigen::JacobiSVD<Matrix> reference(H/std::sqrt(static_cast<double>(count)),0);
        const Vector s=reference.singularValues();
        const double smallest=p>count?0.:s(s.size()-1);
        const double largest=s(0);
        Index rank=0;for(Index j=0;j<s.size();++j)if(s(j)>window.effective_relative_rank_tolerance*largest)++rank;
        near(window.largest_rms_singular_value,largest,3e-12*largest,"Independent largest RMS singular value");
        near(window.smallest_rms_singular_value,smallest,3e-12*largest,"Independent smallest RMS singular value");
        require(window.rank==rank,"Independent rank");
        require(window.meets_target==(rank==p&&smallest>=options.minimum_rms_singular_value),"Independent excitation target");
        error=std::max(error,std::abs(window.smallest_rms_singular_value-smallest));
        if(largest>0.)normalized_error=std::max(normalized_error,std::abs(window.smallest_rms_singular_value-smallest)/largest);
        minimum=std::min(minimum,smallest);
    }
    const auto& weakest=fit.windows[static_cast<std::size_t>(fit.weakest_window)];
    near(weakest.smallest_rms_singular_value,minimum,3e-12*weakest.largest_rms_singular_value,"Independent weakest window");
    const Matrix H=lag_reference(u,options.lag_order,weakest.first_sample,count,options.channel_scales);
    near((H*fit.weakest_direction).stableNorm()/std::sqrt(static_cast<double>(count)),minimum,4e-12*weakest.largest_rms_singular_value,
         "Independent weakest-direction Rayleigh norm");
    std::cout<<"reference windows="<<fit.windows.size()<<" max_smallest_error="<<error
             <<" error_over_largest="<<normalized_error<<" cached="<<fit.cached_blocks<<" compressed="<<fit.compressed_svd_windows
             <<" direct="<<fit.direct_svd_windows<<" fallback="<<fit.fallback_windows<<'\n';
}
}

int main(){
    Matrix u=Matrix::Zero(1,28);
    for(Index t=0;t<u.cols();t+=4)u(0,t)=1.;
    PersistentExcitationOptions options;options.lag_order=4;options.window_samples=8;
    options.minimum_rms_singular_value=.5;
    auto fit=analyze_persistent_excitation(u,options);success(fit,"Analytic periodic impulses");
    require(fit.regressor_dimension==4&&fit.windows.size()==18&&fit.disjoint_windows==18&&
            fit.weakest_window==0&&fit.all_windows_meet_target,"Analytic complete windows");
    for(std::size_t i=0;i<fit.windows.size();++i){
        const auto& w=fit.windows[i];require(w.first_sample==3+static_cast<Index>(i)&&w.rank==4,"Lag chronology and full rank");
        near(w.largest_rms_singular_value,.5,1e-15,"Impulse maximum");
        near(w.smallest_rms_singular_value,.5,1e-15,"Impulse minimum");
    }
    options.window_samples=4; // exact binary RMS threshold; no sqrt(8) rounding
    fit=analyze_persistent_excitation(u,options);success(fit,"Exact amplitude equality");
    require(fit.all_windows_meet_target,"Equality at RMS target accepted");
    options.minimum_rms_singular_value=std::nextafter(.5,1.);
    fit=analyze_persistent_excitation(u,options);success(fit,"Above amplitude threshold");
    require(!fit.all_windows_meet_target,"Next representable stricter target rejected");
    options.minimum_rms_singular_value=0.;options.window_samples=8;options.window_stride=3;
    fit=analyze_persistent_excitation(u,options);success(fit,"Window stride chronology");
    require(fit.windows.size()==6&&fit.windows.back().first_sample==18,"Only complete stride-aligned windows");

    u.setOnes();options.window_stride=1;options.relative_rank_tolerance=0.;
    fit=analyze_persistent_excitation(u,options);success(fit,"Constant lag record");
    require(!fit.all_windows_meet_target&&fit.windows.front().rank==1,"Constant lag rank despite requested zero cutoff");
    require(fit.windows.front().effective_relative_rank_tolerance>0.,"Dense rank arithmetic floor");
    near(fit.windows.front().largest_rms_singular_value,2.,2e-15,"Constant maximum");
    require(std::abs(fit.weakest_direction.sum())<1e-13,"Constant weakest null direction");

    // A wide window cannot have full lag-column rank, and the reported direction
    // is an actual structural null direction (no full p-by-p basis is needed).
    options.lag_order=5;options.window_samples=2;options.relative_rank_tolerance=1e-10;
    u.resize(2,12);for(Index i=0;i<u.size();++i)u.data()[i]=std::sin(static_cast<double>(i+1));
    fit=analyze_persistent_excitation(u,options);success(fit,"Wide structural nullspace");
    require(fit.regressor_dimension==10&&fit.windows.front().rank<=2&&!fit.all_windows_meet_target&&
            fit.windows.front().smallest_rms_singular_value==0.,"Wide structural zero spectrum");
    compare_reference(u,options,fit);

    // Two physical units separated by 1800 binary exponents, with independent
    // impulse-lag columns. Default relative cutoff flags the weak channel;
    // deliberate unit scaling resolves both. A zero cutoff on the proven disjoint
    // support can retain both finite exponent-separated column norms.
    u=Matrix::Zero(2,24);
    for(Index t=0;t<u.cols();t+=2)u((t/2)%2,t)=((t/2)%2==0?0x1p900:0x1p-900);
    options=PersistentExcitationOptions{};options.lag_order=2;options.window_samples=4;
    fit=analyze_persistent_excitation(u,options);success(fit,"Extreme independent channel units");
    require(fit.windows.front().rank==2&&!fit.all_windows_meet_target&&fit.disjoint_windows==20,"Weak physical channel rank");
    require(fit.windows.front().smallest_rms_singular_value==0x1p-901,"Preserve tiny absolute singular value");
    options.relative_rank_tolerance=0.;fit=analyze_persistent_excitation(u,options);success(fit,"Exact support retains extreme weak norm");
    require(fit.all_windows_meet_target&&fit.windows.front().rank==4,"Zero cutoff on noncancelling independent directions");
    options.relative_rank_tolerance=1e-10;options.channel_scales.resize(2);options.channel_scales<<0x1p900,0x1p-900;
    fit=analyze_persistent_excitation(u,options);success(fit,"Explicit physical channel scales");
    require(fit.all_windows_meet_target&&fit.windows.front().rank==4,"Scaled independent rank");
    near(fit.windows.front().smallest_rms_singular_value,.5,1e-15,"Scaled minimum");
    u=Matrix::Zero(2,2);u(0,0)=1.;u(1,1)=.5;
    options=PersistentExcitationOptions{};options.relative_rank_tolerance=.5;
    fit=analyze_persistent_excitation(u,options);success(fit,"Exact relative rank cutoff");
    require(fit.windows.front().rank==1&&!fit.all_windows_meet_target,"Strict rank equality excluded");

    // Exact equality decisions on ordinary represented samples. Separate
    // sqrt(norm)/sqrt(count) rounding previously rejected the first target.
    u=Matrix::Constant(1,2,1.1);options=PersistentExcitationOptions{};
    options.minimum_rms_singular_value=1.1;
    fit=analyze_persistent_excitation(u,options);success(fit,"Constant ordinary amplitude");
    require(fit.all_windows_meet_target&&fit.windows.front().smallest_rms_singular_value==1.1,
            "The RMS of a constant represented amplitude equals that amplitude");
    options.minimum_rms_singular_value=std::nextafter(1.1,2.);
    fit=analyze_persistent_excitation(u,options);success(fit,"Constant stricter target");
    require(!fit.all_windows_meet_target,"Next representable stricter amplitude rejected");
    options.minimum_rms_singular_value=std::nextafter(1.1,0.);
    fit=analyze_persistent_excitation(u,options);success(fit,"Constant looser target");
    require(fit.all_windows_meet_target,"Next representable looser amplitude accepted");

    // With equal active counts, the exact relative RMS ratio is 0.1.
    // The old rounded ratio exceeded the strictly excluded cutoff by one ULP.
    u=Matrix::Zero(2,6);u(0,0)=u(0,1)=1.;u(1,2)=u(1,3)=.1;
    options=PersistentExcitationOptions{};options.relative_rank_tolerance=.1;
    fit=analyze_persistent_excitation(u,options);success(fit,"Exact regular relative cutoff");
    require(fit.windows.front().rank==1&&!fit.all_windows_meet_target,"Relative equality excluded exactly");
    options.relative_rank_tolerance=std::nextafter(.1,0.);
    fit=analyze_persistent_excitation(u,options);success(fit,"Relative cutoff below equality");
    require(fit.windows.front().rank==2&&fit.all_windows_meet_target,"One ULP smaller cutoff resolves both directions");
    options.relative_rank_tolerance=std::nextafter(.1,1.);
    fit=analyze_persistent_excitation(u,options);success(fit,"Relative cutoff above equality");
    require(fit.windows.front().rank==1,"One ULP larger cutoff excludes weak direction");

    // Exact physical channel units, not a rounded u/scale quotient.
    u=Matrix::Constant(1,3,3.3);options=PersistentExcitationOptions{};
    options.channel_scales=Vector::Constant(1,3.);
    options.minimum_rms_singular_value=1.1;
    fit=analyze_persistent_excitation(u,options);success(fit,"Non-dyadic physical scaling");
    require(!fit.all_windows_meet_target,"Represented 3.3 is strictly below 3 times represented 1.1");
    u.setConstant(std::nextafter(3.3,4.));
    fit=analyze_persistent_excitation(u,options);success(fit,"Exactly scaled physical equality");
    require(fit.all_windows_meet_target,"Next represented amplitude is exactly 3 times 1.1");
    u=Matrix::Zero(2,6);u(0,0)=u(0,1)=4.;u(1,2)=u(1,3)=std::nextafter(3.3,4.);
    options=PersistentExcitationOptions{};options.channel_scales.resize(2);options.channel_scales<<2.,3.;
    options.relative_rank_tolerance=.55;
    fit=analyze_persistent_excitation(u,options);success(fit,"Exact relative cutoff with different channel units");
    require(fit.windows.front().rank==1,"Cross-multiplied channel-unit equality excluded");
    options.relative_rank_tolerance=std::nextafter(.55,0.);
    fit=analyze_persistent_excitation(u,options);success(fit,"Scaled relative cutoff below equality");
    require(fit.windows.front().rank==2,"Cross-multiplied strict inequality accepted");

    u=Matrix::Zero(2,3);u(0,0)=u(1,1)=1.1;
    options=PersistentExcitationOptions{};options.relative_rank_tolerance=std::nextafter(1.,0.);
    fit=analyze_persistent_excitation(u,options);success(fit,"Nearly one cutoff with equal independent maxima");
    require(fit.windows.front().rank==2&&fit.all_windows_meet_target,"Every tied maximum is above a strict cutoff below one");

    // The log spectrum preserves an amplitude when u/scale or RMS is outside double.
    u=Matrix::Constant(1,4,std::numeric_limits<double>::max());
    options=PersistentExcitationOptions{};options.channel_scales=Vector::Constant(1,std::numeric_limits<double>::denorm_min());
    fit=analyze_persistent_excitation(u,options);success(fit,"Exponent-separated normalized input overflow");
    require(std::isinf(fit.windows.front().smallest_rms_singular_value)&&
            std::isfinite(fit.windows.front().log_smallest_rms_singular_value)&&fit.all_windows_meet_target,"Finite log for overflowing RMS");
    u.setConstant(std::numeric_limits<double>::denorm_min());options.channel_scales(0)=std::numeric_limits<double>::max();
    options.minimum_rms_singular_value=std::numeric_limits<double>::denorm_min();
    fit=analyze_persistent_excitation(u,options);success(fit,"Exponent-separated normalized input underflow");
    require(fit.windows.front().smallest_rms_singular_value==0.&&
            std::isfinite(fit.windows.front().log_smallest_rms_singular_value)&&!fit.all_windows_meet_target,"Finite log underflow and physical threshold");

    // One inadequately excited interval amongst well-excited input windows.
    u=Matrix::Zero(1,40);for(Index t=0;t<12;t+=2)u(0,t)=1.;for(Index t=26;t<40;t+=2)u(0,t)=1.;
    options=PersistentExcitationOptions{};options.lag_order=2;options.window_samples=6;
    fit=analyze_persistent_excitation(u,options);success(fit,"Quiet interval diagnosis");
    require(!fit.all_windows_meet_target&&fit.windows.front().meets_target&&fit.windows.back().meets_target,"Quiet interval localized");
    const auto weakest=fit.windows[static_cast<std::size_t>(fit.weakest_window)];
    require(weakest.first_sample==11&&weakest.smallest_rms_singular_value==0.,"Correct quiet location");

    // Ordinary-scale dense windows: compare every result to independently
    // constructed lag matrices/SVD, and compare the cached and direct paths.
    std::mt19937_64 random(0x725ecULL);std::uniform_real_distribution<double> value(-1.,1.);
    u.resize(2,780);for(Index i=0;i<u.size();++i)u.data()[i]=value(random);
    options=PersistentExcitationOptions{};options.lag_order=4;options.window_samples=256;options.window_stride=7;
    options.channel_scales.resize(2);options.channel_scales<<2.,.5;
    fit=analyze_persistent_excitation(u,options);success(fit,"Cached dense windows");
    require(fit.cached_blocks>0&&fit.compressed_svd_windows>0&&fit.all_windows_meet_target,"Actual QR reuse");
    compare_reference(u,options,fit);
    auto direct_options=options;direct_options.reuse_block_qr=false;
    const auto direct=analyze_persistent_excitation(u,direct_options);success(direct,"Direct dense windows");
    require(direct.direct_svd_windows==static_cast<Index>(direct.windows.size())&&direct.cached_blocks==0,"Direct path selected");
    for(std::size_t i=0;i<fit.windows.size();++i){
        near(fit.windows[i].smallest_rms_singular_value,direct.windows[i].smallest_rms_singular_value,3e-12,"Matched direct minimum");
        require(fit.windows[i].rank==direct.windows[i].rank,"Matched direct rank");
    }
    auto low_budget=options;low_budget.window_samples=128;low_budget.maximum_workspace_entries=128U*8U;
    const auto budget_fit=analyze_persistent_excitation(u,low_budget);success(budget_fit,"Cache budget falls back to direct");
    require(budget_fit.cached_blocks==0&&budget_fit.direct_svd_windows==static_cast<Index>(budget_fit.windows.size()),"Cache budget does not block valid window computation");
    Matrix scaled_u=u*0x1p-500;
    const auto scaled_fit=analyze_persistent_excitation(scaled_u,options);success(scaled_fit,"Uniform extreme amplitude rescaling");
    for(std::size_t i=0;i<fit.windows.size();++i){
        near(scaled_fit.windows[i].relative_smallest,fit.windows[i].relative_smallest,2e-13,"Scale-invariant ratio");
        near(scaled_fit.windows[i].log_smallest_rms_singular_value-fit.windows[i].log_smallest_rms_singular_value,
             -500.*std::log(2.),1e-12,"Physical log spectrum shift");
        require(scaled_fit.windows[i].rank==fit.windows[i].rank,"Scale-invariant numerical rank");
    }
    Matrix changing=u;
    for(Index i=0;i<changing.cols();++i)changing.col(i)*=std::scalbn(1.,static_cast<int>(i/100)%2==0?100:-100);
    const auto changing_fit=analyze_persistent_excitation(changing,options);success(changing_fit,"Varying block amplitude scales");
    compare_reference(changing,options,changing_fit);
    options.minimum_rms_singular_value=direct.windows[3].smallest_rms_singular_value;
    fit=analyze_persistent_excitation(u,options);success(fit,"Absolute borderline forces direct fallback");
    require(fit.fallback_windows>0,"Threshold fallback actually exercised");
    direct_options.minimum_rms_singular_value=options.minimum_rms_singular_value;
    const auto threshold_reference=analyze_persistent_excitation(u,direct_options);
    require(threshold_reference.complete()&&fit.windows[3].meets_target==threshold_reference.windows[3].meets_target,"Matched boundary decision");
    u.row(1)=u.row(0);options.minimum_rms_singular_value=0.;
    fit=analyze_persistent_excitation(u,options);success(fit,"Duplicate-channel rank fallback");
    require(fit.fallback_windows>0&&!fit.all_windows_meet_target,"Rank-deficient windows recomputed directly");
    compare_reference(u,options,fit);

    bool invalid=false;try{options.window_samples=1000;analyze_persistent_excitation(u,options);}catch(const std::invalid_argument&){invalid=true;}
    require(invalid,"Reject unavailable complete window");
    options.window_samples=256;options.maximum_workspace_entries=10;
    invalid=false;try{analyze_persistent_excitation(u,options);}catch(const std::length_error&){invalid=true;}
    require(invalid,"Workspace budget guard");
    options.maximum_workspace_entries=8U*1024U*1024U;options.channel_scales(0)=0.;
    invalid=false;try{analyze_persistent_excitation(u,options);}catch(const std::invalid_argument&){invalid=true;}
    require(invalid,"Reject zero scales");
    u.resize(2,2);u<<0x1p900,0x1p900,0x1p-900,0x1p-900;options=PersistentExcitationOptions{};
    fit=analyze_persistent_excitation(u,options);
    require(!fit.complete()&&fit.status==NumericalStatus::numerical_failure&&!fit.all_windows_meet_target,
            "Unrepresentable coupled lag data cannot report false diagnosis");
}
