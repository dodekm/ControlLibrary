#include <control_library/d_optimal_measurements.hpp>

#include <Eigen/Cholesky>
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
    constexpr Eigen::Index m=384,n=16,count=28;
    constexpr int trials=5;
    Matrix J(m,n);std::mt19937_64 random(0xb28dULL);std::uniform_real_distribution<double> value(-1.,1.);
    for(Eigen::Index i=0;i<J.size();++i)J.data()[i]=value(random);
    DOptimalMeasurementOptions projected;projected.measurement_count=count;
    projected.standard_deviations.resize(m);for(Eigen::Index i=0;i<m;++i)projected.standard_deviations(i)=.75+.25*std::abs(value(random));
    projected.parameter_scales.resize(n);for(Eigen::Index j=0;j<n;++j)projected.parameter_scales(j)=.75+.25*std::abs(value(random));
    projected.prior_information_root=Matrix::Identity(n,n);
    auto eager=projected;eager.reuse_projected_scores=false;
    const auto reference=select_d_optimal_measurements(J,eager);
    if(!reference.complete()||reference.selected_indices.size()!=static_cast<std::size_t>(count)||!reference.information_root_available)std::exit(1);
    // Independent physical information and greedy selections from fresh Cholesky.
    Matrix a=J*projected.parameter_scales.asDiagonal();a.array().colwise()/=projected.standard_deviations.array();
    Matrix information=Matrix::Identity(n,n);std::vector<bool> used(static_cast<std::size_t>(m),false);
    for(Eigen::Index k=0;k<count;++k){
        Eigen::LLT<Matrix> factor(information);if(factor.info()!=Eigen::Success)std::exit(1);
        Vector q=Vector::Zero(m);double max=0.;
        for(Eigen::Index i=0;i<m;++i)if(!used[static_cast<std::size_t>(i)]){q(i)=a.row(i).dot(factor.solve(a.row(i).transpose()));max=std::max(max,q(i));}
        Eigen::Index best=-1;for(Eigen::Index i=0;i<m;++i)if(!used[static_cast<std::size_t>(i)]&&q(i)>=max*(1.-projected.relative_score_tolerance)){best=i;break;}
        if(best!=reference.selected_indices[static_cast<std::size_t>(k)]||std::abs(reference.marginal_log_gains(k)-std::log1p(q(best)))>1e-10)std::exit(1);
        used[static_cast<std::size_t>(best)]=true;information.noalias()+=a.row(best).transpose()*a.row(best);
    }
    double gain_difference=0.,root_error=0.;std::uint64_t eager_scores=0,projected_scores=0;
    Eigen::Index projected_selections=0,refreshes=0;
    const auto check=[&](const DOptimalMeasurementResult& fit,bool reuse){
        if(!fit.complete()||fit.selected_indices!=reference.selected_indices||!fit.information_root_available||fit.factor_updates!=count)std::exit(1);
        const Matrix root=fit.information_root.unaryExpr([&](double v){return std::scalbn(v,fit.information_root_exponent);});
        const double gain=(fit.marginal_log_gains-reference.marginal_log_gains).cwiseAbs().maxCoeff();
        const double error=(root.transpose()*root-information).cwiseAbs().maxCoeff();
        if(gain>1e-10||error>1e-10||std::abs(fit.total_log_gain-reference.total_log_gain)>1e-10)std::exit(1);
        gain_difference=std::max(gain_difference,gain);root_error=std::max(root_error,error);
        if(reuse){projected_scores=fit.direct_score_evaluations;projected_selections=fit.verified_projected_selections;refreshes=fit.full_score_refreshes;}
        else eager_scores=fit.direct_score_evaluations;
    };
    check(reference,false);check(select_d_optimal_measurements(J,projected),true);if(projected_selections==0)std::exit(1);
    const auto time=[&](const DOptimalMeasurementOptions& options){
        const auto start=std::chrono::steady_clock::now();const auto fit=select_d_optimal_measurements(J,options);
        const auto finish=std::chrono::steady_clock::now();check(fit,options.reuse_projected_scores);
        return std::chrono::duration<double,std::milli>(finish-start).count();
    };
    std::vector<double> a_time,b_time;
    for(int k=0;k<trials;++k){if(k%2==0){a_time.push_back(time(eager));b_time.push_back(time(projected));}
                             else{b_time.push_back(time(projected));a_time.push_back(time(eager));}}
    std::sort(a_time.begin(),a_time.end());std::sort(b_time.begin(),b_time.end());
    std::cout<<std::setprecision(9)<<"D-optimal m="<<m<<" n="<<n<<" chosen="<<count
             <<" eager_ms="<<a_time[trials/2]<<" projected_ms="<<b_time[trials/2]
             <<" eager_scores="<<eager_scores<<" projected_scores="<<projected_scores
             <<" projected_selections="<<projected_selections<<" refreshes="<<refreshes
             <<" log_gain="<<reference.total_log_gain<<" max_gain_difference="<<gain_difference
             <<" max_root_information_error="<<root_error<<'\n';
}
