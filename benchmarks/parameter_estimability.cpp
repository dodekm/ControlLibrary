#include <control_library/parameter_estimability.hpp>

#include <Eigen/LU>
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
    constexpr Eigen::Index m=320,n=24;
    constexpr int trials=5;
    std::mt19937_64 random(0xb27eULL);std::uniform_real_distribution<double> value(-1.,1.);
    Matrix J(m,n),L=Matrix::Identity(m,m);
    for(Eigen::Index i=0;i<J.size();++i)J.data()[i]=value(random);
    for(Eigen::Index i=0;i<m;++i)for(Eigen::Index j=0;j<i;++j)L(i,j)=.015*value(random);
    ParameterEstimabilityOptions guarded;guarded.observation_covariance=L*L.transpose();guarded.contrasts.resize(6,n);
    for(Eigen::Index i=0;i<guarded.contrasts.size();++i)guarded.contrasts.data()[i]=value(random);
    auto exact=guarded;exact.use_guarded_whitening=false;
    const auto reference=analyze_parameter_estimability(J,exact);
    if(!reference.complete()||reference.rank!=n||!reference.conditional_resolves_rank||reference.exact_whitening_columns!=n)std::exit(1);
    double std_error=0.,spectrum_error=0.;Eigen::Index fast_columns=0,exact_columns=0;
    const auto check=[&](const ParameterEstimabilityResult& fit,bool use_guard){
        if(!fit.complete()||fit.rank!=reference.rank||fit.selected_parameters!=reference.selected_parameters||
           fit.parameters.estimable!=reference.parameters.estimable||fit.contrasts.estimable!=reference.contrasts.estimable||
           !fit.conditional_resolves_rank)std::exit(1);
        const double p=(fit.parameters.standard_error-reference.parameters.standard_error).cwiseAbs().maxCoeff();
        const double c=(fit.contrasts.standard_error-reference.contrasts.standard_error).cwiseAbs().maxCoeff();
        const double s=(fit.singular_values-reference.singular_values).cwiseAbs().maxCoeff();
        if(std::max(p,c)>1e-10||s>1e-10*reference.singular_values(0)){
            std::cerr<<"Guarded/exact estimability mismatch\n";std::exit(1);
        }
        std_error=std::max({std_error,p,c});spectrum_error=std::max(spectrum_error,s);
        if(use_guard){fast_columns=fit.guarded_whitening_columns;exact_columns=fit.exact_whitening_columns;}
    };
    check(analyze_parameter_estimability(J,guarded),true);
    if(fast_columns==0)std::exit(1);
    const auto time=[&](const ParameterEstimabilityOptions& o){
        const auto start=std::chrono::steady_clock::now();const auto fit=analyze_parameter_estimability(J,o);
        const auto finish=std::chrono::steady_clock::now();check(fit,o.use_guarded_whitening);
        return std::chrono::duration<double,std::milli>(finish-start).count();
    };
    std::vector<double> a,b;
    for(int k=0;k<trials;++k){if(k%2==0){a.push_back(time(exact));b.push_back(time(guarded));}
                             else{b.push_back(time(guarded));a.push_back(time(exact));}}
    std::sort(a.begin(),a.end());std::sort(b.begin(),b.end());
    std::cout<<std::setprecision(9)<<"parameter estimability observations="<<m<<" parameters="<<n
             <<" guarded_columns="<<fast_columns<<" exact_fallback_columns="<<exact_columns
             <<" exact_ms="<<a[trials/2]<<" guarded_ms="<<b[trials/2]<<" max_std_difference="<<std_error
             <<" max_singular_difference="<<spectrum_error<<'\n';

    Matrix small(3,7);small<<-3,1,2,-1,-2,-2,3,-2,-5,4,4,4,-5,-5,3,1,-3,-1,0,-1,-1;
    ParameterEstimabilityOptions refine;refine.maximum_dependency_coefficient=1.;
    auto pivot=refine;pivot.maximum_subset_swaps=0;
    const auto before=analyze_parameter_estimability(small,pivot),after=analyze_parameter_estimability(small,refine);
    if(!before.complete()||!after.complete()||after.subset_swaps!=1||!after.dependency_bound_met)std::exit(1);
    const auto volume=[&](const ParameterEstimabilityResult& fit){
        Matrix selected(3,3);for(Eigen::Index j=0;j<3;++j)selected.col(j)=small.col(fit.selected_parameters[static_cast<std::size_t>(j)]);
        return std::abs(selected.determinant());
    };
    std::cout<<"max-volume fixture determinant="<<volume(before)<<" -> "<<volume(after)
             <<" dependency="<<before.maximum_dependency_coefficient<<" -> "<<after.maximum_dependency_coefficient
             <<" conditional_condition="<<before.conditional_condition_number<<" -> "<<after.conditional_condition_number<<'\n';
}
