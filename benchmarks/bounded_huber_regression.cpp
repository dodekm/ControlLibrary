#include <control_library/bounded_huber_regression.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace control_library;
int main(){
    constexpr Eigen::Index p=24,base=144,m=base+p;constexpr double delta=1.;
    Matrix A=Matrix::Zero(m,p);Vector y(m),sigma(m),r(m),truth(p),l(p),u(p),target(p),g=Vector::Zero(p);
    for(Eigen::Index j=0;j<p;++j){
        if(j%3==0){truth(j)=.2+.01*j;l(j)=-1.;u(j)=1.;target(j)=0.;}
        else if(j%3==1){truth(j)=0.;l(j)=0.;u(j)=1.;target(j)=.4;}
        else{truth(j)=1.;l(j)=-1.;u(j)=1.;target(j)=-.4;}}
    for(Eigen::Index i=0;i<base;++i){sigma(i)=.7+.3*std::cos(.21*i)*std::cos(.21*i);
        r(i)=(i%2?-1.:1.)*(i%4==0?.3:1.5+.25*std::sin(.4*i));
        for(Eigen::Index j=0;j<p;++j){A(i,j)=.5*std::sin(.17*(i+1)*(j+1))+.15*std::cos(.23*(i+2)*(j+1));
            g(j)+=A(i,j)*std::clamp(r(i),-delta,delta)/sigma(i);}}
    for(Eigen::Index j=0;j<p;++j){const Eigen::Index i=base+j;sigma(i)=.8+.1*std::cos(.3*j);
        A(i,j)=12.+4.*std::abs(g(j)-target(j))*sigma(i)/delta;r(i)=(target(j)-g(j))*sigma(i)/A(i,j);}
    y=A*truth-r.cwiseProduct(sigma);
    const auto objective=[&](const Vector& x){const auto residual=(A*x-y).cwiseQuotient(sigma).eval();double f=0.;
        for(Eigen::Index i=0;i<m;++i){const double a=std::abs(residual(i));f+=a<=delta?.5*a*a:delta*(a-.5*delta);}return f;};
    const double expected=objective(truth);
    const auto run=[&](bool warm){BoundedHuberOptions o;o.delta=delta;o.observation_scale=sigma;o.warm_start=warm;
        auto fit=solve_bounded_huber_regression(A,y,l,u,o);
        if(!fit.complete()||(fit.coefficients-truth).cwiseAbs().maxCoeff()>1e-7||std::abs(fit.objective.value-expected)>1e-10||
            fit.relative_kkt>o.relative_kkt_tolerance||fit.scaled_gradient_kkt>o.scaled_gradient_tolerance)
            throw std::runtime_error("Bounded Huber benchmark independent planted certificate mismatch: "+fit.message);
        return fit;};
    const auto warm=run(true),cold=run(false);constexpr int batches=7;std::vector<double> wt,ct;
    const auto time=[&](bool w){const auto begin=std::chrono::steady_clock::now();const auto fit=run(w);const auto& reference=w?warm:cold;
        if(fit.passive_solves!=reference.passive_solves||fit.objective_evaluations!=reference.objective_evaluations||fit.iterations!=reference.iterations)
            throw std::runtime_error("Changed deterministic Huber route");
        return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();};
    for(int k=0;k<batches;++k){if(k%2==0){wt.push_back(time(true));ct.push_back(time(false));}else{ct.push_back(time(false));wt.push_back(time(true));}}
    std::sort(wt.begin(),wt.end());std::sort(ct.begin(),ct.end());
    const auto print=[&](const char* name,const BoundedHuberResult& fit,double ms){std::cout<<name<<" ms "<<ms<<" outer/evals/passive solves "<<fit.iterations<<'/'<<fit.objective_evaluations<<'/'<<fit.passive_solves
        <<" relative/scaled KKT "<<fit.relative_kkt<<'/'<<fit.scaled_gradient_kkt<<" parameter error "<<(fit.coefficients-truth).cwiseAbs().maxCoeff()<<" obj "<<fit.objective.value<<'\n';};
    std::cout<<std::setprecision(12);print("Warm",warm,wt[batches/2]);print("Cold",cold,ct[batches/2]);
    std::cout<<"Elapsed ratio cold/warm "<<ct[batches/2]/wt[batches/2]<<" max warm-cold coefficient difference "<<(warm.coefficients-cold.coefficients).cwiseAbs().maxCoeff()
        <<" objective difference "<<std::abs(warm.objective.value-cold.objective.value)<<'\n';
}
