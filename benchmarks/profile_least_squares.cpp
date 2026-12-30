#include <control_library/profile_least_squares.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace control_library;
int main() {
    constexpr Eigen::Index nuisance=12,rows=nuisance*4+2,points=121;
    const Vector grid=Vector::LinSpaced(points,-1.,1.);
    const auto target=[](Eigen::Index j,double t){return std::exp(.15*j+(.65+.025*j)*t);};
    const auto f=[&](const Vector& x) {
        Vector r(rows);
        for(Eigen::Index j=0;j<nuisance;++j)
            for(Eigen::Index k=0;k<4;++k)r(4*j+k)=(1.+.1*k)*(x(j+1)*x(j+1)*x(j+1)-target(j,x(0)));
        r(rows-2)=x(0)*x(0)-.7;r(rows-1)=.3*x(0)-.1;return r;
    };
    const auto jac=[&](const Vector& x) {
        Matrix J=Matrix::Zero(rows,nuisance+1);
        for(Eigen::Index j=0;j<nuisance;++j)for(Eigen::Index k=0;k<4;++k) {
            J(4*j+k,0)=-(1.+.1*k)*(.65+.025*j)*target(j,x(0));
            J(4*j+k,j+1)=(1.+.1*k)*3.*x(j+1)*x(j+1);
        }
        J(rows-2,0)=2.*x(0);J(rows-1,0)=.3;return J;
    };
    Vector reference(nuisance+1);reference(0)=0.;
    for(Eigen::Index j=0;j<nuisance;++j)reference(j+1)=std::cbrt(target(j,0.));
    const double baseline=.7*.7+.1*.1;
    struct Measurement {LeastSquaresProfileResult result;double xerr{},rss_error{},delta_error{};};
    const auto run=[&](bool warm) {
        std::size_t residual=0,gradient=0;
        LeastSquaresProblem p;
        p.residual=[&](const Vector& x){++residual;return f(x);};
        p.jacobian=[&](const Vector& x){++gradient;return jac(x);};
        LeastSquaresProfileOptions o;o.warm_start=warm;o.nuisance.gradient_tolerance=1e-8;
        Measurement m;m.result=profile_nonlinear_least_squares(p,reference,0,grid,{},o);
        if(!m.result.complete()||residual!=m.result.residual_evaluations||gradient!=m.result.jacobian_evaluations) {
            for(const auto& a:m.result.points)if(!a.complete())std::cerr<<"Incomplete t="<<a.fixed_value<<" grad="<<a.nuisance_gradient_norm<<'\n';
            throw std::runtime_error("Incomplete profile benchmark");
        }
        for(Eigen::Index i=0;i<points;++i) {
            const auto& a=m.result.points[static_cast<std::size_t>(i)];const double t=grid(i);
            for(Eigen::Index j=0;j<nuisance;++j)m.xerr=std::max(m.xerr,std::abs(a.parameters(j+1)-std::cbrt(target(j,t))));
            const double expected=std::pow(t*t-.7,2)+std::pow(.3*t-.1,2);
            m.rss_error=std::max(m.rss_error,std::abs(a.sum_squares.value-expected));
            m.delta_error=std::max(m.delta_error,std::abs(a.delta_sum_squares.value-(expected-baseline)));
            if(a.parameters(0)!=t||!a.stationary||m.xerr>2e-9||m.rss_error>1e-12||m.delta_error>1e-12)
                throw std::runtime_error("Independent exact profile reference mismatch");
        }
        return m;
    };
    const auto warm=run(true),cold=run(false);
    constexpr int n=7;std::vector<double> wt,ct;
    const auto time=[&](bool w) {
        const auto start=std::chrono::steady_clock::now();const auto m=run(w);
        const auto& base=w?warm:cold;
        if(m.result.residual_evaluations!=base.result.residual_evaluations||
            m.result.jacobian_evaluations!=base.result.jacobian_evaluations)throw std::runtime_error("Nondeterministic benchmark callbacks");
        return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    };
    for(int k=0;k<n;++k) {
        if(k%2==0){wt.push_back(time(true));ct.push_back(time(false));}
        else{ct.push_back(time(false));wt.push_back(time(true));}
    }
    std::sort(wt.begin(),wt.end());std::sort(ct.begin(),ct.end());
    double xdiff=0.,delta_diff=0.;
    for(std::size_t k=0;k<warm.result.points.size();++k) {
        xdiff=std::max(xdiff,(warm.result.points[k].parameters-cold.result.points[k].parameters).cwiseAbs().maxCoeff());
        delta_diff=std::max(delta_diff,std::abs(warm.result.points[k].delta_sum_squares.value-cold.result.points[k].delta_sum_squares.value));
    }
    const auto print=[&](const char* name,const Measurement& m,double ms){std::cout<<name<<" ms "<<ms
        <<" residual/Jacobian calls "<<m.result.residual_evaluations<<'/'<<m.result.jacobian_evaluations
        <<" max nuisance/RSS/delta errors "<<m.xerr<<'/'<<m.rss_error<<'/'<<m.delta_error<<'\n';};
    std::cout<<std::setprecision(12);print("Warm",warm,wt[n/2]);print("Cold",cold,ct[n/2]);
    std::cout<<"Elapsed ratio cold/warm "<<ct[n/2]/wt[n/2]<<" max warm-cold nuisance difference "<<xdiff
        <<" delta RSS difference "<<delta_diff<<'\n';
}
