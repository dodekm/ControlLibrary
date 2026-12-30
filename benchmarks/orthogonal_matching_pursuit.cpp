#include <control_library/orthogonal_matching_pursuit.hpp>
#include <Eigen/QR>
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
using Index=Eigen::Index;
using Clock=std::chrono::steady_clock;
struct Reference {std::vector<Index> support;std::vector<Vector> coefs;std::vector<double> norms;};
Reference direct_refactor(const Matrix& A,const Vector& b,Index maximum,double tie){
    Matrix unit=A;for(Index j=0;j<A.cols();++j)unit.col(j)/=A.col(j).norm();
    std::vector<unsigned char> used(static_cast<std::size_t>(A.cols()),0);Vector r=b;Reference out;
    for(Index k=0;k<maximum;++k){
        Vector scores=(unit.transpose()*r).cwiseAbs();
        for(Index j=0;j<A.cols();++j)if(used[static_cast<std::size_t>(j)])scores(j)=-1.;
        const double best=scores.maxCoeff();Index j=0;while(j<A.cols()&&scores(j)<best*(1.-tie))++j;
        if(j>=A.cols())throw std::runtime_error("Unmatched direct score");
        used[static_cast<std::size_t>(j)]=1;out.support.push_back(j);Matrix D(A.rows(),k+1);
        for(Index l=0;l<=k;++l)D.col(l)=A.col(out.support[static_cast<std::size_t>(l)]);
        Vector c=D.colPivHouseholderQr().solve(b);r=b-D*c;out.coefs.push_back(c);out.norms.push_back(r.norm());
    }
    return out;
}
template<class F> auto timed(F f){const auto start=Clock::now();auto r=f();
    return std::pair{std::move(r),std::chrono::duration<double,std::milli>(Clock::now()-start).count()};}
double median(std::vector<double> x){std::sort(x.begin(),x.end());return x[x.size()/2];}
void check(bool yes,const char* what){if(!yes)throw std::runtime_error(what);}
}
int main(){try{
    constexpr Index m=384,n=128,k=24;Matrix A(m,n);Vector b(m);
    std::mt19937_64 gen(0x5812a);std::normal_distribution<double> normal(0.,1.);
    for(Index j=0;j<n;++j)for(Index i=0;i<m;++i)A(i,j)=std::ldexp(normal(gen),static_cast<int>(j%9)-4);
    for(Index j=1;j<n;++j)A.col(j)+=.12*A.col(j-1);
    for(Index i=0;i<m;++i)b(i)=normal(gen);
    for(Index j=0;j<k;++j)b.noalias()+=(2.5+.6*normal(gen))/A.col(j).norm()*static_cast<double>(m)*.05*A.col(j);
    OrthogonalMatchingPursuitOptions o,exact_o=o,row_o=o;
    exact_o.force_exact_scores=true;row_o.force_exact_residuals=true;
    const auto warm=orthogonal_matching_pursuit(A,b,k,o);
    const auto warm_exact=orthogonal_matching_pursuit(A,b,k,exact_o);
    const auto warm_rows=orthogonal_matching_pursuit(A,b,k,row_o);
    const auto warm_direct=direct_refactor(A,b,k,o.relative_score_tie_tolerance);
    check(warm.complete()&&warm_exact.complete()&&warm.support==warm_exact.support&&warm_rows.complete()&&warm.support==warm_rows.support&&warm.support==warm_direct.support,"warm matched path");
    std::vector<double> guarded_ms,exact_ms,row_ms,direct_ms,paired,row_paired;
    double max_coef=0.,max_norm=0.,max_exact_score=0.,max_kkt=0.,max_rows_error=0.;
    std::size_t scored=0,raw_guarded=0,raw_forced=0,qr_extensions=0,refit_solves=0,screened_rows=0,exact_rows=0,forced_rows=0;
    double checksum=0.;
    for(int run=0;run<7;++run){
        OrthogonalMatchingPursuitResult g,e,f;double ga,ea,fa;
        if(run%2==0){
            auto a=timed([&]{return orthogonal_matching_pursuit(A,b,k,o);});g=std::move(a.first);ga=a.second;
            auto r=timed([&]{return orthogonal_matching_pursuit(A,b,k,row_o);});f=std::move(r.first);fa=r.second;
            auto d=timed([&]{return orthogonal_matching_pursuit(A,b,k,exact_o);});e=std::move(d.first);ea=d.second;
        }else{
            auto d=timed([&]{return orthogonal_matching_pursuit(A,b,k,exact_o);});e=std::move(d.first);ea=d.second;
            auto r=timed([&]{return orthogonal_matching_pursuit(A,b,k,row_o);});f=std::move(r.first);fa=r.second;
            auto a=timed([&]{return orthogonal_matching_pursuit(A,b,k,o);});g=std::move(a.first);ga=a.second;
        }
        auto d=timed([&]{return direct_refactor(A,b,k,o.relative_score_tie_tolerance);});
        guarded_ms.push_back(ga);exact_ms.push_back(ea);row_ms.push_back(fa);direct_ms.push_back(d.second);paired.push_back(ea/ga);row_paired.push_back(fa/ga);
        check(g.complete()&&e.complete()&&f.complete()&&g.support==e.support&&g.support==f.support&&g.support==d.first.support&&g.coefficients==e.coefficients,"matched exact scoring and independent direct support");
        check(g.exact_scores<e.exact_scores&&g.rank_rejections==0&&g.qr_extensions==static_cast<std::size_t>(k),"actual work counts");
        scored=g.candidate_scores;raw_guarded=g.exact_scores;raw_forced=e.exact_scores;qr_extensions=g.qr_extensions;refit_solves=g.refit_solves;
        screened_rows=g.screened_residual_rows;exact_rows=g.exact_residual_rows;forced_rows=f.exact_residual_rows;
        check(screened_rows>0&&f.screened_residual_rows==0&&exact_rows<forced_rows,"actual guarded/forced exact row work");
        for(Index s=0;s<k;++s){
            const auto& gp=g.path[static_cast<std::size_t>(s)];const auto& ep=e.path[static_cast<std::size_t>(s)];
            const auto& ref=d.first.coefs[static_cast<std::size_t>(s)];const auto& fp=f.path[static_cast<std::size_t>(s)];
            check(gp.coefficients==ep.coefficients&&gp.residual_norm.value==ep.residual_norm.value,"identical guarded/forced exact refit");
            max_exact_score=std::max(max_exact_score,std::abs(gp.selected_score.value-ep.selected_score.value));
            max_coef=std::max(max_coef,(gp.coefficients-ref).norm()/(1.+ref.norm()));
            max_rows_error=std::max(max_rows_error,(gp.coefficients-fp.coefficients).norm()/(1.+ref.norm()));
            check(std::abs(gp.residual_norm.value-fp.residual_norm.value)<1e-11&&fp.relative_fit_residual<=row_o.relative_fit_tolerance,"matched forced exact row fit");
            max_norm=std::max(max_norm,std::abs(gp.residual_norm.value-d.first.norms[static_cast<std::size_t>(s)]));
            Matrix D(m,s+1);for(Index i=0;i<=s;++i)D.col(i)=A.col(g.support[static_cast<std::size_t>(i)]);
            const auto rr=(b-D*gp.coefficients).eval();const auto f=(D.cwiseAbs().transpose()*(b.cwiseAbs()+D.cwiseAbs()*gp.coefficients.cwiseAbs())).eval();
            const auto score=(D.transpose()*rr).eval();for(Index i=0;i<=s;++i)max_kkt=std::max(max_kkt,std::abs(score(i))/f(i));
        }
        checksum+=g.coefficients.norm()+e.residual_norm.value+d.first.norms.back();
        std::cout<<"pair="<<run<<" guarded_ms="<<ga<<" forced_exact_ms="<<ea<<" forced_rows_ms="<<fa<<" independent_qr_ms="<<d.second<<'\n';
    }
    check(max_coef<1e-12&&max_norm<1e-11&&max_exact_score==0.&&max_kkt<1e-11&&max_rows_error<1e-12,"matched numerical accuracy");
    std::cout<<std::setprecision(12)<<"m="<<m<<" n="<<n<<" selected="<<k<<" score_calls_guarded="<<scored
        <<" exact_reductions_guarded="<<raw_guarded<<" exact_reductions_forced="<<raw_forced
        <<" qr_extensions="<<qr_extensions<<" direct_full_factorizations="<<k<<" refit_solves="<<refit_solves
        <<" screened_residual_rows="<<screened_rows<<" guarded_exact_residual_rows="<<exact_rows<<" forced_exact_residual_rows="<<forced_rows
        <<" max_relative_coeff_error="<<max_coef<<" max_relative_forced_rows_error="<<max_rows_error<<" max_residual_norm_error="<<max_norm
        <<" exact_score_error="<<max_exact_score<<" max_independent_kkt="<<max_kkt
        <<" median_guarded_ms="<<median(guarded_ms)<<" median_forced_exact_ms="<<median(exact_ms)
        <<" median_forced_rows_ms="<<median(row_ms)<<" rows_over_guarded="<<median(row_ms)/median(guarded_ms)
        <<" row_paired_min="<<*std::min_element(row_paired.begin(),row_paired.end())<<" row_paired_max="<<*std::max_element(row_paired.begin(),row_paired.end())
        <<" median_independent_qr_ms="<<median(direct_ms)<<" forced_over_guarded="<<median(exact_ms)/median(guarded_ms)
        <<" direct_over_guarded="<<median(direct_ms)/median(guarded_ms)
        <<" paired_min="<<*std::min_element(paired.begin(),paired.end())<<" paired_max="<<*std::max_element(paired.begin(),paired.end())
        <<" checksum="<<checksum<<'\n';return 0;
}catch(const std::exception& e){std::cerr<<"OMP benchmark failed: "<<e.what()<<'\n';return 1;}}
