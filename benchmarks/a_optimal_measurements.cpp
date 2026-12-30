#include <control_library/a_optimal_measurements.hpp>
#include <Eigen/Cholesky>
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
struct Reference {std::vector<Index> ids;std::vector<double> gains;double prior,final;Matrix information;};
Reference independent(const Matrix& A,const AOptimalMeasurementOptions& o){
    const Index p=A.cols(),n=A.rows();Matrix a=A;
    if(o.parameter_scales.size())a.array().rowwise()*=o.parameter_scales.transpose().array();
    if(o.standard_deviations.size())a.array().colwise()/=o.standard_deviations.array();
    const Matrix C=o.contrasts.size()?o.contrasts:Matrix::Identity(p,p);
    const Matrix R=o.prior_information_root.size()?o.prior_information_root:Matrix::Identity(p,p);
    Matrix f=R.transpose()*R;f*=std::scalbn(1.,2*o.prior_root_exponent);
    std::vector<unsigned char> used(static_cast<std::size_t>(n));Reference out;
    Eigen::LLT<Matrix> llt(f);
    if(llt.info()!=Eigen::Success)throw std::runtime_error("Independent prior LLT failed");
    out.prior=(C*llt.solve(C.transpose())).trace();
    for(Index k=0;k<o.measurement_count;++k){
        llt.compute(f);if(llt.info()!=Eigen::Success)throw std::runtime_error("Independent LLT update failed");
        std::vector<double> score(static_cast<std::size_t>(n),-1.);double best=0.;
        // Independent conventional ordinary implementation: form the
        // actual information matrix, factor afresh each selected row,
        // solve each candidate separately and compute its marginal.
        for(Index j=0;j<n;++j)if(!used[static_cast<std::size_t>(j)]){
            const Vector v=llt.solve(a.row(j).transpose());
            const double x=(C*v).squaredNorm()/(1.+a.row(j).dot(v));
            score[static_cast<std::size_t>(j)]=x;best=std::max(best,x);
        }
        Index j=0;while(j<n&&(used[static_cast<std::size_t>(j)]||score[static_cast<std::size_t>(j)]<best*(1.-o.relative_score_tolerance)))++j;
        if(j>=n)throw std::runtime_error("Independent selection failed");
        used[static_cast<std::size_t>(j)]=1;out.ids.push_back(j);out.gains.push_back(score[static_cast<std::size_t>(j)]);
        f.noalias()+=a.row(j).transpose()*a.row(j);
    }
    llt.compute(f);if(llt.info()!=Eigen::Success)throw std::runtime_error("Independent final LLT failed");
    out.final=(C*llt.solve(C.transpose())).trace();out.information=std::move(f);return out;
}
template<class F> auto timed(F f){const auto start=Clock::now();auto r=f();
    return std::pair{std::move(r),std::chrono::duration<double,std::milli>(Clock::now()-start).count()};}
double median(std::vector<double> x){std::sort(x.begin(),x.end());return x[x.size()/2];}
void check(bool yes,const char* what){if(!yes)throw std::runtime_error(what);}
void coupled(){
    constexpr Index n=768,p=24,k=24,c=12;Matrix A(n,p);AOptimalMeasurementOptions o;o.measurement_count=k;
    std::mt19937_64 gen(0x2287d);std::normal_distribution<double> normal(0.,1.);
    o.prior_information_root=Matrix::Zero(p,p);o.contrasts.resize(c,p);
    o.parameter_scales.resize(p);o.standard_deviations.resize(n);
    for(Index j=0;j<p;++j){
        o.prior_information_root(j,j)=1.+.1*static_cast<double>(j%5);
        for(Index i=0;i<j;++i)o.prior_information_root(i,j)=.04*normal(gen);
        for(Index i=0;i<n;++i)A(i,j)=normal(gen);
        for(Index i=0;i<c;++i)o.contrasts(i,j)=normal(gen);
        o.parameter_scales(j)=std::exp(.2*normal(gen));
    }
    for(Index i=0;i<n;++i)o.standard_deviations(i)=std::exp(.2*normal(gen));
    auto scalar_o=o;scalar_o.batch_scores=false;
    const auto warm=select_a_optimal_measurements(A,o),warm_scalar=select_a_optimal_measurements(A,scalar_o);
    const auto ref=independent(A,o);
    check(warm.complete()&&warm_scalar.complete()&&warm.selected_indices==warm_scalar.selected_indices&&warm.selected_indices==ref.ids,"warm coupled matched design");
    std::vector<double> bm,sm,im,paired,ind_paired;double max_gain=0.,max_trace=0.,max_info=0.,max_consistency=0.,checksum=0.;
    std::size_t scores=0,batch_pairs=0,scalar_pairs=0,checks=0;
    for(int run=0;run<7;++run){
        AOptimalMeasurementResult b,s;double ba,sa;
        if(run%2==0){
            auto a=timed([&]{return select_a_optimal_measurements(A,o);});b=std::move(a.first);ba=a.second;
            auto d=timed([&]{return select_a_optimal_measurements(A,scalar_o);});s=std::move(d.first);sa=d.second;
        }else{
            auto d=timed([&]{return select_a_optimal_measurements(A,scalar_o);});s=std::move(d.first);sa=d.second;
            auto a=timed([&]{return select_a_optimal_measurements(A,o);});b=std::move(a.first);ba=a.second;
        }
        auto direct=timed([&]{return independent(A,o);});
        bm.push_back(ba);sm.push_back(sa);im.push_back(direct.second);paired.push_back(sa/ba);ind_paired.push_back(direct.second/ba);
        check(b.complete()&&s.complete()&&b.selected_indices==s.selected_indices&&b.selected_indices==direct.first.ids,"matched coupled support");
        check(b.candidate_solve_pairs==static_cast<std::size_t>(k)&&s.candidate_solve_pairs==b.score_evaluations&&s.score_evaluations==b.score_evaluations,"batch actual pair count");
        scores=b.score_evaluations;batch_pairs=b.candidate_solve_pairs;scalar_pairs=s.candidate_solve_pairs;checks=b.information_verifications;
        for(Index j=0;j<k;++j){
            const double target=direct.first.gains[static_cast<std::size_t>(j)];
            max_gain=std::max(max_gain,std::abs(b.marginal_trace_reductions[static_cast<std::size_t>(j)].value-target)/(1.+target));
            max_gain=std::max(max_gain,std::abs(s.marginal_trace_reductions[static_cast<std::size_t>(j)].value-target)/(1.+target));
        }
        max_trace=std::max(max_trace,std::abs(b.final_trace.value-direct.first.final)/(1.+direct.first.final));
        max_trace=std::max(max_trace,std::abs(s.final_trace.value-direct.first.final)/(1.+direct.first.final));
        max_trace=std::max(max_trace,std::abs(b.total_trace_reduction.value-(direct.first.prior-direct.first.final))/(1.+direct.first.prior));
        const Matrix f=b.information_root.transpose()*b.information_root*std::scalbn(1.,2*b.information_root_exponent);
        max_info=std::max(max_info,(f-direct.first.information).norm()/direct.first.information.norm());
        max_consistency=std::max(max_consistency,b.maximum_trace_consistency_error);
        checksum+=b.final_trace.value+s.total_trace_reduction.value+direct.first.final;
        std::cout<<"coupled pair="<<run<<" batch_ms="<<ba<<" scalar_ms="<<sa<<" independent_llt_ms="<<direct.second<<'\n';
    }
    check(max_gain<1e-11&&max_trace<1e-11&&max_info<1e-12&&max_consistency<1e-11,"coupled matched numerical accuracy");
    std::cout<<std::setprecision(12)<<"coupled n="<<n<<" p="<<p<<" contrasts="<<c<<" selected="<<k<<" scores="<<scores<<" batch_pairs="<<batch_pairs
        <<" scalar_pairs="<<scalar_pairs<<" original_info_checks="<<checks<<" max_relative_gain="<<max_gain<<" max_trace_error="<<max_trace
        <<" max_information_error="<<max_info<<" max_consistency="<<max_consistency<<" median_batch_ms="<<median(bm)<<" median_scalar_ms="<<median(sm)
        <<" median_independent_ms="<<median(im)<<" scalar_over_batch="<<median(sm)/median(bm)<<" independent_over_batch="<<median(im)/median(bm)
        <<" paired_min="<<*std::min_element(paired.begin(),paired.end())<<" paired_max="<<*std::max_element(paired.begin(),paired.end())
        <<" ind_paired_min="<<*std::min_element(ind_paired.begin(),ind_paired.end())<<" ind_paired_max="<<*std::max_element(ind_paired.begin(),ind_paired.end())
        <<" checksum="<<checksum<<'\n';
}
void disjoint(){
    constexpr Index n=4096,p=64,k=64;Matrix A=Matrix::Zero(n,p);AOptimalMeasurementOptions o;o.measurement_count=k;
    for(Index i=0;i<n;++i)A(i,i%p)=.8+.0001*static_cast<double>(i);
    auto eager_o=o;eager_o.reuse_disjoint_scores=false;
    const auto warm=select_a_optimal_measurements(A,o),warm_eager=select_a_optimal_measurements(A,eager_o);
    check(warm.complete()&&warm_eager.complete()&&warm.selected_indices==warm_eager.selected_indices,"warm axis benchmark");
    std::vector<double> cm,em,paired;std::size_t cached=0,eager=0;double checksum=0.;
    for(int run=0;run<7;++run){
        AOptimalMeasurementResult c,e;double ca,ea;
        if(run%2==0){
            auto a=timed([&]{return select_a_optimal_measurements(A,o);});c=std::move(a.first);ca=a.second;
            auto b=timed([&]{return select_a_optimal_measurements(A,eager_o);});e=std::move(b.first);ea=b.second;
        }else{
            auto b=timed([&]{return select_a_optimal_measurements(A,eager_o);});e=std::move(b.first);ea=b.second;
            auto a=timed([&]{return select_a_optimal_measurements(A,o);});c=std::move(a.first);ca=a.second;
        }
        check(c.complete()&&e.complete()&&c.selected_indices==e.selected_indices&&c.final_trace.value==e.final_trace.value&&c.score_evaluations<e.score_evaluations,"matched axis scores");
        for(Index j=0;j<k;++j)check(c.marginal_trace_reductions[static_cast<std::size_t>(j)].value==e.marginal_trace_reductions[static_cast<std::size_t>(j)].value,"matched exact cached score");
        cached=c.score_evaluations;eager=e.score_evaluations;checksum+=c.final_trace.value+e.total_trace_reduction.value;
        cm.push_back(ca);em.push_back(ea);paired.push_back(ea/ca);
        std::cout<<"disjoint pair="<<run<<" cached_ms="<<ca<<" eager_ms="<<ea<<'\n';
    }
    std::cout<<"disjoint n="<<n<<" p="<<p<<" selected="<<k<<" cached_scores="<<cached<<" eager_scores="<<eager
        <<" median_cached_ms="<<median(cm)<<" median_eager_ms="<<median(em)<<" eager_over_cached="<<median(em)/median(cm)
        <<" paired_min="<<*std::min_element(paired.begin(),paired.end())<<" paired_max="<<*std::max_element(paired.begin(),paired.end())
        <<" checksum="<<checksum<<'\n';
}
}
int main(){try{coupled();disjoint();return 0;}
catch(const std::exception& e){std::cerr<<"A-optimal benchmark failed: "<<e.what()<<'\n';return 1;}}
