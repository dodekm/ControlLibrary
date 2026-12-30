#include <control_library/a_optimal_measurements.hpp>
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace control_library;
namespace {
using Index=Eigen::Index;
constexpr double inf=std::numeric_limits<double>::infinity();
void check(bool yes,const char* what){if(!yes)throw std::runtime_error(what);}
void near(double got,double want,double tol,const char* what){
    if(!std::isfinite(got)||std::abs(got-want)>tol*(1.+std::abs(want))){
        std::cerr<<what<<" actual="<<got<<" expected="<<want<<'\n';throw std::runtime_error(what);}
}
void relative(double got,double want,double tol,const char* what){
    if(!std::isfinite(got)||std::abs(got-want)>tol*std::abs(want)){
        std::cerr<<what<<" actual="<<got<<" expected="<<want<<'\n';throw std::runtime_error(what);}
}
double unscale(const AOptimalTraceQuantity& a,int e){return std::scalbn(a.fraction,a.exponent-e);}
void rational(){
    Matrix A(2,2);A<<1.,0.,0.,3.;AOptimalMeasurementOptions o;o.measurement_count=1;o.prior_information_root=Matrix::Zero(2,2);
    o.prior_information_root.diagonal()<<1.,2.;
    auto r=select_a_optimal_measurements(A,o);
    check(r.complete()&&r.exact_disjoint_path&&r.selected_indices==std::vector<Index>{0},"A-optimal distinct criterion");
    // D-optimal q scores are 1 and 9/4, so D chooses row 1.
    // The A-optimal trace reductions are 1/2 and 9/52.
    near(r.prior_trace.value,1.25,1e-14,"prior A trace");
    near(r.final_trace.value,.75,1e-14,"posterior A trace");
    near(r.total_trace_reduction.value,.5,1e-14,"first A gain");
    check(r.factor_updates==1&&r.score_evaluations==2&&r.information_root_available,"actual diagonal work");
    o.contrasts.resize(1,2);o.contrasts<<0.,1.;r=select_a_optimal_measurements(A,o);
    check(r.complete()&&r.selected_indices==std::vector<Index>{1},"contrast-weighted changes design");
    near(r.prior_trace.value,.25,1e-14,"contrast prior");
    near(r.final_trace.value,1./13.,1e-14,"contrast posterior");
    near(r.total_trace_reduction.value,9./52.,1e-14,"contrast gain");

    // Greedy A-opt is not a cardinality-combinatorial optimum:
    // first row norm 18 wins over 9 and 9, but combining last
    // two gives the strictly smaller posterior trace 1/5.
    A.resize(3,2);A<<3.,3.,3.,0.,0.,3.;o={};o.measurement_count=2;
    r=select_a_optimal_measurements(A,o);
    check(r.complete()&&!r.exact_disjoint_path&&r.selected_indices==std::vector<Index>{0,1},"greedy deterministic coupled path");
    near(r.marginal_trace_reductions[0].value,18./19.,1e-14,"first coupled marginal");
    near(r.final_trace.value,29./109.,1e-13,"greedy posterior trace");
    near(r.total_trace_reduction.value,2.-29./109.,1e-13,"sum of greedy gains");
    double best=inf;std::vector<Index> subset;
    for(Index i=0;i<3;++i)for(Index j=i+1;j<3;++j){
        Matrix f=Matrix::Identity(2,2)+A.row(i).transpose()*A.row(i)+A.row(j).transpose()*A.row(j);
        const double t=f.ldlt().solve(Matrix::Identity(2,2)).trace();if(t<best){best=t;subset={i,j};}}
    check(subset==std::vector<Index>{1,2}&&best<r.final_trace.value,"independent exhaustive better subset");
    near(best,.2,1e-14,"global cardinality witness trace");
    check(r.full_score_refreshes==2&&r.candidate_solve_pairs==2&&r.factor_updates==2&&r.relative_information_error<1e-14,"coupled batch work and verification");

    A.resize(3,2);A<<1.,0.,0.,1.,1.,1.;o={};o.measurement_count=1;
    o.prior_information_root.resize(2,2);o.prior_information_root<<2.,1.,0.,1.;
    o.contrasts.resize(1,2);o.contrasts<<1.,2.;
    r=select_a_optimal_measurements(A,o);
    check(r.complete()&&!r.exact_disjoint_path&&r.selected_indices==std::vector<Index>{1},"coupled contrast rational");
    // Prior P=[[1/2,-1/2],[-1/2,1]]. Gains 1/6,9/8,2/3.
    near(r.prior_trace.value,5./2.,1e-14,"coupled prior trace");
    near(r.total_trace_reduction.value,9./8.,1e-14,"coupled contrast marginal");
    near(r.final_trace.value,11./8.,1e-14,"coupled contrast trace after");
    Matrix f=r.information_root.transpose()*r.information_root;
    for(Index i=0;i<f.size();++i)f.data()[i]=std::scalbn(f.data()[i],2*r.information_root_exponent);
    Matrix expected(2,2);expected<<4.,2.,2.,3.;
    check((f-expected).norm()<1e-13,"returned regularized physical information");
    const auto first=r;
    // Simultaneous physical unit and noise rescaling does not alter the
    // supplied scaled measurement metric.
    o.parameter_scales.resize(2);o.parameter_scales<<0x1p900,0x1p-900;
    o.standard_deviations.resize(3);o.standard_deviations<<2.,.5,1.;
    for(Index i=0;i<A.rows();++i)for(Index j=0;j<A.cols();++j)A(i,j)=A(i,j)*o.standard_deviations(i)/o.parameter_scales(j);
    r=select_a_optimal_measurements(A,o);
    check(r.complete()&&r.selected_indices==first.selected_indices,"physical units and noise equivalent");
    near(r.total_trace_reduction.value,first.total_trace_reduction.value,1e-14,"extreme scale equivalent score");
    // Scale the entire coupled information problem, not only
    // individual columns. Selection is unchanged while covariance
    // trace and every marginal carry twice the inverse root exponent.
    A.resize(3,2);A<<1.,0.,0.,1.,1.,1.;
    o.parameter_scales.resize(0);o.standard_deviations.resize(0);
    for(const int exponent:{-900,900}){
        o.prior_root_exponent=exponent;
        const Matrix scaled=A.unaryExpr([&](double v){return std::scalbn(v,exponent);});
        r=select_a_optimal_measurements(scaled,o);
        check(r.complete()&&r.selected_indices==first.selected_indices&&!r.exact_disjoint_path,"coupled global exponent invariant");
        near(unscale(r.prior_trace,-2*exponent),2.5,2e-14,"scaled coupled prior");
        near(unscale(r.total_trace_reduction,-2*exponent),9./8.,2e-14,"scaled coupled gain");
        near(unscale(r.final_trace,-2*exponent),11./8.,2e-14,"scaled coupled final trace");
    }

    A.resize(3,2);A<<1.,0.,0.,1.,1.,1.;o={};o.measurement_count=3;o.contrasts=Matrix::Zero(1,2);
    r=select_a_optimal_measurements(A,o);
    check(r.complete()&&r.selected_indices==std::vector<Index>{0,1,2}&&r.prior_trace.fraction==0.&&r.final_trace.fraction==0.&&r.total_trace_reduction.fraction==0.,"zero contrast objective deterministic");
}
void range_and_budget(){
    Matrix A(2,2);A<<0x1p-1000,0.,0.,3.*0x1p-1000;
    AOptimalMeasurementOptions o;o.measurement_count=1;o.prior_information_root=Matrix::Zero(2,2);
    o.prior_information_root.diagonal()<<1.,2.;o.prior_root_exponent=-1000;
    auto r=select_a_optimal_measurements(A,o);
    check(r.complete()&&r.selected_indices==std::vector<Index>{0}&&std::isinf(r.prior_trace.value)&&std::isinf(r.total_trace_reduction.value),"above-range trace and gain retained");
    near(unscale(r.prior_trace,2000),1.25,1e-14,"scaled prior above range");
    near(unscale(r.total_trace_reduction,2000),.5,1e-14,"scaled gain above range");
    near(unscale(r.final_trace,2000),.75,1e-14,"scaled posterior above range");
    A<<0x1p1000,0.,0.,3.*0x1p1000;o.prior_root_exponent=1000;
    r=select_a_optimal_measurements(A,o);
    check(r.complete()&&r.selected_indices==std::vector<Index>{0}&&r.total_trace_reduction.value==0.&&r.total_trace_reduction.fraction!=0.,"below-range gain not a zero score");
    near(unscale(r.total_trace_reduction,-2000),.5,1e-14,"scaled below-range gain");

    A<<0x1p-900,0.,0.,0x1p900;o={};o.measurement_count=1;o.prior_information_root=Matrix::Zero(2,2);
    o.prior_information_root.diagonal()<<0x1p-900,0x1p900;
    r=select_a_optimal_measurements(A,o);
    check(r.complete()&&r.selected_indices==std::vector<Index>{0}&&!r.information_root_available&&r.log_information_root_diagonal.allFinite(),"independent axes no common root");
    near(unscale(r.total_trace_reduction,1800),.5,1e-14,"dominant axis trace gain");

    A=Matrix::Constant(4,1,0x1p-30);o={};o.measurement_count=4;r=select_a_optimal_measurements(A,o);
    check(r.complete()&&r.prior_trace.value==1.&&r.final_trace.value==1.&&r.total_trace_reduction.fraction>0.,"tiny aggregate trace reduction not lost in subtraction");
    relative(r.total_trace_reduction.value,4.*0x1p-60,1e-14,"tiny repeated gain");

    // Contrast cancellation hides a small positive projected numerator
    // between large opposing represented values.
    A=Matrix::Ones(1,3);o={};o.measurement_count=1;o.contrasts.resize(1,3);o.contrasts<<0x1p800,1.,-0x1p800;
    r=select_a_optimal_measurements(A,o);
    check(r.complete()&&!r.exact_disjoint_path&&std::isinf(r.prior_trace.value),"hidden contrast score");
    near(r.total_trace_reduction.value,.25,1e-14,"hidden contrast exact numerator");
    A.resize(1,3);A<<0.,.25,1.;o.contrasts<<0x1p600,0x1p-473,0.;
    r=select_a_optimal_measurements(A,o);
    check(r.complete()&&r.total_trace_reduction.value>0.,"below-range normalized contrast numerator restored by physical exponent");
    relative(r.total_trace_reduction.value,0x1p-950/2.0625,2e-14,"physical restored contrast gain");

    // Tiny coupled normalized measurement: no rounded q or covariance
    // trace subtraction should erase the positive score.
    A.resize(1,2);A<<0x1p-1000,0x1p-1000;o={};o.measurement_count=1;
    r=select_a_optimal_measurements(A,o);
    check(r.complete()&&!r.exact_disjoint_path&&r.total_trace_reduction.value==0.&&r.total_trace_reduction.fraction>0.,"tiny coupled scaled score");
    near(unscale(r.total_trace_reduction,-1999),1.,1e-14,"tiny coupled physical exponent");

    A.resize(1,2);A<<1e7,1e7;o={};o.measurement_count=1;o.maximum_root_condition=1e5;
    r=select_a_optimal_measurements(A,o);
    check(!r.complete()&&r.selected_indices.empty()&&r.information_root_available&&r.factor_updates==0&&r.final_trace.value==2.,"unresolved posterior rejected transactionally");
    A.resize(2,2);A<<10.,.1,9.,.1;o.measurement_count=2;o.maximum_root_condition=12.;
    r=select_a_optimal_measurements(A,o);
    check(!r.complete()&&r.selected_indices==std::vector<Index>{0}&&r.factor_updates==1&&r.information_root_available,"rejected second update retains first verified prefix");
    const Matrix accepted=(r.information_root.transpose()*r.information_root)*std::scalbn(1.,2*r.information_root_exponent);
    const Matrix expected=Matrix::Identity(2,2)+A.row(0).transpose()*A.row(0);
    check((accepted-expected).norm()<1e-12&&r.relative_information_error<=o.root_verification_tolerance,"retained prefix information verified");
    A.resize(1,2);A<<1e7,1e7;o.measurement_count=1;o.maximum_root_condition=1e5;
    o.prior_information_root.resize(2,2);o.prior_information_root<<1.,1.,0.,1e-14;
    r=select_a_optimal_measurements(A,o);
    check(!r.complete()&&r.selected_indices.empty()&&!r.information_root_available&&!r.trace_available,"unresolved coupled prior refused");
    o={};o.measurement_count=1;o.prior_information_root.resize(2,2);o.prior_information_root<<0x1p900,1.,0.,0x1p-900;
    r=select_a_optimal_measurements(A,o);check(!r.complete()&&r.selected_indices.empty(),"coupled irreversible scaling refused");

    A.resize(3,2);A<<1.,1.,1.,0.,0.,1.;o={};o.measurement_count=3;o.maximum_score_evaluations=2;
    r=select_a_optimal_measurements(A,o);
    check(!r.complete()&&r.status==NumericalStatus::max_iterations&&r.score_evaluations==0&&r.selected_indices.empty(),"batch score budget preflight");
    o.maximum_score_evaluations=3;r=select_a_optimal_measurements(A,o);
    check(!r.complete()&&r.score_evaluations==3&&r.selected_indices.size()==1&&r.factor_updates==1&&r.information_root_available,"budget retains accepted root");
    o={};o.measurement_count=3;o.maximum_factor_updates=0;r=select_a_optimal_measurements(A,o);
    check(!r.complete()&&r.status==NumericalStatus::max_iterations&&r.selected_indices.empty()&&r.factor_updates==0,"factor budget");
    A.setZero();r=select_a_optimal_measurements(A,o);
    check(r.complete()&&r.selected_indices==std::vector<Index>{0,1,2}&&r.factor_updates==0&&r.score_evaluations==3&&r.trace_available,"zero rows no factor or redundant score work");
    o={};o.measurement_count=0;A(0,0)=1.;A(0,1)=1.;o.prior_information_root.resize(2,2);o.prior_information_root<<1.,.5,0.,1.;
    r=select_a_optimal_measurements(A,o);
    check(r.complete()&&r.selected_indices.empty()&&r.score_evaluations==0&&r.prior_trace.value==r.final_trace.value,"zero coupled budget no candidate work");

    o={};o.measurement_count=1;o.maximum_workspace_entries=0;bool thrown=false;
    try{(void)select_a_optimal_measurements(A,o);}catch(const std::length_error&){thrown=true;}check(thrown,"invalid workspace budget");
    o={};o.measurement_count=1;o.standard_deviations=Vector::Zero(3);thrown=false;
    try{(void)select_a_optimal_measurements(A,o);}catch(const std::invalid_argument&){thrown=true;}check(thrown,"noise positive required");
    o={};o.prior_information_root=Matrix::Ones(2,2);thrown=false;
    try{(void)select_a_optimal_measurements(A,o);}catch(const std::invalid_argument&){thrown=true;}check(thrown,"strict prior upper triangle");
}
struct Reference {std::vector<Index> indices;std::vector<double> gains;double prior,final;Matrix information;};
Reference independent(const Matrix& A,const AOptimalMeasurementOptions& o){
    const Index p=A.cols(),n=A.rows();const Matrix C=o.contrasts.size()?o.contrasts:Matrix::Identity(p,p);
    Matrix root=o.prior_information_root.size()?o.prior_information_root:Matrix::Identity(p,p);
    root*=std::scalbn(1.,o.prior_root_exponent);
    Matrix f=root.transpose()*root;
    auto trace=[&](const Matrix& m){return (C*m.ldlt().solve(C.transpose())).trace();};
    Reference out;out.prior=trace(f);double current=out.prior;std::vector<bool> used(static_cast<std::size_t>(n),false);
    Matrix a=A;
    if(o.parameter_scales.size())a.array().rowwise()*=o.parameter_scales.transpose().array();
    if(o.standard_deviations.size())a.array().colwise()/=o.standard_deviations.array();
    for(Index step=0;step<o.measurement_count;++step){
        std::vector<double> gains(static_cast<std::size_t>(n),-1.);double best=0.;
        for(Index j=0;j<n;++j)if(!used[static_cast<std::size_t>(j)]){
            const Matrix posterior=f+a.row(j).transpose()*a.row(j);
            const double score=std::max(0.,current-trace(posterior));gains[static_cast<std::size_t>(j)]=score;best=std::max(best,score);
        }
        Index j=0;while(j<n&&(used[static_cast<std::size_t>(j)]||gains[static_cast<std::size_t>(j)]<best*(1.-o.relative_score_tolerance)))++j;
        check(j<n,"independent candidate selection");
        used[static_cast<std::size_t>(j)]=true;out.indices.push_back(j);out.gains.push_back(gains[static_cast<std::size_t>(j)]);
        f.noalias()+=a.row(j).transpose()*a.row(j);current=trace(f);
    }
    out.final=current;out.information=std::move(f);return out;
}
void disjoint_repeated_scalar_terms(){
    // Several repeated candidates per axis, signed amplitudes, one zero
    // contrast and zero rows. The greedy independent-axis formula is checked
    // afresh with scalar long-double arithmetic, not the cached reduction.
    Matrix A=Matrix::Zero(18,3);for(Index i=0;i<16;++i)A(i,i%3)=(i%2?1.:-1.)*(1.+static_cast<double>(i)/8.);
    AOptimalMeasurementOptions o;o.measurement_count=12;o.prior_information_root=Matrix::Identity(3,3);
    o.prior_information_root.diagonal()<<1.,1.5,2.;o.contrasts=Matrix::Zero(2,3);o.contrasts(0,0)=1.;o.contrasts(1,1)=.75;
    o.parameter_scales=Vector::LinSpaced(3,.5,1.);o.standard_deviations=Vector::LinSpaced(18,.75,1.25);
    const auto cached=select_a_optimal_measurements(A,o);o.reuse_disjoint_scores=false;const auto eager=select_a_optimal_measurements(A,o);
    check(cached.complete()&&eager.complete()&&cached.selected_indices==eager.selected_indices&&
          cached.score_evaluations<eager.score_evaluations&&cached.factor_updates==eager.factor_updates&&
          cached.information_root==eager.information_root,"Repeated independent scalar terms leave eager/cached design and factor identical");
    long double info[3]={1.,2.25,4.},weight[3]={1.,.5625,0.};std::vector<bool> used(18,false);
    for(std::size_t k=0;k<cached.selected_indices.size();++k){
        long double best=0.,gain[18]={};for(Index i=0;i<18;++i){if(used[static_cast<std::size_t>(i)]||i>=16)continue;const Index j=i%3;
            const long double a=static_cast<long double>(A(i,j))*o.parameter_scales(j)/o.standard_deviations(i);const long double a2=a*a;
            gain[i]=(weight[j]/info[j])*(a2/(info[j]+a2));best=std::max(best,gain[i]);}
        Index selected=-1;for(Index i=0;i<18;++i)if(!used[static_cast<std::size_t>(i)]&&gain[i]>=best*(1.-o.relative_score_tolerance)){selected=i;break;}
        if(selected<0||selected>=18)throw std::runtime_error("Independent greedy reference selected no valid row");
        check(selected==cached.selected_indices[k],"Repeated independent scalar terms preserve fresh greedy choice");
        near(cached.marginal_trace_reductions[k].value,static_cast<double>(gain[selected]),1e-14,"Repeated independent scalar margin");
        check(cached.marginal_trace_reductions[k].fraction==eager.marginal_trace_reductions[k].fraction&&
              cached.marginal_trace_reductions[k].exponent==eager.marginal_trace_reductions[k].exponent,"Repeated scalar margin bit parity");
        used[static_cast<std::size_t>(selected)]=true;if(selected<16){const Index j=selected%3;const long double a=static_cast<long double>(A(selected,j))*o.parameter_scales(j)/o.standard_deviations(selected);info[j]+=a*a;}
    }
    near(cached.final_trace.value,static_cast<double>(weight[0]/info[0]+weight[1]/info[1]),1e-14,"Repeated independent scalar final trace");
    o.reuse_disjoint_scores=true;o.maximum_score_evaluations=19;const auto prefix=select_a_optimal_measurements(A,o);
    check(prefix.status==NumericalStatus::max_iterations&&prefix.score_evaluations==19&&prefix.selected_indices.size()==1&&
          prefix.selected_indices[0]==cached.selected_indices[0],"Repeated scalar terms preserve score budget prefix");
    o.maximum_score_evaluations=0;const auto none=select_a_optimal_measurements(A,o);
    check(none.status==NumericalStatus::max_iterations&&none.score_evaluations==0&&none.factor_updates==0&&none.selected_indices.empty(),"No score budget prepares no candidate work");
    o.measurement_count=0;const auto empty=select_a_optimal_measurements(A,o);
    check(empty.complete()&&empty.score_evaluations==0&&empty.factor_updates==0&&empty.prior_trace.value==empty.final_trace.value,"Zero count retains prior");
}

void random_references(){
    std::mt19937_64 gen(0x2829a);std::normal_distribution<double> normal(0.,1.);
    std::size_t refs=0,steps=0,batches=0,singles=0;double max_gain=0.,max_trace=0.,max_info=0.,max_modes=0.;
    for(int t=0;t<120;++t){
        const Index p=2+t%6,n=8+t%11,k=1+t%7;Matrix A(n,p);AOptimalMeasurementOptions o;o.measurement_count=k;
        o.prior_information_root=Matrix::Zero(p,p);o.standard_deviations.resize(n);o.parameter_scales.resize(p);
        for(Index j=0;j<p;++j){
            o.prior_information_root(j,j)=.7+std::exp(.15*normal(gen));
            for(Index i=0;i<j;++i)o.prior_information_root(i,j)=.15*normal(gen);
            o.parameter_scales(j)=std::exp(.35*normal(gen));
            for(Index i=0;i<n;++i)A(i,j)=normal(gen);
        }
        for(Index i=0;i<n;++i)o.standard_deviations(i)=std::exp(.35*normal(gen));
        if(t%2){o.contrasts.resize(1+t%p,p);for(Index i=0;i<o.contrasts.size();++i)o.contrasts.data()[i]=normal(gen);}
        o.prior_root_exponent=t%3-1;
        const auto ref=independent(A,o);const auto r=select_a_optimal_measurements(A,o);
        o.batch_scores=false;const auto scalar=select_a_optimal_measurements(A,o);
        if(!r.complete()||!scalar.complete())std::cerr<<"case "<<t<<" batch "<<r.message<<" scalar "<<scalar.message<<'\n';
        check(r.complete()&&scalar.complete()&&r.information_root_available&&scalar.information_root_available&&r.selected_indices==ref.indices&&scalar.selected_indices==ref.indices,"independent coupled posterior trace reference");
        check(r.score_evaluations==scalar.score_evaluations&&r.candidate_solve_pairs==static_cast<std::size_t>(k)&&scalar.candidate_solve_pairs==r.score_evaluations,"batch actual solve count");
        max_trace=std::max(max_trace,std::abs(r.prior_trace.value-ref.prior)/(1.+ref.prior));
        max_trace=std::max(max_trace,std::abs(r.final_trace.value-ref.final)/(1.+ref.final));
        max_trace=std::max(max_trace,std::abs(scalar.final_trace.value-ref.final)/(1.+ref.final));
        for(Index j=0;j<k;++j){
            const double target=ref.gains[static_cast<std::size_t>(j)];
            max_gain=std::max(max_gain,std::abs(r.marginal_trace_reductions[static_cast<std::size_t>(j)].value-target)/(1.+target));
            max_gain=std::max(max_gain,std::abs(scalar.marginal_trace_reductions[static_cast<std::size_t>(j)].value-target)/(1.+target));
            ++steps;
        }
        const Matrix info=(r.information_root.transpose()*r.information_root)*std::scalbn(1.,2*r.information_root_exponent);
        max_info=std::max(max_info,(info-ref.information).norm()/ref.information.norm());
        max_modes=std::max(max_modes,r.maximum_trace_consistency_error);
        check(r.relative_information_error<=o.root_verification_tolerance&&r.maximum_trace_consistency_error<=o.root_verification_tolerance,"actual information and trace checks");
        batches+=r.candidate_solve_pairs;singles+=scalar.candidate_solve_pairs;++refs;
    }
    check(max_gain<1e-12&&max_trace<1e-12&&max_info<1e-12&&max_modes<1e-12,"reference agreement");
    std::cout<<"reference_cases="<<refs<<" selected_steps="<<steps<<" max_gain_rel="<<max_gain<<" max_trace_rel="<<max_trace
        <<" max_information_rel="<<max_info<<" max_consistency="<<max_modes<<" batch_pairs="<<batches<<" scalar_pairs="<<singles<<'\n';
    Matrix A=Matrix::Zero(60,4);for(Index i=0;i<A.rows();++i)A(i,i%4)=1.+.01*static_cast<double>(i);
    AOptimalMeasurementOptions o;o.measurement_count=20;
    const auto cached=select_a_optimal_measurements(A,o);o.reuse_disjoint_scores=false;const auto eager=select_a_optimal_measurements(A,o);
    check(cached.complete()&&eager.complete()&&cached.selected_indices==eager.selected_indices&&cached.score_evaluations<eager.score_evaluations,"disjoint affected-axis score reuse");
    for(std::size_t i=0;i<cached.selected_indices.size();++i)
        check(cached.marginal_trace_reductions[i].value==eager.marginal_trace_reductions[i].value,"cached scalar exact score agreement");
    std::cout<<"disjoint_cached_scores="<<cached.score_evaluations<<" eager_scores="<<eager.score_evaluations<<'\n';
}
}
int main(){try{rational();range_and_budget();disjoint_repeated_scalar_terms();random_references();std::cout<<"A-optimal measurement tests passed\n";return 0;}
catch(const std::exception& e){std::cerr<<"test failed: "<<e.what()<<'\n';return 1;}}
