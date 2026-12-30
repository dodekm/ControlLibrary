#include <control_library/orthogonal_matching_pursuit.hpp>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <cfenv>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace control_library;
namespace {
using Index=Eigen::Index;
using Stop=OrthogonalMatchingPursuitStop;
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
void rational(){
    Matrix A=Matrix::Zero(4,4);A(0,0)=0x1p900;A(1,1)=0x1p-900;A(2,2)=-2.;Vector b(4);b<<3.,-2.,1.,.5;
    auto r=orthogonal_matching_pursuit(A,b,3);
    check(r.complete()&&r.stop==Stop::cardinality_limit&&r.support==std::vector<Index>{0,1,2},"scaled orthogonal path");
    check(r.zero_columns==1&&r.qr_extensions==3&&r.rank_tests==3&&r.path.size()==3,"actual orthogonal work");
    relative(r.coefficients(0),3.*0x1p-900,2e-15,"large column units");
    relative(r.coefficients(1),-2.*0x1p900,2e-15,"small column units");
    near(r.coefficients(2),-.5,0.,"negative column units");
    near(r.residual_norm.value,.5,1e-14,"orthogonal leftover");
    near(r.path[0].selected_score.value,3.,1e-14,"first normalized score");
    near(r.path[1].selected_score.value,2.,1e-14,"second normalized score");
    near(r.path[1].residual_norm.value,std::sqrt(1.25),1e-14,"prefix norm");
    check(r.path[0].coefficients.size()==1&&r.path[2].coefficients.size()==3,"prefix compact ordering");
    check(r.candidate_scores==r.screened_scores+r.exact_scores,"score accounting");

    A=Matrix::Identity(2,2);b=Vector::Ones(2);
    r=orthogonal_matching_pursuit(A,b,2);
    check(r.complete()&&r.support==std::vector<Index>{0,1}&&r.residual.isZero(0.),"exact tie smallest index");
    b(0)=1.-0x1p-40;
    r=orthogonal_matching_pursuit(A,b,1);check(r.complete()&&r.support==std::vector<Index>{1},"distinct scores not a default tie");
    OrthogonalMatchingPursuitOptions o;o.relative_score_tie_tolerance=1e-10;
    r=orthogonal_matching_pursuit(A,b,1,o);check(r.complete()&&r.support==std::vector<Index>{0},"explicit relative tie");
    o={};o.absolute_residual_tolerance=1.;
    r=orthogonal_matching_pursuit(A,b,2,o);check(r.complete()&&r.stop==Stop::residual_tolerance&&r.support.size()==1,"physical residual stop");
    o={};o.absolute_correlation_tolerance=1.;
    r=orthogonal_matching_pursuit(A,b,2,o);check(r.complete()&&r.stop==Stop::correlation_tolerance&&r.support.empty(),"physical normalized correlation stop");

    // The full included support is jointly refitted, rather than doing
    // matching pursuit's single-coordinate correction and freezing it.
    A.resize(2,2);A<<1.,1.,0.,1.;b<<2.,1.;
    r=orthogonal_matching_pursuit(A,b,2);
    check(r.complete()&&r.support==std::vector<Index>{1,0},"joint coupled path");
    near(r.path[0].coefficients(0),1.5,1e-14,"one-column fit");
    near(r.path[1].coefficients(0),1.,1e-14,"earlier coefficient updated by orthogonal refit");
    near(r.path[1].coefficients(1),1.,1e-14,"new joint coefficient");
    check(r.residual_norm.value<1e-14,"joint coupled exact projection");

    // A genuinely coupled dictionary: the normalized greedy first choice
    // is not a globally best cardinality-two support.
    A.resize(3,3);A<<1.,1.,0.,1.,0.,1.,.2,0.,0.;b.resize(3);b<<1.,1.,0.;
    r=orthogonal_matching_pursuit(A,b,2);
    check(r.complete()&&r.support[0]==0&&r.support.size()==2&&r.residual_norm.value>.1,"greedy not globally optimal");
    std::vector<Index> best;double best_norm=inf;
    for(Index j=0;j<3;++j)for(Index k=j+1;k<3;++k){Matrix D(3,2);D<<A.col(j),A.col(k);
        const double n=(D*D.colPivHouseholderQr().solve(b)-b).norm();if(n<best_norm){best_norm=n;best={j,k};}}
    check(best==std::vector<Index>{1,2}&&best_norm==0.,"independent exhaustive subset oracle");
}
void represented_relative_ties(){
    struct Restore{int saved;~Restore(){std::fesetround(saved);}} restore{std::fegetround()};
    std::size_t cases=0,modes=0;
    const auto one=[&](double lower,double best,double tolerance,int exponent,bool negative,bool force_score,bool force_residual,bool exact_boundary){
        // Both normal mantissa scores are represented exactly by identity
        // columns. In the near-score branch Sterbenz subtraction is exact;
        // independently fused (lower-best)+best*tolerance has exact sign.
        // For wider score separations used below best=1 and t>=1/2, so the
        // exact complement is available directly by Sterbenz.
        const bool in_tie=lower>=.5*best ? std::fma(best,tolerance,lower-best)>=0. : lower>=1.-tolerance;
        const Index selected=in_tie?0:1,other=1-selected;
        Matrix A=Matrix::Identity(2,2);Vector b(2);b<<std::scalbn(negative?-lower:lower,exponent),std::scalbn(best,exponent);
        OrthogonalMatchingPursuitOptions o;o.relative_score_tie_tolerance=tolerance;o.force_exact_scores=force_score;o.force_exact_residuals=force_residual;
        const auto r=orthogonal_matching_pursuit(A,b,1,o);++cases;
        check(r.complete()&&r.stop==Stop::cardinality_limit&&r.support==std::vector<Index>{selected},"Exact represented relative tie decision");
        check(r.coefficients.size()==2&&r.coefficients(selected)==b(selected)&&r.coefficients(other)==0.&&
                r.residual(selected)==0.&&r.residual(other)==b(other),"Identity exact selected physical refit");
        check(r.path.size()==1&&r.path[0].column==selected&&r.path[0].coefficients.size()==1&&r.path[0].coefficients(0)==b(selected)&&
                r.path[0].relative_fit_residual<=o.relative_fit_tolerance,"Original rank/fit certificate preserved");
        int e=0;const double f=std::frexp(std::abs(b(selected)),&e);
        check(r.path[0].selected_score.value==std::abs(b(selected))&&r.path[0].selected_score.fraction==f&&r.path[0].selected_score.exponent==e,
              "Represented normalized score retained exactly");
        check(r.rank_tests==1&&r.rank_rejections==0&&r.qr_extensions==1&&r.refit_solves==1&&r.refinements==0&&
                r.candidate_scores==r.screened_scores+r.exact_scores,"Greedy work counters unchanged");
        if(exact_boundary)check(r.exact_scores==2&&r.screened_scores==(force_score?0U:2U),"Both credible tie candidates rescored");
    };
    for(int mode:{FE_TONEAREST,FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}) {
        if(std::fesetround(mode)!=0)continue;
        ++modes;
        for(bool force_score:{false,true})for(bool force_residual:{false,true}){
            for(int e:{-900,0,900})for(double t1:{std::nextafter(0x1.3333333333333p-2,0.),0x1.3333333333333p-2,std::nextafter(0x1.3333333333333p-2,1.)})
                one(0x1.7ccccccccccccp-1,0x1.1p+0,t1,e,e!=0,force_score,force_residual,true);
            for(int e:{-900,0,900})for(double t2:{std::nextafter(0x1.1a9fbe76c8b44p-4,0.),0x1.1a9fbe76c8b44p-4,std::nextafter(0x1.1a9fbe76c8b44p-4,1.)})
                one(0x1.fa76c8b439581p-1,0x1.1p+0,t2,e,e!=0,force_score,force_residual,true);
            for(double t:{std::nextafter(.25,0.),.25,std::nextafter(.25,1.)})one(.75,1.,t,0,false,force_score,force_residual,true);
            one(1.,1.,0.,0,false,force_score,force_residual,true);
            one(std::nextafter(1.,0.),1.,0.,0,false,force_score,force_residual,true);
            for(int k:{2,12,52,53}){
                const double low=std::scalbn(1.,-k),t=1.-low;
                for(double u:{std::nextafter(t,0.),t,std::nextafter(t,1.)})if(u<1.)one(low,1.,u,0,false,force_score,force_residual,true);
            }
        }
        // Independently chosen represented normal near-threshold anchors,
        // with both adjacent scores. No SVD or irrational norms in oracle.
        std::mt19937_64 rng(0x60b1);
        for(int k=0;k<64;++k){
            const double b=1.+std::scalbn(static_cast<double>(rng()>>12),-52);
            const double t=std::scalbn(static_cast<double>(rng()>>12),-53);
            const double q=std::fma(-b,t,b);
            for(double l:{std::nextafter(q,0.),q,std::nextafter(q,inf)})if(l>=.5*b&&l<=b)
                for(bool force:{false,true})one(l,b,t,0,k%2!=0,force,false,true);
        }
        Matrix A=Matrix::Identity(3,3);Vector b(3);b<<.75,.875,1.;OrthogonalMatchingPursuitOptions o;o.relative_score_tie_tolerance=.125;
        auto r=orthogonal_matching_pursuit(A,b,1,o);++cases;
        check(r.complete()&&r.support==std::vector<Index>{1},"Largest-score anchor, not chained ties");
        A=Matrix::Zero(3,2);A(0,0)=1.;A(1,1)=1.;b<<0.,0.,1.;
        for(bool force:{false,true}){o.force_exact_scores=force;r=orthogonal_matching_pursuit(A,b,1,o);++cases;
            check(r.complete()&&r.stop==Stop::correlation_tolerance&&r.support.empty()&&r.rank_tests==0&&r.refit_solves==0,"Zero represented scores retain correlation stop");}
    }
    check(modes>0,"Floating rounding environment available");
    std::cout<<"represented relative tie cases="<<cases<<" rounding modes="<<modes<<'\n';
}
void range_rank_budgets(){
    Matrix A=Matrix::Identity(2,2);Vector b(2);b<<0x1p800,1.;
    auto r=orthogonal_matching_pursuit(A,b,2);
    check(r.complete()&&r.support==std::vector<Index>{0,1}&&r.coefficients==b&&r.residual.isZero(0.),"weak independent row survives huge response");
    near(r.path[1].selected_score.value,1.,0.,"weak physical selection");
    A=Matrix::Zero(2,1);A(0,0)=1.;b<<0x1p-1000,0x1p1000;
    r=orthogonal_matching_pursuit(A,b,1);
    check(r.complete()&&r.coefficients(0)==b(0)&&r.residual(0)==0.&&r.residual(1)==b(1),"weak correction outside single response exponent span");
    check(r.exact_scores==1&&r.path[0].selected_score.value==b(0),"weak exact rescore despite screened zero");
    // All giant terms cancel in the correlation, not in the physical
    // observations. The unique selected scalar LS optimum is 1/3.
    A=Matrix::Ones(3,1);b.resize(3);b<<0x1p800,1.,-0x1p800;
    r=orthogonal_matching_pursuit(A,b,1);
    check(r.complete()&&r.support==std::vector<Index>{0},"hidden correlation fit");
    near(r.path[0].selected_score.value,1./std::sqrt(3.),1e-14,"exact signed original correlation");
    near(r.coefficients(0),1./3.,1e-14,"hidden coupled scalar least squares");
    // The same cancellation inside the ordinary exponent range
    // exercises the propagated row-rounding interval, not just the
    // unconditional exact data path.
    b<<0x1p180,1.,-0x1p180;
    r=orthogonal_matching_pursuit(A,b,1);
    OrthogonalMatchingPursuitOptions force_rows;force_rows.force_exact_residuals=true;force_rows.force_exact_scores=true;
    const auto exact_hidden=orthogonal_matching_pursuit(A,b,1,force_rows);
    check(r.complete()&&exact_hidden.complete()&&r.support==exact_hidden.support&&r.screened_residual_rows>0&&r.exact_residual_rows>0&&exact_hidden.screened_residual_rows==0,"ordinary cancellation guarded and all-exact");
    near(r.coefficients(0),1./3.,1e-14,"ordinary hidden coefficient");
    near(r.coefficients(0),exact_hidden.coefficients(0),1e-14,"ordinary/all-exact hidden fit");
    // Huge simple exact multiple should be refined before a weak choice.
    A=Matrix::Zero(3,3);A(0,0)=1.;A(1,0)=2.;A(2,1)=1.;A(0,2)=1.;A(1,2)=-.5;
    b<<0x1p800,0x1p801,1.;
    r=orthogonal_matching_pursuit(A,b,2);
    check(r.complete()&&r.support==std::vector<Index>{0,1}&&r.residual.isZero(0.),"refine strong exact multiple before weak support choice");

    A.resize(2,2);A<<1.,1.,0.,0x1p-40;b.resize(2);b<<1.,1.;
    OrthogonalMatchingPursuitOptions o;o.relative_rank_tolerance=1e-10;
    r=orthogonal_matching_pursuit(A,b,2,o);
    check(r.complete()&&r.stop==Stop::rank_exhausted&&r.support.size()==1&&r.rank_rejections==1&&r.rank_tests==2,"rank-rejected close duplicate");
    check(r.residual_norm.value>.9,"rank exhaustion not exact recovery");
    o.relative_rank_tolerance=1e-14;
    r=orthogonal_matching_pursuit(A,b,2,o);
    check(r.complete()&&r.support.size()==2&&r.residual_norm.value<1e-9,"explicit lower rank threshold permits distinct column");

    // The next largest score can be a numerically dependent column.
    // Reuse the current score intervals but rescore the next credible
    // independent candidate instead of terminating after rejection.
    A=Matrix::Zero(3,3);A(0,0)=1.;A(1,0)=0x1p-40;A(0,1)=1.;A(2,2)=1.;
    b.resize(3);b<<1.,1.,0x1p-50;o={};o.relative_rank_tolerance=1e-10;
    r=orthogonal_matching_pursuit(A,b,2,o);o.force_exact_scores=true;
    const auto exact_rank=orthogonal_matching_pursuit(A,b,2,o);
    check(r.complete()&&exact_rank.complete()&&r.support==std::vector<Index>{0,2}&&exact_rank.support==r.support&&r.rank_rejections==1,"rank rejection followed by weaker independent candidate");
    near(r.coefficients(2),0x1p-50,0.,"weak independent coefficient after rank rejection");
    // Tolerance exactly on an independently finalized physical prefix
    // must not be crossed on the basis of an ordinary approximate row.
    A.resize(4,3);A<<1.3,-.4,.7,-.5,.9,1.1,.2,1.7,-.3,1.1,.5,-1.2;
    b.resize(4);b<<2.7,-.9,.4,1.6;
    const auto one=orthogonal_matching_pursuit(A,b,1);
    check(one.complete(),"reference tolerance prefix");
    o={};o.absolute_residual_tolerance=one.residual_norm.value;
    r=orthogonal_matching_pursuit(A,b,2,o);
    check(r.complete()&&r.stop==Stop::residual_tolerance&&r.support==one.support&&r.residual_norm.value==one.residual_norm.value,"exact residual tolerance boundary");
    b.resize(2);

    A.resize(2,1);A<<0x1p900,0x1p-900;b<<1.,0.;
    r=orthogonal_matching_pursuit(A,b,1);
    check(!r.complete()&&r.support.empty()&&r.stop==Stop::numerical_failure,"lost selected normalization reported");
    A.resize(1,1);A(0,0)=std::numeric_limits<double>::denorm_min();b.resize(1);b(0)=1.;
    r=orthogonal_matching_pursuit(A,b,1);
    check(!r.complete()&&r.coefficients(0)==0.&&r.support.empty(),"unrepresentable physical coefficient rejected");
    // Independent exact rational binary64 product witness: rounding
    // a normalized significand and then converting it to subnormal
    // would give one ULP too little in the published physical row.
    A.resize(2,1);A<<1.,0x0.a12b62d39f5abp-1022;b.resize(2);b<<0x1.9442439a40dfep-1,0.;
    r=orthogonal_matching_pursuit(A,b,1);
    check(r.complete()&&r.coefficients(0)==b(0)&&r.residual(1)==-0x0.7f4117da74ec7p-1022,"direct original subnormal residual rounding");
    A(1,0)=std::numeric_limits<double>::denorm_min();b<<0.,std::numeric_limits<double>::denorm_min();
    r=orthogonal_matching_pursuit(A,b,1);
    check(!r.complete()&&r.stop==Stop::numerical_failure&&r.support.empty()&&r.exact_scores==1,"positive below-range correlation not a zero-score stop");
    A=Matrix::Ones(2,1);b.resize(2);b<<std::numeric_limits<double>::max(),-std::numeric_limits<double>::max();
    r=orthogonal_matching_pursuit(A,b,1);
    check(r.complete()&&r.stop==Stop::correlation_tolerance&&r.support.empty()&&std::isinf(r.residual_norm.value)&&r.residual_norm.fraction>=.5,"out-of-range physical norm separate from correlation stop");

    A=Matrix::Identity(3,3);b=Vector::LinSpaced(3,3.,1.);
    o={};o.maximum_candidate_scores=0;r=orthogonal_matching_pursuit(A,b,3,o);
    check(!r.complete()&&r.stop==Stop::work_limit&&r.candidate_scores==0&&r.support.empty(),"zero score budget");
    o.maximum_candidate_scores=3;r=orthogonal_matching_pursuit(A,b,3,o);
    check(!r.complete()&&r.candidate_scores==3&&r.screened_scores==3&&r.exact_scores==0&&r.support.empty(),"rescore counted in actual budget");
    o={};o.maximum_rank_tests=0;r=orthogonal_matching_pursuit(A,b,3,o);
    check(!r.complete()&&r.rank_tests==0&&r.support.empty(),"zero rank test budget");
    o={};o.maximum_refit_solves=1;r=orthogonal_matching_pursuit(A,b,3,o);
    check(!r.complete()&&r.stop==Stop::work_limit&&r.refit_solves==1&&r.support.size()==1&&r.path.size()==1,"refit budget preserves accepted prefix");
    check(r.coefficients(0)==3.&&r.coefficients.tail(2).isZero(0.),"incomplete prefix coefficients");
    o={};o.maximum_candidate_scores=0;r=orthogonal_matching_pursuit(A,b,0,o);
    check(r.complete()&&r.stop==Stop::cardinality_limit&&r.candidate_scores==0&&r.path.empty(),"zero cardinality");
    r=orthogonal_matching_pursuit(A,Vector::Zero(3),3,o);
    check(r.complete()&&r.stop==Stop::residual_tolerance&&r.candidate_scores==0,"exact zero observations");
    A.setZero();r=orthogonal_matching_pursuit(A,b,3,o);
    check(r.complete()&&r.stop==Stop::rank_exhausted&&r.zero_columns==3,"zero dictionary");

    bool thrown=false;o={};o.maximum_workspace_entries=0;try{(void)orthogonal_matching_pursuit(A,b,2,o);}catch(const std::length_error&){thrown=true;}check(thrown,"workspace checked before allocation");
    thrown=false;o={};o.relative_score_tie_tolerance=1.;try{(void)orthogonal_matching_pursuit(A,b,2,o);}catch(const std::invalid_argument&){thrown=true;}check(thrown,"invalid tie tolerance");
    thrown=false;o={};o.absolute_correlation_tolerance=inf;try{(void)orthogonal_matching_pursuit(A,b,2,o);}catch(const std::invalid_argument&){thrown=true;}check(thrown,"invalid stop threshold");
    thrown=false;try{(void)orthogonal_matching_pursuit(A,b,4);}catch(const std::invalid_argument&){thrown=true;}check(thrown,"invalid cardinality");
}
struct Reference {std::vector<Index> support;std::vector<Vector> coefs;std::vector<double> norms,scores;};
Reference independent(const Matrix& A,const Vector& b,Index maximum_columns,double tie){
    // Full independent pivoted Householder factorization of the selected
    // physical columns at every prefix (not incremental MGS). Scoring
    // is a direct long-double loop on the resulting ordinary residual.
    Reference r;Vector residual=b;const Index n=A.cols();
    for(Index step=0;step<maximum_columns;++step){
        std::vector<long double> scores(static_cast<std::size_t>(n),0.L);long double best=0.;
        for(Index j=0;j<n;++j)if(std::find(r.support.begin(),r.support.end(),j)==r.support.end()){
            long double dot=0.,squared=0.;
            for(Index i=0;i<A.rows();++i){dot+=static_cast<long double>(A(i,j))*residual(i);squared+=static_cast<long double>(A(i,j))*A(i,j);}
            if(squared>0.)scores[static_cast<std::size_t>(j)]=std::abs(dot)/std::sqrt(squared);
            best=std::max(best,scores[static_cast<std::size_t>(j)]);
        }
        check(best>0.,"independent dense selection");
        Index j=0;while(j<n&&(std::find(r.support.begin(),r.support.end(),j)!=r.support.end()||scores[static_cast<std::size_t>(j)]<best*(1.-tie)))++j;
        check(j<n,"independent tie selection");
        r.support.push_back(j);r.scores.push_back(static_cast<double>(scores[static_cast<std::size_t>(j)]));
        Matrix D(A.rows(),step+1);for(Index k=0;k<=step;++k)D.col(k)=A.col(r.support[static_cast<std::size_t>(k)]);
        Vector c=D.colPivHouseholderQr().solve(b);residual=b-D*c;r.coefs.push_back(c);r.norms.push_back(residual.norm());
    }
    return r;
}
void random_references(){
    std::mt19937_64 gen(0x5ca7a42);std::normal_distribution<double> normal(0.,1.);
    std::size_t refs=0,fast_scores=0,exact_scores=0,screened_rows=0,forced_rows=0;
    double max_coef=0.,max_residual=0.,max_score=0.,max_kkt=0.,max_exact_rows=0.;
    for(int t=0;t<100;++t){
        const Index m=16+t%9,n=8+t%7,k=1+t%7;Matrix A(m,n);Vector b(m);
        for(Index j=0;j<n;++j)for(Index i=0;i<m;++i)A(i,j)=std::ldexp(normal(gen),static_cast<int>(j%5)-2);
        for(Index j=1;j<n;++j)A.col(j)+=.18*A.col(j-1);
        for(Index i=0;i<m;++i)b(i)=normal(gen);
        for(Index j=0;j<3;++j)b.noalias()+=normal(gen)*A.col(j);
        OrthogonalMatchingPursuitOptions o;
        const auto ref=independent(A,b,k,o.relative_score_tie_tolerance);
        const auto r=orthogonal_matching_pursuit(A,b,k,o);
        o.force_exact_scores=true;const auto exact=orthogonal_matching_pursuit(A,b,k,o);
        o.force_exact_residuals=true;const auto exact_rows=orthogonal_matching_pursuit(A,b,k,o);
        if(!r.complete()||!exact.complete())std::cerr<<"trial "<<t<<" guard "<<r.message<<" exact "<<exact.message<<'\n';
        check(r.complete()&&exact.complete()&&exact_rows.complete()&&r.support==ref.support&&exact.support==ref.support&&exact_rows.support==ref.support,"coupled greedy path reference");
        check(r.screened_residual_rows>0&&exact_rows.screened_residual_rows==0&&exact_rows.exact_residual_rows>0,"guarded and exact row work");
        check(r.path.size()==ref.coefs.size()&&r.coefficients==exact.coefficients,"guarded and exact score matched refits");
        for(Index s=0;s<k;++s){
            const auto& step=r.path[static_cast<std::size_t>(s)];const auto& c=ref.coefs[static_cast<std::size_t>(s)];
            max_coef=std::max(max_coef,(step.coefficients-c).norm()/(1.+c.norm()));
            max_exact_rows=std::max(max_exact_rows,(step.coefficients-exact_rows.path[static_cast<std::size_t>(s)].coefficients).norm()/(1.+c.norm()));
            max_residual=std::max(max_residual,std::abs(step.residual_norm.value-ref.norms[static_cast<std::size_t>(s)]));
            max_score=std::max(max_score,std::abs(step.selected_score.value-ref.scores[static_cast<std::size_t>(s)]));
            Matrix D(m,s+1);for(Index i=0;i<=s;++i)D.col(i)=A.col(r.support[static_cast<std::size_t>(i)]);
            const Vector rr=b-D*step.coefficients;
            const Vector scale=D.cwiseAbs().transpose()*(b.cwiseAbs()+D.cwiseAbs()*step.coefficients.cwiseAbs());
            const Vector g=D.transpose()*rr;
            for(Index i=0;i<=s;++i)max_kkt=std::max(max_kkt,std::abs(g(i))/scale(i));
            check(step.relative_fit_residual<=o.relative_fit_tolerance,"original selected stationarity tolerance");
            if(s>0)check(step.residual_norm.value<=r.path[static_cast<std::size_t>(s-1)].residual_norm.value*(1.+1e-13),"joint projection decreases norm");
            ++refs;
        }
        fast_scores+=r.candidate_scores;exact_scores+=exact.candidate_scores;
        screened_rows+=r.screened_residual_rows;forced_rows+=exact_rows.exact_residual_rows;
    }
    check(max_coef<2e-12&&max_residual<2e-11&&max_score<2e-11&&max_kkt<1e-11&&max_exact_rows<2e-12,"independent QR/score and normal-equation references");
    std::cout<<"dense_prefix_refs="<<refs<<" max_relative_coef="<<max_coef<<" max_residual_norm_error="<<max_residual
        <<" max_score_error="<<max_score<<" max_independent_kkt="<<max_kkt
        <<" max_relative_exact_rows_error="<<max_exact_rows<<" guarded_total_scores="<<fast_scores
        <<" forced_exact_total_scores="<<exact_scores<<" ordinary_rows="<<screened_rows<<" forced_exact_rows="<<forced_rows<<'\n';
}
}
int main(){try{rational();represented_relative_ties();range_rank_budgets();random_references();std::cout<<"orthogonal matching pursuit tests passed\n";return 0;}
catch(const std::exception& e){std::cerr<<"test failed: "<<e.what()<<'\n';return 1;}}
