#include <control_library/leave_group_out_least_squares.hpp>
#include <Eigen/QR>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

using namespace control_library;
namespace {
Vector v(std::initializer_list<double> list){Vector x(static_cast<Eigen::Index>(list.size()));Eigen::Index i=0;for(double a:list)x(i++)=a;return x;}
void require(bool b,const char* why){if(!b)throw std::runtime_error(why);}
template<class F> void invalid(F fn){try{fn();}catch(const std::invalid_argument&){return;}throw std::runtime_error("Expected invalid input");}
Vector refit(const Matrix& X,const Vector& y,const std::vector<std::size_t>& group,std::size_t id){
    Eigen::Index n=0;for(auto a:group)if(a!=id)++n;
    Matrix train(n,X.cols());Vector rhs(n);Eigen::Index k=0;
    for(Eigen::Index i=0;i<X.rows();++i)if(group[static_cast<std::size_t>(i)]!=id){train.row(k)=X.row(i);rhs(k++)=y(i);}
    return train.colPivHouseholderQr().solve(rhs);
}
void analytic(){
    const Matrix X=Matrix::Ones(3,1);const auto y=v({1.,3.,7.});const std::vector<std::size_t> ids{9,4,0};
    const auto out=cross_validate_leave_group_out(X,y,ids);
    require(out.complete()&&out.completed_predictions==3&&out.fast_folds==3&&out.direct_refits==0,
        "Ordinary leave-one-out with shared-factor rank checks");
    const Vector predicted=v({5.,4.,2.}),r=y-predicted;
    require((out.predictions-predicted).cwiseAbs().maxCoeff()<1e-13&&
        (out.residuals-r).cwiseAbs().maxCoeff()<1e-13&&std::abs(out.squared_error.value-r.squaredNorm())<1e-12&&
        std::abs(out.root_mean_squared_error.value-std::sqrt(r.squaredNorm()/3.))<1e-13,
        "Analytic intercept-only held predictions/PRESS and RMSE");
    for(std::size_t k=0;k<out.folds.size();++k)require(out.folds[k].group==ids[k]&&out.folds[k].rank_available&&
        out.folds[k].training_rank==1&&out.folds[k].held_rows[0]==static_cast<Eigen::Index>(k),"Group IDs first occurrence, original row alignment");
    LeaveGroupOutOptions o;o.force_direct_refits=true;
    const auto direct=cross_validate_leave_group_out(X,y,ids,o);
    require(direct.complete()&&direct.direct_refits==3&&direct.fast_attempts==0&&
        (direct.predictions-predicted).cwiseAbs().maxCoeff()<1e-13,"Independent direct route known answer");
}
void prediction_unit(){
    // Three two-row campaigns have campaign means 0,0,3. Holding individual
    // rows out permits each campaign's replicate in training, unlike holding
    // the whole campaign out. These are synthetic known-answer metrics.
    const Matrix X=Matrix::Ones(6,1);const auto y=v({0.,0.,0.,0.,3.,3.});
    const auto row=cross_validate_leave_group_out(X,y,{0,1,2,3,4,5});
    const auto group=cross_validate_leave_group_out(X,y,{0,0,1,1,2,2});
    require(row.complete()&&group.complete()&&
        std::abs(row.squared_error.value/6.-72./25.)<1e-13&&std::abs(group.squared_error.value/6.-9./2.)<1e-13,
        "Synthetic held-row versus held-campaign prediction units");
    require((row.residuals-v({-1.2,-1.2,-1.2,-1.2,2.4,2.4})).cwiseAbs().maxCoeff()<1e-13&&
        (group.residuals-v({-1.5,-1.5,-1.5,-1.5,3.,3.})).cwiseAbs().maxCoeff()<1e-13,
        "Independent intercept held errors under both grouping conventions");
}
void family(){
    std::mt19937_64 gen(918274);std::uniform_real_distribution<double> d(-1.,1.);
    double pc=0.,fc=0.,dc=0.,ec=0.;std::size_t folds=0,fast=0,direct=0;
    for(int k=0;k<96;++k){const Eigen::Index p=2+k%5,n=12+k%21;Matrix X(n,p);Vector y(n);
        std::vector<std::size_t> group(static_cast<std::size_t>(n));
        for(Eigen::Index i=0;i<n;++i){y(i)=d(gen)*(1.+.1*i);group[static_cast<std::size_t>(i)]=static_cast<std::size_t>(100+(i%((n+2)/3))*7);
            for(Eigen::Index j=0;j<p;++j)X(i,j)=d(gen)+(i==j?3.:0.);}
        const auto a=cross_validate_leave_group_out(X,y,group);LeaveGroupOutOptions o;o.force_direct_refits=true;
        const auto b=cross_validate_leave_group_out(X,y,group,o);
        if(!a.complete()||!b.complete()){
            for(const auto& f:a.folds)if(!f.complete())std::cerr<<"Auto k="<<k<<" group="<<f.group<<" "<<f.message<<" cert="<<f.training_stationarity<<'\n';
            for(const auto& f:b.folds)if(!f.complete())std::cerr<<"Direct k="<<k<<" group="<<f.group<<" "<<f.message<<" cert="<<f.training_stationarity<<'\n';}
        require(a.complete()&&b.complete()&&a.completed_predictions==static_cast<std::size_t>(n)&&b.completed_predictions==a.completed_predictions,
            "Grouped held-out fit complete");
        double press=0.;
        for(const auto& f:a.folds){const Vector c=refit(X,y,group,f.group);++folds;
            fc=std::max(fc,(c-f.coefficients).cwiseAbs().maxCoeff());
            require(f.training_rank==p&&f.training_stationarity<=o.stationarity_tolerance&&
                (c-f.coefficients).cwiseAbs().maxCoeff()<1e-10,"Actual retained training QR coefficients and certificate");
            for(auto i:f.held_rows){const double pred=X.row(i).dot(c),e=y(i)-pred;press+=e*e;
                pc=std::max(pc,std::abs(a.predictions(i)-pred));dc=std::max(dc,std::abs(b.predictions(i)-pred));
                require(std::abs(a.predictions(i)-pred)<1e-10&&std::abs(b.predictions(i)-pred)<1e-10,
                    "Independent retained-only prediction reference");}}
        ec=std::max(ec,std::abs(a.squared_error.value-press)/std::max(1.,press));
        require(std::abs(a.squared_error.value-press)<1e-10*std::max(1.,press)&&
            std::abs(a.root_mean_squared_error.value-std::sqrt(press/static_cast<double>(n)))<1e-11,
            "Covered full PRESS/RMSE independent reference");
        fast+=a.fast_folds;direct+=a.direct_refits;
    }
    std::cout<<folds<<" independent held-group QR refits: max coefficient "<<fc<<" fast/direct prediction "<<pc<<'/'<<dc
             <<" relative PRESS "<<ec<<" certified fast/direct folds "<<fast<<'/'<<direct<<'\n';
}
// A complete repeated orthogonal training record has a dyadic planted
// coefficient in every retained fold. Exercise the shared residual and
// direct near-exact correction while requiring unchanged exact held output.
void residual_only_training(){
    Matrix normalized(32,4);
    for(Eigen::Index i=0;i<32;++i){
        const double a=i%2?-1.:1.,b=(i/2)%2?-1.:1.;
        normalized.row(i)<<1.,a,b,a*b;
    }
    const Vector planted=v({.125,-.25,.375,-.5});const Vector y=normalized*planted;
    std::vector<std::size_t> ids(32);
    for(Eigen::Index i=0;i<32;++i)ids[static_cast<std::size_t>(i)]=91+7*static_cast<std::size_t>(i/8);
    for(bool wide:{false,true})for(bool direct:{false,true}){
        Matrix X=normalized;Vector expected=planted;
        if(wide)for(Eigen::Index j=0;j<4;++j){
            const int e=j%2?900:-900;X.col(j)*=std::scalbn(1.,e);
            expected(j)=std::scalbn(expected(j),-e);
        }
        LeaveGroupOutOptions o;o.force_direct_refits=direct;
        const auto all=cross_validate_leave_group_out(X,y,ids,o);
        require(all.complete()&&all.completed_predictions==32&&all.groups_attempted==4&&
                all.predictions==y&&all.residuals.isZero(0.)&&all.squared_error.fraction==0.&&
                all.root_mean_squared_error.fraction==0.,"Exact training residual-only correction preserves held predictions and PRESS");
        for(const auto& fold:all.folds)require(fold.complete()&&fold.coefficients==expected&&fold.training_rank==4&&
            fold.rank_available,"Every retained orthogonal fold recovers the exact physical coefficient");
        if(direct)require(all.direct_refits==4&&all.fast_attempts==0,"Explicit direct training route retained");
        o.maximum_groups=1;
        const auto prefix=cross_validate_leave_group_out(X,y,ids,o);
        require(!prefix.complete()&&prefix.status==NumericalStatus::max_iterations&&prefix.groups_attempted==1&&
                prefix.completed_predictions==8&&prefix.predictions.head(8)==y.head(8)&&
                prefix.predictions.tail(24).array().isNaN().all(),"Residual-only work preserves actual held-group prefix and unvisited rows");
    }
}
// Distinct groups, rather than the two largest individual rows, determine
// the magnitude of the retained responses. Both tied global maxima below
// belong to the same held group. Their deletion leaves a near-fit threshold
// based on ~1, not 10; the larger residual must use the ordinary fast route.
void retained_response_maxima(){
    const Matrix X=Matrix::Ones(6,1);const std::vector<std::size_t> ids{91,7,91,7,105,105};
    for(double increment:{2e-8,2e-9}){
        const auto y=v({10.,1.,-10.,1.+increment,1.,1.-increment});
        const auto out=cross_validate_leave_group_out(X,y,ids);
        require(out.complete()&&out.folds[0].group==91&&out.folds[0].fast_attempted,"Retained maxima noncontiguous leading group");
        require(out.folds[0].used_fast==(increment>1e-8)&&out.folds[0].direct_refit==(increment<1e-8),"Near-fit threshold uses only retained other-group maxima");
        for(const auto& fold:out.folds){const auto c=refit(X,y,ids,fold.group);require((c-fold.coefficients).cwiseAbs().maxCoeff()<1e-12,"Retained group maximum direct QR equivalence");}
    }
    const auto tied=v({10.,10.,-5.,10.-1e-7,10.-1e-7,10.-1e-7});
    const auto same_top=cross_validate_leave_group_out(X,tied,ids);
    require(same_top.complete()&&same_top.folds[0].direct_refit,"Equal maxima from distinct groups remain in training");
    for(const auto& fold:same_top.folds){const auto c=refit(X,tied,ids,fold.group);require((c-fold.coefficients).cwiseAbs().maxCoeff()<1e-12,"Distinct-group tied maximum direct QR equivalence");}
    LeaveGroupOutOptions o;o.maximum_groups=1;
    const auto prefix=cross_validate_leave_group_out(X,tied,ids,o);
    require(prefix.groups_attempted==1&&prefix.folds[0].direct_refit&&prefix.completed_predictions==2,"Retained maximum one-group budget");
    o.maximum_groups=0;const auto none=cross_validate_leave_group_out(X,tied,ids,o);
    require(none.groups_attempted==0&&none.fast_attempts==0&&none.direct_refits==0,"Retained maximum no-work budget");
}
void strict_represented_training_rank(){
    const auto validate=[&](const Vector& diagonal,double cutoff,std::size_t groups=2,std::size_t direct=2){
        const Eigen::Index p=diagonal.size();Matrix X=Matrix::Zero(2*p,p);
        X.topRows(p).diagonal()=diagonal;X.bottomRows(p).diagonal()=diagonal;
        Vector c(p);for(Eigen::Index j=0;j<p;++j)c(j)=std::scalbn(j%2?-1.:1.,-static_cast<int>(j+1));
        const Vector y=X*c;std::vector<std::size_t> ids(static_cast<std::size_t>(2*p));
        for(Eigen::Index i=0;i<2*p;++i)ids[i]=i<p?91:7;
        LeaveGroupOutOptions o;o.force_direct_refits=true;o.relative_rank_tolerance=cutoff;
        o.maximum_groups=groups;o.maximum_direct_refits=direct;
        const auto out=cross_validate_leave_group_out(X,y,ids,o);
        for(const auto& fold:out.folds)if(fold.complete()){
            require(fold.training_rank==p&&fold.rank_available&&fold.coefficients==c,"Strict retained rank recovers planted diagonal coefficient");
            for(Eigen::Index row:fold.held_rows)require(out.predictions(row)==y(row)&&out.residuals(row)==0.,"Strict retained rank recovers exact held prediction");
        }
        return out;
    };
    Vector d(4);d<<0x1.1p+0,0x1.08p+0,0x1.08p+0,0x1.08p+0;
    const double cutoff=0x1.f0f0f0f0f0f0fp-1; // exact positive product discrepancy 2^-57
    auto r=validate(d,cutoff);
    require(r.complete()&&r.completed_predictions==8&&r.groups_attempted==2&&r.direct_refits==2&&
        r.folds[0].training_rank==4&&r.folds[1].training_rank==4&&r.squared_error.value==0.&&r.root_mean_squared_error.value==0.,
        "Strict represented rank tie retains every weaker singular value and all held predictions");
    r=validate(d,std::nextafter(cutoff,1.));
    require(!r.complete()&&r.completed_predictions==0&&r.folds[0].training_rank==1&&r.folds[0].rank_available,"Adjacent stronger strict cutoff excludes repeated weaker values");
    r=validate(d,std::nextafter(cutoff,0.));require(r.complete()&&r.completed_predictions==8,"Adjacent weaker cutoff still resolves full rank");
    Vector negative(2);negative<<0x1.28p+0,0x1.1p+0;
    r=validate(negative,0x1.d67c8a60dd67dp-1);
    require(!r.complete()&&r.completed_predictions==0&&r.folds[0].training_rank==1,"Negative product alias remains excluded");
    Vector equal(2);equal<<1.5,1.125;
    r=validate(equal,.75);require(!r.complete()&&r.completed_predictions==0&&r.folds[0].training_rank==1,"Genuine exact threshold equality excluded");
    r=validate(d,cutoff,1);require(r.status==NumericalStatus::max_iterations&&r.completed_predictions==4&&r.groups_attempted==1&&r.direct_refits==1&&r.predictions.tail(4).array().isNaN().all(),"Strict rank correction respects one-group prefix cap");
    r=validate(d,cutoff,2,1);require(r.status==NumericalStatus::max_iterations&&r.completed_predictions==4&&r.groups_attempted==2&&r.direct_refits==1,"Strict rank correction respects direct-fit cap");
    r=validate(d,cutoff,0);require(r.status==NumericalStatus::max_iterations&&r.groups_attempted==0&&r.direct_refits==0&&r.completed_predictions==0,"Strict rank correction preserves no-work cap");
    r=validate(d,cutoff,2,0);require(r.status==NumericalStatus::max_iterations&&r.direct_refits==0&&r.completed_predictions==0,"Strict rank correction preserves zero direct-fit cap");
}
void rank_leverage_and_budget(){
    Matrix X(4,2);X<<1.,0.,1.,0.,0.,1.,1.,0.;Vector y=v({1.,2.,3.,4.});
    const std::vector<std::size_t> ids{0,0,1,2};
    const auto a=cross_validate_leave_group_out(X,y,ids);
    require(!a.complete()&&a.completed_predictions==3&&!a.folds[1].complete()&&a.folds[1].rank_available&&
        a.folds[1].training_rank==1&&std::isnan(a.predictions(2))&&std::isnan(a.residuals(2))&&
        a.folds[0].complete()&&a.folds[2].complete(),"Held unique excitation becomes rank-deficient training, no fictitious predictions");
    X.resize(3,2);X<<1.,1.,1.,1.+1e-5,1.,-1.;y=v({1.,1.+1e-5,-1.});
    const std::vector<std::size_t> single{0,1,2};
    const auto high=cross_validate_leave_group_out(X,y,single);
    require(high.complete()&&high.folds[2].direct_refit&&!high.folds[2].used_fast&&
        std::abs(high.predictions(2)+1.)<1e-8,"High-leverage nearly singular deleted block uses retained-row rank-aware refit");
    LeaveGroupOutOptions o;o.force_direct_refits=true;o.maximum_direct_refits=1;
    const auto cap=cross_validate_leave_group_out(X,y,single,o);
    require(!cap.complete()&&cap.status==NumericalStatus::max_iterations&&cap.groups_attempted==3&&cap.direct_refits==1&&
        cap.completed_predictions==1&&std::isnan(cap.predictions(1))&&std::isnan(cap.predictions(2)),"Actual direct refit budget preserves only covered predictions");
    o={};o.maximum_groups=1;const auto one=cross_validate_leave_group_out(X,y,single,o);
    require(!one.complete()&&one.status==NumericalStatus::max_iterations&&one.groups_attempted==1&&one.completed_predictions==1,
        "Actual group attempt budget preserves incomplete coverage");
    o.maximum_groups=0;const auto none=cross_validate_leave_group_out(X,y,single,o);
    require(!none.complete()&&none.groups_attempted==0&&none.direct_refits==0&&none.completed_predictions==0&&
        none.predictions.array().isNaN().all(),"Zero group budget performs no fit");
    // A direct-only high-max feature fold becomes unvisited for lack of refit
    // budget, but subsequent algebraic deletions must still be attempted.
    X.resize(4,1);X<<2.,1.,1.,1.;y=v({1.,3.,7.,5.});o={};o.maximum_direct_refits=0;
    const auto mixed=cross_validate_leave_group_out(X,y,{0,1,2,3},o);
    require(!mixed.complete()&&mixed.completed_predictions==3&&mixed.fast_folds==3&&mixed.direct_refits==0&&
        std::isnan(mixed.predictions(0))&&mixed.folds[1].complete(),"Direct-refit cap does not stop independently eligible fast folds");
}
void ranges(){
    Matrix X(9,2);X<<1.,2.,3.,1.,-2.,1.,1.,-1.,2.,5.,3.,-4.,-1.,2.,1.,3.,2.,-3.;
    const auto y=v({1.,2.,4.,-1.,2.,3.,.5,-2.,7.});const std::vector<std::size_t> ids{0,0,1,1,2,2,3,3,3};
    const auto ref=cross_validate_leave_group_out(X,y,ids);
    X.col(0)*=std::scalbn(1.,900);X.col(1)*=std::scalbn(1.,-900);
    const auto scaled=cross_validate_leave_group_out(X,y,ids);
    require(ref.complete()&&scaled.complete()&&(scaled.predictions-ref.predictions).cwiseAbs().maxCoeff()<1e-12,
        "Independent 1800-exponent coefficient units preserve held predictions");
    // Held response dominates the full-data fit; a cancellation-sensitive
    // deletion must not leak its rounding error into the retained estimate.
    X=Matrix::Ones(3,1);const std::vector<std::size_t> two{2,2,7};
    for(int e:{200,800}){const double H=std::scalbn(1.,e);
        const auto a=cross_validate_leave_group_out(X,v({1.,1.,H}),two);
        require(a.complete()&&a.folds[1].direct_refit&&!a.folds[1].used_fast&&std::abs(a.predictions(2)-1.)<1e-14,
            "Huge held response cannot contaminate retained-only fit through subtractive cancellation");
        if(e==800)require(std::isinf(a.squared_error.value)&&a.squared_error.fraction>0.&&
            std::isfinite(a.root_mean_squared_error.value),"Out-of-range PRESS preserves scaled error and finite RMSE");}
    const double h=std::scalbn(1.,-600);const auto tiny=cross_validate_leave_group_out(X,v({h,2.*h,3.*h}),two);
    require(tiny.complete()&&tiny.squared_error.value==0.&&tiny.squared_error.fraction>0.&&tiny.root_mean_squared_error.value>0.,
        "Sub-binary64 PRESS retains scaled magnitude and RMSE");
    // Exact huge constant regression should not manufacture validation error
    // from one rounded full or direct coefficient if an exact fit is possible.
    const double H=std::scalbn(1.,800);const auto exact=cross_validate_leave_group_out(X,Vector::Constant(3,H),two);
    if(exact.complete())std::cout<<"Huge exact model held residual max "<<exact.residuals.cwiseAbs().maxCoeff()<<'\n';
    require(exact.complete()&&exact.residuals.isZero(0.)&&exact.squared_error.fraction==0.,"Huge exactly representable constant model has zero PRESS");
    Matrix coupled(6,2);coupled.col(0).setOnes();coupled.col(1)=v({-2.,1.,3.,-1.,2.,4.});
    const Vector response=coupled*v({3.*H,H});
    const auto exact2=cross_validate_leave_group_out(coupled,response,{0,0,1,1,2,2});
    require(exact2.complete()&&exact2.residuals.isZero(0.)&&exact2.squared_error.fraction==0.,
        "Huge exactly represented coupled model has zero held error after certified training refinement");
}
void validation(){
    const Matrix X=Matrix::Ones(3,1);const Vector y=Vector::Ones(3);
    invalid([&]{cross_validate_leave_group_out(X,y,{1,1,1});});invalid([&]{cross_validate_leave_group_out(X,y,{1,2});});
    invalid([&]{cross_validate_leave_group_out(X,Vector::Ones(2),{1,2,3});});
    LeaveGroupOutOptions o;o.relative_rank_tolerance=1.;invalid([&]{cross_validate_leave_group_out(X,y,{1,2,3},o);});
    o={};o.stationarity_tolerance=0.;invalid([&]{cross_validate_leave_group_out(X,y,{1,2,3},o);});
    o={};o.maximum_workspace_entries=2;bool length=false;try{cross_validate_leave_group_out(X,y,{1,2,3},o);}catch(const std::length_error&){length=true;}
    require(length,"Grouped CV per-matrix entry budget");
}
}
int main(){analytic();prediction_unit();family();residual_only_training();retained_response_maxima();strict_represented_training_rank();rank_leverage_and_budget();ranges();validation();}
