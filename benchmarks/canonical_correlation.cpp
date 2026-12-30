#include <control_library/canonical_correlation.hpp>
#include <Eigen/SVD>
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
struct Reference {Vector correlations;Matrix sx,sy,wx,wy;};
Reference independent(const Matrix& X,const Matrix& Y,const CanonicalCorrelationOptions& o){
    Matrix x=X.rowwise()-X.colwise().mean(),y=Y.rowwise()-Y.colwise().mean();
    x.array().rowwise()/=o.x_scales.transpose().array();y.array().rowwise()/=o.y_scales.transpose().array();
    Eigen::JacobiSVD<Matrix> sx(x,Eigen::ComputeThinU|Eigen::ComputeThinV),sy(y,Eigen::ComputeThinU|Eigen::ComputeThinV);
    if(sx.info()!=Eigen::Success||sy.info()!=Eigen::Success)throw std::runtime_error("Independent side SVD failed");
    const auto cutoff=[&](Index n){return std::max(o.relative_rank_tolerance,8.*std::numeric_limits<double>::epsilon()*(static_cast<double>(std::max(X.rows(),n))+1.));};
    auto rank=[&](const Vector& s,double c){Index k=0;while(k<s.size()&&s(k)>c*s(0))++k;return k;};
    const Index rx=rank(sx.singularValues(),cutoff(X.cols())),ry=rank(sy.singularValues(),cutoff(Y.cols()));
    Matrix qx=sx.matrixU().leftCols(rx),qy=sy.matrixU().leftCols(ry);
    const Matrix cross=qx.transpose()*qy;
    Eigen::JacobiSVD<Matrix> svd(cross,Eigen::ComputeThinU|Eigen::ComputeThinV);
    const Index k=o.order==0?svd.singularValues().size():o.order;
    Matrix tx=sx.matrixV().leftCols(rx),ty=sy.matrixV().leftCols(ry);
    for(Index j=0;j<rx;++j)tx.col(j)/=sx.singularValues()(j);
    for(Index j=0;j<ry;++j)ty.col(j)/=sy.singularValues()(j);
    Matrix wx=tx*svd.matrixU().leftCols(k),wy=ty*svd.matrixV().leftCols(k);
    Matrix a=x*wx,b=y*wy;
    return {svd.singularValues(),std::move(a),std::move(b),std::move(wx),std::move(wy)};
}
template<class F> auto timed(F f){const auto start=Clock::now();auto r=f();
    return std::pair{std::move(r),std::chrono::duration<double,std::milli>(Clock::now()-start).count()};}
double median(std::vector<double> x){std::sort(x.begin(),x.end());return x[x.size()/2];}
void check(bool yes,const char* what){if(!yes)throw std::runtime_error(what);}
double subspace_error(const Matrix& a,const Matrix& b){return(a-b*(b.transpose()*a)).norm();}
}
int main(){try{
    constexpr Index m=4096,p=48,q=36,k=12;
    Matrix X(m,p),Y(m,q),latent(m,k);CanonicalCorrelationOptions o;o.order=k;
    o.x_scales.resize(p);o.y_scales.resize(q);std::mt19937_64 gen(0x84a1fe);std::normal_distribution<double> normal(0.,1.);
    for(Index j=0;j<k;++j)for(Index i=0;i<m;++i)latent(i,j)=normal(gen);
    for(Index j=0;j<p;++j){
        o.x_scales(j)=std::exp(.15*normal(gen));
        for(Index i=0;i<m;++i)X(i,j)=o.x_scales(j)*(normal(gen)+(j<k?2.5*latent(i,j):0.)+.4);
    }
    for(Index j=0;j<q;++j){
        o.y_scales(j)=std::exp(.15*normal(gen));
        for(Index i=0;i<m;++i)Y(i,j)=o.y_scales(j)*(normal(gen)+(j<k?(2.+.05*static_cast<double>(j))*latent(i,j):0.)-.7);
    }
    auto direct_o=o;direct_o.prefer_qr=false;
    const auto warm=canonical_correlation_analysis(X,Y,o),warm_direct=canonical_correlation_analysis(X,Y,direct_o);
    const auto warm_ref=independent(X,Y,o);
    check(warm.complete()&&warm.x.used_qr&&warm.y.used_qr&&warm_direct.complete()&&warm_direct.x.svd_factorizations==1&&warm_direct.y.svd_factorizations==1,"actual QR and direct routes");
    check((warm.correlations-warm_ref.correlations).norm()<1e-10,"warm independent correlation agreement");
    std::vector<double> qm,sm,im,paired,ind_paired;double max_corr=0.,max_subspace=0.,max_cross=0.,max_map=0.,checksum=0.;
    std::size_t entries=0;double condition_x=0.,condition_y=0.;
    for(int run=0;run<7;++run){
        CanonicalCorrelationResult qr,svd;double qa,sa;
        if(run%2==0){
            auto a=timed([&]{return canonical_correlation_analysis(X,Y,o);});qr=std::move(a.first);qa=a.second;
            auto b=timed([&]{return canonical_correlation_analysis(X,Y,direct_o);});svd=std::move(b.first);sa=b.second;
        }else{
            auto b=timed([&]{return canonical_correlation_analysis(X,Y,direct_o);});svd=std::move(b.first);sa=b.second;
            auto a=timed([&]{return canonical_correlation_analysis(X,Y,o);});qr=std::move(a.first);qa=a.second;
        }
        auto ref=timed([&]{return independent(X,Y,o);});
        qm.push_back(qa);sm.push_back(sa);im.push_back(ref.second);paired.push_back(sa/qa);ind_paired.push_back(ref.second/qa);
        check(qr.complete()&&svd.complete()&&qr.x.used_qr&&qr.y.used_qr&&qr.x.svd_factorizations==0&&qr.y.svd_factorizations==0&&
            svd.x.svd_factorizations==1&&svd.y.svd_factorizations==1&&qr.retained_order==k&&svd.retained_order==k,"matched verified paths");
        for(const auto* fit:{&qr,&svd}){
            max_corr=std::max(max_corr,(fit->correlations-ref.first.correlations).cwiseAbs().maxCoeff());
            max_subspace=std::max({max_subspace,subspace_error(fit->x.training_scores,ref.first.sx),subspace_error(fit->y.training_scores,ref.first.sy)});
            Matrix cross=fit->x.training_scores.transpose()*fit->y.training_scores;cross.diagonal()-=fit->correlations.head(k);
            max_cross=std::max(max_cross,cross.norm());
            const Index i=17*run;
            max_map=std::max({max_map,(project_canonical_x(*fit,X.row(i).transpose())-fit->x.training_scores.row(i).transpose()).norm(),
                (project_canonical_y(*fit,Y.row(i).transpose())-fit->y.training_scores.row(i).transpose()).norm()});
        }
        entries=qr.tracked_workspace_entries;condition_x=qr.x.qr_condition_estimate;condition_y=qr.y.qr_condition_estimate;
        checksum+=qr.correlations.sum()+svd.correlations.sum()+ref.first.correlations.sum();
        std::cout<<"pair="<<run<<" qr_ms="<<qa<<" direct_ms="<<sa<<" independent_ms="<<ref.second<<'\n';
    }
    check(max_corr<1e-11&&max_subspace<1e-9&&max_cross<1e-10&&max_map<1e-10,"matched principal-angle and map accuracy");
    std::cout<<std::setprecision(12)<<"rows="<<m<<" x_cols="<<p<<" y_cols="<<q<<" retained="<<k<<" qr_sides=2 direct_svd_sides=2"
        <<" tracked_entries="<<entries<<" qr_x_condition="<<condition_x<<" qr_y_condition="<<condition_y
        <<" max_correlation_error="<<max_corr<<" max_subspace_error="<<max_subspace<<" max_cross_error="<<max_cross<<" max_map_error="<<max_map
        <<" median_qr_ms="<<median(qm)<<" median_direct_ms="<<median(sm)<<" median_independent_ms="<<median(im)
        <<" direct_over_qr="<<median(sm)/median(qm)<<" independent_over_qr="<<median(im)/median(qm)
        <<" paired_min="<<*std::min_element(paired.begin(),paired.end())<<" paired_max="<<*std::max_element(paired.begin(),paired.end())
        <<" ind_paired_min="<<*std::min_element(ind_paired.begin(),ind_paired.end())<<" ind_paired_max="<<*std::max_element(ind_paired.begin(),ind_paired.end())
        <<" checksum="<<checksum<<'\n';return 0;
}catch(const std::exception& e){std::cerr<<"CCA benchmark failed: "<<e.what()<<'\n';return 1;}}
