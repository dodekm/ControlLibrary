#include <control_library/snapshot_pod.hpp>
#include <Eigen/SVD>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__linux__)
#include <sys/resource.h>
#endif

using namespace control_library;
namespace {
using Index=Eigen::Index;
using Clock=std::chrono::steady_clock;
struct Fixture {Matrix X;SnapshotPODOptions options;};
Fixture fixture(bool wide,bool large=false){
    const Index short_dimension=large?64:48,long_dimension=large?8192:2048,k=12;
    const Index m=wide?short_dimension:long_dimension,n=wide?long_dimension:short_dimension;
    Matrix X(m,n);std::mt19937_64 gen(wide?0xc4829:0xe493a);std::normal_distribution<double> normal(0.,1.);
    for(Index j=0;j<n;++j)for(Index i=0;i<m;++i){
        const double amplitude=(wide?i:j)<k?3.:1.;
        X(i,j)=amplitude*normal(gen)+.3+.1*std::sin(static_cast<double>(j%9));
    }
    SnapshotPODOptions o;o.order=k;return {std::move(X),std::move(o)};
}
struct Reference {Vector singular;Matrix basis;double error,energy;};
Reference independent(const Matrix& X,Index k){
    const Matrix z=X.rowwise()-X.colwise().mean();
    Eigen::JacobiSVD<Matrix> svd(z,Eigen::ComputeThinV);
    if(svd.info()!=Eigen::Success)throw std::runtime_error("Independent SVD failed");
    Matrix v=svd.matrixV().leftCols(k),s=z*v;
    return {svd.singularValues(),v,(z-s*v.transpose()).norm()/z.norm(),s.squaredNorm()/z.squaredNorm()};
}
template<class F> auto timed(F f){const auto start=Clock::now();auto r=f();
    return std::pair{std::move(r),std::chrono::duration<double,std::milli>(Clock::now()-start).count()};}
double median(std::vector<double> x){std::sort(x.begin(),x.end());return x[x.size()/2];}
void check(bool yes,const char* what){if(!yes)throw std::runtime_error(what);}
double projector_error(const Matrix& a,const Matrix& b){
    // Avoid allocating a p-by-p projector for the wide case. The
    // orthonormal subspace residual is stable also when nearly equal.
    return (a-b*(b.transpose()*a)).norm();
}
void benchmark(bool wide){
    auto f=fixture(wide);auto direct_o=f.options;direct_o.prefer_gram=false;
    const auto warm=fit_snapshot_pod(f.X,f.options),warm_direct=fit_snapshot_pod(f.X,direct_o);
    const auto warm_ref=independent(f.X,f.options.order);
    if(!warm.complete()||!warm.used_gram)std::cerr<<"Gram warm "<<warm.message<<" relative="<<warm.gram_relative_error_estimate<<" subspace="<<warm.gram_subspace_error_estimate<<'\n';
    check(warm.complete()&&warm.used_gram&&warm_direct.complete()&&warm_direct.direct_svd_factorizations==1,"benchmark methods matched and actual Gram path");
    std::vector<double> gm,dm,im,paired,ind_paired;
    double max_s=0.,max_subspace=0.,max_recon=0.,max_energy=0.,checksum=0.,max_mode=0.;
    std::size_t entries=0,exact_centers=0;double gram_bound=0.,subspace_bound=0.;
    for(int run=0;run<7;++run){
        SnapshotPODResult g,d;double ga,da;
        if(run%2==0){
            auto a=timed([&]{return fit_snapshot_pod(f.X,f.options);});g=std::move(a.first);ga=a.second;
            auto b=timed([&]{return fit_snapshot_pod(f.X,direct_o);});d=std::move(b.first);da=b.second;
        }else{
            auto b=timed([&]{return fit_snapshot_pod(f.X,direct_o);});d=std::move(b.first);da=b.second;
            auto a=timed([&]{return fit_snapshot_pod(f.X,f.options);});g=std::move(a.first);ga=a.second;
        }
        auto ref=timed([&]{return independent(f.X,f.options.order);});
        check(g.complete()&&d.complete()&&g.used_gram&&g.direct_svd_factorizations==0&&d.direct_svd_factorizations==1&&
            g.retained_order==d.retained_order&&g.numerical_rank==d.numerical_rank,"matched rank and order");
        const auto& rr=ref.first;
        const Index q=g.singular_values.size();
        max_s=std::max(max_s,(g.singular_values-rr.singular.head(q)).norm()/rr.singular(0));
        max_s=std::max(max_s,(d.singular_values-rr.singular.head(q)).norm()/rr.singular(0));
        max_subspace=std::max(max_subspace,projector_error(g.basis,rr.basis));
        max_subspace=std::max(max_subspace,projector_error(d.basis,rr.basis));
        max_recon=std::max(max_recon,std::abs(g.relative_reconstruction_error-rr.error));
        max_recon=std::max(max_recon,std::abs(d.relative_reconstruction_error-rr.error));
        max_energy=std::max(max_energy,std::abs(g.explained_energy_fraction-rr.energy));
        max_energy=std::max(max_energy,std::abs(d.explained_energy_fraction-rr.energy));
        max_mode=std::max(max_mode,std::max(g.maximum_mode_error,d.maximum_mode_error));
        entries=g.tracked_workspace_entries;exact_centers=g.exact_center_columns;
        gram_bound=g.gram_relative_error_estimate;subspace_bound=g.gram_subspace_error_estimate;
        checksum+=g.singular_values(0)+d.singular_values(0)+rr.singular(0)+g.relative_reconstruction_error;
        gm.push_back(ga);dm.push_back(da);im.push_back(ref.second);paired.push_back(da/ga);ind_paired.push_back(ref.second/ga);
        std::cout<<(wide?"wide":"tall")<<" pair="<<run<<" gram_ms="<<ga<<" direct_verified_ms="<<da<<" independent_svd_ms="<<ref.second<<'\n';
    }
    check(max_s<1e-10&&max_subspace<1e-9&&max_recon<1e-11&&max_energy<1e-11&&max_mode<1e-8,"matched projected subspace accuracy");
    std::cout<<std::setprecision(12)<<"shape="<<(wide?"wide":"tall")<<" rows="<<f.X.rows()<<" cols="<<f.X.cols()
        <<" order="<<f.options.order<<" effective_rows="<<warm.working_rows<<" gram_dimension="<<warm.gram_dimension
        <<" numerical_rank="<<warm.numerical_rank<<" exact_center_columns="<<exact_centers<<" tracked_entries="<<entries
        <<" max_relative_spectrum="<<max_s<<" max_subspace_residual="<<max_subspace<<" max_reconstruction_error="<<max_recon
        <<" max_energy_error="<<max_energy<<" max_mode_error="<<max_mode<<" gram_relative_bound="<<gram_bound<<" gram_subspace_bound="<<subspace_bound
        <<" median_gram_ms="<<median(gm)<<" median_direct_verified_ms="<<median(dm)<<" median_independent_ms="<<median(im)
        <<" direct_over_gram="<<median(dm)/median(gm)<<" independent_over_gram="<<median(im)/median(gm)
        <<" pair_min="<<*std::min_element(paired.begin(),paired.end())<<" pair_max="<<*std::max_element(paired.begin(),paired.end())
        <<" independent_pair_min="<<*std::min_element(ind_paired.begin(),ind_paired.end())<<" independent_pair_max="<<*std::max_element(ind_paired.begin(),ind_paired.end())
        <<" checksum="<<checksum<<'\n';
    // Compare ordinary post-fit maps on identical basis/units. The
    // independent affine formula does not contain the physical range
    // or signed cancellation guards of the library transformations.
    constexpr Index batch=128;
    const auto& fit=warm;
    Vector factors(f.X.cols());for(Index j=0;j<factors.size();++j)
        factors(j)=std::scalbn(fit.variable_scales(j),fit.snapshot_exponent);
    std::vector<double> guarded_map_ms,direct_map_ms;double map_error=0.,coord_error=0.,map_checksum=0.;
    const auto map=[&](bool guarded){
        Matrix coords(batch,fit.retained_order),lifted(batch,fit.dimension);
        for(Index i=0;i<batch;++i){
            const Vector row=f.X.row(i%f.X.rows()).transpose();Vector c,x;
            if(guarded){c=project_snapshot_pod(fit,row);x=reconstruct_snapshot_pod(fit,c);}
            else{
                const Vector z=(row-fit.center).cwiseQuotient(factors)-fit.scaled_center_offset;
                c=fit.basis.transpose()*z;
                x=fit.center+(factors.array()*(fit.basis*c+fit.scaled_center_offset).array()).matrix();
            }
            coords.row(i)=c.transpose();lifted.row(i)=x.transpose();
        }
        return std::pair{std::move(coords),std::move(lifted)};
    };
    for(int run=0;run<7;++run){
        auto a=timed([&]{return map(run%2==0);});auto b=timed([&]{return map(run%2!=0);});
        const auto& g=run%2==0?a:b;const auto& d=run%2==0?b:a;
        guarded_map_ms.push_back(g.second);direct_map_ms.push_back(d.second);
        map_error=std::max(map_error,(g.first.second-d.first.second).norm()/(1.+d.first.second.norm()));
        coord_error=std::max(coord_error,(g.first.first-d.first.first).norm()/(1.+d.first.first.norm()));
        map_checksum+=g.first.second.norm()+d.first.first.norm();
    }
    check(map_error<1e-12&&coord_error<1e-12,"matched ordinary affine transforms");
    std::cout<<"transform_shape="<<(wide?"wide":"tall")<<" batch="<<batch<<" median_guarded_map_ms="<<median(guarded_map_ms)
        <<" median_independent_map_ms="<<median(direct_map_ms)<<" independent_over_guarded_map="<<median(direct_map_ms)/median(guarded_map_ms)
        <<" relative_coordinate_error="<<coord_error<<" relative_lift_error="<<map_error<<" map_checksum="<<map_checksum<<'\n';
}
}
int main(int argc,char** argv){try{
    if(argc==4&&std::string(argv[1])=="--single"){
        const std::string shape=argv[3];const bool wide=shape=="wide"||shape=="large-wide";
        const bool large=shape=="large-tall"||shape=="large-wide";
        check(shape=="tall"||shape=="wide"||large,"invalid shape");auto f=fixture(wide,large);
        const std::string mode=argv[2];
        if(mode=="independent"){
            const auto v=independent(f.X,f.options.order);std::cout<<"independent checksum="<<v.singular(0)+v.error<<'\n';
        }else{
            check(mode=="gram"||mode=="direct","invalid mode");f.options.prefer_gram=mode=="gram";
            const auto r=fit_snapshot_pod(f.X,f.options);
            check(r.complete()&&r.used_gram==(mode=="gram"),"single verified path");
            std::cout<<mode<<" checksum="<<r.singular_values(0)+r.relative_reconstruction_error<<'\n';
        }
#if defined(__linux__)
        rusage usage{};if(getrusage(RUSAGE_SELF,&usage)==0)
            std::cout<<"shape="<<shape<<" mode="<<mode<<" self_peak_rss_kib="<<usage.ru_maxrss<<'\n';
#endif
        return 0;
    }
    check(argc==1,"invalid command arguments");benchmark(false);benchmark(true);return 0;
}catch(const std::exception& e){std::cerr<<"Snapshot POD benchmark failed: "<<e.what()<<'\n';return 1;}}
