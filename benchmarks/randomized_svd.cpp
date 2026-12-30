#include <control_library/randomized_svd.hpp>
#include <Eigen/QR>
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

using namespace control_library;
namespace {
using Clock=std::chrono::steady_clock;
struct Direct {Matrix u,v;Vector s;double error{};};
Direct conventional(const Matrix& a,Eigen::Index k){
    const Eigen::JacobiSVD<Matrix> svd(a,Eigen::ComputeThinU|Eigen::ComputeThinV);
    Direct r{svd.matrixU().leftCols(k),svd.matrixV().leftCols(k),svd.singularValues().head(k),0.};
    r.error=(a-r.u*r.s.asDiagonal()*r.v.transpose()).norm()/a.norm();
    return r;
}
double ms(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();}
double median(std::vector<double> x){std::sort(x.begin(),x.end());return x[x.size()/2];}
} // namespace
int main(int argc,char** argv){
    constexpr Eigen::Index rows=4096,cols=192,k=16;
    std::mt19937_64 rng(20261230);
    auto random=[&](Eigen::Index m,Eigen::Index n){
        Matrix a(m,n);for(Eigen::Index j=0;j<n;++j)for(Eigen::Index i=0;i<m;++i)
            a(i,j)=std::ldexp(static_cast<double>(static_cast<int>(rng()%2049)-1024),-10);
        return a;
    };
    Matrix a;
    {
        const Eigen::HouseholderQR<Matrix> qu(random(rows,cols)),qv(random(cols,cols));
        const Matrix u=qu.householderQ()*Matrix::Identity(rows,cols),v=qv.householderQ()*Matrix::Identity(cols,cols);
        Vector s(cols);
        for(Eigen::Index j=0;j<cols;++j)s(j)=j<k?8.-.2*j:.02*(1.-.002*(j-k));
        a=u*s.asDiagonal()*v.transpose();
    }
    RandomizedSVDOptions o;o.order=k;o.oversampling=12;o.power_iterations=1;o.seed=20261230;
    o.maximum_relative_frobenius_error=.02;
    const std::string mode=argc>1?argv[1]:"both";
    if(mode=="randomized"){
        const auto start=Clock::now();const auto r=randomized_svd(a,o);const auto end=Clock::now();
        if(!r.complete())throw std::runtime_error("randomized single");
        std::cout<<"randomized "<<ms(start,end)<<" ms, error "<<r.relative_frobenius_error
                 <<", upper "<<r.relative_frobenius_error_upper<<", workspace "<<r.tracked_workspace_entries<<'\n';
        return 0;
    }
    if(mode=="direct"){
        const auto start=Clock::now();const auto r=conventional(a,k);const auto end=Clock::now();
        std::cout<<"direct "<<ms(start,end)<<" ms, error "<<r.error<<'\n';return 0;
    }
    if(mode!="both")throw std::invalid_argument("mode");
    const auto reference=conventional(a,k);
    std::vector<double> fast,baseline,paired;
    double worst_tail=0.,worst_singular=0.,worst_left=0.,worst_right=0.,worst_direct=0.,checksum=0.;
    RandomizedSVDResult last;
    for(int repeat=-1;repeat<7;++repeat){
        double ft=0.,dt=0.;
        auto sampled=[&]{
            const auto start=Clock::now();auto r=randomized_svd(a,o);const auto end=Clock::now();
            if(!r.complete()||!r.singular_values_available||r.retained_order!=k||r.sketch_width!=28||
               r.matrix_passes!=7||r.completed_power_iterations!=1)
                throw std::runtime_error("unmatched randomized status/work");
            ft=ms(start,end);
            worst_tail=std::max(worst_tail,std::abs(r.relative_frobenius_error-reference.error));
            worst_singular=std::max(worst_singular,(r.singular_values-reference.s).norm()/reference.s.norm());
            worst_left=std::max(worst_left,(r.left-reference.u*(reference.u.transpose()*r.left)).norm());
            worst_right=std::max(worst_right,(r.right-reference.v*(reference.v.transpose()*r.right)).norm());
            const double actual=(a-r.left*r.singular_values.asDiagonal()*r.right.transpose()).norm()/a.norm();
            worst_direct=std::max(worst_direct,std::abs(actual-r.relative_frobenius_error));
            if(r.relative_frobenius_error_upper<actual)throw std::runtime_error("upper estimate");
            checksum+=actual+r.singular_values(0);last=std::move(r);
        };
        auto direct=[&]{
            const auto start=Clock::now();const auto r=conventional(a,k);const auto end=Clock::now();
            dt=ms(start,end);checksum+=r.error+r.s(0);
        };
        if(repeat%2==0){sampled();direct();}else{direct();sampled();}
        if(repeat>=0){fast.push_back(ft);baseline.push_back(dt);paired.push_back(dt/ft);}
    }
    if(worst_tail>1e-7||worst_singular>1e-7||worst_left>5e-5||worst_right>5e-5||worst_direct>1e-10)
        throw std::runtime_error("unmatched approximation accuracy");
    std::cout<<std::setprecision(9)<<"rows "<<rows<<", cols "<<cols<<", order "<<k<<", width "<<last.sketch_width
             <<"; passes "<<last.matrix_passes<<", QR "<<last.qr_factorizations<<", SVD "<<last.compressed_svd_factorizations
             <<", original exact residual entries "<<last.exact_residual_entries<<", workspace "<<last.tracked_workspace_entries<<'\n'
             <<"direct error "<<reference.error<<", randomized error "<<last.relative_frobenius_error
             <<", upper "<<last.relative_frobenius_error_upper<<", max tail difference "<<worst_tail
             <<", singular rel "<<worst_singular<<", left subspace "<<worst_left<<", right subspace "<<worst_right
             <<", independent direct reconstruction "<<worst_direct<<'\n'
             <<"median ms randomized "<<median(fast)<<", direct "<<median(baseline)
             <<", ratio "<<median(baseline)/median(fast)<<", paired "
             <<*std::min_element(paired.begin(),paired.end())<<".."<<*std::max_element(paired.begin(),paired.end())
             <<", checksum "<<checksum<<'\n';
}
