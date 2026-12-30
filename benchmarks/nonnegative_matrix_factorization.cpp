#include <control_library/nonnegative_matrix_factorization.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace control_library;
namespace {
using Clock=std::chrono::steady_clock;
using Row=Eigen::RowVectorXd;
struct Ordinary {Matrix left,right;double residual{},kkt{};};
Ordinary ordinary(const Matrix& a,Matrix w,Matrix h,std::size_t sweeps){
    for(Eigen::Index l=0;l<w.cols();++l){
        const double peak=w.col(l).maxCoeff();w.col(l)/=peak;h.row(l)*=peak;
    }
    for(std::size_t sweep=0;sweep<sweeps;++sweep){
        Matrix r=a-w*h;
        for(Eigen::Index l=0;l<w.cols();++l){
            const Row old=h.row(l);
            const double den=w.col(l).squaredNorm();
            if(den==0.)continue;
            h.row(l)=(old+w.col(l).transpose()*r/den).cwiseMax(0.);
            r.noalias()-=w.col(l)*(h.row(l)-old);
        }
        r=a-w*h;
        for(Eigen::Index l=0;l<w.cols();++l){
            const Vector old=w.col(l);const Row oldh=h.row(l);
            const double hp=oldh.maxCoeff();if(hp==0.)continue;
            const Row d=oldh/hp;
            const Vector next=(old*hp+r*d.transpose()/d.squaredNorm()).cwiseMax(0.);
            const double peak=next.maxCoeff();
            if(peak!=0.){w.col(l)=next/peak;h.row(l)=d*peak;}
            else{w.col(l).setZero();h.row(l)=d;}
            r.noalias()+=old*oldh;r.noalias()-=w.col(l)*h.row(l);
        }
    }
    const Matrix fit=w*h,r=a-fit;
    Matrix c=r,d=r;
    for(Eigen::Index j=0;j<a.cols();++j){const double z=std::max(a.col(j).maxCoeff(),fit.col(j).maxCoeff());if(z!=0.)c.col(j)/=z;}
    for(Eigen::Index i=0;i<a.rows();++i){const double z=std::max(a.row(i).maxCoeff(),fit.row(i).maxCoeff());if(z!=0.)d.row(i)/=z;}
    const Matrix gr=w.transpose()*c,gl=d*h.transpose();
    double kkt=0.;
    for(Eigen::Index l=0;l<w.cols();++l){
        const double wn=w.col(l).norm(),hn=h.row(l).norm();
        if(wn!=0.)for(Eigen::Index j=0;j<a.cols();++j){
            const double g=gr(l,j)/wn;kkt=std::max(kkt,h(l,j)>0.?std::abs(g):std::max(0.,g));
        }
        if(hn!=0.)for(Eigen::Index i=0;i<a.rows();++i){
            const double g=gl(i,l)/hn;kkt=std::max(kkt,w(i,l)>0.?std::abs(g):std::max(0.,g));
        }
    }
    return {std::move(w),std::move(h),r.norm()/a.norm(),kkt};
}
double ms(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();}
double median(std::vector<double> x){std::sort(x.begin(),x.end());return x[x.size()/2];}
} // namespace
int main(){
    constexpr Eigen::Index rows=256,cols=192,rank=12;constexpr std::size_t sweeps=8;
    std::mt19937_64 rng(20261230);std::uniform_real_distribution<double> u(.05,1.);
    auto random=[&](Eigen::Index m,Eigen::Index n){
        Matrix a(m,n);for(Eigen::Index j=0;j<n;++j)for(Eigen::Index i=0;i<m;++i)a(i,j)=u(rng);return a;
    };
    Matrix a=random(rows,rank)*random(rank,cols);
    a+=.025*random(rows,cols);const Matrix w=random(rows,rank),h=random(rank,cols);
    NonnegativeMatrixFactorizationOptions cached;cached.maximum_sweeps=sweeps;
    NonnegativeMatrixFactorizationOptions direct=cached;direct.refresh_each_block=true;
    const auto ref=ordinary(a,w,h,sweeps);
    std::array<std::vector<double>,3> times;
    double worst=0.,worst_res=0.,worst_kkt=0.,checksum=0.;
    std::array<NonnegativeMatrixFactorizationResult,2> last;
    for(int repeat=-1;repeat<7;++repeat){
        for(int i=0;i<3;++i){
            const int which=(i+repeat+4)%3;const auto begin=Clock::now();
            if(which==2){
                const auto r=ordinary(a,w,h,sweeps);const auto end=Clock::now();
                if(repeat>=0)times[2].push_back(ms(begin,end));
                checksum+=r.residual+r.kkt;
            }else{
                auto r=fit_nonnegative_matrix_factorization(a,w,h,which==0?cached:direct);
                const auto end=Clock::now();
                if(repeat>=0)times[static_cast<std::size_t>(which)].push_back(ms(begin,end));
                if(r.status!=NumericalStatus::max_iterations||r.accepted_sweeps!=sweeps||
                   r.block_updates!=2*rank*sweeps||!r.right_available)
                    throw std::runtime_error("unmatched work or status");
                worst=std::max({worst,(r.left-ref.left).norm()/ref.left.norm(),
                                (r.right-ref.right).norm()/ref.right.norm()});
                worst_res=std::max(worst_res,std::abs(r.relative_residual-ref.residual));
                worst_kkt=std::max(worst_kkt,std::abs(std::max(r.left_stationarity,r.right_stationarity)-ref.kkt));
                checksum+=r.relative_residual+std::max(r.left_stationarity,r.right_stationarity);
                last[static_cast<std::size_t>(which)]=std::move(r);
            }
        }
    }
    if(worst>1e-10||worst_res>1e-10||worst_kkt>1e-10||
       last[0].full_residual_evaluations!=1+2*sweeps||
       last[1].full_residual_evaluations!=1+2*rank*sweeps)
        throw std::runtime_error("unmatched output or refresh counts");
    std::cout<<std::setprecision(9)<<"rows "<<rows<<", cols "<<cols<<", rank "<<rank<<", sweeps "<<sweeps
             <<"; max factor rel "<<worst<<", residual "<<worst_res<<", KKT "<<worst_kkt<<'\n';
    for(int i=0;i<2;++i){
        const auto& r=last[static_cast<std::size_t>(i)];
        std::cout<<"route "<<i<<" blocks "<<r.block_updates<<", residual rebuilds "<<r.full_residual_evaluations
                 <<", exact residual "<<r.exact_residual_entries<<", exact block "<<r.exact_block_entries
                 <<", exact KKT "<<r.exact_stationarity_entries<<", accepted "<<r.accepted_sweeps
                 <<", residual "<<r.relative_residual<<", KKT "<<std::max(r.left_stationarity,r.right_stationarity)<<'\n';
    }
    std::cout<<"median ms cached "<<median(times[0])<<", direct refreshed "<<median(times[1])
             <<", independent ordinary cached "<<median(times[2])<<'\n';
    for(int j=1;j<3;++j){
        std::vector<double> paired;
        for(std::size_t i=0;i<times[0].size();++i)paired.push_back(times[static_cast<std::size_t>(j)][i]/times[0][i]);
        std::cout<<"route "<<j<<" median ratio "<<median(times[static_cast<std::size_t>(j)])/median(times[0])
                 <<", paired "<<*std::min_element(paired.begin(),paired.end())<<".."<<*std::max_element(paired.begin(),paired.end())<<'\n';
    }
    std::cout<<"checksum "<<checksum<<'\n';
}
