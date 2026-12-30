#include <control_library/snapshot_dmd.hpp>
#include <Eigen/QR>
#include <Eigen/SVD>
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
struct Reference {Matrix map;double projected{},outside{},full{};};
Reference independent(const Matrix& x,const Matrix& y,Eigen::Index k){
    Eigen::JacobiSVD<Matrix> svd(x,Eigen::ComputeThinV);
    const Matrix v=svd.matrixV().leftCols(k),zx=x*v,zy=y*v;
    const Matrix slopes=zx.colPivHouseholderQr().solve(zy),fit=zx*slopes;
    return {v*slopes.transpose()*v.transpose(),(zy-fit).norm()/zy.norm(),
            (y-zy*v.transpose()).norm()/y.norm(),(y-fit*v.transpose()).norm()/y.norm()};
}
double median(std::vector<double> x){std::sort(x.begin(),x.end());return x[x.size()/2];}
double ms(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();}
Matrix lift(const SnapshotDMDResult& r){return r.input_pod.basis*r.transition*r.input_pod.basis.transpose();}
} // namespace
int main(){
    constexpr Eigen::Index rows=4096,cols=48,k=12;
    std::mt19937_64 rng(20261230);std::uniform_real_distribution<double> u(-1.,1.);
    Matrix x(rows,cols),y(rows,cols),a(cols,cols);
    for(Eigen::Index j=0;j<cols;++j)for(Eigen::Index i=0;i<rows;++i)x(i,j)=u(rng)/(1.+.04*j);
    for(Eigen::Index j=0;j<cols;++j)for(Eigen::Index i=0;i<cols;++i)a(i,j)=u(rng)/std::sqrt(static_cast<double>(cols));
    y=x*a.transpose();
    for(Eigen::Index j=0;j<cols;++j)for(Eigen::Index i=0;i<rows;++i)y(i,j)+=.015*u(rng);
    SnapshotDMDOptions fast;fast.pod.order=k;SnapshotDMDOptions score_qr=fast;score_qr.prefer_orthogonal_scores=false;
    SnapshotDMDOptions direct=score_qr;direct.pod.prefer_gram=false;
    const auto reference=independent(x,y,k);
    std::array<std::vector<double>,4> times;
    double worst=0.,worst_projection=0.,worst_fit=0.,worst_full=0.,checksum=0.;
    std::array<SnapshotDMDResult,3> last;
    const std::array<SnapshotDMDOptions,3> options={fast,score_qr,direct};
    for(int repeat=-1;repeat<9;++repeat){
        for(int i=0;i<4;++i){
            const int which=(i+repeat+5)%4;const auto begin=Clock::now();
            if(which==3){
                const auto ref=independent(x,y,k);const auto end=Clock::now();
                if(repeat>=0)times[3].push_back(ms(begin,end));
                checksum+=ref.full+ref.map(0,0);
            }else{
                auto r=fit_snapshot_dmd(x,y,options[static_cast<std::size_t>(which)]);
                const auto end=Clock::now();
                if(repeat>=0)times[static_cast<std::size_t>(which)].push_back(ms(begin,end));
                if(!r.complete()||!r.transition_available)throw std::runtime_error("fit");
                worst=std::max(worst,(lift(r)-reference.map).norm()/reference.map.norm());
                worst_projection=std::max(worst_projection,std::abs(r.relative_output_projection_error-reference.outside));
                worst_fit=std::max(worst_fit,std::abs(r.relative_projected_fit_error-reference.projected));
                worst_full=std::max(worst_full,std::abs(r.relative_one_step_error-reference.full));
                checksum+=r.relative_one_step_error+r.transition(0,0);
                last[static_cast<std::size_t>(which)]=std::move(r);
            }
        }
    }
    if(!last[0].input_pod.used_gram||!last[0].used_orthogonal_scores||last[0].score_qr_factorizations!=0||
       !last[1].input_pod.used_gram||last[1].score_qr_factorizations!=1||
       last[2].input_pod.used_gram||last[2].input_pod.direct_svd_factorizations!=1||last[2].score_qr_factorizations!=1||
       worst>1e-10||worst_projection>1e-10||worst_fit>1e-10||worst_full>1e-10)
        throw std::runtime_error("unmatched route or accuracy");
    std::cout<<std::setprecision(9)<<"rows "<<rows<<", columns "<<cols<<", retained "<<k
             <<"; max map rel "<<worst<<", projection "<<worst_projection<<", fit "<<worst_fit<<", one-step "<<worst_full<<'\n';
    for(int i=0;i<3;++i){
        const auto& r=last[static_cast<std::size_t>(i)];
        std::cout<<"route "<<i<<" Gram "<<r.input_pod.gram_factorizations<<", SVD "<<r.input_pod.direct_svd_factorizations
                 <<", QR "<<r.score_qr_factorizations<<", original row guards "<<r.exact_projected_rows
                 <<", original cross reductions "<<r.exact_score_products<<", workspace entries "<<r.tracked_workspace_entries<<'\n';
    }
    std::cout<<"median ms fast "<<median(times[0])<<", same Gram + QR "<<median(times[1])
             <<", verified direct "<<median(times[2])<<", independent SVD/QR "<<median(times[3])<<'\n';
    for(int j=1;j<4;++j){
        std::vector<double> paired;
        for(std::size_t i=0;i<times[0].size();++i)paired.push_back(times[static_cast<std::size_t>(j)][i]/times[0][i]);
        std::cout<<"route "<<j<<" median ratio "<<median(times[static_cast<std::size_t>(j)])/median(times[0])
                 <<", paired "<<*std::min_element(paired.begin(),paired.end())<<".."<<*std::max_element(paired.begin(),paired.end())<<'\n';
    }
    std::cout<<"checksum "<<checksum<<'\n';
}
