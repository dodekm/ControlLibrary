#include <control_library/principal_component_pursuit.hpp>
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
using Clock=std::chrono::steady_clock;
struct Ordinary {double objective{},gap{},feasibility{};std::size_t iterations{},svd{};bool complete{};};
Ordinary ordinary(const Matrix& a,double lambda,double rho,double gap_tol,double feas_tol,std::size_t limit){
    const Eigen::Index m=a.rows(),n=a.cols();const double an=a.norm();
    Matrix l=Matrix::Zero(m,n),s=l,u=l;Ordinary r;
    for(std::size_t it=0;it<limit;++it){
        const Matrix q=a-s+u;
        Eigen::JacobiSVD<Matrix> svd(q,Eigen::ComputeThinU|Eigen::ComputeThinV);++r.svd;
        const Vector sh=(svd.singularValues().array()-1./rho).max(0.);
        l.noalias()=svd.matrixU()*sh.asDiagonal()*svd.matrixV().transpose();
        const Matrix target=a-l+u;
        s=target.unaryExpr([&](double v){return std::copysign(std::max(0.,std::abs(v)-lambda/rho),v);});
        const Matrix residual=a-l-s;u+=residual;++r.iterations;
        r.feasibility=residual.norm()/an;
        Eigen::JacobiSVD<Matrix> actual_l(l),ds(rho*u);r.svd+=2;
        r.objective=actual_l.singularValues().sum()+lambda*(a-l).cwiseAbs().sum();
        Matrix dual=rho*u;
        const double factor=std::max({1.,ds.singularValues()(0),dual.cwiseAbs().maxCoeff()/lambda});
        dual/=factor;
        const double lower=(a.array()*dual.array()).sum();
        r.gap=(r.objective-lower)/r.objective;
        if(r.gap<=gap_tol&&r.feasibility<=feas_tol){r.complete=true;return r;}
    }
    return r;
}
double ms(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();}
double median(std::vector<double> x){std::sort(x.begin(),x.end());return x[x.size()/2];}
double actual_objective(const Matrix& a,const PrincipalComponentPursuitResult& r){
    Eigen::JacobiSVD<Matrix> svd(r.low_rank);
    return svd.singularValues().sum()+r.sparse_weight*(a-r.low_rank).cwiseAbs().sum();
}
} // namespace
int main(){
    constexpr Eigen::Index m=32,n=24,k=3;
    std::mt19937_64 rng(20261230);
    auto random=[&](Eigen::Index rows,Eigen::Index cols){
        Matrix a(rows,cols);for(Eigen::Index j=0;j<cols;++j)for(Eigen::Index i=0;i<rows;++i)
            a(i,j)=std::ldexp(static_cast<double>(static_cast<int>(rng()%2049)-1024),-10);
        return a;
    };
    Matrix a=.25*random(m,k)*random(k,n);
    for(Eigen::Index j=0;j<n;++j)for(Eigen::Index i=0;i<m;++i)
        if(rng()%20==0)a(i,j)+=rng()%2?1.5:-1.5;
    int e=0;std::frexp(a.cwiseAbs().maxCoeff(),&e);const Matrix normalized=a*std::scalbn(1.,-e);
    PrincipalComponentPursuitOptions frequent;
    frequent.sparse_weight=1./std::sqrt(static_cast<double>(m));frequent.penalty=2.;
    frequent.maximum_iterations=2000;frequent.maximum_svd_factorizations=6500;
    frequent.relative_gap_tolerance=2e-5;frequent.relative_feasibility_tolerance=1e-6;frequent.certificate_interval=1;
    auto periodic=frequent;periodic.certificate_interval=8;
    const auto reference=ordinary(normalized,*frequent.sparse_weight,frequent.penalty,
                                  frequent.relative_gap_tolerance,frequent.relative_feasibility_tolerance,
                                  frequent.maximum_iterations);
    if(!reference.complete)throw std::runtime_error("ordinary comparator incomplete");
    std::vector<double> every,sampled,baseline,paired;PrincipalComponentPursuitResult f,p;
    double max_obj=0.,checksum=0.;
    for(int repeat=-1;repeat<3;++repeat){
        double ft=0.,pt=0.;
        for(int i=0;i<3;++i){
            const int which=(i+repeat+4)%3;const auto begin=Clock::now();
            if(which==2){
                const auto r=ordinary(normalized,*frequent.sparse_weight,frequent.penalty,
                                      frequent.relative_gap_tolerance,frequent.relative_feasibility_tolerance,
                                      frequent.maximum_iterations);
                const auto end=Clock::now();
                if(!r.complete)throw std::runtime_error("ordinary run incomplete");
                if(repeat>=0)baseline.push_back(ms(begin,end));
                checksum+=r.objective;
            }else{
                auto r=principal_component_pursuit(a,which==0?frequent:periodic);const auto end=Clock::now();
                if(!r.complete()){
                    std::cerr<<"route "<<which<<" it "<<r.iterations<<", gap "<<r.relative_gap
                             <<", raw "<<r.raw_relative_feasibility<<", "<<r.message<<'\n';
                    throw std::runtime_error("verified run incomplete");
                }
                const double objective=actual_objective(normalized,r);
                max_obj=std::max(max_obj,std::abs(objective-reference.objective)/reference.objective);
                if(r.relative_gap>frequent.relative_gap_tolerance||
                   r.raw_relative_feasibility_upper>frequent.relative_feasibility_tolerance||
                   r.relative_feasibility_upper>frequent.relative_feasibility_tolerance)
                    throw std::runtime_error("unmatched tolerance");
                checksum+=objective;
                if(which==0){ft=ms(begin,end);f=std::move(r);}
                else{pt=ms(begin,end);p=std::move(r);}
            }
        }
        if(repeat>=0){every.push_back(ft);sampled.push_back(pt);paired.push_back(ft/pt);}
    }
    if(max_obj>5e-5)throw std::runtime_error("unmatched convex objective");
    std::cout<<std::setprecision(9)<<"matrix "<<m<<"x"<<n<<"; actual relative objective difference "<<max_obj<<'\n'
             <<"every iteration: "<<f.iterations<<", SVD "<<f.svd_factorizations<<", cert "<<f.certificate_checks
             <<", gap "<<f.relative_gap<<", raw feasibility "<<f.raw_relative_feasibility<<", upper "<<f.raw_relative_feasibility_upper<<'\n'
             <<"periodic: "<<p.iterations<<", SVD "<<p.svd_factorizations<<", cert "<<p.certificate_checks
             <<", gap "<<p.relative_gap<<", raw feasibility "<<p.raw_relative_feasibility<<", upper "<<p.raw_relative_feasibility_upper<<'\n'
             <<"ordinary: "<<reference.iterations<<", SVD "<<reference.svd<<", gap "<<reference.gap
             <<", feasibility "<<reference.feasibility<<'\n'
             <<"median ms every "<<median(every)<<", periodic "<<median(sampled)<<", ordinary "<<median(baseline)
             <<", ratio "<<median(every)/median(sampled)<<", paired "
             <<*std::min_element(paired.begin(),paired.end())<<".."<<*std::max_element(paired.begin(),paired.end())
             <<", checksum "<<checksum<<'\n';
}
