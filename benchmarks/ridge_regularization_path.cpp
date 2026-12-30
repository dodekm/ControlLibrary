#include <control_library/ridge_regularization_path.hpp>
#include <Eigen/QR>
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
struct Timed{std::vector<RidgePathPoint> points;double milliseconds;std::size_t decompositions;};
Timed path(const Matrix& A,const Vector& b,const std::vector<double>& grid,const RidgePathOptions& o,bool reuse){
    const auto start=Clock::now();Timed out{};out.points.reserve(grid.size());
    if(reuse){auto r=ridge_regularization_path(A,b,grid,o);if(!r.complete())throw std::runtime_error("path did not complete");
        out.decompositions=r.decompositions;out.points=std::move(r.points);}
    else for(double l:grid){auto r=ridge_regularization_path(A,b,{l},o);if(!r.complete())throw std::runtime_error("individual fit did not complete");
        out.decompositions+=r.decompositions;out.points.push_back(std::move(r.points.front()));}
    out.milliseconds=std::chrono::duration<double,std::milli>(Clock::now()-start).count();return out;
}
struct Independent{Matrix coefficients;double milliseconds;};
Independent qr(const Matrix& A,const Vector& b,const std::vector<double>& grid,const RidgePathOptions& o){
    const auto start=Clock::now();const Matrix B=A*o.parameter_scales.asDiagonal();const Vector y=b-A*o.reference;
    Matrix aug(A.rows()+A.cols(),A.cols());aug.topRows(A.rows())=B;
    Vector rhs=Vector::Zero(aug.rows());rhs.head(A.rows())=y;
    Matrix points(A.cols(),static_cast<Eigen::Index>(grid.size()));
    for(std::size_t i=0;i<grid.size();++i){aug.bottomRows(A.cols())=grid[i]*Matrix::Identity(A.cols(),A.cols());
        const Vector z=aug.colPivHouseholderQr().solve(rhs);points.col(static_cast<Eigen::Index>(i))=o.reference+o.parameter_scales.asDiagonal()*z;}
    return {std::move(points),std::chrono::duration<double,std::milli>(Clock::now()-start).count()};
}
double median(std::vector<double> x){std::sort(x.begin(),x.end());return x[x.size()/2];}
double compare(const Timed& reused,const Timed& individual,const Independent& independent){
    if(reused.points.size()!=individual.points.size()||reused.decompositions!=1||individual.decompositions!=reused.points.size())
        throw std::runtime_error("unmatched work");
    double error=0.;
    for(std::size_t i=0;i<reused.points.size();++i){const auto& a=reused.points[i];const auto& b=individual.points[i];
        if(a.coefficients!=b.coefficients||a.objective.value!=b.objective.value||a.spectral_residual_squared.value!=b.spectral_residual_squared.value||
            a.generalized_cross_validation.value!=b.generalized_cross_validation.value||a.effective_degrees_of_freedom!=b.effective_degrees_of_freedom)
            throw std::runtime_error("unmatched reused/individual path diagnostics");
        const auto d=(a.coefficients-independent.coefficients.col(static_cast<Eigen::Index>(i))).norm();
        if(d>1e-10*(1.+a.coefficients.norm()))throw std::runtime_error("unmatched independent QR coefficients");
        error=std::max(error,d);
    }
    return error;
}
}
int main(){try{
    constexpr Eigen::Index n=256,p=32;constexpr std::size_t k=96;
    std::mt19937_64 gen(0x935ac);std::normal_distribution<double> normal(0.,1.);Matrix A(n,p);Vector b(n);
    RidgePathOptions o;o.reference.resize(p);o.parameter_scales.resize(p);
    for(Eigen::Index i=0;i<A.size();++i)A.data()[i]=normal(gen);
    for(Eigen::Index i=0;i<n;++i)b(i)=normal(gen);
    for(Eigen::Index j=0;j<p;++j){o.reference(j)=.05*normal(gen);o.parameter_scales(j)=std::exp(.4*normal(gen));}
    std::vector<double> grid(k);for(std::size_t i=0;i<k;++i)grid[i]=std::exp(-5.+10.*i/(k-1));
    const auto warm=path(A,b,grid,o,true),cold=path(A,b,grid,o,false);const auto ref=qr(A,b,grid,o);
    double error=compare(warm,cold,ref);std::vector<double> reused,individual,qr_times,ratios,qr_ratios;
    for(int repeat=0;repeat<9;++repeat){
        const auto first=path(A,b,grid,o,repeat%2==0),second=path(A,b,grid,o,repeat%2!=0);
        const auto& a=repeat%2==0?first:second;const auto& c=repeat%2==0?second:first;
        const auto q=qr(A,b,grid,o);error=std::max(error,compare(a,c,q));reused.push_back(a.milliseconds);individual.push_back(c.milliseconds);qr_times.push_back(q.milliseconds);
        ratios.push_back(c.milliseconds/a.milliseconds);qr_ratios.push_back(q.milliseconds/a.milliseconds);
    }
    const auto [lo,hi]=std::minmax_element(ratios.begin(),ratios.end());const auto [qlo,qhi]=std::minmax_element(qr_ratios.begin(),qr_ratios.end());
    std::cout<<std::setprecision(9)<<"rows="<<n<<" cols="<<p<<" grid="<<k<<" reused_SVDs="<<warm.decompositions<<" individual_SVDs="<<cold.decompositions
        <<" identical path means/objective/spectral/df/GCV, independent QR max coefficient norm difference="<<error
        <<"\nmedian_reused_ms="<<median(reused)<<" median_individual_ms="<<median(individual)<<" median_QR_coefficients_only_ms="<<median(qr_times)
        <<" ratio_of_medians_individual="<<median(individual)/median(reused)<<" paired_range=["<<*lo<<","<<*hi<<"]"
        <<" ratio_of_medians_QR="<<median(qr_times)/median(reused)<<" paired_QR_range=["<<*qlo<<","<<*qhi<<"]\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
