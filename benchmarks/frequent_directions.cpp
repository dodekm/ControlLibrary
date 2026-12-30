#include <control_library/frequent_directions.hpp>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace control_library;
namespace {
using Clock=std::chrono::steady_clock;
constexpr Eigen::Index rows=384,cols=512,ell=16;
constexpr int scale_exponent=2;
double pseudodata(std::uint64_t x){
    x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;x^=x>>27;x*=0x94d049bb133111ebULL;x^=x>>31;
    return std::ldexp(static_cast<double>(static_cast<int>(x&2047)-1024),-10);
}
void make_row(Matrix& a,Eigen::Index at,Eigen::Index i){
    for(Eigen::Index j=0;j<a.cols();++j){
        double v=0.;
        for(int l=0;l<8;++l)v+=pseudodata(1009*static_cast<std::uint64_t>(i+1)+17*l)*
            pseudodata(2017*static_cast<std::uint64_t>(j+1)+31*l+47)/static_cast<double>(l+1);
        a(at,j)=v+0x1p-10*pseudodata(6517*static_cast<std::uint64_t>(i+1)+103*static_cast<std::uint64_t>(j+1));
    }
}
struct Ordinary {Matrix sketch;std::size_t compressions{};double shrinkage{};};
Ordinary ordinary(const Matrix& a,Eigen::Index capacity){
    Matrix b(capacity,a.cols());Eigen::Index used=0;Ordinary result;
    auto compress=[&]{
        Eigen::JacobiSVD<Matrix> svd(b.topRows(used),Eigen::ComputeThinV);
        const auto& s=svd.singularValues();
        const double delta=ell<s.size()?s(ell)*s(ell):0.;
        Vector sh(ell);
        for(Eigen::Index l=0;l<ell;++l)sh(l)=std::sqrt(std::max(0.,s(l)*s(l)-delta));
        b.topRows(ell)=sh.asDiagonal()*svd.matrixV().leftCols(ell).transpose();
        used=ell;result.shrinkage+=delta;++result.compressions;
    };
    for(Eigen::Index i=0;i<a.rows();++i){
        b.row(used++)=a.row(i);if(used==capacity)compress();
    }
    if(used>ell)compress();
    result.sketch=b.topRows(used);return result;
}
double ms(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();}
double median(std::vector<double> x){std::sort(x.begin(),x.end());return x[x.size()/2];}
double spectral_error(const Matrix& covariance,const Matrix& sketch,double leading){
    const Matrix difference=covariance-sketch.transpose()*sketch;
    Eigen::SelfAdjointEigenSolver<Matrix> eigen(difference,Eigen::EigenvaluesOnly);
    if(eigen.info()!=Eigen::Success)throw std::runtime_error("covariance reference");
    return eigen.eigenvalues().cwiseAbs().maxCoeff()/leading;
}
} // namespace
int main(int argc,char** argv){
    const std::string mode=argc>1?argv[1]:"both";
    FrequentDirectionsOptions options;options.sketch_rows=ell;options.data_exponent=scale_exponent;
    const bool large=mode=="stream-large"||mode=="dense-large";
    const Eigen::Index rr=large?1536:rows,cc=large?2048:cols;
    if(mode=="stream"||mode=="stream-large"){
        FrequentDirectionsAccumulator stream(cc,options);Matrix row(1,cc);
        const auto begin=Clock::now();
        for(Eigen::Index i=0;i<rr;++i){make_row(row,0,i);if(!stream.append(row).complete())throw std::runtime_error("stream append");}
        const auto result=stream.finish();const auto end=Clock::now();
        if(!result.complete())throw std::runtime_error("stream finish");
        std::cout<<"stream "<<ms(begin,end)<<" ms, rows "<<result.accepted_rows<<", cols "<<cc
                 <<", compressions "<<result.compressions<<", workspace "<<result.tracked_workspace_entries
                 <<", sketch norm "<<result.scaled_sketch_norm<<'\n';return 0;
    }
    Matrix a(rr,cc);for(Eigen::Index i=0;i<rr;++i)make_row(a,i,i);
    if(mode=="dense"||mode=="dense-large"){
        const auto begin=Clock::now();
        a*=std::scalbn(1.,-scale_exponent);
        const Matrix covariance=a.transpose()*a;
        const auto end=Clock::now();
        std::cout<<"dense "<<ms(begin,end)<<" ms, trace "<<covariance.trace()<<", covariance entries "<<covariance.size()<<'\n';return 0;
    }
    if(mode!="both")throw std::invalid_argument("mode");
    const Matrix normalized=a*std::scalbn(1.,-scale_exponent);
    const Matrix covariance=normalized.transpose()*normalized;
    Eigen::SelfAdjointEigenSolver<Matrix> full(covariance,Eigen::EigenvaluesOnly);
    if(full.info()!=Eigen::Success)throw std::runtime_error("dense covariance");
    const double leading=full.eigenvalues()(cols-1);
    std::vector<double> verified_times,buffered_times,row_times,dense_times;
    FrequentDirectionsResult last;Ordinary buffered,one;
    double checksum=0.,worst=0.;
    for(int repeat=-1;repeat<3;++repeat){
        for(int i=0;i<4;++i){
            const int which=(i+repeat+5)%4;const auto begin=Clock::now();
            if(which==0){
                auto r=frequent_directions(a,options);const auto end=Clock::now();
                if(!r.complete()||r.compressions!=23||r.accepted_rows!=rows)throw std::runtime_error("guarded FD");
                if(repeat>=0)verified_times.push_back(ms(begin,end));
                checksum+=r.scaled_sketch_norm;last=std::move(r);
            }else if(which==1){
                auto b=ordinary(normalized,2*ell);const auto end=Clock::now();
                if(b.compressions!=23)throw std::runtime_error("buffered FD");
                if(repeat>=0)buffered_times.push_back(ms(begin,end));
                checksum+=b.sketch.norm();buffered=std::move(b);
            }else if(which==2){
                auto b=ordinary(normalized,ell+1);const auto end=Clock::now();
                if(b.compressions!=368)throw std::runtime_error("one-row FD");
                if(repeat>=0)row_times.push_back(ms(begin,end));
                checksum+=b.sketch.norm();one=std::move(b);
            }else{
                const Matrix c=normalized.transpose()*normalized;const auto end=Clock::now();
                if(repeat>=0)dense_times.push_back(ms(begin,end));
                checksum+=c.trace();
            }
        }
        worst=std::max(worst,(last.sketch.transpose()*last.sketch-buffered.sketch.transpose()*buffered.sketch).norm()/covariance.norm());
    }
    if(worst>1e-10)throw std::runtime_error("unmatched identical-buffer approximation");
    const double verified=spectral_error(covariance,last.sketch,leading);
    const double ordinary_error=spectral_error(covariance,buffered.sketch,leading);
    const double row_error=spectral_error(covariance,one.sketch,leading);
    const double upper=last.covariance_error_upper_root*last.covariance_error_upper_root/leading;
    if(verified>upper||std::abs(verified-ordinary_error)>1e-10)throw std::runtime_error("covariance check");
    std::cout<<std::setprecision(9)<<"rows "<<rows<<", cols "<<cols<<", ell "<<ell
             <<"; verified "<<last.compressions<<" compressions, ordinary buffered "<<buffered.compressions
             <<", one-row "<<one.compressions<<", workspace "<<last.tracked_workspace_entries
             <<", full covariance entries "<<covariance.size()<<'\n'
             <<"relative spectral covariance error verified "<<verified<<", same-buffer "<<ordinary_error
             <<", one-row "<<row_error<<", computed verified upper "<<upper
             <<", max matched buffered Gram rel "<<worst<<'\n'
             <<"median ms verified "<<median(verified_times)<<", ordinary buffered "<<median(buffered_times)
             <<", one-row "<<median(row_times)<<", dense "<<median(dense_times)
             <<", buffered/verified "<<median(buffered_times)/median(verified_times)
             <<", one-row/verified "<<median(row_times)/median(verified_times)<<", checksum "<<checksum<<'\n';
}
