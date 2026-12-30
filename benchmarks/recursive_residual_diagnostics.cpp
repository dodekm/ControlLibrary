#include <control_library/recursive_residual_diagnostics.hpp>
#include <Eigen/Cholesky>
#include <Eigen/QR>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace control_library;
int main(){
    constexpr Eigen::Index rows=2048,p=12,training=32;
    Matrix J(rows,p);Vector y(rows);
    for(Eigen::Index i=0;i<rows;++i){
        y(i)=.5*std::sin(.041*i)+.1*std::cos(.29*i)+.04*std::sin(.71*i);
        for(Eigen::Index j=0;j<p;++j)J(i,j)=std::sin(.021*(i+1)*(j+1))+.1*std::cos(.37*(i+2)*(j+1));
    }
    const auto direct=[&](){
        Vector w(rows-training);
        for(Eigen::Index i=training;i<rows;++i){const Matrix X=J.topRows(i);const Vector prior=y.head(i),x=J.row(i).transpose();
            const Vector fit=X.colPivHouseholderQr().solve(prior);
            // Normal equations ONLY for moderate independent leverage reference.
            const Matrix H=X.transpose()*X;const double leverage=x.dot(H.ldlt().solve(x));
            w(i-training)=(y(i)-x.dot(fit))/std::sqrt(1.+leverage);}
        return w;
    };
    const Vector expected=direct();
    const auto sequential=[&](){const auto z=analyze_recursive_residuals(J,y,training);
        if(!z.complete()||z.samples.size()!=static_cast<std::size_t>(rows-training)||z.recursive_rows_attempted!=static_cast<std::size_t>(rows-training))
            throw std::runtime_error("Incomplete recursive residual benchmark");
        Vector out(rows-training);for(Eigen::Index i=0;i<out.size();++i)out(i)=z.samples[static_cast<std::size_t>(i)].residual.value;
        if((out-expected).cwiseAbs().maxCoeff()>1e-10||
            std::abs(z.samples.back().cumulative_sum.value-expected.sum())>1e-8||
            std::abs(z.samples.back().cumulative_energy.value-expected.squaredNorm())>1e-8)
            throw std::runtime_error("Independent prefix QR benchmark reference mismatch");
        return out;
    };
    const Vector observed=sequential();constexpr int batches=5;std::vector<double> st,dt;
    const auto time=[&](bool sequential_mode){const auto begin=std::chrono::steady_clock::now();
        const Vector v=sequential_mode?sequential():direct();
        if((v-expected).cwiseAbs().maxCoeff()>1e-10)throw std::runtime_error("Changed reference inputs");
        return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();};
    for(int k=0;k<batches;++k){if(k%2==0){st.push_back(time(true));dt.push_back(time(false));}
        else{dt.push_back(time(false));st.push_back(time(true));}}
    std::sort(st.begin(),st.end());std::sort(dt.begin(),dt.end());
    std::cout<<std::setprecision(12)<<"Sequential ms "<<st[batches/2]<<" Direct-prefix ms "<<dt[batches/2]
        <<" ratio "<<dt[batches/2]/st[batches/2]<<" recursive residuals "<<observed.size()
        <<" max error "<<(observed-expected).cwiseAbs().maxCoeff()<<" sum error "<<std::abs(observed.sum()-expected.sum())
        <<" energy error "<<std::abs(observed.squaredNorm()-expected.squaredNorm())<<" energy "<<observed.squaredNorm()<<'\n';
}
