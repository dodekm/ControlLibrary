#include <control_library/bounded_least_squares.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace control_library;
int main() {
    constexpr Eigen::Index m=256,n=48;
    Matrix H(1,1);H(0,0)=1.;
    while(H.rows()<m) {
        const auto d=H.rows();Matrix M(2*d,2*d);M<<H,H,H,-H;H=std::move(M);
    }
    const Matrix Q=H.leftCols(n)/std::sqrt(static_cast<double>(m));
    Vector scales(n),target(n),gradient(n),warm(n),lo=Vector::Zero(n),hi=Vector::Constant(n,2.);
    for(Eigen::Index i=0;i<n;++i) {
        scales(i)=std::scalbn(1.,static_cast<int>(i%7)-3);
        if(i%3==0){target(i)=0.;gradient(i)=.25;warm(i)=0.;}
        else if(i%3==1){target(i)=2.;gradient(i)=-.25;warm(i)=2.;}
        else {target(i)=.75;gradient(i)=0.;warm(i)=.5;}
    }
    const Matrix A=Q*scales.asDiagonal();
    const Vector b=A*target-Q*gradient.cwiseQuotient(scales);
    const auto run=[&](int mode) {
        BoundedLeastSquaresOptions o;
        if(mode!=0)o.initial=warm;
        if(mode==2)o.force_svd=true;
        const auto r=solve_bounded_least_squares(A,b,lo,hi,o);
        if(!r.complete()||r.relative_kkt>o.relative_kkt_tolerance||
            (r.coefficients-target).cwiseAbs().maxCoeff()>1e-10||
            (r.coefficients.array()<lo.array()).any()||(r.coefficients.array()>hi.array()).any())
            throw std::runtime_error("Mismatched planted BVLS optimum");
        const Vector residual=A*r.coefficients-b,g=A.transpose()*residual;
        const Vector forward=A.cwiseAbs().transpose()*(A.cwiseAbs()*r.coefficients.cwiseAbs()+b.cwiseAbs());
        for(Eigen::Index j=0;j<n;++j) {
            const double violation=r.coefficients(j)==lo(j)?std::max(0.,-g(j)):
                (r.coefficients(j)==hi(j)?std::max(0.,g(j)):std::abs(g(j)));
            if(violation>o.relative_kkt_tolerance*forward(j))
                throw std::runtime_error("Independent original box KKT");
        }
        return r;
    };
    const auto cold=run(0),qr=run(1),svd=run(2);
    constexpr int batches=7,repeats=5;
    std::vector<double> times[3];
    for(int k=0;k<batches;++k) {
        for(int p=0;p<3;++p) {
            const int mode=k%2==0?p:2-p;
            const auto begin=std::chrono::steady_clock::now();
            for(int j=0;j<repeats;++j)run(mode);
            times[mode].push_back(std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-begin).count()/repeats);
        }
    }
    for(auto& t:times)std::sort(t.begin(),t.end());
    std::cout<<std::setprecision(12);
    const auto print=[&](const char* name,int i,const BoundedLeastSquaresResult& r) {
        std::cout<<name<<" ms "<<times[i][batches/2]<<" passive "<<r.passive_solves
            <<" QR "<<r.qr_factorizations<<" SVD "<<r.svd_factorizations
            <<" admissions "<<r.activations<<" hits "<<r.boundary_hits
            <<" refinements "<<r.refinements<<" error "<<(r.coefficients-target).cwiseAbs().maxCoeff()
            <<" KKT "<<r.relative_kkt<<" residual "<<r.residual_norm<<'\n';
    };
    print("Cold QR",0,cold);print("Warm QR",1,qr);print("Warm SVD",2,svd);
    std::cout<<"Warm vs cold "<<times[0][batches/2]/times[1][batches/2]
        <<" QR vs SVD "<<times[2][batches/2]/times[1][batches/2]
        <<" cold/warm difference "<<(cold.coefficients-qr.coefficients).cwiseAbs().maxCoeff()
        <<" warm QR/SVD difference "<<(qr.coefficients-svd.coefficients).cwiseAbs().maxCoeff()<<'\n';
}
