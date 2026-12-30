#include <control_library/variable_projection.hpp>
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
struct Evaluation {Vector c,r;Matrix J;std::size_t calls{},qr{},svd{};};

int main() {
    constexpr Eigen::Index rows=192,columns=10,p=8;
    Matrix base(rows,columns),offset_derivative(rows,p);
    std::vector<Matrix> D(static_cast<std::size_t>(p),Matrix(rows,columns));
    Vector observations(rows),theta(p);
    for(Eigen::Index i=0;i<rows;++i) {
        const double t=static_cast<double>(i+1)/(rows+1);
        for(Eigen::Index j=0;j<columns;++j) {
            base(i,j)=std::sin(3.14159265358979323846*t*(j+1));
            for(Eigen::Index k=0;k<p;++k)
                D[static_cast<std::size_t>(k)](i,j)=.04*std::cos(.17*(i+1)*(j+2)+.37*(k+1));
        }
        for(Eigen::Index k=0;k<p;++k)offset_derivative(i,k)=.02*std::sin(.03*(i+1)*(k+1));
        observations(i)=.4*std::sin(.11*i)+.6*std::cos(.037*i)+.03*(i%7);
    }
    for(Eigen::Index k=0;k<p;++k)theta(k)=.15*std::cos(.4*k);
    const auto model=[&](const Vector& x,bool derivatives) {
        VariableProjectionModel m;m.design=base;
        for(Eigen::Index k=0;k<p;++k)m.design.noalias()+=x(k)*D[static_cast<std::size_t>(k)];
        m.offset=offset_derivative*x;
        if(derivatives){m.design_derivatives=D;m.offset_jacobian=offset_derivative;}
        return m;
    };
    // Independent ordinary-range formula on this well-conditioned fixture.
    // Normal matrix used ONLY as a reference, never by the production path.
    const auto m=model(theta,true);
    const auto qr=m.design.colPivHouseholderQr();
    const Vector ref_c=qr.solve(Vector(observations-m.offset));
    const Vector ref_r=m.design*ref_c+m.offset-observations;
    const Matrix normal=m.design.transpose()*m.design;
    Eigen::LDLT<Matrix> ldlt(normal);
    Matrix expected(rows,p);
    for(Eigen::Index k=0;k<p;++k) {
        const auto& d=D[static_cast<std::size_t>(k)];
        const Vector v=d*ref_c+offset_derivative.col(k);
        expected.col(k)=v-m.design*qr.solve(v)-m.design*ldlt.solve(d.transpose()*ref_r);
    }
    const auto run=[&](bool analytic) {
        Evaluation out;
        const auto fit=[&](const Vector& x,bool derivatives) {
            ++out.calls;
            auto e=evaluate_variable_projection(model(x,derivatives),observations);
            if(!e.complete())throw std::runtime_error("Uncertified projection benchmark fit");
            out.qr+=e.qr_factorizations;out.svd+=e.svd_factorizations;
            return e;
        };
        auto center=fit(theta,analytic);out.c=center.coefficients;out.r=center.residual;
        if(analytic)out.J=center.jacobian;
        else {
            out.J.resize(rows,p);
            for(Eigen::Index k=0;k<p;++k) {
                Vector hi=theta,lo=theta;
                constexpr double h=1e-5;hi(k)+=h;lo(k)-=h;
                auto plus=fit(hi,false),minus=fit(lo,false);
                out.J.col(k)=(plus.residual-minus.residual)/(hi(k)-lo(k));
            }
        }
        if((out.c-ref_c).cwiseAbs().maxCoeff()>1e-12||
           (out.r-ref_r).cwiseAbs().maxCoeff()>1e-12||
           (out.J-expected).cwiseAbs().maxCoeff()>2e-8)
            throw std::runtime_error("Independent variable projection reference mismatch");
        return out;
    };
    const auto analytic=run(true),fd=run(false);
    constexpr int batches=7,repeats=3;
    std::vector<double> a_times,f_times;
    const auto time=[&](bool a) {
        const auto begin=std::chrono::steady_clock::now();
        for(int j=0;j<repeats;++j) {
            const auto v=run(a);
            if(v.calls!=(a?analytic.calls:fd.calls))throw std::runtime_error("Changed callback count");
        }
        return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count()/repeats;
    };
    for(int k=0;k<batches;++k) {
        if(k%2==0){a_times.push_back(time(true));f_times.push_back(time(false));}
        else {f_times.push_back(time(false));a_times.push_back(time(true));}
    }
    std::sort(a_times.begin(),a_times.end());std::sort(f_times.begin(),f_times.end());
    std::cout<<std::setprecision(12)
        <<"Analytic ms "<<a_times[batches/2]<<" calls "<<analytic.calls<<" QR/SVD "<<analytic.qr<<'/'<<analytic.svd
        <<" Jacobian error "<<(analytic.J-expected).cwiseAbs().maxCoeff()<<'\n'
        <<"Central FD ms "<<f_times[batches/2]<<" calls "<<fd.calls<<" QR/SVD "<<fd.qr<<'/'<<fd.svd
        <<" Jacobian error "<<(fd.J-expected).cwiseAbs().maxCoeff()<<'\n'
        <<"Elapsed ratio "<<f_times[batches/2]/a_times[batches/2]
        <<" center coefficient difference "<<(analytic.c-fd.c).cwiseAbs().maxCoeff()
        <<" center residual difference "<<(analytic.r-fd.r).cwiseAbs().maxCoeff()
        <<" residual norm "<<analytic.r.norm()<<'\n';
}
