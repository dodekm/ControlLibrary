#include <control_library/deterministic_subspace_realization.hpp>
#include <Eigen/QR>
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
using Index=Eigen::Index;
using Clock=std::chrono::steady_clock;
struct Ordinary {DiscreteStateSpace model;Vector initial;Index input_rank{},projected_rank{},shift_rank{},fit_rank{};};
Matrix record(const DiscreteStateSpace& m,Vector x,const Matrix& u){
    Matrix y(m.C.rows(),u.cols());for(Index k=0;k<u.cols();++k){y.col(k)=m.C*x+m.D*u.col(k);if(k+1<u.cols())x=(m.A*x+m.B*u.col(k)).eval();}return y;
}
Matrix normalize(const Matrix& a,Eigen::VectorXi& units){
    Matrix out=a;units.resize(a.rows());for(Index i=0;i<a.rows();++i){int e=0;std::frexp(a.row(i).cwiseAbs().maxCoeff(),&e);units(i)=e;
        for(Index j=0;j<a.cols();++j)out(i,j)=std::scalbn(a(i,j),-e);}return out;
}
Matrix hankel(const Matrix& a,Index h,Index J){Matrix H(J,h*a.rows());for(Index k=0;k<h;++k)H.middleCols(k*a.rows(),a.rows())=a.middleCols(k,J).transpose();return H;}
// Conventional independent thin-Q subtraction formulation. This is a
// genuine orthogonal-complement calculation with no J-by-J projector,
// but it lacks the library's original arithmetic and physical range checks.
Ordinary direct_thin_q(const Matrix& inputs,const Matrix& outputs,Index n,Index h,double dt){
    const Index m=inputs.rows(),p=outputs.rows(),N=outputs.cols(),J=N-h+1,q=h*m,r=h*p,l=n+n*m+p*m;
    Eigen::VectorXi ue,ye;const Matrix U=normalize(inputs,ue),Y=normalize(outputs,ye);
    const Matrix uf=hankel(U,h,J),yf=hankel(Y,h,J);
    Eigen::ColPivHouseholderQR<Matrix> input_qr(uf);input_qr.setThreshold(1e-10);
    Ordinary result;result.input_rank=input_qr.rank();if(result.input_rank!=q)throw std::runtime_error("Ordinary input rank");
    const Matrix Q=input_qr.householderQ()*Matrix::Identity(J,q);
    const Matrix projected=yf-Q*(Q.transpose()*yf);
    Eigen::JacobiSVD<Matrix> projection(projected,Eigen::ComputeThinV);projection.setThreshold(1e-10);
    result.projected_rank=projection.rank();if(result.projected_rank!=n)throw std::runtime_error("Ordinary projection rank");
    const Matrix O=projection.matrixV().leftCols(n),top=O.topRows(r-p),bottom=O.bottomRows(r-p);
    Eigen::JacobiSVD<Matrix> shift(top,Eigen::ComputeThinU|Eigen::ComputeThinV);shift.setThreshold(1e-10);
    result.shift_rank=shift.rank();if(result.shift_rank!=n)throw std::runtime_error("Ordinary shift rank");
    auto& M=result.model;M.A=shift.solve(bottom);M.C=O.topRows(p);M.sample_time=dt;
    Matrix G(p*N,l),F=Matrix::Zero(n,l);F.leftCols(n).setIdentity();Vector y(p*N);
    for(Index k=0;k<N;++k){const Vector u=U.col(k);Matrix H=M.C*F;
        for(Index i=0;i<p;++i)for(Index j=0;j<m;++j)H(i,n+n*m+i*m+j)+=u(j);
        G.middleRows(k*p,p)=H;y.segment(k*p,p)=Y.col(k);
        if(k+1<N){F=(M.A*F).eval();for(Index i=0;i<n;++i)for(Index j=0;j<m;++j)F(i,n+i*m+j)+=u(j);}
    }
    Eigen::VectorXi eu(l);for(Index j=0;j<l;++j){int e=0;std::frexp(G.col(j).cwiseAbs().maxCoeff(),&e);eu(j)=e;
        for(Index i=0;i<G.rows();++i)G(i,j)=std::scalbn(G(i,j),-e);}
    Eigen::JacobiSVD<Matrix> fit(G,Eigen::ComputeThinU|Eigen::ComputeThinV);fit.setThreshold(1e-10);
    result.fit_rank=fit.rank();if(result.fit_rank!=l)throw std::runtime_error("Ordinary parameter rank");
    Vector theta=fit.solve(y);for(Index j=0;j<l;++j)theta(j)=std::scalbn(theta(j),-eu(j));
    result.initial=theta.head(n);M.B.resize(n,m);M.D.resize(p,m);
    for(Index i=0;i<n;++i)for(Index j=0;j<m;++j)M.B(i,j)=std::scalbn(theta(n+i*m+j),-ue(j));
    for(Index i=0;i<p;++i){for(Index j=0;j<n;++j)M.C(i,j)=std::scalbn(M.C(i,j),ye(i));
        for(Index j=0;j<m;++j)M.D(i,j)=std::scalbn(theta(n+n*m+i*m+j),ye(i)-ue(j));}
    return result;
}
Matrix markov(const DiscreteStateSpace& m,int lag){if(lag==0)return m.D;Matrix g=m.B;for(int k=1;k<lag;++k)g=(m.A*g).eval();return m.C*g;}
double rel(const Matrix& a,const Matrix& b){return (a-b).stableNorm()/std::max(1.,b.stableNorm());}
double ms(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();}
double med(std::vector<double> x){std::sort(x.begin(),x.end());return x[x.size()/2];}
}
int main(){
    constexpr Index n=4,m=2,p=2,N=2048,h=6;
    DiscreteStateSpace truth;truth.A.resize(n,n);truth.A<<.5,.125,0.,0.,-.0625,.625,.125,0.,0.,-.125,.5,.0625,.125,0.,-.0625,.625;
    truth.B.resize(n,m);truth.B<<.5,.125,-.25,.25,.125,-.5,.375,.25;
    truth.C.resize(p,n);truth.C<<.5,1.,.25,-.125,-.25,.125,.75,.5;
    truth.D.resize(p,m);truth.D<<.25,-.125,0.,.0625;truth.sample_time=1.;Vector x0(n);x0<<.5,-.25,.125,-.125;
    std::mt19937_64 rng(20261230);Matrix U(m,N),held(m,32);for(Index i=0;i<U.size();++i)U.data()[i]=std::ldexp(double(int(rng()%2049)-1024),-10);
    for(Index i=0;i<held.size();++i)held.data()[i]=std::ldexp(double(int(rng()%2049)-1024),-10);
    const Matrix Y=record(truth,x0,U),held_Y=record(truth,x0,held);
    DeterministicSubspaceOptions o;o.order=n;o.block_rows=h;
    std::vector<double> guarded,ordinary,paired;double max_record=0.,max_held=0.,max_markov=0.,checksum=0.;DeterministicSubspaceResult last;
    auto verify=[&](const DiscreteStateSpace& model,const Vector& initial){
        max_record=std::max(max_record,rel(record(model,initial,U),Y));max_held=std::max(max_held,rel(record(model,initial,held),held_Y));
        for(int lag=0;lag<=8;++lag)max_markov=std::max(max_markov,rel(markov(model,lag),markov(truth,lag)));
        checksum+=markov(model,1).sum();
    };
    for(int rep=-1;rep<5;++rep){double a=0.,b=0.;for(int i=0;i<2;++i){const int route=(i+rep+2)%2;const auto start=Clock::now();
        if(route==0){auto r0=deterministic_subspace_realization(U,Y,1.,o);const auto end=Clock::now();a=ms(start,end);
            if(!r0.complete()||r0.input_rank!=m*h||r0.projected_rank!=n||r0.shift_rank!=n||r0.parameter_rank!=n+n*m+p*m)
                throw std::runtime_error("Verified implicit projection failed or rank differs");
            verify(r0.model,r0.initial_state);last=std::move(r0);
        }else{const auto r0=direct_thin_q(U,Y,n,h,1.);const auto end=Clock::now();b=ms(start,end);verify(r0.model,r0.initial);}}
        if(rep>=0){guarded.push_back(a);ordinary.push_back(b);paired.push_back(b/a);}}
    if(max_record>1e-8||max_held>1e-8||max_markov>1e-8)throw std::runtime_error("Unmatched original model accuracy");
    std::cout<<std::setprecision(9)<<"N "<<N<<" order "<<n<<" h "<<h<<", original errors max training "<<max_record<<" held "<<max_held<<" Markov "<<max_markov<<'\n'
             <<"implicit QR "<<last.qr_factorizations<<" SVD "<<last.svd_factorizations<<" exact replays "<<last.exact_affine_replays<<" rounded affine to zero "<<last.rounded_affine_to_zero<<" tracked entries "<<last.tracked_workspace_entries<<'\n'
             <<"median ms verified implicit "<<med(guarded)<<", conventional thin-Q subtraction "<<med(ordinary)<<", ordinary/verified ratio "<<med(ordinary)/med(guarded)
             <<", paired range "<<*std::min_element(paired.begin(),paired.end())<<".."<<*std::max_element(paired.begin(),paired.end())<<", checksum "<<checksum<<'\n';
}
