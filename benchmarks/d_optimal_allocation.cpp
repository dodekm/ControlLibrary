#include <control_library/d_optimal_allocation.hpp>
#include <Eigen/Cholesky>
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
struct Direct {Vector w,score;double gain{},gap{};Index moves{},factors{};};
void check(bool v,const char* why){if(!v)throw std::runtime_error(why);}
double median(std::vector<double> x){std::sort(x.begin(),x.end());return x[x.size()/2];}
// Independent ordinary direct information Cholesky reference. Same continuous
// target and gap tolerance; no source/score envelopes, binary mass lattice,
// adjacent guarded trials or extreme-unit guarantees.
Direct information(const Matrix& H,const Vector& w,double budget){
    const Index p=H.cols(),m=H.rows();
    Matrix F=Matrix::Identity(p,p);
    for(Index i=0;i<m;++i)F.noalias()+=budget*w(i)*H.row(i).transpose()*H.row(i);
    Eigen::LLT<Matrix> chol(F);check(chol.info()==Eigen::Success,"Direct information factor");
    const Matrix L=chol.matrixL();
    Direct r;r.w=w;r.gain=2.*L.diagonal().array().log().sum();r.score.resize(m);
    for(Index i=0;i<m;++i)r.score(i)=budget*H.row(i).dot(chol.solve(H.row(i).transpose()));
    r.gap=r.score.maxCoeff()-w.dot(r.score);
    return r;
}
Direct ordinary(const Matrix& H,double budget,double tol){
    const Index p=H.cols(),m=H.rows();
    Vector w=Vector::Constant(m,1./static_cast<double>(m));
    for(Index k=0;k<=2000;++k){
        Matrix F=Matrix::Identity(p,p);
        for(Index i=0;i<m;++i)F.noalias()+=budget*w(i)*H.row(i).transpose()*H.row(i);
        Eigen::LLT<Matrix> chol(F);check(chol.info()==Eigen::Success,"Direct ordinary factor");
        Vector score(m);
        const Matrix Y=chol.solve(H.transpose());
        for(Index i=0;i<m;++i)score(i)=budget*H.row(i).dot(Y.col(i));
        const double gap=score.maxCoeff()-w.dot(score);
        if(gap<=tol){const Matrix L=chol.matrixL();return {w,score,2.*L.diagonal().array().log().sum(),gap,k,k+1};}
        Index i=-1,j=0;
        for(Index c=0;c<m;++c){if(score(c)>score(j))j=c;if(w(c)>0.&&(i<0||score(c)<score(i)))i=c;}
        check(i>=0&&i!=j&&score(j)>score(i),"Direct ordinary exchange direction");
        const double c=budget*H.row(j).dot(Y.col(i));
        const double curvature=score(j)*score(i)-c*c;
        // Ordinary non-equivalent comparator in this well-scaled fixture,
        // not an acceptable production near-collinear curvature guard.
        const double step=curvature>0.?std::min(w(i),(score(j)-score(i))/(2.*curvature)):w(i);
        check(step>0.&&std::isfinite(step),"Direct ordinary step");
        w(i)-=step;w(j)+=step;
    }
    throw std::runtime_error("Direct ordinary budget");
}
void run(const Matrix& H,const char* name){
    DOptimalAllocationOptions o;o.total_budget=3.;o.absolute_log_gap_tolerance=1e-7;
    o.maximum_exchange_steps=2000;o.maximum_factorizations=6000;o.maximum_verification_passes=6000;
    std::vector<double> new_time,old_time;DOptimalAllocationResult candidate;Direct reference;
    for(int rep=-1;rep<5;++rep){
        double tnew=0.,told=0.;
        for(int route=0;route<2;++route){
            const auto start=Clock::now();
            if((rep+route+2)%2==0){
                candidate=optimize_d_optimal_allocation(H,o);
                tnew=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            }else{
                reference=ordinary(H,o.total_budget,o.absolute_log_gap_tolerance);
                told=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            }
        }
        check(candidate.complete(),"Guarded allocation benchmark gap unresolved");
        double sum=0.;for(Index i=0;i<candidate.weights.size();++i)sum+=candidate.weights(i);
        check(sum==1.&&(candidate.weights.array()>=0.).all(),"Exact feasible benchmark simplex");
        const auto actual=information(H,candidate.weights,o.total_budget);
        check(actual.gap<=o.absolute_log_gap_tolerance+1e-10&&
              std::abs(actual.gain-reference.gain)<=2.*o.absolute_log_gap_tolerance&&
              std::abs(actual.gain-candidate.log_information_gain)<1e-9,"Matched independent objective/gap");
        if(rep>=0){new_time.push_back(tnew);old_time.push_back(told);}
    }
    std::cout<<name<<" m "<<H.rows()<<" p "<<H.cols()
             <<" gain "<<candidate.log_information_gain<<" independent "<<reference.gain
             <<" upper gap estimate "<<candidate.numerical_gap_upper_estimate<<" ordinary gap "<<reference.gap
             <<" guarded moves/factors/scores "<<candidate.accepted_exchanges<<'/'<<candidate.factorizations<<'/'<<candidate.score_evaluations
             <<" ordinary moves/factors "<<reference.moves<<'/'<<reference.factors
             <<" median ms guarded "<<median(new_time)<<" ordinary "<<median(old_time)
             <<" ordinary/guarded "<<median(old_time)/median(new_time)<<'\n';
}
}
int main(){
    std::cout<<std::setprecision(9);
    Matrix diagonal=Matrix::Zero(24,4);
    for(Index i=0;i<24;++i)diagonal(i,i%4)=1.+static_cast<double>(i/4);
    run(diagonal,"disjoint repeated candidate types");
    Matrix dense(48,4);std::mt19937_64 gen(20261230);
    for(Index i=0;i<dense.size();++i)dense.data()[i]=std::ldexp(static_cast<double>(static_cast<int>(gen()%257)-128),-6);
    run(dense,"dense generic candidate record");
}
