#include <control_library/group_sparse_least_squares.hpp>
#include <Eigen/QR>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace control_library;
long double objective(const Matrix& A,const Vector& b,const Vector& x,
                      const std::vector<Eigen::Index>& offsets,const Vector& q) {
    long double loss=0.;
    for(Eigen::Index i=0;i<A.rows();++i) {
        long double r=-static_cast<long double>(b(i));
        for(Eigen::Index j=0;j<A.cols();++j)r+=static_cast<long double>(A(i,j))*x(j);
        loss+=.5L*r*r;
    }
    for(Eigen::Index g=0;g<q.size();++g) {
        long double sum=0.;
        for(auto j=offsets[static_cast<std::size_t>(g)];j<offsets[static_cast<std::size_t>(g+1)];++j)
            sum+=static_cast<long double>(x(j))*x(j);
        loss+=static_cast<long double>(q(g))*std::sqrt(sum);
    }
    return loss;
}

int main() {
    constexpr Eigen::Index groups=8,size=4,n=groups*size;
    Matrix A=Matrix::Zero(n,n);
    Vector target(n),gradient(n),penalty(groups);
    std::vector<Eigen::Index> offsets{0};
    GroupSparseLeastSquaresOptions options;
    options.nonnegative.resize(n);
    options.maximum_sweeps=20000;
    options.stationarity_relative_tolerance=1e-9;
    for(Eigen::Index g=0;g<groups;++g) {
        const auto first=g*size;
        offsets.push_back(first+size);
        const double scale=.8+.1*g;
        for(Eigen::Index i=0;i<size;++i) {
            A(first+i,first+i)=scale*(1.+.1*i);
            for(Eigen::Index j=i+1;j<size;++j)
                A(first+i,first+j)=scale*.06*(1.+static_cast<double>((i+j)%3));
            options.nonnegative[static_cast<std::size_t>(first+i)]=static_cast<unsigned char>(i%2==0);
        }
        penalty(g)=g%3==2?0.:.25+.05*g;
        if(g%3==0)target.segment(first,size).setZero();
        else target.segment(first,size)<<.5,-.75,0.,1.;
        const double rho=target.segment(first,size).norm();
        for(Eigen::Index k=0;k<size;++k) {
            const auto j=first+k;
            if(rho==0.) {
                gradient(j)=.1*penalty(g)*static_cast<double>(k%2==0?1:-1);
                if(options.nonnegative[static_cast<std::size_t>(j)])gradient(j)+=.2;
            } else {
                gradient(j)=-penalty(g)*target(j)/rho;
                if(options.nonnegative[static_cast<std::size_t>(j)]&&target(j)==0.)gradient(j)+=.2;
            }
        }
    }
    const Vector residual=A.transpose().triangularView<Eigen::Lower>().solve(gradient);
    const Vector b=A*target-residual;
    const auto loss=objective(A,b,target,offsets,penalty);
    const auto run=[&](int mode) {
        auto o=options;
        if(mode==1)o.use_group_curvature=false;
        if(mode==2)o.initial=.9*target;
        auto r=solve_group_sparse_least_squares(A,b,offsets,penalty,o);
        if(!r.complete()||(r.solution-target).cwiseAbs().maxCoeff()>1e-7||
            std::abs(objective(A,b,r.solution,offsets,penalty)-loss)>1e-12L*std::max(1.L,loss))
            throw std::runtime_error("Mismatched planted group optimum");
        // Independent local-scale group KKT in ordinary units.
        const Vector g=A.transpose()*(A*r.solution-b);
        for(Eigen::Index j=0;j<n;++j)
            if(o.nonnegative[static_cast<std::size_t>(j)]&&r.solution(j)<0.)
                throw std::runtime_error("Original cone violation");
        for(Eigen::Index k=0;k<groups;++k) {
            const auto first=offsets[static_cast<std::size_t>(k)];
            const auto xg=r.solution.segment(first,size);
            const double rho=xg.norm();
            Vector rr=g.segment(first,size);
            if(rho!=0.)rr+=penalty(k)*xg/rho;
            for(Eigen::Index j=0;j<size;++j)
                if(o.nonnegative[static_cast<std::size_t>(first+j)]&&(rho==0.||xg(j)==0.))
                    rr(j)=std::min(0.,rr(j));
            const double defect=rho==0.?std::max(0.,rr.norm()-penalty(k)):rr.norm();
            const auto B=A.middleCols(first,size);
            const double local=penalty(k)+(B.transpose()*b).norm()+B.squaredNorm()*rho;
            if(defect>o.stationarity_relative_tolerance*local+1e-14)
                throw std::runtime_error("Independent group/cone KKT");
        }
        return r;
    };
    const auto local=run(0),global=run(1),warm=run(2);
    constexpr int batches=7,repeats=3;
    std::vector<double> times[3];
    for(int k=0;k<batches;++k)for(int j=0;j<3;++j) {
        const int mode=k%2==0?j:2-j;
        const auto begin=std::chrono::steady_clock::now();
        for(int p=0;p<repeats;++p)run(mode);
        times[mode].push_back(std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-begin).count()/repeats);
    }
    for(auto& t:times)std::sort(t.begin(),t.end());
    std::cout<<std::setprecision(12);
    const auto print=[&](const char* name,int i,const GroupSparseLeastSquaresResult& r) {
        std::cout<<name<<" ms "<<times[i][batches/2]<<" sweeps "<<r.sweeps<<" trials "<<r.block_trials
            <<" updates "<<r.block_updates<<" gradients "<<r.block_gradients
            <<" refreshes "<<r.residual_refreshes<<" exact gradients "<<r.exact_block_gradients
            <<" backtracks "<<r.backtracks<<" error "<<(r.solution-target).cwiseAbs().maxCoeff()
            <<" KKT ratio "<<r.relative_stationarity<<" objective "<<r.objective
            <<" active groups "<<r.nonzero_groups<<'\n';
    };
    print("Local curvature cold",0,local);print("Global curvature cold",1,global);
    print("Local curvature warm",2,warm);
    std::cout<<"Local/global elapsed "<<times[1][batches/2]/times[0][batches/2]
        <<" warm/cold elapsed "<<times[0][batches/2]/times[2][batches/2]
        <<" local/global max coefficient difference "<<(local.solution-global.solution).cwiseAbs().maxCoeff()
        <<" local/warm difference "<<(local.solution-warm.solution).cwiseAbs().maxCoeff()<<'\n';
}
