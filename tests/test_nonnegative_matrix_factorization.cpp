#include <control_library/nonnegative_matrix_factorization.hpp>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
using namespace control_library;
namespace {
void require(bool v,const char* why){if(!v)throw std::runtime_error(why);}
void near(double a,double b,double tol,const char* why){
    if(!std::isfinite(a)||!std::isfinite(b)||std::abs(a-b)>tol){
        std::cerr<<why<<": "<<a<<" vs "<<b<<" tolerance "<<tol<<'\n';throw std::runtime_error(why);
    }
}
Matrix physical_fit(const NonnegativeMatrixFactorizationResult& r){
    require(r.right_available,"physical right factor");return r.left*r.right;
}
void verify(const Matrix& a,const NonnegativeMatrixFactorizationResult& r,double tol){
    require(r.left.size()!=0&&r.left.allFinite()&&r.scaled_right.allFinite()&&
            (r.left.array()>=0.).all()&&(r.scaled_right.array()>=0.).all(),"finite feasible factors");
    require(r.residual_norm<=r.initial_residual_norm,"monotone reported residual");
    for(Eigen::Index l=0;l<r.left.cols();++l)
        require(r.left.col(l).maxCoeff()==0.||r.left.col(l).maxCoeff()==1.,"normalized left matrix");
    const Matrix x=physical_fit(r),res=a-x;
    near(r.relative_residual,res.norm()/a.norm(),tol,"direct residual");
    double lc=0.,rc=0.;
    // Independent long-double projected gradient and target scale
    // evaluation on original ordinary physical data and returned factors.
    for(Eigen::Index l=0;l<r.left.cols();++l){
        const long double wn=r.left.col(l).norm(),hn=r.right.row(l).norm();
        for(Eigen::Index j=0;j<a.cols();++j){
            const double scale=std::max(a.col(j).maxCoeff(),x.col(j).maxCoeff());
            if(wn==0.||scale==0.)continue;
            long double g=0.;
            for(Eigen::Index i=0;i<a.rows();++i){
                long double residual=a(i,j);
                for(Eigen::Index t=0;t<r.left.cols();++t)
                    residual-=static_cast<long double>(r.left(i,t))*r.right(t,j);
                g+=r.left(i,l)*residual;
            }
            const double v=static_cast<double>(g/(wn*scale));
            rc=std::max(rc,r.right(l,j)>0.?std::abs(v):std::max(0.,v));
        }
        for(Eigen::Index i=0;i<a.rows();++i){
            const double scale=std::max(a.row(i).maxCoeff(),x.row(i).maxCoeff());
            if(hn==0.||scale==0.)continue;
            long double g=0.;
            for(Eigen::Index j=0;j<a.cols();++j){
                long double residual=a(i,j);
                for(Eigen::Index t=0;t<r.left.cols();++t)
                    residual-=static_cast<long double>(r.left(i,t))*r.right(t,j);
                g+=r.right(l,j)*residual;
            }
            const double v=static_cast<double>(g/(hn*scale));
            lc=std::max(lc,r.left(i,l)>0.?std::abs(v):std::max(0.,v));
        }
    }
    near(r.left_stationarity,lc,tol,"independent left gradient");
    near(r.right_stationarity,rc,tol,"independent right gradient");
}
void examples(){
    Matrix w(3,1),h(1,4);w<<.25,1,.5;h<<2.,0.,4.,.75;
    const Matrix a=w*h;
    auto r=fit_nonnegative_matrix_factorization(a,w,Matrix::Ones(1,4));
    require(r.complete()&&r.right_available&&r.accepted_sweeps==1,"rank-one exact update");
    require((physical_fit(r)-a).norm()<1e-14,"rank-one recovery");
    verify(a,r,1e-13);
    // Initial stationarity and explicit zero-sweep/atomic block budgets.
    NonnegativeMatrixFactorizationOptions o;o.maximum_sweeps=0;
    r=fit_nonnegative_matrix_factorization(a,w,h,o);
    require(r.complete()&&r.block_updates==0,"initial stationary");
    r=fit_nonnegative_matrix_factorization(a,w,Matrix::Ones(1,4),o);
    require(r.status==NumericalStatus::max_iterations&&r.block_updates==0,"zero sweep");
    o.maximum_sweeps=10;o.maximum_block_updates=1;
    r=fit_nonnegative_matrix_factorization(a,w,Matrix::Ones(1,4),o);
    require(r.status==NumericalStatus::max_iterations&&r.attempted_sweeps==0,"atomic block cap");
    o.maximum_block_updates=2;r=fit_nonnegative_matrix_factorization(a,w,Matrix::Ones(1,4),o);
    require(r.complete()&&r.block_updates==2,"exact one-sweep cap");
    // All-zero factors are a stationary non-global point. Zero-components
    // diagnostic is mandatory; no arbitrary revival or global claim.
    r=fit_nonnegative_matrix_factorization(a,Matrix::Zero(3,1),Matrix::Zero(1,4));
    require(r.complete()&&r.zero_components==1&&r.relative_residual==1.,"zero stationary point");
    // A one-sided zero factor retains its opposite direction.
    r=fit_nonnegative_matrix_factorization(a,Matrix::Zero(3,1),h);
    require(r.complete()&&r.zero_components==0&&(physical_fit(r)-a).norm()<1e-13,"revive zero left");
    r=fit_nonnegative_matrix_factorization(a,w,Matrix::Zero(1,4));
    require(r.complete()&&r.zero_components==0&&(physical_fit(r)-a).norm()<1e-13,"revive zero right");
    r=fit_nonnegative_matrix_factorization(Matrix::Zero(3,4),w,h);
    require(r.complete()&&r.residual_norm==0.&&r.relative_residual==0.&&r.zero_components==1,"zero data");
    // Separable rank-two example with independently known supports.
    Matrix wl=Matrix::Zero(4,2),hr=Matrix::Zero(2,4);
    wl.col(0)<<1.,.5,0.,0.;wl.col(1)<<0.,0.,1.,.25;
    hr.row(0)<<2.,4.,0.,0.;hr.row(1)<<0.,0.,3.,1.;
    const Matrix b=wl*hr;
    r=fit_nonnegative_matrix_factorization(b,wl,2.*Matrix::Ones(2,4));
    require(r.complete()&&r.zero_components==0&&(physical_fit(r)-b).norm()<1e-13,"separable rank two");
    verify(b,r,1e-13);
}
void ranges(){
    Matrix x(1,1),w(1,1),h(1,1);x<<1.;w<<1.;h<<0x1p700;
    for(bool direct:{false,true}){
        NonnegativeMatrixFactorizationOptions o;o.refresh_each_block=direct;
        auto r=fit_nonnegative_matrix_factorization(x,w,h,o);
        require(r.complete()&&r.exact_block_entries>0,"recover hidden target after huge initialization");
        near(r.right(0,0),1.,0.,"hidden unit update");
    }
    // Same physical answer from a radically changed initialization scale.
    x<<0x1p900;w<<0x1p900;h<<0x1p-900;
    auto r=fit_nonnegative_matrix_factorization(x,w,h);
    require(r.complete()&&r.right_available&&r.left(0,0)==1.&&r.right(0,0)==0x1p900,"large physical units");
    x<<0x1p-900;w<<0x1p-900;h<<0x1p900;
    r=fit_nonnegative_matrix_factorization(x,w,h);
    require(r.complete()&&r.right_available&&r.right(0,0)==0x1p-900,"small physical units");
    // Unit-maximum normalization must not silently erase the weak column.
    Matrix a(1,2),hh(1,2);a<<0x1p900,0x1p-900;hh<<1.,1.;w<<1.;
    r=fit_nonnegative_matrix_factorization(a,w,hh);
    require(!r.complete()&&r.left.size()==0,"lost common data normalization");
    // A tiny independent column and row cannot be hidden behind unrelated
    // unit data under per-target relative stationarity.
    Matrix b(2,2),wl=Matrix::Identity(2,2),hr=Matrix::Zero(2,2);
    b<<1,0,0,1e-200;hr(0,0)=1.;
    r=fit_nonnegative_matrix_factorization(b,wl,hr);
    require(r.complete()&&r.right(1,1)>0.,"weak separate target");
    near(r.right(1,1)/1e-200,1.,1e-14,"weak target recovered");
    b(1,1)=0x1p-1073;
    r=fit_nonnegative_matrix_factorization(b,wl,hr);
    require(r.complete()&&r.right_available&&r.right(1,1)==0x1p-1073,"exact common subnormal target");
    b(1,1)=3.*std::numeric_limits<double>::denorm_min();
    r=fit_nonnegative_matrix_factorization(b,wl,hr);
    require(!r.complete()&&r.left.size()==0,"nonzero rounded common scale rejected");
    // Accepted initial scaled factors can be retained when their common
    // physical right factor is outside the binary64 range.
    x<<std::numeric_limits<double>::max();w<<2.;h<<std::numeric_limits<double>::max();
    NonnegativeMatrixFactorizationOptions cap;cap.maximum_sweeps=0;
    r=fit_nonnegative_matrix_factorization(x,w,h,cap);
    require(r.status==NumericalStatus::max_iterations&&!r.right_available&&r.scaled_right.size()==1,"physical right range");
    // Exact original residual can be nonzero even when GEMM rounds to A.
    // 1 + 2^-60 -> represented 1, but the second component must be removed.
    wl=Matrix::Ones(1,2);hr.resize(2,1);hr<<1.,0x1p-60;a.resize(1,1);a<<1.;
    NonnegativeMatrixFactorizationOptions o;o.stationarity_tolerance=0x1p-65;o.maximum_sweeps=0;
    r=fit_nonnegative_matrix_factorization(a,wl,hr,o);
    require(!r.complete()&&r.exact_residual_entries==1&&r.residual_norm==0x1p-61,"original product residual");
    near(r.right_stationarity,0x1p-60,0.,"original projected gradient");
}
void zero_rounded_fit_stationarity(){
    const double d=std::numeric_limits<double>::denorm_min();
    const Matrix a=(Matrix(2,1)<<1.,0.).finished();
    Matrix w(2,2),h(2,1);h<<.5,.5;
    for(bool direct:{false,true}){
        NonnegativeMatrixFactorizationOptions o;o.maximum_sweeps=0;
        o.maximum_block_updates=0;o.refresh_each_block=direct;
        // Both products 2d * .25 round to zero independently, yet their
        // original sum is exactly d. The active left variables have unit
        // normalized projected defect, not zero defect from a zero scale.
        w<<1.,1.,2.*d,2.*d;
        auto r=fit_nonnegative_matrix_factorization(a,w,h,o);
        require(r.status==NumericalStatus::max_iterations&&!r.complete()&&r.left_stationarity==1.&&
                r.residual_norm==d&&r.relative_residual==2.*d&&r.exact_residual_entries==2&&
                r.full_residual_evaluations==1&&r.block_updates==0&&r.attempted_sweeps==0&&r.accepted_sweeps==0&&
                r.data_exponent==1&&r.right_available&&r.left==w&&r.right==h&&
                r.scaled_right(0,0)==.25&&r.scaled_right(1,0)==.25,"zero-rounded nonzero fit has active KKT scale");
        w.row(1).setZero();r=fit_nonnegative_matrix_factorization(a,w,h,o);
        require(r.complete()&&r.residual_norm==0.&&r.left_stationarity==0.,"structurally zero fitted row");
        w.row(1).setConstant(d);r=fit_nonnegative_matrix_factorization(a,w,h,o);
        require(r.status==NumericalStatus::numerical_failure&&r.left.size()==0,"true residual underflow remains unresolved");
        for(double multiplier:{3.,4.}){
            w.row(1).setConstant(multiplier*d);r=fit_nonnegative_matrix_factorization(a,w,h,o);
            require(r.status==NumericalStatus::max_iterations&&r.left_stationarity==1.&&r.residual_norm==2.*d,
                    "nonzero rounded fitted row keeps existing scale");
        }
        Matrix w1(2,1),h1(1,1);w1<<1.,2.*d;h1<<1.;
        r=fit_nonnegative_matrix_factorization(a,w1,h1,o);
        require(r.status==NumericalStatus::max_iterations&&r.left_stationarity==1.&&r.residual_norm==d,
                "rank-one represented subnormal fitted row");
    }
}
void invalid(){
    const Matrix a=Matrix::Ones(2,3),w=Matrix::Ones(2,1),h=Matrix::Ones(1,3);
    auto check=[&](const Matrix& x,const Matrix& y,const Matrix& z,NonnegativeMatrixFactorizationOptions o={}){
        bool caught=false;try{(void)fit_nonnegative_matrix_factorization(x,y,z,o);}
        catch(const std::invalid_argument&){caught=true;}require(caught,"invalid");
    };
    Matrix b=a;b(0,0)=-1.;check(b,w,h);b=a;b(0,0)=std::numeric_limits<double>::quiet_NaN();check(b,w,h);
    check(a,-w,h);check(a,w,-h);check(a,Matrix::Zero(3,1),h);
    NonnegativeMatrixFactorizationOptions o;o.stationarity_tolerance=0.;check(a,w,h,o);
    o=NonnegativeMatrixFactorizationOptions{};o.maximum_workspace_entries=10;
    bool caught=false;try{(void)fit_nonnegative_matrix_factorization(a,w,h,o);}
    catch(const std::length_error&){caught=true;}require(caught,"workspace");
}
// Independently recalculate other-component products for every block,
// using explicit nonnegative scalar projections rather than cached R.
std::pair<Matrix,Matrix> direct_sweep(const Matrix& a,Matrix w,Matrix h){
    for(Eigen::Index l=0;l<w.cols();++l){
        const double peak=w.col(l).maxCoeff();if(peak==0.)continue;
        w.col(l)/=peak;h.row(l)*=peak;
    }
    for(Eigen::Index l=0;l<w.cols();++l){
        Matrix next=a;
        for(Eigen::Index t=0;t<w.cols();++t)if(t!=l)next-=w.col(t)*h.row(t);
        const double den=w.col(l).squaredNorm();
        if(den!=0.)h.row(l)=(w.col(l).transpose()*next/den).cwiseMax(0.);
    }
    for(Eigen::Index l=0;l<w.cols();++l){
        Matrix next=a;
        for(Eigen::Index t=0;t<w.cols();++t)if(t!=l)next-=w.col(t)*h.row(t);
        const double den=h.row(l).squaredNorm();
        if(den==0.)continue;
        w.col(l)=(next*h.row(l).transpose()/den).cwiseMax(0.);
        const double peak=w.col(l).maxCoeff();
        if(peak!=0.){w.col(l)/=peak;h.row(l)*=peak;}
        else{const double hp=h.row(l).maxCoeff();h.row(l)/=hp;}
    }
    return {w,h};
}
// Fixed original binary64 witnesses, independent of the platform's
// uniform_real_distribution implementation.
void objective_ties(){
    Matrix a(6,9),w(6,1),h(1,9);
    a<<0x1.9eb5397da957ep-3,0x1.881024d0926adp+0,0x1.92b27bf7b3a59p+0,0x1.ab9497d5c9967p+0,0x1.c71897e4e963fp-1,0x1.287f6f6d3a77fp-1,0x1.c5e6738c1b32cp+0,0x1.d160eb6a19bcbp+0,0x1.b44e07c3e8648p-2,
        0x1.d057852d03cd4p-1,0x1.22c21f50d111ep-2,0x1.0d2727cc1b98ap-1,0x1.c10a77f7c2fa1p+0,0x1.b2f67c79bc76bp+0,0x1.b25ee38203786p+0,0x1.b3e5ee2ee12fap-1,0x1.dd3fd4e22ace8p-1,0x1.8d4c2a02e0543p+0,
        0x1.1b8225355db64p+0,0x1.434099d8c11e4p-3,0x1.a430f38bc9b93p-1,0x1.0516285d50afap-2,0x1.8a222b12d9056p-2,0x1.64a1f6df3be9cp+0,0x1.0ae2b304365efp+0,0x1.4e06e51b83e12p+0,0x1.b21faec05fdc8p+0,
        0x1.5b0ced5b8cd53p+0,0x1.530140832cdbp-1,0x1.259c8d0087f4cp-1,0x1.c333805c455ecp+0,0x1.69c11a2c8e5a2p-1,0x1.0ad72ae1a0716p-3,0x1.2b5c6d03abfd1p+0,0x1.98247f410e0f7p+0,0x1.f4d84d06fe36p-3,
        0x1.f7fa8e7964294p-1,0x1.34f7700b7ae21p+0,0x1.95934631d7f48p-2,0x1.0be9b7b358a06p-2,0x1.8d2bb3c5970dbp+0,0x1.5c219840b2454p-3,0x1.433cffce2093bp-1,0x1.39c7486866acap-1,0x1.7f90c641d7c95p+0,
        0x1.f2ce0a17b26bdp-1,0x1.a503e7e2d2bc7p+0,0x1.6f31994187fe1p-1,0x1.cdfcd19426d89p+0,0x1.09b7ca9c7ca39p+0,0x1.2e3848d4c62a6p-1,0x1.f9b7f3264d4c9p+0,0x1.1c2b8362f2c9p+0,0x1.909d856728016p+0;
    w<<0x1.58fad13d04ee5p+0,0x1.adc518281296p-2,0x1.e5417fc0e3837p-1,0x1.5c48dc235b328p-1,0x1.22a130922592ep-2,0x1.d80e155e7a8dp-1;
    h<<0x1.2242885f4ab09p+0,0x1.fa14f5ae8ff85p+0,0x1.6e906ea981688p+0,0x1.b9459a023458cp-1,0x1.3a24284110409p-2,0x1.05db8f4fe7f8ap+0,0x1.1d5b23e0a8a6ep-2,0x1.554f3c9a77513p+0,0x1.4830e7a336a64p-1;
    NonnegativeMatrixFactorizationOptions o;o.stationarity_tolerance=1e-8;o.maximum_sweeps=500;
    const auto r=fit_nonnegative_matrix_factorization(a,w,h,o);
    require(r.complete()&&r.exact_objective_comparisons>0,"fixed near-tie reference");
    verify(a,r,2e-13);
    auto prior_options=o;prior_options.maximum_sweeps=8;
    const auto prior=fit_nonnegative_matrix_factorization(a,w,h,prior_options);
    auto energy=[&](const NonnegativeMatrixFactorizationResult& f){
        long double sum=0.;
        for(Eigen::Index j=0;j<a.cols();++j)for(Eigen::Index i=0;i<a.rows();++i){
            const long double e=static_cast<long double>(a(i,j))-static_cast<long double>(f.left(i,0))*f.right(0,j);
            sum+=e*e;
        }
        return sum;
    };
    const long double difference=energy(r)-energy(prior);
    std::cout<<"fixed near tie, accepted "<<r.accepted_sweeps<<", retries "<<r.exact_sweep_retries
             <<", independent extended-precision squared-energy difference "<<static_cast<double>(difference)<<'\n';
    // Some ABIs use binary64 long double. Only claim the independent
    // extra-precision sign check when it has genuinely higher precision.
    if(std::numeric_limits<long double>::digits>std::numeric_limits<double>::digits)
        require(difference<=0.,"near-tie independent original energy");
    // Tighter-than-practical stationarity can require a guarded retry,
    // yet an unsuccessful retry must retain the previous feasible fit.
    a.resize(2,3);w.resize(2,1);h.resize(1,3);
    a<<0x1.1831b66851e68p+0,0x1.492c3a349adb8p+0,0x1.d9e87306971f4p-1,
        0x1.a37ff10cd31cap-2,0x1.9dba12e659062p+0,0x1.2b942e1177f4dp+0;
    w<<0x1.56dcc8eae0376p-1,0x1.1003c26126f94p-1;
    h<<0x1.9ce4ecf4b7b0dp+0,0x1.d96f660549316p+0,0x1.5e29f6e5b3f12p-2;
    o.stationarity_tolerance=1e-14;o.maximum_sweeps=10;o.maximum_block_updates=20;
    const auto tight=fit_nonnegative_matrix_factorization(a,w,h,o);
    require(tight.attempted_sweeps<=10&&tight.block_updates<=20&&
            tight.accepted_sweeps<=tight.attempted_sweeps&&tight.exact_objective_comparisons>0,"retry bounded work");
    verify(a,tight,2e-13);
    if(tight.complete())require(std::max(tight.left_stationarity,tight.right_stationarity)<=o.stationarity_tolerance,"no relaxed success");
    else require(tight.status==NumericalStatus::tolerance_not_met||tight.status==NumericalStatus::max_iterations,"honest tight stop");
    o.maximum_block_updates=18;
    const auto capped=fit_nonnegative_matrix_factorization(a,w,h,o);
    require(capped.block_updates<=18&&capped.attempted_sweeps<=9,"retry block cap");
    verify(a,capped,2e-13);
    std::cout<<"tight witness, accepted "<<tight.accepted_sweeps<<", attempted "<<tight.attempted_sweeps
             <<", retry "<<tight.exact_sweep_retries<<", state "<<static_cast<int>(tight.status)
             <<", capped blocks "<<capped.block_updates<<'\n';
}
void references(){
    std::mt19937_64 rng(20261230);std::uniform_real_distribution<double> u(.1,2.);
    auto random=[&](Eigen::Index m,Eigen::Index n){
        Matrix a(m,n);for(Eigen::Index j=0;j<n;++j)for(Eigen::Index i=0;i<m;++i)a(i,j)=u(rng);return a;
    };
    double rank_one_error=0.,block_error=0.,route_error=0.,max_cert=0.;
    std::size_t objective_comparisons=0,retries=0;
    for(int t=0;t<80;++t){
        const Eigen::Index m=2+t%8,n=3+t%7;
        const Matrix a=random(m,n),w=random(m,1),h=random(1,n);
        NonnegativeMatrixFactorizationOptions o;o.maximum_sweeps=500;o.stationarity_tolerance=1e-8;
        auto r=fit_nonnegative_matrix_factorization(a,w,h,o);
        if(!r.complete())std::cerr<<"rank-one trial "<<t<<", status "<<static_cast<int>(r.status)<<", sweeps "<<r.accepted_sweeps<<", left "<<r.left_stationarity<<", right "<<r.right_stationarity<<", residual "<<r.residual_norm<<", "<<r.message<<'\n';
        require(r.complete()&&r.right_available,"positive rank-one convergence");
        Eigen::JacobiSVD<Matrix> svd(a,Eigen::ComputeThinU|Eigen::ComputeThinV);
        const Matrix optimum=svd.singularValues()(0)*svd.matrixU().col(0)*svd.matrixV().col(0).transpose();
        rank_one_error=std::max(rank_one_error,(physical_fit(r)-optimum).norm()/a.norm());
        max_cert=std::max({max_cert,r.left_stationarity,r.right_stationarity});
        verify(a,r,2e-13);
        objective_comparisons+=r.exact_objective_comparisons;retries+=r.exact_sweep_retries;

    }
    for(int t=0;t<100;++t){
        const Eigen::Index m=4+t%7,n=5+t%8,k=2+t%3;
        const Matrix a=random(m,n),w=random(m,k),h=random(k,n);
        const auto ref=direct_sweep(a,w,h);
        NonnegativeMatrixFactorizationOptions o;o.maximum_sweeps=1;o.stationarity_tolerance=1e-8;
        const auto f=fit_nonnegative_matrix_factorization(a,w,h,o);
        o.refresh_each_block=true;const auto g=fit_nonnegative_matrix_factorization(a,w,h,o);
        require(f.accepted_sweeps==1&&g.accepted_sweeps==1&&f.block_updates==2*static_cast<std::size_t>(k),"one independent sweep");
        require(f.right_available&&g.right_available,"physical factor output");
        block_error=std::max({block_error,(f.left-ref.first).norm(),(f.right-ref.second).norm()});
        route_error=std::max({route_error,(f.left-g.left).norm(),(f.right-g.right).norm()});
        verify(a,f,2e-12);verify(a,g,2e-12);
    }
    std::cout<<"80 independent positive rank-one SVD references, 100 independent direct leave-component-out sweeps; max rank-one fit "<<rank_one_error
             <<", block factors "<<block_error<<", refresh-route factors "<<route_error<<", KKT "<<max_cert
             <<", exact objective comparisons "<<objective_comparisons<<", retries "<<retries<<'\n';
    require(rank_one_error<2e-8&&block_error<2e-11&&route_error<2e-11&&max_cert<=1e-8,"independent references");
}
} // namespace
int main(){examples();ranges();zero_rounded_fit_stationarity();invalid();objective_ties();references();std::cout<<"NMF passed\n";}
