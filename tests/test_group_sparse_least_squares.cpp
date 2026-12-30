#include <control_library/group_sparse_least_squares.hpp>
#include <Eigen/QR>

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace control_library;
namespace {
Vector values(std::initializer_list<double> list) {
    Vector x(static_cast<Eigen::Index>(list.size()));Eigen::Index i=0;
    for(double a:list)x(i++)=a;
    return x;
}
void require(bool b,const char* why){if(!b)throw std::runtime_error(why);}
template<class F> void invalid(F fn){
    try{fn();}catch(const std::invalid_argument&){return;}
    throw std::runtime_error("Invalid group regression problem accepted");
}
bool constrained(const GroupSparseLeastSquaresOptions& o,Eigen::Index j) {
    return !o.nonnegative.empty()&&o.nonnegative[static_cast<std::size_t>(j)]!=0;
}
long double objective(const Matrix& A,const Vector& b,const Vector& x,
                      const std::vector<Eigen::Index>& offsets,const Vector& penalty) {
    long double loss=0.;
    for(Eigen::Index i=0;i<A.rows();++i) {
        long double r=-static_cast<long double>(b(i));
        for(Eigen::Index j=0;j<A.cols();++j)r+=static_cast<long double>(A(i,j))*x(j);
        loss+=.5L*r*r;
    }
    for(Eigen::Index g=0;g<penalty.size();++g) {
        long double sum=0.;
        for(auto j=offsets[static_cast<std::size_t>(g)];j<offsets[static_cast<std::size_t>(g+1)];++j)
            sum+=static_cast<long double>(x(j))*x(j);
        loss+=static_cast<long double>(penalty(g))*std::sqrt(sum);
    }
    return loss;
}
void verify(const GroupSparseLeastSquaresResult& r,const Matrix& A,const Vector& b,
            const std::vector<Eigen::Index>& offsets,const Vector& penalty,
            const GroupSparseLeastSquaresOptions& o) {
    if(!r.complete()||r.block_updates>r.block_trials)std::cerr<<"diagnostic status "<<static_cast<int>(r.status)
        <<" sweeps "<<r.sweeps<<" updates "<<r.block_updates<<" trials "<<r.block_trials
        <<" defect "<<r.stationarity_residual<<" ratio "<<r.relative_stationarity<<" message "<<r.message
        <<" x "<<r.solution.transpose()<<" b "<<b.transpose()<<'\n';
    require(r.complete()&&r.solution.size()==A.cols()&&r.solution.allFinite()&&
        r.sweeps<=o.maximum_sweeps&&r.block_updates<=r.block_trials,
        "Certified group fit and budgets");
    const auto& x=r.solution;
    for(Eigen::Index j=0;j<x.size();++j)if(constrained(o,j))
        require(x(j)>=0.,"Original nonnegative coordinate");
    std::vector<long double> res(static_cast<std::size_t>(A.rows())),forward(res.size());
    std::vector<long double> gradient(static_cast<std::size_t>(A.cols())),scale(gradient.size()),data_gradient(gradient.size());
    for(Eigen::Index i=0;i<A.rows();++i) {
        long double ri=-static_cast<long double>(b(i)),si=std::abs(static_cast<long double>(b(i)));
        for(Eigen::Index j=0;j<A.cols();++j) {
            const long double t=static_cast<long double>(A(i,j))*x(j);ri+=t;si+=std::abs(t);
        }
        res[static_cast<std::size_t>(i)]=ri;forward[static_cast<std::size_t>(i)]=si;
        require(std::abs(static_cast<long double>(r.residual(i))-ri)<=2e-14L*std::max(1.L,si),
            "Independent original residual");
    }
    for(Eigen::Index j=0;j<A.cols();++j)for(Eigen::Index i=0;i<A.rows();++i) {
        gradient[static_cast<std::size_t>(j)]+=static_cast<long double>(A(i,j))*res[static_cast<std::size_t>(i)];
        scale[static_cast<std::size_t>(j)]+=std::abs(static_cast<long double>(A(i,j)))*forward[static_cast<std::size_t>(i)];
        data_gradient[static_cast<std::size_t>(j)]+=static_cast<long double>(A(i,j))*b(i);
    }
    std::size_t nonzero=0;
    for(Eigen::Index g=0;g<penalty.size();++g) {
        const auto first=offsets[static_cast<std::size_t>(g)],last=offsets[static_cast<std::size_t>(g+1)];
        long double nx=0.,ss=0.,db=0.,frob=0.,largest=0.;
        bool disjoint=true;
        for(Eigen::Index i=0;i<A.rows();++i) {
            int occupied=0;for(Eigen::Index j=first;j<last;++j)occupied+=A(i,j)!=0.;
            if(occupied>1)disjoint=false;
        }
        for(Eigen::Index j=first;j<last;++j) {
            nx+=static_cast<long double>(x(j))*x(j);
            ss+=scale[static_cast<std::size_t>(j)]*scale[static_cast<std::size_t>(j)];
            db+=data_gradient[static_cast<std::size_t>(j)]*data_gradient[static_cast<std::size_t>(j)];
            long double column=0.;
            for(Eigen::Index i=0;i<A.rows();++i)column+=static_cast<long double>(A(i,j))*A(i,j);
            frob+=column;largest=std::max(largest,column);
        }
        bool orthogonal=disjoint;
        if(!orthogonal&&last-first<=16) {
            orthogonal=true;
            for(Eigen::Index j=first;j<last&&orthogonal;++j)
                for(Eigen::Index k=j+1;k<last;++k) {
                    long double dot=0.;
                    for(Eigen::Index i=0;i<A.rows();++i)dot+=static_cast<long double>(A(i,j))*A(i,k);
                    if(dot!=0.){orthogonal=false;break;}
                }
        }
        nx=std::sqrt(nx);ss=std::sqrt(ss);db=std::sqrt(db);if(nx>0.)++nonzero;
        const long double local_scale=penalty(g)+db+(orthogonal?largest:frob)*nx;
        long double rr=0.;
        for(Eigen::Index j=first;j<last;++j) {
            long double z=gradient[static_cast<std::size_t>(j)];
            if(nx!=0.)z+=static_cast<long double>(penalty(g))*x(j)/nx;
            if(constrained(o,j)&&(nx==0.||x(j)==0.))z=std::min(0.L,z);
            rr+=z*z;
        }
        rr=std::sqrt(rr);
        if(nx==0.)rr=std::max(0.L,rr-penalty(g));
        const long double tol=o.stationarity_absolute_tolerance+
            static_cast<long double>(o.stationarity_relative_tolerance)*local_scale;
        require(rr<=tol+2e-14L*(ss+penalty(g)),
            "Independent original-data group/cone KKT");
    }
    require(nonzero==r.nonzero_groups,"Exact nonzero group count");
    const long double ref=objective(A,b,x,offsets,penalty);
    require(std::abs(static_cast<long double>(r.objective)-ref)<=2e-14L*std::max(1.L,ref),
        "Independent group objective");
}
Vector orthogonal_solution(const Vector& z,const std::vector<Eigen::Index>& offsets,
                           const Vector& penalty,const GroupSparseLeastSquaresOptions& o,
                           const Vector& curvature) {
    Vector x=z;
    for(Eigen::Index j=0;j<x.size();++j)if(constrained(o,j))x(j)=std::max(0.,x(j));
    for(Eigen::Index g=0;g<penalty.size();++g) {
        const auto first=offsets[static_cast<std::size_t>(g)],n=offsets[static_cast<std::size_t>(g+1)]-first;
        const double rho=x.segment(first,n).stableNorm(),t=penalty(g)/curvature(g);
        if(rho<=t)x.segment(first,n).setZero();
        else x.segment(first,n)*=1.-t/rho;
    }
    return x;
}
void analytical() {
    Matrix A=Matrix::Identity(9,9);
    Vector b=values({3.,4.,-3.,4.,3.,4.,-100.,1.,-.5});
    std::vector<Eigen::Index> offsets{0,2,4,6,8,9};
    Vector penalty=values({2.,1.,5.,1.,0.});
    GroupSparseLeastSquaresOptions o;
    o.nonnegative={0,0,1,1,0,0,1,1,0};
    const Vector expected=values({1.8,2.4,0.,3.,0.,0.,0.,0.,-.5});
    auto r=solve_group_sparse_least_squares(A,b,offsets,penalty,o);
    verify(r,A,b,offsets,penalty,o);
    require((r.solution-expected).cwiseAbs().maxCoeff()<1e-12&&r.nonzero_groups==3,
        "Orthogonal radial group shrinkage, zero cone threshold and unpenalized group");
    o.force_exact_gradients=true;
    r=solve_group_sparse_least_squares(A,b,offsets,penalty,o);verify(r,A,b,offsets,penalty,o);
    require((r.solution-expected).cwiseAbs().maxCoeff()<1e-12&&r.exact_block_gradients>0,
        "Exact original gradient route");
    o.force_exact_gradients=false;o.use_group_curvature=false;
    r=solve_group_sparse_least_squares(A,b,offsets,penalty,o);verify(r,A,b,offsets,penalty,o);
    require((r.solution-expected).cwiseAbs().maxCoeff()<2e-8,
        "Global-safe curvature baseline same optimum");

    A=Matrix::Zero(2,2);b=values({1.,2.});offsets={0,1,2};penalty=values({1.,0.});
    o={};o.initial=values({2.,-3.});
    r=solve_group_sparse_least_squares(A,b,offsets,penalty,o);verify(r,A,b,offsets,penalty,o);
    require(r.solution(0)==0.&&r.solution(1)==-3.,
        "Zero-design regularized group vanishes and unpenalized group stays feasible");

    A=Matrix::Ones(1,2);b=values({3.});offsets={0,1,2};penalty=Vector::Ones(2);
    o={};o.nonnegative={1,1};
    r=solve_group_sparse_least_squares(A,b,offsets,penalty,o);verify(r,A,b,offsets,penalty,o);
    require(std::abs(r.solution.sum()-2.)<1e-12,"Nonunique rank-deficient group solution");
}
void extreme() {
    const double huge=std::scalbn(1.,900),small=std::scalbn(1.,-900);
    const auto offsets=std::vector<Eigen::Index>{0,2};
    GroupSparseLeastSquaresOptions o;
    for(double a:{huge,small}) {
        Matrix A=a*Matrix::Identity(2,2);Vector b=Vector::Ones(2),penalty=values({.5*a});
        auto r=solve_group_sparse_least_squares(A,b,offsets,penalty,o);
        const double expected=1.-.5/std::sqrt(2.);
        require(r.complete()&&((a*r.solution)-Vector::Constant(2,expected)).cwiseAbs().maxCoeff()<1e-12,
            "Exponent-separated group curvature/gradient/threshold across ±900 exponents");
    }
    const double a=std::scalbn(1.,-1023);
    Matrix A=a*Matrix::Identity(2,2);Vector b=Vector::Constant(2,1.5),penalty=Vector::Zero(1);
    auto r=solve_group_sparse_least_squares(A,b,offsets,penalty,o);
    require(r.complete()&&(a*r.solution-b).cwiseAbs().maxCoeff()<1e-12&&r.solution.allFinite(),
        "Group norm and inverse curvature outside double range, finite fit");
    A=huge*Matrix::Identity(2,2);b=Vector::Constant(2,huge);penalty=values({huge});
    r=solve_group_sparse_least_squares(A,b,offsets,penalty,o);
    require(r.complete()&&(r.solution-Vector::Ones(2)).cwiseAbs().maxCoeff()<1e-12,
        "Physical gradient and curvature product exceed raw double range");
    // Huge irrelevant positive gradient at constrained zero must not
    // masquerade as the negative cone part even with very strict abs tol.
    A=Matrix::Identity(2,2);b=values({-huge,-1.});penalty=Vector::Zero(1);
    o={};o.stationarity_relative_tolerance=0.;o.stationarity_absolute_tolerance=1e-20;
    o.nonnegative={1,1};
    r=solve_group_sparse_least_squares(A,b,offsets,penalty,o);
    require(r.complete()&&r.sweeps==0&&r.solution.isZero(0.),
        "Exact cone removes nonviolating positive gradient without arbitrary scale");
    o={};o.stationarity_relative_tolerance=0.;o.stationarity_absolute_tolerance=1e-30;
    o.maximum_sweeps=0;
    r=solve_group_sparse_least_squares(A,values({3.,4.}),offsets,values({5.}),o);
    require(r.complete()&&r.sweeps==0&&r.solution.isZero(0.),
        "Exact Pythagorean zero-group threshold at extremely strict tolerance");
    r=solve_group_sparse_least_squares(A,values({3.,4.}),offsets,values({std::nextafter(5.,0.)}),o);
    require(!r.complete(),"One ULP below the exact group dual-norm threshold is not success");
    r=solve_group_sparse_least_squares(A,values({1.,std::scalbn(1.,-30)}),offsets,values({1.}),o);
    require(!r.complete(),"Nonzero squared gradient tail hidden by rounded norm is not exact success");
    Matrix C=Matrix::Identity(3,3);o.nonnegative={1,0,0};
    r=solve_group_sparse_least_squares(C,values({-100.,3.,4.}),{0,3},values({5.}),o);
    require(r.complete()&&r.sweeps==0&&r.solution.isZero(0.),
        "Exact cone-projected 3-4-5 threshold ignores nonviolating constraint gradient");
}
void budgets_invalid() {
    Matrix A=Matrix::Identity(2,2);Vector b=values({1.,2.}),penalty=values({.5});
    std::vector<Eigen::Index> offsets{0,2};
    GroupSparseLeastSquaresOptions o;o.maximum_sweeps=0;
    auto r=solve_group_sparse_least_squares(A,b,offsets,penalty,o);
    require(!r.complete()&&r.status==NumericalStatus::max_iterations&&r.sweeps==0,
        "Zero group sweep budget");
    o.initial=b*(1.-.5/b.norm());
    r=solve_group_sparse_least_squares(A,b,offsets,penalty,o);
    require(r.complete()&&r.sweeps==0,"Certified warm start at zero budget");
    o={};invalid([&]{solve_group_sparse_least_squares(A,b,{0,1},penalty,o);});
    invalid([&]{solve_group_sparse_least_squares(A,b,{0,1,1,2},values({1.,1.,1.}),o);});
    invalid([&]{solve_group_sparse_least_squares(A,b,offsets,values({-1.}),o);});
    invalid([&]{solve_group_sparse_least_squares(A,Vector::Zero(1),offsets,penalty,o);});
    o.nonnegative={0,2};invalid([&]{solve_group_sparse_least_squares(A,b,offsets,penalty,o);});
    o={};o.nonnegative={1,0};o.initial=values({-1.,0.});
    invalid([&]{solve_group_sparse_least_squares(A,b,offsets,penalty,o);});
    o={};o.maximum_block_trials=0;invalid([&]{solve_group_sparse_least_squares(A,b,offsets,penalty,o);});
    o={};o.stationarity_relative_tolerance=0.;o.stationarity_absolute_tolerance=0.;
    invalid([&]{solve_group_sparse_least_squares(A,b,offsets,penalty,o);});
}
Matrix hadamard(Eigen::Index n) {
    Matrix Q(1,1);Q(0,0)=1.;
    while(Q.rows()<n) {
        const auto d=Q.rows();Matrix M(2*d,2*d);M<<Q,Q,Q,-Q;Q=std::move(M);
    }
    return Q/std::sqrt(static_cast<double>(n));
}
void orthogonal_family() {
    std::mt19937 rng(51);double worst=0.;std::size_t count=0;
    constexpr Eigen::Index n=16;
    const Matrix Q=hadamard(n);
    const std::vector<Eigen::Index> offsets{0,2,5,9,13,16};
    for(int k=0;k<128;++k) {
        Vector scales(n),z(n),penalty(5),curvature(5);
        GroupSparseLeastSquaresOptions o;o.nonnegative.resize(n);
        for(Eigen::Index g=0;g<5;++g) {
            const double scale=std::scalbn(1.,static_cast<int>(rng()%9)-4);
            curvature(g)=scale*scale;
            penalty(g)=curvature(g)*static_cast<double>(rng()%9)/4.;
            for(auto j=offsets[static_cast<std::size_t>(g)];j<offsets[static_cast<std::size_t>(g+1)];++j) {
                scales(j)=scale;z(j)=static_cast<double>(static_cast<int>(rng()%25)-12)/4.;
                o.nonnegative[static_cast<std::size_t>(j)]=static_cast<unsigned char>(rng()%2);
            }
        }
        const Matrix A=Q*scales.asDiagonal();const Vector b=A*z;
        const Vector expected=orthogonal_solution(z,offsets,penalty,o,curvature);
        auto r=solve_group_sparse_least_squares(A,b,offsets,penalty,o);verify(r,A,b,offsets,penalty,o);
        const double error=(r.solution-expected).cwiseAbs().maxCoeff();
        if(error>=2e-8)std::cerr<<"orthogonal case "<<k<<" error "<<error<<" ratio "<<r.relative_stationarity
            <<" sweeps "<<r.sweeps<<" scales "<<scales.transpose()<<" expect "<<expected.transpose()
            <<" fit "<<r.solution.transpose()<<'\n';
        require(error<2e-8,"Independent orthogonal group/block shrinkage formula");
        require(r.diagonal_curvature_groups==static_cast<std::size_t>(penalty.size()),
            "Exactly orthogonal dense group curvature recognized");
        worst=std::max(worst,error);count+=r.sweeps;
    }
    std::cout<<"128 orthogonal group references max error "<<worst<<" sweeps "<<count<<'\n';
}
void planted_family() {
    std::mt19937 rng(113);double worst=0.;long double gap=0.;std::size_t sweeps=0;
    constexpr Eigen::Index n=8;
    const Matrix Q=hadamard(n);
    const std::vector<Eigen::Index> offsets{0,3,5,8};
    for(int k=0;k<96;++k) {
        Matrix M=Matrix::Zero(n,n);
        for(Eigen::Index i=0;i<n;++i) {
            M(i,i)=1.2+.1*static_cast<double>(rng()%5);
            for(Eigen::Index j=i+1;j<n;++j)M(i,j)=.04*static_cast<double>(static_cast<int>(rng()%9)-4);
        }
        const Matrix A=Q*M;Vector target(n),gradient(n),penalty(3);
        GroupSparseLeastSquaresOptions o;o.nonnegative.resize(n);
        for(Eigen::Index j=0;j<n;++j)o.nonnegative[static_cast<std::size_t>(j)]=static_cast<unsigned char>(rng()%2);
        for(Eigen::Index g=0;g<3;++g) {
            const auto first=offsets[static_cast<std::size_t>(g)],last=offsets[static_cast<std::size_t>(g+1)];
            penalty(g)=.25*static_cast<double>(rng()%5);
            const bool zero=(k+g)%3==0;
            for(Eigen::Index j=first;j<last;++j) {
                const double value=zero?0.:.25*static_cast<double>(static_cast<int>(rng()%9)-4);
                target(j)=constrained(o,j)?std::max(0.,value):value;
            }
            const double rho=target.segment(first,last-first).norm();
            for(Eigen::Index j=first;j<last;++j) {
                if(rho==0.) {
                    gradient(j)=penalty(g)*.1*static_cast<double>(static_cast<int>(rng()%5)-2);
                    if(constrained(o,j)&&gradient(j)>=0.)gradient(j)+=.25;
                } else {
                    gradient(j)=-penalty(g)*target(j)/rho;
                    if(constrained(o,j)&&target(j)==0.)gradient(j)+=.25;
                }
            }
        }
        const Vector r=Q*M.transpose().triangularView<Eigen::Lower>().solve(gradient);
        const Vector b=A*target-r;
        const auto fit=solve_group_sparse_least_squares(A,b,offsets,penalty,o);
        verify(fit,A,b,offsets,penalty,o);
        const double error=(fit.solution-target).cwiseAbs().maxCoeff();
        const auto difference=std::abs(objective(A,b,fit.solution,offsets,penalty)-objective(A,b,target,offsets,penalty));
        require(error<2e-8&&difference<1e-12L,"Independent coupled planted group/cone KKT optimum");
        worst=std::max(worst,error);gap=std::max(gap,difference);sweeps+=fit.sweeps;
        if(k%12==0) {
            o.force_exact_gradients=true;
            const auto exact=solve_group_sparse_least_squares(A,b,offsets,penalty,o);
            verify(exact,A,b,offsets,penalty,o);
            require((exact.solution-target).cwiseAbs().maxCoeff()<2e-8,
                "Coupled exact-gradient independent optimum");
        }
    }
    std::cout<<"96 coupled planted group KKT references max error "<<worst
        <<" objective gap "<<static_cast<double>(gap)<<" sweeps "<<sweeps<<'\n';
}
void scaled_family() {
    std::mt19937 rng(761);double worst=0.;long double gap=0.;
    const std::vector<Eigen::Index> offsets{0,3,5,8};
    constexpr Eigen::Index n=8;
    const Matrix Q=hadamard(n);
    const int exponents[]={-900,0,900};
    std::size_t total_sweeps=0;
    for(int k=0;k<32;++k) {
        Matrix M=Matrix::Zero(n,n);
        for(Eigen::Index i=0;i<n;++i) {
            M(i,i)=1.2+.1*static_cast<double>(rng()%5);
            for(Eigen::Index j=i+1;j<n;++j)M(i,j)=.03*static_cast<double>(static_cast<int>(rng()%7)-3);
        }
        const Matrix B=Q*M;Vector target(n),gradient(n),penalty(3),physical_penalty(3),scales(n);
        GroupSparseLeastSquaresOptions o;o.nonnegative.resize(n);
        for(Eigen::Index j=0;j<n;++j)o.nonnegative[static_cast<std::size_t>(j)]=static_cast<unsigned char>(rng()%2);
        for(Eigen::Index g=0;g<3;++g) {
            const auto first=offsets[static_cast<std::size_t>(g)],last=offsets[static_cast<std::size_t>(g+1)];
            penalty(g)=.25*static_cast<double>(rng()%5);
            const double scale=std::scalbn(1.,exponents[(g+k)%3]);
            physical_penalty(g)=penalty(g)*scale;
            const bool zero=(g+k)%4==0;
            for(Eigen::Index j=first;j<last;++j) {
                scales(j)=scale;
                const double value=zero?0.:.25*static_cast<double>(static_cast<int>(rng()%9)-4);
                target(j)=constrained(o,j)?std::max(0.,value):value;
            }
            const double rho=target.segment(first,last-first).norm();
            for(Eigen::Index j=first;j<last;++j) {
                if(rho==0.) {
                    gradient(j)=penalty(g)*.1*static_cast<double>(static_cast<int>(rng()%5)-2);
                    if(constrained(o,j)&&gradient(j)>=0.)gradient(j)+=.125;
                } else {
                    gradient(j)=-penalty(g)*target(j)/rho;
                    if(constrained(o,j)&&target(j)==0.)gradient(j)+=.125;
                }
            }
        }
        const Vector residual=Q*M.transpose().triangularView<Eigen::Lower>().solve(gradient);
        const Vector b=B*target-residual;
        const Matrix A=B*scales.asDiagonal();
        const auto fit=solve_group_sparse_least_squares(A,b,offsets,physical_penalty,o);
        require(fit.complete()&&fit.exact_block_gradients>0,"Disparate physical group-unit certificate");
        auto normalized=fit;normalized.solution=fit.solution.cwiseProduct(scales);
        verify(normalized,B,b,offsets,penalty,o);
        const double error=(normalized.solution-target).cwiseAbs().maxCoeff();
        const auto difference=std::abs(objective(B,b,normalized.solution,offsets,penalty)-objective(B,b,target,offsets,penalty));
        require(error<2e-8&&difference<1e-12L,"Independent scale-invariant coupled group optimum");
        worst=std::max(worst,error);gap=std::max(gap,difference);total_sweeps+=fit.sweeps;
    }
    std::cout<<"32 coupled group-unit references (1800 exponents) max normalized error "<<worst
        <<" objective gap "<<static_cast<double>(gap)<<" sweeps "<<total_sweeps<<'\n';
}
void finite_coefficient_norm_boundaries() {
    // A zero design and zero sweep budget expose the represented warm
    // coefficient norm through the original physical penalty diagnostic.
    // No coefficient update can conceal an exponent or rounding error.
    const Matrix A=Matrix::Zero(2,2);const Vector b=Vector::Zero(2);
    GroupSparseLeastSquaresOptions o;o.maximum_sweeps=0;o.initial.resize(2);Vector penalty(1);
    const double tiny=std::numeric_limits<double>::denorm_min();
    o.initial<<3.*tiny,-4.*tiny;penalty<<1.;
    auto r=solve_group_sparse_least_squares(A,b,{0,2},penalty,o);
    require(r.sweeps==0&&r.block_trials==0&&r.solution==o.initial&&r.group_penalty==5.*tiny&&r.objective==5.*tiny,
        "Represented subnormal 3-4-5 coefficient norm");
    const double H=0x1p1000;o.initial<<-3.*H,4.*H;penalty<<0x1p-1000;
    r=solve_group_sparse_least_squares(A,b,{0,2},penalty,o);
    require(r.sweeps==0&&r.solution==o.initial&&r.group_penalty==5.&&r.objective==5.,"Scaled huge 3-4-5 coefficient norm");
    const double M=std::numeric_limits<double>::max();o.initial<<M,-tiny;penalty<<0x1p-1000;
    r=solve_group_sparse_least_squares(A,b,{0,2},penalty,o);
    require(r.sweeps==0&&r.solution==o.initial&&r.group_penalty==std::scalbn(M,-1000),"Mixed extreme represented group norm");
    o.initial<<M,-M;penalty<<0x1p-1023;
    r=solve_group_sparse_least_squares(A,b,{0,2},penalty,o);
    const double expected=std::sqrt(2.)*std::scalbn(M,-1023);
    require(r.sweeps==0&&r.solution==o.initial&&std::abs(r.group_penalty-expected)<=4.*std::numeric_limits<double>::epsilon()*expected,
        "Unmaterialized overflow group norm has finite scaled penalty");
    o.initial<<-0.,0.;penalty<<0.;r=solve_group_sparse_least_squares(A,b,{0,2},penalty,o);
    require(r.complete()&&r.sweeps==0&&r.group_penalty==0.&&r.objective==0.&&std::signbit(r.solution(0))&&!std::signbit(r.solution(1)),
        "All-zero signed warm coefficient components and zero group penalty");
}


void exact_nonzero_axis_certificate(){
    struct Restore{int mode{std::fegetround()};~Restore(){std::fesetround(mode);}} restore;
    const double inf=std::numeric_limits<double>::infinity(),tiny=std::numeric_limits<double>::denorm_min();
    const double M=std::numeric_limits<double>::max();std::size_t cases=0;
    const auto run=[&](const Matrix& A,const Vector& b,const Vector& x,const Vector& lambda,
                       const std::vector<Eigen::Index>& offsets,const std::vector<unsigned char>& cone,
                       bool exact,bool local,std::size_t budget,double atol,double rtol,bool success){
        GroupSparseLeastSquaresOptions o;o.initial=x;o.nonnegative=cone;o.force_exact_gradients=exact;o.use_group_curvature=local;
        o.maximum_sweeps=budget;o.stationarity_absolute_tolerance=atol;o.stationarity_relative_tolerance=rtol;
        const int mode=std::fegetround();const auto fit=solve_group_sparse_least_squares(A,b,offsets,lambda,o);
        require(std::fegetround()==mode,"Exact axis certificate preserves rounding mode");
        require(fit.complete()==success&&fit.status==(success?NumericalStatus::success:NumericalStatus::max_iterations),
            "Exact original axis-support group projected zero-stationarity certificate");
        require(fit.solution==x&&fit.sweeps==0&&fit.block_trials==0&&fit.block_updates==0&&fit.backtracks==0&&
            fit.exact_retries==0&&fit.exact_sweeps==0&&fit.residual_refreshes==0&&fit.block_gradients==0&&fit.exact_block_gradients==0,
            "Exact stationary warm start or zero-budget negative control preserves point and work");
        for(Eigen::Index j=0;j<x.size();++j)if(x(j)==0.)require(std::signbit(fit.solution(j))==std::signbit(x(j)),"Signed zero warm coefficient retained");
        std::size_t nonzero=0;
        for(std::size_t k=1;k<offsets.size();++k)nonzero+=(x.segment(offsets[k-1],offsets[k]-offsets[k-1]).array()!=0.).any();
        require(fit.nonzero_groups==nonzero&&fit.residual.size()==A.rows(),"Original group/support and residual diagnostics");
        if(success)require(fit.stationarity_residual==0.&&fit.relative_stationarity==0.,"Exact zero group defect and relative diagnostic");
        ++cases;
    };
    for(int mode:{FE_TONEAREST,FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}) {
        if(std::fesetround(mode)!=0)continue;
        for(int e:{-400,0,400})for(int sign:{-1,1})for(bool exact:{false,true})for(bool local:{false,true})for(std::size_t budget:{0U,1U}) {
            const double a=std::scalbn(1.,e),lambda=std::scalbn(1.,2*e),tol=std::scalbn(1.,2*e-60);
            // Exactly g=-lambda*sign(x), independent of the selected metric.
            run(Matrix::Constant(1,1,a),Vector::Constant(1,sign*2*a),Vector::Constant(1,sign),Vector::Constant(1,lambda),
                {0,1},{},exact,local,budget,tol,0.,true);
        }
        for(int sign:{-1,1})for(bool exact:{false,true})for(bool permute:{false,true})for(bool cone:{false,true}) {
            Matrix A=Matrix::Identity(2,2);Vector b(2),x(2);b<<2*sign,-3.;x<<sign,0.;
            std::vector<unsigned char> mask{0,static_cast<unsigned char>(cone)};
            if(permute){b.reverseInPlace();x.reverseInPlace();std::swap(mask[0],mask[1]);}
            run(A,b,x,Vector::Ones(1),{0,2},mask,exact,true,0,0x1p-60,0.,cone);
        }
        for(int e:{-400,0,400})for(int sign:{-1,1})for(bool exact:{false,true})for(bool local:{false,true}) {
            const double a=std::scalbn(1.,e),l=std::scalbn(1.,2*e),tol=std::scalbn(1.,2*e-60);
            Matrix A(2,2);A<<a,a,0.,a;Vector b(2),x(2),lambda(2);b<<sign*4*a,sign*3*a;x<<sign,2*sign;lambda<<l,2*l;
            // Coupled original gradient=(-lambda_0,-lambda_1)*sign.
            run(A,b,x,lambda,{0,1,2},{},exact,local,0,tol,0.,true);
        }
        for(int sign:{-1,1})for(bool exact:{false,true}) {
            Matrix A=Matrix::Ones(2,1);Vector b(2);const Vector x=Vector::Constant(1,sign);
            for(double adjacent:{std::nextafter(1.,0.),std::nextafter(1.,inf)}) {
                b<<sign*3.,sign*adjacent;
                run(A,b,x,Vector::Constant(1,2.),{0,1},{},exact,true,0,0x1p-60,0.,false);
            }
            // Exact hidden product tail 2^-200, 1024 times the tolerance.
            A<<1.,0x1p-100;b<<sign*2.,sign*0x1p-99;
            run(A,b,x,Vector::Ones(1),{0,1},{},exact,true,0,0x1p-210,0.,false);
            // Existing unresolved general multi-support group is not relaxed;
            // a tiny nonzero second coefficient is still a second support.
            A=Matrix::Identity(2,2);Vector multi(2);b<<sign*6.,sign*8.;multi<<sign*3.,sign*4.;
            run(A,b,multi,Vector::Constant(1,5.),{0,2},{},exact,true,0,0x1p-60,0.,false);
            b<<sign*2.,0.;multi<<sign,sign*0x1p-100;
            run(A,b,multi,Vector::Ones(1),{0,2},{},exact,true,0,0x1p-110,0.,false);
            const Matrix scalar=Matrix::Ones(1,1);const Vector target=Vector::Constant(1,sign*2.);
            run(scalar,target,x,Vector::Ones(1),{0,1},{},exact,true,0,0.,1e-10,true);
            run(scalar,target,x,Vector::Ones(1),{0,1},{},exact,true,0,0.,0x1p-60,true);
            // Exact stationary axis at disparate finite scales, including
            // min-subnormal x and a subnormal penalty, and lambda near DBL_MAX.
            run(Matrix::Constant(1,1,0x1p-900),Vector::Constant(1,sign*2.),Vector::Constant(1,sign*0x1p900),
                Vector::Constant(1,0x1p-900),{0,1},{},exact,true,0,0x1p-960,0.,true);
            run(Matrix::Constant(1,1,0x1p900),Vector::Constant(1,sign*0x1p-173),Vector::Constant(1,sign*tiny),
                Vector::Constant(1,0x1p726),{0,1},{},exact,true,0,0x1p666,0.,true);
            run(Matrix::Constant(1,1,0x1p-500),Vector::Constant(1,sign*0x1p-522),Vector::Constant(1,sign*0x1p-23),
                Vector::Constant(1,0x1p-1023),{0,1},{},exact,true,0,tiny,0.,true);
            run(Matrix::Ones(1,1),Vector::Constant(1,sign*M),Vector::Constant(1,sign*0x1p971),
                Vector::Constant(1,std::nextafter(M,0.)),{0,1},{},exact,true,0,0x1p963,0.,true);
            // One exact group cannot mask another group's real violation.
            run(Matrix::Identity(2,2),values({sign*2.,sign*3.}),values({double(sign),double(sign)}),Vector::Ones(2),
                {0,1,2},{},exact,true,0,0x1p-60,0.,false);
        }
        for(bool exact:{false,true}) {
            Matrix A=Matrix::Identity(2,2);Vector b(2);b<<3.,4.;const Vector x=Vector::Zero(2);
            run(A,b,x,Vector::Constant(1,5.),{0,2},{},exact,true,0,0x1p-60,0.,true);
            run(A,b,x,Vector::Constant(1,std::nextafter(5.,0.)),{0,2},{},exact,true,0,0x1p-60,0.,false);
            b<<1.,0x1p-30;run(A,b,x,Vector::Ones(1),{0,2},{},exact,true,0,0x1p-80,0.,false);
            run(Matrix::Ones(1,1),Vector::Ones(1),Vector::Ones(1),Vector::Zero(1),{0,1},{},exact,true,0,0x1p-60,0.,true);
            for(bool permute:{false,true}) {
                Vector cx=values({1.,-0.}),cb=values({2.,-0x1p900});
                if(permute){cx.reverseInPlace();cb.reverseInPlace();}
                run(A,cb,cx,Vector::Ones(1),{0,2},{1,1},exact,true,0,0x1p-60,0.,true);
            }
            // Active nonnegative coordinate cannot hide the original tail.
            Matrix C=Matrix::Ones(2,1);Vector cb(2);cb<<3.,std::nextafter(1.,inf);
            run(C,cb,Vector::Ones(1),Vector::Constant(1,2.),{0,1},{1},exact,true,0,0x1p-60,0.,false);
        }
    }
    std::cout<<"Exact nonzero singleton-support group KKT cases="<<cases<<'\n';
}

}
int main() {
    analytical();extreme();budgets_invalid();orthogonal_family();planted_family();scaled_family();finite_coefficient_norm_boundaries();exact_nonzero_axis_certificate();
}
