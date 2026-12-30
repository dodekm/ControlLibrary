#include <control_library/equality_constrained_least_squares.hpp>

#include <Eigen/Core>
#include <Eigen/SVD>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

using namespace control_library;
namespace {
void require(bool ok, const char* message) {
    if (!ok) { std::cerr << message << '\n'; std::exit(1); }
}
void success(const EqualityConstrainedLeastSquaresResult& r, const char* label) {
    if (!r.complete()) {
        std::cerr << label << ": " << r.message << " rank=" << r.constraint_rank << ','
                  << r.reduced_rank << " feasibility=" << r.relative_feasibility
                  << " stationarity=" << r.relative_stationarity << '\n';
        std::exit(1);
    }
}
void near(const Vector& value, const Vector& expected, double tolerance, const char* label) {
    require(value.size()==expected.size(), "Unexpected coefficient dimension");
    if ((value-expected).stableNorm() > tolerance) {
        std::cerr << label << ": " << value.transpose() << " expected " << expected.transpose() << '\n';
        std::exit(1);
    }
}
void no_fit(const EqualityConstrainedLeastSquaresResult& r, NumericalStatus status, const char* msg) {
    require(!r.complete() && r.status == status && r.coefficients.size()==0 && r.residual.size()==0,msg);
}
Matrix hadamard8() {
    Matrix H(8,8);
    // Sylvester Hadamard basis, scaling by 1/sqrt(8).
    for (int i=0;i<8;++i) for (int j=0;j<8;++j) {
        int mask=i&j, parity=0;
        while(mask){parity^=mask&1;mask>>=1;}
        H(i,j)=(parity?-1.:1.)/std::sqrt(8.);
    }
    return H;
}
void analytic_family() {
    const Matrix Q=hadamard8();
    double feasibility=0., stationarity=0., error=0.;
    for(int k=0;k<128;++k) {
        const int r=k%7+1, q=(k/7)%(8-r+1);
        Matrix C(r+1,8), A=Matrix::Zero(2*(r+q),8);
        Vector d(r+1), b(A.rows()), t=Vector::Zero(8);
        for(int j=0;j<r;++j) {
            t(j)=.25*(j+1)-.5;
            const double s=std::scalbn(1., ((k*31+j*43)%601)-300);
            C.row(j)=s*Q.col(j).transpose();d(j)=s*t(j);
        }
        C.row(r)=-4.*C.row(0);d(r)=-4.*d(0); // redundant row
        const double scale=std::scalbn(1.,((k*17)%701)-350);
        for(int j=0;j<r+q;++j) {
            const double weight=scale*(1.+j);
            if(j>=r)t(j)=.5-.125*j;
            A.row(2*j)=weight*Q.col(j).transpose();
            A.row(2*j+1)=weight*Q.col(j).transpose();
            const double center=j<r?t(j)+.375:t(j);
            b(2*j)=weight*(center+.25);
            b(2*j+1)=weight*(center-.25);
        }
        const auto fit=solve_equality_constrained_least_squares(A,b,C,d);
        success(fit,"Analytic orthogonal family");
        near(fit.coefficients,Q*t,2e-11,"Analytic min-norm solution");
        require(fit.constraint_rank==r && fit.reduced_rank==q &&
                fit.numerically_unique==(r+q==8),"Analytic numerical rank");
        const Vector residual=(A/scale)*fit.coefficients-b/scale;
        near(fit.residual/scale,residual,1e-11,"Original residual consistency");
        error=std::max(error,(fit.coefficients-Q*t).stableNorm());
        feasibility=std::max(feasibility,fit.relative_feasibility);
        stationarity=std::max(stationarity,fit.relative_stationarity);
    }
    std::cout << "analytic families=128 max_x_error=" << error << " feasibility=" << feasibility
              << " stationarity=" << stationarity << '\n';
}

void dense_family() {
    std::mt19937_64 random(0xb1a55eULL);
    std::uniform_real_distribution<double> value(-1.,1.);
    double error=0., paired=0., feasibility=0., stationarity=0.;
    for (int k=0;k<64;++k) {
        const Eigen::Index n=4+k%13, p=1+k%(n-1), rows=n+12;
        Matrix A(2*rows,n), C(p+1,n); Vector x(n), b(2*rows), d(p+1);
        for (Eigen::Index j=0;j<n;++j) x(j)=value(random);
        for (Eigen::Index i=0;i<rows;++i) {
            for (Eigen::Index j=0;j<n;++j) A(2*i,j)=value(random);
            A.row(2*i+1)=A.row(2*i);
            const double center=A.row(2*i).dot(x);
            const double noise=.1*value(random);
            b(2*i)=center+noise; b(2*i+1)=center-noise;
        }
        for (Eigen::Index i=0;i<p;++i) {
            const double scale=std::scalbn(1.,static_cast<int>((k*31+i*19)%601)-300);
            for (Eigen::Index j=0;j<n;++j) C(i,j)=scale*value(random);
            d(i)=C.row(i).dot(x);
        }
        C.row(p)=2.*C.row(0);d(p)=2.*d(0);
        const auto fast=solve_equality_constrained_least_squares(A,b,C,d);
        EqualityConstrainedLeastSquaresOptions strict;strict.stationarity_tolerance=1e-14;
        const auto exact=solve_equality_constrained_least_squares(A,b,C,d,strict);
        success(fast,"Dense known minimum with fast admission");
        success(exact,"Dense known minimum with strict projection");
        near(fast.coefficients,x,5e-12,"Dense analytical oracle");
        near(exact.coefficients,x,5e-12,"Dense strict analytical oracle");
        near(fast.coefficients,exact.coefficients,5e-12,"Dense paired answers");
        require(fast.constraint_rank==p&&fast.reduced_rank==n-p&&fast.numerically_unique,
                "Dense unique rank");
        error=std::max(error,(fast.coefficients-x).stableNorm());
        paired=std::max(paired,(fast.coefficients-exact.coefficients).stableNorm());
        feasibility=std::max(feasibility,fast.relative_feasibility);
        stationarity=std::max(stationarity,fast.relative_stationarity);
    }
    std::cout << "dense families=64 max_x_error=" << error << " paired_difference=" << paired
              << " feasibility=" << feasibility << " stationarity_bound=" << stationarity << '\n';
}
// Decide the relative rank from the independently computed represented
// spectrum. These normal-range FMA margins cannot underflow; their sign
// determines the strict comparison without a rounded cutoff product.
Eigen::Index strict_rank(const Vector& s, double tolerance, double floor=0.) {
    Eigen::Index r=0;
    for (Eigen::Index j=0;j<s.size();++j)
        if (s(j)>floor && std::fma(-tolerance,s(0),s(j))>0.) ++r;
    return r;
}
void alias_cases(const Vector& s, double t, double floor, std::size_t& positive_aliases) {
    const double cut=t*s(0);
    for (Eigen::Index j=0;j<s.size();++j)
        if (s(j)>floor && s(j)==cut && std::fma(-t,s(0),s(j))>0.) ++positive_aliases;
}
void strict_rank_boundaries() {
    struct Restore { int prior; ~Restore(){std::fesetround(prior);} } restore{std::fegetround()};
    const int modes[]{FE_TONEAREST,FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO};
    std::size_t positive_aliases=0, cases=0, modes_tested=0;
    const auto thresholds=[](const Vector& s){
        const double t=s(s.size()-1)/s(0);
        return std::array<double,3>{{std::nextafter(t,0.),t,std::nextafter(t,1.)}};
    };
    const auto physical=[&](const EqualityConstrainedLeastSquaresResult& r,const Vector& want,
                            Eigen::Index cr,Eigen::Index rr,bool unique,const char* label){
        success(r,label);near(r.coefficients,want,2e-12,label);
        require(r.constraint_rank==cr&&r.reduced_rank==rr&&r.numerically_unique==unique,"Strict numerical rank");
        require(r.relative_feasibility<=1e-10&&r.relative_stationarity<=1e-10,"Physical feasibility/stationarity unchanged");
    };
    for (int mode:modes) {
        if(std::fesetround(mode)!=0)continue;
        ++modes_tested;
        for (int k=1;k<=32;++k) {
            // Exactly disjoint support, well-conditioned and known original
            // solutions. Vary a dyadic slope and equality row powers so the
            // represented critical ratio need not be the same across platforms.
            const double p=std::scalbn(static_cast<double>(k),-6);
            Matrix C=Matrix::Zero(2,3);C(0,0)=1.;C(0,1)=p;C(1,2)=1.;
            const Matrix normalized_c=C;
            Vector d(2);d<<2.,3.;
            const double e0=std::scalbn(1.,k-16),e1=std::scalbn(1.,16-k);
            C.row(0)*=e0;C.row(1)*=e1;d(0)*=e0;d(1)*=e1;
            const Vector s=Eigen::JacobiSVD<Matrix>(normalized_c,Eigen::ComputeThinU|Eigen::ComputeFullV).singularValues();
            Vector want(3);want<<2./(1.+p*p),2.*p/(1.+p*p),3.;
            for(double t:thresholds(s)){
                if(t>=1.)continue;
                const auto rnk=strict_rank(s,t);alias_cases(s,t,0.,positive_aliases);
                EqualityConstrainedLeastSquaresOptions o;o.constraint_rank_tolerance=t;
                const auto r=solve_equality_constrained_least_squares(Matrix(0,3),Vector(0),C,d,o);++cases;
                require(r.constraint_rank==rnk,"Strict represented equality cutoff");
                if(rnk==2)physical(r,want,2,0,false,"Exact relative equality alias");
                else no_fit(r,NumericalStatus::numerical_failure,"Discarded equality remains unresolved");
            }
            Matrix A=Matrix::Zero(3,2);A(0,0)=1.;A(1,0)=p;A(2,1)=1.;
            Vector b(3);b<<2.,2.*p,3.;
            const Vector so=Eigen::JacobiSVD<Matrix>(A*.5,Eigen::ComputeThinU|Eigen::ComputeThinV).singularValues();
            Vector wo(2);wo<<2.,3.;
            for(double t:thresholds(so)){
                if(t>=1.)continue;
                const auto rnk=strict_rank(so,t);alias_cases(so,t,0.,positive_aliases);
                EqualityConstrainedLeastSquaresOptions o;o.objective_rank_tolerance=t;
                const auto r=solve_equality_constrained_least_squares(A,b,Matrix(0,2),Vector(0),o);++cases;
                require(r.reduced_rank==rnk,"Strict represented unconstrained objective cutoff");
                if(rnk==2)physical(r,wo,0,2,true,"Exact relative objective alias");
                else no_fit(r,NumericalStatus::numerical_failure,"Discarded objective remains unresolved");
            }
            Matrix A3=Matrix::Zero(3,3);A3.leftCols(2)=A;
            C=Matrix::Zero(1,3);C(0,2)=1.;d=Vector::Constant(1,7.);
            const Matrix z=Eigen::JacobiSVD<Matrix>(C,Eigen::ComputeThinU|Eigen::ComputeFullV).matrixV().rightCols(2);
            const Matrix reduced=(A3*z)*.5; // exact coordinate permutation/sign and power-of-two normalization
            const Vector sp=Eigen::JacobiSVD<Matrix>(reduced,Eigen::ComputeThinU|Eigen::ComputeThinV).singularValues();
            want<<2.,3.,7.;const double floor=4.*std::numeric_limits<double>::epsilon()*3.;
            for(double t:thresholds(sp)){
                if(t>=1.)continue;
                const auto rnk=strict_rank(sp,t,floor);alias_cases(sp,t,floor,positive_aliases);
                EqualityConstrainedLeastSquaresOptions o;o.objective_rank_tolerance=t;
                const auto r=solve_equality_constrained_least_squares(A3,b,C,d,o);++cases;
                require(r.constraint_rank==1&&r.reduced_rank==rnk,"Strict represented projected objective cutoff");
                if(rnk==2)physical(r,want,1,2,true,"Exact projected relative alias");
                else no_fit(r,NumericalStatus::numerical_failure,"Discarded projected mode remains unresolved");
            }
            // Entire cluster at the same represented cutoff, not just one mode.
            Matrix C4=Matrix::Zero(3,4);C4(0,0)=1.;C4(0,1)=p;C4(1,2)=1.;C4(2,3)=1.;
            Vector d4(3);d4<<2.,3.,4.;Vector w4(4);w4<<2./(1.+p*p),2.*p/(1.+p*p),3.,4.;
            const Vector s4=Eigen::JacobiSVD<Matrix>(C4,Eigen::ComputeThinU|Eigen::ComputeFullV).singularValues();
            for(double t:thresholds(s4)){
                if(t>=1.)continue;
                const auto rnk=strict_rank(s4,t);alias_cases(s4,t,0.,positive_aliases);
                EqualityConstrainedLeastSquaresOptions o;o.constraint_rank_tolerance=t;
                const auto r=solve_equality_constrained_least_squares(Matrix(0,4),Vector(0),C4,d4,o);++cases;
                require(r.constraint_rank==rnk,"Strict represented repeated cutoff cluster");
                if(rnk==3)physical(r,w4,3,0,false,"Repeated relative cutoff aliases");
                else no_fit(r,NumericalStatus::numerical_failure,"Discarded repeated equality remains unresolved");
            }
        }
        // Exact represented ties, positive and negative neighbors, and zero modes.
        Matrix W=Matrix::Zero(2,5);W.row(0).head(4).setOnes();W(1,4)=1.;Vector v(2);v<<4.,1.;
        Matrix D=Matrix::Zero(2,2);D.diagonal()<<2.,1.;
        for(double t:{std::nextafter(.5,0.),.5,std::nextafter(.5,1.)}) {
            EqualityConstrainedLeastSquaresOptions o;o.constraint_rank_tolerance=t;o.objective_rank_tolerance=t;
            const auto eq=solve_equality_constrained_least_squares(Matrix(0,5),Vector(0),W,v,o);
            const auto obj=solve_equality_constrained_least_squares(D,v,Matrix(0,2),Vector(0),o);cases+=2;
            if(t<.5){physical(eq,Vector::Ones(5),2,0,false,"True equality tie below");Vector w(2);w<<2.,1.;physical(obj,w,0,2,true,"True objective tie below");}
            else {require(eq.constraint_rank==1&&obj.reduced_rank==1,"True threshold equality remains excluded");no_fit(eq,NumericalStatus::numerical_failure,"Exact equality tie refusal");no_fit(obj,NumericalStatus::numerical_failure,"Exact objective tie refusal");}
        }
        Matrix C=Matrix::Zero(1,3);C(0,2)=1.;Vector d=Vector::Constant(1,7.), b(3);b<<2.,.5,0.;
        const double w=8.*std::numeric_limits<double>::epsilon()*3.,floor=w*.5;
        const Matrix z=Eigen::JacobiSVD<Matrix>(C,Eigen::ComputeThinU|Eigen::ComputeFullV).matrixV().rightCols(2);
        for(double weak:{0.,std::nextafter(w,0.),w,std::nextafter(w,1.)}) {
            Matrix A=Matrix::Zero(3,3);A(0,0)=1.;A(1,0)=.25;A(2,1)=weak;
            const Matrix reduced=(A*z)*.5;
            const Vector s=Eigen::JacobiSVD<Matrix>(reduced,Eigen::ComputeThinU|Eigen::ComputeThinV).singularValues();
            const double t0=floor/s(0);
            for(double t:{0.,std::nextafter(t0,0.),t0,std::nextafter(t0,1.)}){
                EqualityConstrainedLeastSquaresOptions o;o.objective_rank_tolerance=t;
                const auto r=solve_equality_constrained_least_squares(A,b,C,d,o);++cases;
                const auto rnk=strict_rank(s,t,floor);Vector want(3);want<<2.,0.,7.;
                physical(r,want,1,rnk,rnk==2,"Independent strict projection floor");
            }
        }
    }
    require(modes_tested>0&&positive_aliases>0,"Run actual positive rounded rank aliases");
    std::cout<<"strict rank boundary cases="<<cases<<" rounding modes="<<modes_tested<<" positive represented aliases="<<positive_aliases<<'\n';
}
}

int main() {
    Matrix A=Matrix::Identity(3,3), C(1,3); C<<1,1,0;
    Vector b(3),d(1);b<<1,4,-2;d<<3;
    auto fit=solve_equality_constrained_least_squares(A,b,C,d);
    success(fit,"Projection onto affine plane");
    Vector expected(3); expected<<0,3,-2;
    near(fit.coefficients,expected,1e-13,"Orthogonal projection");
    require(fit.numerically_unique && fit.constraint_rank==1 && fit.reduced_rank==2,"Unique rank");

    fit=solve_equality_constrained_least_squares(Matrix(0,3),Vector(0),C,d);
    success(fit,"Minimum norm equality only"); expected<<1.5,1.5,0;
    near(fit.coefficients,expected,1e-13,"Equality minimum norm");
    require(!fit.numerically_unique && fit.reduced_rank==0 && fit.residual.size()==0,"Pure constraint rank");
    fit=solve_equality_constrained_least_squares(Matrix(0,3),Vector(0),Matrix(0,3),Vector(0));
    success(fit,"Empty objective/equalities");near(fit.coefficients,Vector::Zero(3),0.,"Empty min norm");

    A.resize(1,3); A<<1,1,0;b.resize(1);b<<2;
    fit=solve_equality_constrained_least_squares(A,b,Matrix(0,3),Vector(0));
    success(fit,"Unconstrained wide rank deficiency");expected<<1,1,0;
    near(fit.coefficients,expected,1e-13,"Wide minimum norm");
    require(fit.reduced_rank==1&&!fit.numerically_unique,"Wide rank");
    fit=solve_equality_constrained_least_squares(A,b,C,d);
    success(fit,"Objective constant on affine plane");expected<<1.5,1.5,0;
    near(fit.coefficients,expected,1e-13,"Constant objective minimum norm");
    require(fit.reduced_rank==0,"Constant objective rank");

    Matrix C2(2,2);Vector d2(2);C2<<2,2,-8,-8;d2<<2,-24;
    no_fit(solve_equality_constrained_least_squares(Matrix(0,2),Vector(0),C2,d2),
           NumericalStatus::infeasible,"Exact proportional contradictory equations");
    C2.setZero();d2<<0,1;
    no_fit(solve_equality_constrained_least_squares(Matrix(0,2),Vector(0),C2,d2),
           NumericalStatus::infeasible,"Zero row contradiction");
    C2.resize(3,2);C2<<1,0,0,1,1,1;d2.resize(3);d2<<0,0,1;
    no_fit(solve_equality_constrained_least_squares(Matrix(0,2),Vector(0),C2,d2),
           NumericalStatus::numerical_failure,"Nonstructural rank incompatibility must not prove infeasibility");
    C2.resize(2,2);C2<<1,0,1,1e-14;d2.resize(2);d2<<0,1;
    no_fit(solve_equality_constrained_least_squares(Matrix(0,2),Vector(0),C2,d2),
           NumericalStatus::numerical_failure,"Weak feasible equality discarded by cutoff");
    EqualityConstrainedLeastSquaresOptions rank_all;rank_all.constraint_rank_tolerance=0.;
    fit=solve_equality_constrained_least_squares(Matrix(0,2),Vector(0),C2,d2,rank_all);
    success(fit,"Weak feasible equality retained");
    require(fit.constraint_rank==2 && std::abs(fit.coefficients(1)/1e14-1.)<1e-12 &&
            std::abs(fit.coefficients(0))<1e-10,"Weak equality known root");

    // An enormous constrained direction cannot erase a genuine tiny free one.
    A=Matrix::Zero(3,2);A(0,0)=0x1p900;A(1,1)=0x1p-900;
    b.resize(3);b<<0x1p900,0x1p-899,0x1p1000;
    C.resize(1,2);C<<1,0;d<<1;
    fit=solve_equality_constrained_least_squares(A,b,C,d);
    success(fit,"Extreme independent objective units");expected.resize(2);expected<<1,2;
    near(fit.coefficients,expected,0.,"Exact weak free direction");
    require(fit.residual(2)==-0x1p1000 && fit.reduced_rank==1,"Huge constant residual");

    // The full-rank constraint fixes x exactly. Each product in the original
    // residual would overflow, but their signed sum has a finite physical value.
    A.resize(1,2);A.setConstant(std::numeric_limits<double>::max()/2.); b.resize(1); b<<1.;
    C=Matrix::Identity(2,2);d.resize(2);d<<3.,-3.;
    fit=solve_equality_constrained_least_squares(A,b,C,d);
    success(fit,"Physical residual overflow cancellation"); near(fit.coefficients,d,0.,"Fixed coefficients");
    require(fit.residual(0)==-1.&&fit.relative_stationarity==0.,"Exact original residual");

    const double minsub=std::numeric_limits<double>::denorm_min();
    C.resize(1,2);C<<minsub,0;d.resize(1);d<<minsub;
    fit=solve_equality_constrained_least_squares(Matrix(0,2),Vector(0),C,d);
    success(fit,"Subnormal equality units");expected<<1,0;
    near(fit.coefficients,expected,0.,"Subnormal equality root");

    A=Matrix::Zero(2,2); A(0,0)=1.;A(1,1)=1e-8;b.resize(2);b<<1.,2e-8;
    EqualityConstrainedLeastSquaresOptions truncated;truncated.objective_rank_tolerance=1e-5;
    no_fit(solve_equality_constrained_least_squares(A,b,Matrix(0,2),Vector(0),truncated),
           NumericalStatus::numerical_failure,"Discarded objective direction cannot falsely pass stationarity");
    fit=solve_equality_constrained_least_squares(A,b,Matrix(0,2),Vector(0));
    success(fit,"Resolved objective direction");expected<<1,2;
    near(fit.coefficients,expected,1e-14,"Resolved objective solution");
    A(0,0)=0x1p1000;A(1,1)=0x1p-1000;b<<0x1p1000,0x1p-999;
    no_fit(solve_equality_constrained_least_squares(A,b,Matrix(0,2),Vector(0)),
           NumericalStatus::numerical_failure,"Out-of-range normalized projected column");

    bool invalid=false;try { solve_equality_constrained_least_squares(A,b,Matrix(0,3),Vector(0)); }
    catch(const std::invalid_argument&) {invalid=true;} require(invalid,"Invalid dimensions");
    invalid=false;try { EqualityConstrainedLeastSquaresOptions o;o.stationarity_tolerance=0.;
        solve_equality_constrained_least_squares(A,b,Matrix(0,2),Vector(0),o); }
    catch(const std::invalid_argument&) {invalid=true;} require(invalid,"Invalid tolerance");
    analytic_family();
    dense_family();
    strict_rank_boundaries();
}
