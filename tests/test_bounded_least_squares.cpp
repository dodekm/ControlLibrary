#include <control_library/bounded_least_squares.hpp>
#include <Eigen/QR>
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace control_library;
namespace {
constexpr double inf=std::numeric_limits<double>::infinity();
Vector values(std::initializer_list<double> list) {
    Vector x(static_cast<Eigen::Index>(list.size()));Eigen::Index i=0;
    for(double a:list)x(i++)=a;
    return x;
}
void require(bool b,const char* why){if(!b)throw std::runtime_error(why);}
template<class F> void invalid(F fn){
    try{fn();}catch(const std::invalid_argument&){return;}
    throw std::runtime_error("Invalid bounded least-squares problem accepted");
}
long double objective(const Matrix& a,const Vector& b,const Vector& x) {
    long double loss=0.;
    for(Eigen::Index i=0;i<a.rows();++i) {
        long double r=-static_cast<long double>(b(i));
        for(Eigen::Index j=0;j<a.cols();++j)r+=static_cast<long double>(a(i,j))*x(j);
        loss+=r*r;
    }
    return loss;
}
void verify(const BoundedLeastSquaresResult& r,const Matrix& a,const Vector& b,
            const Vector& lo,const Vector& hi,const BoundedLeastSquaresOptions& o) {
    require(r.complete()&&r.coefficients.size()==a.cols()&&r.coefficients.allFinite()&&
        (r.coefficients.array()>=lo.array()).all()&&(r.coefficients.array()<=hi.array()).all()&&
        r.passive_solves<=o.maximum_passive_solves&&
        r.free_variables+r.lower_active+r.upper_active+r.fixed_variables==a.cols(),
        "Certified box fit and diagnostics");
    const auto& x=r.coefficients;
    std::vector<long double> res(static_cast<std::size_t>(a.rows())),scale(res.size());
    long double loss=0.;
    for(Eigen::Index i=0;i<a.rows();++i) {
        long double ri=-static_cast<long double>(b(i)),si=std::abs(static_cast<long double>(b(i)));
        for(Eigen::Index j=0;j<a.cols();++j) {
            const long double term=static_cast<long double>(a(i,j))*x(j);
            ri+=term;si+=std::abs(term);
        }
        res[static_cast<std::size_t>(i)]=ri;scale[static_cast<std::size_t>(i)]=si;
        loss+=ri*ri;
        require(std::abs(static_cast<long double>(r.residual(i))-ri)<=
            2e-15L*std::max(1.L,si),"Independent original residual");
    }
    for(Eigen::Index j=0;j<a.cols();++j)if(lo(j)!=hi(j)) {
        long double g=0.,d=0.;
        for(Eigen::Index i=0;i<a.rows();++i) {
            g+=static_cast<long double>(a(i,j))*res[static_cast<std::size_t>(i)];
            d+=std::abs(static_cast<long double>(a(i,j)))*scale[static_cast<std::size_t>(i)];
        }
        const long double v=x(j)==lo(j)?std::max(0.L,-g):
            (x(j)==hi(j)?std::max(0.L,g):std::abs(g));
        require(v<=(o.relative_kkt_tolerance+2e-15L)*d,"Independent original physical box KKT");
    }
    require(std::abs(static_cast<long double>(r.residual_norm)-std::sqrt(loss))<=
        2e-14L*std::max(1.L,std::sqrt(loss)),"Independent original residual norm");
}

// Independent exhaustive face enumeration with unscaled rank-revealing
// CompleteOrthogonalDecomposition, not the library active-set correction.
Vector exhaustive(const Matrix& a,const Vector& b,const Vector& lo,const Vector& hi) {
    const Eigen::Index n=a.cols();std::size_t cases=1;
    for(Eigen::Index j=0;j<n;++j)cases*=3;
    long double best=std::numeric_limits<long double>::infinity();
    Vector out;
    for(std::size_t k=0;k<cases;++k) {
        std::size_t t=k;Vector x=Vector::Zero(n),rhs=b;
        std::vector<Eigen::Index> support;bool valid=true;
        for(Eigen::Index j=0;j<n;++j) {
            const int state=static_cast<int>(t%3);t/=3;
            if(lo(j)==hi(j)&&state!=0){valid=false;break;}
            if(state==1)support.push_back(j);
            else {
                const double bound=state==0?lo(j):hi(j);
                if(!std::isfinite(bound)){valid=false;break;}
                x(j)=bound;rhs.noalias()-=a.col(j)*bound;
            }
        }
        if(!valid)continue;
        if(!support.empty()) {
            Matrix free(a.rows(),static_cast<Eigen::Index>(support.size()));
            for(Eigen::Index j=0;j<free.cols();++j)free.col(j)=a.col(support[static_cast<std::size_t>(j)]);
            Eigen::CompleteOrthogonalDecomposition<Matrix> cod(free);cod.setThreshold(1e-12);
            const Vector f=cod.solve(rhs);
            for(Eigen::Index k2=0;k2<f.size();++k2) {
                const auto j=support[static_cast<std::size_t>(k2)];
                if(f(k2)<lo(j)-1e-12||f(k2)>hi(j)+1e-12){valid=false;break;}
                x(j)=std::clamp(f(k2),lo(j),hi(j));
            }
        }
        if(!valid)continue;
        const auto loss=objective(a,b,x);
        if(loss<best){best=loss;out=x;}
    }
    require(out.size()==n,"Exhaustive feasible LS face exists");return out;
}
void analytical() {
    BoundedLeastSquaresOptions o;
    Matrix A=Matrix::Identity(4,4);
    Vector b=values({2.,-3.,5.,4.}),lo=values({-1.,-2.,1.,-inf}),hi=values({1.,3.,1.,inf});
    auto r=solve_bounded_least_squares(A,b,lo,hi,o);verify(r,A,b,lo,hi,o);
    require((r.coefficients-values({1.,-2.,1.,4.})).isZero(0.)&&r.passive_solves==1&&
        r.qr_factorizations==0&&r.fixed_variables==1&&r.lower_active==1&&r.upper_active==1,
        "Separable arbitrary bounds, fixed and unrestricted variables");
    Matrix C(2,2);C<<1.,1.,1.,-1.;
    Vector target=values({2.,-2.});b=C*target;lo=Vector::Constant(2,-1.);hi=Vector::Ones(2);
    o.initial=Vector::Zero(2);
    r=solve_bounded_least_squares(C,b,lo,hi,o);verify(r,C,b,lo,hi,o);
    require((r.coefficients-values({1.,-1.})).cwiseAbs().maxCoeff()<1e-14&&
        r.boundary_hits==2&&r.qr_factorizations>0,"Coupled passive correction hits both physical bounds");
    target=values({.2,-.4});b=C*target;o.initial=hi;
    r=solve_bounded_least_squares(C,b,lo,hi,o);verify(r,C,b,lo,hi,o);
    require((r.coefficients-target).cwiseAbs().maxCoeff()<1e-14&&r.activations==2,
        "Upper-bound release and passive fit");
    o.force_svd=true;r=solve_bounded_least_squares(C,b,lo,hi,o);verify(r,C,b,lo,hi,o);
    require((r.coefficients-target).cwiseAbs().maxCoeff()<1e-14&&r.svd_factorizations>0,
        "Forced SVD on coupled passive set");

    Matrix D(2,2);D<<1.,1.,2.,2.;b=values({3.,6.});lo=Vector::Constant(2,-5.);hi=Vector::Constant(2,5.);
    o={};o.initial=values({.2,.3});
    r=solve_bounded_least_squares(D,b,lo,hi,o);verify(r,D,b,lo,hi,o);
    require(std::abs(r.coefficients.sum()-3.)<1e-13&&r.svd_factorizations>0&&
        r.residual_norm<1e-13,
        "Rank-deficient coupled passive design finds a nonunique minimizer");
    o={};lo=Vector::Zero(2);hi=Vector::Constant(2,2.);
    r=solve_bounded_least_squares(D,b,lo,hi,o);verify(r,D,b,lo,hi,o);
    require(std::abs(r.coefficients.sum()-3.)<1e-13,
        "Rank-deficient constrained active-set fit");
    Matrix Z=Matrix::Zero(3,2);b=values({1.,-2.,3.});lo=values({2.,-4.});hi=values({5.,-1.});
    o={};o.initial=values({3.,-2.});
    r=solve_bounded_least_squares(Z,b,lo,hi,o);verify(r,Z,b,lo,hi,o);
    require((r.coefficients-o.initial).isZero(0.)&&r.passive_solves==0,
        "Zero design columns retain feasible warm coefficients");
}
void extremes() {
    const double huge=std::scalbn(1.,900),tiny=std::scalbn(1.,-900);
    Matrix A=Matrix::Zero(2,2);A.diagonal()<<huge,tiny;
    Vector target=values({tiny,huge}),b=Vector::Ones(2);
    auto r=solve_bounded_least_squares(A,b,Vector::Zero(2),{});
    require(r.complete()&&(r.coefficients.array()==target.array()).all(),
        "Disjoint column units 1800 binary exponents apart");
    Matrix M=Matrix::Constant(1,1,std::scalbn(1.,-1000));
    r=solve_bounded_least_squares(M,values({std::scalbn(1.,1000)}),values({0.}),values({2.}));
    require(r.complete()&&r.coefficients(0)==2.,
        "Unrestricted scalar minimizer out of double range but finite physical upper optimum");
    r=solve_bounded_least_squares(M,values({std::scalbn(1.,1000)}),values({0.}),{});
    require(!r.complete()&&r.status==NumericalStatus::numerical_failure&&r.coefficients.size()==0,
        "Genuinely unrepresentable unrestricted optimum not falsely certified");
    const double top=std::numeric_limits<double>::max();
    M(0,0)=top;
    r=solve_bounded_least_squares(M,values({0.}),values({top}),values({top}));
    require(r.complete()&&r.coefficients(0)==top&&std::isinf(r.residual(0))&&std::isinf(r.residual_norm),
        "Fixed finite fit with unrepresentable physical residual norm remains certified");
    Matrix C(2,2);const double a=std::scalbn(1.,-1023);C<<a,a,a,-a;
    target=Vector::Constant(2,.75*top);b=C*target;
    BoundedLeastSquaresOptions o;o.initial=-target;
    r=solve_bounded_least_squares(C,b,Vector::Constant(2,-top),Vector::Constant(2,top),o);
    require(r.complete()&&((r.coefficients-target)/top).cwiseAbs().maxCoeff()<2e-14,
        "Exponent-separated physical correction can exceed double range before finite update");
    // A strict retained-rank cutoff cannot disguise a deliberately unresolved
    // weak direction when the requested original KKT tolerance is tight.
    C<<1.,1.,0.,std::scalbn(1.,-40);target=values({-1.,1.});b=C*target;
    o={};o.relative_rank_tolerance=1e-6;o.relative_kkt_tolerance=1e-28;
    r=solve_bounded_least_squares(C,b,{}, {},o);
    require(!r.complete()&&r.coefficients.size()==0&&
        (r.status==NumericalStatus::tolerance_not_met||r.status==NumericalStatus::numerical_failure),
        "Discarded weak singular direction not falsely treated as physical optimum");
}
void budgets_and_invalid() {
    Matrix A=Matrix::Identity(2,2);Vector b=values({1.,2.});
    BoundedLeastSquaresOptions o;o.maximum_passive_solves=0;
    auto r=solve_bounded_least_squares(A,b,{}, {},o);
    require(!r.complete()&&r.status==NumericalStatus::max_iterations&&r.passive_solves==0,
        "Zero passive solve budget");
    o.initial=b;r=solve_bounded_least_squares(A,b,{}, {},o);
    require(r.complete()&&r.passive_solves==0,"Certified warm start at zero budget");
    o={};o.initial=values({3.,2.});
    invalid([&]{solve_bounded_least_squares(A,b,Vector::Zero(2),Vector::Ones(2),o);});
    o={};invalid([&]{solve_bounded_least_squares(A,Vector::Zero(1),{}, {},o);});
    invalid([&]{solve_bounded_least_squares(Matrix{},Vector{}, {},{},o);});
    invalid([&]{solve_bounded_least_squares(A,b,values({inf,0.}),{},o);});
    invalid([&]{solve_bounded_least_squares(A,b,{},values({-inf,1.}),o);});
    invalid([&]{solve_bounded_least_squares(A,b,values({2.,0.}),values({1.,2.}),o);});
    o.relative_rank_tolerance=1.;invalid([&]{solve_bounded_least_squares(A,b,{}, {},o);});
    o={};o.relative_kkt_tolerance=0.;invalid([&]{solve_bounded_least_squares(A,b,{}, {},o);});
}
Matrix hadamard(Eigen::Index n) {
    Matrix Q(1,1);Q(0,0)=1.;
    while(Q.rows()<n) {
        const auto d=Q.rows();Matrix next(2*d,2*d);
        next<<Q,Q,Q,-Q;Q=std::move(next);
    }
    return Q/std::sqrt(static_cast<double>(n));
}
void planted_family() {
    std::mt19937 rng(488);
    double worst=0.;std::size_t qr=0,svd=0;
    for(int k=0;k<128;++k) {
        constexpr Eigen::Index n=16;
        Matrix Q=hadamard(n);Vector scales(n),target(n),lo(n),hi(n),grad(n);
        for(Eigen::Index i=0;i<n;++i) {
            scales(i)=std::scalbn(1.,static_cast<int>(rng()%11)-5);
            lo(i)=std::scalbn(static_cast<double>(static_cast<int>(rng()%15)-8),-2);
            hi(i)=lo(i)+std::scalbn(static_cast<double>(1+rng()%8),-2);
            const int state=static_cast<int>((k+i)%5);
            if(state==0){target(i)=lo(i);grad(i)=.5;}
            else if(state==1){target(i)=hi(i);grad(i)=-.5;}
            else if(state==2){target(i)=lo(i);hi(i)=lo(i);grad(i)=.25;}
            else {target(i)=.5*(lo(i)+hi(i));grad(i)=0.;if(state==4)hi(i)=inf;}
        }
        const Matrix A=Q*scales.asDiagonal();
        const Vector b=A*target-Q*grad.cwiseQuotient(scales);
        for(bool force_svd:{false,true}) {
            BoundedLeastSquaresOptions o;o.force_svd=force_svd;
            const auto r=solve_bounded_least_squares(A,b,lo,hi,o);verify(r,A,b,lo,hi,o);
            const double error=(r.coefficients-target).cwiseAbs().maxCoeff();
            require(error<2e-10,"Independent planted full-rank box KKT solution");
            worst=std::max(worst,error);qr+=r.qr_factorizations;svd+=r.svd_factorizations;
        }
    }
    std::cout<<"128 paired planted BVLS solutions max error "<<worst<<" QR "<<qr<<" SVD "<<svd<<'\n';
}
void exhaustive_family() {
    std::mt19937 rng(951);std::uniform_real_distribution<double> random(-2.,3.);
    double worst=0.,worst_svd=0.;long double gap=0.;
    std::size_t hits=0,activations=0,wide=0;
    for(int k=0;k<192;++k) {
        const Eigen::Index n=2+k%5,m=k%4==0?std::max<Eigen::Index>(1,n-1):n+2;
        Matrix A(m,n);Vector b(m),lo(n),hi(n);
        for(Eigen::Index j=0;j<n;++j) {
            for(Eigen::Index i=0;i<m;++i)A(i,j)=random(rng);
            lo(j)=random(rng)*.4;hi(j)=lo(j)+.25+std::abs(random(rng));
            if(k%5==0&&j==0)lo(j)=-inf;
            if(k%7==0&&j==1)hi(j)=inf;
            if(k%9==0&&j==n-1)hi(j)=lo(j);
        }
        for(Eigen::Index i=0;i<m;++i)b(i)=random(rng);
        const auto expected=exhaustive(A,b,lo,hi);
        const auto ref_loss=objective(A,b,expected);
        BoundedLeastSquaresOptions o;
        const auto a=solve_bounded_least_squares(A,b,lo,hi,o);verify(a,A,b,lo,hi,o);
        o.force_svd=true;
        const auto c=solve_bounded_least_squares(A,b,lo,hi,o);verify(c,A,b,lo,hi,o);
        const long double ga=std::abs(objective(A,b,a.coefficients)-ref_loss),
                          gc=std::abs(objective(A,b,c.coefficients)-ref_loss);
        require(ga<2e-11L*std::max(1.L,ref_loss)&&gc<2e-11L*std::max(1.L,ref_loss),
            "Independent exhaustive face objective agreement");
        if(m>=n) {
            const double ea=(a.coefficients-expected).cwiseAbs().maxCoeff(),
                         es=(c.coefficients-expected).cwiseAbs().maxCoeff();
            require(ea<1e-9&&es<1e-9,"Unique full-column-rank reference solution");
            worst=std::max(worst,ea);worst_svd=std::max(worst_svd,es);
        } else ++wide;
        gap=std::max({gap,ga,gc});hits+=a.boundary_hits;activations+=a.activations;
    }
    std::cout<<"192 exhaustive box faces ("<<wide<<" wide): max unique error "<<worst
        <<" SVD "<<worst_svd<<" objective gap "<<static_cast<double>(gap)
        <<" boundary hits "<<hits<<" activations "<<activations<<'\n';
}
int rational_reference_probe() {
    int cases=0;if(!(std::cin>>cases)||cases<0)return 1;
    const auto get=[](){std::string t;std::cin>>t;return std::strtod(t.c_str(),nullptr);};
    for(int k=0;k<cases;++k) {
        Eigen::Index m,n;int warm;
        if(!(std::cin>>m>>n>>warm)||m<=0||n<=0)return 1;
        Matrix A(m,n);Vector b(m),lo(n),hi(n);
        for(Eigen::Index i=0;i<m;++i)for(Eigen::Index j=0;j<n;++j)A(i,j)=get();
        for(Eigen::Index i=0;i<m;++i)b(i)=get();
        for(Eigen::Index j=0;j<n;++j)lo(j)=get();
        for(Eigen::Index j=0;j<n;++j)hi(j)=get();
        BoundedLeastSquaresOptions o;
        if(warm){o.initial.resize(n);for(Eigen::Index j=0;j<n;++j)o.initial(j)=get();}
        if(!std::cin)return 1;
        const auto a=solve_bounded_least_squares(A,b,lo,hi,o);
        o.force_svd=true;const auto c=solve_bounded_least_squares(A,b,lo,hi,o);
        std::cout<<static_cast<int>(a.status)<<' '<<static_cast<int>(c.status)<<' '<<std::hexfloat;
        for(Eigen::Index j=0;j<n;++j)std::cout<<(a.complete()?a.coefficients(j):0.)<<' ';
        for(Eigen::Index j=0;j<n;++j)std::cout<<(c.complete()?c.coefficients(j):0.)<<' ';
        std::cout<<'\n';
    }
    return 0;
}
}
int main(int argc,char** argv) {
    if(argc==2&&std::string(argv[1])=="--rational-reference")return rational_reference_probe();
    analytical();extremes();budgets_and_invalid();planted_family();exhaustive_family();
}
