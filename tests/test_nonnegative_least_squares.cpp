#include <control_library/nonnegative_least_squares.hpp>

#include <Eigen/QR>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <cfenv>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace control_library;
namespace {
void require(bool ok,const char* msg) { if(!ok){std::cerr<<msg<<'\n';std::exit(1);} }
void success(const NonnegativeLeastSquaresResult& fit,const char* label) {
    if(!fit.complete()) {
        std::cerr<<label<<": "<<fit.message<<" kkt="<<fit.relative_kkt
                 <<" solves="<<fit.passive_solves<<" activations="<<fit.activations<<'\n';std::exit(1);
    }
    require((fit.coefficients.array()>=0.).all(),"Exact physical nonnegativity");
}
void near(const Vector& value,const Vector& expected,double tolerance,const char* label) {
    require(value.size()==expected.size(),"Unexpected result dimension");
    if((value-expected).stableNorm()>tolerance) {
        std::cerr<<label<<": "<<value.transpose()<<" expected "<<expected.transpose()<<'\n';std::exit(1);
    }
}
void failed(const NonnegativeLeastSquaresResult& fit,NumericalStatus expected,const char* label) {
    require(!fit.complete()&&fit.status==expected&&fit.coefficients.size()==0&&fit.residual.size()==0,label);
}

// Initial scalar KKT decisions use independent exact dyadic/rational truth,
// not the rounded quotient returned by the solver. Each row gives the
// expected result for the lower adjacent, given, and upper adjacent tolerance.
void exact_kkt_boundary() {
    struct Case { double b1,b2,x,t; bool adjacent; bool pass[3]; };
    const Case cases[]={
        {1.,.25,0.,0x1.3333333333333p-1,true,{false,false,true}}, // 3/5
        {1.,.25,.125,0x1.5555555555555p-2,true,{false,false,true}}, // 1/3
        {0x1.02p0,0x1.4800000000001p-2,0.,0x1.0909090909090p-1,true,{false,true,true}},
        {0x1.02p0,0x1.17fffffffffffp-2,0.,0x1.2576a2576a258p-1,true,{false,false,true}},
        {3.,1.,0.,.5,true,{false,true,true}}, // exact inclusive tie
        {.25,1.,0.,0x1.3333333333333p-1,true,{true,true,true}}, // positive bound gradient
        {1.,.25,1.,0x1.89d89d89d89d9p-2,true,{false,true,true}}, // 5/13
        {1.,.25,.375,0x1p-50,false,{true,true,true}},
        {1.,1.,0.,0x1p-50,false,{true,true,true}},
        {0.,0.,0.,0x1p-50,false,{true,true,true}}
    };
    struct Restore { int mode{std::fegetround()}; ~Restore(){std::fesetround(mode);} } restore;
    Matrix A(2,1);A<<1.,-1.;Vector b(2);
    int checks=0;
    for(int mode:{FE_TONEAREST,FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}) {
        if(std::fesetround(mode)!=0)continue;
        for(const auto& item:cases)for(int q=item.adjacent?0:1;q<=(item.adjacent?2:1);++q)
            for(int e:{-900,0,900})for(int budget:{0,2}) {
                NonnegativeLeastSquaresOptions o;
                o.maximum_passive_solves=budget;
                o.relative_kkt_tolerance=q==0?std::nextafter(item.t,0.):
                    q==2?std::nextafter(item.t,1.):item.t;
                b<<std::scalbn(item.b1,e),std::scalbn(item.b2,e);
                const double initial=std::scalbn(item.x,e);
                if(initial!=0.)o.initial=Vector::Constant(1,initial);
                const auto fit=solve_nonnegative_least_squares(A,b,o);
                if(item.pass[q]) {
                    success(fit,"Exact inclusive initial KKT cutoff");
                    require(fit.passive_solves==0&&fit.coefficients(0)==initial,
                            "Certified initial point keeps identical work and coefficient");
                } else if(budget==0) {
                    failed(fit,NumericalStatus::max_iterations,"Exact physical KKT cutoff exceeds tolerance");
                    require(fit.passive_solves==0,"Zero budget cannot start a solve");
                } else {
                    success(fit,"Physical KKT violation enters the separable solve");
                    require(fit.passive_solves==1&&fit.factorizations==0&&fit.activations==0,
                            "One disjoint solve after a genuine physical KKT violation");
                    const double expected=std::max(0.,(item.b1-item.b2)*.5);
                    require(std::abs(std::scalbn(fit.coefficients(0),-e)-expected)<1e-14,
                            "Independent scalar minimizer");
                }
                require(fit.refinements==0&&fit.factorizations==0&&fit.activations==0,
                        "Scalar boundary cases keep direct-work semantics");
                ++checks;
            }
        // Both extreme fourth-factor tails and subnormal final quotient
        // rounding. t=denorm_min, x=t, A=(1,1,t,t)^T, b=(1,-1,-2t,0)^T:
        // G=2t+2t^2+2t^3, D=2+2t+2t^2+2t^3, G-tD=-2t^4 EXACTLY.
        // Appending one (A_i,b_i)=(t,0) makes +t^3-3t^4>0.
        const double t=std::numeric_limits<double>::denorm_min();
        NonnegativeLeastSquaresOptions o;o.maximum_passive_solves=0;
        o.relative_kkt_tolerance=t;o.initial=Vector::Constant(1,t);
        for(int m:{4,5}) {
            Matrix design=Matrix::Constant(m,1,t);design(0,0)=design(1,0)=1.;
            Vector observations=Vector::Zero(m);observations(0)=1.;observations(1)=-1.;observations(2)=-2*t;
            const auto fit=solve_nonnegative_least_squares(design,observations,o);
            if(m==4){success(fit,"Exact negative fourth-factor tail");require(fit.coefficients(0)==t,"Tiny warm coefficient preserved");}
            else failed(fit,NumericalStatus::max_iterations,"Exact positive third-factor tail exceeds subnormal cutoff");
            require(fit.passive_solves==0,"Subnormal cutoff work limit");++checks;
        }
        // Exact subnormal inclusive tie: signed moment t and positive
        // scale 1, formed with chunks of the exact negative .5-t/2 tail.
        std::vector<double> a_values{1.,t},b_values{.5,.5};
        for(int high=-2;high>=-1075;) {
            const int low=std::max(-1075,high-52),width=high-low+1;
            const int shift=low<-1074?1:0;
            const double integer=static_cast<double>((std::uint64_t{1}<<width)-1U);
            a_values.push_back(std::scalbn(1.,-shift));
            b_values.push_back(-std::scalbn(integer,low+shift));
            high=low-1;
        }
        o.initial.resize(0);
        for(int sign:{-1,0,1}) {
            Matrix design(static_cast<Eigen::Index>(a_values.size()+(sign!=0)),1);
            Vector observations(design.rows());
            for(Eigen::Index i=0;i<static_cast<Eigen::Index>(a_values.size());++i) {
                design(i,0)=a_values[static_cast<std::size_t>(i)];
                observations(i)=b_values[static_cast<std::size_t>(i)];
            }
            if(sign!=0){design(design.rows()-1,0)=t;observations(observations.size()-1)=sign*t;}
            const auto fit=solve_nonnegative_least_squares(design,observations,o);
            if(sign<=0)success(fit,"Exact subnormal tie or below");
            else failed(fit,NumericalStatus::max_iterations,"Exact subnormal tie plus tiny positive tail");
            ++checks;
        }
        // Cancellation of individually out-of-range triple products, with
        // finite residual. R=1/(1+2H), H=2^1023: R<2^-1024 but greater than
        // its preceding representable neighbor. No rounded physical product.
        Matrix large(1,2);const double H=0x1p1023;large<<H,-H;
        Vector observations=Vector::Constant(1,H);o.initial=Vector::Constant(2,H);
        for(bool lower:{false,true}) {
            o.relative_kkt_tolerance=lower?std::nextafter(0x1p-1024,0.):0x1p-1024;
            const auto fit=solve_nonnegative_least_squares(large,observations,o);
            if(lower)failed(fit,NumericalStatus::max_iterations,"Large triple products exact below-cutoff neighbor");
            else {success(fit,"Large cancelling products with finite physical residual");require(fit.residual(0)==-H,"Exact finite residual");}
            ++checks;
        }
        // Preserve the existing nearest-rounding physical range refusal;
        // directed saturation of scalbn is a separate residual-range issue,
        // not part of this threshold correction.
        if(mode==FE_TONEAREST) {
            o.relative_kkt_tolerance=.5;o.initial(1)=std::nextafter(H,0.);
            observations.setZero();
            failed(solve_nonnegative_least_squares(large,observations,o),NumericalStatus::numerical_failure,
                   "Unrepresentable nearest physical residual remains a failure");++checks;
        }
        // Force true nonseparable admission at a rounded bound tie, and
        // correlated passive reoptimization at an initially violated warm tie.
        Matrix coupled(2,2);coupled<<1.,-1.,-1.,-1.;b<<1.,.25;
        o.initial.resize(0);o.maximum_passive_solves=2;o.relative_kkt_tolerance=0x1.3333333333333p-1;
        auto fit=solve_nonnegative_least_squares(coupled,b,o);
        success(fit,"Nonseparable exact bound admission");
        require(fit.passive_solves==1&&fit.activations==1&&fit.coefficients(0)==.375&&fit.coefficients(1)==0.,
                "Bound admission uses the physical decision, not rounded diagnostic");++checks;
        b<<-.25,-.75;o.initial.resize(2);o.initial<<.125,.5;
        o.relative_kkt_tolerance=0x1.c71c71c71c71cp-4; // below 1/9
        fit=solve_nonnegative_least_squares(coupled,b,o);
        success(fit,"Correlated warm physical stationarity decision");
        require(fit.passive_solves==1&&fit.factorizations==1&&fit.activations==0,
                "Warm physical violation enters existing passive solve");
        Vector expected(2);expected<<.25,.5;near(fit.coefficients,expected,1e-14,"Correlated known point");++checks;
    }
    require(std::fesetround(FE_TONEAREST)==0,"Nearest rounding available");
    // Status follows the certified physical inequality, while the displayed
    // approximate ratio remains unmodified on either side of the threshold.
    NonnegativeLeastSquaresOptions o;o.maximum_passive_solves=0;
    b<<1.,.25;o.relative_kkt_tolerance=0x1.3333333333333p-1;
    auto fit=solve_nonnegative_least_squares(A,b,o);
    require(!fit.complete()&&fit.relative_kkt==o.relative_kkt_tolerance,"Rounded diagnostic retained on exact violation");
    b<<0x1.02p0,0x1.4800000000001p-2;o.relative_kkt_tolerance=0x1.0909090909090p-1;
    fit=solve_nonnegative_least_squares(A,b,o);
    require(fit.complete()&&fit.relative_kkt==std::nextafter(o.relative_kkt_tolerance,1.),
            "Rounded diagnostic retained on exact valid point");
    std::cout<<"exact represented KKT boundary cases="<<checks<<'\n';
}

// A full-rank triangular design has an analytically constructed KKT point:
// choose nonnegative x, nonnegative multipliers g on its zero coordinates,
// solve A^T r=g by an independent general triangular solve, and set b=A*x-r.
void analytic_family() {
    std::mt19937_64 random(0x24b77ULL);
    std::uniform_real_distribution<double> value(-.45,.45);
    double error=0.,certificate=0.,oracle_kkt=0.;int removals=0;
    for(int k=0;k<160;++k) {
        const Eigen::Index n=3+k%14;
        Matrix B=Matrix::Identity(n,n);Vector y(n),g(n);
        for(Eigen::Index i=0;i<n;++i) {
            for(Eigen::Index j=i+1;j<n;++j)B(i,j)=value(random);
            y(i)=((i+k)%3==0)?0.:.25+std::abs(value(random));
            g(i)=y(i)==0.? .125+std::abs(value(random)) : 0.;
        }
        const Vector r=B.transpose().triangularView<Eigen::Lower>().solve(g);
        const Vector b=B*y-r;
        Vector scale(n),x(n);Matrix A=B;
        for(Eigen::Index j=0;j<n;++j) {
            // Positive column reparameterization: the physical optimizer is x=y/s.
            scale(j)=std::scalbn(1.,static_cast<int>((k*31+j*43)%401)-200);
            A.col(j)*=scale(j);x(j)=y(j)/scale(j);
        }
        NonnegativeLeastSquaresOptions options;
        if(k%2==1)options.initial=Vector::Ones(n).cwiseQuotient(scale); // includes wrong support
        const auto fit=solve_nonnegative_least_squares(A,b,options);
        success(fit,"Analytic scaled triangular KKT family");
        const Vector estimated=fit.coefficients.cwiseProduct(scale);
        near(estimated,y,3e-10,"Known normalized coefficients");
        near(fit.residual,r,3e-10,"Known physical residual");
        const Vector gradient=B.transpose()*(B*estimated-b);
        for(Eigen::Index j=0;j<n;++j) {
            if(y(j)==0.)require(fit.coefficients(j)==0.,"Strict complementary zero coordinate");
            else oracle_kkt=std::max(oracle_kkt,std::abs(gradient(j)));
        }
        error=std::max(error,(estimated-y).stableNorm());
        certificate=std::max(certificate,fit.relative_kkt);
        require(fit.passive_solves<=options.maximum_passive_solves,"Passive iteration budget");
        if(fit.passive_solves>fit.support_size)++removals;
    }
    std::cout<<"analytic families=160 max_normalized_x_error="<<error<<" kkt_bound="<<certificate
             <<" independent_free_gradient="<<oracle_kkt<<" cases_with_extra_passive_solves="<<removals<<'\n';
}

// Independently enumerate all linearly independent supports in small dense
// and underdetermined problems. A conic least-squares optimum has an
// independent generating subset even if the full design is rank deficient.
// This reference does not use any of the solver's active-set decisions.
void exhaustive_support_family() {
    std::mt19937_64 random(0x20ddULL);std::uniform_real_distribution<double> value(-1.,1.);
    double maximum_gap=0.,certificate=0.;int nonunique_cases=0,cold_removals=0;
    for(int k=0;k<192;++k) {
        const Eigen::Index m=2+k%6,n=3+(k/6)%5;
        Matrix A(m,n);Vector b(m);
        for(Eigen::Index i=0;i<m;++i){b(i)=value(random);for(Eigen::Index j=0;j<n;++j)A(i,j)=value(random);}
        if(k%4==0)A.col(n-1)=A.col(0);
        if(k%7==0)A.col(n-2).setZero();
        double best=b.squaredNorm();
        for(unsigned mask=1;mask<(1U<<static_cast<unsigned>(n));++mask) {
            Eigen::Index count=0;for(Eigen::Index j=0;j<n;++j)if(mask&(1U<<static_cast<unsigned>(j)))++count;
            if(count>m)continue;
            Matrix design(m,count);Eigen::Index col=0;
            for(Eigen::Index j=0;j<n;++j)if(mask&(1U<<static_cast<unsigned>(j)))design.col(col++)=A.col(j);
            Eigen::ColPivHouseholderQR<Matrix> qr(design);qr.setThreshold(1e-12);
            if(qr.rank()!=count)continue;
            const Vector x=qr.solve(b);
            if((x.array()<-1e-12).any())continue;
            best=std::min(best,(design*x.cwiseMax(0.)-b).squaredNorm());
        }
        NonnegativeLeastSquaresOptions options;
        if(k%3==0)options.initial=Vector::Ones(n);
        const auto fit=solve_nonnegative_least_squares(A,b,options);
        success(fit,"Independent exhaustive support family");
        const double objective=(A*fit.coefficients-b).squaredNorm();
        require(std::abs(objective-best)<=2e-10*std::max(1.,best),"Exhaustive objective oracle");
        maximum_gap=std::max(maximum_gap,std::abs(objective-best));certificate=std::max(certificate,fit.relative_kkt);
        if(n>m||k%4==0||k%7==0)++nonunique_cases;
        if(options.initial.size()==0&&fit.activations>fit.support_size)++cold_removals;
    }
    require(cold_removals>0,"Exhaustive cold family must exercise actual support deletion");
    std::cout<<"enumerated support families=192 rank-deficient/wide inputs="<<nonunique_cases
             <<" max_squared_residual_gap="<<maximum_gap<<" kkt_bound="<<certificate
             <<" cold_support_deletions="<<cold_removals<<'\n';
}
}

int main() {
    Matrix A(2,2);A<<1,1,0,1;Vector b(2);b<<1,2;
    auto fit=solve_nonnegative_least_squares(A,b);
    success(fit,"Correlated active bound");Vector expected(2);expected<<0,1.5;
    near(fit.coefficients,expected,1e-14,"Correlated analytic optimum");
    require(fit.support_size==1,"Correlated support");
    NonnegativeLeastSquaresOptions warm;warm.initial=Vector::Ones(2);
    fit=solve_nonnegative_least_squares(A,b,warm);success(fit,"Warm wrong active support");
    near(fit.coefficients,expected,1e-14,"Warm optimum");
    require(fit.passive_solves==2,"Boundary deletion on warm support");
    NonnegativeLeastSquaresOptions one;one.maximum_passive_solves=1;
    b<<2.,1.;const auto limited=solve_nonnegative_least_squares(A,b,one);
    failed(limited,NumericalStatus::max_iterations,"Single solve cannot expose an uncertified iterate");
    require(limited.passive_solves==1,"Exact passive solve budget");

    // Duplicate columns: the fitted observation is unique, not necessarily coefficients.
    A.resize(3,3);A<<1,1,0,2,2,0,0,0,1;b.resize(3);b<<3,6,-2;
    fit=solve_nonnegative_least_squares(A,b);success(fit,"Rank deficient cold start");
    require(std::abs(fit.coefficients(0)+fit.coefficients(1)-3.)<1e-13&&fit.coefficients(2)==0.,"Duplicate prediction");
    warm.initial=Vector::Ones(3);
    fit=solve_nonnegative_least_squares(A,b,warm);success(fit,"Rank deficient warm start");
    require(std::abs(fit.coefficients(0)+fit.coefficients(1)-3.)<1e-13&&fit.coefficients(2)==0.,"Rank deficient warm prediction");

    // Inputs with more than 500 decades of objective coefficient variation.
    A=Matrix::Zero(5,4);A(0,0)=0x1p900;A(1,1)=0x1p-900;A(2,2)=-0x1p-600;
    A(3,3)=std::numeric_limits<double>::denorm_min();
    b.resize(5);b<<0x1p901,0x1p-899,0x1p-599,std::numeric_limits<double>::denorm_min(),0x1p1000;
    fit=solve_nonnegative_least_squares(A,b);success(fit,"Separable extreme units");
    expected.resize(4);expected<<2,2,0,1;
    near(fit.coefficients,expected,0.,"Exact extreme-coordinate solution");
    require(fit.factorizations==0&&fit.passive_solves==1&&fit.residual(4)==-0x1p1000,"Separable work and constant residual");

    A.resize(1,1);A<<std::numeric_limits<double>::denorm_min();b.resize(1);b<<-1.;
    fit=solve_nonnegative_least_squares(A,b);success(fit,"Negative out-of-range unconstrained root");
    require(fit.coefficients(0)==0.,"Exact nonnegative bound despite negative overflow");
    b<<1.;failed(solve_nonnegative_least_squares(A,b),NumericalStatus::numerical_failure,
                "Positive unrepresentable physical optimum cannot succeed");
    A=Matrix::Zero(2,2);A(0,0)=1.;A(1,1)=std::numeric_limits<double>::denorm_min();
    b.resize(2);b<<2.,-1.;fit=solve_nonnegative_least_squares(A,b);
    success(fit,"Separable mixed positive and negative out-of-range roots");
    expected.resize(2);expected<<2.,0.;near(fit.coefficients,expected,0.,"Mixed scalar bound solution");

    // The true scalar normal moment is 1 although two terms cancel across 100 bits.
    // Strict tolerance forces exact original triple-product verification rather
    // than accepting a relatively small violation at the zero lower bound.
    A=Matrix::Ones(3,1);b.resize(3);b<<0x1p100,-0x1p100,1.;
    NonnegativeLeastSquaresOptions strict;strict.relative_kkt_tolerance=1e-40;
    fit=solve_nonnegative_least_squares(A,b,strict);success(fit,"Severe signed moment cancellation");
    require(std::abs(fit.coefficients(0)-1./3.)<1e-16,"Exact scalar moment solution");

    // A very small but active parameter is not hidden by an absolute gradient floor.
    A.resize(1,1);A<<0x1p900;b.resize(1);b<<0x1p-100;
    fit=solve_nonnegative_least_squares(A,b);success(fit,"Tiny physical positive parameter");
    require(fit.coefficients(0)==0x1p-1000&&fit.residual(0)==0.,"Tiny exact optimum");

    // Distinct nearly parallel columns cannot satisfy strict KKT merely because
    // a loose passive numerical rank cutoff removed a separating direction.
    A.resize(2,2);A<<1,1,0,1e-5;b.resize(2);b<<1,8e-6;
    NonnegativeLeastSquaresOptions dropped;dropped.relative_rank_tolerance=1e-2;
    dropped.relative_kkt_tolerance=1e-14;dropped.initial=Vector::Ones(2);
    failed(solve_nonnegative_least_squares(A,b,dropped),NumericalStatus::tolerance_not_met,
           "Truncated passive fit must not report false stationarity");
    dropped.relative_rank_tolerance=1e-12;
    fit=solve_nonnegative_least_squares(A,b,dropped);success(fit,"Resolved correlated directions");
    expected.resize(2);expected<<.2,.8;near(fit.coefficients,expected,1e-9,"Correlated exact fit");

    NonnegativeLeastSquaresOptions zero;zero.maximum_passive_solves=0;
    failed(solve_nonnegative_least_squares(A,b,zero),NumericalStatus::max_iterations,"Zero budget");
    zero.initial=expected;fit=solve_nonnegative_least_squares(A,b,zero);success(fit,"Initial exact optimum zero budget");
    require(fit.passive_solves==0,"No passive solve at certified warm point");
    b.setZero();zero.initial.resize(0);fit=solve_nonnegative_least_squares(A,b,zero);success(fit,"Zero optimum zero budget");
    NonnegativeLeastSquaresOptions bad;bad.initial=Vector::Constant(2,-1.);
    bool invalid=false;try{solve_nonnegative_least_squares(A,b,bad);}catch(const std::invalid_argument&){invalid=true;}
    require(invalid,"Reject infeasible warm start");
    invalid=false;try{solve_nonnegative_least_squares(A,Vector::Zero(1));}catch(const std::invalid_argument&){invalid=true;}
    require(invalid,"Reject invalid dimensions");
    exact_kkt_boundary();
    analytic_family();
    exhaustive_support_family();
}
