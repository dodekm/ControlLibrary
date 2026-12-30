#include <control_library/capped_simplex_projection.hpp>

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
    throw std::runtime_error("Invalid capped simplex problem accepted");
}
long double objective(const Vector& x,const Vector& v,const Vector& w) {
    long double sum=0.;
    for(Eigen::Index i=0;i<x.size();++i) {
        const long double e=static_cast<long double>(x(i))-v(i);
        sum+=static_cast<long double>(w(i))*e*e;
    }
    return sum;
}
void verify(const CappedSimplexProjectionResult& r,const Vector& v,double mass,const Vector& w,
            const Vector& lo,const Vector& hi,const CappedSimplexProjectionOptions& o) {
    require(r.complete()&&r.mass_met&&r.stationarity_met&&r.projection.size()==v.size()&&
        r.projection.allFinite()&&(r.projection.array()>=lo.array()).all()&&
        (r.projection.array()<=hi.array()).all(),"Finite original-coordinate certificate");
    const auto& x=r.projection;
    long double sum=0.,lower=-std::numeric_limits<long double>::infinity(),
                         upper=std::numeric_limits<long double>::infinity();
    const long double mtol=o.mass_absolute_tolerance+static_cast<long double>(o.mass_relative_tolerance)*mass;
    const long double tau=o.stationarity_absolute_tolerance+static_cast<long double>(o.stationarity_relative_tolerance)*mass;
    for(Eigen::Index i=0;i<x.size();++i) {
        sum+=x(i);
        if(lo(i)==hi(i))continue;
        const long double lambda=static_cast<long double>(w(i))*(static_cast<long double>(v(i))-x(i));
        const long double t=static_cast<long double>(w(i))*tau;
        if(x(i)!=hi(i))lower=std::max(lower,lambda-t);
        if(x(i)!=lo(i))upper=std::min(upper,lambda+t);
    }
    require(std::abs(sum-mass)<=mtol+4e-18L*mass,"Independent physical mass");
    require(lower<=upper+8e-18L*std::max({1.L,std::abs(lower),std::abs(upper)}),
        "Independent common multiplier interval");
    if(std::isfinite(r.weighted_distance)) {
        const long double norm=std::sqrt(objective(x,v,w));
        require(std::abs(static_cast<long double>(r.weighted_distance)-norm)<=
            2e-14L*std::max(1.L,norm),"Independent weighted distance");
    }
}

// Exhaustive independent box faces for small ordinary-range data. This
// is not a breakpoint sweep, nor does it call any library QP solver.
Vector exhaustive(const Vector& v,double mass,const Vector& w,const Vector& lo,const Vector& hi) {
    const Eigen::Index n=v.size();std::size_t cases=1;
    for(Eigen::Index i=0;i<n;++i)cases*=3;
    long double best=std::numeric_limits<long double>::infinity();
    Vector solution;std::vector<int> state(static_cast<std::size_t>(n));
    for(std::size_t k=0;k<cases;++k) {
        std::size_t t=k;long double fixed=0.,sumv=0.,inverse=0.;bool valid=true;
        Vector x(n);for(Eigen::Index i=0;i<n;++i) {
            const int s=static_cast<int>(t%3);t/=3;state[static_cast<std::size_t>(i)]=s;
            if(lo(i)==hi(i)&&s!=0){valid=false;break;}
            if(s==0){fixed+=lo(i);x(i)=lo(i);}
            else if(s==2){
                if(!std::isfinite(hi(i))){valid=false;break;}
                fixed+=hi(i);x(i)=hi(i);
            } else {sumv+=v(i);inverse+=1.L/w(i);}
        }
        if(!valid)continue;
        if(inverse==0.) {
            if(std::abs(fixed-mass)>1e-14L*std::max(1.,mass))continue;
        } else {
            const long double lambda=(fixed+sumv-mass)/inverse;
            for(Eigen::Index i=0;i<n;++i)if(state[static_cast<std::size_t>(i)]==1) {
                const long double z=static_cast<long double>(v(i))-lambda/w(i);
                if(z<lo(i)-1e-13L||z>hi(i)+1e-13L){valid=false;break;}
                x(i)=std::clamp(static_cast<double>(z),lo(i),hi(i));
            }
        }
        if(!valid)continue;
        const auto loss=objective(x,v,w);
        if(loss<best){best=loss;solution=x;}
    }
    require(solution.size()==n,"Exhaustive feasible face exists");return solution;
}
void analytical() {
    CappedSimplexProjectionOptions o;
    auto r=project_weighted_capped_simplex(values({1.,1.}),1.,values({1.,3.}));
    require(r.complete()&&(r.projection-values({.25,.75})).cwiseAbs().maxCoeff()<1e-15,
        "Independent weighted two-coordinate projection");
    r=project_weighted_capped_simplex(Vector::Ones(128),64.);
    require(r.complete()&&r.used_fast_stationarity&&
        (r.projection-Vector::Constant(128,.5)).isZero(0.),
        "Well-separated ordinary multiplier screen");
    Vector v=values({3.,0.,2.}),w=values({1.,2.,1.}),lo=values({.1,.2,0.}),hi=values({.4,.8,.5});
    r=project_weighted_capped_simplex(v,.9,w,lo,hi,o);verify(r,v,.9,w,lo,hi,o);
    require((r.projection-values({.4,.2,.3})).cwiseAbs().maxCoeff()<1e-15,
        "Lower and upper active coordinates with a free coordinate");
    o.force_direct_search=true;
    const auto b=project_weighted_capped_simplex(v,.9,w,lo,hi,o);verify(b,v,.9,w,lo,hi,o);
    require((r.projection-b.projection).cwiseAbs().maxCoeff()<1e-15&&b.used_direct_search,
        "Direct breakpoint search alternative");
    o={};v=values({0.,0.,0.});w=Vector::Ones(3);lo=values({.25,0.,0.});hi=values({.25,inf,inf});
    r=project_weighted_capped_simplex(v,.75,w,lo,hi,o);verify(r,v,.75,w,lo,hi,o);
    require((r.projection-values({.25,.25,.25})).isZero(0.),"Fixed original coordinate");
    v=values({100.,-2.,1.});lo=values({.25,.5,.125});hi=values({.5,.75,.25});
    r=project_weighted_capped_simplex(v,.875,w,lo,hi,o);verify(r,v,.875,w,lo,hi,o);
    require((r.projection-lo).isZero(0.),"Exact all-lower endpoint");
    r=project_weighted_capped_simplex(v,1.5,w,lo,hi,o);verify(r,v,1.5,w,lo,hi,o);
    require((r.projection-hi).isZero(0.),"Exact all-upper endpoint");
    r=project_weighted_capped_simplex(v,0.);
    require(r.complete()&&r.projection.isZero(0.),"Zero mass endpoint");
    r=project_weighted_capped_simplex(v,.5,w,lo,hi,o);
    require(r.status==NumericalStatus::infeasible&&r.projection.size()==0,"Exact lower infeasibility");
    r=project_weighted_capped_simplex(v,2.,w,lo,hi,o);
    require(r.status==NumericalStatus::infeasible&&r.projection.size()==0,"Exact upper infeasibility");

    // Independent plateau and adjacent active-set changes. At mass=1 the
    // unique primal has a nonunique multiplier interval [4,6].
    v=values({7.,4.,8.,-8.});w=values({1.,1.,.125,.125});
    lo=Vector::Zero(4);hi=values({1.,6.,8.,8.});
    o={};o.mass_relative_tolerance=0.;o.stationarity_relative_tolerance=0.;
    r=project_weighted_capped_simplex(v,1.,w,lo,hi,o);
    require(r.complete()&&(r.projection-values({1.,0.,0.,0.})).isZero(0.)&&
        r.multiplier>=4.&&r.multiplier<=6.,"Exact plateau and nonunique valid multiplier");
    o={};
    r=project_weighted_capped_simplex(v,3.5,w,lo,hi,o);verify(r,v,3.5,w,lo,hi,o);
    require((r.projection-values({1.,2.5,0.,0.})).isZero(0.)&&std::abs(r.multiplier-1.5)<1e-12,
        "Interior point adjacent to plateau");
    r=project_weighted_capped_simplex(v,4.,w,lo,hi,o);verify(r,v,4.,w,lo,hi,o);
    require((r.projection-values({1.,3.,0.,0.})).isZero(0.)&&std::abs(r.multiplier-1.)<1e-12,
        "Exact boundary of entering coordinate");
    r=project_weighted_capped_simplex(v,4.5,w,lo,hi,o);verify(r,v,4.5,w,lo,hi,o);
    require((r.projection-values({1.,55./18.,4./9.,0.})).cwiseAbs().maxCoeff()<1e-15&&
        std::abs(r.multiplier-17./18.)<1e-12,"Known next active set and scalar multiplier");
}
void identical_and_near_events() {
    for(bool direct:{false,true}){
        CappedSimplexProjectionOptions o;o.force_direct_search=direct;
        // Distinct event indices with identical represented operands,
        // including signed zero. Mathematical ties still share one group.
        Vector v(32),lo(32),hi=Vector::Ones(32),w=Vector::Ones(32);
        for(Eigen::Index i=0;i<v.size();++i){v(i)=i%2?-0.:0.;lo(i)=i%3?-0.:0.;}
        auto r=project_weighted_capped_simplex(v,8.,w,lo,hi,o);
        require(r.complete()&&r.mass_met&&r.stationarity_met&&r.breakpoints==64&&r.breakpoint_groups==2&&
            (r.projection-Vector::Constant(32,.25)).isZero(0.),"Identical signed-zero breakpoint operands group exactly");
        // Distinct expressions can also have the same exact dual event.
        // w(v−lower)=1 for all four despite two different v/w pairs;
        // only identical expressions may skip the original exact comparison.
        v=values({1.,.5,1.,.5});w=values({1.,2.,1.,2.});lo=Vector::Zero(4);hi=Vector::Constant(4,2.);
        r=project_weighted_capped_simplex(v,1.5,w,lo,hi,o);
        require(r.complete()&&r.breakpoints==8&&r.breakpoint_groups==3&&
            (r.projection-values({.5,.25,.5,.25})).isZero(0.),"Distinct-expression exact breakpoint ties retained");
        // Same bounds/weights and adjacent represented near-tied v are
        // genuinely different dual events. A common shift of +/-2^-52 has
        // exact total mass and independently known dyadic projection.
        const double delta=0x1p-52;
        v=values({1.-delta,1.+delta});w=Vector::Ones(2);lo=Vector::Zero(2);hi=Vector::Constant(2,2.);
        r=project_weighted_capped_simplex(v,1.,w,lo,hi,o);
        require(r.complete()&&r.breakpoints==4&&r.breakpoint_groups==4&&
            (r.projection-values({.5-delta,.5+delta})).isZero(0.),"Near ties with equal bounds are not conflated");
        // Same v and bound, different weights: all enter at zero, but
        // different exits and original physical weighted projection.
        v=Vector::Zero(4);w=values({1.,2.,4.,8.});lo=Vector::Zero(4);hi=Vector::Ones(4);
        r=project_weighted_capped_simplex(v,1.875,w,lo,hi,o);
        require(r.complete()&&r.breakpoints==8&&r.breakpoint_groups==5&&
            (r.projection-values({1.,.5,.25,.125})).isZero(0.),"Different weight zero-event ties retain exact order");
    }
}
void extreme() {
    const double huge=std::scalbn(1.,900),tiny=std::numeric_limits<double>::denorm_min();
    CappedSimplexProjectionOptions o;
    auto r=project_weighted_capped_simplex(Vector::Constant(4,huge),1.,Vector::Constant(4,huge));
    require(r.complete()&&!r.used_fast_stationarity&&r.exact_stationarity_checks>0&&(r.projection-Vector::Constant(4,.25)).isZero(0.)&&
        std::isinf(r.multiplier)&&r.multiplier_fraction>0.&&r.multiplier_exponent>1024,
        "Huge common metric/dual offset does not erase the true equal projection");
    r=project_weighted_capped_simplex(Vector::Constant(3,huge),.6,{}, {},values({.1,.2,inf}));
    require(r.complete()&&(r.projection-values({.1,.2,.3})).cwiseAbs().maxCoeff()<1e-15&&
        r.breakpoint_groups==3,
        "Exact ordering of distinct breakpoints hidden by the rounded common offset");
    r=project_weighted_capped_simplex(values({0.,0.,0.}),1.,values({std::scalbn(1.,-900),1.,1.}),
                                      {},values({.1,inf,inf}));
    require(r.complete()&&r.used_direct_fallback&&
        (r.projection-values({.1,.45,.45})).cwiseAbs().maxCoeff()<1e-14,
        "Removing dominant slope retries direct breakpoint search");
    r=project_weighted_capped_simplex(values({std::scalbn(1.,-900),huge}),huge,
                                      values({huge,std::scalbn(1.,-900)}));
    require(r.complete()&&r.projection(0)==std::scalbn(1.,-900)&&r.projection(1)==huge,
        "Weak inverse-metric ratio underflows alone but its mass-scaled update is representable");
    r=project_weighted_capped_simplex(values({1.,1.}),1.,{},values({1.,tiny}),{});
    require(r.status==NumericalStatus::infeasible&&r.projection.size()==0,
        "Exact lower sum violates mass despite rounded equality");
    r=project_weighted_capped_simplex(values({1.,1.}),1.,{}, {},values({std::nextafter(1.,0.),tiny}));
    require(r.status==NumericalStatus::infeasible&&r.projection.size()==0,
        "Exact finite upper sum insufficient for mass");
    r=project_weighted_capped_simplex(values({0.,0.}),tiny);
    require(!r.complete()&&r.status==NumericalStatus::tolerance_not_met,
        "Unrepresentable half-subnormal optimal coordinates not falsely certified");
    o.stationarity_absolute_tolerance=tiny;
    r=project_weighted_capped_simplex(values({0.,0.}),tiny,{}, {},{},o);
    require(r.complete()&&(r.projection(0)+r.projection(1))==tiny,
        "Representable single-coordinate mass repair respects explicit stationarity tolerance");
    o={};o.mass_absolute_tolerance=0.;o.mass_relative_tolerance=0.;
    o.stationarity_absolute_tolerance=0.;o.stationarity_relative_tolerance=0.;
    r=project_weighted_capped_simplex(values({1.,1.}),1.,values({1.,3.}),{}, {},o);
    require(r.complete()&&(r.projection-values({.25,.75})).isZero(0.),
        "Exactly representable zero-tolerance KKT and sum");
    r=project_weighted_capped_simplex(values({1.,1.,1.}),1.,{}, {},{},o);
    require(!r.complete()&&r.status==NumericalStatus::tolerance_not_met,
        "Nonrepresentable thirds cannot satisfy exact physical KKT falsely");
}
void invalid_inputs() {
    Vector v=values({1.,2.});CappedSimplexProjectionOptions o;
    invalid([&]{project_weighted_capped_simplex(Vector{},1.);});
    invalid([&]{project_weighted_capped_simplex(v,-1.);});
    invalid([&]{project_weighted_capped_simplex(v,inf);});
    invalid([&]{project_weighted_capped_simplex(values({1.,inf}),1.);});
    invalid([&]{project_weighted_capped_simplex(v,1.,values({0.,1.}));});
    invalid([&]{project_weighted_capped_simplex(v,1.,values({1.}));});
    invalid([&]{project_weighted_capped_simplex(v,1.,{},values({-1.,0.}));});
    invalid([&]{project_weighted_capped_simplex(v,1.,{},values({inf,0.}));});
    invalid([&]{project_weighted_capped_simplex(v,1.,{}, {},values({1.,-inf}));});
    invalid([&]{project_weighted_capped_simplex(v,1.,{},values({2.,0.}),values({1.,1.}));});
    o.mass_relative_tolerance=1.;invalid([&]{project_weighted_capped_simplex(v,1.,{}, {},{},o);});
    o={};o.stationarity_absolute_tolerance=-1.;
    invalid([&]{project_weighted_capped_simplex(v,1.,{}, {},{},o);});
}
void planted_family() {
    std::mt19937 rng(44);double worst=0.;
    for(int k=0;k<128;++k) {
        Eigen::Index n=3+k%14;
        Vector target(n),v(n),w(n),lo(n),hi(n);
        const double lambda=std::scalbn(static_cast<double>(static_cast<int>(k%17)-8),k%7-3);
        double mass=0.;
        for(Eigen::Index i=0;i<n;++i) {
            lo(i)=std::scalbn(static_cast<double>(rng()%8),-5);
            hi(i)=lo(i)+std::scalbn(static_cast<double>(1+rng()%8),-2);
            w(i)=std::scalbn(1.,static_cast<int>(rng()%13)-6);
            const int state=static_cast<int>((i+k)%5);
            double grad=lambda;
            if(state==0){target(i)=lo(i);grad-=.25;}
            else if(state==1){target(i)=hi(i);grad+=.25;}
            else if(state==2){target(i)=lo(i);hi(i)=lo(i);}
            else {target(i)=(lo(i)+hi(i))*.5;if(state==4)hi(i)=inf;}
            v(i)=target(i)+grad/w(i);mass+=target(i);
        }
        for(bool direct:{false,true}) {
            CappedSimplexProjectionOptions o;o.force_direct_search=direct;
            auto r=project_weighted_capped_simplex(v,mass,w,lo,hi,o);
            verify(r,v,mass,w,lo,hi,o);
            const double error=(r.projection-target).cwiseAbs().maxCoeff();
            require(error<2e-13,"Planted exact mass/box KKT solution");
            worst=std::max(worst,error);
        }
    }
    std::cout<<"128 paired planted solutions max error "<<worst<<'\n';
}
void exhaustive_family() {
    std::mt19937 rng(201);std::uniform_real_distribution<double> random(-2.,3.);
    double worst=0.,other=0.;long double gap=0.;std::size_t fallbacks=0;
    for(int k=0;k<192;++k) {
        const Eigen::Index n=2+k%5;
        Vector v(n),w(n),lo(n),hi(n);
        double mass=0.;
        for(Eigen::Index i=0;i<n;++i) {
            v(i)=random(rng);w(i)=std::exp(.4*random(rng));lo(i)=std::abs(random(rng))*.15;
            hi(i)=lo(i)+.3+std::abs(random(rng));
            const double p=static_cast<double>(rng()%1001)/1000.;
            mass+=lo(i)+p*(hi(i)-lo(i));
            if(k%3==0&&i==0)hi(i)=inf;
        }
        const Vector expected=exhaustive(v,mass,w,lo,hi);
        CappedSimplexProjectionOptions o;
        const auto a=project_weighted_capped_simplex(v,mass,w,lo,hi,o);verify(a,v,mass,w,lo,hi,o);
        o.force_direct_search=true;
        const auto b=project_weighted_capped_simplex(v,mass,w,lo,hi,o);verify(b,v,mass,w,lo,hi,o);
        const double ea=(a.projection-expected).cwiseAbs().maxCoeff(),eb=(b.projection-expected).cwiseAbs().maxCoeff();
        const auto loss=objective(expected,v,w),difference=std::abs(objective(a.projection,v,w)-loss);
        require(ea<2e-12&&eb<2e-12&&difference<1e-12L*std::max(1.L,loss),
            "Independent exhaustive box-face projection/objective agreement");
        worst=std::max(worst,ea);other=std::max(other,eb);gap=std::max(gap,difference);
        fallbacks+=a.used_direct_fallback;
    }
    std::cout<<"192 exhaustive box-face references: max error "<<worst<<" direct "<<other
        <<" objective gap "<<static_cast<double>(gap)<<" fallback "<<fallbacks<<'\n';
}
int rational_reference_probe() {
    int cases=0;if(!(std::cin>>cases)||cases<0)return 1;
    const auto get=[](){std::string t;std::cin>>t;return std::strtod(t.c_str(),nullptr);};
    for(int k=0;k<cases;++k) {
        Eigen::Index n;if(!(std::cin>>n)||n<=0)return 1;
        const double mass=get();Vector v(n),w(n),lo(n),hi(n);
        for(Eigen::Index i=0;i<n;++i)v(i)=get();
        for(Eigen::Index i=0;i<n;++i)w(i)=get();
        for(Eigen::Index i=0;i<n;++i)lo(i)=get();
        for(Eigen::Index i=0;i<n;++i)hi(i)=get();
        if(!std::cin)return 1;
        CappedSimplexProjectionOptions o;
        const auto a=project_weighted_capped_simplex(v,mass,w,lo,hi,o);
        o.force_direct_search=true;
        const auto b=project_weighted_capped_simplex(v,mass,w,lo,hi,o);
        if(a.projection.size()!=n||b.projection.size()!=n)return 1;
        std::cout<<static_cast<int>(a.status)<<' '<<static_cast<int>(b.status)<<' '
            <<a.used_direct_fallback<<' '<<std::hexfloat;
        for(Eigen::Index i=0;i<n;++i)std::cout<<a.projection(i)<<' ';
        for(Eigen::Index i=0;i<n;++i)std::cout<<b.projection(i)<<' ';
        std::cout<<'\n';
    }
    return 0;
}
}
int main(int argc,char** argv) {
    if(argc==2&&std::string(argv[1])=="--rational-reference")return rational_reference_probe();
    analytical();identical_and_near_events();extreme();invalid_inputs();planted_family();exhaustive_family();
}
