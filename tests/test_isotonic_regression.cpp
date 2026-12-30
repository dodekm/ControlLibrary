#include <control_library/isotonic_regression.hpp>
#include "../src/quadratic_cost_accumulator.hpp"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace control_library;
namespace {
void require(bool b,const char* why){if(!b)throw std::runtime_error(why);}
template<class F> void invalid(F fn){
    try{fn();}catch(const std::invalid_argument&){return;}
    throw std::runtime_error("Invalid isotonic problem accepted");
}
Vector values(std::initializer_list<double> x) {
    Vector v(static_cast<Eigen::Index>(x.size()));
    Eigen::Index i=0;for(double a:x)v(i++)=a;return v;
}

using Sum=detail::QuadraticCostAccumulator;
Sum::Scaled finish(const Sum& s){Sum t=s;return t.finish_scaled();}
void equal_sum(const Sum& a,const Sum& b,const char* why) {
    const auto af=finish(a),bf=finish(b);
    require(af.fraction==bf.fraction&&af.exponent==bf.exponent,why);
}
void accumulator_merge() {
    // Exact independently serial accumulation, compared to independently
    // partitioned and reordered merge trees spanning wide exponents.
    std::mt19937 rng(31);
    std::vector<Sum> groups(37);
    Sum serial;
    for(int k=0;k<20000;++k) {
        const double a=std::scalbn(static_cast<double>(1+rng()%1023),static_cast<int>(rng()%1801)-900);
        const double b=std::scalbn(static_cast<double>(1+rng()%1023),static_cast<int>(rng()%1801)-900);
        const double sign=(rng()%2)?1.:-1.;
        serial.add(Sum::split(a),Sum::split(b),sign,false);
        groups[static_cast<std::size_t>(k)%groups.size()].add(Sum::split(a),Sum::split(b),sign,false);
    }
    Sum merged;
    for(const auto& g:groups)require(merged.merge(g),"Merge group");
    equal_sum(serial,merged,"Serial vs left-associated merge");
    std::shuffle(groups.begin(),groups.end(),rng);
    while(groups.size()>1) {
        const auto n=groups.size();
        require(groups[n-2].merge(groups[n-1]),"Tree merge group");
        groups.pop_back();
        std::shuffle(groups.begin(),groups.end(),rng);
    }
    equal_sum(serial,groups.front(),"Serial vs permuted merge tree");
    // All carries must propagate across words and huge positive/negative
    // magnitudes must cancel before rounding, retaining the tiny tail.
    const double huge=std::scalbn(1.,900),tiny=std::numeric_limits<double>::denorm_min();
    Sum a,b,expected;
    for(int k=0;k<10000;++k) {
        a.add(Sum::split(huge),Sum::split(huge),1.,false);
        b.add(Sum::split(huge),Sum::split(huge),-1.,false);
    }
    a.add(Sum::split(tiny),Sum::split(1.),1.,false);
    expected.add(Sum::split(tiny),Sum::split(1.),1.,false);
    require(a.merge(b),"Huge-cancellation merge");
    equal_sum(a,expected,"Merged huge cancellation preserves subnormal tail");
    require(a.merge(a),"Self merge");
    const auto doubled=finish(a);
    require(std::scalbn(doubled.fraction,doubled.exponent)==2.*tiny,"Self merge doubles exact value");
    // Artificial repeated self merges eventually exceed the fixed exact
    // storage range. The overflow check has to preserve the original.
    for(double sign:{1.,-1.}) {
        Sum s;
        const double top=std::numeric_limits<double>::max();
        s.add(Sum::split(top),Sum::split(top),sign*top,false);
        bool saturated=false;
        for(int k=0;k<1000;++k) {
            Sum before=s;
            if(!s.merge(s)) {
                equal_sum(s,before,"Overflow must preserve both accumulators");
                saturated=true;break;
            }
            const auto prior=finish(before),after=finish(s);
            require(prior.fraction==after.fraction&&prior.exponent+1==after.exponent,
                "Exact carry propagation through self-merges");
        }
        require(saturated,"Explicit checked overflow of fixed exact merge");
    }
}

// Independent max-min characterization x_i=max_(a<=i) min_(b>=i) mean(a,b).
// Direct interval means in long double, no PAVA or implementation helper.
Vector reference(const Vector& observations,const Vector& w,const IsotonicRegressionOptions& o) {
    const Vector y=o.increasing?observations:Vector(-observations);
    Vector z=Vector::Constant(y.size(),-std::numeric_limits<double>::infinity());
    std::vector<long double> means(static_cast<std::size_t>(y.size()));
    for(Eigen::Index a=0;a<y.size();++a) {
        long double n=0.,d=0.;
        for(Eigen::Index b=a;b<y.size();++b) {
            n+=static_cast<long double>(w(b))*y(b);d+=w(b);
            means[static_cast<std::size_t>(b)]=n/d;
        }
        long double suffix=std::numeric_limits<long double>::infinity();
        for(Eigen::Index i=y.size();i-- > a;) {
            suffix=std::min(suffix,means[static_cast<std::size_t>(i)]);
            z(i)=std::max(z(i),static_cast<double>(suffix));
        }
    }
    if(!o.increasing)z=-z;
    for(Eigen::Index i=0;i<z.size();++i)z(i)=std::clamp(z(i),o.lower_bound,o.upper_bound);
    return z;
}
long double objective(const Vector& x,const Vector& y,const Vector& w) {
    long double loss=0.;
    for(Eigen::Index i=0;i<x.size();++i){
        const long double e=static_cast<long double>(x(i))-y(i);
        loss+=static_cast<long double>(w(i))*e*e;
    }
    return loss;
}
void verify(const IsotonicRegressionResult& r,const Vector& y,const Vector& w,
            const IsotonicRegressionOptions& o) {
    require(r.complete()&&r.fitted.size()==y.size()&&r.fitted.allFinite()&&
        (r.fitted.array()>=o.lower_bound).all()&&(r.fitted.array()<=o.upper_bound).all(),
        "Feasible successful isotonic fit");
    Eigen::Index begin=0;
    for(const auto& b:r.blocks) {
        require(b.begin==begin&&b.end>b.begin&&b.end<=y.size()&&
            (r.fitted.segment(b.begin,b.end-b.begin).array()==b.level).all(),
            "Exact contiguous represented block coverage");
        if(begin>0)require(r.fitted(begin-1)!=b.level,"Maximal constant blocks");
        begin=b.end;
    }
    require(begin==y.size(),"Complete block coverage");
    const Vector x=o.increasing?r.fitted:Vector(-r.fitted);
    const Vector observations=o.increasing?y:Vector(-y);
    const double lo=o.increasing?o.lower_bound:-o.upper_bound,hi=o.increasing?o.upper_bound:-o.lower_bound;
    for(Eigen::Index i=1;i<x.size();++i)require(x(i)>=x(i-1),"Exact monotone inequality");
    if(lo!=hi)for(const auto& b:r.blocks) {
        // Independent local KKT checks in ordinary range. Full sums checked
        // in both directions for interior levels.
        const long double c=x(b.begin);
        for(bool prefix:{true,false}) {
            if((prefix&&c==lo)||(!prefix&&c==hi))continue;
            long double g=0.,sumw=0.,scale=std::abs(c);
            for(Eigen::Index k=0;k<b.end-b.begin;++k) {
                const Eigen::Index i=prefix?b.begin+k:b.end-1-k;
                sumw+=w(i);g+=static_cast<long double>(w(i))*(c-observations(i));
                scale=std::max(scale,std::abs(static_cast<long double>(observations(i))));
                const long double v=(prefix?g:-g)/sumw;
                const long double bound=o.absolute_tolerance+o.relative_tolerance*scale;
                require(v<=bound+2e-18L*scale,"Independent weighted directional KKT");
            }
        }
    }
    if(std::isfinite(r.weighted_residual_norm)) {
        const long double norm=std::sqrt(objective(r.fitted,y,w));
        require(std::abs(static_cast<long double>(r.weighted_residual_norm)-norm)<=
            2e-14L*std::max(1.L,norm),"Independent weighted residual norm");
    }
}
void analytical() {
    Vector y=values({3.,1.,2.,4.}),w=values({1.,3.,1.,2.});
    IsotonicRegressionOptions o;
    auto r=solve_isotonic_regression(y,w,o);
    verify(r,y,w,o);
    require((r.fitted-values({1.5,1.5,2.,4.})).isZero(0.)&&r.blocks.size()==3,
        "Exact weighted adjacent pooling");
    o.lower_bound=1.75;o.upper_bound=3.;
    r=solve_isotonic_regression(y,w,o);verify(r,y,w,o);
    require((r.fitted-values({1.75,1.75,2.,3.})).isZero(0.),"Common range clamping");
    o.increasing=false;o.lower_bound=-3.;o.upper_bound=-1.75;
    r=solve_isotonic_regression(-y,w,o);verify(r,-y,w,o);
    require((r.fitted-values({-1.75,-1.75,-2.,-3.})).isZero(0.),"Decreasing and clipped fit");
    o={};o.lower_bound=o.upper_bound=.125;
    r=solve_isotonic_regression(y,w,o);verify(r,y,w,o);
    require((r.fitted-Vector::Constant(4,.125)).isZero(0.)&&r.blocks.size()==1,
        "Fixed common bound is the only feasible fit");
    o={};
    r=solve_isotonic_regression(values({1.,1.,2.,2.,3.}));
    require(r.complete()&&r.blocks.size()==3&&r.weighted_residual_norm==0.&&r.scaled_merges==0,
        "Tied equal data produce maximal blocks without arbitrary merging tolerance");
    // A genuinely nonrepresentable exact solution cannot satisfy a zero
    // physical KKT tolerance merely because the displayed mean rounds.
    o.absolute_tolerance=0.;o.relative_tolerance=0.;
    r=solve_isotonic_regression(values({1.,0.,0.}),{},o);
    require(!r.complete()&&r.status==NumericalStatus::tolerance_not_met&&
        r.fitted.size()==3&&r.used_exact_fallback&&r.maximum_directional_violation>0.,
        "Strict exact certificate rejects unrepresentable mean");
    r=solve_isotonic_regression(values({2.,0.}),{},o);
    require(r.complete()&&r.fitted(0)==1.&&r.fitted(1)==1.,
        "Representable exact mean passes zero tolerance");
}
void extreme() {
    const double huge=std::scalbn(1.,900),tiny=std::numeric_limits<double>::denorm_min();
    auto r=solve_isotonic_regression(values({huge,1.,-huge}));
    require(r.complete()&&r.used_exact_fallback&&r.used_exact_blocks&&
        (r.fitted-Vector::Constant(3,1./3.)).cwiseAbs().maxCoeff()<1e-16,
        "Extreme cancellation preserves exact weighted numerator tail");
    r=solve_isotonic_regression(values({huge,1.,-huge}),Vector::Constant(3,huge));
    require(r.complete()&&r.used_exact_blocks&&
        (r.fitted-Vector::Constant(3,1./3.)).cwiseAbs().maxCoeff()<1e-16&&
        std::isinf(r.weighted_residual_norm),
        "Weight sum and weighted products exceed range; finite exact fit, unrepresentable norm");
    const double h=std::scalbn(1.,600);
    r=solve_isotonic_regression(values({h,-h}));
    require(r.complete()&&r.fitted.isZero(0.)&&
        std::abs(r.weighted_residual_norm/h-std::sqrt(2.))<1e-15,
        "Overflowing squared loss with representable norm");
    const double top=std::numeric_limits<double>::max();
    r=solve_isotonic_regression(values({top,-top}),values({top,top}));
    require(r.complete()&&r.fitted.isZero(0.)&&std::isinf(r.weighted_residual_norm),
        "Maximum finite physical values and weights cancel exactly");
    IsotonicRegressionOptions o;o.absolute_tolerance=tiny;o.relative_tolerance=0.;
    r=solve_isotonic_regression(values({2.*tiny,tiny}),values({tiny,tiny}),o);
    require(r.complete()&&r.fitted(0)==2.*tiny&&r.fitted(1)==2.*tiny,
        "Underflowing raw weighted products retain correctly rounded subnormal level");
    o.absolute_tolerance=0.;
    r=solve_isotonic_regression(values({2.*tiny,tiny}),values({tiny,tiny}),o);
    require(!r.complete()&&r.status==NumericalStatus::tolerance_not_met,
        "Subnormal product exact zero tolerance cannot be falsely satisfied");
    r=solve_isotonic_regression(values({1.,-1.}),values({huge,std::scalbn(1.,-900)}));
    require(r.complete()&&r.fitted(0)==1.&&r.fitted(1)==1.&&r.weighted_residual_norm>0.,
        "Weights 1800 exponents apart retain physically relevant residual norm");
}
void exact_residual_compression() {
    const int prior=std::fegetround();
    struct Restore {int mode;~Restore(){std::fesetround(mode);}} restore{prior};
    const double tiny=std::numeric_limits<double>::denorm_min();
    const double top=std::numeric_limits<double>::max();
    const double previous=std::nextafter(top,0.);
    for(int mode:{FE_TONEAREST,FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}) {
        require(std::fesetround(mode)==0,"Supported floating-point rounding mode");
        // A fixed bound isolates the exact residual diagnostic from pooling.
        // Include tiny exact differences, zero, true factor-two boundary,
        // excessive ratio (must not use a rounded subnormal half-test),
        // both signs, a large exact difference and an overflowing difference.
        for(double sign:{1.,-1.}) {
            const auto fixed=[&](double x,double y,double w) {
                IsotonicRegressionOptions o;o.lower_bound=o.upper_bound=x;
                const auto r=solve_isotonic_regression(values({y}),values({w}),o);
                require(r.complete()&&r.fitted.size()==1&&r.fitted(0)==x&&
                        r.maximum_directional_violation==0.,"Fixed feasible residual fixture");
                return r.weighted_residual_norm;
            };
            require(fixed(sign*2.*tiny,sign*tiny,1.)==tiny&&
                    fixed(sign*tiny,0.,1.)==tiny&&
                    fixed(sign*3.*tiny,sign*tiny,1.)==2.*tiny&&
                    fixed(sign*tiny,sign*tiny,1.)==0.,
                    "Exact tiny residual, zero and ratio boundary");
            require(fixed(sign*top,sign*previous,std::scalbn(1.,-1000))==std::scalbn(1.,471),
                    "Exact nearby maximum weighted residual with overflowing square");
            const double opposite=fixed(sign*top,-sign*top,tiny);
            require(std::isfinite(opposite)&&opposite>std::scalbn(1.,487)&&opposite<=std::scalbn(1.,488),
                    "Expanded opposite maximum residual retains finite norm");
        }
        // The exact mean is a midpoint, so either neighboring represented
        // fit has full-block directional violation exactly half an ULP.
        // Strict adjacent tolerance comparisons must preserve the physical
        // inequality, not only a rounded displayed difference quotient.
        const double half_ulp=std::scalbn(1.,-53);
        for(bool inc:{true,false})for(bool force:{false,true}) {
            const double sign=inc?1.:-1.;
            const Vector y=values({sign*std::nextafter(1.,2.),sign});
            IsotonicRegressionOptions o;o.increasing=inc;o.force_exact_block_sums=force;
            o.relative_tolerance=0.;
            for(double bound:{std::nextafter(half_ulp,0.),half_ulp,std::nextafter(half_ulp,1.)}) {
                o.absolute_tolerance=bound;
                const auto r=solve_isotonic_regression(y,{},o);
                require(r.fitted.size()==2&&r.fitted(0)==r.fitted(1)&&
                        r.maximum_directional_violation==half_ulp&&
                        r.complete()==(bound>=half_ulp),"Physical strict adjacent threshold and true tie");
            }
        }
    }
}
void invalid_options() {
    Vector y=values({1.,0.}),w=Vector::Ones(2);
    IsotonicRegressionOptions o;
    invalid([&]{solve_isotonic_regression(Vector{},w,o);});
    invalid([&]{solve_isotonic_regression(y,Vector::Zero(2),o);});
    invalid([&]{solve_isotonic_regression(y,values({1.,-1.}),o);});
    invalid([&]{solve_isotonic_regression(y,values({1.}),o);});
    invalid([&]{solve_isotonic_regression(values({0.,std::numeric_limits<double>::infinity()}),w,o);});
    invalid([&]{solve_isotonic_regression(y,values({1.,std::numeric_limits<double>::quiet_NaN()}),o);});
    o.lower_bound=1.;o.upper_bound=0.;invalid([&]{solve_isotonic_regression(y,w,o);});
    o={};o.lower_bound=std::numeric_limits<double>::infinity();invalid([&]{solve_isotonic_regression(y,w,o);});
    o={};o.relative_tolerance=1.;invalid([&]{solve_isotonic_regression(y,w,o);});
    o={};o.absolute_tolerance=-1.;invalid([&]{solve_isotonic_regression(y,w,o);});
}
void planted_family() {
    std::mt19937 rng(647);
    for(int k=0;k<128;++k) {
        const Eigen::Index blocks=2+k%8;
        const Eigen::Index length=2+(k/8)%6;
        Vector y(blocks*length),w(y.size()),target(y.size());
        for(Eigen::Index b=0;b<blocks;++b) {
            const double level=-3.+2.*b;
            double prior=0.;
            for(Eigen::Index j=0;j<length;++j) {
                const Eigen::Index i=b*length+j;
                const double next=j==length-1?0.:-static_cast<double>(1+rng()%8);
                const double g=next-prior;prior=next;
                w(i)=std::scalbn(1.,static_cast<int>(rng()%7)-3);
                y(i)=level-g/w(i);target(i)=level;
            }
        }
        IsotonicRegressionOptions o;
        if(k%2){o.lower_bound=-.75;o.upper_bound=2.25;}
        if(k%3==0) {
            y=-y;target=-target;o.increasing=false;
            const double lo=o.lower_bound;o.lower_bound=-o.upper_bound;o.upper_bound=-lo;
        }
        for(Eigen::Index i=0;i<target.size();++i)
            target(i)=std::clamp(target(i),o.lower_bound,o.upper_bound);
        for(bool exact:{false,true}) {
            o.force_exact_block_sums=exact;
            const auto r=solve_isotonic_regression(y,w,o);
            verify(r,y,w,o);
            require((r.fitted-target).cwiseAbs().maxCoeff()<1e-14,
                "Planted KKT exact monotone block solution");
        }
    }
}
void oracle_family() {
    std::mt19937 rng(118);
    std::uniform_real_distribution<double> ydist(-4.,5.),wdist(.1,5.);
    double worst=0.,worst_exact=0.,worst_kkt=0.;
    long double gap=0.;std::size_t fallback=0;
    for(int k=0;k<192;++k) {
        const Eigen::Index n=1+k%26;
        Vector y(n),w(n);
        for(Eigen::Index i=0;i<n;++i){y(i)=ydist(rng);w(i)=wdist(rng);}
        IsotonicRegressionOptions o;o.increasing=k%2==0;
        if(k%3==0){o.lower_bound=-1.;o.upper_bound=2.;}
        const Vector expected=reference(y,w,o);
        const auto a=solve_isotonic_regression(y,w,o);verify(a,y,w,o);
        o.force_exact_block_sums=true;
        const auto b=solve_isotonic_regression(y,w,o);verify(b,y,w,o);
        const double ea=(a.fitted-expected).cwiseAbs().maxCoeff(),
                     eb=(b.fitted-expected).cwiseAbs().maxCoeff();
        require(ea<=4e-14&&eb<=4e-14,"Independent max-min weighted isotonic formula");
        const auto reference_loss=objective(expected,y,w);
        const auto expected_gap=std::abs(objective(a.fitted,y,w)-reference_loss);
        require(expected_gap<=5e-14L*std::max(1.L,reference_loss),"Independent objective agreement");
        worst=std::max(worst,ea);worst_exact=std::max(worst_exact,eb);
        gap=std::max(gap,expected_gap);
        worst_kkt=std::max(worst_kkt,a.maximum_directional_violation);
        fallback+=a.used_exact_fallback;
    }
    std::cout<<"192 max-min references: max error "<<worst<<" exact "<<worst_exact
        <<" objective gap "<<static_cast<double>(gap)<<" max directional violation "<<worst_kkt
        <<" guarded fallback "<<fallback<<'\n';
}
// Optional standard-input probe for the independent Python Fraction oracle.
// Hexadecimal binary64 text preserves every input and output exactly.
int rational_reference_probe() {
    int cases=0;
    if(!(std::cin>>cases)||cases<0)return 1;
    const auto get=[](){std::string t;std::cin>>t;return std::strtod(t.c_str(),nullptr);};
    for(int k=0;k<cases;++k) {
        Eigen::Index n;int inc;
        if(!(std::cin>>n>>inc)||n<=0)return 1;
        IsotonicRegressionOptions o;o.increasing=inc!=0;
        o.lower_bound=get();o.upper_bound=get();
        Vector y(n),w(n);for(Eigen::Index i=0;i<n;++i)y(i)=get();
        for(Eigen::Index i=0;i<n;++i)w(i)=get();
        if(!std::cin)return 1;
        const auto a=solve_isotonic_regression(y,w,o);
        o.force_exact_block_sums=true;
        const auto b=solve_isotonic_regression(y,w,o);
        if(a.fitted.size()!=n||b.fitted.size()!=n)return 1;
        std::cout<<static_cast<int>(a.status)<<' '<<static_cast<int>(b.status)<<' '
            <<a.used_exact_fallback<<' '<<std::hexfloat;
        for(Eigen::Index i=0;i<n;++i)std::cout<<a.fitted(i)<<' ';
        for(Eigen::Index i=0;i<n;++i)std::cout<<b.fitted(i)<<' ';
        std::cout<<'\n';
    }
    return 0;
}
}
int main(int argc,char** argv) {
    if(argc==2&&std::string(argv[1])=="--rational-reference")return rational_reference_probe();
    accumulator_merge();analytical();extreme();exact_residual_compression();invalid_options();planted_family();oracle_family();
}
