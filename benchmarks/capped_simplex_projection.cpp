#include <control_library/capped_simplex_projection.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace control_library;

// Independent ordinary-range long-double bisection on the scalar KKT
// multiplier, without using sorted breakpoints, sweep or implementation
// helpers. The benchmark also verifies the solver's actual certificates.
Vector reference(const Vector& v,double mass,const Vector& w,const Vector& lo,const Vector& hi) {
    long double a=std::numeric_limits<long double>::infinity(),
                b=-std::numeric_limits<long double>::infinity();
    for(Eigen::Index i=0;i<v.size();++i) {
        a=std::min(a,static_cast<long double>(w(i))*(static_cast<long double>(v(i))-hi(i)));
        b=std::max(b,static_cast<long double>(w(i))*(static_cast<long double>(v(i))-lo(i)));
    }
    for(int k=0;k<110;++k) {
        const long double m=(a+b)/2.;
        if(m==a||m==b)break;
        long double total=0.;
        for(Eigen::Index i=0;i<v.size();++i)
            total+=std::clamp(static_cast<long double>(v(i))-m/w(i),
                static_cast<long double>(lo(i)),static_cast<long double>(hi(i)));
        if(total>mass)a=m;else b=m;
    }
    Vector x(v.size());
    const long double lambda=(a+b)/2.;
    for(Eigen::Index i=0;i<x.size();++i)x(i)=static_cast<double>(std::clamp(
        static_cast<long double>(v(i))-lambda/w(i),static_cast<long double>(lo(i)),static_cast<long double>(hi(i))));
    return x;
}
long double objective(const Vector& x,const Vector& v,const Vector& w) {
    long double sum=0.;
    for(Eigen::Index i=0;i<x.size();++i){
        const long double e=static_cast<long double>(x(i))-v(i);
        sum+=static_cast<long double>(w(i))*e*e;
    }
    return sum;
}
int main() {
    constexpr Eigen::Index n=16384;
    Vector v(n),w(n),lo(n),hi(n);
    const double mass=.38*n;
    for(Eigen::Index i=0;i<n;++i) {
        const double t=static_cast<double>(i);
        v(i)=.4+.8*std::sin(.041*t)+.3*std::cos(.18*t);
        w(i)=.2+.13*(1+i%29);lo(i)=.002*(i%13);hi(i)=.6+.02*(i%23);
    }
    const Vector expected=reference(v,mass,w,lo,hi);
    const long double loss=objective(expected,v,w);
    const auto run=[&](bool direct) {
        CappedSimplexProjectionOptions o;o.force_direct_search=direct;
        auto r=project_weighted_capped_simplex(v,mass,w,lo,hi,o);
        if(!r.complete()||!r.mass_met||!r.stationarity_met||
            (r.projection-expected).cwiseAbs().maxCoeff()>1e-11||
            std::abs(objective(r.projection,v,w)-loss)>2e-12L*std::max(1.L,loss))
            throw std::runtime_error("Mismatched capped simplex reference");
        return r;
    };
    const auto a=run(false),b=run(true);
    constexpr int batches=7,repeats=3;
    std::vector<double> sweep,direct,ref;
    const auto time=[&](int mode) {
        const auto begin=std::chrono::steady_clock::now();
        for(int repeat=0;repeat<repeats;++repeat) {
            if(mode==2) {
                const Vector q=reference(v,mass,w,lo,hi);
                if((q-expected).cwiseAbs().maxCoeff()!=0.)throw std::runtime_error("Reference changed");
            } else run(mode==1);
        }
        return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count()/repeats;
    };
    for(int k=0;k<batches;++k) {
        if(k%2==0){sweep.push_back(time(0));direct.push_back(time(1));ref.push_back(time(2));}
        else {ref.push_back(time(2));direct.push_back(time(1));sweep.push_back(time(0));}
    }
    std::sort(sweep.begin(),sweep.end());std::sort(direct.begin(),direct.end());std::sort(ref.begin(),ref.end());
    std::cout<<std::setprecision(12)
        <<"Sweep ms "<<sweep[batches/2]<<" direct ms "<<direct[batches/2]
        <<" independent bisection ms "<<ref[batches/2]<<" direct ratio "<<direct[batches/2]/sweep[batches/2]<<'\n'
        <<"fit error "<<(a.projection-expected).cwiseAbs().maxCoeff()
        <<" direct error "<<(b.projection-expected).cwiseAbs().maxCoeff()
        <<" sweep vs direct "<<(a.projection-b.projection).cwiseAbs().maxCoeff()
        <<" objective "<<static_cast<double>(loss)
        <<" objective gap "<<static_cast<double>(std::abs(objective(a.projection,v,w)-loss))
        <<" mass residual "<<a.mass_residual
        <<" sweep intervals "<<a.sweep_intervals<<" direct anchor evaluations "<<b.direct_evaluations
        <<" direct exact "<<b.direct_exact_evaluations<<" fast stationarity "<<a.used_fast_stationarity<<'/'<<b.used_fast_stationarity
        <<" groups "<<a.breakpoint_groups<<" fallback "<<a.used_direct_fallback
        <<" attempts "<<a.attempted_intervals<<'/'<<b.attempted_intervals<<'\n';
}
