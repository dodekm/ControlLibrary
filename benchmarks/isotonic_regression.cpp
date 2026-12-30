#include <control_library/isotonic_regression.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace control_library;

// Independent max-min formula; two scans of all intervals, not a pooling
// implementation. Long-double direct interval sums for ordinary test data.
Vector reference(const Vector& y,const Vector& w,const IsotonicRegressionOptions& o) {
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
    for(Eigen::Index i=0;i<z.size();++i)z(i)=std::clamp(z(i),o.lower_bound,o.upper_bound);
    return z;
}
long double objective(const Vector& x,const Vector& y,const Vector& w) {
    long double loss=0.;
    for(Eigen::Index i=0;i<x.size();++i) {
        const long double e=static_cast<long double>(x(i))-y(i);
        loss+=static_cast<long double>(w(i))*e*e;
    }
    return loss;
}

int main() {
    constexpr Eigen::Index n=8192;
    Vector y(n),w(n);
    for(Eigen::Index i=0;i<n;++i) {
        const double t=static_cast<double>(i);
        y(i)=-3.+8.*t/static_cast<double>(n-1)+.35*std::sin(.831*t)+.18*std::cos(.133*t);
        w(i)=.5+.17*static_cast<double>(1+i%19);
    }
    IsotonicRegressionOptions o;o.lower_bound=-2.9;o.upper_bound=4.8;
    const auto expected=reference(y,w,o);
    const long double loss=objective(expected,y,w);
    const auto run=[&](bool exact) {
        auto opts=o;opts.force_exact_block_sums=exact;
        const auto result=solve_isotonic_regression(y,w,opts);
        if(!result.complete()||result.fitted.size()!=n||
            (result.fitted-expected).cwiseAbs().maxCoeff()>1e-12||
            std::abs(objective(result.fitted,y,w)-loss)>1e-12L*std::max(1.L,loss))
            throw std::runtime_error("Mismatched isotonic reference objective or level");
        return result;
    };
    const auto a=run(false),b=run(true);
    constexpr int batches=7,repeats=3;
    std::vector<double> fast,exact,oracle;
    const auto time=[&](int mode) {
        const auto begin=std::chrono::steady_clock::now();
        for(int repeat=0;repeat<repeats;++repeat) {
            if(mode==2) {
                const auto ref=reference(y,w,o);
                if((ref-expected).cwiseAbs().maxCoeff()!=0.)
                    throw std::runtime_error("Reference changed");
            } else run(mode==1);
        }
        return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count()/repeats;
    };
    for(int k=0;k<batches;++k) {
        if(k%2==0){fast.push_back(time(0));exact.push_back(time(1));oracle.push_back(time(2));}
        else {oracle.push_back(time(2));exact.push_back(time(1));fast.push_back(time(0));}
    }
    std::sort(fast.begin(),fast.end());std::sort(exact.begin(),exact.end());std::sort(oracle.begin(),oracle.end());
    std::cout<<std::setprecision(12)
        <<"Scaled PAVA ms "<<fast[batches/2]<<" exact PAVA ms "<<exact[batches/2]
        <<" independent max-min ms "<<oracle[batches/2]<<" reference ratio "<<oracle[batches/2]/fast[batches/2]<<'\n'
        <<"fit error "<<(a.fitted-expected).cwiseAbs().maxCoeff()
        <<" exact error "<<(b.fitted-expected).cwiseAbs().maxCoeff()
        <<" objective difference "<<static_cast<double>(std::abs(objective(a.fitted,y,w)-loss))
        <<" objective "<<static_cast<double>(loss)
        <<" scaled merges "<<a.scaled_merges<<" exact merges "<<b.exact_merges
        <<" scaled fallback "<<a.used_exact_fallback<<" blocks "<<a.blocks.size()
        <<" KKT "<<a.maximum_directional_violation<<'\n';
}
