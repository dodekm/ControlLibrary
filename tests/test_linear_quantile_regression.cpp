#include <control_library/linear_quantile_regression.hpp>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace control_library;
namespace {
const double inf=std::numeric_limits<double>::infinity(),eps=std::numeric_limits<double>::epsilon();
void check(bool yes,const char* what){if(!yes)throw std::runtime_error(what);}
void near(double got,double want,double tol,const char* what){
    if(!std::isfinite(got)||std::abs(got-want)>tol*(1.+std::abs(want))){
        std::cerr<<what<<" actual="<<got<<" expected="<<want<<'\n';throw std::runtime_error(what);}
}
void relative(double got,double want,double tol,const char* what){
    if(!std::isfinite(got)||std::abs(got-want)>tol*std::abs(want)){
        std::cerr<<what<<" actual="<<got<<" expected="<<want<<'\n';throw std::runtime_error(what);}
}
long double objective(const Matrix& A,const Vector& b,const Vector& w,const Vector& x,double tau){
    long double loss=0.;for(Eigen::Index i=0;i<A.rows();++i){long double r=b(i);
        for(Eigen::Index j=0;j<A.cols();++j)r-=static_cast<long double>(A(i,j))*x(j);
        loss+=static_cast<long double>(w(i))*(r>=0.?tau*r:(static_cast<long double>(tau)-1.L)*r);}
    return loss;
}
// Independent small LP oracle: enumerate all intersections of p original
// residual hyperplanes (full rank); a bounded convex piecewise-linear
// optimum has a vertex for these nonsingular positive-weight fixtures.
long double vertex_oracle(const Matrix& A,const Vector& b,const Vector& w,double tau){
    const Eigen::Index p=A.cols(),n=A.rows();long double best=std::numeric_limits<long double>::infinity();
    std::vector<Eigen::Index> ids(static_cast<std::size_t>(p));
    const auto visit=[&](auto&& self,Eigen::Index depth,Eigen::Index start)->void{
        if(depth==p){
            Matrix M(p,p);Vector rhs(p);for(Eigen::Index j=0;j<p;++j){M.row(j)=A.row(ids[j]);rhs(j)=b(ids[j]);}
            Eigen::FullPivLU<Matrix> lu(M);if(lu.rank()!=p)return;
            const Vector x=lu.solve(rhs);if(x.allFinite())best=std::min(best,objective(A,b,w,x,tau));return;
        }
        for(Eigen::Index j=start;j<=n-(p-depth);++j){ids[depth]=j;self(self,depth+1,j+1);}
    };
    visit(visit,0,0);return best;
}
void scalar(){
    Matrix A=Matrix::Ones(4,1);Vector b(4);b<<0.,1.,2.,3.;
    auto r=linear_quantile_regression(A,b,{.5,.1,.75,.9,.5});
    check(r.complete()&&r.scalar_sorts==1&&r.decompositions==0&&r.total_iterations==0&&r.numerical_rank==1,"scalar order reuse");
    check(r.points[0].coefficients(0)==1.&&r.points[1].coefficients(0)==0.&&r.points[2].coefficients(0)==2.&&
        r.points[3].coefficients(0)==3.&&r.points[4].coefficients(0)==1.,"exact finite sample lower tie choices");
    near(r.points[0].loss.value,2.,0.,"median check loss");check(r.points[0].fenchel_gap.value==0.,"exact scalar gap");
    QuantileRegressionOptions o;o.weights.resize(3);o.weights<<1.,2.,1.;A.resize(3,1);A<<2.,-1.,1.;b.resize(3);b<<2.,-3.,5.;
    r=linear_quantile_regression(A,b,{.25},o);check(r.complete()&&r.points[0].coefficients(0)==3.,"mixed-sign weighted quantile");
    near(r.points[0].loss.value,3.5,2e-15,"mixed scalar loss");
    A<<2.,4.,-2.;b<<1.,2.,-1.;r=linear_quantile_regression(A,b,{.1,.5,.9},o);
    check(r.complete(),"exact coincident breakpoints");for(const auto& q:r.points)check(q.coefficients(0)==.5&&q.loss.value==0.,"exact ratio ties");
    // Distinct exact ratios that round to the same binary64 quotient:
    // row 1 is mathematically lower. Exact order determines opposite dual
    // endpoints even though the displayed coefficient is identical.
    A.resize(2,1);A<<3.,3.;b.resize(2);b<<1.,std::nextafter(1.,0.);o={};
    r=linear_quantile_regression(A,b,{.5},o);
    check(r.complete()&&r.points[0].coefficients(0)==1./3.&&
        r.points[0].normalized_dual(0)>0.&&r.points[0].normalized_dual(1)<0.,"rounded-equal ratio order is exact");
    // The exact signed cross products differ but both round to one:
    // (1+2^-52)(1-2^-53)-1 = 2^-53-2^-105 > 0.
    // Equal derivative jumps make the median choose the lower breakpoint;
    // both displayed quotients round to next(1), so test the dual signs too.
    const double lower_a=std::nextafter(1.,0.),upper_b=std::nextafter(1.,2.);
    for(const double scale:{0x1p-500,1.,0x1p500})
        for(const bool strict:{false,true})
            for(const bool negative:{false,true})
                for(const bool permute:{false,true})
                    for(const bool opposite:{false,true}){
                        const Eigen::Index hi=permute?1:0,lo=1-hi;
                        A(hi,0)=scale;A(lo,0)=scale*lower_a;
                        b(hi)=scale*(strict?std::nextafter(upper_b,2.):upper_b);b(lo)=scale;
                        if(negative)b=-b;
                        if(opposite){A(lo,0)=-A(lo,0);b(lo)=-b(lo);}
                        o.weights.resize(2);o.weights(hi)=lower_a;o.weights(lo)=1.;
                        r=linear_quantile_regression(A,b,{.5},o);
                        const auto& q=r.points[0];
                        const Eigen::Index first=negative?hi:lo,last=1-first;
                        const double expected=negative?-(strict?std::nextafter(upper_b,2.):upper_b):upper_b;
                        check(r.complete()&&r.scalar_sorts==1&&r.decompositions==0&&r.total_iterations==0&&
                            q.coefficients(0)==expected&&A(first,0)*q.normalized_dual(first)<0.&&
                            A(last,0)*q.normalized_dual(last)>0.,"strict rounded sign and rounded-product alias preserve exact scalar order");
                    }
    // Huge opposing weights hide a unit in the rounded total; the exact
    // cumulative slope selects the middle observation, not the lower tie.
    A=Matrix::Ones(3,1);b.resize(3);b<<0.,1.,2.;o.weights.resize(3);o.weights<<0x1p800,1.,0x1p800;
    r=linear_quantile_regression(A,b,{.5},o);
    check(r.complete()&&r.points[0].coefficients(0)==1.,"exact hidden weight slope tail");
    // Huge weights and constants that exceed ordinary reported loss range
    // must not change the variable fit or its convergence tolerance.
    A.resize(5,1);A<<1.,1.,1.,0.,1.;b.resize(5);b<<1.,2.,3.,0x1p800,-0x1p800;
    o.weights.resize(5);o.weights<<1.,1.,1.,0x1p800,0.;
    r=linear_quantile_regression(A,b,{.5},o);
    check(r.complete()&&r.constant_rows==1&&r.zero_weight_rows==1&&r.variable_rows.size()==3&&r.points[0].coefficients(0)==2.,"constant and zero-weight exclusion");
    check(r.points[0].loss.value==inf&&r.points[0].loss.fraction>0.&&r.points[0].loss.exponent>1500,"constant scaled loss");
    check(r.points[0].variable_loss.value==1.&&r.points[0].fenchel_gap.value==0.,"variable objective unaffected");
    // Both signs of extreme coefficient units, exact weighted median.
    A=Matrix::Constant(3,1,0x1p-900);b.resize(3);b<<1.,2.,3.;o={};
    r=linear_quantile_regression(A,b,{.5});check(r.complete(),"large scalar coefficient range");
    relative(r.points[0].coefficients(0),0x1p901,0.,"large scalar median");
    A.setConstant(0x1p900);r=linear_quantile_regression(A,b,{.5});
    check(r.complete(),"small scalar coefficient range");relative(r.points[0].coefficients(0),0x1p-899,0.,"small scalar median");
    A.setOnes();r=linear_quantile_regression(A,b,{0x1p-1000});
    check(r.complete()&&r.points[0].coefficients(0)==1.,"small positive quantile");
    r=linear_quantile_regression(A,b,{std::numeric_limits<double>::denorm_min()});
    check(!r.complete()&&r.points[0].status==NumericalStatus::numerical_failure,"unrepresentable inward endpoint not success");
}
void randomized(){
    std::mt19937_64 gen(0x29ea8);std::normal_distribution<double> normal(0.,1.);
    const std::vector<double> grid={.15,.35,.5,.65,.85};
    std::size_t references=0,total_iterations=0,polished=0,polish_attempts=0,paired_polished_iterations=0,paired_unpolished_iterations=0;double max_loss=0.,max_gap=0.,max_score=0.;
    for(int trial=0;trial<40;++trial){
        const Eigen::Index p=trial%3==0?3:2,n=7+trial%4;
        Matrix A(n,p);Vector b(n);QuantileRegressionOptions o;o.weights.resize(n);
        for(Eigen::Index i=0;i<A.size();++i)A.data()[i]=normal(gen);
        for(Eigen::Index i=0;i<n;++i){A(i,0)=1.;b(i)=normal(gen)*2.+.3; o.weights(i)=.5+std::abs(normal(gen));}
        const auto r=linear_quantile_regression(A,b,grid,o);
        if(!r.complete()){
            for(const auto& q:r.points)if(!q.complete())std::cerr<<"trial="<<trial<<" tau="<<q.quantile<<" iter="<<q.iterations<<" gap="<<q.fenchel_gap.value<<" score="<<q.original_score<<" "<<q.message<<'\n';
            throw std::runtime_error("random quantile path incomplete");
        }
        check(r.decompositions==1&&r.numerical_rank==p&&r.points_attempted==grid.size(),"random actual SVD/rank work");
        if(trial<12){
            auto plain=o;plain.maximum_polish_attempts=0;
            const auto baseline=linear_quantile_regression(A,b,grid,plain);
            check(baseline.complete()&&baseline.total_polish_attempts==0,"unpolished reference path completed");
            for(std::size_t k=0;k<grid.size();++k)near(r.points[k].loss.value,baseline.points[k].loss.value,3e-6,"polish/no-polish objective agreement");
            paired_polished_iterations+=r.total_iterations;paired_unpolished_iterations+=baseline.total_iterations;
        }
        polish_attempts+=r.total_polish_attempts;
        for(std::size_t k=0;k<grid.size();++k){
            const auto& q=r.points[k];const double oracle=static_cast<double>(vertex_oracle(A,b,o.weights,grid[k]));
            const double actual=static_cast<double>(objective(A,b,o.weights,q.coefficients,grid[k]));
            near(q.loss.value,actual,2e-12,"reference weighted check loss at actual coefficients");
            near(actual,oracle,3e-6,"independent LP vertex optimum");
            max_loss=std::max(max_loss,std::abs(actual-oracle));max_gap=std::max(max_gap,q.fenchel_gap.value);max_score=std::max(max_score,q.original_score);
            // Independent original-weight dual box and approximate score,
            // not inferred from primal solver status.
            Vector physical_dual(n);for(Eigen::Index i=0;i<n;++i){const auto j=r.variable_rows[i];const double z=std::scalbn(q.normalized_dual(i),r.weight_binary_exponent);
                physical_dual(j)=z;const long double w=o.weights(j),tau=grid[k];
                check(static_cast<long double>(z)<=w*tau&&static_cast<long double>(z)>=w*(tau-1.L),"original representation dual box");}
            const Vector score=A.transpose()*physical_dual;const Vector bound=A.cwiseAbs().transpose()*o.weights;
            for(Eigen::Index j=0;j<p;++j)check(std::abs(score(j))<=2e-6*(1.+bound(j)),"reference dual score");
            check(q.dual_box_violation==0.&&q.fenchel_gap.value>=0.,"positive Fenchel gap and dual box");
            ++references;total_iterations+=q.iterations;polished+=q.polished?1U:0U;
        }
    }
    std::cout<<"independent LP vertex references="<<references<<" max_objective_error="<<max_loss<<" max_gap="<<max_gap<<" max_original_score="<<max_score<<" actual_iterations="<<total_iterations<<" polished="<<polished<<" actual_polish_attempts="<<polish_attempts<<" paired_polished_iterations="<<paired_polished_iterations<<" paired_unpolished_iterations="<<paired_unpolished_iterations<<'\n';
    check(polished>0&&paired_polished_iterations<paired_unpolished_iterations,"bounded polish improves selected independent fixture work");
}
// Fixed original binary64 values from the previously nonconvergent
// warm-path witness; deliberately independent of STL random distributions.
// The active rows below yield an independently verified primal-dual LP vertex.
void warm_stress(){
    constexpr Eigen::Index n=96,p=5;
    const double fixture[n][p+2]={
        {0x1p+0, -0x1.d82949f031f16p-1, 0x1.be43c5784c719p-5, -0x1.614305192c216p+0, 0x1.ff8743efcd8dfp-2, -0x1.b1aeff9e90ce7p-3, 0x1.8826424a205b3p-1},
        {0x1p+0, 0x1.5266859335ccep-1, 0x1.febdc955ad705p-1, -0x1.8666a080f61f1p-1, 0x1.733c2e5d0d726p+0, -0x1.eff0e7b92b29ap-1, 0x1.7f66c0ee7f222p+0},
        {0x1p+0, 0x1.3062e8d5046dfp-2, 0x1.de404f2fd5b4cp-1, 0x1.1ad11f6c1813bp-2, 0x1.a987a30338093p-3, -0x1.033bf7149c778p-1, 0x1.26cd1416e136p+0},
        {0x1p+0, -0x1.da2cd7845872fp+0, 0x1.a8827c5cd531p+0, -0x1.8ac65cd6cc5f4p-1, -0x1.62f0e8157e507p-2, -0x1.994331d67c05ap+0, 0x1.0b07e47287b8bp+0},
        {0x1p+0, 0x1.c292fb78bae8p-1, -0x1.b4cb40b7ec757p-2, 0x1.5d38e74b5e163p+0, 0x1.972372ba54dd1p-1, 0x1.dfa7b22bf2924p-3, 0x1.1fb74db823f66p+0},
        {0x1p+0, 0x1.b3200f84cb33p+0, 0x1.f83c0d8496464p-4, -0x1.93d7ed1582262p-2, 0x1.dfe406e41410dp-7, -0x1.e2121b6c60fbp-2, 0x1.a7322fd9ebaf2p-1},
        {0x1p+0, 0x1.3d66504894e3fp-2, -0x1.7ad9fa2c51c7cp-2, -0x1.5314b59eacfe3p+1, 0x1.78d19b2877b5dp-1, 0x1.dc01835eed5a2p-1, 0x1.d64f45e74c72ep-1},
        {0x1p+0, -0x1.5eba27bb09acap-1, -0x1.e01c0a02f70ep-1, -0x1.fc968dfeac512p-4, 0x1.2923e02b9c441p+1, -0x1.378019fbd468cp-3, 0x1.99120f346b251p-1},
        {0x1p+0, -0x1.97c9c17469eaep-1, -0x1.c25df13aebabap-1, 0x1.8cbef06e39ad4p-1, -0x1.5b5fa9b8acf86p+0, 0x1.eb7741de422c1p-2, 0x1.4775d352775abp+0},
        {0x1p+0, -0x1.b37defd281e1dp-3, 0x1.a1d41b6a44dcdp-1, -0x1.8f56a8f5111c4p-1, 0x1.0e07d6badd309p-1, 0x1.1d71ef582ec82p-2, 0x1.2bb971f1b2203p+0},
        {0x1p+0, -0x1.b3c505b9f7907p-4, 0x1.0fd5eb3466da6p+0, -0x1.5371452b0bb42p-2, 0x1.cb1bff6cc2b3bp-7, -0x1.a65b53b1b0dbep+0, 0x1.dbaa9048b3bebp-1},
        {0x1p+0, -0x1.6e4269180493cp-2, -0x1.33b35d059cc5ap-2, 0x1.b3762e85c1e24p-3, -0x1.07cbc8ec111c2p+0, 0x1.2c8e5032b2b11p-1, 0x1.de8e9d8f4e3e5p+0},
        {0x1p+0, -0x1.b49283f78a364p-2, -0x1.2b964723bf27ep+0, 0x1.ccb69a738d6ffp-1, 0x1.2fd17e8846881p-5, 0x1.972b042717f88p-1, 0x1.510c03cb0ce06p+0},
        {0x1p+0, 0x1.9676eeb203acep-1, 0x1.26b3971eabab2p-2, -0x1.2af4640611db3p-2, 0x1.39fb6dcc95d6dp-2, 0x1.115bbc71e0a76p-1, 0x1.a547314bd21e2p+0},
        {0x1p+0, 0x1.16d312ba8e5f6p+0, -0x1.572e1b24ab04ep-5, -0x1.9c689dd22a608p-4, -0x1.be9385664b3dcp-2, 0x1.a508018d335bp-3, 0x1.3a7f90eaebc5dp+0},
        {0x1p+0, -0x1.42ae0089a565bp-3, -0x1.cecb8475013a9p-1, 0x1.f508dab688859p-2, 0x1.cdf5778689b66p-2, -0x1.59cdde6b2668cp-3, 0x1.a035235969b8cp+0},
        {0x1p+0, -0x1.cd4e162c95a88p-4, 0x1.691beeb3a6c05p-1, 0x1.ff4c596f76178p+0, -0x1.8a72d91fe6b1fp-6, -0x1.3a4a98548efb6p-1, 0x1.903d2e9868df9p+0},
        {0x1p+0, 0x1.7d60fbfd8026p+0, 0x1.9b67a0f01d5aep-1, -0x1.861ba390acf8bp+0, 0x1.2a5f3c2abfb71p+1, -0x1.4c6a990299a27p-1, 0x1.1fce1e10137b3p+0},
        {0x1p+0, 0x1.2f785a1f3b3dfp-1, -0x1.d1e4f6d364eb1p-1, 0x1.509a4c8f388d5p-1, -0x1.8d58f5334df8p-3, -0x1.553751064a61p-4, 0x1.bbe1aaaf4056p-1},
        {0x1p+0, -0x1.21f34276c6b4cp-5, 0x1.47d6364dc566p-1, -0x1.eb6725b1bfd9dp+0, 0x1.1ec7eed8ef784p-2, -0x1.d5062265c0035p-1, 0x1.50a35c306133p+0},
        {0x1p+0, 0x1.01f321b83fd11p+0, -0x1.3c56bb79f70dep-1, 0x1.698e8877cf4e5p+0, 0x1.6f4b44b51bc48p-3, 0x1.0da0c4208975dp+1, 0x1.398bd96fcb9fp+0},
        {0x1p+0, -0x1.0556f5b88cea7p-3, 0x1.9af7e81a6a66dp-1, 0x1.2508292b9ba77p-1, 0x1.f178a762578b7p-1, -0x1.25b55dea6d6cp-2, 0x1.d085edd53237fp-1},
        {0x1p+0, -0x1.1c40d180c680ep-1, -0x1.4dd7281d5012p+1, -0x1.cc3e4d0672b23p-2, -0x1.05fa78f818a76p-4, 0x1.6e5b296fb3b84p-2, 0x1.251aa19d3417cp+0},
        {0x1p+0, 0x1.500d30b87a0f1p-1, 0x1.457e74ab18055p-3, -0x1.5fd3ba8f1642ap+0, -0x1.8670fc06ce134p+1, -0x1.fc920206a72d7p-1, 0x1.92326af3a80efp+0},
        {0x1p+0, -0x1.32abdd9f943c4p-5, -0x1.c4df04ef54d28p-3, -0x1.b4187997ad15ap-1, 0x1.75e3514d5f293p-4, 0x1.02855e1b27aap-2, 0x1.3170bd41a187ap+0},
        {0x1p+0, 0x1.b5db4d19da7d3p-3, -0x1.9e0e8417b9632p-1, -0x1.bed21d56a21d9p+0, -0x1.54808e8a4ea9ep-1, 0x1.01df35dce9778p+1, 0x1.067f537086d45p+0},
        {0x1p+0, 0x1.9190fbb30848fp-1, -0x1.3d0bdf0e6439dp-1, -0x1.83673903fc607p+0, -0x1.39e8a12a89d62p-1, -0x1.417d66441f10cp-1, 0x1.9151cb5223e3fp-1},
        {0x1p+0, -0x1.76ed71c39837p-1, -0x1.29d5b1d2e416fp+1, -0x1.2907ca8710bc4p+0, 0x1.7ae78a8ad850bp-6, 0x1.d0ad3e8405094p+0, 0x1.20e0e19e3b0e9p+0},
        {0x1p+0, 0x1.9206657893f69p-4, -0x1.d06c3bcb9ed31p+0, -0x1.598e6c11eaeccp-4, -0x1.798eed91a0a99p+0, 0x1.12e443f9ae0d7p+0, 0x1.19bf25e5ce40ap+0},
        {0x1p+0, -0x1.4b49324f3a5ep+0, 0x1.e10ecbf3ff8cap-1, -0x1.64b1a98530a07p-1, -0x1.37089c5133d14p-2, -0x1.402503c20e308p-2, 0x1.18b2e422d345ep+0},
        {0x1p+0, 0x1.2d179afe9250fp-1, 0x1.b0e0a9355ac35p-2, -0x1.c5a5e15670d05p+0, -0x1.84a2efae7ed5ap-5, -0x1.424a5d7381ee8p-1, 0x1.47fe72143d89cp+0},
        {0x1p+0, -0x1.1d6084763c028p-1, -0x1.197b0627e6ad2p-1, -0x1.2404f3c62b009p+1, 0x1.2815f7bb03679p-2, 0x1.ff2b04479eaccp-4, 0x1.c33f7f4a30079p-1},
        {0x1p+0, -0x1.7a5ee71607f56p-1, -0x1.f6ad05844b582p-2, -0x1.b5560b1e90067p-2, -0x1.13222c3e28846p-2, -0x1.928bc1e4ae0f2p-1, 0x1.55b098e965683p+0},
        {0x1p+0, 0x1.5a1ccf42afb84p-2, -0x1.47e2fbc0ac0e3p-1, 0x1.52a2f904badbdp-1, -0x1.2218592dc35d2p+0, 0x1.100275d0b201p+0, 0x1.8c5ae36979834p+0},
        {0x1p+0, -0x1.e084bd2827f67p-2, -0x1.51cbfbdeea83ep+0, -0x1.8cd82191281b3p+0, 0x1.4353c72c409c8p+0, 0x1.8cf0a35025b3fp-1, 0x1.866b2615d7398p-1},
        {0x1p+0, 0x1.8e83f3fb34482p-1, -0x1.b3df4e0f58c76p-2, -0x1.bcfaec5654ff1p-1, 0x1.66ed07fd0f171p-4, 0x1.849eedda1763fp+0, 0x1.be10657ac258cp-1},
        {0x1p+0, -0x1.b204cf20f0a8fp-4, -0x1.4761b7c22b89fp+0, 0x1.66d72c8effab2p-1, 0x1.1a64819869978p+1, 0x1.0292269b5f9bap+0, 0x1.c3b7353ac321p-1},
        {0x1p+0, -0x1.6e82d52a4b96ep+0, 0x1.f36172a03e25ep-2, 0x1.be41a4d79b6c8p+0, -0x1.ec22720ca38bap-3, 0x1.0885a068721abp-1, 0x1.03170a050d3c4p+0},
        {0x1p+0, 0x1.b458acb36d202p-1, -0x1.6b102c005b664p-4, 0x1.8e83d69f007abp-1, 0x1.4c33296b794bap-1, -0x1.3c5b5bea811dp-2, 0x1.83a78c8326204p+0},
        {0x1p+0, -0x1.92a77ec2e9c83p-1, -0x1.19e50e1f739f5p-3, -0x1.68ab2653efaffp-2, 0x1.87259759d671ep+0, 0x1.079d8e86a42a2p-1, 0x1.2cb7c133be7a5p+0},
        {0x1p+0, 0x1.5eaaf20740446p+0, -0x1.85157e03bb98cp+0, 0x1.528424062e71ep+0, 0x1.003b6c7c39749p-2, 0x1.b76e7a177f7aap+0, 0x1.2c57c1ed2b6dep+0},
        {0x1p+0, -0x1.44614ef4368f5p-2, -0x1.28396125654a5p+1, -0x1.0e0b13a21ba64p+1, 0x1.35bcbaa746b94p+0, 0x1.a653ba17d1a8fp+0, 0x1.d659afefaa01cp-1},
        {0x1p+0, 0x1.6093d376bf325p+0, -0x1.3bc09ad9540c5p+1, 0x1.dc58eee5fac6ap-4, -0x1.6f2b3b88e150cp+0, 0x1.0f8f144c562bfp+1, 0x1.aab9420c69182p+0},
        {0x1p+0, 0x1.23a800d2f1b89p-2, 0x1.d13fc14b07cabp-1, -0x1.9198ac2fda769p-3, 0x1.1816f39cd30bap-3, -0x1.3b1949c4a346p-5, 0x1.331700bcd5a4ap+0},
        {0x1p+0, 0x1.27a71915bbf23p-3, -0x1.5019f8a1533f1p-3, -0x1.b87ad49603ca9p-5, 0x1.35d9b4478a715p-2, -0x1.4bc2191d8f235p-2, 0x1.08a6de3cbfa4cp+0},
        {0x1p+0, -0x1.b12d41f0e9e05p-3, 0x1.07db443372a0ep+0, 0x1.7ac7c0218b9ddp-2, -0x1.9a5f94ab9b19cp-1, -0x1.bedbc07b23852p+0, 0x1.32a547681f7e1p+0},
        {0x1p+0, -0x1.e9873a3ada676p+0, 0x1.3f856b04aace7p-2, 0x1.bed6e275ce114p-4, -0x1.6f908af454713p-2, -0x1.0b2f1b9085d8ep-1, 0x1.036c81365770ap+0},
        {0x1p+0, 0x1.754c9a26f3dd6p-1, -0x1.0443ce9bcaf62p-5, -0x1.e6fcc2d438803p-2, -0x1.62cfc39d4ba25p+0, -0x1.95c08018c6309p-2, 0x1.c04c2fa43637bp-1},
        {0x1p+0, 0x1.99b5a7b8052b4p+0, -0x1.c505b6c211cc8p+0, -0x1.471348580b85cp+0, 0x1.362ebded4d481p+0, 0x1.0c444c1154c68p+1, 0x1.0a0cc369f58a9p+0},
        {0x1p+0, -0x1.66dbae82bc2e8p-3, 0x1.3f7633a67a19cp-1, -0x1.5369e5baf3615p-4, 0x1.d18f0d3717eb2p-2, 0x1.0c08bd5b48p-7, 0x1.9d887ce70dbc6p+0},
        {0x1p+0, -0x1.deed67d245b95p-2, 0x1.5e9debb7d7a52p-5, 0x1.845f2a4c453afp-1, 0x1.2c89294be71p+0, 0x1.73eb07d42c876p-2, 0x1.11f29e2302443p+0},
        {0x1p+0, 0x1.09fb7da882ff1p-1, -0x1.d72dd132dee2fp-1, 0x1.ea95aab41f4f5p+0, -0x1.e8cbd3c86bfb6p-3, 0x1.d475d67e2aac9p-2, 0x1.8373c8d563a56p+0},
        {0x1p+0, 0x1.ce632b7ac2623p-6, 0x1.e5aa033f3ca04p-4, 0x1.2affa496b1831p-4, -0x1.28e26be8038b6p+0, -0x1.3b80ca95ca0bp+0, 0x1.0126ac6f9a1a8p+0},
        {0x1p+0, -0x1.db79ba5aa9f49p-2, -0x1.182af34f27bb1p+0, -0x1.353de887dde0dp-1, 0x1.800266917ccb4p-2, 0x1.f894d96f415b1p-2, 0x1.a12db86749dd2p-1},
        {0x1p+0, -0x1.a3bc0d02686a2p-1, 0x1.fee1932f1a6dap-3, -0x1.29de6ae0dcf88p-2, 0x1.6e8ce15740ccdp+0, 0x1.88339ba96883cp-2, 0x1.abb4cfede1124p-1},
        {0x1p+0, 0x1.3374428c740bep-1, 0x1.d06435f774797p-1, -0x1.23ecb19e88f43p-1, -0x1.8f1bfb9f38d52p+0, -0x1.ad4fcdc03369p+0, 0x1.ed6e80239bc27p-1},
        {0x1p+0, 0x1.21cb84f4361adp+0, -0x1.543edf8c864a4p+0, 0x1.1ed4549f2540ap-2, -0x1.9f39d9523521bp+0, 0x1.304aae2385a95p+0, 0x1.af60b7e3eec0dp-1},
        {0x1p+0, 0x1.9147e5bb22ffep+0, 0x1.5b8702e83e7bcp-1, -0x1.05c588f51d039p+0, -0x1.997f7605b865p-5, -0x1.82878e9c2870dp-1, 0x1.22b8fd4e5ebap+0},
        {0x1p+0, -0x1.8e6f3c5bf5ffep+0, 0x1.9dd5defc6f223p-6, 0x1.b94cd1e94d3b6p-2, 0x1.ff511066c8455p-3, 0x1.7de6dc9f440f8p-1, 0x1.a3cd74549752bp+0},
        {0x1p+0, -0x1.571ce4fa49f62p+0, 0x1.37e5a705cb725p-2, -0x1.629643e202316p-2, -0x1.e0db5c81aecbdp-3, -0x1.ed18a4908e68ap-2, 0x1.2b0f86caed9fbp+0},
        {0x1p+0, 0x1.2424c1d92a563p-1, -0x1.233932a139913p-1, -0x1.487711c1aba08p+0, -0x1.7cc827d942ae3p-1, 0x1.545d5c0f60982p-1, 0x1.25e9fc99d987cp+0},
        {0x1p+0, -0x1.c62a7b0bdf326p-1, -0x1.1c57c9f0c2129p-1, 0x1.0155d8318e29ap+0, 0x1.af38fa0f87657p-2, 0x1.190fb68aa5754p-3, 0x1.14ca60174d68ep+0},
        {0x1p+0, 0x1.251928d5d6026p-1, 0x1.e9581b345446p-1, -0x1.a00006730f747p-3, 0x1.2ccf12e16019dp-2, -0x1.72d76624ec144p-1, 0x1.f6b598855625fp-1},
        {0x1p+0, 0x1.68d26a80a23a5p+1, 0x1.7184ad6a434fep-4, -0x1.0bd6a3bcea34cp-2, -0x1.efc83d38271acp-4, 0x1.0111b3ced0e3bp-1, 0x1.6918a83d70888p+0},
        {0x1p+0, -0x1.21e2e9ee5d4e4p-1, -0x1.8a0bf1eae0189p-2, -0x1.8f89b73378a4dp+0, -0x1.90917e5d68cd3p+0, -0x1.147c28ae6d134p-1, 0x1.060fbd9417d26p+0},
        {0x1p+0, -0x1.80b198e6d5b1bp-1, -0x1.ef689cc5a38eep-1, -0x1.7741f72bc340dp+0, -0x1.6ca3fc0327ecfp+0, 0x1.8892f0a388c52p-3, 0x1.d02d689f4e063p-1},
        {0x1p+0, -0x1.21aacc326016ap+0, -0x1.ff04b21a79fd1p-3, 0x1.701401ea18de3p-2, -0x1.07a2abc818875p+1, 0x1.3633c9e90706ep-1, 0x1.a28701ea20c26p-1},
        {0x1p+0, 0x1.050990b4307e1p+0, -0x1.74d80e92b048cp+0, 0x1.1cac08b9c22edp-3, 0x1.0e1d39356992ap-1, 0x1.1a6f549a1a24fp+0, 0x1.92ce4d6f8419ep+0},
        {0x1p+0, 0x1.39a0eab2c9739p-2, -0x1.a61cecbaa106p+0, -0x1.091c11dad2372p-1, -0x1.107557ac00537p-3, -0x1.92e8febf909ep-5, 0x1.3988fe3947abbp+0},
        {0x1p+0, 0x1.83e6c8da8f3d7p-3, -0x1.1a9b6f6ccca6bp+0, -0x1.ac203fa424254p-2, -0x1.8d23c8fdf9e0cp-4, 0x1.1b16c5d132d9p-1, 0x1.9cf984831bcdap+0},
        {0x1p+0, -0x1.2622854b905c3p+0, -0x1.ecae185be5396p-3, -0x1.b23b55bf0129fp-1, -0x1.0ee045b709155p+1, 0x1.2fa070dadd58p-9, 0x1.590533c8728c2p+0},
        {0x1p+0, -0x1.298b632c8c029p-3, -0x1.8f8173e29a8e9p-2, -0x1.8133232b94767p+0, -0x1.bfd1871483112p-1, 0x1.82241497e23acp+0, 0x1.11f93b7a42d3ap+0},
        {0x1p+0, 0x1.5379621975129p-3, 0x1.e12f9c1be9855p+0, -0x1.a16b722e9bc02p+0, -0x1.395d463ddce35p-2, -0x1.d1afa0866f466p-1, 0x1.9258906620e74p-1},
        {0x1p+0, -0x1.0e7f75c8faf9dp+0, -0x1.c4890ea2e8455p-1, 0x1.0a904fc5491e3p-4, 0x1.651370b2ac1dp-1, 0x1.71a9122be6cd9p-2, 0x1.0011b0d213a79p+0},
        {0x1p+0, -0x1.b893aa3c214f9p-2, 0x1.7903f96c620eap-2, -0x1.d5f1e2330917p+0, -0x1.0c6e25f0f417p-3, 0x1.a3acdc65dce8cp-4, 0x1.066e7654d52b1p+0},
        {0x1p+0, -0x1.12a01d1fb23e1p+1, 0x1.92babeb5fc355p-4, -0x1.da349b681514bp-1, -0x1.0362ec11d3affp-3, -0x1.0f779da04e068p+0, 0x1.9030752ba4066p+0},
        {0x1p+0, -0x1.1e89e992f50eep-3, -0x1.96283699da94ep-4, 0x1.f1b1c19242f1cp-1, 0x1.4b9e02b7698c6p-4, 0x1.8d58226d7940ap-2, 0x1.1f77ec662e084p+0},
        {0x1p+0, -0x1.1b25f100b6b54p-1, -0x1.873db54e460aap-1, -0x1.4002da343749fp-6, -0x1.2dd8f9cc539ebp+0, 0x1.5d3c1cc73186bp-1, 0x1.013d1bb76fb2p+0},
        {0x1p+0, -0x1.19044638996e5p-1, 0x1.f3025b69fedffp-1, 0x1.d41d5f78a0e82p-3, -0x1.c8e766c1777c8p-1, -0x1.ba00f93ae6e5cp-2, 0x1.f4f9a2e6cf5b7p-1},
        {0x1p+0, -0x1.0242d52dd931cp+0, 0x1.3e5c664ac8f43p-2, 0x1.78d52616f2e3ap-1, -0x1.e0441b3cb627bp+0, -0x1.ec7e4cc800e59p-1, 0x1.845c85f1c9bbfp-1},
        {0x1p+0, -0x1.63f9eaed712bdp-1, 0x1.e6863f985a0efp-3, -0x1.68c3da6ccf64dp+0, 0x1.ac4ad9e83cb91p+0, 0x1.0cfc252d3bf15p-3, 0x1.e48d67a175bdp-1},
        {0x1p+0, 0x1.baf78c93b790ep-3, -0x1.38d431fdcb951p-2, -0x1.22762c1b1f431p+0, -0x1.1a223b2b55061p-2, -0x1.014628b1b0879p-2, 0x1.507cd47255dd8p+0},
        {0x1p+0, 0x1.27bb8ea3324ecp+1, 0x1.cf4bb274c976dp-1, 0x1.7de34d437fccep-1, 0x1.e70adb24958bbp-2, -0x1.60c1e0897b83ep-3, 0x1.8649583ddd7ap+0},
        {0x1p+0, -0x1.04b09f83f8fbcp-4, 0x1.0e80ca61ab669p+1, 0x1.735d22b4899ddp-5, 0x1.0fbca7c435987p-1, -0x1.d4841f8109416p+0, 0x1.b425e763e227bp+0},
        {0x1p+0, 0x1.63ce12f193468p+0, -0x1.4153536bcc7e5p-2, -0x1.4f7d473d23885p-1, -0x1.38d7204533a17p-2, 0x1.765004cfc010ep+0, 0x1.4c7a8f2e854eep+0},
        {0x1p+0, 0x1.240cdd9b14f06p-4, -0x1.f9378ac3bc216p-1, 0x1.77b9f9d1cadf3p+0, 0x1.583e2f239ad4bp+1, 0x1.750aa4c7645a8p-4, 0x1.9c7c823458c2ap-1},
        {0x1p+0, -0x1.2c2510e61155ep-1, 0x1.7165653a90851p-3, 0x1.c355985f6579ap-1, -0x1.3669c072ccb54p-6, -0x1.d0e1cd8bcd9a6p-3, 0x1.0c4aa5627e302p+0},
        {0x1p+0, 0x1.2cc8156411193p-1, 0x1.569d0e94333b4p-3, -0x1.4ba8c27d58f25p-1, 0x1.acf793471ea77p-3, 0x1.c8daf7d6eb37ap-5, 0x1.d93b2a2b914eap-1},
        {0x1p+0, 0x1.4defd4612263bp+0, -0x1.50d4a4dd0dfc8p-2, 0x1.83ddc2966f062p-2, 0x1.6d5fdcd9360ecp-1, 0x1.2ebb4517b5d14p-3, 0x1.ca4dc9c12d7b6p-1},
        {0x1p+0, -0x1.b07d7d25651d1p-1, -0x1.28589d39f9eabp-1, -0x1.32d0c91152bc2p+0, 0x1.19f028ccc0a87p-1, 0x1.2265153a5937p-6, 0x1.a2306614eae2cp+0},
        {0x1p+0, 0x1.534eb8011e101p+0, -0x1.1e9b0fdc6618ep-2, -0x1.a8f108b908dd7p-1, -0x1.22c04adb7655bp+0, 0x1.3b416238b8495p-2, 0x1.e01a17d621b1ap-1},
        {0x1p+0, -0x1.073c051702a7ep+0, 0x1.1d501bae20816p-2, -0x1.5da60f6dd159fp-2, -0x1.f4c11bf6f7333p-1, -0x1.7c5599d13d42fp-1, 0x1.7a419f3556ed2p+0},
        {0x1p+0, -0x1.8568c986692fbp+0, 0x1.fe32743a8c17dp-1, 0x1.ff4070e77a442p-2, -0x1.3234f21e9df86p-1, -0x1.113a6bbee1191p+0, 0x1.d0662102a4f7cp-1},
        {0x1p+0, 0x1.112f0fe8809fp-4, 0x1.167542cec5fa2p+0, 0x1.c393925e09446p-1, 0x1.271182784010ep-3, -0x1.322cfd5d2b87ep+1, 0x1.96d2e7acc558p-1},
        {0x1p+0, -0x1.42137bb961f68p+0, -0x1.5385807540d8fp-1, 0x1.936e80eb6b7a8p-1, 0x1.570c0346fade2p-2, 0x1.3a43299d48444p-2, 0x1.2411f6bd63fa8p+0},
        {0x1p+0, 0x1.2a770ca8045f1p+0, -0x1.5bc3e9924bcafp+0, -0x1.2945c3b8410e2p-1, -0x1.50b3713605f2dp+1, 0x1.832ece8c1df82p-1, 0x1.0d630739ac7a6p+0},
    };
    Matrix A(n,p);Vector b(n);QuantileRegressionOptions o;o.weights.resize(n);
    for(Eigen::Index i=0;i<n;++i){for(Eigen::Index j=0;j<p;++j)A(i,j)=fixture[i][j];b(i)=fixture[i][p];o.weights(i)=fixture[i][p+1];}
    std::vector<double> grid(17);for(std::size_t i=0;i<grid.size();++i)grid[i]=.1+.8*i/(grid.size()-1);
    grid.push_back(grid[10]);grid.push_back(grid[5]);grid.push_back(grid[10]);
    const auto warm=linear_quantile_regression(A,b,grid,o);o.warm_start=false;
    const auto cold=linear_quantile_regression(A,b,grid,o);
    check(warm.complete()&&cold.complete()&&warm.decompositions==1&&cold.decompositions==1,"fixed difficult warm/cold/duplicate path");
    for(std::size_t i=0;i<grid.size();++i)near(warm.points[i].loss.value,cold.points[i].loss.value,3e-6,"fixed warm/cold objective");
    const double tau=grid[10];const std::vector<Eigen::Index> active={36,46,63,82,87};
    Matrix M(p,p);Vector rhs(p),u=Vector::Zero(n);
    for(Eigen::Index j=0;j<p;++j){M.row(j)=A.row(active[j]);rhs(j)=b(active[j]);}
    Eigen::FullPivLU<Matrix> factor(M);check(factor.rank()==p,"independent stress active rank");
    const Vector oracle=factor.solve(rhs),residual=b-A*oracle;
    for(Eigen::Index i=0;i<n;++i)if(std::find(active.begin(),active.end(),i)==active.end())
        u(i)=o.weights(i)*(residual(i)>0.?tau:tau-1.);
    const Vector free=M.transpose().fullPivLu().solve(-A.transpose()*u);
    for(Eigen::Index j=0;j<p;++j){const auto i=active[j];u(i)=free(j);
        check(free(j)>o.weights(i)*(tau-1.)+.06&&free(j)<o.weights(i)*tau-.06,"independent stress dual strict box");}
    check((A.transpose()*u).norm()<1e-12,"independent stress LP dual stationarity");
    const double optimum=static_cast<double>(objective(A,b,o.weights,oracle,tau));
    near(optimum,b.dot(u),1e-13,"independent stress primal-dual gap");
    for(std::size_t i:{10U,17U,19U}){
        check(grid[i]==tau,"duplicate stress quantile index");
        near(warm.points[i].loss.value,optimum,2e-8,"recovered stress LP optimum");
        near(cold.points[i].loss.value,optimum,2e-8,"cold stress LP optimum");
        check((warm.points[i].coefficients-oracle).norm()<2e-7&&(cold.points[i].coefficients-oracle).norm()<2e-7,"stress independent vertex coefficients");
    }
    std::cout<<"fixed stress LP optimum="<<optimum<<" warm_steps="<<warm.total_iterations<<" cold_steps="<<cold.total_iterations
        <<" tau=.6_gap="<<warm.points[10].fenchel_gap.value<<'\n';
}
void dense_extreme(){
    Matrix A(6,2);A<<1.,0.,1.,0.,1.,0.,0.,1.,0.,1.,0.,1.;
    Vector b(6);b<<1.,2.,3.,4.,5.,6.;QuantileRegressionOptions o;
    Matrix scaled=A;scaled.col(0)*=0x1p-900;scaled.col(1)*=0x1p900;
    auto r=linear_quantile_regression(scaled,b,{.5});
    if(!r.complete())std::cerr<<"extreme iter="<<r.points[0].iterations<<" gap="<<r.points[0].fenchel_gap.value<<" score="<<r.points[0].original_score<<'\n';
    check(r.complete()&&r.numerical_rank==2,"opposite extreme column units");
    relative(r.points[0].coefficients(0),0x1p901,3e-6,"large physical dense median");
    relative(r.points[0].coefficients(1),5.*0x1p-900,3e-6,"small physical dense median");
    A=Matrix::Ones(5,2);b.resize(5);b<<1.,2.,3.,4.,5.;r=linear_quantile_regression(A,b,{.5});
    check(r.complete()&&r.numerical_rank==1,"rank deficient fitted subspace");
    near(r.points[0].coefficients(0),1.5,3e-6,"equilibrated minimum norm coefficient 0");
    near(r.points[0].coefficients(1),1.5,3e-6,"equilibrated minimum norm coefficient 1");
    A=Matrix::Zero(2,2);b.resize(2);b<<0x1p800,-0x1p800;o.weights=Vector::Constant(2,0x1p800);
    r=linear_quantile_regression(A,b,{.4},o);
    check(r.complete()&&r.decompositions==0&&r.constant_rows==2&&r.points[0].coefficients.isZero(0.)&&r.points[0].loss.value==inf&&r.points[0].fenchel_gap.value==0.,"all constant exact scaled objective");
    o.weights.setZero();r=linear_quantile_regression(A,b,{.4},o);
    check(r.complete()&&r.zero_weight_rows==2&&r.points[0].loss.value==0.,"zero weights");
}
bool same_scalar_bits(double a,double b){return std::memcmp(&a,&b,sizeof(double))==0;}
bool same_scalar_quantity(const QuantileRegressionQuantity& a,const QuantileRegressionQuantity& b){
    return same_scalar_bits(a.value,b.value)&&same_scalar_bits(a.fraction,b.fraction)&&a.exponent==b.exponent;
}
void same_scalar_point(const QuantileRegressionPoint& a,const QuantileRegressionPoint& b){
    const auto vec=[](const Vector& x,const Vector& y){return x.size()==y.size()&&
        (!x.size()||std::memcmp(x.data(),y.data(),static_cast<std::size_t>(x.size())*sizeof(double))==0);};
    check(same_scalar_bits(a.quantile,b.quantile)&&vec(a.coefficients,b.coefficients)&&vec(a.normalized_dual,b.normalized_dual)&&
          same_scalar_quantity(a.loss,b.loss)&&same_scalar_quantity(a.variable_loss,b.variable_loss)&&
          same_scalar_quantity(a.fenchel_gap,b.fenchel_gap)&&same_scalar_bits(a.retained_score,b.retained_score)&&
          same_scalar_bits(a.original_score,b.original_score)&&same_scalar_bits(a.dual_box_violation,b.dual_box_violation)&&
          a.iterations==b.iterations&&a.rho_updates==b.rho_updates&&a.polish_attempts==b.polish_attempts&&
          a.polished==b.polished&&a.warm_started==b.warm_started&&a.status==b.status&&a.message==b.message,
          "Scalar repeated tie-prefix point must match uncached standalone quantile bitwise");
}
void reused_scalar_tie_prefix(){
    const std::vector<double> grid={.875,.125,.5,.5,.99,.01,.75,.25,.875};
    Matrix A(32,1);Vector y(32);QuantileRegressionOptions o;o.weights.resize(32);
    for(int fixture=0;fixture<5;++fixture){
        for(Eigen::Index i=0;i<A.rows();++i){
            A(i,0)=i%2?-.5:2.;y(i)=A(i,0)*static_cast<double>((i*7)%8-4);o.weights(i)=.25*(i%4+1);
            if(fixture==1){A(i,0)=3.;y(i)=i%2?1.:std::nextafter(1.,0.);o.weights(i)=1.;}
            if(fixture==2){A(i,0)=1.;y(i)=i%3; o.weights(i)=i%3==1?1.:0x1p800;}
            if(fixture==3){A(i,0)=0x1p-900;y(i)=1.+i%8;o.weights(i)=1.;}
            if(fixture==4){A(i,0)=1.;y(i)=i%4;o.weights(i)=i%7==0?0.:1.;}
        }
        const auto all=linear_quantile_regression(A,y,grid,o);
        check(all.scalar_sorts==1&&all.decompositions==0&&all.points_attempted==grid.size(),"Scalar tie-prefix path logical work");
        for(std::size_t k=0;k<grid.size();++k){const auto single=linear_quantile_regression(A,y,{grid[k]},o);same_scalar_point(all.points[k],single.points[0]);}
        o.maximum_points=3;const auto prefix=linear_quantile_regression(A,y,grid,o);
        check(prefix.points_attempted==3&&prefix.status==NumericalStatus::max_iterations,"Scalar excluded budget prefix");
        for(std::size_t k=0;k<3;++k)same_scalar_point(all.points[k],prefix.points[k]);
        o.maximum_points=1000;
    }
}

void budgets(){
    Matrix A(5,2);A<<1.,0.,1.,1.,1.,2.,1.,3.,1.,4.;Vector b(5);b<<1.,3.,1.,4.,5.;
    QuantileRegressionOptions o;o.maximum_iterations=1;o.maximum_total_iterations=2;
    auto r=linear_quantile_regression(A,b,{.2,.5,.8},o);
    check(r.status==NumericalStatus::max_iterations&&r.decompositions==1&&r.total_iterations==2&&r.points_attempted==3&&
        r.points[0].iterations==1&&r.points[1].iterations==1&&r.points[2].iterations==0,"actual iteration budget");
    o={};o.maximum_points=0;r=linear_quantile_regression(A,b,{.2},o);
    check(r.status==NumericalStatus::max_iterations&&r.decompositions==0&&r.points_attempted==0,"zero point work cap");
    o={};o.maximum_retained_entries=6;r=linear_quantile_regression(A,b,{.5},o);
    check(r.status==NumericalStatus::max_iterations&&r.points_attempted==0&&r.decompositions==0&&r.points[0].coefficients.size()==0,"retained entry cap");
    bool threw=false;try{o={};o.weights=Vector::Constant(5,-1.);(void)linear_quantile_regression(A,b,{.5},o);}catch(const std::invalid_argument&){threw=true;}check(threw,"negative weights");
    threw=false;try{(void)linear_quantile_regression(A,b,{1.});}catch(const std::invalid_argument&){threw=true;}check(threw,"invalid quantile");
    threw=false;try{o={};o.maximum_grid_points=1;(void)linear_quantile_regression(A,b,{.3,.5},o);}catch(const std::length_error&){threw=true;}check(threw,"grid cap");
    threw=false;try{o={};o.maximum_workspace_entries=9;(void)linear_quantile_regression(A,b,{.5},o);}catch(const std::length_error&){threw=true;}check(threw,"workspace cap");
}
}
int main(){try{scalar();randomized();warm_stress();dense_extreme();reused_scalar_tie_prefix();budgets();std::cout<<"Linear quantile regression tests passed\n";return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
