#include <control_library/bounded_huber_regression.hpp>
#include <Eigen/LU>
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

using namespace control_library;
namespace {
Vector v(std::initializer_list<double> list){Vector x(static_cast<Eigen::Index>(list.size()));Eigen::Index i=0;for(double a:list)x(i++)=a;return x;}
void require(bool b,const char* why){if(!b)throw std::runtime_error(why);}
template<class F> void invalid(F fn){try{fn();}catch(const std::invalid_argument&){return;}throw std::runtime_error("Expected invalid input");}
double cost(const Matrix& A,const Vector& y,const Vector& x,const Vector& sigma,double delta){
    const Vector r=(A*x-y).cwiseQuotient(sigma);double f=0.;for(Eigen::Index i=0;i<r.size();++i){const double a=std::abs(r(i));f+=a<=delta?.5*a*a:delta*(a-.5*delta);}return f;
}
Vector gradient(const Matrix& A,const Vector& y,const Vector& x,const Vector& sigma,double delta){
    Vector r=(A*x-y).cwiseQuotient(sigma);for(Eigen::Index i=0;i<r.size();++i)r(i)=std::clamp(r(i),-delta,delta)/sigma(i);
    return A.transpose()*r;
}
void basic(){
    const Matrix A=Matrix::Ones(3,1);const auto y=v({0.,0.,10.});BoundedHuberOptions o;o.delta=1.;
    auto fit=solve_bounded_huber_regression(A,y,{}, {},o);
    require(fit.complete()&&std::abs(fit.coefficients(0)-.5)<1e-7&&fit.clipped_rows==1&&fit.rank_available&&fit.data_rank==1&&
        std::abs(fit.objective.value-9.25)<1e-12,"Analytic robust intercept location");
    fit=solve_bounded_huber_regression(A,y,{},v({.25}),o);
    require(fit.complete()&&fit.coefficients(0)==.25,"Upper-bound active robust intercept");
    fit=solve_bounded_huber_regression(A,y,v({.75}),{},o);
    require(fit.complete()&&fit.coefficients(0)==.75,"Lower-bound active robust intercept");
    o.observation_scale=v({1.,2.,1.});fit=solve_bounded_huber_regression(A,y,{}, {},o);
    require(fit.complete()&&std::abs(fit.coefficients(0)-.8)<1e-7&&fit.clipped_rows==1,
        "Analytic heteroscedastic robust intercept");
    fit=solve_bounded_huber_regression(A,y,v({2.}),v({2.}),o);
    require(fit.complete()&&fit.coefficients(0)==2.&&fit.iterations==0&&fit.objective_evaluations==1,
        "Fixed bound KKT vacuous without surrogate work");
    Matrix rank=Matrix::Ones(3,2);o={};o.delta=1.;
    fit=solve_bounded_huber_regression(rank,y,{}, {},o);
    require(fit.complete()&&fit.rank_available&&fit.data_rank==1&&std::abs(fit.coefficients.sum()-.5)<1e-7,
        "Rank-deficient convex robust fit; sum identifiable, not a uniqueness claim");
}
void scalar_family(){
    std::mt19937_64 gen(142204);std::uniform_real_distribution<double> d(-1.,1.);
    double max_x=0.,max_cost=0.;std::size_t trials=0,steps=0;
    for(int k=0;k<96;++k){const Eigen::Index n=7+k%5;Matrix A(n,1);Vector y(n),sigma(n);
        for(Eigen::Index i=0;i<n;++i){A(i,0)=d(gen)*2.+.1;y(i)=d(gen)*(2.+.2*i);sigma(i)=.5+std::abs(d(gen));}
        BoundedHuberOptions o;o.delta=.4+.2*(k%5);o.observation_scale=sigma;o.maximum_iterations=1000;o.maximum_objective_evaluations=6000;
        const double lower=-1.7+.1*(k%3),upper=1.5-.1*(k%4);
        const auto g=[&](double x){return gradient(A,y,v({x}),sigma,o.delta)(0);};
        double expected;
        if(g(lower)>=0.)expected=lower;else if(g(upper)<=0.)expected=upper;
        else{double l=lower,u=upper;for(int z=0;z<80;++z){const double mid=.5*l+.5*u;if(g(mid)>0.)u=mid;else l=mid;}expected=.5*l+.5*u;}
        const auto fit=solve_bounded_huber_regression(A,y,v({lower}),v({upper}),o);
        if(!fit.complete())std::cerr<<"Scalar "<<k<<" status "<<static_cast<int>(fit.status)<<" "<<fit.message<<
            " KKT "<<fit.relative_kkt<<'/'<<fit.scaled_gradient_kkt<<" x "<<fit.coefficients.transpose()<<" expected "<<expected<<'\n';
        require(fit.complete()&&fit.coefficients(0)>=lower&&fit.coefficients(0)<=upper,"Scalar convex clipped-score root fit");
        max_x=std::max(max_x,std::abs(fit.coefficients(0)-expected));
        max_cost=std::max(max_cost,std::abs(fit.objective.value-cost(A,y,v({expected}),sigma,o.delta)));
        // If a flat clipped interval of minimizers occurs, x can differ while
        // actual convex objective and original KKT must agree.
        require(std::abs(fit.objective.value-cost(A,y,v({expected}),sigma,o.delta))<1e-9&&fit.relative_kkt<=o.relative_kkt_tolerance&&
            fit.scaled_gradient_kkt<=o.scaled_gradient_tolerance,"Independent monotone scalar Huber derivative oracle");
        ++trials;steps+=fit.iterations;
    }
    std::cout<<trials<<" scalar clipped-score breakpoint/bracket refs: max parameter "<<max_x<<" cost "<<max_cost<<" weighted fits "<<steps<<'\n';
}
void coupled(){
    std::mt19937_64 gen(63711);std::uniform_real_distribution<double> d(-1.,1.);
    double max_x=0.,max_objective=0.,max_kkt=0.,plant_error=0.;std::size_t iterations=0;
    for(int k=0;k<64;++k){constexpr Eigen::Index p=4,base=12,m=base+p;
        const double delta=.7+.2*(k%4);const Vector truth=v({.25,0.,1.5,-.4}),l=v({-1.,0.,-std::numeric_limits<double>::infinity(),-.4}),
            u=v({1.,std::numeric_limits<double>::infinity(),1.5,-.4});
        Vector target=v({0.,.3,-.2,0.});Matrix A=Matrix::Zero(m,p);Vector sigma(m),r(m);Vector g=Vector::Zero(p);
        for(Eigen::Index i=0;i<base;++i){sigma(i)=.5+std::abs(d(gen));r(i)=(i%2?1.:-1.)*(delta+1.+std::abs(d(gen)));
            for(Eigen::Index j=0;j<p;++j){A(i,j)=d(gen);g(j)+=A(i,j)*std::clamp(r(i),-delta,delta)/sigma(i);}}
        for(Eigen::Index j=0;j<p;++j){const Eigen::Index i=base+j;sigma(i)=.5+std::abs(d(gen));
            A(i,j)=10.+4.*std::abs(g(j)-target(j))*sigma(i)/delta;
            r(i)=(target(j)-g(j))*sigma(i)/A(i,j);require(std::abs(r(i))<delta,"Planted strictly quadratic anchors");}
        const Vector y=A*truth-r.cwiseProduct(sigma);
        const double planted=(gradient(A,y,truth,sigma,delta)-target).cwiseAbs().maxCoeff();plant_error=std::max(plant_error,planted);
        // Independent random-data construction itself rounds y=A*truth-r*sigma.
        // Its physical gradient discrepancy must be tiny relative to the
        // actual forward score scale; the solver tolerances remain unchanged.
        require(planted<1e-11,"Independent planted original clipped-score KKT");
        BoundedHuberOptions o;o.delta=delta;o.observation_scale=sigma;o.maximum_iterations=300;o.warm_start=k%2!=0;
        const auto fit=solve_bounded_huber_regression(A,y,l,u,o);
        if(!fit.complete())std::cerr<<"Coupled "<<k<<" "<<fit.message<<" x "<<fit.coefficients.transpose()<<" KKT "<<fit.relative_kkt<<'/'<<fit.scaled_gradient_kkt<<'\n';
        require(fit.complete()&&(fit.coefficients-truth).cwiseAbs().maxCoeff()<1e-7&&fit.coefficients(1)==0.&&
            fit.coefficients(2)==1.5&&fit.coefficients(3)==-.4&&fit.data_rank==p,"Planted convex general coupled box KKT with heteroscedastic clipped outliers");
        max_x=std::max(max_x,(fit.coefficients-truth).cwiseAbs().maxCoeff());max_objective=std::max(max_objective,std::abs(fit.objective.value-cost(A,y,truth,sigma,delta)));
        max_kkt=std::max(max_kkt,fit.scaled_gradient_kkt);iterations+=fit.iterations;
    }
    std::cout<<"64 coupled planted KKT cases max parameter "<<max_x<<" objective "<<max_objective<<" scaled KKT "<<max_kkt<<" planted gradient discrepancy "<<plant_error<<" weighted fits "<<iterations<<'\n';
}
void exhaustive_small(){
    // Independent finite piece/active-region enumeration. For each of 3^m
    // residual regimes and 3^p box states, solve the exact quadratic piece's
    // free linear stationarity equations, then verify actual region and KKT.
    std::mt19937_64 gen(70139);std::uniform_real_distribution<double> d(-1.,1.);
    double max_gap=0.,max_x=0.;std::size_t branches=0;
    for(int trial=0;trial<24;++trial){constexpr Eigen::Index m=5,p=2;const double delta=.7;
        Matrix A(m,p);Vector y(m),sigma(m);const Vector l=v({-.8,-.4}),u=v({1.2,.9});
        for(Eigen::Index i=0;i<m;++i){sigma(i)=.5+std::abs(d(gen));y(i)=1.8*d(gen);for(Eigen::Index j=0;j<p;++j)A(i,j)=d(gen)+(i==j?2.:0.);}
        Matrix B=A;B.array().colwise()/=sigma.array();const Vector z=y.cwiseQuotient(sigma);
        double best=std::numeric_limits<double>::infinity();Vector expected;
        for(int code=0;code<243;++code){int vcode=code;int states[5];Matrix H=Matrix::Zero(p,p);Vector g=Vector::Zero(p);
            for(Eigen::Index i=0;i<m;++i){const int state=vcode%3-1;vcode/=3;states[i]=state;
                const Vector row=B.row(i).transpose();if(state==0){H.noalias()+=row*row.transpose();g.noalias()-=row*z(i);}
                else g.noalias()+=row*(delta*state);}
            for(int box=0;box<9;++box){int bcode=box,active[2];std::vector<Eigen::Index> free;Vector x=Vector::Zero(p);
                for(Eigen::Index j=0;j<p;++j){active[j]=bcode%3-1;bcode/=3;
                    if(active[j]<0)x(j)=l(j);else if(active[j]>0)x(j)=u(j);else free.push_back(j);}
                if(!free.empty()){
                    const Eigen::Index q=static_cast<Eigen::Index>(free.size());Matrix sub(q,q);Vector rhs(q);
                    for(Eigen::Index j=0;j<q;++j){rhs(j)=-(H.row(free[static_cast<std::size_t>(j)]).dot(x)+g(free[static_cast<std::size_t>(j)]));
                        for(Eigen::Index k=0;k<q;++k)sub(j,k)=H(free[static_cast<std::size_t>(j)],free[static_cast<std::size_t>(k)]);}
                    Eigen::FullPivLU<Matrix> lu(sub);if(lu.rank()!=q)continue;const Vector solution=lu.solve(rhs);
                    for(Eigen::Index j=0;j<q;++j)x(free[static_cast<std::size_t>(j)])=solution(j);
                }
                if((x.array()<l.array()-1e-10).any()||(x.array()>u.array()+1e-10).any())continue;
                const Vector r=B*x-z;bool ok=true;
                for(Eigen::Index i=0;i<m;++i){if(states[i]<0&&r(i)>-delta+1e-10)ok=false;
                    if(states[i]>0&&r(i)<delta-1e-10)ok=false;
                    if(states[i]==0&&std::abs(r(i))>delta+1e-10)ok=false;}
                const Vector gg=gradient(A,y,x,sigma,delta);
                for(Eigen::Index j=0;j<p;++j){if(active[j]<0&&gg(j)<-1e-9)ok=false;
                    if(active[j]>0&&gg(j)>1e-9)ok=false;
                    if(active[j]==0&&std::abs(gg(j))>1e-9)ok=false;}
                if(!ok)continue;
                ++branches;const double f=cost(A,y,x,sigma,delta);if(f<best){best=f;expected=x;}
            }
        }
        require(std::isfinite(best),"Independent exhaustive Huber piece/box KKT candidate exists");
        BoundedHuberOptions o;o.delta=delta;o.observation_scale=sigma;o.maximum_iterations=1000;o.maximum_objective_evaluations=6000;
        const auto fit=solve_bounded_huber_regression(A,y,l,u,o);
        if(!fit.complete())std::cerr<<"Exhaustive "<<trial<<" "<<fit.message<<" kkt "<<fit.relative_kkt<<'/'<<fit.scaled_gradient_kkt<<'\n';
        require(fit.complete()&&std::abs(fit.objective.value-best)<1e-10,"Independent exhaustive coupled piecewise convex optimum");
        max_gap=std::max(max_gap,std::abs(fit.objective.value-best));max_x=std::max(max_x,(fit.coefficients-expected).cwiseAbs().maxCoeff());
    }
    std::cout<<"24 exhaustive coupled residual/box pieces valid branches "<<branches<<" max objective difference "<<max_gap<<" parameter difference "<<max_x<<'\n';
}
void ranges(){
    Matrix A=Matrix::Ones(3,1);const double H=std::scalbn(1.,800);
    BoundedHuberOptions o;o.delta=1.;o.maximum_iterations=1000;
    auto fit=solve_bounded_huber_regression(A,v({H,-H,.1}),{}, {},o);
    if(!fit.complete())std::cerr<<"Huge clipped "<<fit.message<<" x "<<fit.coefficients.transpose()<<" KKT "<<fit.relative_kkt<<'/'<<fit.scaled_gradient_kkt<<'\n';
    require(fit.complete()&&std::abs(fit.coefficients(0)-.1)<1e-8&&fit.clipped_rows==2&&fit.accepted_updates>0,
        "Opposing huge clipped rows cancel without hiding small robust location and loss decrease");
    // Huge delta must not make a physically significant remaining gradient
    // look stationary simply because cancelling residuals dominate scale.
    o.delta=2.*H;o.maximum_iterations=0;
    fit=solve_bounded_huber_regression(A,v({H,-H,3.}),{}, {},o);
    require(!fit.complete()&&fit.relative_kkt<o.relative_kkt_tolerance&&fit.scaled_gradient_kkt>1.&&
        fit.coefficients(0)==0.,"Complementary standardized-column gradient detects hidden nonzero quadratic score");
    o.maximum_iterations=20;fit=solve_bounded_huber_regression(A,v({H,-H,3.}),{}, {},o);
    require(fit.complete()&&std::abs(fit.coefficients(0)-1.)<1e-14&&fit.coordinate_fallback_updates>0&&fit.scaled_gradient_kkt<1e-14,
        "Certified coordinate fallback restores true huge-cancellation quadratic optimum");

    const double tiny=std::numeric_limits<double>::denorm_min();
    A=Matrix::Ones(1,1);o={};o.delta=1.;o.observation_scale=v({tiny});
    fit=solve_bounded_huber_regression(A,v({1.}),{}, {},o);
    require(fit.complete()&&fit.coefficients(0)==1.&&fit.objective.fraction==0.,
        "Subnormal observation scale, standardized residual and weight range, actual fit");
    o={};o.delta=1.;const double y=std::scalbn(1.,-600);
    fit=solve_bounded_huber_regression(A,v({y}),{}, {},o);
    require(fit.complete()&&fit.coefficients(0)==y&&fit.objective.fraction==0.,
        "Tiny nonzero quadratic optimum below squared-objective materialization");
    // A genuinely out-of-range raw residual is harmless for a fixed box
    // coordinate; the clipped objective remains available in scaled units.
    A(0,0)=H;o={};o.delta=1.;fit=solve_bounded_huber_regression(A,v({0.}),v({H}),v({H}),o);
    require(fit.complete()&&std::isinf(fit.residual(0))&&std::isinf(fit.objective.value)&&fit.objective.fraction>0.&&fit.clipped_rows==1,
        "Fixed feasible coefficient with clipped raw residual beyond binary64");
    // Disparate independent coefficient units, exact robust scalar roots.
    A=Matrix::Zero(6,2);A(0,0)=A(1,0)=A(2,0)=std::scalbn(1.,900);A(3,1)=A(4,1)=A(5,1)=std::scalbn(1.,-900);
    fit=solve_bounded_huber_regression(A,v({0.,0.,10.,0.,0.,10.}),{}, {},o);
    require(fit.complete()&&std::abs(std::scalbn(fit.coefficients(0),900)-.5)<1e-7&&
        std::abs(std::scalbn(fit.coefficients(1),-900)-.5)<1e-7,
        "Standardized-column KKT invariant to 1800 binary exponents of independent coefficient units");
}
void identical_first_residual_extraction(){
    const int prior=std::fegetround();
    struct Restore{int mode;~Restore(){std::fesetround(mode);}} restore{prior};
    for(int mode:{FE_TONEAREST,FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}){
        require(std::fesetround(mode)==0,"Supported floating-point rounding mode");
        // The fixed box leaves exactly one objective/verifier evaluation.
        // Signed rows cover zero, a single component and long exact tails,
        // with both quadratic/clipped terms and raw reports beyond physical
        // binary64 range. The normalized first extraction and each later
        // exact component must remain consistent.
        for(int parts:{0,1,2,3,9}){
            const Eigen::Index p=parts==9?8:parts==3?2:1;
            Matrix A(2,p);Vector b(2),x=Vector::Ones(p);
            for(Eigen::Index i=0;i<2;++i){
                const double sign=i==0?1.:-1.;
                for(Eigen::Index j=0;j<p;++j)A(i,j)=std::scalbn(sign,-60*static_cast<int>(j));
                if(parts==0)b(i)=sign;
                else if(parts==1)b(i)=-sign*.25;
                else if(parts==2)b(i)=sign*0x1p-60;
                else b(i)=-std::scalbn(sign,parts==3?-120:-480);
            }
            BoundedHuberOptions o;o.delta=1.5;o.maximum_iterations=0;o.initial=x;
            const auto r=solve_bounded_huber_regression(A,b,x,x,o);
            require(r.complete()&&r.objective_evaluations==1&&r.iterations==0&&r.clipped_rows==0&&
                    r.residual(0)==(parts==0?0.:parts==1?1.25:1.)&&
                    r.residual(1)==(parts==0?0.:parts==1?-1.25:-1.),
                    "Exact leading report and signed zero or multi-component residual");
            require(r.objective.fraction==(parts==0?0.:parts==1?.78125:.5)&&
                    r.objective.exponent==(parts==0?0:1),
                    "Normalized exact quadratic loss from every residual component");
            if(parts==3){
                o.delta=.5;const auto c=solve_bounded_huber_regression(A,b,x,x,o);
                require(c.complete()&&c.clipped_rows==2&&c.objective.fraction==.75&&c.objective.exponent==0,
                        "Exact clipped loss retains same leading residual and tails");
            }
        }
        Matrix A=Matrix::Ones(2,1);Vector b=Vector::Zero(2),x=Vector::Ones(1);
        BoundedHuberOptions o;o.delta=1.;o.initial=x;o.maximum_iterations=0;
        A(0,0)=std::numeric_limits<double>::denorm_min();A(1,0)=-A(0,0);
        auto r=solve_bounded_huber_regression(A,b,x,x,o);
        require(r.complete()&&r.objective.fraction==.5&&r.objective.exponent==-2147&&r.clipped_rows==0,
                "Subnormal raw residual retains exponent-separated exact objective");
        A(0,0)=0x1p800;A(1,0)=-A(0,0);x(0)=0x1p800;o.initial=x;
        r=solve_bounded_huber_regression(A,b,x,x,o);
        require(r.complete()&&r.objective.fraction==.5&&r.objective.exponent==1602&&r.clipped_rows==2,
                "Raw residual beyond binary64 retains true clipping and exact normalized objective");
    }
}
void budgets(){
    const Matrix A=Matrix::Ones(3,1);const auto y=v({0.,0.,10.});BoundedHuberOptions o;o.delta=1.;
    o.maximum_iterations=0;auto f=solve_bounded_huber_regression(A,y,{}, {},o);
    require(!f.complete()&&f.status==NumericalStatus::max_iterations&&f.iterations==0&&f.objective_evaluations==1&&f.coefficients(0)==0.,
        "Outer zero budget certifies initial only");
    o={};o.delta=1.;o.maximum_objective_evaluations=1;f=solve_bounded_huber_regression(A,y,{}, {},o);
    require(!f.complete()&&f.status==NumericalStatus::max_iterations&&f.iterations==0&&f.objective_evaluations==1,
        "Actual objective evaluation cap");
    o={};o.delta=1.;o.maximum_passive_solves=0;f=solve_bounded_huber_regression(A,y,{}, {},o);
    require(!f.complete()&&f.status==NumericalStatus::max_iterations&&f.passive_solves==0&&f.coefficients(0)==0.,"Total inner passive solve cap");
    o={};o.delta=1.;o.maximum_inner_passive_solves=0;f=solve_bounded_huber_regression(A,y,{}, {},o);
    require(!f.complete()&&f.status==NumericalStatus::max_iterations&&f.iterations==0,"Zero per-inner budget");
    o={};o.delta=1.;o.maximum_passive_solves=1;f=solve_bounded_huber_regression(A,y,{}, {},o);
    require(f.passive_solves<=1&&f.coefficients.size()==1&&f.coefficients.allFinite(),"Exact actual passive budget across iterations preserves feasible point");
    o={};o.delta=1.;o.initial=v({2.});invalid([&]{solve_bounded_huber_regression(A,y,{},v({1.}),o);});
    o={};o.observation_scale=v({1.,0.,1.});invalid([&]{solve_bounded_huber_regression(A,y,{}, {},o);});
    o={};o.delta=0.;invalid([&]{solve_bounded_huber_regression(A,y,{}, {},o);});
    invalid([&]{solve_bounded_huber_regression(A,y,v({2.}),v({1.}));});
    o={};o.maximum_workspace_entries=2;bool length=false;try{solve_bounded_huber_regression(A,y,{}, {},o);}catch(const std::length_error&){length=true;}
    require(length,"Huber workspace entry cap");
}
void strict_represented_rank_cutoff(){
    BoundedHuberOptions o;o.maximum_iterations=0;
    // Dyadic diagonal matrices keep the reference singular values exact
    // after per-column power-of-two normalization, independently of
    // platform differences in a general SVD's final rounding.
    Matrix A=Matrix::Zero(4,4);A.diagonal()<<0x1.1p+0,0x1.08p+0,0x1.08p+0,0x1.08p+0;
    const double cutoff=0x1.f0f0f0f0f0f0fp-1; // exact positive product discrepancy 2^-57
    o.relative_rank_tolerance=cutoff;auto fit=solve_bounded_huber_regression(A,Vector::Zero(4),{},{},o);
    require(fit.complete()&&fit.data_rank==4&&fit.rank_available&&fit.objective_evaluations==1&&fit.iterations==0,
        "Strict positive product tie retains every repeated represented singular value");
    o.relative_rank_tolerance=std::nextafter(cutoff,1.);fit=solve_bounded_huber_regression(A,Vector::Zero(4),{},{},o);
    require(fit.complete()&&fit.data_rank==1,"Adjacent stronger rank cutoff excludes repeated weaker singular values");
    A=Matrix::Zero(2,2);A.diagonal()<<0x1.28p+0,0x1.1p+0;
    o.relative_rank_tolerance=0x1.d67c8a60dd67dp-1; // exact negative discrepancy -0x1.1p-54
    fit=solve_bounded_huber_regression(A,Vector::Zero(2),{},{},o);
    require(fit.complete()&&fit.rank_available&&fit.data_rank==1,"Strict negative product alias remains excluded");
    A.diagonal()<<1.5,1.125;o.relative_rank_tolerance=.75;
    fit=solve_bounded_huber_regression(A,Vector::Zero(2),{},{},o);
    require(fit.complete()&&fit.data_rank==1,"Genuine exact rank cutoff equality excluded");
    A.setZero();o.relative_rank_tolerance=0.;fit=solve_bounded_huber_regression(A,Vector::Zero(2),{},{},o);
    require(fit.complete()&&fit.rank_available&&fit.data_rank==0,"Zero design rank remains zero at numerical floor");
}

}
int main(){basic();scalar_family();coupled();exhaustive_small();ranges();identical_first_residual_extraction();budgets();strict_represented_rank_cutoff();}
