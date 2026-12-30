#include <control_library/box_nonlinear_least_squares.hpp>
#include <control_library/bounded_least_squares.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace control_library;
namespace {
using Clock=std::chrono::steady_clock;
struct Timed{BoxNonlinearLeastSquaresResult result;double ms;};
Timed run(const LeastSquaresProblem& problem,const Vector& x,const Vector& l,const Vector& u,BoxNonlinearLeastSquaresOptions o,bool warm){
    o.warm_start_inner=warm;const auto start=Clock::now();
    auto r=solve_box_nonlinear_least_squares(problem,x,l,u,o);
    const auto finish=Clock::now();
    if(!r.complete()){
        std::cerr<<"incomplete warm="<<warm<<" trials="<<r.trials<<" gradient="<<r.scaled_gradient<<" "<<r.message<<'\n';
        throw std::runtime_error("bounded nonlinear benchmark did not complete");
    }
    return {std::move(r),std::chrono::duration<double,std::milli>(finish-start).count()};
}
double median(std::vector<double> x){std::sort(x.begin(),x.end());return x[x.size()/2];}
double compare(const Timed& a,const Timed& b,const Vector& reference,double oracle){
    if(std::abs(a.result.objective.value-oracle)>1e-10*(1.+oracle)||
        std::abs(b.result.objective.value-oracle)>1e-10*(1.+oracle)||
        (a.result.solution-reference).norm()>1e-6*(1.+reference.norm())||
        (b.result.solution-reference).norm()>1e-6*(1.+reference.norm()))throw std::runtime_error("unmatched independent transformed objective");
    return std::max((a.result.solution-reference).norm(),(b.result.solution-reference).norm());
}
}
int main(){try{
    constexpr Eigen::Index p=12,m=48;
    std::mt19937_64 gen(0xe93b1);std::normal_distribution<double> normal(0.,1.);
    Matrix A(m,p);Vector target(p),l=Vector::Constant(p,-2.),u(p),x=Vector::Constant(p,-1.8);
    for(Eigen::Index i=0;i<A.size();++i)A.data()[i]=normal(gen);
    for(Eigen::Index j=0;j<p;++j){target(j)=std::exp(.5+.65*normal(gen));u(j)=j%3==0?.45:1.3;}
    const Vector b=A*target;
    const auto oracle=solve_bounded_least_squares(A,b,l.array().exp().matrix(),u.array().exp().matrix());
    if(!oracle.complete())throw std::runtime_error("independent transformed BVLS oracle unresolved");
    const Vector ref=oracle.coefficients.array().log().matrix();const double objective=.5*(A*oracle.coefficients-b).squaredNorm();
    LeastSquaresProblem f;
    f.residual=[&](const Vector& z){return Vector(A*z.array().exp().matrix()-b);};
    f.jacobian=[&](const Vector& z){return Matrix(A*z.array().exp().matrix().asDiagonal());};
    BoxNonlinearLeastSquaresOptions o;o.initial_damping=1e-10;o.maximum_trials=400;o.maximum_residual_evaluations=401;o.maximum_jacobian_evaluations=401;
    const auto warm=run(f,x,l,u,o,true),cold=run(f,x,l,u,o,false);double error=compare(warm,cold,ref,objective);
    std::vector<double> wt,ct,ratios;
    for(int repeat=0;repeat<9;++repeat){
        const auto first=run(f,x,l,u,o,repeat%2==0),second=run(f,x,l,u,o,repeat%2!=0);
        const auto& a=repeat%2==0?first:second;const auto& b0=repeat%2==0?second:first;
        error=std::max(error,compare(a,b0,ref,objective));wt.push_back(a.ms);ct.push_back(b0.ms);ratios.push_back(b0.ms/a.ms);
    }
    const auto [low,high]=std::minmax_element(ratios.begin(),ratios.end());
    std::cout<<std::setprecision(9)<<"rows="<<m<<" cols="<<p<<" objective="<<objective<<" max_reference_x_norm_error="<<error
        <<" warm_trials="<<warm.result.trials<<" cold_trials="<<cold.result.trials<<" warm_passive="<<warm.result.passive_solves<<" cold_passive="<<cold.result.passive_solves
        <<" warm_residual_calls="<<warm.result.residual_evaluations<<" cold_residual_calls="<<cold.result.residual_evaluations
        <<" warm_jacobian_calls="<<warm.result.jacobian_evaluations<<" cold_jacobian_calls="<<cold.result.jacobian_evaluations
        <<" warm_inner_starts="<<warm.result.inner_warm_starts<<" warm/cold_scaled_gradient="<<warm.result.scaled_gradient<<"/"<<cold.result.scaled_gradient
        <<"\nmedian_warm_ms="<<median(wt)<<" median_cold_ms="<<median(ct)<<" ratio_of_medians="<<median(ct)/median(wt)<<" paired_range=["<<*low<<","<<*high<<"]\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
