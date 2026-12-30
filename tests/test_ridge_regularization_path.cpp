#include <control_library/ridge_regularization_path.hpp>
#include <Eigen/QR>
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
void analytical(){
    Matrix A=Matrix::Zero(2,2);A.diagonal()<<3.,4.;Vector b(2);b<<6.,8.;
    auto r=ridge_regularization_path(A,b,{0.,2.,2.,9.});
    check(r.complete()&&r.decompositions==1&&r.numerical_rank==2&&r.completed_points==4,"diagonal path");
    check(!r.points[0].gcv_available&&r.points[0].residual_degrees_of_freedom.value==0.,"interpolating GCV undefined");
    near(r.points[0].coefficients(0),2.,1e-14,"OLS first");near(r.points[0].coefficients(1),2.,1e-14,"OLS second");
    const auto& q=r.points[1];near(q.coefficients(0),18./13.,2e-15,"ridge first");near(q.coefficients(1),1.6,2e-15,"ridge second");
    const double df=9./13.+16./20.,nu=4./13.+4./20.,rss=std::pow(6.*4./13.,2)+std::pow(8.*4./20.,2);
    near(q.effective_degrees_of_freedom,df,2e-15,"df");near(q.residual_degrees_of_freedom.value,nu,2e-15,"residual df");
    near(q.residual_squared.value,rss,5e-15,"actual RSS");near(q.spectral_residual_squared.value,rss,5e-15,"spectral RSS");
    near(q.penalty_squared.value,std::pow(18./13.,2)+1.6*1.6,5e-15,"penalty norm");
    near(q.objective.value,rss+4.*q.penalty_squared.value,5e-15,"objective");
    near(q.generalized_cross_validation.value,2.*rss/(nu*nu),5e-15,"GCV");
    check(q.gcv_available&&q.generalized_cross_validation.value==r.points[2].generalized_cross_validation.value,"duplicate strength exact");
    const auto best=r.best_gcv_index;check(best==1||best==3,"first GCV tie selected");
    for(std::size_t i=0;i<r.points.size();++i)if(r.points[i].gcv_available)check(r.points[best].generalized_cross_validation.value<=r.points[i].generalized_cross_validation.value,"best GCV");
    RidgePathOptions o;o.reference.resize(2);o.reference<<1.,-2.;o.parameter_scales.resize(2);o.parameter_scales<<2.,.5;
    A.diagonal()<<2.,3.;b<<10.,1.;r=ridge_regularization_path(A,b,{2.},o);
    check(r.complete(),"physical scaled/reference ridge");
    near(r.points[0].coefficients(0),1.+2.*4.*8./20.,2e-15,"scaled first");
    near(r.points[0].coefficients(1),-2.+.5*1.5*7./6.25,2e-15,"scaled second");
    Matrix wide(1,2);wide<<1.,1.;Vector y(1);y<<5.;o.reference=Vector::Zero(2);o.parameter_scales<<2.,1.;
    r=ridge_regularization_path(wide,y,{0.,1.},o);
    check(r.complete()&&r.numerical_rank==1&&!r.points[0].gcv_available,"wide minimum norm/GCV");
    near(r.points[0].coefficients(0),4.,2e-15,"weighted min-norm first");near(r.points[0].coefficients(1),1.,2e-15,"weighted min-norm second");
    near(r.points[1].coefficients(0),20./6.,2e-15,"wide regularized first");near(r.points[1].coefficients(1),5./6.,2e-15,"wide regularized second");
    near(r.points[1].effective_degrees_of_freedom,5./6.,2e-15,"wide df");
    near(r.points[1].generalized_cross_validation.value,25.,3e-15,"wide GCV");
    Matrix zero=Matrix::Zero(3,2);Vector bz(3);bz<<1.,2.,3.;r=ridge_regularization_path(zero,bz,{0.,1.},o);
    check(r.complete()&&r.numerical_rank==0&&r.points[0].coefficients==o.reference&&r.points[1].coefficients==o.reference,"zero design");
    near(r.points[0].generalized_cross_validation.value,14./3.,2e-15,"zero design GCV");
    Matrix rank(2,2);rank<<1.,0.,0.,0x1p-30;b<<1.,1.;
    o={};o.relative_rank_tolerance=0x1p-20;r=ridge_regularization_path(rank,b,{0.,0x1p-30},o);
    check(r.complete()&&r.numerical_rank==1&&r.points[0].coefficients(1)==0.,"rank cutoff only lambda zero");
    relative(r.points[1].coefficients(1),0x1p29,1e-13,"positive lambda below rank cutoff contributes");
    // The rounded product 0.75*0.1 is exactly this represented second
    // singular value, but its exact represented product is strictly smaller.
    // Rank uses the sign of the original product difference, not a rounded tie.
    rank.diagonal()<<0x1.8p-1,0x1.3333333333334p-4;b=rank.diagonal();
    o.relative_rank_tolerance=0x1.999999999999ap-4;
    r=ridge_regularization_path(rank,b,{0.},o);
    check(r.complete()&&r.numerical_rank==2,"exact rank cutoff rounded-tie witness");
    near(r.points[0].coefficients(0),1.,2e-15,"rank tie first");
    near(r.points[0].coefficients(1),1.,2e-15,"rank tie second");

}
void randomized(){
    std::mt19937_64 gen(0x71dc1);std::normal_distribution<double> normal(0.,1.);
    std::size_t refs=0;double maxx=0.,maxrss=0.,maxdf=0.,maxgcv=0.,maxcert=0.;
    const std::vector<double> grid={0.,.002,.03,.2,.9,2.,10.,40.};
    for(int trial=0;trial<80;++trial){
        const Eigen::Index p=2+trial%9,n=trial%3==0?std::max<Eigen::Index>(1,p-2):p+3+trial%7;
        Matrix A(n,p);Vector b(n);RidgePathOptions o;o.parameter_scales.resize(p);o.reference.resize(p);
        for(Eigen::Index i=0;i<A.size();++i)A.data()[i]=normal(gen);
        for(Eigen::Index i=0;i<n;++i)b(i)=2.*normal(gen);
        for(Eigen::Index j=0;j<p;++j){o.parameter_scales(j)=std::exp(.5*normal(gen));o.reference(j)=.3*normal(gen);}
        const Matrix B=A*o.parameter_scales.asDiagonal();const Vector y=b-A*o.reference;
        const auto r=ridge_regularization_path(A,b,grid,o);
        if(!r.complete()){
            for(const auto& point:r.points)if(!point.complete())std::cerr<<"trial="<<trial<<" lambda="<<point.lambda<<" rel="<<point.relative_stationarity<<" corr="<<point.scaled_correction<<" "<<point.message<<'\n';
            throw std::runtime_error("random path status");
        }
        check(r.decompositions==1&&r.points_attempted==grid.size()&&r.numerical_rank==std::min(n,p),"random actual work/rank");
        for(std::size_t k=0;k<grid.size();++k){
            const auto l=grid[k];Matrix aug(n+p,p);aug.topRows(n)=B;aug.bottomRows(p)=l*Matrix::Identity(p,p);
            Vector rhs=Vector::Zero(n+p);rhs.head(n)=y;
            Eigen::CompleteOrthogonalDecomposition<Matrix> cod(aug);const Vector z=cod.solve(rhs);
            const Vector x=o.reference+o.parameter_scales.asDiagonal()*z;
            const auto& q=r.points[k];maxx=std::max(maxx,(q.coefficients-x).cwiseAbs().maxCoeff());
            check((q.coefficients-x).norm()<2e-8*(1.+x.norm()),"independent augmented COD coefficient");
            const double rss=(A*x-b).squaredNorm();maxrss=std::max(maxrss,std::abs(q.residual_squared.value-rss));
            near(q.residual_squared.value,rss,1e-10,"independent actual RSS");
            near(q.penalty_squared.value,z.squaredNorm(),1e-9,"independent penalty");
            near(q.objective.value,rss+l*l*z.squaredNorm(),1e-9,"independent objective");
            Matrix hats_rhs=Matrix::Zero(n+p,n);hats_rhs.topRows(n).setIdentity();
            const Matrix H=B*cod.solve(hats_rhs);const double df=H.trace();
            maxdf=std::max(maxdf,std::abs(q.effective_degrees_of_freedom-df));near(q.effective_degrees_of_freedom,df,1e-10,"independent hat trace");
            const double nu=static_cast<double>(n)-df;
            if(l==0.&&n<=p)check(!q.gcv_available,"interpolator undefined GCV");
            else{
                check(q.gcv_available,"positive residual degrees GCV");
                const double gcv=n*rss/(nu*nu);maxgcv=std::max(maxgcv,std::abs(q.generalized_cross_validation.value-gcv));
                near(q.generalized_cross_validation.value,gcv,1e-5,"independent GCV");
            }
            maxcert=std::max(maxcert,q.scaled_correction);++refs;
        }
    }
    std::cout<<"augmented COD references="<<refs<<" max_x="<<maxx<<" max_rss="<<maxrss<<" max_df="<<maxdf<<" max_gcv="<<maxgcv<<" max_correction="<<maxcert<<'\n';
}
void extremes(){
    Matrix A=Matrix::Identity(2,2);Vector b(2);b<<1.,3.;
    auto r=ridge_regularization_path(A,b,{0.,0x1p-600,0x1p600});
    check(!r.complete()&&r.points[0].complete()&&!r.points[0].gcv_available&&r.points[1].complete()&&r.points[1].gcv_available,"tiny lambda resolved despite underflowed lambda squared");
    const auto& tiny=r.points[1];
    check(tiny.residual_squared.value==0.&&tiny.spectral_residual_squared.value==0.&&tiny.spectral_residual_squared.fraction>0.&&tiny.spectral_residual_squared.exponent<-2300,"actual vs spectral subnormal residual");
    check(tiny.residual_degrees_of_freedom.value==0.&&tiny.residual_degrees_of_freedom.fraction>0.&&tiny.residual_degrees_of_freedom.exponent<-1100,"direct scaled residual degrees");
    near(tiny.generalized_cross_validation.value,5.,1e-14,"finite nonzero GCV from individually underflowed numerator/denominator");
    check(r.points[2].status==NumericalStatus::numerical_failure&&r.points[2].coefficients.size()==0,"nonrepresentable nonzero coefficient not success");
    RidgePathOptions o;o.parameter_scales.resize(2);o.parameter_scales<<0x1p900,0x1p-900;
    A.diagonal()<<0x1p-900,0x1p900;b<<2.,3.;r=ridge_regularization_path(A,b,{1.},o);
    check(r.complete(),"opposite physical coefficient scales");
    relative(r.points[0].coefficients(0),0x1p900,1e-14,"large physical coefficient");
    relative(r.points[0].coefficients(1),1.5*0x1p-900,1e-14,"small physical coefficient");
    A.diagonal().setConstant(0x1p900);b<<0x1p900,0x1p901;
    r=ridge_regularization_path(A,b,{0x1p900});check(r.complete(),"huge design and lambda");
    near(r.points[0].coefficients(0),.5,1e-14,"huge lambda first");near(r.points[0].coefficients(1),1.,1e-14,"huge lambda second");
    check(r.points[0].objective.value==inf&&r.points[0].objective.fraction>0.&&r.points[0].objective.exponent>1700,"scaled actual objective");
    // Huge canceled reference correction cannot be reported as a successful
    // estimate when it does not survive in the physical coefficient vector.
    Matrix row(1,2);row<<1.,1.;Vector rb(1);rb<<0x1p800;o={};o.reference.resize(2);o.reference<<0x1p800,1.;
    r=ridge_regularization_path(row,rb,{1.},o);
    check(!r.complete()&&r.points[0].status==NumericalStatus::tolerance_not_met&&r.points[0].scaled_correction>1e-3,"lost physical reference correction detected");
    // Opposing huge observations plus a hidden unit reference correction:
    // the true unregularized coefficient is 0. A false nonzero fit must not
    // pass merely because its relative raw score is tiny.
    Matrix column=Matrix::Ones(2,1);Vector y(2);y<<0x1p800,-0x1p800;o={};o.reference=Vector::Ones(1);
    r=ridge_regularization_path(column,y,{0.,1.},o);
    check(r.complete()&&r.points[0].coefficients(0)==0.,"exact scalar hidden score recovered");
    near(r.points[1].coefficients(0),1./3.,2e-15,"exact scalar positive lambda hidden score");
    column=Matrix::Ones(1,1);y=Vector::Constant(1,0x1p800);o.reference=Vector::Constant(1,-0x1p800);
    r=ridge_regularization_path(column,y,{1.},o);
    check(r.complete()&&r.points[0].coefficients(0)==0.,"exact scalar opposing reference recovered");
}
// A long grid must report the same actual residual/penalty, spectral and
// stationarity diagnostics as individual paths, even when coefficients
// move between exact, ordinary and zero residual-evaluation routes.
bool equal_bits(double a,double b){return std::memcmp(&a,&b,sizeof(double))==0;}
bool equal_quantity(const RidgePathQuantity& a,const RidgePathQuantity& b){
    return equal_bits(a.value,b.value)&&equal_bits(a.fraction,b.fraction)&&a.exponent==b.exponent;
}
void same_point(const RidgePathPoint& a,const RidgePathPoint& b){
    check(equal_bits(a.lambda,b.lambda)&&a.coefficients.size()==b.coefficients.size()&&
        (!a.coefficients.size()||std::memcmp(a.coefficients.data(),b.coefficients.data(),
          static_cast<std::size_t>(a.coefficients.size())*sizeof(double))==0),"ridge repeated workspace coefficients");
    check(equal_quantity(a.residual_squared,b.residual_squared)&&equal_quantity(a.penalty_squared,b.penalty_squared)&&
        equal_quantity(a.objective,b.objective)&&equal_quantity(a.spectral_residual_squared,b.spectral_residual_squared)&&
        equal_bits(a.effective_degrees_of_freedom,b.effective_degrees_of_freedom)&&
        equal_quantity(a.residual_degrees_of_freedom,b.residual_degrees_of_freedom)&&
        equal_quantity(a.generalized_cross_validation,b.generalized_cross_validation)&&a.gcv_available==b.gcv_available&&
        equal_bits(a.relative_stationarity,b.relative_stationarity)&&equal_bits(a.scaled_correction,b.scaled_correction)&&
        a.status==b.status&&a.message==b.message,"ridge repeated workspace diagnostics");
}
void reused_residual_workspaces(){
    const std::vector<double> grid={1.,0.,0x1p250,1.,0x1p-200,1.,0.};
    Matrix A(4,2);A<<1.,2.,3.,1.,0.,2.,-1.,1.;Vector b(4);b<<3.,-4.,1.,.5;
    RidgePathOptions o;
    for(int fixture=0;fixture<5;++fixture){
        if(fixture==1)o.reference=Vector::Constant(2,.125);
        if(fixture==2){A.setZero();o.reference=Vector::Zero(2);}
        if(fixture==3){A=Matrix::Ones(2,1);b.resize(2);b<<0x1p800,-0x1p800;o.reference=Vector::Ones(1);}
        if(fixture==4){A.resize(2,1);A<<1.,2.;b<<1.,-2.;o.reference=Vector::Zero(1);}
        const auto all=ridge_regularization_path(A,b,grid,o);
        check(all.decompositions==1&&all.points_attempted==grid.size(),"ridge repeated workspace attempted count");
        for(std::size_t k=0;k<grid.size();++k){const auto single=ridge_regularization_path(A,b,{grid[k]},o);same_point(all.points[k],single.points[0]);}
        check(all.points[0].coefficients.size()>0,"ridge workspace represented point");
        o.maximum_points=3;const auto prefix=ridge_regularization_path(A,b,grid,o);
        check(prefix.points_attempted==3&&prefix.decompositions==1&&prefix.status==NumericalStatus::max_iterations,"ridge workspace budget prefix");
        for(std::size_t k=0;k<3;++k)same_point(all.points[k],prefix.points[k]);
        for(std::size_t k=3;k<grid.size();++k)check(prefix.points[k].coefficients.size()==0,"ridge workspace unattempted suffix");
        o.maximum_points=100000;
    }
    o.maximum_points=0;const auto no_work=ridge_regularization_path(A,b,grid,o);
    check(no_work.points_attempted==0&&no_work.decompositions==0,"ridge workspace no-work exit");
}
void reused_scalar_original_products(){
    const std::vector<double> grid={0.,1.,.5,2.,0x1p-500,0x1p500,1.,0.};
    Matrix A(64,1);Vector b(64);for(Eigen::Index i=0;i<64;++i){A(i,0)=.25*(i+1);b(i)=2.*A(i,0)+.125*(i%3-1);}
    RidgePathOptions o;o.parameter_scales=Vector::Constant(1,1.1);o.reference=Vector::Constant(1,.125);
    for(int fixture=0;fixture<5;++fixture){
        if(fixture==1){A.setOnes();b.setZero();b(0)=0x1p800;b(1)=1.;b(2)=-0x1p800;}
        if(fixture==2){A.setZero();o.reference=Vector::Constant(1,3.);}
        // Force positive and negative rebase of four-factor terms. This
        // must continue to use the original per-point scaled reductions.
        if(fixture==3){A.setConstant(0x1p800);b.setConstant(0x1p799);o.parameter_scales(0)=0x1p900;o.reference(0)=0.;}
        if(fixture==4){A.setConstant(0x1p-900);b.setConstant(0x1p-901);o.parameter_scales(0)=0x1p-900;}
        const auto all=ridge_regularization_path(A,b,grid,o);
        check(all.decompositions==1&&all.points_attempted==grid.size(),"scalar path invariant products attempted work");
        for(std::size_t k=0;k<grid.size();++k) {
            const auto one=ridge_regularization_path(A,b,{grid[k]},o);
            same_point(all.points[k],one.points.front());
        }
        o.maximum_points=4;const auto prefix=ridge_regularization_path(A,b,grid,o);
        check(prefix.points_attempted==4&&prefix.status==NumericalStatus::max_iterations,"scalar point-budget prefix");
        for(std::size_t k=0;k<4;++k)same_point(all.points[k],prefix.points[k]);
        o.maximum_points=100000;
    }
}

void budgets(){
    Matrix A=Matrix::Identity(3,3);Vector b=Vector::Ones(3);RidgePathOptions o;o.maximum_points=2;
    auto r=ridge_regularization_path(A,b,{0.,1.,2.},o);
    check(r.status==NumericalStatus::max_iterations&&r.decompositions==1&&r.points_attempted==2&&r.completed_points==2&&!r.points[2].complete(),"actual point cap");
    o={};o.maximum_retained_coefficient_entries=3;r=ridge_regularization_path(A,b,{0.,1.,2.},o);
    check(r.status==NumericalStatus::max_iterations&&r.points_attempted==1&&r.points[1].coefficients.size()==0,"actual retained cap");
    o={};o.maximum_points=0;r=ridge_regularization_path(A,b,{0.},o);
    check(r.status==NumericalStatus::max_iterations&&r.decompositions==0&&r.points_attempted==0,"zero work cap");
    bool threw=false;try{o={};o.parameter_scales=Vector::Zero(3);(void)ridge_regularization_path(A,b,{1.},o);}catch(const std::invalid_argument&){threw=true;}check(threw,"zero physical scale");
    threw=false;try{(void)ridge_regularization_path(A,b,{-1.});}catch(const std::invalid_argument&){threw=true;}check(threw,"negative lambda");
    threw=false;try{o={};o.maximum_grid_points=1;(void)ridge_regularization_path(A,b,{0.,1.},o);}catch(const std::length_error&){threw=true;}check(threw,"grid metadata cap");
    threw=false;try{o={};o.maximum_workspace_entries=8;(void)ridge_regularization_path(A,b,{1.},o);}catch(const std::length_error&){threw=true;}check(threw,"workspace cap");
}
}
int main(){try{analytical();randomized();extremes();reused_residual_workspaces();reused_scalar_original_products();budgets();std::cout<<"Ridge regularization path tests passed\n";return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
