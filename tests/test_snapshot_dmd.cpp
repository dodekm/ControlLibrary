#include <control_library/snapshot_dmd.hpp>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

using namespace control_library;
namespace {
void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
void near(double x,double y,double tol,const char* why){
    if(!std::isfinite(x)||!std::isfinite(y)||std::abs(x-y)>tol){
        std::cerr<<why<<": "<<x<<" vs "<<y<<" tol "<<tol<<'\n';throw std::runtime_error(why);
    }
}
double relative(const Matrix& a,const Matrix& b){return (a-b).norm()/std::max(1.,b.norm());}
Matrix lifted(const SnapshotDMDResult& r){return r.input_pod.basis*r.transition*r.input_pod.basis.transpose();}
void exact_examples(){
    Matrix x(4,2);x<<2,0,-2,0,0,1,0,-1;
    Matrix A(2,2);A<<.5,.25,-.75,1.25;
    Matrix y=x*A.transpose();
    auto r=fit_snapshot_dmd(x,y);
    require(r.complete()&&r.transition_available&&r.input_pod.retained_order==2,"full rank");
    require(relative(lifted(r),A)<1e-14,"orientation");
    require(r.relative_one_step_error<1e-14&&r.relative_projected_fit_error<1e-14&&r.relative_output_projection_error<1e-14,"exact residual");
    require(r.used_orthogonal_scores&&r.score_qr_factorizations==0,"fast score solve");
    SnapshotDMDOptions o;o.pod.centering=SnapshotCentering::fixed_origin;
    o.pod.origin=Vector(2);o.pod.origin<<17,-9;
    o.pod.variable_scales=Vector(2);o.pod.variable_scales<<2,.5;
    const Matrix xp=(x*o.pod.variable_scales.asDiagonal()).rowwise()+o.pod.origin.transpose();
    const Matrix yp=(y*o.pod.variable_scales.asDiagonal()).rowwise()+o.pod.origin.transpose();
    r=fit_snapshot_dmd(xp,yp,o);
    require(r.complete()&&r.transition_available&&relative(lifted(r),A)<1e-14,"shared fixed origin and physical metric");
    // In a one-mode fit, cross-mode output energy is not a reduced-score
    // residual. Analytically Y1 = .5 X1 + X2, Y2 = X1.
    y.col(0)=.5*x.col(0)+x.col(1);y.col(1)=x.col(0);
    o=SnapshotDMDOptions{};o.pod.order=1;r=fit_snapshot_dmd(x,y,o);
    require(r.complete()&&r.transition_available&&r.input_pod.retained_order==1,"rank one fit");
    near(r.transition(0,0),.5,1e-15,"rank one slope");
    near(r.relative_projected_fit_error,std::sqrt(.5),1e-15,"projected error denominator");
    near(r.relative_output_projection_error,std::sqrt(8./12.),1e-15,"out of basis");
    near(r.relative_one_step_error,std::sqrt(10./12.),1e-15,"full one step");
    // Orthogonal output, zero projected target, no accidental shift.
    y.setZero();y.col(1)=x.col(0);r=fit_snapshot_dmd(x,y,o);
    require(r.complete()&&r.scaled_transition.isZero(0.)&&r.relative_projected_fit_error==0.,"zero projected target");
    near(r.relative_one_step_error,1.,1e-15,"all variation outside basis");
    x.setZero();o.pod.order=0;r=fit_snapshot_dmd(x,y,o);
    require(r.complete()&&r.transition_available&&r.input_pod.retained_order==0&&r.relative_one_step_error==1.,"zero rank baseline");
    y.setZero();r=fit_snapshot_dmd(x,y,o);
    require(r.complete()&&r.relative_one_step_error==0.&&r.relative_output_projection_error==0.,"zero rank and zero Y");
    o.pod.order=1;r=fit_snapshot_dmd(x,y,o);
    require(!r.complete()&&r.scaled_transition.size()==0,"rank budget");
    x=Matrix::Identity(2,2);y=x;r=fit_snapshot_dmd(x,y,o);
    require(!r.complete()&&r.input_pod.split_cluster,"unresolved tied cutoff");
    o.pod.order=0;r=fit_snapshot_dmd(x,y,o);
    require(r.complete()&&relative(lifted(r),Matrix::Identity(2,2))<1e-14,"full repeated cluster");
    Matrix xx(3,3);xx<<2,2,0,-2,-2,0,0,0,0;
    Matrix yy=.75*xx;r=fit_snapshot_dmd(xx,yy,o);
    require(r.complete()&&r.input_pod.numerical_rank==1,"duplicate columns");
    near(r.transition(0,0),.75,1e-14,"duplicate direction");
    o.prefer_orthogonal_scores=false;r=fit_snapshot_dmd(xx,yy,o);
    require(r.complete()&&!r.used_orthogonal_scores&&r.score_qr_factorizations==1,"forced direct QR");
    o.maximum_score_qr_factorizations=0;r=fit_snapshot_dmd(xx,yy,o);
    require(r.status==NumericalStatus::max_iterations&&r.score_qr_factorizations==0&&r.scaled_transition.size()==0,"QR budget");
}
void ranges(){
    Matrix x(2,1),y(2,1);x<<0x1p-900,-0x1p-900;y<<0x1p900,-0x1p900;
    auto r=fit_snapshot_dmd(x,y);
    require(r.complete()&&!r.transition_available&&r.transition.size()==0,"large operator exponent");
    near(r.scaled_transition(0,0),1.,1e-14,"scaled large operator");
    require(r.transition_exponent==1800&&r.relative_one_step_error<1e-14,"large exponent and fit");
    r=fit_snapshot_dmd(y,x);
    require(r.complete()&&!r.transition_available&&r.transition_exponent==-1800,"tiny operator exponent");
    near(r.scaled_transition(0,0),1.,1e-14,"scaled tiny operator");
    // The operator exponent cancels the scale difference correctly.
    SnapshotDMDOptions o;o.pod.variable_scales=Vector::Constant(1,0x1p-900);
    x<<0x1p900,-0x1p900;y=.5*x;r=fit_snapshot_dmd(x,y,o);
    require(r.complete()&&r.transition_available&&r.input_pod.snapshot_exponent==1801,"huge normalized coordinates");
    near(r.transition(0,0),.5,1e-14,"representable common operator");
    // Overflowing physical subtraction with a common fixed origin.
    o=SnapshotDMDOptions{};o.pod.centering=SnapshotCentering::fixed_origin;
    o.pod.origin=Vector::Constant(1,-0x1p1023);
    x<<0x1p1023,0.;y<<0.,-0x1p1022;
    r=fit_snapshot_dmd(x,y,o);
    require(r.complete()&&r.transition_available,"overflowing physical difference");
    near(r.transition(0,0),.5,1e-14,"fixed origin ratio");
    // A very small projected Y component beside unit out-of-basis energy.
    // Relative score error is sqrt(1/2), not zero after underflowed squares.
    Matrix a(2,2),b(2,2);a<<1.,0.,1.,0.;b<<1e-200,1.,0.,1.;
    r=fit_snapshot_dmd(a,b);
    require(r.complete()&&r.transition_available,"weak target coordinate");
    near(r.transition(0,0)/1e-200,.5,1e-14,"weak coefficient");
    near(r.relative_projected_fit_error,std::sqrt(.5),1e-14,"weak projected norm");
    require(r.relative_one_step_error==1.,"out of basis energy");
    // A weak but resolved target score beside a retained strong target.
    Matrix pair(4,2);pair<<2.,0.,-2.,0.,0.,1.,0.,-1.;
    Matrix two=pair;two.col(0)*=.25;two.col(1)*=1e-250;
    r=fit_snapshot_dmd(pair,two);
    require(r.complete()&&r.transition_available&&r.input_pod.retained_order==2,"mixed target column scales");
    const Matrix mixed=lifted(r);
    near(mixed(0,0),.25,1e-14,"strong target");
    near(mixed(1,1)/1e-250,1.,1e-14,"independently normalized weak target");
    b<<0x1p900,0.,0x1p-900,0.;
    r=fit_snapshot_dmd(a,b);
    require(!r.complete()&&r.scaled_transition.size()==0,"lost common output normalization");
    // A real regression found while developing this method: an ordinary
    // normalized score dot lost the unit contribution (map zero) and
    // unguarded QR introduced a huge spurious map. The original exact
    // least-squares cross product is 1, denominator is 3.
    x.resize(3,1);y.resize(3,1);x<<1,1,1;y<<0x1p700,1,-0x1p700;
    for(bool fast:{true,false}){
        o=SnapshotDMDOptions{};o.prefer_orthogonal_scores=fast;r=fit_snapshot_dmd(x,y,o);
        require(r.complete()&&r.transition_available&&r.exact_score_products==1,"original cross guard");
        near(r.transition(0,0),1./3.,1e-14,"hidden unit cross");
        require(fast?r.used_orthogonal_scores:r.guarded_qr_score_solves==1,"guarded score route");
        // All six permutations of the same original pairs are equivalent.
        std::array<int,3> order{{0,1,2}};const Vector yy=y.col(0);
        do{
            for(int i=0;i<3;++i)y(i,0)=yy(order[static_cast<std::size_t>(i)]);
            r=fit_snapshot_dmd(x,y,o);
            require(r.complete()&&r.transition_available,"pair permutation");
            near(r.transition(0,0),1./3.,1e-14,"permuted hidden cross");
        }while(std::next_permutation(order.begin(),order.end()));
        // Nonuniform X; exact raw cross = 2*3H + 3*5 + 6*(-H)
        // = 15, raw squared norm = 49.
        x<<2,3,6;y<<3.*0x1p700,5.,-0x1p700;
        r=fit_snapshot_dmd(x,y,o);
        require(r.complete()&&r.transition_available&&r.exact_score_products==1,"nonuniform original cross guard");
        near(r.transition(0,0),15./49.,1e-14,"original score prior to singular normalization");
        x<<1,1,1;y<<0x1p700,1,-0x1p700;
    }
    // Severe projection cancellation in fixed-origin coordinates. X span
    // is (1,-1) and the original physical Y difference is (H-1,H).
    // Both rounded normalized components are equal, but their projection
    // retains the one-unit origin difference in a separate exponent.
    const double H=0x1p700;
    o=SnapshotDMDOptions{};o.pod.centering=SnapshotCentering::fixed_origin;
    o.pod.origin=Vector(2);o.pod.origin<<1.,0.;
    a<<3.,-2.,-1.,2.;
    b<<H,H,H,H;r=fit_snapshot_dmd(a,b,o);
    require(r.complete()&&r.exact_projected_rows>=2,"guard original projection cancellation");
    // The fit is zero: identical target on opposite input rows. The
    // nonzero projected target is not a false zero-error result.
    near(r.relative_projected_fit_error,1.,1e-14,"cancelled but nonzero target");
}
void invalid(){
    Matrix x=Matrix::Identity(2,2),y=x;
    auto throws=[&](SnapshotDMDOptions o){
        bool caught=false;try{(void)fit_snapshot_dmd(x,y,o);}catch(const std::invalid_argument&){caught=true;}
        require(caught,"invalid option");
    };
    SnapshotDMDOptions o;o.pod.centering=SnapshotCentering::sample_mean;throws(o);
    o=SnapshotDMDOptions{};o.stationarity_tolerance=0.;throws(o);
    o=SnapshotDMDOptions{};o.pod.variable_scales=Vector::Constant(2,0.);throws(o);
    o=SnapshotDMDOptions{};o.pod.centering=SnapshotCentering::fixed_origin;throws(o);
    o=SnapshotDMDOptions{};o.pod.maximum_workspace_entries=10;
    bool caught=false;try{(void)fit_snapshot_dmd(x,y,o);}catch(const std::length_error&){caught=true;}require(caught,"workspace cap");
    o=SnapshotDMDOptions{};y(0,0)=std::numeric_limits<double>::quiet_NaN();throws(o);
    y=x;bool shape=false;try{(void)fit_snapshot_dmd(x,Matrix::Zero(3,2));}catch(const std::invalid_argument&){shape=true;}require(shape,"shape");
}
void references(){
    std::mt19937_64 rng(20261229);std::uniform_real_distribution<double> u(-1.,1.);
    double worst_operator=0.,worst_projection=0.,worst_fit=0.,worst_full=0.,worst_stationarity=0.,worst_route=0.;
    std::size_t grams=0,fast=0,qr=0;
    for(int trial=0;trial<120;++trial){
        const Eigen::Index m=trial<90?28+trial%37:5+trial%5,p=trial<90?3+trial%9:11+trial%7;
        Matrix x(m,p),y(m,p),map(p,p);
        for(Eigen::Index j=0;j<p;++j)for(Eigen::Index i=0;i<m;++i)x(i,j)=u(rng)/(1.+.4*j);
        for(Eigen::Index j=0;j<p;++j)for(Eigen::Index i=0;i<p;++i)map(i,j)=u(rng)/std::sqrt(static_cast<double>(p));
        y=x*map.transpose();
        for(Eigen::Index j=0;j<p;++j)for(Eigen::Index i=0;i<m;++i)y(i,j)+=.05*u(rng);
        SnapshotDMDOptions o;o.pod.order=1+trial%std::min(m,p);
        Matrix xp=x,yp=y;
        if(trial%2){
            o.pod.centering=SnapshotCentering::fixed_origin;
            o.pod.origin=Vector(p);o.pod.variable_scales=Vector(p);
            for(Eigen::Index j=0;j<p;++j){o.pod.origin(j)=u(rng);o.pod.variable_scales(j)=std::scalbn(1.,j%7-3);}
            xp=(x*o.pod.variable_scales.asDiagonal()).rowwise()+o.pod.origin.transpose();
            yp=(y*o.pod.variable_scales.asDiagonal()).rowwise()+o.pod.origin.transpose();
            x=(xp.rowwise()-o.pod.origin.transpose())*o.pod.variable_scales.cwiseInverse().asDiagonal();
            y=(yp.rowwise()-o.pod.origin.transpose())*o.pod.variable_scales.cwiseInverse().asDiagonal();
        }
        // Independent conventional direct SVD and fresh QR on original
        // projected scores in ordinary normalized physical units.
        Eigen::JacobiSVD<Matrix> svd(x,Eigen::ComputeThinV);
        const Matrix v=svd.matrixV().leftCols(o.pod.order);
        const Matrix zx=x*v,zy=y*v;
        Eigen::ColPivHouseholderQR<Matrix> direct(zx);
        const Matrix k=direct.solve(zy),fit=zx*k;
        const Matrix expected=v*k.transpose()*v.transpose();
        auto r=fit_snapshot_dmd(xp,yp,o);
        require(r.complete()&&r.transition_available,"randomized DMD");
        grams+=r.input_pod.used_gram;fast+=r.used_orthogonal_scores;
        worst_operator=std::max(worst_operator,relative(lifted(r),expected));
        worst_projection=std::max(worst_projection,std::abs(r.relative_output_projection_error-(y-zy*v.transpose()).norm()/y.norm()));
        worst_fit=std::max(worst_fit,std::abs(r.relative_projected_fit_error-(zy-fit).norm()/zy.norm()));
        worst_full=std::max(worst_full,std::abs(r.relative_one_step_error-(y-fit*v.transpose()).norm()/y.norm()));
        worst_stationarity=std::max(worst_stationarity,r.maximum_score_stationarity);
        o.prefer_orthogonal_scores=false;o.pod.prefer_gram=false;
        auto d=fit_snapshot_dmd(xp,yp,o);
        require(d.complete()&&d.transition_available&&d.score_qr_factorizations==1,"independent direct route");
        qr+=d.score_qr_factorizations;
        worst_route=std::max(worst_route,relative(lifted(r),lifted(d)));
    }
    std::cout<<"120 independent direct SVD/QR references, Gram "<<grams<<", score fast "<<fast<<", forced QR "<<qr
             <<"; max operator "<<worst_operator<<", projection "<<worst_projection<<", fit "<<worst_fit
             <<", one-step "<<worst_full<<", stationarity "<<worst_stationarity<<", route "<<worst_route<<'\n';
    require(worst_operator<1e-10&&worst_projection<1e-10&&worst_fit<1e-10&&worst_full<1e-10&&
            worst_stationarity<1e-10&&worst_route<1e-10,"independent references");
    require(fast>=90&&grams>=60&&qr==120,"route coverage");
}
} // namespace
int main(){exact_examples();ranges();invalid();references();std::cout<<"snapshot DMD passed\n";}
