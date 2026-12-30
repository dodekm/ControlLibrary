#include <control_library/snapshot_pod.hpp>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace control_library;
namespace {
using Index=Eigen::Index;
constexpr double inf=std::numeric_limits<double>::infinity();
void check(bool yes,const char* what){if(!yes)throw std::runtime_error(what);}
void near(double got,double want,double tol,const char* what){
    if(!std::isfinite(got)||std::abs(got-want)>tol*(1.+std::abs(want))){
        std::cerr<<what<<" actual="<<got<<" expected="<<want<<'\n';throw std::runtime_error(what);}
}
void relative(double got,double want,double tol,const char* what){
    if(!std::isfinite(got)||std::abs(got-want)>tol*std::abs(want)){
        std::cerr<<what<<" actual="<<got<<" expected="<<want<<'\n';throw std::runtime_error(what);}
}
Matrix projector(const Matrix& v){return v*v.transpose();}
Vector physical_scores(const SnapshotPODResult& r,const Vector& x){
    Vector s=project_snapshot_pod(r,x);for(Index i=0;i<s.size();++i)s(i)=std::scalbn(s(i),r.snapshot_exponent);return s;
}
void rational(){
    Matrix X(4,2);X<<2.,0.,-2.,0.,0.,1.,0.,-1.;
    SnapshotPODOptions o;o.order=1;auto r=fit_snapshot_pod(X,o);
    check(r.complete()&&r.retained_order==1&&r.numerical_rank==2&&r.working_rows==3&&r.center.isZero(0.),"analytical centered PCA");
    near(r.singular_values(0),std::sqrt(8.),1e-14,"first PCA singular");
    near(r.singular_values(1),std::sqrt(2.),1e-14,"second PCA singular");
    near(r.explained_energy_fraction,.8,1e-14,"retained energy");
    near(r.relative_reconstruction_error,std::sqrt(.2),1e-14,"projection tail");
    near(r.relative_spectral_tail,std::sqrt(.2),1e-14,"spectral tail");
    Matrix expected=Matrix::Zero(2,2);expected(0,0)=1.;
    check((projector(r.basis)-expected).norm()<1e-14,"retained physical direction");
    Vector sample(2);sample<<3.,5.;
    const auto c=physical_scores(r,sample);near(std::abs(c(0)),3.,1e-14,"project physical sample");
    Vector reconstructed=reconstruct_snapshot_pod(r,project_snapshot_pod(r,sample));
    near(reconstructed(0),3.,1e-14,"lift first coordinate");near(reconstructed(1),0.,1e-14,"discarded coordinate");
    o.variable_scales.resize(2);o.variable_scales<<2.,1.;
    r=fit_snapshot_pod(X,o);
    check(!r.complete()&&r.status==NumericalStatus::tolerance_not_met&&r.split_cluster&&r.basis.cols()==0,"tied cutoff rejected");
    o.order=0;r=fit_snapshot_pod(X,o);
    check(r.complete()&&r.retained_order==2&&(projector(r.basis)-Matrix::Identity(2,2)).norm()<1e-14,"retain entire tied subspace");
    check((reconstruct_snapshot_pod(r,project_snapshot_pod(r,sample))-sample).norm()<1e-14,"full scaled reconstruct");

    X.resize(2,2);X<<3.,2.,5.,2.;
    o={};o.centering=SnapshotCentering::fixed_origin;o.origin.resize(2);o.origin<<1.,2.;
    o.variable_scales.resize(2);o.variable_scales<<2.,1.;
    r=fit_snapshot_pod(X,o);check(r.complete()&&r.retained_order==1&&r.working_rows==2&&r.center==o.origin,"known physical origin");
    near(r.singular_values(0),std::sqrt(5.),1e-14,"fixed origin scaled energy");
    sample<<7.,6.;reconstructed=reconstruct_snapshot_pod(r,project_snapshot_pod(r,sample));
    near(reconstructed(0),7.,1e-14,"fixed origin lift");near(reconstructed(1),2.,1e-14,"fixed origin preserves affine offset");
    o.origin.resize(0);o.centering=SnapshotCentering::uncentered;
    r=fit_snapshot_pod(X,o);check(r.complete()&&r.center.isZero(0.)&&r.numerical_rank==2,"uncentered means no affine origin");

    X.resize(1,2);X<<0x1p800,0x1p-800;o={};r=fit_snapshot_pod(X,o);
    check(r.complete()&&r.retained_order==0&&r.working_rows==0&&r.scaled_singular_values.size()==0&&r.relative_reconstruction_error==0.&&r.explained_energy_fraction==0.,"one centered sample zero energy");
    const auto empty=project_snapshot_pod(r,X.row(0).transpose());check(empty.size()==0,"empty projection");
    check(reconstruct_snapshot_pod(r,empty)==X.row(0).transpose(),"zero-order reconstruct center");
    X=Matrix::Constant(5,2,7.);r=fit_snapshot_pod(X);
    check(r.complete()&&r.numerical_rank==0&&r.retained_order==0&&r.relative_reconstruction_error==0.,"constant snapshots zero energy");
    o.order=1;r=fit_snapshot_pod(X,o);check(!r.complete()&&r.status==NumericalStatus::tolerance_not_met,"nonzero requested order on zero energy");
}
void range_rank_projection(){
    const double H=0x1p800,U=0x1p748;
    Matrix X(3,1);X<<H,H,H+U;
    auto r=fit_snapshot_pod(X);
    check(r.complete()&&r.center(0)==H&&r.exact_center_columns==1&&r.retained_order==1,"huge nearly constant sample mean");
    relative(r.singular_values(0),U*std::sqrt(2./3.),2e-14,"small centered variance at large offset");
    relative(std::scalbn(r.scaled_center_offset(0),r.snapshot_exponent),U/3.,2e-14,"retained unrounded mean tail");
    for(Index i=0;i<3;++i)check(reconstruct_snapshot_pod(r,project_snapshot_pod(r,X.row(i).transpose()))==X.row(i).transpose(),"huge centered reconstruction");
    X<<H,1.,-H;r=fit_snapshot_pod(X);
    check(r.complete()&&r.center(0)==1./3.&&r.exact_center_columns==1,"exact hidden sample mean");
    relative(r.singular_values(0),std::sqrt(2.)*H,2e-14,"hidden mean singular energy");
    near(reconstruct_snapshot_pod(r,project_snapshot_pod(r,Vector::Ones(1)))(0),1.,1e-14,"hidden mean affine reconstruction");

    X=Matrix::Zero(4,2);X(0,0)=2.*0x1p-900;X(1,0)=-2.*0x1p-900;X(2,1)=0x1p900;X(3,1)=-0x1p900;
    SnapshotPODOptions o;o.variable_scales.resize(2);o.variable_scales<<0x1p-900,0x1p900;o.order=1;
    r=fit_snapshot_pod(X,o);check(r.complete()&&r.numerical_rank==2,"opposite extreme variable scales normalized");
    near(r.singular_values(0),std::sqrt(8.),1e-14,"extreme units spectrum");
    near(r.singular_values(1),std::sqrt(2.),1e-14,"extreme weak normalized spectrum");
    Vector b(2);b<<3.*0x1p-900,0x1p900;const auto lifted=reconstruct_snapshot_pod(r,project_snapshot_pod(r,b));
    relative(lifted(0),b(0),2e-14,"extreme physical lift");check(lifted(1)==0.,"discard extreme physical variable");

    X.resize(1,1);X(0,0)=0x1p900;o={};o.centering=SnapshotCentering::uncentered;o.variable_scales=Vector::Constant(1,0x1p-900);
    r=fit_snapshot_pod(X,o);
    check(r.complete()&&r.numerical_rank==1&&std::isinf(r.singular_values(0))&&r.snapshot_exponent==1801&&r.scaled_singular_values(0)==.5,"scaled singular above physical range");
    check(reconstruct_snapshot_pod(r,project_snapshot_pod(r,X.row(0).transpose()))(0)==X(0,0),"above-range normalized transform");
    X(0,0)=0x1p-900;o.variable_scales(0)=0x1p900;r=fit_snapshot_pod(X,o);
    check(r.complete()&&r.numerical_rank==1&&r.singular_values(0)==0.&&r.snapshot_exponent==-1799&&r.scaled_singular_values(0)==.5,"scaled singular below physical range");
    check(reconstruct_snapshot_pod(r,project_snapshot_pod(r,X.row(0).transpose()))(0)==X(0,0),"below-range normalized transform");
    X=Matrix::Zero(2,2);X(0,0)=0x1p900;X(1,1)=0x1p-900;o.variable_scales.resize(2);o.variable_scales<<0x1p-900,0x1p900;
    r=fit_snapshot_pod(X,o);check(!r.complete()&&r.lost_scaled_entries==1&&r.basis.cols()==0,"lost normalized component explicitly rejected");

    X=Matrix::Zero(8,2);X(0,0)=1.;X(1,1)=1e-12;o={};o.centering=SnapshotCentering::uncentered;
    r=fit_snapshot_pod(X,o);
    check(r.complete()&&r.gram_factorizations==1&&r.direct_svd_factorizations==1&&!r.used_gram&&r.numerical_rank==1,"weak spectrum Gram falls back");
    o.relative_rank_tolerance=0.;r=fit_snapshot_pod(X,o);
    check(r.complete()&&r.numerical_rank==2&&r.retained_order==2&&!r.used_gram,"direct SVD resolves weak positive diagonal");
    relative(r.singular_values(1),1e-12,1e-14,"weak singular value not squared away");
    X(1,1)=1.;o.order=1;r=fit_snapshot_pod(X,o);
    check(!r.complete()&&r.split_cluster&&r.gram_factorizations==1&&r.direct_svd_factorizations==1,"rectangular tied cutoff direct confirmation");
    o.order=0;r=fit_snapshot_pod(X,o);check(r.complete()&&r.used_gram&&r.retained_order==2,"entire tied Gram subspace");
    // Centered wide dictionary with exact rank deficiency must not
    // manufacture small positive modes from a squared spectrum.
    X.resize(3,8);for(Index j=0;j<X.cols();++j){X(0,j)=static_cast<double>(j+1);X(1,j)=0.;X(2,j)=-X(0,j);}
    o={};r=fit_snapshot_pod(X,o);check(r.complete()&&r.numerical_rank==1&&!r.used_gram&&r.direct_svd_factorizations==1,"wide rank-deficient direct fallback");

    // A concrete cancellation lead in a held-out projection: its
    // normalized basis is span(1,1,1), and the actual coordinate is
    // the small remaining unit after opposing large products.
    X=Matrix::Ones(1,3);o={};o.centering=SnapshotCentering::uncentered;
    r=fit_snapshot_pod(X,o);check(r.complete()&&r.retained_order==1,"projection cancellation fixture basis");
    b.resize(3);b<<H,1.,-H;
    const auto actual=physical_scores(r,b);
    near(actual(0),r.basis(1,0),1e-12,"held-out original cancellation projection");
    // A nonzero fixed physical origin also contributes to the small
    // residual between opposing huge projected observations. A rounded
    // x-origin subtraction alone erases both unit origins.
    X.resize(1,3);X<<2.,1.,2.;o.centering=SnapshotCentering::fixed_origin;
    o.origin.resize(3);o.origin<<1.,0.,1.;
    r=fit_snapshot_pod(X,o);
    check(r.complete()&&r.retained_order==1,"affine projection cancellation fixture");
    near(physical_scores(r,b)(0),-r.basis(1,0),1e-12,"held-out affine origin cancellation");
    // Exact cancelling products in the physical lift, plus a small
    // third retained contribution. Build coordinates from represented
    // basis coefficients so the cancellation is algebraically exact.
    X.resize(4,3);X<<1.,2.,3.,-2.,1.,4.,.5,-1.,2.,3.,.4,-2.;
    o={};o.centering=SnapshotCentering::uncentered;r=fit_snapshot_pod(X,o);
    check(r.complete()&&r.retained_order==3,"full reconstruction cancellation fixture");
    Vector coords(3);coords<<std::scalbn(r.basis(0,2),800),1.,-std::scalbn(r.basis(0,0),800);
    near(reconstruct_snapshot_pod(r,coords)(0),std::scalbn(r.basis(0,1),r.snapshot_exponent),1e-12,"physical lift hidden term");
    X.resize(1,1);X(0,0)=0x0.a12b62d39f5abp-1022;o={};o.centering=SnapshotCentering::uncentered;o.variable_scales=Vector::Constant(1,X(0,0));
    r=fit_snapshot_pod(X,o);
    check(r.complete()&&r.snapshot_exponent==1&&r.retained_order==1,"subnormal lift fixture");
    coords.resize(1);coords(0)=std::copysign(0x1.9442439a40dfep-2,r.basis(0,0));
    check(reconstruct_snapshot_pod(r,coords)(0)==0x0.7f4117da74ec7p-1022,"physical lift direct subnormal rounding");
}
struct Reference {Vector center,singular;Matrix basis;double error,energy;};
Reference independent(const Matrix& X,const SnapshotPODOptions& o,Index k){
    const Index m=X.rows(),n=X.cols();Vector center=Vector::Zero(n),scales=o.variable_scales.size()?o.variable_scales:Vector::Ones(n);
    Matrix z(m,n);
    for(Index j=0;j<n;++j){
        long double mu=0.;
        if(o.centering==SnapshotCentering::sample_mean){for(Index i=0;i<m;++i)mu+=static_cast<long double>(X(i,j));mu/=static_cast<long double>(m);}
        else if(o.centering==SnapshotCentering::fixed_origin)mu=o.origin(j);
        center(j)=static_cast<double>(mu);
        for(Index i=0;i<m;++i)z(i,j)=static_cast<double>((static_cast<long double>(X(i,j))-mu)/scales(j));
    }
    Eigen::JacobiSVD<Matrix> svd(z,Eigen::ComputeThinV);
    const Matrix v=svd.matrixV().leftCols(k),scores=z*v;
    return {center,svd.singularValues(),v,(z-scores*v.transpose()).norm()/z.norm(),scores.squaredNorm()/z.squaredNorm()};
}
void random_references(){
    std::mt19937_64 gen(0x932a518);std::normal_distribution<double> normal(0.,1.);
    std::size_t refs=0,gram=0,wide=0,tall=0,direct=0;double max_s=0.,max_subspace=0.,max_recon=0.,max_energy=0.,max_center=0.,max_map=0.;
    for(int t=0;t<100;++t){
        const bool is_wide=t%2;
        const Index m=is_wide?7+t%5:45+t%11,n=is_wide?45+t%11:7+t%5,k=1+t%4;
        Matrix X(m,n);SnapshotPODOptions o;o.variable_scales.resize(n);o.order=k;
        if(t%3==0)o.centering=SnapshotCentering::uncentered;
        else if(t%3==1){o.centering=SnapshotCentering::fixed_origin;o.origin=Vector::LinSpaced(n,-.2,.3);}
        for(Index j=0;j<n;++j){
            o.variable_scales(j)=std::ldexp(1.,static_cast<int>(j%9)-4);
            for(Index i=0;i<m;++i)X(i,j)=o.variable_scales(j)*((1.+.04*static_cast<double>(is_wide?i:j))*normal(gen)+.3*normal(gen));
            if(o.centering==SnapshotCentering::sample_mean)X.col(j).array()+=o.variable_scales(j)*.8;
        }
        const auto ref=independent(X,o,k);const auto r=fit_snapshot_pod(X,o);
        o.prefer_gram=false;const auto fallback=fit_snapshot_pod(X,o);
        if(!r.complete()||!fallback.complete())std::cerr<<"trial "<<t<<" guard "<<r.message<<" direct "<<fallback.message<<'\n';
        check(r.complete()&&fallback.complete()&&r.retained_order==k&&fallback.retained_order==k,"independent random POD reference");
        if(r.used_gram){++gram;if(is_wide)++wide;else ++tall;}else ++direct;
        const Index d=r.singular_values.size();
        max_s=std::max(max_s,(r.singular_values-ref.singular.head(d)).norm()/ref.singular(0));
        max_s=std::max(max_s,(fallback.singular_values-ref.singular.head(d)).norm()/ref.singular(0));
        max_subspace=std::max(max_subspace,(projector(r.basis)-projector(ref.basis)).norm());
        max_subspace=std::max(max_subspace,(projector(fallback.basis)-projector(ref.basis)).norm());
        max_recon=std::max(max_recon,std::abs(r.relative_reconstruction_error-ref.error));
        max_energy=std::max(max_energy,std::abs(r.explained_energy_fraction-ref.energy));
        max_center=std::max(max_center,(r.center-ref.center).norm()/(1.+ref.center.norm()));
        const Vector row=X.row(t%m).transpose();
        const Vector z=(row-ref.center).cwiseQuotient(o.variable_scales);
        const Vector expected=ref.center+(o.variable_scales.array()*(ref.basis*(ref.basis.transpose()*z)).array()).matrix();
        const Vector actual=reconstruct_snapshot_pod(r,project_snapshot_pod(r,row));
        max_map=std::max(max_map,(actual-expected).norm()/(1.+expected.norm()));
        check(r.orthogonality_error<=o.verification_tolerance&&r.maximum_mode_error<=o.verification_tolerance,"retained verification diagnostics");
        if(r.used_gram)check(r.gram_relative_error_estimate<=o.gram_relative_spectrum_tolerance&&r.gram_subspace_error_estimate<=o.gram_subspace_tolerance&&r.direct_svd_factorizations==0,"Gram screening diagnostics");
        ++refs;
    }
    check(gram>50&&wide>15&&tall>15,"both rectangular Gram paths exercised");
    check(max_s<1e-12&&max_subspace<1e-10&&max_recon<1e-12&&max_energy<1e-12&&max_center<1e-12&&max_map<1e-10,"independent random reference tolerances");
    std::cout<<"reference_cases="<<refs<<" gram="<<gram<<" tall="<<tall<<" wide="<<wide<<" direct="<<direct
        <<" max_spectrum="<<max_s<<" max_subspace="<<max_subspace<<" max_reconstruction="<<max_recon
        <<" max_energy="<<max_energy<<" max_center="<<max_center<<" max_affine_map="<<max_map<<'\n';
}
void exact_center_compression(){
    // Ordinary centered observations with exact dyadic symmetric pairs
    // have the same normalized contrasts as their translated samples.
    Matrix x(4,2);x<<2.,.5,-1.,1.,-2.,-.5,1.,-1.;
    SnapshotPODOptions o;
    const auto a=fit_snapshot_pod(x,o),b=fit_snapshot_pod((x.array()+64.).matrix(),o);
    check(a.complete()&&b.complete()&&a.exact_center_columns==2&&b.exact_center_columns==0&&
          a.center.isZero(0.)&&b.center.isConstant(64.,0.)&&
          a.scaled_center_offset.isZero(0.)&&b.scaled_center_offset.isZero(0.)&&
          a.scaled_singular_values==b.scaled_singular_values&&a.basis==b.basis,
          "Exact symmetric mean compression preserves translated PCA");
    // Two terms alone cannot retain H+1+tiny-H while the intermediate
    // high component is H. The third term forces complete exact replay.
    const double H=0x1p500,tiny=0x1p-500;
    Matrix z(4,1);z<<H,1.,tiny,-H;
    const auto c=fit_snapshot_pod(z);
    check(c.complete()&&c.exact_center_columns==1&&c.center(0)==.25&&
          std::scalbn(c.scaled_center_offset(0),c.snapshot_exponent)==.25*tiny,
          "Exact center compression retains a third signed component by replay");
    // The compressed first sum may overflow although the exact mean and
    // scaled contrasts are representable. It must fall back, not refuse.
    z<<0x1p1023,0x1p1023,-0x1p1023,-0x1p1023;
    const auto d=fit_snapshot_pod(z);
    check(d.complete()&&d.exact_center_columns==1&&d.center(0)==0.&&d.scaled_center_offset(0)==0.,
          "Exact center compression replays overflowing partial sums");
}
void tiny_truncation_diagnostics(){
    SnapshotPODOptions o;o.centering=SnapshotCentering::uncentered;o.order=1;o.prefer_gram=false;
    for(int e:{-400,-520,-537,-538,-600,-1000,-1073}){
        const double tiny=std::scalbn(1.,e);
        Matrix x=Matrix::Zero(2,2);x(0,0)=1.;x(1,1)=tiny;
        const auto r=fit_snapshot_pod(x,o);
        check(r.complete()&&r.retained_order==1&&r.numerical_rank==1&&
              r.singular_values(1)==tiny&&r.relative_reconstruction_error==tiny&&r.relative_spectral_tail==tiny,
              "Representable POD relative discarded energy survives square underflow");
    }
    // Two tiny directions in distinct row blocks: their absolute norm in
    // the scaled units may itself be subnormal. Divide by the normal
    // snapshot norm before restoring the final physical exponent.
    const double tiny=0x1p-600;
    Matrix x=Matrix::Zero(131,3);x(0,0)=1.;x(65,1)=tiny;x(130,2)=tiny;
    auto r=fit_snapshot_pod(x,o);
    check(r.complete()&&r.retained_order==1,"Multi-block POD stable norm fixture");
    relative(r.relative_reconstruction_error,std::sqrt(2.)*tiny,2e-15,"Retain tiny multi-block reconstruction norm");
    // Rectangular SVD may erase tiny discarded singulars during reduction;
    // the independently proven disjoint-column norms now recover this
    // diagnostic while the original direct SVD basis/rank are retained.
    check(r.singular_values(1)==tiny&&r.singular_values(2)==tiny&&
          r.direct_svd_factorizations==1&&!r.used_gram&&r.numerical_rank==1,
          "Rectangular direct spectrum restores only proven discarded norms");
    relative(r.relative_spectral_tail,std::sqrt(2.)*tiny,2e-15,"Retain rectangular tiny multi-direction spectral norm");
    x=Matrix::Zero(3,3);x(0,0)=1.;x(1,1)=tiny;x(2,2)=tiny;
    r=fit_snapshot_pod(x,o);
    check(r.complete(),"Square POD tiny multi-direction spectrum fixture");
    relative(r.relative_spectral_tail,std::sqrt(2.)*tiny,2e-15,"Retain tiny multi-direction spectral norm");
    x(1,1)=0x1p-1073;x(2,2)=0x1p-1073;
    r=fit_snapshot_pod(x,o);
    const double three=3.*std::numeric_limits<double>::denorm_min();
    check(r.complete()&&r.relative_reconstruction_error==three&&r.relative_spectral_tail==three,
          "POD relative subnormal norm rounds after dividing by total norm");
    // A genuinely zero residual/tail must remain zero.
    x=Matrix::Zero(2,2);x(0,0)=1.;r=fit_snapshot_pod(x,o);
    check(r.complete()&&r.relative_reconstruction_error==0.&&r.relative_spectral_tail==0.,
          "POD exact zero diagnostic stays zero");
}
void disjoint_gram_construction(){
    Matrix x=Matrix::Zero(128,8);
    for(Index i=0;i<x.rows();++i)x(i,i%x.cols())=static_cast<double>(i%x.cols()+1)*(i%2?-.25:.25);
    SnapshotPODOptions o;o.centering=SnapshotCentering::uncentered;o.order=3;
    auto direct=o;direct.prefer_gram=false;
    const auto a=fit_snapshot_pod(x,o),b=fit_snapshot_pod(x,direct);
    check(a.complete()&&b.complete()&&a.used_gram&&a.gram_factorizations==1&&a.direct_svd_factorizations==0&&
          !b.used_gram&&b.direct_svd_factorizations==1&&a.numerical_rank==8&&a.retained_order==3,
          "Disjoint Gram still uses guarded eigendecomposition and explicit direct route stays direct");
    check((a.scaled_singular_values-b.scaled_singular_values).norm()<1e-14&&
          (projector(a.basis)-projector(b.basis)).norm()<1e-14,
          "Disjoint diagonal Gram matches independent direct spectrum and projection");
    // One small represented shared-support entry must keep the original
    // coupled Gram. Its projector differs from the exact coordinate axis.
    x(0,7)=0x1p-20;
    const auto c=fit_snapshot_pod(x,o),d=fit_snapshot_pod(x,direct);
    check(c.complete()&&d.complete()&&c.used_gram&&
          (projector(c.basis)-projector(d.basis)).norm()<1e-13&&
          std::abs(projector(c.basis)(0,7))>1e-12,
          "Nonzero shared support retains coupled Gram construction");
    x(0,7)=0.;x.col(0).setZero();
    const auto e=fit_snapshot_pod(x,o);
    check(e.complete()&&!e.used_gram&&e.gram_factorizations==1&&e.direct_svd_factorizations==1&&e.numerical_rank==7,
          "Disjoint rank deficiency still uses original direct fallback");
    for(Index j=0;j<x.cols();++j){x.col(j).setZero();x(j,j)=1.;}
    const auto f=fit_snapshot_pod(x,o);
    check(!f.complete()&&f.split_cluster&&f.gram_factorizations==1&&f.direct_svd_factorizations==1,
          "Exact disjoint cluster split still requires direct confirmation");
}
void disjoint_discarded_spectrum(){
    SnapshotPODOptions o;o.centering=SnapshotCentering::uncentered;o.order=1;
    const double tiny=0x1p-600;
    Matrix x=Matrix::Zero(131,3);x(0,0)=1.;x(65,1)=tiny;x(130,1)=tiny;x(129,2)=.5*tiny;
    const auto a=fit_snapshot_pod(x,o);
    check(a.complete()&&!a.used_gram&&a.gram_factorizations==1&&a.direct_svd_factorizations==1&&a.numerical_rank==1&&a.retained_order==1,
          "Disjoint tiny spectrum retains guarded Gram failure and direct fallback counters");
    relative(a.singular_values(1),std::sqrt(2.)*tiny,2e-15,"Restored tiny multi-entry column norm");
    check(a.singular_values(2)==.5*tiny,"Restored weaker discarded column norm");
    relative(a.relative_spectral_tail,1.5*tiny,2e-15,"Restored tiny spectral tail from disjoint norms");
    // Wide exact disjoint columns, including zero columns, also admit
    // independent discarded norms without changing the direct basis.
    o.prefer_gram=false;Matrix w=Matrix::Zero(3,8);w(0,0)=1.;w(1,3)=tiny;w(2,7)=.5*tiny;
    const auto b=fit_snapshot_pod(w,o);
    check(b.complete()&&b.direct_svd_factorizations==1&&b.gram_factorizations==0&&b.numerical_rank==1&&
          b.singular_values.size()==3&&b.singular_values(1)==tiny&&b.singular_values(2)==.5*tiny,
          "Wide direct spectrum restoration retains thin spectrum dimensions");
    // A very large cluster tolerance could change an old zero-valued
    // cutoff neighbor into a newly reported cluster. Keep the preexisting
    // strict decision; recovery is optional when that contract would differ.
    x=Matrix::Zero(131,3);x(0,0)=1.;x(1,1)=.5;x(130,2)=tiny;
    o.order=2;o.relative_cluster_tolerance=.75;
    const auto c=fit_snapshot_pod(x,o);
    check(c.complete()&&!c.split_cluster&&c.numerical_rank==2&&c.retained_order==2,
          "Tiny diagnostic restoration does not change current cluster decisions");
}
void invalid(){
    const Matrix X=Matrix::Ones(3,2);SnapshotPODOptions o;bool thrown=false;
    o.maximum_workspace_entries=0;try{(void)fit_snapshot_pod(X,o);}catch(const std::length_error&){thrown=true;}check(thrown,"workspace cap before allocation");
    o={};o.centering=SnapshotCentering::fixed_origin;thrown=false;try{(void)fit_snapshot_pod(X,o);}catch(const std::invalid_argument&){thrown=true;}check(thrown,"fixed origin required");
    o={};o.variable_scales=Vector::Constant(2,0.);thrown=false;try{(void)fit_snapshot_pod(X,o);}catch(const std::invalid_argument&){thrown=true;}check(thrown,"positive variable scale required");
    o={};o.order=3;thrown=false;try{(void)fit_snapshot_pod(X,o);}catch(const std::invalid_argument&){thrown=true;}check(thrown,"invalid order dimension");
    thrown=false;try{(void)project_snapshot_pod(SnapshotPODResult{},Vector::Zero(2));}catch(const std::invalid_argument&){thrown=true;}check(thrown,"failed fit not a projection");
}
}
int main(){try{rational();range_rank_projection();random_references();exact_center_compression();tiny_truncation_diagnostics();disjoint_gram_construction();disjoint_discarded_spectrum();invalid();std::cout<<"snapshot POD tests passed\n";return 0;}
catch(const std::exception& e){std::cerr<<"test failed: "<<e.what()<<'\n';return 1;}}
