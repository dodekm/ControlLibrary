#include <control_library/canonical_correlation.hpp>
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
constexpr double eps=std::numeric_limits<double>::epsilon();
void check(bool yes,const char* what){if(!yes)throw std::runtime_error(what);}
void near(double got,double want,double tol,const char* what){
    if(!std::isfinite(got)||std::abs(got-want)>tol*(1.+std::abs(want))){
        std::cerr<<what<<" actual="<<got<<" expected="<<want<<'\n';throw std::runtime_error(what);}
}
double subspace_error(const Matrix& a,const Matrix& b){return(a-b*(b.transpose()*a)).norm();}
void principal_angles(){
    Matrix X=Matrix::Zero(6,2),Y=Matrix::Zero(6,2);
    X(0,0)=1.;X(1,1)=1.;Y(0,0)=.8;Y(2,0)=.6;Y(1,1)=.3;Y(3,1)=std::sqrt(.91);
    CanonicalCorrelationOptions o;o.center=false;
    auto r=canonical_correlation_analysis(X,Y,o);
    check(r.complete()&&r.retained_order==2&&r.x.used_qr&&r.y.used_qr,"orthogonal principal angles QR");
    near(r.correlations(0),.8,1e-14,"known first canonical cosine");
    near(r.correlations(1),.3,1e-14,"known second canonical cosine");
    check((r.x.training_scores.transpose()*r.x.training_scores-Matrix::Identity(2,2)).norm()<1e-14,"unit x scatter");
    check((r.y.training_scores.transpose()*r.y.training_scores-Matrix::Identity(2,2)).norm()<1e-14,"unit y scatter");
    Matrix cross=r.x.training_scores.transpose()*r.y.training_scores;cross.diagonal()-=r.correlations;
    check(cross.norm()<1e-14,"known diagonal cross scatter");
    check(r.x.physical_weights_available&&r.y.physical_weights_available,"physical maps available");
    check((X*r.x.physical_weights-r.x.training_scores).norm()<1e-14,"physical x score map");
    check((Y*r.y.physical_weights-r.y.training_scores).norm()<1e-14,"physical y score map");
    o.order=1;r=canonical_correlation_analysis(X,Y,o);
    check(r.complete()&&r.retained_order==1&&r.correlations.size()==2,"retain one but report all principal cosines");
    Vector sample=Vector::Ones(2);
    check((project_canonical_x(r,sample)-r.x.physical_weights.transpose()*sample).norm()<1e-14,"new x observation projection");
    check((project_canonical_y(r,sample)-r.y.physical_weights.transpose()*sample).norm()<1e-14,"new y observation projection");

    // Four analytically orthonormal mean-free vectors in original
    // sample coordinates. Distinct constant physical offsets vanish.
    Matrix Q=Matrix::Zero(8,4);
    for(Index j=0;j<4;++j){Q(2*j,j)=1./std::sqrt(2.);Q(2*j+1,j)=-1./std::sqrt(2.);}
    X=Q.leftCols(2);Y.resize(8,2);Y.col(0)=.8*Q.col(0)+.6*Q.col(2);Y.col(1)=.3*Q.col(1)+std::sqrt(.91)*Q.col(3);
    X.col(0).array()+=3.;X.col(1).array()-=7.;Y.col(0).array()+=1.2;Y.col(1).array()+=5.5;
    o={};r=canonical_correlation_analysis(X,Y,o);
    check(r.complete()&&r.working_rows==7&&r.x.numerical_rank==2&&r.y.numerical_rank==2,"paired centered contrasts");
    near(r.correlations(0),.8,1e-13,"centered first cosine");near(r.correlations(1),.3,1e-13,"centered second cosine");
    check(r.x.training_scores.colwise().sum().norm()<1e-14&&r.y.training_scores.colwise().sum().norm()<1e-14,"original centered sample order");
    for(Index i=0;i<X.rows();++i){
        check((project_canonical_x(r,X.row(i).transpose())-r.x.training_scores.row(i).transpose()).norm()<1e-13,"x training affine project");
        check((project_canonical_y(r,Y.row(i).transpose())-r.y.training_scores.row(i).transpose()).norm()<1e-13,"y training affine project");
    }
    o.include_training_scores=false;r=canonical_correlation_analysis(X,Y,o);
    check(r.complete()&&r.x.training_scores.size()==0&&r.y.training_scores.size()==0,"optional original scores skipped");
}
void rank_clusters(){
    Matrix X=Matrix::Zero(5,3),Y=Matrix::Zero(5,2);
    X(0,0)=X(0,1)=1.;X(1,2)=1.;Y(0,0)=1.;Y(2,1)=1.;
    CanonicalCorrelationOptions o;o.center=false;
    auto r=canonical_correlation_analysis(X,Y,o);
    check(r.complete()&&r.x.numerical_rank==2&&r.y.numerical_rank==2&&!r.x.used_qr&&r.x.svd_factorizations==1&&r.y.used_qr,"duplicate rank-aware CCA side fallback");
    near(r.correlations(0),1.,1e-14,"shared sample direction");near(r.correlations(1),0.,1e-14,"orthogonal direction");
    near(std::abs(r.x.physical_weights(0,0)),.5,1e-14,"minimum retained normalized norm duplicate coefficient");
    near(std::abs(r.x.physical_weights(1,0)),.5,1e-14,"duplicate coefficient split");

    // Two full mean-free wide sample spaces intersect in all three
    // effective directions. This is geometry, not independent evidence
    // of a population relation.
    X.resize(4,6);Y.resize(4,5);
    X<<1.,2.,3.,1.,0.,4.,0.,1.,0.,2.,1.,1.,-1.,2.,1.,-2.,0.,3.,2.,-1.,0.,1.,3.,-4.;
    Y<<2.,0.,1.,3.,2.,-1.,1.,2.,0.,-1.,0.,-2.,1.,3.,0.,3.,1.,0.,1.,-3.;
    o={};r=canonical_correlation_analysis(X,Y,o);
    check(r.complete()&&r.x.numerical_rank==3&&r.y.numerical_rank==3&&r.minimum_shared_dimensions==3&&r.retained_order==3,"wide sample intersection");
    check((r.correlations-Vector::Ones(3)).norm()<1e-12&&!r.x.used_qr&&!r.y.used_qr,"wide perfect correlations from subspace");
    o.order=1;r=canonical_correlation_analysis(X,Y,o);
    check(!r.complete()&&r.split_cluster&&r.status==NumericalStatus::tolerance_not_met&&r.x.normalized_weights.cols()==0&&r.y.training_scores.size()==0,"reject split perfect cluster");

    X=Matrix::Zero(4,2);Y=Matrix::Zero(4,2);X(0,0)=X(1,1)=1.;Y(2,0)=Y(3,1)=1.;
    o={};o.center=false;r=canonical_correlation_analysis(X,Y,o);
    check(r.complete()&&r.correlations.isZero(0.),"zero cross-subspace correlations no floor");
    o.order=1;r=canonical_correlation_analysis(X,Y,o);
    check(!r.complete()&&r.split_cluster,"zero cluster split ambiguous");
    X=Matrix::Ones(4,2);o={};r=canonical_correlation_analysis(X,Y,o);
    check(r.complete()&&r.x.numerical_rank==0&&r.retained_order==0&&r.correlations.size()==0,"zero centered rank");
    check(project_canonical_x(r,Vector::Zero(2)).size()==0,"empty canonical scores");
    o.order=1;r=canonical_correlation_analysis(X,Y,o);
    check(!r.complete()&&r.status==NumericalStatus::tolerance_not_met,"requested rank unavailable");

    X=Matrix::Zero(8,2);Y=Matrix::Zero(8,2);X(0,0)=1.;X(1,1)=1e-12;
    Y(0,0)=1.;Y(2,1)=1.;
    o={};o.center=false;r=canonical_correlation_analysis(X,Y,o);
    check(r.complete()&&r.x.numerical_rank==1&&r.x.qr_factorizations==1&&r.x.svd_factorizations==1,"weak side QR rank screen falls back");
    o.relative_rank_tolerance=0.;r=canonical_correlation_analysis(X,Y,o);
    check(r.complete()&&r.x.numerical_rank==2&&r.x.svd_factorizations==1,"direct SVD retains weak resolved axis");
    near(r.correlations(0),1.,1e-14,"weak side first cosine");near(r.correlations(1),0.,1e-14,"weak side second cosine");
    near(std::abs(r.x.physical_weights(1,1)),1e12,1e-14,"weak map actual weight");
    // The rounded product 0.75*0.1 aliases the second represented
    // singular value; its exact binary product is smaller, so the
    // strictly-above rank test must retain it.
    X=Matrix::Zero(2,2);X.diagonal()<<0x1.8p-1,0x1.3333333333334p-4;Y=Matrix::Identity(2,2);
    o={};o.center=false;o.prefer_qr=false;o.relative_rank_tolerance=0x1.999999999999ap-4;
    r=canonical_correlation_analysis(X,Y,o);
    check(r.complete()&&r.x.numerical_rank==2&&r.retained_order==2,"represented strict rank product alias");
    X=Matrix::Zero(2,1);Y=Matrix::Zero(2,1);X(0,0)=1.;Y(0,0)=1e-200;Y(1,0)=1.;
    o={};o.center=false;r=canonical_correlation_analysis(X,Y,o);
    check(r.complete()&&r.correlations(0)>0.&&std::abs(r.correlations(0)/1e-200-1.)<2e-14,"tiny positive canonical correlation retained");
}
void extreme_projection(){
    const double H=0x1p800,U=0x1p748;
    Matrix X(3,1),Y(3,1);X<<H,H,H+U;Y<<0.,0.,1.;
    auto r=canonical_correlation_analysis(X,Y);
    check(r.complete()&&r.x.center(0)==H&&r.x.exact_center_columns==1&&r.retained_order==1,"extreme offset exact mean");
    near(r.correlations(0),1.,1e-14,"extreme offset same variation");
    const double tail=std::scalbn(r.x.scaled_center_offset(0),r.x.data_exponent);
    check(std::abs(tail/(U/3.)-1.)<2e-14,"center tail retained");
    for(Index i=0;i<3;++i)near(project_canonical_x(r,X.row(i).transpose())(0),r.x.training_scores(i,0),1e-14,"extreme centered training score");
    X<<H,1.,-H;Y=X;r=canonical_correlation_analysis(X,Y);
    check(r.complete()&&r.x.center(0)==1./3.&&r.y.center(0)==1./3.&&r.x.exact_center_columns==1,"hidden mean exact");
    near(r.correlations(0),1.,1e-14,"hidden mean paired cosine");

    X=Matrix::Zero(4,2);Y=Matrix::Zero(4,2);X(0,0)=2.*0x1p-900;X(1,1)=0x1p900;
    Y(0,0)=.75*0x1p900;Y(2,0)=std::sqrt(1.-.75*.75)*0x1p900;Y(1,1)=.25*0x1p-900;Y(3,1)=std::sqrt(1.-.25*.25)*0x1p-900;
    CanonicalCorrelationOptions o;o.center=false;o.x_scales.resize(2);o.x_scales<<0x1p-900,0x1p900;o.y_scales.resize(2);o.y_scales<<0x1p900,0x1p-900;
    r=canonical_correlation_analysis(X,Y,o);
    check(r.complete()&&r.x.physical_weights_available&&r.y.physical_weights_available,"reciprocal extreme physical units");
    near(r.correlations(0),.75,1e-14,"extreme units first cosine");near(r.correlations(1),.25,1e-14,"extreme units second cosine");
    X.resize(2,1);Y.resize(2,1);X<<0x1p900,0.;Y<<0x1p-900,0.;
    o.x_scales=Vector::Constant(1,0x1p-900);o.y_scales=Vector::Constant(1,0x1p900);
    r=canonical_correlation_analysis(X,Y,o);
    check(r.complete()&&r.x.data_exponent==1801&&r.y.data_exponent==-1799,"absolute data exponent ranges");
    near(r.correlations(0),1.,1e-14,"extreme paired correlation");
    near(std::abs(project_canonical_x(r,X.row(0).transpose())(0)),1.,1e-14,"above-range normalized score");
    near(std::abs(project_canonical_y(r,Y.row(0).transpose())(0)),1.,1e-14,"below-range normalized score");

    X<<std::numeric_limits<double>::denorm_min(),0.;Y<<1.,0.;o={};o.center=false;
    r=canonical_correlation_analysis(X,Y,o);
    check(r.complete()&&!r.x.physical_weights_available&&r.y.physical_weights_available,"unrepresentable physical weight separate from normalized map");
    near(std::abs(project_canonical_x(r,X.row(0).transpose())(0)),1.,1e-14,"normal map remains usable");
    X=Matrix::Zero(2,2);X(0,0)=0x1p900;X(1,1)=0x1p-900;Y=Matrix::Ones(2,1);
    o.x_scales.resize(2);o.x_scales<<0x1p-900,0x1p900;r=canonical_correlation_analysis(X,Y,o);
    check(!r.complete()&&r.x.lost_scaled_entries==1&&r.x.normalized_weights.cols()==0,"lost normalized component explicitly unresolved");

    X=Matrix::Ones(1,3);Y=Matrix::Ones(1,1);o={};o.center=false;
    r=canonical_correlation_analysis(X,Y,o);check(r.complete()&&r.retained_order==1,"held-out cancellation basis");
    Vector b(3);b<<H,1.,-H;
    // The rank-one canonical map is uniform only up to the
    // represented SVD components. Construct exact opposing products
    // using another component times a power of two.
    b(0)=std::scalbn(r.x.physical_weights(2,0),800);
    b(2)=-std::scalbn(r.x.physical_weights(0,0),800);
    near(project_canonical_x(r,b)(0),r.x.physical_weights(1,0),1e-13,"held-out cancelling score");

    // Nonzero affine center: construct exact opposing represented
    // physical weights, so the two unit centers survive cancellation.
    X.resize(2,3);X<<2.,1.,2.,0.,-1.,0.;Y.resize(2,1);Y<<1.,-1.;o={};
    r=canonical_correlation_analysis(X,Y,o);
    check(r.complete()&&r.retained_order==1,"affine score cancellation basis");
    b<<std::scalbn(r.x.physical_weights(2,0),800),1.,-std::scalbn(r.x.physical_weights(0,0),800);
    const double reference=r.x.physical_weights(1,0)-r.x.physical_weights(0,0)-r.x.physical_weights(2,0);
    near(project_canonical_x(r,b)(0),reference,1e-13,"held-out affine centered cancellation");
}
void shared_scale_projection(){
    Matrix X(1,3),Y(1,3);X<<1.,2.,3.;Y<<3.,-1.,2.;
    CanonicalCorrelationOptions o;o.center=false;o.prefer_qr=false;
    o.x_scales=Vector::Constant(3,3.);o.y_scales=Vector::Constant(3,3.);
    const auto fit=canonical_correlation_analysis(X,Y,o);
    check(fit.complete()&&fit.retained_order==1,"shared scale fitted maps");
    for(bool x_side:{false,true}){
        const auto& side=x_side?fit.x:fit.y;
        const auto project=[&](const Vector& x){return x_side?project_canonical_x(fit,x)(0):project_canonical_y(fit,x)(0);};
        const auto w=side.normalized_weights.col(0);
        for(int e:{-800,0,800,1020})for(double sign:{-1.,1.}){
            Vector x(3);x<<sign*std::scalbn(w(2),e),0.,-sign*std::scalbn(w(0),e);
            check(project(x)==0.,"common scale opposing products cancel before division");
            x(1)=sign*std::scalbn(1.,std::min(e,0));
            const double expected=(x(1)*w(1))/std::scalbn(3.,side.data_exponent);
            near(project(x)/expected,1.,4.*eps,"small common-scale score survives huge opposing products");
        }
    }
    // Isolate map arithmetic at exact quotient boundaries with finite
    // public map fields. The following edited map is a numerical oracle,
    // not a claim about a newly fitted canonical basis.
    auto r=fit;r.x.dimension=4;r.x.variable_scales=Vector::Constant(4,3.);
    r.x.center=Vector::Zero(4);r.x.scaled_center_offset=Vector::Zero(4);
    r.x.normalized_weights=Matrix::Ones(4,1);
    const double eta=std::numeric_limits<double>::denorm_min(),H=0x1p800;
    const double maximum=std::numeric_limits<double>::max(),minnormal=std::numeric_limits<double>::min();
    const double inf=std::numeric_limits<double>::infinity();
    const auto expect=[&](int exponent,double middle,double tail,double value,bool range){
        r.x.data_exponent=exponent;
        for(double sign:{-1.,1.}){
            Vector x(4);x<<sign*H,sign*middle,sign*tail,-sign*H;
            bool thrown=false;double got=0.;
            try{got=project_canonical_x(r,x)(0);}catch(const std::overflow_error&){thrown=true;}
            check(thrown==range,"shared scale exact physical quotient range");
            if(!range)check(got==sign*value,"shared scale exact nearest midpoint");
        }
    };
    expect(1074,1.5,0.,0.,true);
    expect(1074,std::nextafter(1.5,0.),0.,0.,true);
    expect(1074,std::nextafter(1.5,inf),0.,eta,false);
    expect(1074,4.5,0.,2.*eta,false);
    expect(1074,std::nextafter(4.5,0.),0.,eta,false);
    expect(1074,std::nextafter(4.5,inf),0.,2.*eta,false);
    expect(1074,3.*0x1p52,-1.5,minnormal,false);
    expect(1074,3.*0x1p52,std::nextafter(-1.5,-inf),std::nextafter(minnormal,0.),false);
    expect(1074,3.*0x1p52,std::nextafter(-1.5,0.),minnormal,false);
    constexpr double normal_half=3.*0x1p-53;
    expect(0,3.,normal_half,1.,false);
    expect(0,3.,std::nextafter(normal_half,inf),std::nextafter(1.,inf),false);
    expect(0,3.,std::nextafter(normal_half,0.),1.,false);
    expect(-1023,6.,-normal_half,0.,true);
    expect(-1023,6.,std::nextafter(-normal_half,-inf),maximum,false);
    expect(-1023,6.,std::nextafter(-normal_half,0.),0.,true);
    expect(-1023,6.,-2.*normal_half,maximum,false);
    expect(4095,3.,0.,0.,true);expect(-4095,3.,0.,0.,true);
    // A quotient may be ordinary while both its numerator and common
    // denominator are beyond the materialized double range.
    r.x.data_exponent=2040;r.x.normalized_weights.col(0)<<0x1p1000,0x1p1000,0x1p1000,1.;
    Vector x(4);x<<0x1p1000,-0x1p1000,0x1p1000,0.;
    check(project_canonical_x(r,x)(0)==0x1p-40/3.,"common scale quotient without materialized numerator or denominator");
}
struct RefSide {Matrix q,t;Vector center;};
RefSide independent_side(const Matrix& x,const Vector& d,bool center,double cutoff){
    const Index m=x.rows(),n=x.cols();Vector mu=Vector::Zero(n);Matrix z(m,n);
    for(Index j=0;j<n;++j){
        long double v=0.;if(center){for(Index i=0;i<m;++i)v+=static_cast<long double>(x(i,j));v/=static_cast<long double>(m);}
        mu(j)=static_cast<double>(v);
        for(Index i=0;i<m;++i)z(i,j)=static_cast<double>((static_cast<long double>(x(i,j))-v)/d(j));
    }
    Eigen::JacobiSVD<Matrix> svd(z,Eigen::ComputeThinU|Eigen::ComputeThinV);
    Index k=0;if(svd.singularValues().size()&&svd.singularValues()(0)>0.)
        while(k<svd.singularValues().size()&&svd.singularValues()(k)>cutoff*svd.singularValues()(0))++k;
    Matrix q=svd.matrixU().leftCols(k),t=svd.matrixV().leftCols(k);
    for(Index j=0;j<k;++j)t.col(j)/=svd.singularValues()(j);
    return {std::move(q),std::move(t),std::move(mu)};
}
struct Reference {Vector rho;Matrix sx,sy,wx,wy;Index rankx,ranky;};
Reference independent(const Matrix& X,const Matrix& Y,const CanonicalCorrelationOptions& o){
    const auto cutoff=[&](Index n){return std::max(o.relative_rank_tolerance,8.*eps*(static_cast<double>(std::max(X.rows(),n))+1.));};
    const Vector dx=o.x_scales.size()?o.x_scales:Vector::Ones(X.cols()),dy=o.y_scales.size()?o.y_scales:Vector::Ones(Y.cols());
    auto x=independent_side(X,dx,o.center,cutoff(X.cols())),y=independent_side(Y,dy,o.center,cutoff(Y.cols()));
    const Matrix cross=x.q.transpose()*y.q;
    Eigen::JacobiSVD<Matrix> svd(cross,Eigen::ComputeThinU|Eigen::ComputeThinV);
    const Index k=o.order==0?svd.singularValues().size():o.order;
    return {svd.singularValues(),x.q*svd.matrixU().leftCols(k),y.q*svd.matrixV().leftCols(k),
        x.t*svd.matrixU().leftCols(k),y.t*svd.matrixV().leftCols(k),x.q.cols(),y.q.cols()};
}
void random_references(){
    std::mt19937_64 gen(0x71b9ac);std::normal_distribution<double> normal(0.,1.);
    std::size_t refs=0,qr_sides=0,wide=0;double max_corr=0.,max_subspace=0.,max_map=0.,max_orth=0.,max_cross=0.;
    for(int t=0;t<100;++t){
        const bool w=t%4==0;const Index m=w?8+t%7:35+t%13,p=w?17+t%5:4+t%5,q=w?15+t%7:3+t%6;
        Matrix X(m,p),Y(m,q);CanonicalCorrelationOptions o;o.center=t%3!=0;o.order=w?0:2;
        o.x_scales.resize(p);o.y_scales.resize(q);
        Vector latent(m);for(Index i=0;i<m;++i)latent(i)=normal(gen);
        for(Index j=0;j<p;++j){o.x_scales(j)=std::exp(.5*normal(gen));
            for(Index i=0;i<m;++i)X(i,j)=o.x_scales(j)*(normal(gen)+.3*latent(i)+.4);}
        for(Index j=0;j<q;++j){o.y_scales(j)=std::exp(.5*normal(gen));
            for(Index i=0;i<m;++i)Y(i,j)=o.y_scales(j)*(normal(gen)+.5*latent(i)-.6);}
        const auto ref=independent(X,Y,o);
        const auto r=canonical_correlation_analysis(X,Y,o);o.prefer_qr=false;
        const auto direct=canonical_correlation_analysis(X,Y,o);
        if(!r.complete()||!direct.complete())std::cerr<<"case "<<t<<" guard "<<r.message<<" direct "<<direct.message<<'\n';
        check(r.complete()&&direct.complete()&&r.x.numerical_rank==ref.rankx&&r.y.numerical_rank==ref.ranky&&r.retained_order==ref.sx.cols(),"independent CCA rank/order reference");
        qr_sides+=static_cast<std::size_t>(r.x.used_qr)+static_cast<std::size_t>(r.y.used_qr);
        if(w){++wide;check(r.minimum_shared_dimensions==std::min(ref.rankx,ref.ranky),"wide intersection rank");}
        max_corr=std::max(max_corr,(r.correlations-ref.rho).cwiseAbs().maxCoeff());
        max_corr=std::max(max_corr,(direct.correlations-ref.rho).cwiseAbs().maxCoeff());
        for(const auto* fit:{&r,&direct}){
            max_subspace=std::max({max_subspace,subspace_error(fit->x.training_scores,ref.sx),subspace_error(fit->y.training_scores,ref.sy)});
            const Index i=t%m;const Vector px=project_canonical_x(*fit,X.row(i).transpose()),py=project_canonical_y(*fit,Y.row(i).transpose());
            max_map=std::max({max_map,(px-fit->x.training_scores.row(i).transpose()).norm(),(py-fit->y.training_scores.row(i).transpose()).norm()});
            max_orth=std::max({max_orth,fit->x_score_orthogonality_error,fit->y_score_orthogonality_error});
            max_cross=std::max(max_cross,fit->cross_diagonal_error);
            Matrix actual=fit->x.training_scores.transpose()*fit->y.training_scores;
            actual.diagonal()-=fit->correlations.head(fit->retained_order);
            check(actual.norm()<1e-10,"independent original-row cross scatter");
        }
        ++refs;
    }
    check(qr_sides>=100&&wide==25,"competitive full-rank and wide paths exercised");
    check(max_corr<1e-11&&max_subspace<1e-9&&max_map<1e-10&&max_orth<1e-10&&max_cross<1e-10,"independent CCA reference tolerances");
    std::cout<<"reference_cases="<<refs<<" qr_sides="<<qr_sides<<" wide_cases="<<wide
        <<" max_correlation_error="<<max_corr<<" max_subspace_error="<<max_subspace<<" max_map_error="<<max_map
        <<" max_score_orthogonality="<<max_orth<<" max_cross_error="<<max_cross<<'\n';
}
void invalid(){
    const Matrix x=Matrix::Ones(4,2),y=Matrix::Ones(4,3);
    CanonicalCorrelationOptions o;bool thrown=false;o.maximum_workspace_entries=0;
    try{(void)canonical_correlation_analysis(x,y,o);}catch(const std::length_error&){thrown=true;}check(thrown,"paired workspace preflight");
    o={};o.x_scales=Vector::Zero(2);thrown=false;try{(void)canonical_correlation_analysis(x,y,o);}catch(const std::invalid_argument&){thrown=true;}check(thrown,"positive scales");
    thrown=false;try{(void)canonical_correlation_analysis(x,y.topRows(3));}catch(const std::invalid_argument&){thrown=true;}check(thrown,"paired row count");
    thrown=false;try{(void)project_canonical_x(CanonicalCorrelationResult{},Vector::Zero(2));}catch(const std::invalid_argument&){thrown=true;}check(thrown,"invalid fitted map");
}
}
int main(){try{principal_angles();rank_clusters();extreme_projection();shared_scale_projection();random_references();invalid();std::cout<<"CCA tests passed\n";return 0;}
catch(const std::exception& e){std::cerr<<"test failed: "<<e.what()<<'\n';return 1;}}
