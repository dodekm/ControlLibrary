#include <control_library/sandwich_covariance.hpp>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <Eigen/Eigenvalues>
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
Matrix lag_reference(const Matrix& J,const Vector& r,Eigen::Index L,bool correction=false){
    // Independent direct lag formula: QR fit of unit residual basis, then
    // all actual lagged score cross-products, no padded windows.
    const Matrix G=J.colPivHouseholderQr().solve(Matrix::Identity(J.rows(),J.rows()));
    Matrix S=G.transpose();S.array().colwise()*=r.array();
    Matrix C=S.transpose()*S;
    for(Eigen::Index l=1;l<=L;++l){const Matrix g=S.bottomRows(S.rows()-l).transpose()*S.topRows(S.rows()-l);
        C+=(1.-static_cast<double>(l)/static_cast<double>(L+1))*(g+g.transpose());}
    if(correction)C*=static_cast<double>(J.rows())/static_cast<double>(J.rows()-J.cols());
    return C;
}
void analytic(){
    Matrix J=Matrix::Ones(3,1);const auto r=v({1.,-2.,1.});
    auto s=estimate_sandwich_covariance(J,r);
    require(s.complete()&&s.disjoint_support&&s.rank==1&&s.covariance_representable&&
        std::abs(s.covariance(0,0)-2./3.)<1e-14&&std::abs(s.standard_errors(0)-std::sqrt(2./3.))<1e-14,
        "Analytic HC0 intercept residual covariance");
    SandwichCovarianceOptions o;o.kind=SandwichCovarianceKind::hc1;
    s=estimate_sandwich_covariance(J,r,o);
    require(s.complete()&&std::abs(s.covariance(0,0)-1.)<1e-14&&s.degrees_of_freedom_factor==1.5,
        "Analytic HC1 finite-sample multiplier");
    o.kind=SandwichCovarianceKind::bartlett_hac;
    o.maximum_lag=0;s=estimate_sandwich_covariance(J,r,o);
    require(s.complete()&&std::abs(s.covariance(0,0)-2./3.)<1e-14&&s.score_windows==3,"HAC zero lag agrees HC0");
    o.maximum_lag=1;s=estimate_sandwich_covariance(J,r,o);
    require(s.complete()&&std::abs(s.covariance(0,0)-2./9.)<1e-14&&s.score_windows==4,"Analytic Bartlett lag1");
    o.maximum_lag=2;s=estimate_sandwich_covariance(J,r,o);
    require(s.complete()&&std::abs(s.covariance(0,0)-4./27.)<1e-14&&s.score_windows==5,"Analytic Bartlett maximum finite lag");
    o.hac_degrees_of_freedom_correction=true;s=estimate_sandwich_covariance(J,r,o);
    require(s.complete()&&std::abs(s.covariance(0,0)-2./9.)<1e-14,"Explicit HAC finite-sample multiplier");
    J.resize(5,2);J.col(0).setOnes();J.col(1)=v({-2.,-1.,0.,1.,2.});const auto e=v({1.,0.,-3.,2.,0.});
    Matrix expected(2,2);expected<<14./25.,2./50.,2./50.,8./100.;
    o={};s=estimate_sandwich_covariance(J,e,o);
    require(s.complete()&&s.qr_factorizations==1&&s.svd_factorizations==0&&
        (s.covariance-expected).cwiseAbs().maxCoeff()<1e-14,"Independent coupled analytic HC0");
    o.force_svd=true;const auto t=estimate_sandwich_covariance(J,e,o);
    require(t.complete()&&t.svd_factorizations==1&&(t.covariance-expected).cwiseAbs().maxCoeff()<1e-14,
        "Independent coupled analytic HC0 with SVD");
    o={};o.kind=SandwichCovarianceKind::bartlett_hac;o.maximum_lag=1;
    s=estimate_sandwich_covariance(J,e,o);
    require(s.complete()&&(s.covariance-lag_reference(J,e,1)).cwiseAbs().maxCoeff()<1e-14,"Independent coupled lag1 reference");
    const auto zero=estimate_sandwich_covariance(J,Vector::Zero(5),o);
    require(zero.complete()&&zero.covariance.isZero(0.)&&zero.standard_errors.isZero(0.)&&
        (zero.log_standard_errors.array()==-std::numeric_limits<double>::infinity()).all(),"Exactly zero residual gives zero covariance");
}
void random_family(){
    std::mt19937_64 gen(892143);std::uniform_real_distribution<double> d(-1.,1.);
    double max_qr=0.,max_svd=0.,max_gram=0.,min_eig=0.;std::size_t ordinary=0,exact=0;
    for(int k=0;k<96;++k){const Eigen::Index p=2+k%5,n=8+(k*7)%29;
        Matrix J(n,p);Vector y(n);
        for(Eigen::Index i=0;i<n;++i){y(i)=d(gen)*(1.+.1*i);for(Eigen::Index j=0;j<p;++j)J(i,j)=d(gen)+(i==j?3.:0.);}
        const Vector r=y-J*J.colPivHouseholderQr().solve(y);
        SandwichCovarianceOptions o;o.kind=SandwichCovarianceKind::bartlett_hac;o.maximum_lag=static_cast<std::size_t>((k*3)%n);
        o.hac_degrees_of_freedom_correction=k%2!=0;
        const auto ref=lag_reference(J,r,static_cast<Eigen::Index>(o.maximum_lag),o.hac_degrees_of_freedom_correction);
        const auto a=estimate_sandwich_covariance(J,r,o);o.use_guarded_gram=false;const auto b=estimate_sandwich_covariance(J,r,o);
        o.force_svd=true;const auto c=estimate_sandwich_covariance(J,r,o);
        require(a.complete()&&b.complete()&&c.complete()&&a.rank==p&&b.rank==p&&c.rank==p&&
            a.covariance_representable&&b.covariance_representable&&c.covariance_representable,
            "Full-rank coupled HAC diagnostics");
        const double scale=std::max(1.,ref.cwiseAbs().maxCoeff());
        max_qr=std::max(max_qr,(a.covariance-ref).cwiseAbs().maxCoeff()/scale);
        max_svd=std::max(max_svd,(c.covariance-ref).cwiseAbs().maxCoeff()/scale);
        max_gram=std::max(max_gram,(a.covariance-b.covariance).cwiseAbs().maxCoeff()/scale);
        const double eigen=Eigen::SelfAdjointEigenSolver<Matrix>(a.covariance).eigenvalues().minCoeff();min_eig=std::min(min_eig,eigen);
        require((a.covariance-ref).cwiseAbs().maxCoeff()/scale<1e-12&&
            (b.covariance-ref).cwiseAbs().maxCoeff()/scale<1e-12&&
            (c.covariance-ref).cwiseAbs().maxCoeff()/scale<1e-12&&
            (a.covariance-a.covariance.transpose()).isZero(0.)&&eigen>=-1e-12*scale&&
            (a.standard_errors-a.covariance.diagonal().cwiseSqrt()).cwiseAbs().maxCoeff()<1e-12*std::sqrt(scale),
            "Independent direct lag, QR/SVD and exact/guarded Gram with PSD check");
        ordinary+=a.guarded_gram_pairs;exact+=a.exact_gram_pairs;
    }
    std::cout<<"96 direct lagged HAC cases: scaled QR "<<max_qr<<" SVD "<<max_svd<<" Gram route difference "<<max_gram
             <<" minimum PSD eigenvalue (clipped at zero) "<<min_eig<<" guarded/exact pairs "<<ordinary<<'/'<<exact<<'\n';
}
void ranges(){
    Matrix J(5,2);J.col(0).setOnes();J.col(1)=v({-2.,-1.,0.,1.,2.});const auto r=v({1.,0.,-3.,2.,0.});
    SandwichCovarianceOptions o;o.kind=SandwichCovarianceKind::bartlett_hac;o.maximum_lag=2;
    const auto ref=estimate_sandwich_covariance(J,r,o);const int scale[]={900,-900};
    for(Eigen::Index j=0;j<2;++j)J.col(j)*=std::scalbn(1.,scale[j]);
    const auto a=estimate_sandwich_covariance(J,r,o);
    require(a.complete()&&!a.covariance_representable&&a.standard_errors_representable&&std::isinf(a.covariance(1,1))&&
        a.covariance(0,0)==0.&&a.covariance_fractions(0,0)>0.,"Physical covariance range separated from standard-error range");
    for(Eigen::Index j=0;j<2;++j){
        require(std::abs(std::scalbn(a.standard_errors(j),scale[j])-ref.standard_errors(j))<1e-14,
            "Standard errors invariant under 1800-exponent coefficient units");
        for(Eigen::Index k=0;k<2;++k)require(std::abs(std::scalbn(a.covariance_fractions(j,k),
            a.covariance_exponents(j,k)+scale[j]+scale[k])-ref.covariance(j,k))<1e-14,
            "Exponent-separated covariance transforms under original column units");
    }
    const auto b=estimate_sandwich_covariance(J,r*std::scalbn(1.,900),o);
    require(b.complete()&&!b.standard_errors_representable&&!b.covariance_representable&&
        std::isfinite(b.log_standard_errors(1))&&std::isinf(b.standard_errors(1)),"Log and scaled covariance preserve nonzero beyond standard-error range");

    // Cross-products with H^2 signs cancel exactly, leaving -H*h/8=-1/8.
    // The tiny influence product would be erased by one shared exponent.
    const double H=std::scalbn(1.,800),h=std::scalbn(1.,-800);
    J=Matrix::Zero(4,2);J(0,0)=J(2,0)=J(1,1)=J(3,1)=1.;
    o.maximum_lag=1;const auto cancel=estimate_sandwich_covariance(J,v({H,H,-H,h}),o);
    require(cancel.complete()&&cancel.disjoint_support&&cancel.exact_gram_pairs>0&&
        cancel.covariance(0,1)==-.125&&cancel.covariance(1,0)==-.125&&!cancel.covariance_representable&&
        cancel.standard_errors_representable,"Exact tiny cross-product survives huge opposing Bartlett lags");
    // Exact sliding windows: column-0 scores H/4, 1/4, -H/4 at times
    // 0,2,4. The central width-five window has H+1-H; losing the unit
    // corrupts the final cross covariance. Column-1 scores .5 at times1,3.
    // The lag-weight matrix gives (H*(4+2)+1*(4+4)-H*(2+4))/(4*2*5)=1/5.
    J=Matrix::Zero(7,2);J(0,0)=J(2,0)=J(4,0)=J(6,0)=1.;J(1,1)=J(3,1)=1.;
    o.maximum_lag=4;const auto hidden=estimate_sandwich_covariance(J,v({H,1.,1.,1.,-H,0.,0.}),o);
    require(hidden.complete()&&hidden.exact_gram_pairs>0&&hidden.covariance(0,1)==.2,
        "Hidden tiny score survives exact entering/leaving rolling windows and covariance cancellation");

    // Tiny normalized influence which would be rounded away by an ordinary
    // disjoint inverse, yet multiplied by a large residual becomes observable.
    const double tiny=std::numeric_limits<double>::denorm_min();
    J=Matrix::Zero(3,1);J(0,0)=J(1,0)=1.;J(2,0)=tiny;
    const auto sub=estimate_sandwich_covariance(J,v({0.,0.,std::scalbn(1.,1000)}));
    require(sub.complete()&&sub.covariance(0,0)==std::scalbn(1.,-150)&&sub.standard_errors(0)==std::scalbn(1.,-75),
        "Exponent-separated disjoint influence retains subnormal divided by two before weighting");
    // Dense normalized design with a tiny row, whose ideal influence is
    // (tiny/2,tiny/2) although each physical component would underflow.
    Matrix dense(3,2);dense<<1.,1.,1.,-1.,tiny,tiny;
    for(bool svd:{false,true}){
        SandwichCovarianceOptions ro;ro.force_svd=svd;
        const auto z=estimate_sandwich_covariance(dense,v({0.,0.,std::scalbn(1.,1000)}),ro);
        require(z.complete()&&!z.disjoint_support&&z.replayed_influence_rows==1&&
            (z.covariance/ std::scalbn(1.,-150)-Matrix::Ones(2,2)).cwiseAbs().maxCoeff()<1e-14,
            "Tiny dense row influence replay through QR/SVD before residual weighting");
    }
}
void disjoint_common_denominator_cancellation() {
    SandwichCovarianceOptions options;options.kind=SandwichCovarianceKind::bartlett_hac;
    options.maximum_lag=1;
    Matrix J(3,2);J<<1.,0.,0.,1.,3.,0.;
    const auto r=v({3.,1.,-1.});
    for(bool guarded:{false,true}) {
        options.use_guarded_gram=guarded;
        // J's column energies are 10 and 1. The two overlapping cross
        // window products are +3 and -3 before the common denominator.
        // Individually rounded influence quotients .1 and .3 must not
        // fabricate a nonzero covariance, even at huge residual scales.
        for(int e:{0,400}) {
            const auto result=estimate_sandwich_covariance(J,r*std::scalbn(1.,e),options);
            require(result.complete()&&result.disjoint_support&&result.rank==2&&
                result.covariance(0,1)==0.&&result.covariance(1,0)==0.&&
                result.covariance_fractions(0,1)==0.&&result.covariance_exponents(0,1)==0,
                "Exact common-factor Bartlett cancellation must not fabricate cross covariance");
            require(std::abs(std::scalbn(result.covariance(0,0),-2*e)-.18)<2e-15&&
                std::scalbn(result.covariance(1,1),-2*e)==1.,
                "Ordinary and huge diagonal covariance remain correct");
        }
        Matrix j(5,2);j<<1.,0.,0.,1.,3.,0.,0.,1.,1.,0.;
        // The huge +3H^2 and -3H^2 overlap terms cancel, leaving -3Hh.
        // Column energies 11 and 2, width 2: exact cross = -3/44.
        for(int e:{400,800})for(double sign:{-1.,1.}) {
            const double H=std::scalbn(1.,e),h=std::scalbn(1.,-e);
            const auto result=estimate_sandwich_covariance(j,v({3*H,H,-H,sign*h,0.}),options);
            require(result.complete()&&result.disjoint_support&&result.exact_gram_pairs>0&&
                std::abs(result.covariance(0,1)-(-sign*3./44.))<2e-16,
                "Preserve the true signed tiny cross after non-binary rational influence cancellation");
            require(result.covariance_representable==(e==400)&&result.standard_errors_representable,
                "True wide diagonal overflow is distinguished from finite cross and standard errors");
        }
        // The common-denominator numerator windows need fewer exact
        // overlap pieces, but the replay budget still counts every visit.
        const std::size_t visits=guarded?4U:16U;
        auto limited=options;limited.maximum_exact_replay_products=visits;
        const auto just=estimate_sandwich_covariance(J,r,limited);
        require(just.complete()&&just.exact_replay_products==visits&&just.covariance(0,1)==0.,
                "Exact common-factor Gram completes at the actual visit cap");
        limited.maximum_exact_replay_products=visits-1;
        const auto cap=estimate_sandwich_covariance(J,r,limited);
        require(!cap.complete()&&cap.status==NumericalStatus::max_iterations&&
                cap.exact_replay_products==visits-1,"Replay cannot pass its actual overlap visit cap");
        const double H=std::scalbn(1.,400),h=std::scalbn(1.,-400);
        const auto before=estimate_sandwich_covariance(j,v({3*H,H,-H,h,0.}),options);
        j.col(0)*=std::scalbn(1.,900);j.col(1)*=std::scalbn(1.,-900);
        const auto scaled=estimate_sandwich_covariance(j,v({3*H,H,-H,h,0.}),options);
        require(scaled.complete()&&scaled.covariance(0,1)==before.covariance(0,1)&&
            scaled.covariance_fractions(0,0)==before.covariance_fractions(0,0)&&
            scaled.covariance_exponents(0,0)+1800==before.covariance_exponents(0,0)&&
            scaled.covariance_fractions(1,1)==before.covariance_fractions(1,1)&&
            scaled.covariance_exponents(1,1)-1800==before.covariance_exponents(1,1),
            "Common norm factors preserve original parameter-coordinate covariance scaling");
    }
}

void represented_rank_cutoff_ties() {
    // These disjoint equilibrated norms are exactly 3 and the single weak
    // coefficient. The represented weak value 0x1.3333333333334p+0 exceeds
    // 3*0x1.999999999999ap-2 by 2^-53, despite the rounded product alias.
    for(double tolerance:{.4,.375,.34,0.}) {
        const double center=tolerance==0.?1.25:tolerance*3.;
        for(double weak:{std::nextafter(center,0.),center,std::nextafter(center,2.)}) {
            Matrix design=Matrix::Zero(5,2);design.col(0).head(4).setConstant(1.5);design(4,1)=weak;
            SandwichCovarianceOptions options;options.relative_rank_tolerance=tolerance;
            const bool retained=std::fma(-tolerance,3.,weak)>0.;
            const auto result=estimate_sandwich_covariance(design,Vector::Ones(5),options);
            require(result.disjoint_support&&result.rank_available&&result.rank==(retained?2:1)&&
                        result.complete()==retained,"Strict represented disjoint rank cutoff");
            if(retained) {
                require(result.covariance.rows()==2&&std::abs(result.covariance(0,0)-1./9.)<1e-14&&
                            std::abs(result.covariance(1,1)-1./(weak*weak))<1e-14&&result.covariance(0,1)==0.,
                        "Analytic HC0 covariance when a positive cutoff alias is retained");
            } else require(result.covariance.size()==0,"True cutoff equality or excluded direction still fails");
        }
    }
    // For ordinary overlapping orthogonal columns, independently compute
    // the local numerical SVD spectrum. Test around its represented cutoff
    // on either side. The expected rank is a strict signed fused product
    // comparison on those computed singular values, not an exact-spectrum
    // claim about the original design. The physical HC0 is independently
    // the diagonal inverse squared column norms.
    for(double a:{1.25,1.375,1.5,1.625,1.75})for(double b:{1.,1.125,1.25}) {
        if(!(b<a))continue;
        Matrix design(4,2);design<<a,b,a,-b,a,b,a,-b;
        const Eigen::JacobiSVD<Matrix> factor(design,Eigen::ComputeThinU|Eigen::ComputeThinV);
        const Vector s=factor.singularValues();const double ratio=s(1)/s(0);
        for(double tolerance:{std::nextafter(ratio,0.),ratio,std::nextafter(ratio,1.)}) {
            const bool retained=std::fma(-tolerance,s(0),s(1))>0.;
            SandwichCovarianceOptions options;options.relative_rank_tolerance=tolerance;options.force_svd=true;
            const auto result=estimate_sandwich_covariance(design,Vector::Ones(4),options);
            require(!result.disjoint_support&&result.svd_factorizations==1&&result.rank_available&&
                        result.rank==(retained?2:1)&&result.complete()==retained,
                    "Strict represented SVD rank cutoff");
            if(retained) require(result.covariance.rows()==2&&
                        std::abs(result.covariance(0,0)-1./(4*a*a))<1e-14&&
                        std::abs(result.covariance(1,1)-1./(4*b*b))<1e-14&&
                        std::abs(result.covariance(0,1))<1e-14,"Independent dense orthogonal HC0 reference");
            else require(result.covariance.size()==0,"Dense true cutoff remains excluded");
        }
    }
}
void rank_and_budget(){
    Matrix J=Matrix::Ones(4,2);Vector r=Vector::Ones(4);
    const auto a=estimate_sandwich_covariance(J,r);
    require(!a.complete()&&a.rank_available&&a.rank==1&&a.covariance.size()==0,"No misleading covariance for rank-deficient fit");
    J(0,1)+=1e-8;SandwichCovarianceOptions o;o.relative_rank_tolerance=1e-5;
    const auto b=estimate_sandwich_covariance(J,r,o);
    require(!b.complete()&&b.rank_available&&b.rank==1,"Configured numerical rank cutoff");
    J=Matrix::Identity(2,2);r=Vector::Ones(2);o={};o.kind=SandwichCovarianceKind::hc1;
    invalid([&]{estimate_sandwich_covariance(J,r,o);});o={};o.maximum_lag=1;
    invalid([&]{estimate_sandwich_covariance(J,r,o);});o.kind=SandwichCovarianceKind::bartlett_hac;o.maximum_lag=2;
    invalid([&]{estimate_sandwich_covariance(J,r,o);});o.maximum_lag=1;o.hac_degrees_of_freedom_correction=true;
    invalid([&]{estimate_sandwich_covariance(J,r,o);});o.hac_degrees_of_freedom_correction=false;o.maximum_workspace_entries=4;
    bool length=false;try{estimate_sandwich_covariance(J,r,o);}catch(const std::length_error&){length=true;}
    require(length,"Padded window workspace budget");
    // Exact pair replay has an actual product cap as well as a memory cap.
    // With no budget, a well-resolved guarded pair remains admissible; a
    // requested exact nonzero overlap may not silently approximate it.
    const Matrix ones=Matrix::Ones(3,1);const auto e=v({1.,-2.,1.});
    o={};o.maximum_exact_replay_products=0;
    const auto guarded=estimate_sandwich_covariance(ones,e,o);
    require(guarded.complete()&&guarded.exact_replay_products==0,"Guarded Gram does not charge exact replay budget");
    o.use_guarded_gram=false;o.maximum_exact_replay_products=1;
    const auto capped=estimate_sandwich_covariance(ones,e,o);
    require(!capped.complete()&&capped.status==NumericalStatus::max_iterations&&capped.exact_replay_products==1&&
        !capped.covariance_representable&&!capped.standard_errors_representable&&std::isnan(capped.covariance(0,0)),
        "Exact replay product budget stops before unresolved pair; no uninitialized result");
    invalid([&]{estimate_sandwich_covariance(J,Vector::Zero(1));});
    J(0,0)=std::numeric_limits<double>::quiet_NaN();invalid([&]{estimate_sandwich_covariance(J,r);});
}
}
int main(){analytic();random_family();ranges();disjoint_common_denominator_cancellation();represented_rank_cutoff_ties();rank_and_budget();}
