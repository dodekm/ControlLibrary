#include <control_library/ransac_regression.hpp>

#include <Eigen/QR>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

using namespace control_library;

namespace {
constexpr double inf=std::numeric_limits<double>::infinity();
void require(bool condition,const char* message){if(!condition)throw std::runtime_error(message);}
template<class F> void invalid(F fn){try{fn();}catch(const std::invalid_argument&){return;}throw std::runtime_error("Invalid RANSAC regression accepted");}
void verify(const RansacRegressionResult& fit,const Matrix& A,const Vector& y,const RansacRegressionOptions& o) {
    require(fit.complete()&&fit.coefficients.allFinite()&&fit.coefficients.size()==A.cols()&&fit.rank==A.cols()&&
                fit.trials<=o.maximum_trials&&fit.trials<=fit.trial_limit&&
                fit.valid_hypotheses+fit.rank_rejections+fit.numerical_rejections==fit.trials&&
                fit.accepted_refits<=fit.refit_attempts&&fit.refit_attempts<=o.maximum_refit_iterations,
            "Result has rank-valid consensus and exact sample/refit budget diagnostics");
    const Vector scale=o.residual_scales.size()==0?Vector::Ones(A.rows()):o.residual_scales;
    std::vector<Eigen::Index> inliers;double cost=0.;
    for(Eigen::Index i=0;i<A.rows();++i){
        long double residual=-static_cast<long double>(y(i));
        for(Eigen::Index j=0;j<A.cols();++j)residual+=static_cast<long double>(A(i,j))*static_cast<long double>(fit.coefficients(j));
        const long double threshold=static_cast<long double>(scale(i))*static_cast<long double>(o.inlier_threshold);
        if(std::abs(residual)<=threshold){inliers.push_back(i);const long double r=residual/threshold;cost+=static_cast<double>(r*r);}
    }
    require(inliers==fit.inliers&&std::abs(cost-fit.normalized_inlier_squared_error)<1e-5*std::max(1.,cost)&&
                std::abs(fit.normalized_truncated_squared_error-(static_cast<double>(A.rows())-static_cast<double>(inliers.size())+cost))<1e-5*std::max(1.,cost),
            "Independent ordinary-scale classification and normalized inlier squared error");
}
void exact_contaminated_high_leverage() {
    constexpr Eigen::Index n=80;Matrix A(n,2);Vector y(n),beta(2);beta<<1.25,-2.5;std::vector<Eigen::Index> expected;
    for(Eigen::Index i=0;i<n;++i){A(i,0)=1.;A(i,1)=static_cast<double>(i)/20.-2.;if(i%4==0){A(i,1)=1e6+i*70.;y(i)=3.*A(i,1)+150.;}else{y(i)=A.row(i).dot(beta);expected.push_back(i);}}
    RansacRegressionOptions o;o.inlier_threshold=1e-8;o.minimum_inliers=59;o.maximum_trials=128;
    auto fit=solve_ransac_linear_regression(A,y,o);verify(fit,A,y,o);
    require(fit.inliers==expected&&(fit.coefficients-beta).norm()<1e-12,"Exact majority recovered despite gross high-leverage outliers");
    const Vector ordinary=A.colPivHouseholderQr().solve(y);
    require((ordinary-beta).norm()>1.,"Ordinary least squares is biased on this deliberately contaminated fixture");
    const auto repeat=solve_ransac_linear_regression(A,y,o);
    require(repeat.trials==fit.trials&&repeat.inliers==fit.inliers&&(repeat.coefficients-fit.coefficients).isZero(0.),"Same seed produces deterministic sampled result");
}
void weighted_refit_and_score() {
    constexpr Eigen::Index n=30;Matrix A(n,1);Vector y(n),scale(n);std::vector<Eigen::Index> expected;
    double numerator=0.,denominator=0.;
    for(Eigen::Index i=0;i<n;++i){A(i,0)=.7+.05*i;scale(i)=.2+.05*(i%4);if(i%5==0)y(i)=2.5*A(i,0)+20.;else{y(i)=2.5*A(i,0)+scale(i)*.08*std::sin(.67*i);expected.push_back(i);numerator+=A(i,0)*y(i)/(scale(i)*scale(i));denominator+=A(i,0)*A(i,0)/(scale(i)*scale(i));}}
    RansacRegressionOptions o;o.inlier_threshold=1.;o.residual_scales=scale;o.minimum_inliers=24;o.maximum_trials=100;
    auto fit=solve_ransac_linear_regression(A,y,o);verify(fit,A,y,o);
    require(fit.inliers==expected&&std::abs(fit.coefficients(0)-numerator/denominator)<1e-12&&fit.accepted_refits>=1,
            "Weighted consensus refit agrees with independent scalar weighted-LS formula");
    o.maximum_refit_iterations=0;auto raw=solve_ransac_linear_regression(A,y,o);verify(raw,A,y,o);
    require(raw.inliers==fit.inliers&&fit.normalized_inlier_squared_error<=raw.normalized_inlier_squared_error&&
                raw.refit_attempts==0&&raw.accepted_refits==0,
            "Local refit cannot worsen the lexicographic consensus score");
}
void alternative_consensus_scoring() {
    // The high-leverage observation is close enough to an alternative model
    // to attract every clean row at the threshold. Count alone prefers that
    // larger consensus; truncated squared scoring penalizes its poor fit.
    Matrix A=Matrix::Ones(21,1);Vector y=Vector::Zero(21);A(20,0)=10.;y(20)=3.;
    RansacRegressionOptions o;o.inlier_threshold=.5;o.minimum_inliers=20;
    const auto classic=solve_ransac_linear_regression(A,y,o);verify(classic,A,y,o);
    o.score=RansacRegressionScore::truncated_squared;
    const auto msac=solve_ransac_linear_regression(A,y,o);verify(msac,A,y,o);
    require(classic.inliers.size()==21&&classic.coefficients(0)>.2&&msac.inliers.size()==20&&
                msac.coefficients(0)==0.&&msac.normalized_truncated_squared_error==1.&&
                msac.normalized_truncated_squared_error<classic.normalized_truncated_squared_error,
            "Optional MSAC-style score prefers the tighter true consensus in this leverage fixture");
    o.minimum_inliers=21;
    const auto eligible=solve_ransac_linear_regression(A,y,o);
    require(eligible.complete()&&eligible.inliers.size()==21,
            "Minimum consensus eligibility takes priority over truncated cost");
}
void rank_and_budget() {
    Matrix A=Matrix::Ones(6,2);Vector y=Vector::Ones(6);RansacRegressionOptions o;o.maximum_trials=20;o.inlier_threshold=.1;
    auto failed=solve_ransac_linear_regression(A,y,o);
    require(!failed.complete()&&failed.status==NumericalStatus::numerical_failure&&failed.exhaustive_search&&failed.trials==15&&
                failed.rank_rejections==15&&failed.coefficients.size()==0,
            "Rank-deficient design cannot claim parameter identification");
    A=Matrix::Zero(8,2);y.resize(8);A(0,1)=A(1,1)=1.;y(0)=100.;y(1)=-100.;
    for(Eigen::Index i=2;i<8;++i){A(i,0)=1.;y(i)=1.;}
    o={};o.sample_size=3;o.minimum_inliers=7;o.maximum_trials=100;o.inlier_threshold=.1;
    auto fit=solve_ransac_linear_regression(A,y,o);verify(fit,A,y,o);
    require(fit.exhaustive_search&&fit.trials==56&&fit.consensus_rejections>0&&fit.inliers.size()==7&&fit.rank==2,
            "Rank-deficient consensus from a full-rank oversized sample rejected before best selection");
    A=Matrix::Ones(6,1);y.resize(6);y<<0.,1.,2.,3.,4.,5.;o={};o.minimum_inliers=3;o.inlier_threshold=.1;
    failed=solve_ransac_linear_regression(A,y,o);
    require(failed.status==NumericalStatus::tolerance_not_met&&failed.inliers.size()==1&&failed.rank==1&&failed.exhaustive_search,
            "Usable hypothesis below minimum consensus is not accepted as successful");
    invalid([&]{solve_ransac_linear_regression(Matrix::Zero(1,2),Vector::Zero(1));});
    invalid([&]{solve_ransac_linear_regression(A,Vector::Zero(2));});
    o={};o.inlier_threshold=0.;invalid([&]{solve_ransac_linear_regression(A,y,o);});o={};o.maximum_trials=0;invalid([&]{solve_ransac_linear_regression(A,y,o);});
    o={};o.minimum_inliers=7;invalid([&]{solve_ransac_linear_regression(A,y,o);});o={};o.residual_scales=Vector::Zero(6);invalid([&]{solve_ransac_linear_regression(A,y,o);});
    o={};o.rank_tolerance=1.;invalid([&]{solve_ransac_linear_regression(A,y,o);});o={};o.confidence=1.;invalid([&]{solve_ransac_linear_regression(A,y,o);});
}
void repeated_random_subset_diagnostics(){
    // C(12,4)=495 > 400, so this is a seeded random search with
    // repeated subsets. Every sample of rank two fits the two rows of
    // the first independent direction exactly, while averaging >=2
    // distinct powers of ten in the second direction. Its consensus is
    // rank deficient, and repeated promising failures must remain checks.
    Matrix A=Matrix::Zero(12,2);Vector y(12);
    A(0,0)=A(1,0)=1.;y(0)=y(1)=1.;double value=1.;
    for(Eigen::Index i=2;i<12;++i){A(i,1)=1.;y(i)=value;value*=10.;}
    RansacRegressionOptions o;o.sample_size=4;o.maximum_trials=400;o.inlier_threshold=.01;
    for(auto scoring:{RansacRegressionScore::maximum_consensus,RansacRegressionScore::truncated_squared}) {
        o.score=scoring;
        const auto f=solve_ransac_linear_regression(A,y,o);
        require(!f.complete()&&!f.exhaustive_search&&f.trials==400&&f.trial_limit==400&&
                f.valid_hypotheses>0&&f.rank_rejections>0&&f.numerical_rejections==0&&
                f.valid_hypotheses+f.rank_rejections==f.trials&&
                f.consensus_checks==f.valid_hypotheses&&f.consensus_rejections==f.consensus_checks,
                "Repeated promising failed consensus refits preserve all trial/check/rejection counters");
    }
    // Here all rank rejections are deterministic, including repeated draws.
    const Matrix rank_def=Matrix::Ones(33,2);const Vector obs=Vector::Ones(33);
    o.sample_size=2;o.maximum_trials=512;
    const auto rejected=solve_ransac_linear_regression(rank_def,obs,o);
    require(!rejected.complete()&&!rejected.exhaustive_search&&rejected.trials==512&&
            rejected.rank_rejections==512&&rejected.valid_hypotheses==0&&rejected.consensus_checks==0,
            "Repeated rank-deficient draws retain logical diagnostics");
}

void range_and_threshold() {
    // Exact classification at a rounded-up product and a subnormal boundary.
    Matrix A=Matrix::Ones(12,1);Vector y=Vector::Constant(12,2.),scale=Vector::Ones(12);
    for(int i=9;i<12;++i)A(i,0)=0.;
    y(9)=0.;y(10)=1.;scale(10)=3.;y(11)=std::numeric_limits<double>::denorm_min();scale(11)=2.*y(11);
    RansacRegressionOptions o;o.inlier_threshold=1./3.;o.residual_scales=scale;o.minimum_inliers=9;o.maximum_refit_iterations=0;
    auto fit=solve_ransac_linear_regression(A,y,o);
    require(fit.complete()&&fit.coefficients(0)==2.&&fit.inliers.size()==10&&fit.inliers.back()==9,
            "Rounded threshold products may not include a represented residual outside their exact value");
    const double max=std::numeric_limits<double>::max();A.setOnes();y.setConstant(2.);scale.setConstant(.125);
    A(10,0)=max;y(10)=0.;scale(10)=max;A(11,0)=max;y(11)=-max;scale(11)=max;
    o={};o.inlier_threshold=2.;o.residual_scales=scale;o.minimum_inliers=10;o.maximum_refit_iterations=0;
    fit=solve_ransac_linear_regression(A,y,o);
    require(fit.complete()&&fit.coefficients(0)==2.&&fit.inliers.size()==11&&fit.inliers.back()==10,
            "Exact threshold includes 2*DBL_MAX residual at boundary and excludes 3*DBL_MAX despite overflow");

    // Nonzero J/scale columns would independently overflow or underflow.
    // Both normalized responses still fit the common binary64 RHS scale.
    A=Matrix::Zero(8,2);y=Vector::Ones(8);scale.resize(8);
    for(Eigen::Index i=0;i<8;++i){if(i%2==0){A(i,0)=std::scalbn(1.,700);scale(i)=std::scalbn(1.,-400);}else{A(i,1)=std::scalbn(1.,-700);scale(i)=std::scalbn(1.,400);}}
    o={};o.inlier_threshold=1e-10;o.residual_scales=scale;o.minimum_inliers=8;
    fit=solve_ransac_linear_regression(A,y,o);
    require(fit.complete()&&fit.inliers.size()==8&&fit.rank==2&&fit.coefficients(0)==std::scalbn(1.,-700)&&
                fit.coefficients(1)==std::scalbn(1.,700),
            "Power-of-two normalized weighted fits preserve physically disparate identifiable columns");
}
void score_range_and_exact_ties() {
    Matrix A=Matrix::Ones(4,1);Vector y(4);
    RansacRegressionOptions o;o.inlier_threshold=1.;
    y<<0x1p-538,-0x1p-538,0x1p-538,-0x1p-538;
    const auto aggregate=solve_ransac_linear_regression(A,y,o);
    const double quantum=std::numeric_limits<double>::denorm_min();
    require(aggregate.complete()&&aggregate.coefficients(0)==0.&&aggregate.inliers.size()==4&&
            aggregate.normalized_inlier_squared_error==quantum&&aggregate.normalized_truncated_squared_error==quantum,
            "Four individually quarter-subnormal inlier squares aggregate to one quantum");
    // Both hypotheses report rounded cost zero, but the first sample
    // beta=2^-539 has three nonzero residuals instead of one at beta=0.
    y<<0x1p-539,0.,0.,0.;o.maximum_refit_iterations=0;
    const auto classic=solve_ransac_linear_regression(A,y,o);
    require(classic.complete()&&classic.coefficients(0)==0.&&classic.normalized_inlier_squared_error==0.,
            "Maximum-consensus tie compares exact sum of squared normalized binary ratios before rounding");
    o.score=RansacRegressionScore::truncated_squared;
    const auto msac=solve_ransac_linear_regression(A,y,o);
    require(msac.complete()&&msac.coefficients(0)==0.&&msac.normalized_truncated_squared_error==0.,
            "Truncated score distinguishes different sub-rounding exact costs");
    y<<0x1p-539,0.,0x1p-539,0.;
    const auto true_tie=solve_ransac_linear_regression(A,y,o);
    require(true_tie.complete()&&true_tie.coefficients(0)==0x1p-539,
            "Equal exact scores retain deterministic first hypothesis");
}

void adaptive_and_linear_family() {
    constexpr Eigen::Index n=100;Matrix A(n,2);Vector y(n),beta(2);beta<<2.,-.75;
    for(Eigen::Index i=0;i<n;++i){A(i,0)=1.;A(i,1)=static_cast<double>(i)/16.;y(i)=A.row(i).dot(beta);}
    RansacRegressionOptions o;o.inlier_threshold=1e-8;o.maximum_trials=20;o.adaptive_trials=true;o.minimum_inliers=100;
    const auto fast=solve_ransac_linear_regression(A,y,o);verify(fast,A,y,o);o.adaptive_trials=false;
    const auto fixed=solve_ransac_linear_regression(A,y,o);verify(fixed,A,y,o);
    require(!fast.exhaustive_search&&fast.trials==1&&fixed.trials==20&&fast.inliers==fixed.inliers&&
                (fast.coefficients-fixed.coefficients).norm()<1e-12,
            "All-inlier consensus heuristically reduces random trial cap without changing matched solution");
    // A nontrivial matched draw-count fixture: 20% gross response outliers,
    // known uncontaminated rows, noisy weighted inlier responses and p=4.
    Matrix B(120,4);Vector target(4),response(120),scales(120);target<<1.2,-.7,.5,2.;
    std::vector<Eigen::Index> expected;
    for(Eigen::Index i=0;i<120;++i){
        const double j=static_cast<double>(i);
        B(i,0)=1.;B(i,1)=std::sin(.71*j);B(i,2)=std::cos(.31*j);B(i,3)=std::sin(.13*j+.4);
        scales(i)=.5+.1*static_cast<double>(i%3);
        response(i)=B.row(i).dot(target)+.05*scales(i)*std::sin(.51*j);
        if(i%5==0)response(i)+=12.*scales(i);else expected.push_back(i);
    }
    RansacRegressionOptions paired;paired.inlier_threshold=1.;paired.residual_scales=scales;
    paired.minimum_inliers=96;paired.maximum_trials=256;paired.adaptive_trials=true;
    const auto adaptive=solve_ransac_linear_regression(B,response,paired);verify(adaptive,B,response,paired);
    paired.adaptive_trials=false;
    const auto full=solve_ransac_linear_regression(B,response,paired);verify(full,B,response,paired);
    require(adaptive.inliers==expected&&full.inliers==expected&&
                (adaptive.coefficients-full.coefficients).norm()<1e-10&&adaptive.trials<full.trials/2,
            "Heuristic adaptive cap saves draws on matched noisy consensus; not a universal recovery guarantee");
    for(int k=0;k<64;++k){
        constexpr Eigen::Index m=48;Matrix X(m,2);Vector obs(m),b(2);b<<.5+.03*k,-1.2+.02*k;
        std::vector<Eigen::Index> inliers;
        for(Eigen::Index i=0;i<m;++i){X(i,0)=1.;X(i,1)=static_cast<double>(i)/17.-1.;obs(i)=X.row(i).dot(b);if((i+k)%3==0)obs(i)+=5.+.07*i;else inliers.push_back(i);}
        RansacRegressionOptions opt;opt.inlier_threshold=1e-7;opt.maximum_trials=96;opt.minimum_inliers=32;opt.seed=20261229+static_cast<std::uint64_t>(k);
        const auto candidate=solve_ransac_linear_regression(X,obs,opt);verify(candidate,X,obs,opt);
        require(candidate.inliers==inliers&&(candidate.coefficients-b).norm()<1e-12,
                "Independent seeded contaminated exact linear models recover known parameters and consensus");
    }
}
}
int main(){exact_contaminated_high_leverage();weighted_refit_and_score();alternative_consensus_scoring();rank_and_budget();repeated_random_subset_diagnostics();range_and_threshold();score_range_and_exact_ties();adaptive_and_linear_family();}
