#include <control_library/covariance_intersection.hpp>
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

using namespace control_library;
namespace {
using Index = Eigen::Index;
void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
void near(double actual, double expected, double tolerance, const char* message) {
    check(std::abs(actual - expected) <= tolerance * std::max(1.0, std::abs(expected)), message);
}
void relative(double actual, double expected, double tolerance, const char* message) {
    check(std::isfinite(actual) && std::abs(actual / expected - 1.0) <= tolerance, message);
}
Vector scalar(double x) { return Vector::Constant(1, x); }
Matrix variance(double x) { return Matrix::Constant(1, 1, x); }
CovarianceIntersectionOptions fixed(double weight) {
    CovarianceIntersectionOptions result;
    result.criterion = CovarianceIntersectionCriterion::fixed_weight;
    result.first_weight = weight;
    return result;
}
// Independent two-by-two inverse, not using the library's normalized QR.
Matrix inverse2(const Matrix& p) {
    const double d = p(0,0)*p(1,1)-p(0,1)*p(1,0);
    Matrix out(2,2);
    out << p(1,1), -p(0,1), -p(1,0), p(0,0);
    return out/d;
}
void scalar_cases() {
    const auto r = covariance_intersection(scalar(2), variance(1), scalar(-1), variance(4), fixed(.25));
    check(r.complete() && r.first_weight == .25 && r.evaluations == 0 &&
              r.bracket_lower == .25 && r.bracket_upper == .25, "Fixed CI weight diagnostics");
    near(r.state(0),5./7.,2e-15,"Scalar weighted precision state");
    near(r.covariance(0,0),16./7.,2e-15,"Scalar weighted precision variance");
    near(r.log_trace,std::log(16./7.),2e-15,"Scalar trace diagnostic");
    near(r.log_determinant,r.log_trace,2e-15,"Scalar determinant diagnostic");
    for (const auto criterion : {CovarianceIntersectionCriterion::trace, CovarianceIntersectionCriterion::log_determinant}) {
        CovarianceIntersectionOptions o; o.criterion=criterion;
        const auto best=covariance_intersection(scalar(2),variance(1),scalar(-1),variance(4),o);
        check(best.complete() && best.first_weight==1.0 && best.state(0)==2 && best.covariance(0,0)==1,
              "Scalar covariance dominance selects exact endpoint");
        const auto swapped=covariance_intersection(scalar(-1),variance(4),scalar(2),variance(1),o);
        check(swapped.complete() && swapped.first_weight==0.0 && swapped.state(0)==2 && swapped.covariance(0,0)==1,
              "Scalar endpoint orientation");
        const auto equal=covariance_intersection(scalar(2),variance(1),scalar(-1),variance(1),o);
        check(equal.complete() && equal.first_weight==.5 && equal.state(0)==.5 && equal.covariance(0,0)==1,
              "Equal covariance tie preserves midpoint and covariance");
    }
}
void fixed_weight_mean_cancellation() {
    const double w = 0x1p-1000, tiny = std::numeric_limits<double>::denorm_min();
    for (double sign : {1.,-1.}) {
        const auto r = covariance_intersection(scalar(sign*0x1p1000),variance(1.),
                                               scalar(-sign),variance(1.),fixed(w));
        // w*2^1000-(1-w) = w; forming rounded 1-w first loses that term.
        check(r.complete() && r.first_weight == w && r.evaluations == 0 &&
                  r.covariance(0,0) == 1. && r.state(0) == sign*w,
              "Equal covariance preserves the exact tiny complement in the signed mean");
    }
    {
        Matrix p(2,2); p<<2.,.5,.5,1.;
        Vector x(2),y(2); x<<0x1p1000,-0x1p1000;y<<-1.,1.;
        const auto r=covariance_intersection(x,p,y,p,fixed(w));
        check(r.complete()&&r.covariance==p&&r.state(0)==w&&r.state(1)==-w,
              "Equal correlated covariance uses the exact coordinate convex combination");
    }
    {
        const auto r=covariance_intersection(scalar(0x1p60),variance(1.),
            scalar(-0x1p60-512.),variance(1.),fixed(std::nextafter(.5,1.)));
        check(r.complete()&&r.covariance(0,0)==1.&&r.state(0)==0x1p-44,
              "Ordinary represented weight retains signed product errors after cancellation");
    }
    {
        auto r=covariance_intersection(scalar(0x1p999),variance(1.),scalar(-1.),variance(2.),fixed(w));
        check(r.complete()&&r.covariance(0,0)==2.&&r.state(0)==w,
              "Unequal covariance precision numerator w/(1+w) remains positive");
        r=covariance_intersection(scalar(0x1p1001),variance(2.),scalar(-1.),variance(1.),fixed(w));
        check(r.complete()&&r.covariance(0,0)==1.&&r.state(0)==w,
              "Reversed unequal precision numerator 2w/(2-w) remains positive");
    }
    {
        const auto r=covariance_intersection(scalar(3.*0x1p60+512.),variance(3.),
                                             scalar(-0x1p60-256.),variance(1.),fixed(.5));
        check(r.complete()&&r.covariance(0,0)==1.5&&r.state(0)==-64.,
              "Unequal ordinary covariance gain rounding cannot double a signed mean");
    }
    {
        const auto r=covariance_intersection(scalar(0x1p1000+0x1p948),variance(0x1p1000),
                                             scalar(-0x1p1001),variance(0x1p1001),fixed(.5));
        check(r.complete(),"Extreme physical triple products may have a finite precision quotient");
        relative(r.state(0),0x1p949/3.,3e-15,"Signed precision quotient from original represented products");
        relative(r.covariance(0,0),(4./3.)*0x1p1000,3e-15,"Covariance harmonic mean unchanged");
    }
    {
        const auto r=covariance_intersection(scalar(0x1p1023),variance(1.),
                                             scalar(-0x1p-51),variance(1.),fixed(tiny));
        check(r.complete()&&r.state(0)==0.&&r.covariance(0,0)==1.,
              "A genuinely subrounding signed mean still rounds to zero");
        const auto maximum=std::numeric_limits<double>::max();
        const auto equal=covariance_intersection(scalar(maximum),variance(maximum),
                                            scalar(maximum),variance(maximum),fixed(.37));
        check(equal.complete()&&equal.state(0)==maximum&&equal.covariance(0,0)==maximum,
              "Equal maximum states and covariance remain exact");
        for (double a : {0.,1.}) {
            const auto endpoint=covariance_intersection(scalar(2.),variance(1.),scalar(-1.),variance(4.),fixed(a));
            check(endpoint.complete()&&endpoint.state(0)==(a==1.?2.:-1.)&&
                  endpoint.covariance(0,0)==(a==1.?1.:4.),"Fixed endpoints are exact");
        }
    }
}

void diagonal_optimization() {
    Matrix p=Matrix::Zero(2,2),q=p;
    p.diagonal()<<1.,9.;q.diagonal()<<9.,1.;
    Vector x(2),y(2);x<<2.,3.;y<<-4.,1.;
    for (const auto criterion : {CovarianceIntersectionCriterion::trace,CovarianceIntersectionCriterion::log_determinant}) {
        CovarianceIntersectionOptions o; o.criterion=criterion;
        const auto r=covariance_intersection(x,p,y,q,o);
        check(r.complete() && r.evaluations>0 && r.bracket_upper-r.bracket_lower<=o.weight_tolerance,
              "Interior covariance optimum diagnostics");
        near(r.first_weight,.5,2e-7,"Symmetric diagonal optimal weight");
        check(r.covariance.isApprox(1.8*Matrix::Identity(2,2),5e-7),"Symmetric diagonal optimum covariance");
        Vector expected;expected.resize(2);expected<<1.4,1.2;
        check(r.state.isApprox(expected,5e-7),"Symmetric diagonal optimum state");
    }
    // A valid shared standardized error (coordinates exchanged) can attain
    // the CI directional bound, while independent-information fusion is too
    // optimistic by exactly a factor two in this example.
    Vector z1(2),z2(2);z1<<1.,2.;z2<<11.,22.;
    const auto witness=covariance_intersection(z1,p,z2,q,fixed(.5));
    check(witness.complete()&&witness.state.isApprox((Vector(2)<<2.,20.).finished(),2e-15)&&
          witness.covariance.isApprox(1.8*Matrix::Identity(2,2),2e-15),"CI shared-error witness");
    Matrix k1=Matrix::Zero(2,2),k2=k1,cross=k1;
    k1.diagonal()<<.9,.1;k2.diagonal()<<.1,.9;
    cross(0,1)=1.;cross(1,0)=9.; // diag(1,3) * swap * diag(3,1)
    const Matrix actual=k1*p*k1.transpose()+k2*q*k2.transpose()+
                         k1*cross*k2.transpose()+k2*cross.transpose()*k1.transpose();
    const Vector direction=Vector::Constant(2,std::sqrt(.5));
    near((direction.transpose()*actual*direction)(0,0),1.8,2e-15,"Admissible correlation attains CI bound");
    near((direction.transpose()*witness.covariance*direction)(0,0),1.8,2e-15,"CI bound not falsely independent .9");
    Matrix units=Matrix::Identity(2,2);units(0,0)=2.;
    CovarianceIntersectionOptions trace_units;trace_units.criterion=CovarianceIntersectionCriterion::trace;
    const auto changed_trace=covariance_intersection(units*z1,units*p*units,units*z2,units*q*units,trace_units);
    const auto changed_logdet=covariance_intersection(units*z1,units*p*units,units*z2,units*q*units);
    check(changed_trace.complete()&&changed_logdet.complete(),"Both scaled criteria succeed");
    near(changed_trace.first_weight,17./24.,2e-7,"Trace weight depends on coordinate units");
    near(changed_logdet.first_weight,.5,2e-7,"Logdet weight invariant to diagonal unit rescaling");
    check(changed_trace.covariance.isApprox((Matrix(2,2)<<27./5.,0.,0.,27./10.).finished(),5e-7),
          "Analytic trace-optimal scaled covariance");
    Matrix shear(2,2);shear<<2.,1.,0.,1.;
    const auto dense_witness=covariance_intersection(shear*z1,shear*p*shear.transpose(),
                                                    shear*z2,shear*q*shear.transpose(),fixed(.5));
    check(dense_witness.complete()&&dense_witness.state.isApprox((Vector(2)<<24.,20.).finished(),2e-13)&&
          dense_witness.covariance.isApprox((Matrix(2,2)<<9.,1.8,1.8,1.8).finished(),2e-13),
          "Analytic dense CI under nonorthogonal coordinate transformation");
    p.diagonal()<<1.,4.;q.diagonal()<<9.,1.;
    CovarianceIntersectionOptions o;
    const auto logdet=covariance_intersection(x,p,y,q,o);
    near(logdet.first_weight,29./48.,2e-7,"Analytic asymmetric logdet optimum");
    o.criterion=CovarianceIntersectionCriterion::trace;
    const double ratio=std::sqrt(32./27.);
    const double expected=(ratio-1./9.)/(8./9.+.75*ratio);
    const auto trace=covariance_intersection(x,p,y,q,o);
    check(logdet.complete() && trace.complete(),"Both diagonal optimizations succeed");
    near(trace.first_weight,expected,2e-7,"Analytic asymmetric trace optimum");
    // Diagonal dominance can certify an exact endpoint without sampling the objective.
    q=2.0*p;
    const auto endpoint=covariance_intersection(x,p,y,q,o);
    check(endpoint.complete() && endpoint.first_weight==1.0 && endpoint.covariance==p && endpoint.state==x &&
              endpoint.evaluations==0,
          "Matrix covariance dominance certifies first endpoint");
    o.maximum_evaluations=1;
    q.diagonal()<<9.,1.; // Crossing axes have no dominance certificate.
    const auto limited=covariance_intersection(x,p,y,q,o);
    check(!limited.complete() && limited.status==NumericalStatus::max_iterations && limited.evaluations==1,
          "One evaluation is not successful crossing weight optimization");
}
void exact_diagonal_dominance() {
    const Vector x=(Vector(3)<<2.,-3.,5.).finished();
    const Vector y=(Vector(3)<<-1.,4.,.25).finished();
    const auto diagonal=[](double a,double b,double c) {
        return Matrix((Vector(3)<<a,b,c).finished().asDiagonal());
    };
    const double tiny=std::numeric_limits<double>::denorm_min();
    const double huge=0x1p1023;
    for (auto criterion : {CovarianceIntersectionCriterion::trace,
                           CovarianceIntersectionCriterion::log_determinant}) {
        CovarianceIntersectionOptions options;options.criterion=criterion;
        options.maximum_evaluations=1;
        for (const auto& pair : {
                 std::pair<Matrix,Matrix>{diagonal(1.,4.,8.),diagonal(2.,4.,16.)},
                 {diagonal(1.,4.,8.),diagonal(std::nextafter(1.,2.),4.,8.)},
                 {diagonal(tiny,0x1p-1000,huge),diagonal(2.*tiny,0x1p-999,huge)}}) {
            for (bool reverse : {false,true}) {
                const auto r=reverse?covariance_intersection(y,pair.second,x,pair.first,options):
                                     covariance_intersection(x,pair.first,y,pair.second,options);
                const double selected=reverse?0.:1.;
                check(r.complete()&&r.first_weight==selected&&r.evaluations==0&&
                          r.bracket_lower==selected&&r.bracket_upper==selected&&r.state==x&&
                          r.covariance==pair.first&&std::isfinite(r.log_trace)&&std::isfinite(r.log_determinant),
                      "Strict diagonal dominance uses exact endpoint in a one-evaluation budget");
                const auto endpoint=reverse?covariance_intersection(y,pair.second,x,pair.first,fixed(0.)):
                                            covariance_intersection(x,pair.first,y,pair.second,fixed(1.));
                check(r.log_trace==endpoint.log_trace&&r.log_determinant==endpoint.log_determinant,
                      "Analytic endpoint keeps original physical diagnostics");
            }
        }
        Matrix p=diagonal(1.,4.,8.),q=diagonal(2.,8.,16.);
        const auto equal=covariance_intersection(x,p,y,p,options);
        check(equal.complete()&&equal.first_weight==.5&&equal.evaluations==0,
              "Equal covariance retains analytic midpoint");
        const auto requested=covariance_intersection(x,p,y,q,fixed(.25));
        check(requested.complete()&&requested.first_weight==.25&&requested.evaluations==0,
              "Fixed weight is not reoptimized even for dominance");
        // Being diagonal is essential for the coordinatewise certificate.
        q(0,1)=q(1,0)=.1;
        const auto correlated=covariance_intersection(x,p,y,q,options);
        check(!correlated.complete()&&correlated.evaluations==1,
              "Correlated pair retains the numerical search budget");
        q(0,0)=0.;
        bool invalid=false;
        try {(void)covariance_intersection(x,p,y,q,options);} catch (const std::invalid_argument&) {invalid=true;}
        check(invalid,"Analytic dominance cannot bypass invalid covariance validation");
    }
}
void dense_identity_and_correlations() {
    Matrix p(2,2),q(2,2); p<<4.,1.2,1.2,1.5;q<<1.7,-.4,-.4,5.;
    Vector x(2),y(2);x<<2.,-3.;y<<-.7,4.1;
    const Matrix ip=inverse2(p),iq=inverse2(q);
    const Matrix lp=Eigen::LLT<Matrix>(p).matrixL(),lq=Eigen::LLT<Matrix>(q).matrixL();
    for(const double w:{0.,.01,.15,.37,.5,.82,.99,1.}) {
        const Matrix ref=inverse2(w*ip+(1-w)*iq);
        const Matrix k1=w*ref*ip,k2=(1-w)*ref*iq;
        const Vector state=k1*x+k2*y;
        const auto r=covariance_intersection(x,p,y,q,fixed(w));
        check(r.complete() && r.covariance.isApprox(ref,3e-13) && r.state.isApprox(state,3e-13),
              "Dense CI matches independent 2x2 information-form oracle");
        near(r.log_trace,std::log(ref.trace()),3e-13,"Dense CI log trace");
        near(r.log_determinant,std::log(ref(0,0)*ref(1,1)-ref(0,1)*ref(1,0)),3e-13,"Dense CI log determinant");
        const auto swapped=covariance_intersection(y,q,x,p,fixed(1-w));
        check(swapped.complete() && swapped.state.isApprox(r.state,3e-13) &&
                  swapped.covariance.isApprox(r.covariance,3e-13),"Dense CI exchange symmetry");
        // Construct valid joint error covariance using arbitrary shared standardized
        // errors with cross correlation of operator norm at most one. Check
        // the conservative bound against these independent actual covariances.
        for (const double rho:{-1.,-.7,0.,.5,1.}) {
            Matrix rotation(2,2);rotation<<0.,-1.,1.,0.;
            const Matrix cross=rho*lp*rotation*lq.transpose();
            const Matrix actual=k1*p*k1.transpose()+k2*q*k2.transpose()+
                                k1*cross*k2.transpose()+k2*cross.transpose()*k1.transpose();
            const Matrix gap=r.covariance-actual;
            const Eigen::SelfAdjointEigenSolver<Matrix> eig(0.5*gap+0.5*gap.transpose());
            check(eig.info()==Eigen::Success && eig.eigenvalues().minCoeff()>-1e-12,"CI covariance bound under unknown valid correlation");
        }
    }
    // Mixed coordinate units: covariance congruence and state transformation.
    const Vector units=(Vector(2)<<0x1p500,0x1p-500).finished();
    const Matrix d=units.asDiagonal(),id=units.cwiseInverse().asDiagonal();
    const auto ordinary=covariance_intersection(x,p,y,q,fixed(.37));
    const auto scaled=covariance_intersection(d*x,d*p*d,d*y,d*q*d,fixed(.37));
    check(ordinary.complete()&&scaled.complete()&&(id*scaled.state).isApprox(ordinary.state,2e-12)&&
          (id*scaled.covariance*id).isApprox(ordinary.covariance,2e-12),"Dense CI coordinate scaling");
    const auto normal_opt=covariance_intersection(x,p,y,q);
    const auto scaled_opt=covariance_intersection(d*x,d*p*d,d*y,d*q*d);
    check(normal_opt.complete()&&scaled_opt.complete(),"Dense logdet optimization in mixed units");
    near(scaled_opt.first_weight,normal_opt.first_weight,3e-7,"Minimum logdet weight is invariant under nonsingular unit scaling");
    // Dense optimized objectives are no worse than the independent coarse grid.
    for(const auto criterion:{CovarianceIntersectionCriterion::trace,CovarianceIntersectionCriterion::log_determinant}) {
        CovarianceIntersectionOptions o; o.criterion=criterion;
        const auto best=covariance_intersection(x,p,y,q,o);
        check(best.complete(),"Dense optimized CI completes");
        for(int i=0;i<=100;++i) {
            const double w=i/100.;const Matrix oracle=inverse2(w*ip+(1-w)*iq);
            const double f=criterion==CovarianceIntersectionCriterion::trace?std::log(oracle.trace()):
                            std::log(oracle(0,0)*oracle(1,1)-oracle(0,1)*oracle(1,0));
            const double actual=criterion==CovarianceIntersectionCriterion::trace?best.log_trace:best.log_determinant;
            check(actual<=f+2e-12,"Optimized covariance objective beats independent grid");
        }
    }
}
void extreme_diagonal() {
    const double tiny=std::numeric_limits<double>::denorm_min(),big=std::numeric_limits<double>::max();
    Matrix p=Matrix::Zero(2,2),q=p;
    p.diagonal()<<tiny,big;q.diagonal()<<big,tiny;
    const Vector x=(Vector(2)<<1.,-2.).finished(),y=(Vector(2)<<3.,4.).finished();
    const auto r=covariance_intersection(x,p,y,q,fixed(.5));
    check(r.complete()&&r.covariance(0,0)==2*tiny&&r.covariance(1,1)==2*tiny&&r.state(0)==1.&&r.state(1)==4.,
          "Opposite subnormal/maximum variance channels retain information");
    const auto opt=covariance_intersection(x,p,y,q);
    check(opt.complete()&&std::abs(opt.first_weight-.5)<5e-7&&opt.covariance(0,0)==2*tiny&&opt.covariance(1,1)==2*tiny,
          "Extreme diagonal logdet optimization without raw inverses");
    const auto shifted=covariance_intersection(scalar(0),variance(0x1p-600),scalar(0x1p1000),variance(0x1p600),fixed(.5));
    check(shifted.complete(),"Subnormal relative information weight remains usable");
    relative(shifted.state(0),0x1p-200,4e-15,"Information fraction smaller than minimum subnormal times huge state remains finite");
    relative(shifted.covariance(0,0),0x1p-599,4e-15,"Extreme precision ratio variance");
    const auto small_weight=covariance_intersection(scalar(1.),variance(0x1p-600),scalar(0.),variance(0x1p500),fixed(tiny));
    check(small_weight.complete(),"Small but nonzero CI weight is not discarded");
    near(small_weight.state(0),1./(1.+0x1p-26),4e-15,"Tiny weight and disparate variance balance");
    relative(small_weight.covariance(0,0),0x1p474/(1.+0x1p-26),4e-15,"Tiny weight precision balance");
    // One equal maximum coordinate with another unequal coordinate must not
    // spuriously overflow when reciprocal precisions are combined.
    Matrix mixed_p=Matrix::Zero(2,2),mixed_q=mixed_p;
    mixed_p.diagonal()<<big,1.;mixed_q.diagonal()<<big,2.;
    const auto mixed=covariance_intersection(x,mixed_p,y,mixed_q,fixed(.37));
    check(mixed.complete()&&mixed.covariance(0,0)==big,"Equal maximum variance in mixed diagonal pair remains exact");
    Matrix equal=big*Matrix::Identity(2,2);
    const auto e=covariance_intersection(Vector::Constant(2,big),equal,Vector::Constant(2,big),equal,fixed(.37));
    check(e.complete()&&e.covariance(0,0)==big&&e.state(0)==big&&std::isfinite(e.log_trace)&&e.log_trace>std::log(big),
          "Log trace remains finite when physical trace overflows, equal weights retain bound");
}
void dense_opposed_ranges() {
    const double small=0x1p-900, large=0x1p900, rho=.3;
    Matrix p(2,2),q(2,2);p<<small,rho,rho,large;q<<large,rho,rho,small;
    Vector x(2),y(2);x<<1.,2.;y<<3.,4.;
    const auto r=covariance_intersection(x,p,y,q,fixed(.5));
    check(r.complete(),"Dense CI withstands opposed precision scales in different coordinates");
    const double expected=2.*small*(1-rho*rho);
    relative(r.covariance(0,0),expected,2e-14,"Opposed scale first covariance");
    relative(r.covariance(1,1),expected,2e-14,"Opposed scale second covariance");
    check(r.covariance(0,1)==0.0&&r.covariance(1,0)==0.0&&
          r.state.isApprox((Vector(2)<<1.,4.).finished(),2e-14),"Unrepresentable offdiagonal rounds to zero while finite state and variances survive");
}
void dense_isolated_scalar_range() {
    Matrix p=Matrix::Zero(3,3),q=p;
    p(0,0)=q(0,0)=0x1p-1000;
    p.bottomRightCorner(2,2)<<2.,.25,.25,3.;
    q.bottomRightCorner(2,2)<<3.,.5,.5,4.;
    Vector x(3),y(3);x<<0x1p1000,1.,-2.;y<<0.,-3.,4.;
    CovarianceIntersectionOptions options;
    options.criterion=CovarianceIntersectionCriterion::fixed_weight;
    options.first_weight=std::numeric_limits<double>::denorm_min();
    auto fit=covariance_intersection(x,p,y,q,options);
    check(fit.complete()&&fit.first_weight==options.first_weight,"Dense CI isolated axis fixed weight");
    check(fit.state(0)==0x1p-74&&fit.covariance(0,0)==0x1p-1000,
          "Recover representable isolated state after dense gain product underflow");
    check(fit.covariance.row(0).tail(2).isZero(0.)&&fit.covariance.col(0).tail(2).isZero(0.),
          "Exact independent scalar block keeps zero cross covariance");
    const auto coupled=covariance_intersection(Vector(x.tail(2)),Matrix(p.bottomRightCorner(2,2)),
                                               Vector(y.tail(2)),Matrix(q.bottomRightCorner(2,2)),options);
    check(coupled.complete()&&fit.state.tail(2).isApprox(coupled.state,1e-14)&&
          fit.covariance.bottomRightCorner(2,2).isApprox(coupled.covariance,1e-14),
          "Remaining genuinely coupled block retains its dense fusion");
    q(0,0)=0x1p-999;
    fit=covariance_intersection(x,p,y,q,options);
    check(fit.complete()&&fit.state(0)==0x1p-73&&fit.covariance(0,0)==0x1p-999,
          "Unequal isolated scalar precisions preserve tiny weighted state contribution");
    x(0)=-x(0);
    fit=covariance_intersection(x,p,y,q,options);
    check(fit.complete()&&fit.state(0)==-0x1p-73,"Signed isolated scalar contribution");

    // Nonzero small coupling is not a structural zero, and must not be
    // replaced by the independent scalar formula. Use a moderate dense
    // direct information inverse as an independent reference.
    p(0,0)=2.;q(0,0)=3.;p(0,1)=p(1,0)=0x1p-24;
    q(0,1)=q(1,0)=-0x1p-25;x(0)=1.;y(0)=-2.;options.first_weight=.4;
    fit=covariance_intersection(x,p,y,q,options);
    const Matrix ip=p.inverse(),iq=q.inverse();
    const Matrix reference=(options.first_weight*ip+(1.-options.first_weight)*iq).inverse();
    const Vector mean=reference*(options.first_weight*ip*x+(1.-options.first_weight)*iq*y);
    check(fit.complete()&&fit.state.isApprox(mean,2e-13)&&fit.covariance.isApprox(reference,2e-13)&&
          std::abs(fit.covariance(0,1))>0x1p-30,
          "Small nonzero covariance coupling remains genuinely dense");
}

void invalid_data() {
    const auto rejects=[](const auto& operation){
        try{ operation(); } catch(const std::invalid_argument&) { return; }
        throw std::runtime_error("CI invalid input accepted");
    };
    const Matrix p=Matrix::Identity(2,2);const Vector x=Vector::Zero(2);
    rejects([&]{(void)covariance_intersection(x,p,Vector::Zero(3),p);});
    rejects([&]{(void)covariance_intersection(x,p,x,Matrix::Zero(2,2));});
    Matrix singular=Matrix::Ones(2,2);rejects([&]{(void)covariance_intersection(x,p,x,singular);});
    Matrix indefinite=p;indefinite(0,1)=indefinite(1,0)=2.;rejects([&]{(void)covariance_intersection(x,p,x,indefinite);});
    Matrix nonsymmetric=p;nonsymmetric(0,1)=.3;rejects([&]{(void)covariance_intersection(x,p,x,nonsymmetric);});
    Matrix nonfinite=p;nonfinite(0,0)=std::numeric_limits<double>::infinity();rejects([&]{(void)covariance_intersection(x,p,x,nonfinite);});
    rejects([&]{(void)covariance_intersection(x,p,x,p,fixed(-.1));});
    CovarianceIntersectionOptions o;o.weight_tolerance=0.;rejects([&]{(void)covariance_intersection(x,p,x,p,o);});
    o.weight_tolerance=1e-8;o.maximum_evaluations=0;rejects([&]{(void)covariance_intersection(x,p,x,p,o);});
}
}
// The exact raw covariance (2,4;4,8) has determinant zero, even
// though rounded sqrt(2)*sqrt(8) is greater than 4. A 3D example has
// positive leading second-order principal minor but determinant zero.
void strict_small_covariance_validation() {
    auto verify = [](const Matrix& singular, const Matrix& adjacent) {
        const auto n=singular.rows();
        const Vector first=Vector::Ones(n),second=2.*first;
        const Matrix ordinary=Matrix::Identity(n,n);
        CovarianceIntersectionOptions fixed;
        fixed.criterion=CovarianceIntersectionCriterion::fixed_weight;
        for (const double w:{0.,.5,1.}) {
            fixed.first_weight=w;
            for (const bool invalid_first:{true,false}) {
                bool rejected=false;
                try {
                    const Matrix& a=invalid_first?singular:ordinary;
                    const Matrix& b=invalid_first?ordinary:singular;
                    (void)covariance_intersection(first,a,second,b,fixed);
                } catch (const std::invalid_argument&) {rejected=true;}
                check(rejected,"Even an unused CI endpoint covariance must be strictly SPD");
            }
        }
        bool rejected=false;
        try {(void)covariance_intersection(first,singular,second,singular);}
        catch (const std::invalid_argument&) {rejected=true;}
        check(rejected,"Equal exact-singular CI covariance cannot be reported as SPD success");
        const auto valid=covariance_intersection(first,adjacent,second,adjacent);
        // This nearby SPD control is deliberately resolved by the original
        // factor on binary64; the exact validation must not reject it.
        check(valid.complete() && (valid.covariance.array()==adjacent.array()).all(),
              "Adjacent genuinely positive represented covariance remains admissible");
    };
    for (double sign:{1.,-1.}) {
        Matrix rank1(2,2);rank1<<2.,sign*4.,sign*4.,8.;
        Matrix positive=rank1;
        positive(0,1)=positive(1,0)=std::nextafter(sign*4.,0.);
        verify(rank1,positive);
    }
    Matrix rank2(3,3);rank2<<2.,0.,2.,0.,2.,2.,2.,2.,4.;
    Matrix positive=rank2;positive(2,2)=4.+0x1p-47;
    verify(rank2,positive);
    // Mild asymmetry already admitted in correlation units keeps its
    // existing interpretation; this change adds no asymmetric proof.
    Matrix asymmetric(2,2);asymmetric<<1.,.25,.25+0x1p-50,2.;
    const Vector u=Vector::Ones(2);
    const auto near_symmetric=covariance_intersection(u,asymmetric,u,asymmetric);
    check(near_symmetric.complete()&&near_symmetric.covariance(0,1)==near_symmetric.covariance(1,0),
          "Existing tolerated asymmetry path remains unchanged");
}

int main() {
    strict_small_covariance_validation();scalar_cases();fixed_weight_mean_cancellation();diagonal_optimization();exact_diagonal_dominance();dense_identity_and_correlations();extreme_diagonal();dense_opposed_ranges();dense_isolated_scalar_range();invalid_data();}
