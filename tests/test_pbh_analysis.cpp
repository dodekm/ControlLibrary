#include <control_library/pbh_analysis.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

using namespace control_library;

namespace {
void check(bool valid, const char* message) {
    if (!valid)
        throw std::runtime_error(message);
}
void near(double actual, double expected, double tolerance, const char* message) {
    check(std::isfinite(actual) && std::abs(actual-expected) <= tolerance, message);
}

ContinuousStateSpace plant(const Matrix& a, const Matrix& b, const Matrix& c) {
    return {a, b, c, Matrix::Zero(c.rows(),b.cols())};
}
DiscreteStateSpace discrete(const ContinuousStateSpace& m) {
    return {m.A,m.B,m.C,m.D,0.25};
}

void stable_hidden_modes() {
    // Hidden stable mode -2; unstable +1 reachable and observed, +2 reachable
    // but unobserved. Distinct simple modes make ranks exact by inspection.
    Matrix a = Matrix::Zero(3,3), b(3,1), c(1,3);
    a.diagonal() << -2, 1, 2;
    b << 0,1,1;
    c << 0,1,0;
    const auto result = analyze_pbh(plant(a,b,c));
    check(!result.controllable && !result.observable, "Full PBH tests detect stable hidden mode");
    check(result.stabilizability == PBHConclusion::satisfied &&
              result.detectability == PBHConclusion::violated, "Distinguish stabilizability and detectability");
    check(result.modes.size()==3 && result.modes[0].pole.real()==-2 &&
              result.modes[0].stability == PBHStability::strictly_stable &&
              result.modes[0].controllability_rank==2 && result.modes[0].observability_rank==2 &&
              result.modes[1].controllability_rank==3 && result.modes[1].observability_rank==3 &&
              result.modes[2].controllability_rank==3 && result.modes[2].observability_rank==2,
          "Exact per-mode PBH ranks");
    c(0,2)=1;
    const auto hidden=analyze_pbh(plant(a,b,c));
    check(!hidden.controllable && !hidden.observable &&
              hidden.stabilizability == PBHConclusion::satisfied && hidden.detectability == PBHConclusion::satisfied,
          "Stable hidden mode need not prevent stabilization/detection");

    a.diagonal()<<0.5,-0.75,2;
    b<<0,0,1;
    c<<0,0,1;
    const auto sampled=analyze_pbh(discrete(plant(a,b,c)));
    check(!sampled.controllable && !sampled.observable &&
              sampled.stabilizability == PBHConclusion::satisfied && sampled.detectability == PBHConclusion::satisfied,
          "Discrete-time stable hidden modes use unit disk not left half-plane");

    a.diagonal()<<-2,-1,-3;
    const auto unforced=analyze_pbh(plant(a,Matrix(3,0),Matrix(0,3)));
    check(!unforced.controllable && !unforced.observable &&
              unforced.stabilizability==PBHConclusion::satisfied && unforced.detectability==PBHConclusion::satisfied,
          "Autonomous stable plant has vacuous stabilizability/detectability");
}

void marginal_and_uncertain_modes() {
    Matrix a=Matrix::Zero(2,2), b=Matrix::Zero(2,1), c=Matrix::Zero(1,2);
    a(0,0)=0; a(1,1)=-1;
    auto result=analyze_pbh(plant(a,b,c));
    check(result.modes[0].stability==PBHStability::not_strictly_stable &&
              result.stabilizability==PBHConclusion::violated && result.detectability==PBHConclusion::violated,
          "Exact continuous-time zero pole requires rank");
    for (double boundary : {-1.0,1.0}) {
        a(0,0)=boundary; a(1,1)=0.5;
        result=analyze_pbh(discrete(plant(a,b,c)));
        check(result.modes[0].stability==PBHStability::not_strictly_stable &&
                  result.stabilizability==PBHConclusion::violated && result.detectability==PBHConclusion::violated,
              "Both exact real unit-circle boundaries require rank");
    }
    a<<0,-1,1,0;
    for (bool sampled : {false,true}) {
        const auto m=plant(a,b,c);
        result=sampled ? analyze_pbh(discrete(m)) : analyze_pbh(m);
        check(result.modes[0].stability==PBHStability::unresolved &&
                  result.modes[1].stability==PBHStability::unresolved &&
                  result.stabilizability==PBHConclusion::inconclusive && result.detectability==PBHConclusion::inconclusive,
              "Dense complex boundary is numerically unresolved rather than silently stable");
        Matrix eye=Matrix::Identity(2,2);
        const auto actuated=plant(a,eye,eye);
        result=sampled ? analyze_pbh(discrete(actuated)) : analyze_pbh(actuated);
        check(result.controllable && result.observable &&
                  result.stabilizability==PBHConclusion::satisfied && result.detectability==PBHConclusion::satisfied,
              "Full rank at unresolved modes does meet the numerical PBH test");
    }
    a.diagonal().setConstant(1e-8);
    result=analyze_pbh(plant(a,b,c));
    check(result.modes[0].stability==PBHStability::not_strictly_stable &&
              result.stabilizability==PBHConclusion::violated && result.detectability==PBHConclusion::violated,
          "Resolved unstable complex continuous pair");
    a.diagonal().setConstant(-1e-8);
    result=analyze_pbh(plant(a,b,c));
    check(result.modes[0].stability==PBHStability::strictly_stable &&
              result.stabilizability==PBHConclusion::satisfied && result.detectability==PBHConclusion::satisfied,
          "Resolved stable complex continuous pair");
    a << 0,-1.01,1.01,0;
    result=analyze_pbh(discrete(plant(a,b,c)));
    check(result.modes[0].stability==PBHStability::not_strictly_stable &&
              result.detectability==PBHConclusion::violated, "Resolved unstable discrete complex pair");
    a *= 0.9;
    result=analyze_pbh(discrete(plant(a,b,c)));
    check(result.modes[0].stability==PBHStability::strictly_stable &&
              result.detectability==PBHConclusion::satisfied, "Resolved stable discrete complex pair");
}

void exact_two_state_spectral_contradiction() {
    Matrix a(2,2);
    const Matrix empty_b(2,0),empty_c(0,2),zero=Matrix::Zero(2,2),eye=Matrix::Identity(2,2);
    const auto check_modes=[&](const Matrix& m,bool sampled) {
        for(int mode=0;mode<3;++mode) {
            const Matrix& b=mode==0?empty_b:mode==1?zero:eye;
            const Matrix& c=mode==0?empty_c:mode==1?zero:eye;
            const auto r=sampled?analyze_pbh(discrete(plant(m,b,c))):analyze_pbh(plant(m,b,c));
            // The exact sign contradiction must not depend on whether a
            // particular Schur backend splits both approximations to the
            // stable side or resolves one as unstable. Preserve a correct
            // resolved individual mode; do not require a fabricated label.
            check(r.modes.size()==2&&
                  !(r.modes[0].stability==PBHStability::strictly_stable&&
                    r.modes[1].stability==PBHStability::strictly_stable),
                  "Do not call both numerical poles stable when exact global signs disagree");
            if(mode<2) {
                check(r.reachable_subspace_dimension==0&&r.observable_subspace_dimension==0&&
                      r.stabilizability!=PBHConclusion::satisfied&&r.detectability!=PBHConclusion::satisfied,
                      "Completely hidden original non-stable dynamics cannot satisfy PBH");
            } else {
                check(r.controllable&&r.observable&&r.stabilizability==PBHConclusion::satisfied&&
                      r.detectability==PBHConclusion::satisfied,
                      "Full port rank still meets PBH with unidentifiable modal stability");
            }
        }
    };
    // trace=-2*2^-23, det=0 exactly. Rounded Schur previously placed
    // both poles inside the strict region, despite the true zero pole.
    double s=0x1p-23;
    a<<8.-s,8.-0x1p-49,-8.,-8.-s;
    check_modes(a,false);
    // The rank-one matrix has im A and row A each one-dimensional,
    // with an exactly marginal hidden complement. Do not infer a
    // satisfied hidden stability conclusion from a perturbed spectrum.
    const auto partial=analyze_pbh(plant(a,a.col(0),a.row(0)));
    check(partial.reachable_subspace_dimension==1&&partial.observable_subspace_dimension==1&&
          partial.stabilizability!=PBHConclusion::satisfied&&
          partial.detectability!=PBHConclusion::satisfied,
          "Partly hidden contradictory eigenvalues are unresolved rather than assumed stable");
    // det=-2^-53 exactly, then a single ULP restores det>0.
    s=0x1p-25;a<<1.5-s,1.5-3*0x1p-52,-1.5,-1.5-s;
    check_modes(a,false);
    a(0,1)=std::nextafter(a(0,1),2.);
    const auto stable=analyze_pbh(plant(a,empty_b,empty_c));
    if(stable.modes[0].stability==PBHStability::strictly_stable&&
       stable.modes[1].stability==PBHStability::strictly_stable)
        check(stable.stabilizability==PBHConclusion::satisfied&&stable.detectability==PBHConclusion::satisfied,
              "Exact stable neighbor retains the resolved hidden subspace success");
    Matrix ordinary(2,2);ordinary<<-2.,.5,-.4,-1.;
    const auto resolved=analyze_pbh(plant(ordinary,empty_b,empty_c));
    check(resolved.stabilizability==PBHConclusion::satisfied&&resolved.detectability==PBHConclusion::satisfied,
          "Ordinary dense stable hidden modes retain success");
    // For sampled A, det(I-A)=-4u+3u² <0, s=2^-23, u=2^-50.
    // The old computed spectrum had both poles strictly inside the disk.
    s=0x1p-23;const double u=0x1p-50;
    a<<6.-s,5.-u,-5.+3*u,-4.-s;
    check_modes(a,true);check_modes(-a,true);
}

void repeated_and_dense_modes() {
    Matrix a(2,2), b(2,1), c(1,2);
    a<<2,1,0,2;
    b<<0,1; c<<1,0;
    for (bool sampled : {false,true}) {
        const auto m=plant(a,b,c);
        const auto full=sampled ? analyze_pbh(discrete(m)) : analyze_pbh(m);
        check(full.controllable && full.observable && full.modes.size()==2 &&
                  full.modes[0].pole==full.modes[1].pole && full.modes[0].controllability_rank==2 &&
                  full.modes[1].observability_rank==2 && full.stabilizability==PBHConclusion::satisfied &&
                  full.detectability==PBHConclusion::satisfied, "Defective repeated Jordan mode full PBH rank");
    }
    b<<1,0; c<<0,1;
    const auto missing=analyze_pbh(plant(a,b,c));
    check(!missing.controllable && !missing.observable && missing.modes[0].controllability_rank==1 &&
              missing.modes[1].observability_rank==1 && missing.stabilizability==PBHConclusion::violated &&
              missing.detectability==PBHConclusion::violated, "Defective repeated mode rank deficiency");

    // Orthogonal dyadic rotation of integer block matrix, no basis rounding.
    // Stable conjugate pair -2 +/- i is hidden; unstable +1 sensed/actuated;
    // +3 is sensed but unactuated. Four distinct modes allow exact rank oracle.
    Matrix ar=Matrix::Zero(4,4), br(4,1), cr(1,4), u(4,4);
    ar.topLeftCorner(2,2)<<-2,-1,1,-2;
    ar(2,2)=1; ar(3,3)=3;
    br<<0,0,1,0;
    cr<<0,0,1,1;
    u<<1,1,1,1,1,-1,1,-1,1,1,-1,-1,1,-1,-1,1;
    u*=0.5;
    const auto dense=analyze_pbh(plant(u*ar*u.transpose(),u*br,cr*u.transpose()));
    check(!dense.controllable && !dense.observable && dense.stabilizability==PBHConclusion::violated &&
              dense.detectability==PBHConclusion::satisfied, "Rotated complex/real model modal aggregation");
    int hidden=0, one=0, three=0;
    for (const auto& mode : dense.modes) {
        if (std::abs(mode.pole.real()+2)<1e-10) {
            near(std::abs(mode.pole.imag()),1.0,1e-12,"Complex pole imaginary part");
            check(mode.controllability_rank==3 && mode.observability_rank==3 &&
                      mode.stability==PBHStability::strictly_stable,"Stable complex hidden mode rank");
            ++hidden;
        } else if (std::abs(mode.pole.real()-1)<1e-10) {
            check(mode.controllability_rank==4 && mode.observability_rank==4,"Reachable observed unstable mode");
            ++one;
        } else if (std::abs(mode.pole.real()-3)<1e-10) {
            check(mode.controllability_rank==3 && mode.observability_rank==4,"Unreachable observed unstable mode");
            ++three;
        }
    }
    check(hidden==2 && one==1 && three==1,"Independent all-mode pole accounting");
}

void dense_defective_crosscheck() {
    // Exact dyadic change of basis of a Jordan chain. B acts only on its
    // first basis vector; C senses only its last. The reachable and
    // observable subspaces have dimension one; all three hidden poles
    // are at +2. Schur's numerically split defective eigenvalues alone can
    // falsely give PBH rank four. Independent staircase must prevent success.
    Matrix j = 2.0*Matrix::Identity(4,4), b=Matrix::Zero(4,1), c=Matrix::Zero(1,4), u(4,4);
    j(0,1)=j(1,2)=j(2,3)=1.0; b(0,0)=1.0; c(0,3)=1.0;
    u<<1,1,1,1,1,-1,1,-1,1,1,-1,-1,1,-1,-1,1; u*=0.5;
    const auto model=plant(u*j*u.transpose(),u*b,c*u.transpose());
    for (bool sampled : {false,true}) {
        const auto result=sampled ? analyze_pbh(discrete(model)) : analyze_pbh(model);
        check(result.reachable_subspace_dimension==1 && result.observable_subspace_dimension==1 &&
                  !result.controllable && !result.observable, "Dense defective chain independent subspace ranks");
        check(result.subspace_stabilizability==PBHConclusion::violated &&
                  result.subspace_detectability==PBHConclusion::violated &&
                  result.stabilizability!=PBHConclusion::satisfied && result.detectability!=PBHConclusion::satisfied,
              "Dense unstable defective hidden modes cannot falsely pass PBH");
    }
    // Same exact Jordan chain with correct input/output ends is fully
    // reachable and observable, independently of the eigenvalue splitting.
    b.setZero(); c.setZero(); b(3,0)=1.0; c(0,0)=1.0;
    const auto full=analyze_pbh(plant(u*j*u.transpose(),u*b,c*u.transpose()));
    check(full.reachable_subspace_dimension==4 && full.observable_subspace_dimension==4 &&
              full.controllable && full.observable && full.stabilizability==PBHConclusion::satisfied &&
              full.detectability==PBHConclusion::satisfied, "Dense defective full chain must still pass");
}

void scaling_and_tolerance() {
    Matrix a(2,2), b(2,1), c(1,2);
    a<<1,-2,2,1; b<<1,0; c<<0,1;
    const auto base=analyze_pbh(plant(a,b,c));
    check(base.controllable && base.observable, "Independent controllability of complex oscillator");
    for (int exp : {-900,900}) {
        const double time=std::scalbn(1.0,exp);
        const auto scaled=analyze_pbh(plant(time*a,std::scalbn(1.0,-exp)*b,std::scalbn(1.0,exp)*c));
        check(scaled.controllable && scaled.observable && scaled.stabilizability==PBHConclusion::satisfied &&
                  scaled.detectability==PBHConclusion::satisfied,"Extreme changes of time/input/output units");
        for (const auto& mode : scaled.modes) {
            near(mode.pole.real()/time,1.0,1e-13,"Scaled pole real part");
            near(std::abs(mode.pole.imag()/time),2.0,1e-13,"Scaled pole imaginary part");
        }
    }
    // Distinct diagonal modes with nonzero B,C are all reachable/observable.
    // At 2^900, an explicit A^2B matrix would overflow; modal/staircase
    // analysis avoids the long products completely.
    Matrix large_a=Matrix::Zero(4,4);
    large_a.diagonal()<<1.0,2.0,3.0,4.0;
    large_a*=0x1p900;
    const auto power_free=analyze_pbh(plant(large_a,Matrix::Ones(4,1),Matrix::Ones(1,4)));
    check(power_free.controllable && power_free.observable && power_free.reachable_subspace_dimension==4 &&
              power_free.observable_subspace_dimension==4, "Power-free four-state rank at large dynamics scale");
    a.setIdentity();
    Matrix weak=Matrix::Zero(2,2);
    weak.diagonal()<<1.0,0x1p-40;
    const auto precise=analyze_pbh(plant(a,weak,weak));
    const auto coarse=analyze_pbh(plant(a,weak,weak),1e-10);
    check(precise.controllable && precise.observable && !coarse.controllable && !coarse.observable &&
              coarse.stabilizability==PBHConclusion::violated && coarse.detectability==PBHConclusion::violated,
          "Explicit tolerance changes numerical rank not the definition of stability");
    near(precise.modes[0].controllability_smallest_ratio,0x1p-40,1e-24,"Pure repeated-pole PBH ratio");
}

void separated_diagonal_rank_range() {
    // All PBH rows are orthogonal. Their normalized singular magnitudes
    // for the repeated pole are exactly 2 and denorm_min. At zero tolerance
    // both are nonzero even though the smallest/largest diagnostic is below
    // the representable binary64 range.
    const double d=std::numeric_limits<double>::denorm_min();
    Matrix a=Matrix::Identity(2,2),b=Matrix::Zero(2,17),c;
    b.row(0).head(16).setOnes();
    b(1,16)=2.*d;
    c=b.transpose();
    const auto full=analyze_pbh(plant(a,b,c),0.);
    check(full.controllable && full.observable && full.reachable_subspace_dimension==2 &&
          full.observable_subspace_dimension==2 && full.modes[0].controllability_rank==2 &&
          full.modes[1].observability_rank==2 &&
          full.stabilizability==PBHConclusion::satisfied && full.detectability==PBHConclusion::satisfied &&
          full.modes[0].controllability_smallest_ratio==0.0,
          "Zero relative tolerance must not discard a direction because its diagnostic ratio rounds to zero");
    const auto truncated=analyze_pbh(plant(a,b,c),d);
    check(!truncated.controllable && !truncated.observable &&
          truncated.modes[0].controllability_rank==1 && truncated.observable_subspace_dimension==1 &&
          truncated.stabilizability==PBHConclusion::violated &&
          truncated.detectability==PBHConclusion::violated,
          "Positive represented threshold still discards a ratio smaller than denorm_min");

    // Repeated eigenvalues and strict threshold ties retain the stated
    // cutoff; the represented product can be resolved before division rounds.
    Matrix port=Matrix::Zero(2,2);
    port.diagonal()<<1.5,.75;
    check(!analyze_pbh(plant(a,port,port),.5).controllable,
          "Separated PBH excludes an exact relative threshold tie");
    port(1,1)=std::nextafter(.15,1.);
    check(std::fma(-1.5,.1,port(1,1))>0. &&
          analyze_pbh(plant(a,port,port),.1).controllable,
          "Separated PBH resolves a rounded threshold tie without weakening tolerance");
    port(1,1)=.15;
    check(std::fma(-1.5,.1,port(1,1))<0. &&
          !analyze_pbh(plant(a,port,port),.1).controllable,
          "Separated PBH rejects the representable value just below the exact threshold");

    const double high=std::numeric_limits<double>::max();
    a=Matrix::Zero(3,3);
    a.diagonal()<<high,d,-high;
    b=Matrix::Zero(3,4);b(0,0)=high;b(1,1)=d;b(2,2)=high;b(2,3)=high;
    c=b.transpose();
    // The true opposite-sign distance 2*DBL_MAX overflows before scaling.
    // Separate input/output units also span more than ordinary binary64.
    const auto exact=analyze_pbh(plant(a,b,c),0.);
    check(exact.controllable && exact.observable && exact.modes.size()==3 &&
          exact.modes[0].pole.real()==high && exact.modes[1].pole.real()==d &&
          exact.modes[2].pole.real()==-high && exact.reachable_subspace_dimension==3,
          "Separated PBH handles opposite extreme pole differences and row norms");
    const auto weak=analyze_pbh(plant(a,b,c));
    check(!weak.controllable && !weak.observable &&
          weak.modes[1].controllability_rank==2 && weak.reachable_subspace_dimension==2 &&
          weak.modes[1].stability==PBHStability::not_strictly_stable &&
          weak.subspace_stabilizability==PBHConclusion::violated &&
          weak.stabilizability==PBHConclusion::violated,
          "Tiny positive hidden continuous pole is not treated as zero or stable");
    const auto sampled=analyze_pbh(discrete(plant(a,b,c)));
    check(!sampled.controllable && !sampled.observable &&
          sampled.modes[1].stability==PBHStability::strictly_stable &&
          sampled.stabilizability==PBHConclusion::satisfied &&
          sampled.detectability==PBHConclusion::satisfied,
          "Tiny hidden sampled pole lies inside the strict unit disk");

    // Independent ordinary row-norm reference, with different input and
    // output support and several ports sharing one state (not vice versa).
    a=Matrix::Zero(3,3);a.diagonal()<<-3.,1.,1.;
    b=Matrix::Zero(3,4);b(0,0)=3.;b(0,1)=4.;b(1,2)=2.;
    c=Matrix::Zero(4,3);c(0,0)=2.;c(1,2)=3.;c(2,2)=4.;
    const auto ordinary=analyze_pbh(plant(a,b,c),0.0);
    const double input_norm[]={5./8.,2./8.,0.};
    const double output_norm[]={2./8.,0.,5./8.};
    for(Eigen::Index j=0;j<a.rows();++j) {
        double largest_cr=0.,largest_ob=0.,smallest_cr=2.,smallest_ob=2.;
        int rank_cr=0,rank_ob=0;
        for(Eigen::Index i=0;i<a.rows();++i) {
            const double shift=(a(j,j)-a(i,i))/4.;
            const double singular_cr=std::hypot(shift,input_norm[i]);
            const double singular_ob=std::hypot(shift,output_norm[i]);
            largest_cr=std::max(largest_cr,singular_cr);largest_ob=std::max(largest_ob,singular_ob);
            smallest_cr=std::min(smallest_cr,singular_cr);smallest_ob=std::min(smallest_ob,singular_ob);
            rank_cr+=singular_cr>0.;rank_ob+=singular_ob>0.;
        }
        check(ordinary.modes[static_cast<std::size_t>(j)].controllability_rank==rank_cr &&
              ordinary.modes[static_cast<std::size_t>(j)].observability_rank==rank_ob,
              "Separated PBH agrees with independent orthogonal-row rank");
        near(ordinary.modes[static_cast<std::size_t>(j)].controllability_smallest_ratio,
             smallest_cr/largest_cr,2e-15,"Separated PBH input row-norm ratio");
        near(ordinary.modes[static_cast<std::size_t>(j)].observability_smallest_ratio,
             smallest_ob/largest_ob,2e-15,"Separated PBH output row-norm ratio");
    }
    check(ordinary.reachable_subspace_dimension==2 && ordinary.observable_subspace_dimension==2 &&
          ordinary.stabilizability==PBHConclusion::violated &&
          ordinary.detectability==PBHConclusion::violated,
          "Independent coordinate complement identifies hidden repeated unstable modes");
}

void validation_and_extremes() {
    const double d=std::numeric_limits<double>::denorm_min(), high=std::numeric_limits<double>::max();
    const auto scalar=[&](double p, double g) {
        return plant(Matrix::Constant(1,1,p),Matrix::Constant(1,1,g),Matrix::Constant(1,1,g));
    };
    for (double p : {d,high,-d,-high}) {
        const auto r=analyze_pbh(scalar(p,d));
        check(r.modes[0].pole.real()==p && r.controllable && r.observable,
              "Extreme representable scalar pole/input scales");
    }
    const auto tiny=analyze_pbh(discrete(scalar(d,0)));
    check(tiny.modes[0].stability==PBHStability::strictly_stable && tiny.stabilizability==PBHConclusion::satisfied,
          "Subnormal discrete eigenvalue is stable, no normalized-unit overflow in classification");
    auto near=analyze_pbh(discrete(scalar(std::nextafter(1.0,0.0),0)));
    check(near.modes[0].stability==PBHStability::strictly_stable,
          "Exact triangular near-unit stable pole is not rejected via dense boundary screen");
    for (double tol : {1.0,std::numeric_limits<double>::infinity(),std::numeric_limits<double>::quiet_NaN()}) {
        bool invalid=false;
        try {(void)analyze_pbh(scalar(1,1),tol);} catch(const std::invalid_argument&) {invalid=true;}
        check(invalid,"Invalid numerical rank tolerance");
    }
    Matrix wide=Matrix::Zero(2,2);
    wide.diagonal()<<high,d;
    const auto wide_diagonal=analyze_pbh(plant(wide,Matrix::Identity(2,2),Matrix::Identity(2,2)));
    check(wide_diagonal.controllable && wide_diagonal.observable &&
          wide_diagonal.modes[0].pole.real()==high && wide_diagonal.modes[1].pole.real()==d,
          "Separated diagonal PBH resolves a represented spectrum across an unrepresentable scale span");
    // Shared input support or a non-diagonal A still has no analytic
    // orthogonal row norm certificate. Retain the general reversible-scaling
    // failure rather than silently dropping the small represented entry.
    bool range=false;
    try {(void)analyze_pbh(plant(wide,Matrix::Ones(2,1),Matrix::Identity(2,2)));}
    catch(const std::overflow_error&) {range=true;}
    check(range,"Refuse shared-port reversible-scaling failure");
    wide(0,1)=d;
    range=false;
    try {(void)analyze_pbh(plant(wide,Matrix::Identity(2,2),Matrix::Identity(2,2)));}
    catch(const std::overflow_error&) {range=true;}
    check(range,"Refuse non-diagonal reversible-scaling failure");
    auto malformed=discrete(scalar(1,1)); malformed.sample_time=0;
    bool invalid=false;
    try {(void)analyze_pbh(malformed);} catch(const std::invalid_argument&) {invalid=true;}
    check(invalid,"Discrete model sample time validation");
}
} // namespace
int main() {
    stable_hidden_modes();
    marginal_and_uncertain_modes();
    exact_two_state_spectral_contradiction();
    repeated_and_dense_modes();
    dense_defective_crosscheck();
    scaling_and_tolerance();
    separated_diagonal_rank_range();
    validation_and_extremes();
}
