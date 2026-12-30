#include <control_library/analysis.hpp>
#include <control_library/model_reduction.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

#define CHECK(x)                                                                                   \
    do {                                                                                           \
        if (!(x))                                                                                  \
            throw std::runtime_error("check failed: " #x);                                         \
    } while (false)

namespace {
using namespace control_library;

template <class Exception, class F> void expect_exception(F f) {
    try {
        f();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("expected model reduction exception");
}

void cancelling_hankel_cross_products() {
    // At A=0 the only nonzero Markov block is C*B, and the factors
    // are their represented initial columns plus zero padding. No
    // ill-conditioned QR/power computation is involved in this oracle.
    const double h=0x1p30,H=0x1p600,d=std::numeric_limits<double>::denorm_min();
    DiscreteStateSpace m{Matrix::Zero(2,2),(Matrix(2,1)<<h+1.,h).finished(),
        (Matrix(1,2)<<h-1.,-h).finished(),Matrix::Zero(1,1),.1};
    const auto roots=discrete_gramian_factors(m);
    CHECK(roots.reachability.col(0)==m.B.col(0));
    CHECK(roots.observability.col(0)==m.C.transpose().col(0));
    CHECK(discrete_hankel_singular_values(m)==(Vector(2)<<1.,0.).finished());
    // The rank tolerance still accounts for badly cancelling state
    // coordinates; a recovered diagnostic must not loosen order selection.
    expect_exception<std::invalid_argument>([&]{(void)balanced_truncation(m,1);});

    m.A=Matrix::Zero(3,3);
    m.B=(Matrix(3,1)<<H,1.,H).finished();
    m.C=(Matrix(1,3)<<H,1.,-H).finished();
    CHECK(discrete_hankel_singular_values(m)==(Vector(3)<<1.,0.,0.).finished());
    // A genuinely unrepresentable cross product is still rejected.
    m.C(0,2)=H;
    expect_exception<std::runtime_error>([&]{(void)discrete_hankel_singular_values(m);});

    m.A=Matrix::Zero(2,2);m.B=Matrix::Constant(2,1,d);m.C=Matrix::Constant(1,2,.5);
    CHECK(discrete_hankel_singular_values(m)==(Vector(2)<<d,0.).finished());
    expect_exception<std::invalid_argument>([&]{(void)balanced_truncation(m,1);});

    // Two independent input/output channels: C*B=diag(-1,6). The
    // first pair cancels, the second is ordinary, and no extra HSV
    // may appear in the padded directions.
    m.A=Matrix::Zero(4,4);m.B=Matrix::Zero(4,2);m.C=Matrix::Zero(2,4);m.D=Matrix::Zero(2,2);
    m.B(0,0)=h+1.;m.B(1,0)=h;m.C(0,0)=h-1.;m.C(0,1)=-h;
    m.B(2,1)=2.;m.C(1,2)=3.;
    CHECK(discrete_hankel_singular_values(m)==(Vector(4)<<6.,1.,0.,0.).finished());
    expect_exception<std::invalid_argument>([&]{(void)balanced_truncation(m,1);});

    // Ordinary resolved, separated diagonal spectra still admit a
    // reduced model and maintain the classical discarded-HSV bound.
    m.A=Matrix::Zero(3,3);m.B=Matrix::Identity(3,3);m.C=Matrix::Zero(3,3);
    m.C.diagonal()<<4.,2.,.5;m.D=Matrix::Zero(3,3);
    const auto ordinary=balanced_truncation(m,2);
    CHECK(ordinary.numerical_rank==3);
    CHECK(ordinary.hankel_singular_values==(Vector(3)<<4.,2.,.5).finished());
    CHECK(ordinary.error_bound==1.);
    CHECK((ordinary.model.C*ordinary.model.B-(Matrix(3,3)<<4.,0.,0.,0.,2.,0.,0.,0.,0.).finished()).norm()<1e-14);

    // Nontrivial monomial roots give a cross permutation with one physical
    // product per entry. Include sign and subnormal rounding at a half tie.
    m.B.setZero();m.C.setZero();
    m.B(0,1)=2.;m.B(1,2)=-3.;m.B(2,0)=4.;
    m.C(1,0)=-.5;m.C(2,1)=1.;m.C(0,2)=.5;
    CHECK(discrete_hankel_singular_values(m)==(Vector(3)<<3.,2.,1.).finished());
    CHECK(balanced_truncation(m,3).numerical_rank==3);
    m.B.setZero();m.C.setZero();
    m.B(0,1)=d;m.C(2,0)=-.5;
    m.B(1,2)=2.*d;m.C(0,1)=.5;
    CHECK(discrete_hankel_singular_values(m)==(Vector(3)<<d,0.,0.).finished());
}

void analytic_mimo() {
    // Independent diagonal-channel oracle in nonorthogonal state coordinates.
    // Extra ports exercise the initial compression of wide B and tall C.
    Matrix t(3, 3), ti(3, 3);
    t << 1, 1, 0, 0, 1, 1, 0, 0, 1;
    ti << 1, -1, 1, 0, 1, -1, 0, 0, 1;
    const Vector poles = (Vector(3) << 0.5, -0.25, 0.75).finished();
    Matrix b = Matrix::Zero(3, 4), c = Matrix::Zero(4, 3);
    b.diagonal() << 1.0, 0.5, 0.25;
    c.diagonal() << 3.0, 2.0, 0.25;
    const DiscreteStateSpace m{t * poles.asDiagonal() * ti, t * b, c * ti,
                               Matrix::Constant(4, 4, 0.125), 0.02};
    const Vector geom = (1.0 - poles.array().square()).inverse();
    const Matrix p = t * (b.diagonal().array().square() * geom.array()).matrix().asDiagonal() *
                     t.transpose();
    const Matrix q = ti.transpose() *
                     (c.diagonal().array().square() * geom.array()).matrix().asDiagonal() * ti;
    const auto f = discrete_gramian_factors(m);
    CHECK((f.reachability * f.reachability.transpose() - p).norm() < 1e-12);
    CHECK((f.observability * f.observability.transpose() - q).norm() < 1e-12);
    const Vector exact = (Vector(3) << 4.0, 16.0 / 15.0, 1.0 / 7.0).finished();
    CHECK((discrete_hankel_singular_values(m) - exact).norm() < 1e-12);

    const auto r = balanced_truncation(m, 2);
    validate(r.model);
    CHECK(r.model.D == m.D && r.model.sample_time == m.sample_time);
    CHECK(r.numerical_rank == 3 && (r.hankel_singular_values - exact).norm() < 1e-12);
    CHECK(std::abs(r.error_bound - 2.0 / 7.0) < 1e-12);
    CHECK((r.project * r.lift - Matrix::Identity(2, 2)).norm() < 1e-12);
    const Matrix retained = exact.head(2).asDiagonal();
    CHECK((r.project * p * r.project.transpose() - retained).norm() < 1e-11);
    CHECK((r.lift.transpose() * q * r.lift - retained).norm() < 1e-11);
    const auto full = balanced_truncation(m, 3);
    CHECK(full.error_bound == 0.0);
    for (int j = 0; j <= 32; ++j) {
        const double w = (j / 32.0) * std::acos(-1.0) / m.sample_time;
        const Complex z = std::exp(Complex(0.0, w * m.sample_time));
        ComplexMatrix exact_error = ComplexMatrix::Zero(4, 4);
        exact_error(2, 2) = 0.0625 / (z - 0.75);
        const ComplexMatrix original = frequency_response(m, w);
        CHECK((original - frequency_response(r.model, w) - exact_error).norm() < 1e-11);
        CHECK((original - frequency_response(full.model, w)).norm() < 1e-11);
    }
}

void finite_impulse() {
    // Strictly proper response z^-1 + z^-2: Hankel [[1,1],[1,0]].
    // Dominant singular value phi; the reduced pole and residue follow by
    // projecting onto the dominant eigenvector of H^T H in reachable coordinates.
    DiscreteStateSpace m{Matrix::Zero(2, 2), Matrix::Zero(2, 1), Matrix::Ones(1, 2),
                         Matrix::Zero(1, 1), 0.25};
    m.A(0, 1) = 1.0;
    m.B(1, 0) = 1.0;
    const auto r = balanced_truncation(m, 1);
    const double phi = (1.0 + std::sqrt(5.0)) / 2.0;
    CHECK(std::abs(r.hankel_singular_values(0) - phi) < 1e-13);
    CHECK(std::abs(r.error_bound - 2.0 / phi) < 1e-13);
    CHECK(std::abs(r.model.A(0, 0) - 1.0 / std::sqrt(5.0)) < 1e-13);
    CHECK(std::abs(r.model.C(0, 0) * r.model.B(0, 0) - (1.0 + phi) / std::sqrt(5.0)) < 1e-13);
    m.B *= 1e160;
    m.C *= 1e-160;
    const auto scaled = balanced_truncation(m, 1);
    CHECK((scaled.hankel_singular_values - r.hankel_singular_values).norm() < 1e-13);
    CHECK((scaled.model.A - r.model.A).norm() < 1e-13);
}

void singular_directions() {
    DiscreteStateSpace m{Matrix::Zero(3, 3), Matrix::Ones(3, 1), Matrix::Ones(1, 3),
                         Matrix::Zero(1, 1), 0.1};
    m.A.diagonal() << 0.25, 0.5, 0.75;
    m.B(1, 0) = m.C(0, 2) = 0.0;
    const auto r = balanced_truncation(m, 1);
    CHECK(r.numerical_rank == 1 && r.error_bound < 1e-12);
    CHECK(std::abs(r.model.A(0, 0) - 0.25) < 1e-12);
    CHECK((frequency_response(m, 0.5) - frequency_response(r.model, 0.5)).norm() < 1e-12);
    expect_exception<std::invalid_argument>([&] { balanced_truncation(m, 2); });
    m.B = Matrix(3, 0);
    m.D = Matrix(1, 0);
    CHECK(discrete_hankel_singular_values(m).isZero());
    expect_exception<std::invalid_argument>([&] { balanced_truncation(m, 1); });
    m.C = Matrix(0, 3);
    m.D = Matrix(0, 0);
    CHECK(discrete_hankel_singular_values(m).isZero());
    for (double pole : {1.0, -1.0, 1.01}) {
        m.A(1, 1) = pole;
        expect_exception<std::runtime_error>([&] { discrete_hankel_singular_values(m); });
    }
}

void unequal_root_widths_at_finite_decay() {
    constexpr Eigen::Index n = 5;
    DiscreteStateSpace model{Matrix::Zero(n, n), Matrix(n, 1), Matrix(2, n),
                             Matrix::Zero(2, 1), 0.1};
    model.A(0, 1) = 1.0;
    model.A(1, 2) = -2.0;
    model.B << 0.75, -0.5, 1.25, 0.25, -0.375;
    model.C << 0.5, 0.25, 0.75, -1.0, 0.375,
               0.25, -0.5, 1.25, 0.5, -0.125;

    // A^3 vanishes. At the second doubling the reachability factor still
    // fits in four columns, while the eight observability columns need QR.
    Matrix power = Matrix::Identity(n, n);
    Matrix reach = Matrix::Zero(n, n), observe = reach;
    for (int k = 0; k < 3; ++k) {
        const Matrix reachable = power * model.B;
        const Matrix observable = model.C * power;
        reach += reachable * reachable.transpose();
        observe += observable.transpose() * observable;
        power = (power * model.A).eval();
    }

    const auto factors = discrete_gramian_factors(model);
    CHECK(factors.reachability.rows() == n && factors.reachability.cols() == n);
    CHECK(factors.observability.rows() == n && factors.observability.cols() == n);
    CHECK((factors.reachability * factors.reachability.transpose() - reach).norm() < 1e-12);
    CHECK((factors.observability * factors.observability.transpose() - observe).norm() < 1e-12);

    model.C.resize(0, n);
    model.D.resize(0, 1);
    const auto no_sensors = discrete_gramian_factors(model);
    CHECK(no_sensors.observability.rows() == n && no_sensors.observability.cols() == n);
    CHECK(no_sensors.observability.isZero(0.0));
    CHECK((no_sensors.reachability * no_sensors.reachability.transpose() - reach).norm() < 1e-12);
}

void scaled_pure_delays() {
    // All these state scalings have G(z)=z^-n. The nonzero Hankel block
    // is an anti-identity matrix, hence all n singular values are exactly one.
    for (const int n : {2, 3, 5}) {
        DiscreteStateSpace m{Matrix::Zero(n, n), Matrix::Zero(n, 1),
                             Matrix::Zero(1, n), Matrix::Zero(1, 1), 0.1};
        const double link = std::ldexp(1.0, -52);
        m.A.diagonal(1).setConstant(link);
        m.B(n - 1, 0) = m.C(0, 0) = std::ldexp(1.0, 26 * (n - 1));
        const auto hsv = discrete_hankel_singular_values(m);
        CHECK((hsv.array() - 1.0).abs().maxCoeff() < 1e-12);
    }
}

void dense_square_initial_roots() {
    // Square input and output roots bypass initial QR. For A = I/2,
    // both exact Gramians are 4/3 times the initial outer products.
    Matrix B(3, 3), C(3, 3);
    B << 1.0, -0.5, 0.25, 0.75, 0.5, -0.125, -0.25, 0.375, 0.125;
    C << 0.375, 0.25, -0.125, -0.5, 1.0, 0.25, 0.125, -0.75, 0.5;
    const DiscreteStateSpace model{0.5 * Matrix::Identity(3, 3), B, C, Matrix::Zero(3, 3), 0.125};
    const auto factors = discrete_gramian_factors(model);
    const Matrix reach = (4.0 / 3.0) * (B * B.transpose());
    const Matrix observe = (4.0 / 3.0) * (C.transpose() * C);
    CHECK((factors.reachability * factors.reachability.transpose() - reach).norm() < 1e-12);
    CHECK((factors.observability * factors.observability.transpose() - observe).norm() < 1e-12);
}

void reciprocal_state_units() {
    // Transfer is diagonal with one inactive extra port, in physical state
    // coordinates S=diag(2^600,2^-600). Both B and C have representable
    // coefficients, but one common QR scale loses the smaller column.
    DiscreteStateSpace m{Matrix::Zero(2,2), Matrix::Zero(2,3), Matrix::Zero(3,2),
                         Matrix::Zero(3,3), 0.1};
    m.B(0,0)=0x1p600; m.B(1,1)=0x1p-600;
    m.C(0,0)=0x1p-600; m.C(1,1)=0x1p600;
    for (bool dynamic : {false,true}) {
        if (dynamic)
            m.A.diagonal() << 0.5, 0.25;
        const Vector expected = dynamic ? (Vector(2)<<4.0/3.0,16.0/15.0).finished()
                                        : Vector::Ones(2).eval();
        const auto f=discrete_gramian_factors(m);
        Matrix reach=f.reachability, observe=f.observability;
        reach.row(0)*=0x1p-600; reach.row(1)*=0x1p600;
        observe.row(0)*=0x1p600; observe.row(1)*=0x1p-600;
        const Matrix g=expected.asDiagonal();
        CHECK((reach*reach.transpose()-g).norm()<1e-12);
        CHECK((observe*observe.transpose()-g).norm()<1e-12);
        CHECK((discrete_hankel_singular_values(m)-expected).norm()<1e-12);
        const auto full=balanced_truncation(m,2);
        CHECK(full.numerical_rank==2 && full.error_bound==0.0);
        CHECK((full.project*full.lift-Matrix::Identity(2,2)).norm()<1e-12);
        // Independent first two Markov parameters; no frequency solver or
        // overflow-prone square Gramians in the original coordinates.
        Matrix cb=Matrix::Zero(3,3), cab=cb;
        cb(0,0)=cb(1,1)=1.0; cab(0,0)=m.A(0,0); cab(1,1)=m.A(1,1);
        CHECK((full.model.C*full.model.B-cb).norm()<1e-12);
        CHECK((full.model.C*full.model.A*full.model.B-cab).norm()<1e-12);
        if (dynamic) {
            const auto one=balanced_truncation(m,1);
            CHECK(std::abs(one.model.A(0,0)-0.5)<1e-12);
            CHECK(std::abs(one.error_bound-32.0/15.0)<1e-12);
            cb(1,1)=0.0;
            CHECK((one.model.C*one.model.B-cb).norm()<1e-12);
        }
    }
    // Absolute scaling of one scalar channel reaches subnormal B. Its
    // physically observable gain is ordinary: BC=1/8, Hankel HSV=1/6.
    DiscreteStateSpace sub{Matrix::Constant(1,1,0.5), Matrix::Zero(1,2), Matrix::Zero(2,1), Matrix::Zero(2,2),0.1};
    sub.B(0,0)=0x1p-1025; sub.C(0,0)=0x1p1022;
    CHECK(std::abs(discrete_hankel_singular_values(sub)(0)-1.0/6.0)<1e-14);
    const auto single=balanced_truncation(sub,1);
    CHECK(std::abs(single.model.A(0,0)-0.5)<1e-14);
    CHECK(std::abs(single.model.C(0,0)*single.model.B(0,0)-0.125)<1e-14);
}

void tiny_rotation_preserves_cross_term() {
    // The rotation needed to compress the first state column has sine
    // ~2^-1200, too small to represent. Multiplication by the second
    // state column's 2^600 must nevertheless yield a representable 2^-600
    // cross-root coefficient. Its product with the first root is exactly 1.
    DiscreteStateSpace m{Matrix::Zero(2,2),Matrix::Zero(2,3),Matrix::Zero(2,2),Matrix::Zero(2,3),0.1};
    m.B(0,0)=0x1p600; m.B(0,1)=0x1p-600; m.B(1,1)=0x1p600;
    m.C.diagonal().setConstant(0x1p-600);
    const auto f=discrete_gramian_factors(m);
    CHECK(std::abs(f.reachability(0,0))==0x1p600);
    CHECK(std::abs(f.reachability(1,0))==0x1p-600);
    CHECK(f.reachability(0,0)*f.reachability(1,0)==1.0);
    CHECK((discrete_hankel_singular_values(m)-Vector::Ones(2)).norm()<1e-12);
}

void subnormal_radius_rotation_is_orthogonal() {
    // Two equal minimum-subnormal values have an unrepresentably precise
    // norm, but the orthogonal rotation still has c=s=1/sqrt(2). The unrelated
    // third state forces the exponent-aware Givens fallback. State two must
    // preserve its perfectly ordinary unit covariance under that rotation.
    DiscreteStateSpace m{Matrix::Zero(3,3),Matrix::Zero(3,4),Matrix(0,3),Matrix(0,4),0.1};
    const double d=std::numeric_limits<double>::denorm_min();
    m.B(0,0)=d; m.B(0,1)=d; m.B(1,1)=1.0;
    m.B(2,2)=0x1p600; m.B(2,3)=0x1p-600;
    const auto f=discrete_gramian_factors(m);
    CHECK(std::abs(std::abs(f.reachability(1,0))-std::sqrt(0.5))<1e-14);
    CHECK(std::abs(std::abs(f.reachability(1,1))-std::sqrt(0.5))<1e-14);
    CHECK(std::abs(f.reachability.row(1).squaredNorm()-1.0)<1e-14);
}

void cancellation_still_requires_rank_resolution() {
    // Small Hankel singular value from cancellation is not a scaling artifact.
    // The rank threshold must still reflect large opposing products rather
    // than only the magnitude of the final small cross product.
    DiscreteStateSpace m{Matrix::Zero(2,2),Matrix::Ones(2,1),Matrix(1,2),Matrix::Zero(1,1),0.1};
    m.C<<1.0,-1.0+0x1p-50;
    CHECK(std::abs(discrete_hankel_singular_values(m)(0)-0x1p-50)<1e-18);
    expect_exception<std::invalid_argument>([&]{balanced_truncation(m,1);});
}

void extended_transition_powers() {
    // A scaled three-state pure delay: A^2 has its only nonzero entry
    // at 2^+-1200, outside binary64, but A^2 B and C A^2 are both finite.
    // Its exact transfer is z^-3, hence all three Hankel singular values one.
    for (int exponent : {-600,600}) {
        DiscreteStateSpace m{Matrix::Zero(3,3),Matrix::Zero(3,1),Matrix::Zero(1,3),Matrix::Zero(1,1),0.1};
        m.A.diagonal(1).setConstant(std::scalbn(1.0,exponent));
        m.B(2,0)=m.C(0,0)=std::scalbn(1.0,-exponent);
        const auto h=discrete_hankel_singular_values(m);
        CHECK((h-Vector::Ones(3)).norm()<1e-12);
        const auto r=balanced_truncation(m,3);
        CHECK(r.numerical_rank==3 && r.error_bound==0.0);
        const Matrix first=r.model.C*r.model.B;
        const Matrix second=r.model.C*r.model.A*r.model.B;
        const Matrix third=r.model.C*r.model.A*r.model.A*r.model.B;
        CHECK(std::abs(first(0,0))<1e-12 && std::abs(second(0,0))<1e-12);
        CHECK(std::abs(third(0,0)-1.0)<1e-12);
    }
    // Mixed extreme scales in one power must not share a global scale.
    // A is a similarity transform of [[0,.5],[.5,0]], B=S, C=S^-1;
    // each Hankel singular value is 1/(1-.5^2)=4/3.
    DiscreteStateSpace m{Matrix::Zero(2,2),Matrix::Identity(2,2),Matrix::Identity(2,2),Matrix::Zero(2,2),0.1};
    m.A(0,1)=0x1p600; m.A(1,0)=0x1p-602;
    m.B(0,0)=0x1p601; m.C(0,0)=0x1p-601;
    CHECK((discrete_hankel_singular_values(m)-Vector::Constant(2,4.0/3.0)).norm()<1e-12);
    const auto both=balanced_truncation(m,2);
    Matrix markov=Matrix::Zero(2,2); markov(0,1)=markov(1,0)=0.5;
    CHECK((both.model.C*both.model.B-Matrix::Identity(2,2)).norm()<1e-12);
    CHECK((both.model.C*both.model.A*both.model.B-markov).norm()<1e-12);

    // A^2 is exactly zero only after cancellation of products 2^1200.
    // The autonomous nilpotent model is stable, despite huge entries; zero
    // excitation must not bypass the power stability check for other cases.
    m.A<<0x1p600,0x1p600,-0x1p600,-0x1p600;
    m.B.setZero(); m.C.setZero();
    CHECK(discrete_hankel_singular_values(m).isZero(0.0));
    m.A(1,1)=std::nextafter(-0x1p600,0.0); // unstable represented perturbation
    expect_exception<std::runtime_error>([&]{discrete_hankel_singular_values(m);});

    // All products fit in binary64, but the ordinary square can round the
    // two diagonal products identically before cancellation and become zero.
    // The exact represented A^2 is 2^(800-104) I, hence this system is unstable.
    // A computed zero power must not be used as evidence of decay.
    const double scale=0x1p400, a=1.0+0x1p-52, c=-(1.0+0x1p-51);
    m.A << scale*a,scale,scale*c,-scale*a;
    expect_exception<std::runtime_error>([&]{discrete_hankel_singular_values(m);});
}

void exact_dense_two_state_schur_screen() {
    const Matrix identity=Matrix::Identity(2,2),zero=Matrix::Zero(2,2);
    DiscreteStateSpace m{zero,zero,zero,zero,1.0};
    const double s=0x1p-23,u=0x1p-50;
    Matrix unstable(2,2),marginal(2,2);
    // det(I-A) = s^2-40*u+12*u^2 = -24*u+12*u^2 < 0.
    // Ordinary repeated squaring nevertheless decayed in the old method.
    unstable<<6.-s,5.-6.*u,-5.+2.*u,-4.-s;
    // det(I-A) exactly zero: true unit-circle mode, not strict decay.
    marginal<<9.-s,8.-0x1p-49,-8.,-7.-s;
    for(int exponent:{-900,0,900})for(double sign:{-1.,1.})for(const Matrix* a:{&unstable,&marginal}){
        m.A=sign*(*a);m.A(0,1)=std::ldexp(m.A(0,1),exponent);m.A(1,0)=std::ldexp(m.A(1,0),-exponent);
        for(const Matrix* bc:{&zero,&identity}){
            m.B=m.C=*bc;
            expect_exception<std::runtime_error>([&]{(void)discrete_gramian_factors(m);});
            // Every Gramian consumer must reject before deriving HSVs or a
            // projection from a finite but invalid sum.
            expect_exception<std::runtime_error>([&]{(void)discrete_hankel_singular_values(m);});
            expect_exception<std::runtime_error>([&]{(void)balanced_truncation(m,1);});
        }
    }
    // The other strict Jury sign cannot be hidden by complex unit-circle
    // poles: det=1 (boundary) or det>1 (unstable) with trace zero.
    for(double gain:{1.,std::nextafter(1.,2.)}){
        m.A<<0.,-1.,gain,0.;m.B=m.C=identity;
        expect_exception<std::runtime_error>([&]{(void)discrete_gramian_factors(m);});
    }
    // A genuinely stable near-defective counterpart accepted by the old
    // decay method remains admissible; no claim of small forward error in
    // this nonnormal case. The still closer exact-stable case can remain
    // numerically unresolved under the preexisting decay criterion.
    const double stable_s=0x1p-14;
    m.A<<6.-stable_s,5.,-5.,-4.-stable_s;m.B=m.C=identity;
    const auto accepted=discrete_gramian_factors(m);
    CHECK(accepted.reachability.allFinite()&&accepted.observability.allFinite());
    // Independent analytic Gramian for a strictly contractive oscillator.
    m.A<<0.,-.5,.5,0.;
    const auto result=discrete_gramian_factors(m);
    CHECK((result.reachability*result.reachability.transpose()-(4./3.)*identity).norm()<1e-13);
    CHECK((result.observability*result.observability.transpose()-(4./3.)*identity).norm()<1e-13);
}

void edge_cases() {
    const Matrix identity = Matrix::Identity(2, 2);
    DiscreteStateSpace m{0.5 * identity, identity, identity, Matrix::Zero(2, 2), 0.5};
    expect_exception<std::invalid_argument>([&] { balanced_truncation(m, 0); });
    expect_exception<std::invalid_argument>([&] { balanced_truncation(m, 3); });
    expect_exception<std::invalid_argument>([&] { balanced_truncation(m, 1); });
    CHECK(balanced_truncation(m, 2).numerical_rank == 2);
    m.A(0, 0) = 0.99999;
    const auto near = balanced_truncation(m, 1);
    CHECK(std::abs(near.hankel_singular_values(0) * (1.0 - 0.99999 * 0.99999) - 1.0) < 1e-10);
    m.sample_time = 0.0;
    expect_exception<std::invalid_argument>([&] { discrete_gramian_factors(m); });
    m.sample_time = 1.0;
    m.C(1, 1) = std::numeric_limits<double>::quiet_NaN();
    expect_exception<std::invalid_argument>([&] { discrete_gramian_factors(m); });
    m.B = m.C = 1e200 * identity;
    expect_exception<std::runtime_error>([&] { discrete_hankel_singular_values(m); });
}
} // namespace

int main() {
    cancelling_hankel_cross_products();
    analytic_mimo();
    finite_impulse();
    singular_directions();
    unequal_root_widths_at_finite_decay();
    dense_square_initial_roots();
    scaled_pure_delays();
    reciprocal_state_units();
    tiny_rotation_preserves_cross_term();
    subnormal_radius_rotation_is_orthogonal();
    cancellation_still_requires_rank_resolution();
    extended_transition_powers();
    exact_dense_two_state_schur_screen();
    edge_cases();
}
