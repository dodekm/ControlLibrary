#include <control_library/lyapunov.hpp>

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
    check(std::isfinite(actual) && std::abs(actual - expected) <= tolerance, message);
}

void matrix_near(const Matrix& actual, const Matrix& expected, double tolerance,
                 const char* message) {
    check(actual.rows() == expected.rows() && actual.cols() == expected.cols() &&
              actual.allFinite() && (actual - expected).stableNorm() <= tolerance, message);
}

void diagonal_and_scalar() {
    for (double q : {-3.0, 3.0}) {
        const auto result = solve_continuous_lyapunov(Matrix::Constant(1, 1, -2.0),
                                                      Matrix::Constant(1, 1, q));
        near(result.solution(0, 0), q / 4.0, 0.0, "Signed scalar Lyapunov forcing");
        near(result.spectral_abscissa, -2.0, 0.0, "Scalar spectral abscissa");
        near(result.relative_residual, 0.0, 0.0, "Exact scalar residual");
    }
    const Vector rates = (Vector(3) << 1.0, 4.0, 0.5).finished();
    const Matrix a = -rates.asDiagonal().toDenseMatrix();
    Matrix q(3, 3), expected(3, 3);
    q << 2.0, -3.0, 1.0, -3.0, 0.0, -0.2, 1.0, -0.2, -4.0;
    for (Eigen::Index i = 0; i < 3; ++i)
        for (Eigen::Index j = 0; j < 3; ++j)
            expected(i, j) = q(i, j) / (rates(i) + rates(j));
    const auto diagonal = solve_continuous_lyapunov(a, q);
    matrix_near(diagonal.solution, expected, 1e-14, "Independent diagonal rates and signed correlations");
    near(diagonal.spectral_abscissa, -0.5, 0.0, "Slowest diagonal pole");
    check(diagonal.relative_residual < 1e-14, "Componentwise diagonal residual");
}

void triangular_and_rotated() {
    // Independent back-substitution by scalar equations:
    // -2*x22-1=0, -3*x12+3*x22+0.5=0, -4*x11+6*x12+2=0.
    Matrix a(2, 2), q(2, 2), expected(2, 2);
    a << -2.0, 3.0, 0.0, -1.0;
    q << 2.0, 0.5, 0.5, -1.0;
    expected << 0.0, -1.0 / 3.0, -1.0 / 3.0, -0.5;
    for (int exponent : {-900, 0, 900}) {
        const double scale = std::ldexp(1.0, exponent);
        const auto result = solve_continuous_lyapunov(scale * a, scale * q);
        matrix_near(result.solution, expected, 2e-14, "Triangular Lyapunov under physical time scaling");
        near(result.spectral_abscissa / scale, -1.0, 1e-14, "Scaled triangular pole");
        check(result.relative_residual < 1e-13, "Verified triangular residual");
    }
    const auto lower = solve_continuous_lyapunov(a.reverse().eval(), q.reverse().eval());
    matrix_near(lower.solution, expected.reverse().eval(), 2e-14, "Reversed lower triangular system");

    Matrix u(2, 2);
    u << 0.6, -0.8, 0.8, 0.6;
    const Matrix ar = u * a * u.transpose(), qr = u * q * u.transpose();
    const auto rotated = solve_continuous_lyapunov(ar, qr);
    matrix_near(u.transpose() * rotated.solution * u, expected, 1e-13,
                "Rotated nonnormal dense Lyapunov solution");
    near(rotated.spectral_abscissa, -1.0, 2e-14, "Rotated spectral abscissa");
    check((ar * rotated.solution + rotated.solution * ar.transpose() + qr).stableNorm() < 1e-13,
          "Independent original-coordinate equation");

    // Complex poles -1 +/- 2i. Independently expand the original equation
    // for X=[[2,0.5],[0.5,-1]]: AX + XA^T = [[-6,5],[5,4]].
    a << -1.0, -2.0, 2.0, -1.0;
    q << 6.0, -5.0, -5.0, -4.0;
    expected << 2.0, 0.5, 0.5, -1.0;
    const auto complex_poles = solve_continuous_lyapunov(a, q);
    matrix_near(complex_poles.solution, expected, 1e-13, "Complex Schur real symmetric solution");
    near(complex_poles.spectral_abscissa, -1.0, 2e-14, "Real part of complex poles");
    check(complex_poles.relative_residual < 1e-13, "Verified complex-pole equation");
}

void stiff_and_independent() {
    const Vector rates = (Vector(2) << 1.0 / 256.0, 1024.0).finished();
    const Matrix diagonal = -rates.asDiagonal().toDenseMatrix();
    Matrix u(2, 2), q(2, 2), expected(2, 2);
    u << 0.6, -0.8, 0.8, 0.6;
    q << 2.0, 1.0, 1.0, 2.0;
    for (Eigen::Index i = 0; i < 2; ++i)
        for (Eigen::Index j = 0; j < 2; ++j)
            expected(i, j) = q(i, j) / (rates(i) + rates(j));
    const auto dense = solve_continuous_lyapunov(u * diagonal * u.transpose(),
                                                 u * q * u.transpose());
    const Matrix projected = u.transpose() * dense.solution * u;
    // The slow rate arises from cancellation of O(1024) entries in A.
    // Check small cross/fast entries separately from the dominant variance.
    near(projected(0, 0), expected(0, 0), 2e-8, "Dense stiff slow Lyapunov entry");
    near(projected(0, 1), expected(0, 1), 1e-10, "Dense stiff cross entry");
    near(projected(1, 1), expected(1, 1), 1e-10, "Dense stiff fast entry");
    check(dense.relative_residual < 1e-13, "Verified dense stiff residual");

    // Noncontiguous fast Jordan block plus unrelated slow state. The scales
    // must not erase the slow pole or forcing. Scale fast forcing by h.
    constexpr double h = 0x1p60;
    Matrix a = Matrix::Zero(3, 3), w = a, ref = a;
    a.diagonal() << -h, -1.0, -h;
    a(0, 2) = h;
    w.diagonal() << h, 1.0, h;
    ref.diagonal() << 0.75, 0.5, 0.5;
    ref(0, 2) = ref(2, 0) = 0.25;
    const auto independent = solve_continuous_lyapunov(a, w);
    matrix_near(independent.solution, ref, 1e-14, "Exactly independent stiff Jordan and slow blocks");
    near(independent.spectral_abscissa, -1.0, 0.0, "Independent slow pole");
    check(independent.relative_residual < 1e-13, "Independent block residual");
}

void higher_order_nonnormal() {
    // Integer-valued 4x4 nonnormal triangular system and symmetric exact X.
    // Form Q via an independent scalar sum (all terms exactly represented).
    Matrix a(4,4), x(4,4), q(4,4), u(4,4);
    a << -1, 4, -2, 1, 0, -2, 3, 5, 0, 0, -3, -1, 0, 0, 0, -4;
    x << 4, -2, 1, 3, -2, 1, -3, 2, 1, -3, 2, 1, 3, 2, 1, -1;
    for (Eigen::Index i = 0; i < 4; ++i)
        for (Eigen::Index j = 0; j < 4; ++j) {
            q(i,j) = 0.0;
            for (Eigen::Index k = 0; k < 4; ++k)
                q(i,j) -= a(i,k)*x(k,j) + x(i,k)*a(j,k);
        }
    const auto direct = solve_continuous_lyapunov(a,q);
    matrix_near(direct.solution, x, 1e-13, "General triangular four-state equation");
    // The dyadic Hadamard matrix is exactly orthogonal; its products with
    // these integer data are also exact and give a fully dense A.
    u << 1, 1, 1, 1, 1, -1, 1, -1, 1, 1, -1, -1, 1, -1, -1, 1;
    u *= 0.5;
    const Matrix ar = u * a * u.transpose(), qr = u * q * u.transpose();
    const auto dense = solve_continuous_lyapunov(ar, qr);
    matrix_near(dense.solution, u*x*u.transpose(), 2e-12, "Dense nonnormal four-state equation");
    near(dense.spectral_abscissa, -1.0, 2e-14, "Dense nonnormal spectrum");
    check(dense.relative_residual < 1e-13, "Dense nonnormal residual");
}

void exact_triangular_cancellation_and_range() {
    // A=-I + H e1 (e2-e3)^T. The exactly known X is annihilated
    // by the strictly triangular term on both sides, hence Q=2X.
    // In the old normalized Schur back-substitution, the small Q term
    // disappeared in H*X-H*X and its normwise residual was misleadingly tiny.
    for (double h : {0x1p100,0x1p700}) {
        Matrix a(3,3); a<<-1.0,h,-h,0.0,-1.0,0.0,0.0,0.0,-1.0;
        const double v=h>0x1p500 ? h : 1.0;
        Matrix expected(3,3); expected<<1.0,0.5,0.5,0.5,v,v,0.5,v,v;
        const Matrix q=2.0*expected;
        const auto upper=solve_continuous_lyapunov(a,q);
        const auto lower=solve_continuous_lyapunov(a.reverse().eval(),q.reverse().eval());
        check(upper.solution==expected && lower.solution==expected.reverse().eval() &&
              upper.relative_residual==0.0 && lower.relative_residual==0.0,
              "Triangular cancellation preserves small forcing even when separate products overflow");
        check(upper.spectral_abscissa==-1.0 && lower.spectral_abscissa==-1.0,
              "Exactly known nonnormal triangular stability");
    }
    // The full A range spans 1200 bits, so a reversible global scale is
    // impossible. Nevertheless direct expansion gives the finite exact X.
    const double H=0x1p600,h=0x1p-600;
    Matrix a(2,2),q(2,2),expected(2,2);
    a<<-H,H,0,-h; q<<2*H,h,h,2*h; expected<<2,1,1,1;
    auto result=solve_continuous_lyapunov(a,q);
    check(result.solution==expected && result.spectral_abscissa==-h && result.relative_residual==0.0,
          "Connected wide triangular rates solved in original units");
    // Each coupling product is below the denormal quantum, but after division
    // by the tiny diagonal rate its effect is represented. Scalar equations
    // are 2d*x22=d, 2d*x12=d*x22, 2d*x11=2d*x12.
    const double d=std::numeric_limits<double>::denorm_min();
    a<<-d,d,0,-d; q<<0,0,0,d; expected<<0.25,0.25,0.25,0.5;
    result=solve_continuous_lyapunov(a,q);
    check(result.solution==expected && result.spectral_abscissa==-d && result.relative_residual==0.0,
          "Subnormal triangular coupling retained before division");
    const double large=0x1p1023;
    a<<-large,large,0,-large; q<<large,0,0,large; expected<<0.75,0.25,0.25,0.5;
    result=solve_continuous_lyapunov(a,q);
    check(result.solution==expected && result.spectral_abscissa==-large && result.relative_residual==0.0,
          "Unrepresentable sum of two triangular rates does not block finite solution");
    // BFS of the connected triangular block visits indices 0,3,1, not
    // triangular order. A+At is exactly representable and X=I is the oracle.
    Matrix b=Matrix::Zero(4,4);b.diagonal()<<-H,-h,-1.0,-h;
    b(0,3)=H;b(1,3)=-H;
    const Matrix w=-(b+b.transpose());
    auto independent=solve_continuous_lyapunov(b,w);
    check(independent.solution==Matrix::Identity(4,4) && independent.relative_residual==0.0,
          "Noncontiguous independent block retains original triangular order");
}

void near_axis_complex_poles() {
    // A=-d*I+J, J skew-symmetric, Q=2*d*I. X=I is the exact
    // solution for any positive d. The real part is small compared
    // with the imaginary parts; check resolved vs unresolved stability.
    constexpr double damping = 1e-8;
    Matrix a(2, 2);
    a << -damping, -1.0, 1.0, -damping;
    const Matrix identity = Matrix::Identity(2, 2);
    const auto stable = solve_continuous_lyapunov(a, 2.0 * damping * identity);
    matrix_near(stable.solution, identity, 1e-6, "Resolved near-axis oscillator equation");
    near(stable.spectral_abscissa, -damping, 5e-16, "Resolved near-axis eigenvalue real part");
    check(stable.relative_residual < 1e-13, "Resolved near-axis residual");
    // The numerical Schur stability screen is deliberately not a certificate
    // of sub-roundoff margins; even with zero forcing unresolved or
    // non-Hurwitz spectra must not be reported as successfully solved.
    for (double d : {1e-18, 0.0, -1e-8}) {
        a.diagonal().setConstant(-d);
        bool unresolved = false;
        try {
            (void)solve_continuous_lyapunov(a, Matrix::Zero(2, 2));
        } catch (const std::runtime_error&) {
            unresolved = true;
        }
        check(unresolved, "Unresolved/non-Hurwitz near-axis oscillator rejected");
    }
}

void exact_dense_two_state_stability() {
    const Matrix zero=Matrix::Zero(2,2),identity=Matrix::Identity(2,2);
    Matrix marginal(2,2),unstable(2,2),stable(2,2);
    // Represented trace=-2*2^-23 and determinant exactly zero:
    // (8-s)(-8-s)= -64+s^2 = (8-2^-49)*(-8).
    const double s=0x1p-23;
    marginal<<8.-s,8.-0x1p-49,-8.,-8.-s;
    // Represented trace=-2*2^-25, determinant =
    // s2^2 - 1.5*3*2^-52 = -2^-53 (one positive eigenvalue).
    const double s2=0x1p-25;
    unstable<<1.5-s2,1.5-3.*0x1p-52,-1.5,-1.5-s2;
    // A one-ULP change makes the determinant +2^-52, with the same
    // strictly negative trace. This actual stable counterpart must not be
    // rejected merely because the determinant involves large cancellation.
    stable=unstable;stable(0,1)=1.5-2.*0x1p-52;
    for(int exponent:{-900,0,900}) {
        const double scale=std::ldexp(1.,exponent);
        for(const Matrix* a:{&marginal,&unstable})for(const Matrix* q:{&zero,&identity}){
            bool rejected=false;
            try{(void)solve_continuous_lyapunov(scale*(*a),scale*(*q));}
            catch(const std::runtime_error&){rejected=true;}
            check(rejected,"Exact marginal/unstable coupled two-state dynamics must be refused");
        }
        const auto valid=solve_continuous_lyapunov(scale*stable,zero);
        check(valid.solution.isZero(0.)&&valid.spectral_abscissa<0.&&valid.relative_residual==0.,
              "Exactly stable nearby two-state dynamics retain zero-forcing success across units");
        Matrix oscillator(2,2);oscillator<<-1.,-.5,.5,-1.;
        const auto nonzero=solve_continuous_lyapunov(scale*oscillator,2.*scale*identity);
        matrix_near(nonzero.solution,identity,2e-14,"Stable coupled positive determinant and independent exact nonzero solution");
    }
}

void discrete_stein_equations() {
    // Exact scalar and diagonal Stein solutions, including near-unit poles
    // of both signs. The denominator must not round to zero before division.
    for(double a:{0.,.5,-.5,std::nextafter(1.,0.),std::nextafter(-1.,0.)}) {
        const double q=std::fma(-a,a,1.);
        const auto result=solve_discrete_lyapunov(Matrix::Constant(1,1,a),Matrix::Constant(1,1,q));
        near(result.solution(0,0),1.,2e-15,"Analytic scalar discrete Lyapunov solution");
        near(result.spectral_radius,std::abs(a),0.,"Exact scalar spectral radius");
        check(result.relative_residual<2e-15,"Exact scalar Stein component residual");
    }
    Matrix a=Matrix::Zero(3,3),q(3,3),expected(3,3);
    a.diagonal()<<.25,-.5,.9;q<<2.,-3.,1.,-3.,-4.,.2,1.,.2,5.;
    for(Eigen::Index i=0;i<3;++i)for(Eigen::Index j=0;j<3;++j)expected(i,j)=q(i,j)/std::fma(-a(i,i),a(j,j),1.);
    auto result=solve_discrete_lyapunov(a,q);
    matrix_near(result.solution,expected,2e-14,"Analytic signed diagonal Stein matrix");
    near(result.spectral_radius,.9,0.,"Diagonal discrete spectral radius");
    check(result.relative_residual<2e-15,"Diagonal original-coordinate Stein residual");
    a=Matrix::Zero(2,2);a.diagonal()<<0x1p-1000,-.5;q.resize(2,2);q<<0x1p900,0x1p-900,0x1p-900,1.;
    result=solve_discrete_lyapunov(a,q);
    near(result.solution(0,0),0x1p900,0.,"Independent large diagonal contribution");
    near(result.solution(0,1),0x1p-900,0.,"Retained tiny cross term across wide units");
    near(result.solution(1,1),4./3.,0.,"Diagonal stable component");

    // A^2=0: exact X=Q+AQA^T even for an indefinite symmetric forcing.
    a<<0.,3.,0.,0.;q<<-.75,.5,.5,2.;expected=q+a*q*a.transpose();
    result=solve_discrete_lyapunov(a,q);
    matrix_near(result.solution,expected,0.,"Exact nilpotent indefinite Stein solution");
    near(result.spectral_radius,0.,0.,"Exact nilpotent spectral radius");
    const auto lower=solve_discrete_lyapunov(a.reverse().eval(),q.reverse().eval());
    matrix_near(lower.solution,expected.reverse().eval(),0.,"Lower triangular nilpotent Stein solution");
    a<<0.,0x1p900,0.,0.;q.setZero();q(1,1)=0x1p-1000;
    result=solve_discrete_lyapunov(a,q);
    near(result.solution(0,0),0x1p800,0.,"Exponent-separated triangular propagation retains finite physical solution");
    near(result.solution(1,1),0x1p-1000,0.,"Retain tiny forcing in wide triangular model");
    check(result.relative_residual==0.,"Exact wide nilpotent component residual");

    // Exact real triangular and general triangular column solves in their
    // two regimes. Plant a symmetric signed X and form independent physical Q.
    for(int n:{4,7}) {
        a=Matrix::Zero(n,n);expected=Matrix::Zero(n,n);
        for(int i=0;i<n;++i){a(i,i)=.15*(i%3-1);expected(i,i)=.5-.3*i;
            for(int j=i+1;j<n;++j){a(i,j)=.07*(i+j+1);expected(i,j)=expected(j,i)=.03*(i-j);}}
        q=expected-a*expected*a.transpose();result=solve_discrete_lyapunov(a,q);
        matrix_near(result.solution,expected,2e-12,"Real triangular full matrix Stein solve");
        check(result.relative_residual<2e-13,"Triangular Stein original-coordinate residual");
    }
    // Complex-conjugate poles: A^2 = -rho^2 I, so the exact infinite sum
    // reduces to (Q+AQA^T)/(1-rho^4). Q is deliberately indefinite.
    const double r=.5;a.resize(2,2);a<<0.,-r,r,0.;q.resize(2,2);q<<1.,.2,.2,-3.;
    expected=(q+a*q*a.transpose())/(1.-r*r*r*r);result=solve_discrete_lyapunov(a,q);
    matrix_near(result.solution,expected,3e-14,"Independent complex-pole rotation Stein oracle");
    near(result.spectral_radius,r,4e-15,"Computed conjugate spectral radius");
    const double near_unit=1.-0x1p-30;a<<0.,-near_unit,near_unit,0.;
    q=std::fma(-near_unit,near_unit,1.)*Matrix::Identity(2,2);result=solve_discrete_lyapunov(a,q);
    matrix_near(result.solution,Matrix::Identity(2,2),1e-5,"Resolved near-unit oscillator Stein equation");
    check(result.relative_residual<1e-13,"Resolved near-unit Stein residual");

    // Dense similarity with three modes and an affine signed covariance.
    Matrix u(3,3);u<<.6,-.8,0.,.8,.6,0.,0.,0.,1.;
    Matrix t(3,3);t<<.4,.3,-.2,0.,-.25,.4,0.,0.,.2;
    a=u*t*u.transpose();expected.resize(3,3);expected<<1.,.4,-.2,.4,-1.,.3,-.2,.3,.8;
    q=expected-a*expected*a.transpose();result=solve_discrete_lyapunov(a,q);
    matrix_near(result.solution,expected,3e-13,"Dense coupled signed Stein equation");
    check(result.relative_residual<2e-13,"Dense Stein physical residual");

    // Disconnected blocks keep unrelated exponent ranges.
    a=Matrix::Zero(3,3);q=Matrix::Zero(3,3);a(0,1)=0x1p900;a(2,2)=.5;
    q(1,1)=0x1p-1000;q(2,2)=3.;result=solve_discrete_lyapunov(a,q);
    near(result.solution(0,0),0x1p800,0.,"Independent wide nilpotent block");
    near(result.solution(2,2),4.,0.,"Independent scalar stable block");

    const auto reject=[&](const Matrix& m,const Matrix& forcing){bool rejected=false;try{(void)solve_discrete_lyapunov(m,forcing);}catch(const std::runtime_error&){rejected=true;}check(rejected,"Non-Schur or unresolved discrete equation must fail");};
    for(double pole:{-1.,1.,1.001,-1.001})reject(Matrix::Constant(1,1,pole),Matrix::Zero(1,1));
    a.resize(2,2);const double s=0x1p-23,v=0x1p-50;
    a<<6.-s,5.-6.*v,-5.+2.*v,-4.-s;
    reject(a,Matrix::Zero(2,2));reject(-a,Matrix::Identity(2,2));
    a<<0.,-1.,1.,0.;reject(a,Matrix::Zero(2,2));
    reject(Matrix::Constant(1,1,std::nextafter(1.,0.)),Matrix::Constant(1,1,std::numeric_limits<double>::max()));
    bool invalid=false;try{(void)solve_discrete_lyapunov(Matrix::Zero(2,2),Matrix::Zero(1,1));}catch(const std::invalid_argument&){invalid=true;}
    check(invalid,"Discrete Lyapunov shape validation");
    invalid=false;q=Matrix::Identity(2,2);q(0,1)=.3;try{(void)solve_discrete_lyapunov(Matrix::Zero(2,2),q);}catch(const std::invalid_argument&){invalid=true;}
    check(invalid,"Discrete Lyapunov symmetric forcing validation");
}

void extreme_range_and_validation() {
    const auto scalar = [](double a, double q) {
        return solve_continuous_lyapunov(Matrix::Constant(1, 1, a), Matrix::Constant(1, 1, q));
    };
    const double d = std::numeric_limits<double>::denorm_min();
    near(scalar(-d, d).solution(0, 0), 0.5, 0.0, "Denormal rate and forcing give normal solution");
    near(scalar(-1.0, 2.0*d).solution(0, 0), d, 0.0, "Representable subnormal solution");
    const double large = std::numeric_limits<double>::max();
    near(scalar(-large, large).solution(0, 0), 0.5, 0.0, "Overflowing rate sum gives finite solution");

    Matrix a = Matrix::Zero(2, 2), q(2, 2), expected(2, 2);
    a.diagonal() << -0x1p1023, -0x1p-1023;
    q << 0x1p1023, 1.0, 1.0, 0x1p-1023;
    expected << 0.5, 0x1p-1023, 0x1p-1023, 0.5;
    const auto extreme = solve_continuous_lyapunov(a, q);
    check(extreme.solution == expected && extreme.relative_residual == 0.0 &&
              extreme.spectral_abscissa == -0x1p-1023,
          "Extreme unrelated diagonal rates preserve cross covariance and per-entry residual");

    bool overflow = false;
    try {
        (void)scalar(-d, large);
    } catch (const std::overflow_error&) {
        overflow = true;
    }
    check(overflow, "Unrepresentable Lyapunov solution still fails");
    bool unresolved = false;
    try {
        (void)scalar(-1.0, d);
    } catch (const std::runtime_error&) {
        unresolved = true;
    }
    check(unresolved, "Rounding an essential solution entry to zero cannot certify its residual");
    for (double pole : {0.0, 1.0}) {
        bool unstable = false;
        try {
            (void)scalar(pole, 0.0);
        } catch (const std::runtime_error&) {
            unstable = true;
        }
        check(unstable, "Zero forcing must not conceal a non-Hurwitz mode");
    }
    const auto zero = scalar(-1.0, 0.0);
    check(zero.solution.isZero(0.0) && zero.relative_residual == 0.0,
          "Stable zero forcing yields the zero solution");

    for (int failure = 0; failure < 3; ++failure) {
        bool invalid = false;
        Matrix wrong = Matrix::Identity(2, 2);
        if (failure == 0) wrong(0, 1) = 0.1;
        if (failure == 1) wrong(0, 0) = std::numeric_limits<double>::infinity();
        if (failure == 2) wrong.resize(1, 1);
        try {
            (void)solve_continuous_lyapunov(-Matrix::Identity(2, 2), wrong);
        } catch (const std::invalid_argument&) {
            invalid = true;
        }
        check(invalid, "Malformed Lyapunov forcing rejected");
    }
}
} // namespace

int main() {
    diagonal_and_scalar();
    triangular_and_rotated();
    stiff_and_independent();
    higher_order_nonnormal();
    exact_triangular_cancellation_and_range();
    near_axis_complex_poles();
    exact_dense_two_state_stability();
    extreme_range_and_validation();
    discrete_stein_equations();
}
