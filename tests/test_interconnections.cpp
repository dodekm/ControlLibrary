#include <control_library/analysis.hpp>
#include <control_library/interconnections.hpp>

#include <Eigen/LU>

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace control_library;

namespace {
void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}
void near(double actual, double expected, double tolerance, const char* message) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
        std::cerr << message << ": got " << actual << ", expected " << expected << '\n';
        throw std::runtime_error(message);
    }
}
void matrix_near(const Matrix& actual, const Matrix& expected, double tolerance,
                 const char* message) {
    if (actual.rows() != expected.rows() || actual.cols() != expected.cols() ||
        !actual.allFinite() || (actual - expected).norm() > tolerance) {
        std::cerr << message << ": norm error "
                  << (actual.rows() == expected.rows() && actual.cols() == expected.cols()
                          ? (actual - expected).norm()
                          : -1.0)
                  << '\n';
        throw std::runtime_error(message);
    }
}
void complex_matrix_near(const ComplexMatrix& actual, const ComplexMatrix& expected,
                         double tolerance, const char* message) {
    if (actual.rows() != expected.rows() || actual.cols() != expected.cols() ||
        !actual.allFinite() || (actual - expected).norm() > tolerance) {
        std::cerr << message << ": norm error "
                  << (actual.rows() == expected.rows() && actual.cols() == expected.cols()
                          ? (actual - expected).norm()
                          : -1.0)
                  << '\n';
        throw std::runtime_error(message);
    }
}
template <class Function> bool throws_invalid(const Function& function) {
    try {
        function();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}
ContinuousStateSpace scalar_system(double a, double b, double c, double d) {
    ContinuousStateSpace model;
    model.A = Matrix::Constant(1, 1, a);
    model.B = Matrix::Constant(1, 1, b);
    model.C = Matrix::Constant(1, 1, c);
    model.D = Matrix::Constant(1, 1, d);
    return model;
}
DiscreteStateSpace discrete(const ContinuousStateSpace& model, double ts) {
    return DiscreteStateSpace{model.A, model.B, model.C, model.D, ts};
}
void cascade_product_range() {
    const auto verify = [](const Vector& x,const Vector& y,double expected) {
        const ContinuousStateSpace first{Matrix::Constant(1,1,-1.),Matrix::Constant(1,1,1.),
                                         x,2.*x};
        const ContinuousStateSpace second{Matrix::Constant(1,1,-2.),y.transpose(),
                                          Matrix::Constant(1,1,3.),-3.*y.transpose()};
        const auto continuous = cascade(first,second);
        const auto sampled = cascade(discrete(first,.125),discrete(second,.125));
        Matrix ae(2,2),be(2,1),ce(1,2),de(1,1);
        ae << -1.,0.,expected,-2.;
        be << 1.,2.*expected;
        ce << -3.*expected,3.;
        de << -6.*expected;
        check(continuous.A==ae && continuous.B==be && continuous.C==ce && continuous.D==de,
              "Continuous cascade preserves each exact physical block product");
        check(sampled.A==ae && sampled.B==be && sampled.C==ce && sampled.D==de &&
                  sampled.sample_time==.125,
              "Discrete cascade preserves each exact physical block product");
    };
    Vector x(3),y(3);
    x<<0x1p600,0x1p600,2.; y<<0x1p600,-0x1p600,1.;
    verify(x,y,2.);
    x.setOnes();y<<0x1p60,1.,-0x1p60;
    verify(x,y,1.);
    x.resize(2);y.resize(2);
    x.setConstant(std::numeric_limits<double>::denorm_min());y.setConstant(.5);
    verify(x,y,std::numeric_limits<double>::denorm_min());
    x.resize(3);y.resize(3);x<<1.,2.,-3.;y<<4.,5.,6.;
    verify(x,y,-4.);

    // Individual products round to +/-1, although the exact remaining
    // coefficient is -(2^-52)^2. Check both continuous and sampled forms.
    x.resize(2);y.resize(2);x<<1.+0x1p-52,1.;y<<1.-0x1p-52,-1.;
    const ContinuousStateSpace first{Matrix::Constant(1,1,-1.),Matrix::Ones(1,1),x,x};
    const ContinuousStateSpace second{Matrix::Constant(1,1,-2.),y.transpose(),Matrix::Ones(1,1),
                                       y.transpose()};
    const auto r=cascade(first,second);
    const auto s=cascade(discrete(first,.125),discrete(second,.125));
    for (double coefficient : {r.A(1,0),r.B(1,0),r.C(0,0),r.D(0,0),
                               s.A(1,0),s.B(1,0),s.C(0,0),s.D(0,0)})
        check(coefficient==-0x1p-104,
              "Cascade recovers the binary product error after finite cancellation");

    // Two exact structural paths can each overflow, while their signed
    // sum is representable. Zero padding exercises the wide sparse path
    // without replacing the proof of the original component coordinates.
    Matrix sparse_x = Matrix::Zero(64,2), sparse_y = Matrix::Zero(2,64);
    sparse_x(0,0) = std::scalbn(1.+0x1p-52,525);
    sparse_x(1,0) = 0x1p525;
    sparse_y(0,0) = std::scalbn(1.-0x1p-52,525);
    sparse_y(0,1) = -0x1p525;
    sparse_x(2,1) = sparse_x(3,1) = std::numeric_limits<double>::denorm_min();
    sparse_y(1,2) = sparse_y(1,3) = .5;
    const ContinuousStateSpace sparse_first{Matrix::Identity(2,2),Matrix::Identity(2,2),
                                              sparse_x,sparse_x};
    const ContinuousStateSpace sparse_second{Matrix::Identity(2,2),sparse_y,Matrix::Identity(2,2),
                                               sparse_y};
    Matrix expected = Matrix::Zero(2,2);
    expected(0,0) = -0x1p946;
    expected(1,1) = std::numeric_limits<double>::denorm_min();
    const auto sparse=cascade(sparse_first,sparse_second);
    const auto sparse_dt=cascade(discrete(sparse_first,.125),discrete(sparse_second,.125));
    check(sparse.A.bottomLeftCorner(2,2)==expected && sparse.B.bottomRows(2)==expected &&
              sparse.C.leftCols(2)==expected && sparse.D==expected &&
              sparse_dt.A==sparse.A && sparse_dt.B==sparse.B && sparse_dt.C==sparse.C &&
              sparse_dt.D==sparse.D && sparse_dt.sample_time==.125,
          "Structural sparse cascade recovers overlapping signed overflow and subnormal paths");

    x.setConstant(0x1p700);y.setConstant(0x1p700);
    const ContinuousStateSpace huge_first{Matrix::Constant(1,1,-1.),Matrix::Ones(1,1),x,x};
    const ContinuousStateSpace huge_second{Matrix::Constant(1,1,-2.),y.transpose(),Matrix::Ones(1,1),
                                            y.transpose()};
    check(throws_invalid([&]{(void)cascade(huge_first,huge_second);}),
          "A truly overflowing assembled coefficient is still invalid");
    check(throws_invalid([&]{(void)cascade(discrete(huge_first,.125),discrete(huge_second,.125));}),
          "A truly overflowing sampled assembly is still invalid");
}

void scalar_feedback_range() {
    const auto verify = [](const ContinuousStateSpace& plant, const ContinuousStateSpace& controller,
                            const Matrix& A, const Matrix& B, const Matrix& C, double D) {
        const auto closed = negative_feedback(plant, controller);
        const auto sampled = negative_feedback(discrete(plant, 0.125), discrete(controller, 0.125));
        check(closed.A == A && closed.B == B && closed.C == C && closed.D(0, 0) == D,
              "Analytic scalar feedback coefficients across extreme binary scales");
        check(sampled.A == A && sampled.B == B && sampled.C == C &&
                  sampled.D(0, 0) == D && sampled.sample_time == 0.125,
              "Identical exact coefficients in the sampled scalar feedback");
    };

    Matrix A(2, 2), B(2, 1), C(1, 2);
    // (1+2^-52)*(-1+2^-52) = -1+2^-104 exactly, so the loop is
    // numerically nonzero in its own units, despite the rounded product -1.
    const double dp = 1.0 + 0x1p-52, dc = -1.0 + 0x1p-52, inverse = 0x1p104;
    A << -dc * inverse, -inverse, inverse, -dp * inverse;
    B << inverse, dp * inverse;
    C << inverse, -dp * inverse;
    verify(scalar_system(0.0, 1.0, 1.0, dp),
           scalar_system(0.0, 1.0, 1.0, dc), A, B, C, dp * inverse);

    // Delta=1+2^1200, and all omissions of +1 round exactly in the
    // coefficients below. The unrepresentable product is not an output.
    A << -0x1p700, -0x1p-100, 0x1p100, -0x1p500;
    B << 0x1p-200, 0x1p400;
    C << 0x1p-900, -0x1p-500;
    verify(scalar_system(0.0, 0x1p1000, 0x1p300, 0x1p600),
           scalar_system(0.0, 0x1p1000, 0x1p100, 0x1p600), A, B, C, 0x1p-600);

    // Delta=1+2^1000 fits in double, while the closed output state
    // terms alone underflow. Their amplified state couplings do not.
    A << -0x1p-500, -0x1p-1000, 0x1p-1000, -0x1p-500;
    B << 1.0, 0x1p500;
    C.setZero();
    verify(scalar_system(0.0, 0x1p1000, 0x1p-1000, 0x1p500),
           scalar_system(0.0, 0x1p1000, 0x1p-1000, 0x1p500), A, B, C, 0x1p-500);

    // Strictly proper plant, so Delta=1. The intermediate correction is
    // 2^1024, but subtracting it from A=2^1023 leaves a finite state entry.
    A.setZero();
    A(0, 0) = -0x1p1023;
    B << 0x1p-176, 0.0;
    C << 0x1p600, 0.0;
    verify(scalar_system(0x1p1023, 0x1p-176, 0x1p600, 0.0),
           scalar_system(0.0, 0.0, 0.0, 0x1p600), A, B, C, 0.0);
    check(throws_invalid([&] {
        (void)negative_feedback(scalar_system(0.0, 0x1p-176, 0x1p600, 0.0),
                                scalar_system(0.0, 0.0, 0.0, 0x1p600));
    }), "Truly nonrepresentable final scalar feedback coefficient is rejected");

    bool singular = false;
    try {
        (void)negative_feedback(scalar_system(0.0, 1.0, 1.0, 1.0),
                                scalar_system(0.0, 1.0, 1.0, -1.0));
    } catch (const std::runtime_error&) {
        singular = true;
    }
    check(singular, "Exact zero SISO loop denominator still rejects feedback");
}

// Independent component evaluation on each basis vector. Long double is
// deliberately only a reference for these well-scaled (per-channel) cases.
// Direct y=(Cp*xp+dp*(r-Cc*xc))/delta avoids the cancellation under test.
void independent_channel_reference(const ContinuousStateSpace& plant,
                                   const ContinuousStateSpace& controller,
                                   const ContinuousStateSpace& closed) {
    const auto np = plant.A.rows(), nc = controller.A.rows(), m = plant.D.rows();
    using LongVector = Eigen::Matrix<long double, Eigen::Dynamic, 1>;
    for (Eigen::Index col = 0; col < np + nc + m; ++col) {
        LongVector xp = LongVector::Zero(np), xc = LongVector::Zero(nc), r = LongVector::Zero(m);
        if (col < np) xp(col) = 1;
        else if (col < np + nc) xc(col - np) = 1;
        else r(col - np - nc) = 1;
        const LongVector p = plant.C.cast<long double>() * xp;
        const LongVector c = r - controller.C.cast<long double>() * xc;
        LongVector u(m), y(m);
        for (Eigen::Index k = 0; k < m; ++k) {
            const long double dp = plant.D(k, k), dc = controller.D(k, k);
            const long double den = std::fma(dp, dc, 1.0L);
            u(k) = (c(k) - dc * p(k)) / den;
            y(k) = (p(k) + dp * c(k)) / den;
        }
        const LongVector next_p = plant.A.cast<long double>() * xp + plant.B.cast<long double>() * u;
        const LongVector next_c = controller.A.cast<long double>() * xc + controller.B.cast<long double>() * y;
        const Vector state = col < np + nc ? Vector(closed.A.col(col)) : Vector(closed.B.col(col - np - nc));
        const Vector output = col < np + nc ? Vector(closed.C.col(col)) : Vector(closed.D.col(col - np - nc));
        const auto relative = [](double actual, long double expected) {
            if (expected == 0.0L) return actual == 0.0;
            return std::isfinite(actual) && std::abs((static_cast<long double>(actual) - expected) / expected) <= 5e-14L;
        };
        for (Eigen::Index i = 0; i < np; ++i)
            check(relative(state(i), next_p(i)), "independent channel plant update");
        for (Eigen::Index i = 0; i < nc; ++i)
            check(relative(state(np+i), next_c(i)), "independent channel controller update");
        for (Eigen::Index i = 0; i < m; ++i)
            check(relative(output(i), y(i)), "independent channel output");
    }
}

void independent_diagonal_feedback() {
    // Two algebraic loops differ by 2^59 in scale but are independently
    // invertible. Dynamic matrices are dense & unequal state dimensions.
    const Eigen::Index np = 3, nc = 2, m = 4;
    ContinuousStateSpace plant{-Matrix::Ones(np,np), Matrix::Ones(np,m),
                               Matrix::Ones(m,np), Matrix::Zero(m,m)};
    ContinuousStateSpace controller{-Matrix::Ones(nc,nc), Matrix::Ones(nc,m),
                                    Matrix::Ones(m,nc), Matrix::Zero(m,m)};
    plant.D.diagonal() << 0x1p30, 1.0, 0.5, 0.0;
    controller.D.diagonal() << 0x1p30, 1.0, 0.0, 2.0;
    plant.B(1,2)=0.125; plant.C(1,2)=0.5;
    controller.B(0,3)=0.125; controller.C(2,1)=0.25;
    const auto closed = negative_feedback(plant,controller);
    independent_channel_reference(plant,controller,closed);
    near(closed.C(0,0) * 0x1p60, 1.0, 2e-15, "strongly attenuated independent plant output retained");
    const auto sampled = negative_feedback(discrete(plant,0.125), discrete(controller,0.125));
    check(sampled.A == closed.A && sampled.B == closed.B && sampled.C == closed.C &&
              sampled.D == closed.D && sampled.sample_time == 0.125,
          "identical multi-loop coefficients in discrete time");

    // At moderate gains LU previously accepted this input, but reconstructing
    // the small Yp by adding the direct and feedback paths loses digits.
    plant.D(0,0) = controller.D(0,0) = 0x1p14;
    independent_channel_reference(plant,controller,negative_feedback(plant,controller));

    // Two independent exact scalar denominators, one at the rounding limit:
    // (1+2^-52)*(-1+2^-52)+1 = 2^-104. Do not rank it relative to its neighbor.
    ContinuousStateSpace p{Matrix::Zero(2,2),Matrix::Identity(2,2),
                           Matrix::Identity(2,2),Matrix::Identity(2,2)};
    ContinuousStateSpace c = p;
    p.D(0,0)=1.0+0x1p-52; c.D(0,0)=-1.0+0x1p-52;
    const auto near_singular = negative_feedback(p,c);
    independent_channel_reference(p,c,near_singular);
    near(near_singular.C(0,0), 0x1p104, 0.0, "exact fused independent denominator");
    near(near_singular.C(1,1), 0.5, 0.0, "neighbor's channel is unaffected by scaling");
    p.D(0,0)=1.0; c.D(0,0)=-1.0;
    bool singular = false;
    try { (void)negative_feedback(p,c); }
    catch (const std::runtime_error&) { singular = true; }
    check(singular, "exactly singular independent loop is still rejected");

    // A nonzero off-diagonal entry is not a diagonal loop, however small.
    p.D.setIdentity(); c.D.setIdentity();
    p.D(0,1)=0x1p-100;
    const auto coupled=negative_feedback(p,c);
    near(coupled.D(0,1), 0x1p-102, 0.0, "nonzero direct coupling is not dropped");

    // The safe optimized envelope must not change the existing general
    // path for an extreme but finite scale outside that envelope.
    p.D.setIdentity(); c.D.setIdentity();
    p.D(0,0)=0x1p200; c.D(0,0)=0x1p-200;
    const auto fallback=negative_feedback(p,c);
    near(fallback.D(0,0), 0x1p199, 0.0, "outside-envelope gain remains representable");
}

} // namespace

int main() {
    {
        ContinuousStateSpace first = scalar_system(-1.0, 2.0, 3.0, 4.0);
        ContinuousStateSpace second = scalar_system(-2.0, 5.0, 6.0, 7.0);
        const auto result = cascade(first, second);
        Matrix expected_A(2, 2), expected_B(2, 1), expected_C(1, 2), expected_D(1, 1);
        expected_A << -1.0, 0.0, 15.0, -2.0;
        expected_B << 2.0, 20.0;
        expected_C << 21.0, 6.0;
        expected_D << 28.0;
        matrix_near(result.A, expected_A, 1e-13, "cascade A with feedthrough");
        matrix_near(result.B, expected_B, 1e-13, "cascade B with feedthrough");
        matrix_near(result.C, expected_C, 1e-13, "cascade C with feedthrough");
        matrix_near(result.D, expected_D, 1e-13, "cascade D with feedthrough");

        const auto parallel = parallel_sum(first, second);
        Matrix parallel_A(2, 2), parallel_B(2, 1), parallel_C(1, 2), parallel_D(1, 1);
        parallel_A << -1.0, 0.0, 0.0, -2.0;
        parallel_B << 2.0, 5.0;
        parallel_C << 3.0, 6.0;
        parallel_D << 11.0;
        matrix_near(parallel.A, parallel_A, 1e-13, "parallel A");
        matrix_near(parallel.B, parallel_B, 1e-13, "parallel B");
        matrix_near(parallel.C, parallel_C, 1e-13, "parallel C");
        matrix_near(parallel.D, parallel_D, 1e-13, "parallel D");
        for (const double omega : {0.6, 1.3}) {
            const auto g1 = frequency_response(first, omega);
            const auto g2 = frequency_response(second, omega);
            complex_matrix_near(frequency_response(result, omega), g2 * g1, 1e-11,
                                "continuous cascade frequency product");
            complex_matrix_near(frequency_response(parallel, omega), g1 + g2, 1e-11,
                                "continuous parallel frequency sum");
        }
    }
    {
        const auto plant = scalar_system(-1.0, 1.0, 2.0, 0.5);
        const auto controller = scalar_system(-3.0, 1.0, 4.0, 0.2);
        const auto closed = negative_feedback(plant, controller);
        near(closed.D(0, 0), 5.0 / 11.0, 1e-13, "negative feedback direct gain");

        // Independent transfer-matrix relation y=P(I+KP)^-1 r at two
        // non-pole frequencies, with nonzero direct feedthrough in both blocks.
        for (const double omega : {0.4, 2.1}) {
            const auto P = frequency_response(plant, omega);
            const auto K = frequency_response(controller, omega);
            const ComplexMatrix loop = ComplexMatrix::Identity(1, 1) + K * P;
            const ComplexMatrix expected =
                P * loop.fullPivLu().solve(ComplexMatrix::Identity(1, 1));
            matrix_near(frequency_response(closed, omega).real(), expected.real(), 1e-11,
                        "continuous feedback transfer real part");
            matrix_near(frequency_response(closed, omega).imag(), expected.imag(), 1e-11,
                        "continuous feedback transfer imaginary part");
        }
    }
    {
        ContinuousStateSpace plant;
        plant.A.resize(2, 2);
        plant.B.resize(2, 2);
        plant.C.resize(1, 2);
        plant.D.resize(1, 2);
        plant.A << -1.0, 0.2, 0.0, -2.0;
        plant.B << 1.0, 0.2, 0.4, 0.8;
        plant.C << 1.0, -0.3;
        plant.D << 0.2, -0.1;
        ContinuousStateSpace controller;
        controller.A.resize(1, 1);
        controller.B.resize(1, 1);
        controller.C.resize(2, 1);
        controller.D.resize(2, 1);
        controller.A << -3.0;
        controller.B << 0.7;
        controller.C << 0.4, 0.2;
        controller.D << 0.4, 0.2;
        const auto closed = negative_feedback(plant, controller);
        check(closed.A.rows() == 3 && closed.B.rows() == 3 && closed.B.cols() == 2 &&
                  closed.C.rows() == 1 && closed.C.cols() == 3 && closed.D.rows() == 1 &&
                  closed.D.cols() == 2,
              "rectangular compatible feedback dimensions");
        const Matrix loop_dc = Matrix::Identity(2, 2) + controller.D * plant.D;
        matrix_near(closed.D,
                    loop_dc.transpose().fullPivLu().solve(plant.D.transpose()).transpose(), 1e-12,
                    "rectangular direct-feedthrough solution");
        for (const double omega : {0.3, 1.7}) {
            const auto P = frequency_response(plant, omega);
            const auto K = frequency_response(controller, omega);
            const ComplexMatrix loop = ComplexMatrix::Identity(2, 2) + K * P;
            const ComplexMatrix expected =
                P * loop.fullPivLu().solve(ComplexMatrix::Identity(2, 2));
            const auto observed = frequency_response(closed, omega);
            matrix_near(observed.real(), expected.real(), 1e-10,
                        "rectangular feedback transfer real part");
            matrix_near(observed.imag(), expected.imag(), 1e-10,
                        "rectangular feedback transfer imaginary part");
        }
    }
    {
        const auto plant_c = scalar_system(-1.0, 1.0, 2.0, 0.5);
        const auto controller_c = scalar_system(-3.0, 1.0, 4.0, 0.2);
        const auto plant = discrete(plant_c, 0.05);
        const auto controller = discrete(controller_c, 0.05);
        const auto closed = negative_feedback(plant, controller);
        near(closed.sample_time, 0.05, 0.0, "discrete feedback sample time");
        const auto cascaded = cascade(plant, discrete(scalar_system(-2.0, 5.0, 6.0, 7.0), 0.05));
        check(cascaded.sample_time == 0.05, "discrete cascade sample time");
        const auto summed = parallel_sum(plant, controller);
        check(summed.sample_time == 0.05, "discrete parallel sample time");
        const auto second = discrete(scalar_system(-2.0, 5.0, 6.0, 7.0), 0.05);
        for (const double omega : {0.5, 2.0}) {
            const auto P = frequency_response(plant, omega);
            const auto K = frequency_response(controller, omega);
            const ComplexMatrix loop = ComplexMatrix::Identity(1, 1) + K * P;
            const ComplexMatrix expected =
                P * loop.fullPivLu().solve(ComplexMatrix::Identity(1, 1));
            const auto observed = frequency_response(closed, omega);
            matrix_near(observed.real(), expected.real(), 1e-11,
                        "discrete feedback transfer real part");
            matrix_near(observed.imag(), expected.imag(), 1e-11,
                        "discrete feedback transfer imaginary part");
            complex_matrix_near(frequency_response(cascaded, omega),
                                frequency_response(second, omega) * P, 1e-11,
                                "discrete cascade frequency product");
            complex_matrix_near(frequency_response(summed, omega), P + K, 1e-11,
                                "discrete parallel frequency sum");
        }
        bool mismatch = false;
        try {
            (void)negative_feedback(plant, discrete(controller_c, 0.051));
        } catch (const std::invalid_argument&) {
            mismatch = true;
        }
        check(mismatch, "discrete feedback must reject mismatched sample times");
    }
    {
        auto plant = scalar_system(-1.0, 1.0, 1.0, 2.0);
        auto controller = scalar_system(-2.0, 1.0, 1.0, -0.5);
        bool singular = false;
        try {
            (void)negative_feedback(plant, controller);
        } catch (const std::runtime_error&) {
            singular = true;
        }
        check(singular, "singular feedthrough loop must be detected");

        const auto bad_cascade = scalar_system(-1.0, 1.0, 1.0, 0.0);
        ContinuousStateSpace incompatible;
        incompatible.A = Matrix::Constant(1, 1, -1.0);
        incompatible.B = Matrix::Ones(1, 2);
        incompatible.C = Matrix::Ones(1, 1);
        incompatible.D = Matrix::Zero(1, 2);
        check(throws_invalid([&] { (void)cascade(bad_cascade, incompatible); }),
              "cascade must reject incompatible connection dimensions");
        check(throws_invalid([&] { (void)parallel_sum(bad_cascade, incompatible); }),
              "parallel sum must reject incompatible dimensions");
        check(throws_invalid([&] { (void)negative_feedback(bad_cascade, incompatible); }),
              "feedback must reject incompatible dimensions");
        check(throws_invalid(
                  [&] { (void)cascade(discrete(bad_cascade, 0.1), discrete(bad_cascade, 0.2)); }),
              "discrete cascade must reject mismatched sample times");
        check(throws_invalid([&] {
                  (void)parallel_sum(discrete(bad_cascade, 0.1), discrete(bad_cascade, 0.2));
              }),
              "discrete parallel sum must reject mismatched sample times");
    }
    {
        ContinuousStateSpace plant;
        plant.A = Matrix::Ones(1, 1);
        plant.B.resize(1, 0);
        plant.C = Matrix::Ones(1, 1);
        plant.D.resize(1, 0);
        ContinuousStateSpace controller;
        controller.A = Matrix::Ones(1, 1);
        controller.B = Matrix::Ones(1, 1);
        controller.C.resize(0, 1);
        controller.D.resize(0, 1);
        const auto closed = negative_feedback(plant, controller);
        Matrix expected_A(2, 2);
        expected_A << 1.0, 0.0, 1.0, 1.0;
        Matrix expected_C(1, 2);
        expected_C << 1.0, 0.0;
        matrix_near(closed.A, expected_A, 0.0, "zero-input feedback autonomous dynamics");
        check(closed.B.rows() == 2 && closed.B.cols() == 0, "zero-input feedback input shape");
        matrix_near(closed.C, expected_C, 0.0, "zero-input feedback output matrix");
        check(closed.D.rows() == 1 && closed.D.cols() == 0,
              "zero-input feedback feedthrough shape");

        // The dual empty-output case still has a nonempty algebraic input loop,
        // but the controller receives no signal and the closed output is empty.
        plant.A = Matrix::Ones(1, 1);
        plant.B = Matrix::Ones(1, 1);
        plant.C.resize(0, 1);
        plant.D.resize(0, 1);
        controller.A = Matrix::Ones(1, 1);
        controller.B.resize(1, 0);
        controller.C = Matrix::Ones(1, 1);
        controller.D.resize(1, 0);
        const auto no_output = negative_feedback(plant, controller);
        Matrix expected_no_output_A(2, 2);
        expected_no_output_A << 1.0, -1.0, 0.0, 1.0;
        Matrix expected_no_output_B(2, 1);
        expected_no_output_B << 1.0, 0.0;
        matrix_near(no_output.A, expected_no_output_A, 0.0, "zero-output feedback dynamics");
        matrix_near(no_output.B, expected_no_output_B, 0.0, "zero-output feedback input matrix");
        check(no_output.C.rows() == 0 && no_output.C.cols() == 2,
              "zero-output feedback output shape");
        check(no_output.D.rows() == 0 && no_output.D.cols() == 1,
              "zero-output feedback feedthrough shape");
    }

    {
        // Verify closed equations directly, without using transfer functions or a
        // linear solve. Either zero feedthrough must preserve the state order.
        for (const bool strict_plant : {false, true}) {
            const ContinuousStateSpace plant{
                Matrix::Constant(1, 1, 0.4), Matrix::Ones(1, 2), Matrix::Constant(1, 1, 2.0),
                strict_plant ? Matrix::Zero(1, 2) : Matrix::Constant(1, 2, 0.3)};
            const ContinuousStateSpace controller{
                Matrix::Constant(1, 1, 0.25), Matrix::Constant(1, 1, 0.8), Matrix::Constant(2, 1, 0.5),
                strict_plant ? Matrix::Constant(2, 1, 0.2) : Matrix::Zero(2, 1)};
            const auto closed = negative_feedback(plant, controller);
            const auto closed_discrete = negative_feedback(discrete(plant, 0.125),
                                                           discrete(controller, 0.125));
            matrix_near(closed_discrete.A, closed.A, 0.0, "discrete strict feedback A");
            matrix_near(closed_discrete.B, closed.B, 0.0, "discrete strict feedback B");
            matrix_near(closed_discrete.C, closed.C, 0.0, "discrete strict feedback C");
            matrix_near(closed_discrete.D, closed.D, 0.0, "discrete strict feedback D");
            for (int k = -11; k <= 11; ++k) {
                Vector x(2), reference(2);
                x << 0.1 * k, 0.3 - 0.07 * k;
                reference << -0.75 + 0.04 * k, 1.0 - 0.02 * k;
                const auto xp = x.head(1);
                const auto xc = x.tail(1);
                Vector y = plant.C * xp + plant.D * reference;
                if (!strict_plant)
                    y -= plant.D * (controller.C * xc);
                const Vector u = reference - controller.C * xc - controller.D * y;
                Vector update(2);
                update.head(1) = plant.A * xp + plant.B * u;
                update.tail(1) = controller.A * xc + controller.B * y;
                matrix_near(closed.A * x + closed.B * reference, update, 1e-14,
                            "strictly proper feedback state update");
                matrix_near(closed.C * x + closed.D * reference, y, 1e-14,
                            "strictly proper feedback output");
            }
        }
    }
    {
        // The intermediate Bc*Dp overflows even though the closed model is
        // representable: solve the direct output y first, then apply Bc.
        const auto closed = negative_feedback(scalar_system(0.0, 0.0, 0.0, 1e160),
                                              scalar_system(0.0, 1e160, 1.0, 1.0));
        near(closed.A(1, 1) / 1e160, -1.0, 2e-15, "finite scaled controller state term");
        near(closed.B(1, 0) / 1e160, 1.0, 2e-15, "finite scaled controller input term");
        near(closed.C(0, 1), -1.0, 2e-15, "finite scaled plant state output");
        near(closed.D(0, 0), 1.0, 2e-15, "finite scaled plant direct output");
    }
    {
        // The output generated by the plant state is strongly attenuated by the loop.
        // The nonzero output, amplified by Bc, drives an order-one controller update.
        const auto plant = scalar_system(-1.0, 0.0, 2.0, 1e160);
        const auto controller = scalar_system(-2.0, 1e160, 0.0, 1.0);
        const auto closed = negative_feedback(plant, controller);
        near(closed.C(0, 0) * 1e160, 2.0, 2e-15, "attenuated plant-state output");
        near(closed.A(1, 0), 2.0, 2e-15, "attenuated output driving the controller state");
    }
    {
        // The assembled coefficient is -2^1022 in both cases. Multiplying
        // first overflows in the first case, and dividing first in the second.
        const auto first = negative_feedback(
            scalar_system(0.0, 1.0, std::ldexp(1.0, 424), std::ldexp(3.0, -600)),
            scalar_system(0.0, 0.0, 0.0, std::ldexp(1.0, 600)));
        near(std::ldexp(first.A(0, 0), -1022), -1.0, 0.0, "feedback product-first overflow");
        near(std::ldexp(first.C(0, 0), -422), 1.0, 0.0, "feedback product-first output");
        const auto second = negative_feedback(
            scalar_system(0.0, 1.0, 0.25, -std::ldexp(1.0, -1024)),
            scalar_system(0.0, 0.0, 0.0, std::ldexp(1.0, 1023)));
        near(std::ldexp(second.A(0, 0), -1022), -1.0, 0.0, "feedback divide-first overflow");
        near(second.C(0, 0), 0.5, 0.0, "feedback divide-first output");
    }
    {
        const auto check_output = [](const Matrix& Dp, const Matrix& Dc, const Matrix& Cp,
                                     const Matrix& Bc, const Matrix& expected,
                                     const Vector& output_scale) {
            const Eigen::Index p = Dp.rows(), m = Dp.cols(), np = Cp.cols();
            const ContinuousStateSpace plant{Matrix::Zero(np, np), Matrix::Ones(np, m), Cp, Dp};
            const ContinuousStateSpace controller{Matrix::Zero(1, 1), Bc, Matrix::Zero(m, 1), Dc};
            const auto closed = negative_feedback(plant, controller);
            const auto sampled = negative_feedback(discrete(plant, 0.125), discrete(controller, 0.125));
            const Matrix normalized_expected = output_scale.asDiagonal() * expected;
            matrix_near(output_scale.asDiagonal() * closed.C.leftCols(np), normalized_expected,
                        2e-14, "closed plant output coefficients");
            matrix_near(closed.A.bottomLeftCorner(1, np), Bc * expected, 2e-14,
                        "attenuated MIMO output driving the controller state");
            matrix_near(sampled.C, closed.C, 0.0, "sampled MIMO refinement C");
            matrix_near(sampled.A, closed.A, 0.0, "sampled MIMO refinement A");
            check(sampled.C.rows() == p && sampled.sample_time == 0.125,
                  "sampled MIMO feedback dimensions and period");
        };
        const double gain = std::ldexp(1.0, 60);
        const double attenuated = 1.0 / (1.0 + gain);
        const Matrix hadamard = (Matrix(2, 2) << 1.0, 1.0, 1.0, -1.0).finished();
        const Matrix axis = (Matrix(2, 1) << 1.0, 0.0).finished();
        const Matrix expected = (Matrix(2, 1) << attenuated, 0.0).finished();
        check_output(0.5 * gain * hadamard, hadamard, axis, gain * axis.transpose(), expected,
                     Vector::Constant(2, gain));

        const Matrix rotation = (Matrix(2, 2) << 1.0, 2.0, -2.0, 1.0).finished();
        check_output(gain * rotation, Matrix::Identity(2, 2), rotation.leftCols(1),
                     gain * axis.transpose(), expected, Vector::Constant(2, gain));
        const ContinuousStateSpace rotated_plant{
            Matrix::Zero(1, 1), Matrix::Ones(1, 2), rotation.leftCols(1), gain * rotation};
        const ContinuousStateSpace identity_controller{
            Matrix::Zero(1, 1), gain * axis.transpose(), Matrix::Zero(2, 1), Matrix::Identity(2, 2)};
        const auto rotated = negative_feedback(rotated_plant, identity_controller);
        const double normalized_determinant = (1.0 + 1.0 / gain) * (1.0 + 1.0 / gain) + 4.0;
        const double normalized_off_diagonal = 2.0 / normalized_determinant;
        near(gain * rotated.D(0, 1), normalized_off_diagonal, 2e-15,
             "small direct-output coefficient from the diagonal controller identity");
        near(rotated.B(1, 1), normalized_off_diagonal, 2e-15,
             "small direct feedthrough amplified by the controller state input");
        near(gain * (gain * rotated.C(1, 0)), -normalized_off_diagonal, 2e-15,
             "identity contribution in the output-space residual");

        const Matrix rectangular_source = (Matrix(2, 2) << 1.0, 0.0, 1.0, 1.0).finished();
        const Matrix rectangular_expected = (Matrix(2, 2) << attenuated, 0.0, 1.0, 1.0).finished();
        const Vector row_scale = (Vector(2) << gain, 1.0).finished();
        check_output(gain * axis, axis.transpose(), rectangular_source, gain * axis.transpose(),
                     rectangular_expected, row_scale);

        const double moderate_gain = std::ldexp(1.0, 30);
        check_output(moderate_gain * axis.transpose(), axis, Matrix::Ones(1, 1),
                     Matrix::Constant(1, 1, moderate_gain),
                     Matrix::Constant(1, 1, 1.0 / (1.0 + moderate_gain)),
                     Vector::Constant(1, moderate_gain));

        // The secondary solve must not bypass the established input-space rank test.
        const ContinuousStateSpace rank_plant{
            Matrix::Zero(1, 1), Matrix::Ones(1, 2), Matrix::Ones(1, 1), gain * axis.transpose()};
        const ContinuousStateSpace rank_controller{
            Matrix::Zero(1, 1), Matrix::Ones(1, 1), Matrix::Zero(2, 1), axis};
        bool rejected = false;
        try {
            (void)negative_feedback(rank_plant, rank_controller);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        check(rejected, "output refinement must preserve input-space rank rejection");

        // The input loop is diagonal while the output loop is highly nonnormal.
        // The original reconstruction already satisfies the output equation.
        const double shear = std::ldexp(1.0, 30);
        const Matrix sheared_plant = (Matrix(2, 2) << 1.0, -3.0 * shear, 0.0, 3.0).finished();
        const Matrix sheared_controller = (Matrix(2, 2) << 1.0, shear, 0.0, 1.0).finished();
        check_output(sheared_plant, sheared_controller, axis, axis.transpose(), 0.5 * axis,
                     Vector::Ones(2));
    }
    {
        // Check each computed block independently when the operands are finite.
        const double large = std::numeric_limits<double>::max();
        const auto first_with_output = scalar_system(0.0, 0.0, large, 0.0);
        const auto first_with_feedthrough = scalar_system(0.0, 0.0, 0.0, large);
        const auto second_with_input = scalar_system(0.0, 2.0, 0.0, 0.0);
        const auto second_with_feedthrough = scalar_system(0.0, 0.0, 0.0, 2.0);
        check(throws_invalid([&] { (void)cascade(first_with_output, second_with_input); }),
              "cascade must detect overflow in the state matrix");
        check(throws_invalid([&] { (void)cascade(first_with_feedthrough, second_with_input); }),
              "cascade must detect overflow in the input matrix");
        check(throws_invalid([&] { (void)cascade(first_with_output, second_with_feedthrough); }),
              "cascade must detect overflow in the output matrix");
        check(throws_invalid([&] { (void)cascade(first_with_feedthrough, second_with_feedthrough); }),
              "cascade must detect overflow in direct feedthrough");
        const auto large_discrete = discrete(first_with_feedthrough, 0.125);
        check(throws_invalid([&] { (void)parallel_sum(large_discrete, large_discrete); }),
              "parallel sum must detect overflow in direct feedthrough");
    }
    {
        const ContinuousStateSpace upstream{Matrix::Identity(2, 2), Matrix::Ones(2, 2),
                                             Matrix(0, 2), Matrix(0, 2)};
        const ContinuousStateSpace downstream{Matrix::Identity(3, 3), Matrix(3, 0),
                                               Matrix::Ones(4, 3), Matrix(4, 0)};
        const auto connected = cascade(discrete(upstream, 0.125), discrete(downstream, 0.125));
        matrix_near(connected.A, Matrix::Identity(5, 5), 0.0, "empty cascade internal port A");
        matrix_near(connected.B.topRows(2), upstream.B, 0.0, "empty cascade upstream input");
        matrix_near(connected.B.bottomRows(3), Matrix::Zero(3, 2), 0.0, "empty cascade input B");
        matrix_near(connected.C.leftCols(2), Matrix::Zero(4, 2), 0.0, "empty cascade output C");
        matrix_near(connected.C.rightCols(3), downstream.C, 0.0, "empty cascade downstream output");
        matrix_near(connected.D, Matrix::Zero(4, 2), 0.0, "empty cascade feedthrough");
        near(connected.sample_time, 0.125, 0.0, "empty cascade sample time");
    }
    cascade_product_range();
    scalar_feedback_range();
    independent_diagonal_feedback();
    std::cout << "interconnection checks passed\n";
    return 0;
}
