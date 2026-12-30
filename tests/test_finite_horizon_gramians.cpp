#include <control_library/finite_horizon_gramians.hpp>

#include "../src/gramian_range_kernels.hpp"

#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

using namespace control_library;

namespace {

void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void near(double actual, double expected, double tolerance, const char* message) {
    check(std::isfinite(actual) &&
              std::abs(actual - expected) <= tolerance * std::max(1.0, std::abs(expected)),
          message);
}

Matrix gramian(const Matrix& factor) {
    Matrix value = factor * factor.transpose();
    return value;
}

Eigen::Index tested_rank(const Matrix& factor) {
    if (factor.cols() == 0)
        return 0;
    Eigen::JacobiSVD<Matrix> svd(factor, 0);
    svd.setThreshold(1e-12);
    check(svd.info() == Eigen::Success, "Independent factor SVD");
    return svd.rank();
}

void matrix_near(const Matrix& actual, const Matrix& expected, double tolerance,
                 const char* message) {
    check(actual.rows() == expected.rows() && actual.cols() == expected.cols(), message);
    for (Eigen::Index j = 0; j < actual.cols(); ++j)
        for (Eigen::Index i = 0; i < actual.rows(); ++i)
            near(actual(i, j), expected(i, j), tolerance, message);
}

DiscreteStateSpace scalar(double a, double b, double c) {
    return {Matrix::Constant(1, 1, a), Matrix::Constant(1, 1, b), Matrix::Constant(1, 1, c),
            Matrix::Zero(1, 1), 0.1};
}

void test_scalar_horizons() {
    for (double a : {0.0, 0.5, 1.0, -1.0, 2.0}) {
        const auto model = scalar(a, 2.0, 3.0);
        const auto zero = finite_horizon_gramian_factors(model, 0);
        check(zero.reachability.rows() == 1 && zero.reachability.cols() == 0 &&
                  zero.observability.rows() == 1 && zero.observability.cols() == 0,
              "Zero horizon returns empty roots");
        check(tested_rank(zero.reachability) == 0 && tested_rank(zero.observability) == 0,
              "Zero horizon has zero numerical rank");
        for (std::int64_t steps : {1, 2, 3, 5, 7, 8, 16, 23}) {
            const auto result = finite_horizon_gramian_factors(model, steps);
            const double sum = std::abs(a) == 1.0
                ? static_cast<double>(steps)
                : (1.0 - std::pow(a * a, static_cast<double>(steps))) / (1.0 - a * a);
            near(gramian(result.reachability)(0, 0), 4.0 * sum, 3e-13, "Scalar reachability sum");
            near(gramian(result.observability)(0, 0), 9.0 * sum, 3e-13, "Scalar observability sum");
        }
    }
    const auto model = scalar(1.0, 2.0, 3.0);
    // This would require an infeasible Krylov matrix or a sequential loop.
    for (std::int64_t steps : {std::int64_t{1099511627779}, std::numeric_limits<std::int64_t>::max()}) {
        const auto result = finite_horizon_gramian_factors(model, steps);
        near(gramian(result.reachability)(0, 0) / static_cast<double>(steps), 4.0, 3e-13,
             "Huge integrator reachability");
        near(gramian(result.observability)(0, 0) / static_cast<double>(steps), 9.0, 3e-13,
             "Huge integrator observability");
    }
}

void test_jordan_integrator() {
    const DiscreteStateSpace model{(Matrix(2, 2) << 1.0, 1.0, 0.0, 1.0).finished(),
                                   (Matrix(2, 1) << 0.0, 1.0).finished(),
                                   (Matrix(1, 2) << 1.0, 0.0).finished(),
                                   Matrix::Zero(1, 1), 1.0};
    for (std::int64_t steps : {1, 2, 13, 1000003}) {
        const double N = static_cast<double>(steps);
        const double sum = N * (N - 1.0) / 2.0;
        const double squares = N * (N - 1.0) * (2.0 * N - 1.0) / 6.0;
        const auto roots = finite_horizon_gramian_factors(model, steps);
        matrix_near(gramian(roots.reachability),
                    (Matrix(2, 2) << squares, sum, sum, N).finished(), 2e-12,
                    "Exact Jordan reachability moments");
        matrix_near(gramian(roots.observability),
                    (Matrix(2, 2) << N, sum, sum, squares).finished(), 2e-12,
                    "Exact Jordan observability moments");
        check(tested_rank(roots.reachability) == (steps == 1 ? 1 : 2) &&
                  tested_rank(roots.observability) == (steps == 1 ? 1 : 2),
              "The integrator gains its second reachable/observable direction at two samples");
    }
}

void test_independent_matrix_sums() {
    DiscreteStateSpace model;
    model.A = (Matrix(3, 3) << 0.75, 0.4, -0.1, 0.02, 1.05, 0.13, -0.1, 0.03, 0.9).finished();
    model.B = (Matrix(3, 2) << 1.0, 0.3, -0.2, 0.6, 0.5, 0.1).finished();
    model.C = (Matrix(4, 3) << 0.3, 1.0, 0.2, 1.1, -0.2, 0.5, 0.7, 0.4, -0.3,
               -0.1, 0.2, 0.9).finished();
    model.D = Matrix::Constant(4, 2, 0.4);
    model.sample_time = 0.04;
    const Matrix input = model.B * model.B.transpose(), output = model.C.transpose() * model.C;
    Matrix reach = Matrix::Zero(3, 3), observe = Matrix::Zero(3, 3);
    for (std::int64_t steps = 1; steps <= 45; ++steps) {
        // Independent, straightforward one-step Gramian recurrence.
        reach = model.A * reach * model.A.transpose() + input;
        observe = model.A.transpose() * observe * model.A + output;
        const auto result = finite_horizon_gramian_factors(model, steps);
        check(result.reachability.rows() == 3 && result.reachability.cols() <= 3 &&
                  result.observability.rows() == 3 && result.observability.cols() <= 3,
              "Root widths are bounded by state order");
        matrix_near(gramian(result.reachability), reach, 2e-12, "Independent reachability sum");
        matrix_near(gramian(result.observability), observe, 2e-12, "Independent observability sum");
    }
    const auto before = finite_horizon_gramian_factors(model, 17);
    model.D.setConstant(1e6);
    const auto after = finite_horizon_gramian_factors(model, 17);
    check(before.reachability == after.reachability && before.observability == after.observability,
          "Direct feedthrough does not alter state Gramians");
    model.sample_time = 3.0;
    const auto retimed = finite_horizon_gramian_factors(model, 17);
    check(before.reachability == retimed.reachability && before.observability == retimed.observability,
          "Sample sums do not include a time-step multiplier");
}

void test_rank_deficiency_and_range() {
    const double top = std::numeric_limits<double>::max();
    DiscreteStateSpace empty{Matrix::Constant(1, 1, top), Matrix(1, 0), Matrix(0, 1),
                             Matrix(0, 0), 1.0};
    const auto no_directions = finite_horizon_gramian_factors(empty, std::numeric_limits<std::int64_t>::max());
    check(no_directions.reachability.cols() == 0 && no_directions.observability.cols() == 0,
          "Zero channels avoid irrelevant unstable powers");

    const DiscreteStateSpace disconnected{
        (Matrix(2, 2) << top, 0.0, 0.0, 0.5).finished(),
        (Matrix(2, 1) << 0.0, 1.0).finished(),
        (Matrix(1, 2) << 0.0, 2.0).finished(), Matrix::Zero(1, 1), 1.0};
    const auto partial = finite_horizon_gramian_factors(disconnected, 1000);
    const Matrix wr = gramian(partial.reachability), wo = gramian(partial.observability);
    check(wr.row(0).isZero(0.0) && wo.row(0).isZero(0.0),
          "Disconnected unstable direction is exactly absent");
    near(wr(1, 1), 4.0 / 3.0, 1e-13, "Disconnected scalar reachability");
    near(wo(1, 1), 16.0 / 3.0, 1e-13, "Disconnected scalar observability");

    DiscreteStateSpace rank_one{Matrix::Identity(2, 2),
        (Matrix(2, 3) << 1.0, 2.0, 3.0, 0.0, 0.0, 0.0).finished(),
        (Matrix(2, 2) << 0.0, 1.0, 0.0, 2.0).finished(), Matrix::Zero(2, 3), 1.0};
    const auto rank_roots = finite_horizon_gramian_factors(rank_one, 12345);
    matrix_near(gramian(rank_roots.reachability),
                12345.0 * rank_one.B * rank_one.B.transpose(), 2e-13,
                "Rank-deficient rectangular input root");
    matrix_near(gramian(rank_roots.observability),
                12345.0 * rank_one.C.transpose() * rank_one.C, 2e-13,
                "Rank-deficient output root");
    check(tested_rank(rank_roots.reachability) == 1 &&
              tested_rank(rank_roots.observability) == 1,
          "Independent SVD retains exact rank-one directions without claiming width equals rank");

    // A nilpotent transition has no contributions after the first two samples.
    DiscreteStateSpace nilpotent{
        (Matrix(2, 2) << 0.0, 1.0, 0.0, 0.0).finished(),
        (Matrix(2, 1) << 0.0, 1.0).finished(),
        (Matrix(1, 2) << 1.0, 0.0).finished(), Matrix::Zero(1, 1), 1.0};
    const auto nil = finite_horizon_gramian_factors(nilpotent, std::numeric_limits<std::int64_t>::max());
    matrix_near(gramian(nil.reachability), Matrix::Identity(2, 2), 1e-14,
                "Huge nilpotent reachability horizon");
    matrix_near(gramian(nil.observability), Matrix::Identity(2, 2), 1e-14,
                "Huge nilpotent observability horizon");

    // Opposite individually overflowing products have an exactly zero sum.
    // The true second contribution vanishes while the first remains.
    DiscreteStateSpace cancellation{
        (Matrix(2, 2) << top, -top, 0.0, 0.0).finished(),
        Matrix::Constant(2, 1, 2.0), Matrix(0, 2), Matrix(0, 1), 1.0};
    const auto cancelled = finite_horizon_gramian_factors(cancellation, 2);
    matrix_near(gramian(cancelled.reachability), Matrix::Constant(2, 2, 4.0), 0.0,
                "Exact recovery of cancelling overflowing matrix products");

    // A dense Gramian would overflow or underflow in these units. Its robust
    // square roots remain representable and the row equilibration keeps both.
    DiscreteStateSpace mixed{Matrix::Identity(2, 2),
         (Vector(2) << 0x1p600, 0x1p-600).finished().asDiagonal(),
         (Vector(2) << 0x1p-600, 0x1p600).finished().asDiagonal(), Matrix::Zero(2, 2), 1.0};
    const std::int64_t steps = 1073741824 + 1;
    const double expected = std::sqrt(static_cast<double>(steps));
    const auto roots = finite_horizon_gramian_factors(mixed, steps);
    near(roots.reachability.row(0).stableNorm() / 0x1p600, expected, 3e-13,
         "Large-unit reachability square root");
    near(roots.reachability.row(1).stableNorm() / 0x1p-600, expected, 3e-13,
         "Small-unit reachability square root");
    near(roots.observability.row(0).stableNorm() / 0x1p-600, expected, 3e-13,
         "Small-unit observability square root");
    near(roots.observability.row(1).stableNorm() / 0x1p600, expected, 3e-13,
         "Large-unit observability square root");

    // A^2 cannot be represented, but a horizon of two does not need A^2.
    const auto short_result = finite_horizon_gramian_factors(scalar(0x1p700, 0x1p-700, 0), 2);
    near(short_result.reachability.norm(), 1.0, 3e-14, "No unnecessary final transition square");
    try {
        (void)finite_horizon_gramian_factors(scalar(0x1p700, 1.0, 1.0), 3);
        check(false, "An unrepresentable finite-horizon factor must fail");
    } catch (const std::overflow_error&) {
    }
    try {
        (void)finite_horizon_gramian_factors(scalar(1, 1, 1), -1);
        check(false, "A negative horizon must be rejected");
    } catch (const std::invalid_argument&) {
    }
    empty.sample_time = 0;
    try {
        (void)finite_horizon_gramian_factors(empty, 0);
        check(false, "Validate the model even for a zero horizon");
    } catch (const std::invalid_argument&) {
    }
}

void test_extended_power_pure_delay() {
    // Exact three-state delay with reciprocal state scaling. A^2 has its
    // only nonzero entry at 2^+-1200, outside binary64, but A^2 B and C A^2
    // are both represented in the state coordinates.
    for (int exponent : {-600,600}) {
        const double scale=std::scalbn(1.0,exponent), inverse=std::scalbn(1.0,-exponent);
        DiscreteStateSpace model{Matrix::Zero(3,3),Matrix::Zero(3,1),Matrix::Zero(1,3),Matrix::Zero(1,1),1.0};
        model.A.diagonal(1).setConstant(scale);
        model.B(2,0)=model.C(0,0)=inverse;
        for (std::int64_t horizon : {std::int64_t{1},std::int64_t{2},std::int64_t{3},std::int64_t{4},
                                     std::int64_t{9},std::numeric_limits<std::int64_t>::max()}) {
            auto roots=finite_horizon_gramian_factors(model,horizon);
            roots.reachability.row(0)*=inverse; roots.reachability.row(2)*=scale;
            roots.observability.row(0)*=scale; roots.observability.row(2)*=inverse;
            Matrix reach=Matrix::Zero(3,3),observe=reach;
            reach.diagonal()<<static_cast<double>(horizon>=3),static_cast<double>(horizon>=2),1.0;
            observe.diagonal()<<1.0,static_cast<double>(horizon>=2),static_cast<double>(horizon>=3);
            matrix_near(gramian(roots.reachability),reach,1e-14,"Scaled pure delay reachability");
            matrix_near(gramian(roots.observability),observe,1e-14,"Scaled pure delay observability");
            check(roots.reachability.cols()<=3 && roots.observability.cols()<=3,
                  "Scaled delay remains a bounded thin-root calculation");
        }
        // Correlated multiport case in the same extreme state coordinates.
        // Independent recurrence in well-scaled reference coordinates.
        Matrix a=Matrix::Zero(3,3),b(3,2),c(2,3);
        a.diagonal(1).setOnes();
        b<<1,0.5,-0.25,1.5,0.75,-1.0;
        c<<0.5,1.0,-0.25,1.0,-0.75,0.5;
        Matrix S=Matrix::Identity(3,3), Si=S;
        S.diagonal()<<scale,1,inverse; Si.diagonal()<<inverse,1,scale;
        model.B=S*b; model.C=c*Si; model.D=Matrix::Zero(2,2);
        Matrix wr=Matrix::Zero(3,3),wo=wr;
        for (std::int64_t horizon=1; horizon<=9; ++horizon) {
            wr=(a*wr*a.transpose()+b*b.transpose()).eval();
            wo=(a.transpose()*wo*a+c.transpose()*c).eval();
            const auto roots=finite_horizon_gramian_factors(model,horizon);
            matrix_near(gramian(Si*roots.reachability),wr,2e-13,"Correlated scaled delay reachability");
            matrix_near(gramian(S*roots.observability),wo,2e-13,"Correlated scaled delay observability");
        }
    }
}

void test_range_safe_propagation_and_compression() {
    // Two half-denormal products add to one represented denormal.
    const double d=std::numeric_limits<double>::denorm_min();
    DiscreteStateSpace half{(Matrix(2,2)<<0.5,0.5,0,0).finished(),
        Matrix::Constant(2,1,d),Matrix(0,2),Matrix(0,1),1.0};
    const auto sum=finite_horizon_gramian_factors(half,2);
    check(sum.reachability.cols()==2 && sum.reachability(0,1)==d && sum.reachability(1,1)==0.0,
          "Subnormal products sum to a represented propagated root");

    // Every ordinary product fits, but rounded products can cancel to zero.
    // The true binary64-input dot is 2^(400-104), not zero.
    const double scale=0x1p400,a=1.0+0x1p-52,c=-(1.0+0x1p-51);
    DiscreteStateSpace cancellation{(Matrix(2,2)<<scale*a,scale,0,0).finished(),
        (Matrix(2,1)<<a,c).finished(),Matrix(0,2),Matrix(0,1),1.0};
    const auto image=finite_horizon_gramian_factors(cancellation,2);
    check(image.reachability.cols()==2 && image.reachability(0,1)==0x1p296 &&
              image.reachability(1,1)==0.0,"Rounded all-zero root product must be rechecked");

    // QR needs a sine near 2^-1200; its product with a 2^600 entry is
    // represented and gives a unit cross covariance without forming hugely
    // scaled square Gramians. Reuse the same protected Givens kernel as BT.
    DiscreteStateSpace rotation{Matrix::Zero(2,2),Matrix::Zero(2,3),Matrix(0,2),Matrix(0,3),1.0};
    rotation.B(0,0)=0x1p600; rotation.B(0,1)=0x1p-600; rotation.B(1,1)=0x1p600;
    const auto root=finite_horizon_gramian_factors(rotation,1).reachability;
    check(std::abs(root(0,0))==0x1p600 && std::abs(root(1,0))==0x1p-600 &&
              root(0,0)*root(1,0)==1.0,"Tiny Givens rotation preserves cross-root coefficient");

    // The signed 64-bit maximum horizon must not overflow an implementation
    // exponent merely because an already tiny stable power is squared again.
    const auto long_tail=finite_horizon_gramian_factors(scalar(0x1p-600,0x1p600,0x1p-600),
                                                     std::numeric_limits<std::int64_t>::max());
    near(long_tail.reachability.stableNorm()/0x1p600,1.0,1e-14,"Maximum horizon decayed root");
    near(long_tail.observability.stableNorm()/0x1p-600,1.0,1e-14,"Maximum horizon decayed dual root");

    // An integrator alongside a very rapidly decaying mode prevents a global
    // zero-power cutoff. The individual binary exponent of the fast mode at
    // this horizon exceeds the signed 64-bit exponent range; it must not
    // cause a failure of otherwise representable finite Gramians.
    DiscreteStateSpace mixed{Matrix::Identity(2,2),Matrix::Identity(2,2),Matrix::Identity(2,2),Matrix::Zero(2,2),1.0};
    const auto maximum=std::numeric_limits<std::int64_t>::max();
    const double N=static_cast<double>(maximum);
    mixed.A(1,1)=0x1p-600;
    const auto diagonal=finite_horizon_gramian_factors(mixed,maximum);
    near(diagonal.reachability.row(0).stableNorm()/std::sqrt(N),1.0,2e-13,"Huge mixed integrator root");
    near(diagonal.reachability.row(1).stableNorm(),1.0,2e-13,"Huge mixed fast root");
    near(diagonal.observability.row(0).stableNorm()/std::sqrt(N),1.0,2e-13,"Huge mixed integrator dual root");
    near(diagonal.observability.row(1).stableNorm(),1.0,2e-13,"Huge mixed fast dual root");

    // Coupling makes a dot contain both ordinary and astronomically tiny
    // powers. The lower exponent band is insignificant to a nonzero leading
    // bin, rather than a reason to reject the whole horizon. For A=[1,1;0,t],
    // h_k=(1-t^k)/(1-t); for our tiny t, h_k=1 to binary64 precision for k>=1.
    mixed.A(0,1)=1.0;
    const auto coupled=finite_horizon_gramian_factors(mixed,maximum);
    const Matrix reach=gramian(coupled.reachability),observe=gramian(coupled.observability);
    near(reach(0,0)/N,2.0,4e-13,"Huge connected integrator reachability sum");
    near(reach(1,1),1.0,4e-13,"Huge connected fast reachability sum");
    near(observe(0,0)/N,1.0,4e-13,"Huge connected observability sum 00");
    near(observe(0,1)/N,1.0,4e-13,"Huge connected observability sum 01");
    near(observe(1,1)/N,1.0,4e-13,"Huge connected observability sum 11");
}

void test_exact_periodic_transition_shortcuts() {
    const auto maximum=std::numeric_limits<std::int64_t>::max();
    // Quarter-turn oscillator: A^2=-I is computed exactly, and each two
    // consecutive contributions sum to ||input||^2 I (similarly output).
    DiscreteStateSpace rotate{(Matrix(2,2)<<0,-1,1,0).finished(),
        (Matrix(2,1)<<1,2).finished(),(Matrix(1,2)<<3,-4).finished(),Matrix::Zero(1,1),1.0};
    for (std::int64_t N : {std::int64_t{1},std::int64_t{2},std::int64_t{3},std::int64_t{7},maximum}) {
        const auto result=finite_horizon_gramian_factors(rotate,N);
        Matrix wr=5.0*static_cast<double>(N/2)*Matrix::Identity(2,2);
        Matrix wo=25.0*static_cast<double>(N/2)*Matrix::Identity(2,2);
        if (N%2) {wr+=rotate.B*rotate.B.transpose();wo+=rotate.C.transpose()*rotate.C;}
        // At the maximum horizon, an O(1) odd-prefix cross term is far
        // smaller than one ulp of the O(N) total Gramian norm. Check the
        // normalized covariance there, not a componentwise absolute claim
        // unsupported by a finite precision square-root decomposition.
        const double comparison_scale=N==maximum ? static_cast<double>(N) : 1.0;
        matrix_near(gramian(result.reachability)/comparison_scale,wr/comparison_scale,4e-13,
                    "Exact period-two covariance root repetition");
        matrix_near(gramian(result.observability)/comparison_scale,wo/comparison_scale,4e-13,
                    "Exact period-two covariance dual repetition");
    }
    // A three-cycle never reaches +/-I by squaring powers of two. This
    // checks exact row and transposed-row permutations against independent
    // residue counts, including the largest signed 64-bit horizon.
    DiscreteStateSpace cycle{(Matrix(3,3)<<0,0,1,1,0,0,0,1,0).finished(),
        (Matrix(3,2)<<1,0.5,-0.25,1.5,0.75,-1.0).finished(),
        (Matrix(2,3)<<0.5,1.0,-0.25,1.0,-0.75,0.5).finished(),Matrix::Zero(2,2),1.0};
    for (std::int64_t N : {std::int64_t{7},std::int64_t{16},maximum}) {
        Matrix wr=Matrix::Zero(3,3),wo=wr, power=Matrix::Identity(3,3);
        for (int k=0;k<3;++k) {
            const double count=static_cast<double>(N/3+(k<N%3 ? 1:0));
            const Matrix rb=power*cycle.B,oc=cycle.C*power;
            wr+=count*rb*rb.transpose();wo+=count*oc.transpose()*oc;
            power=(power*cycle.A).eval();
        }
        const auto roots=finite_horizon_gramian_factors(cycle,N);
        matrix_near(gramian(roots.reachability),wr,4e-13,"Exact three-cycle reachability residues");
        matrix_near(gramian(roots.observability),wo,4e-13,"Exact three-cycle observability residues");
    }
    // The shortcut must never treat an approximately equal transition as I.
    const double delta=0x1p-20;
    DiscreteStateSpace near_identity{(Matrix(2,2)<<1,delta,0,1).finished(),
        (Matrix(2,1)<<0,1).finished(),(Matrix(1,2)<<1,0).finished(),Matrix::Zero(1,1),1.0};
    const std::int64_t horizon=1048576;
    const double N=static_cast<double>(horizon),linear=N*(N-1)/2,
                 quadratic=N*(N-1)*(2*N-1)/6;
    const auto actual=finite_horizon_gramian_factors(near_identity,horizon);
    matrix_near(gramian(actual.reachability),(Matrix(2,2)<<delta*delta*quadratic,delta*linear,delta*linear,N).finished(),
                2e-12,"Near-identity is not an exact signed permutation");
    matrix_near(gramian(actual.observability),(Matrix(2,2)<<N,delta*linear,delta*linear,delta*delta*quadratic).finished(),
                2e-12,"Near-identity dual is not an exact signed permutation");
}

void test_common_exponent_power_accuracy() {
    using namespace control_library::detail::gramian;
    // Uniform exceptional powers admit an ordinary mantissa product, but
    // exact cancelling entries stay zero and propagation restores the
    // physical units only after the finite mantissa result is obtained.
    for (int exponent : {-600,600}) {
        const double scale=std::scalbn(1.0,exponent);
        Matrix p(2,2); p<<scale,scale,scale,-scale;
        const auto squared=ExtendedPower(p).square();
        const Matrix result=squared.propagate(std::scalbn(1.0,-exponent)*Matrix::Identity(2,2),false);
        const Matrix expected=std::scalbn(1.0,exponent+1)*Matrix::Identity(2,2);
        check(result==expected,"Common-exponent exceptional square preserves exact cancelled entries");
    }
    // A normalized root column can temporarily lose its tiny entry while
    // the two huge terms cancel. The original signed exact dot equals one.
    const double h=0x1p600;
    DiscreteStateSpace cancellation{(Matrix(3,3)<<h,h,h,0,0,0,0,0,0).finished(),
        (Matrix(3,1)<<h,-h,0x1p-600).finished(),Matrix(0,3),Matrix(0,1),1.0};
    const auto physical=finite_horizon_gramian_factors(cancellation,2);
    check(physical.reachability.cols()==2 && physical.reachability(0,1)==1.0 &&
          physical.reachability(1,1)==0.0 && physical.reachability(2,1)==0.0,
          "Common-exponent propagation restores tiny surviving cancelled term");
    // A temporarily unrepresentable normalized product may restore to an
    // ordinary physical magnitude even without cancellation.
    Matrix p=Matrix::Zero(2,2); p.diagonal()<<0x1p600,0x1p100;
    const Matrix x=(Matrix(2,1)<<0x1p300,0x1p-900).finished();
    const Matrix y=ExtendedPower(p).propagate(x,false);
    check(y(0,0)==0x1p900 && y(1,0)==0x1p-800,"Temporary normalized underflow cannot erase physical root");
    // Two rounded individual subnormal products need not sum to the
    // correctly rounded orthogonal result. With a=b=1, c=z=1/sqrt(2),
    // sqrt(2)*d rounds to d, not 2*d; cancellation is exact on the other
    // output. Check both signs and the corresponding triangular entries.
    const double d=std::numeric_limits<double>::denorm_min();
    for (double sign : {1.0,-1.0}) {
        Matrix rows(2,2); rows<<1.0,d,1.0,sign*d;
        Matrix factor=givens_root(rows);
        check(factor(0,0)==std::sqrt(2.0) &&
              factor(1,0)==(sign>0 ? d : 0.0) &&
              factor(1,1)==(sign>0 ? 0.0 : -d),
              "Power-lifted Givens sums before rounding physical subnormal results");
    }
    // Safe-zero restoration must not catch the adjacent half-quantum ties
    // that can aggregate into a physically represented denormal.
    Matrix tiny(2,2); tiny<<0x1p-800,0x1p-800,0,0;
    auto power=ExtendedPower(tiny);
    check(power.propagate(Matrix::Constant(2,1,0x1p-600),false).isZero(0.0) &&
          power.propagate(Matrix::Constant(2,1,0x1p-275),false)(0,0)==d,
          "Common-exponent restoration distinguishes zero tail from summed half-denormals");

}

void test_shared_wide_power_cancellation() {
    // Direct private-kernel check: the exact high exponent terms cancel;
    // the lower term is one, even when the exponent gap itself exceeds
    // int64_t. A dominant-range shortcut must not discard that term.
    using namespace control_library::detail::gramian;
    WideExponent huge=600;
    for (int bit=0;bit<62;++bit)
        huge=huge+huge;
    const WideExponent tiny=WideExponent{}-huge;
    check(huge+tiny==WideExponent{},"Portable signed exponent limbs cancel exactly");
    const PowerValue left[3]={{0.5,huge},{-0.5,huge},{0.5,1}};
    const auto cancelled=scaled_power_dot(3,[&](Eigen::Index k){return left[k];},
                                             [](Eigen::Index){return PowerValue{0.5,1};});
    check(represented_value(cancelled)==1.0,"Exact high band cancellation retains distant ordinary sum");
    const PowerValue separated[2]={{0.5,1},{0.5,tiny}};
    const auto dominant=scaled_power_dot(2,[&](Eigen::Index k){return separated[k];},
                                            [](Eigen::Index){return PowerValue{0.5,1};});
    check(represented_value(dominant)==1.0,"Provably below-roundoff separate band does not reject dot");
}

} // namespace

int main() try {
    test_scalar_horizons();
    test_jordan_integrator();
    test_independent_matrix_sums();
    test_rank_deficiency_and_range();
    test_extended_power_pure_delay();
    test_range_safe_propagation_and_compression();
    test_shared_wide_power_cancellation();
    test_common_exponent_power_accuracy();
    test_exact_periodic_transition_shortcuts();
} catch (const std::exception& error) {
    std::fprintf(stderr, "Finite-horizon Gramian test failure: %s\n", error.what());
    return 1;
}
