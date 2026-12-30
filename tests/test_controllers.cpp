#include <control_library/controllers.hpp>

#include "../src/pole_balancing.hpp"

#include <cmath>
#include <complex>
#include <vector>
#include <iostream>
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

void test_pid_derivative_range() {
    PidOptions options;
    options.kd = 0x1p60;
    options.sample_time = 1.0;
    options.derivative_filter_time_constant = 0x1p60;
    SampledPid slow_filter(options);
    near(slow_filter.step(0.0, 0.0), 0.0, 0.0, "Slow PID starts at zero derivative");
    near(slow_filter.step(1.0, 1.0), -1.0, 0.0, "Retain the slow filter's small input weight");
    near(slow_filter.derivative_state(), 0x1p-60, 0.0, "Slow PID derivative state");

    options.kd = 1.0;
    options.sample_time = options.derivative_filter_time_constant = 0x1p1023;
    SampledPid large_periods(options);
    (void)large_periods.step(0.0, 0.0);
    near(large_periods.step(0x1p1023, 0x1p1023), -0.5, 0.0,
         "PID filter weights with an unrepresentable sum of periods");

    options.sample_time = 0x1p-1000;
    options.derivative_filter_time_constant = 1.0;
    SampledPid large_raw_rate(options);
    (void)large_raw_rate.step(0.0, 0.0);
    near(large_raw_rate.step(0x1p30, 0x1p30), -0x1p30, 0.0,
         "The filtered rate is representable when the unfiltered rate overflows");

    options.sample_time = 0x1p1023;
    options.derivative_filter_time_constant = 0.0;
    SampledPid large_difference(options);
    large_difference.reset(0.0, 1.0);
    near(large_difference.step(-0x1p1023, -0x1p1023), 0.0, 0.0,
         "The first measurement seeds the derivative after reset");
    near(large_difference.step(0x1p1023, 0x1p1023), -2.0, 0.0,
         "The divided measurement difference remains finite");
}

void test_pid_transaction_and_range() {
    // The true trapezoid is finite although adding the two errors overflows.
    PidOptions options;
    options.kp = 0x1p-1022;
    options.sample_time = 0.5;
    options.minimum_output = -10.0;
    options.maximum_output = 10.0;
    SampledPid large_error(options);
    near(large_error.step(0x1p1023, 0.0), 2.0, 0.0,
         "Overflow in error sum must not select the opposite saturation limit");
    near(large_error.integral_state(), 0x1p1022, 0.0,
         "Finite trapezoid survives unrepresentable error sum");

    options = PidOptions{};
    options.ki = 1.0;
    options.sample_time = std::numeric_limits<double>::denorm_min();
    SampledPid smallest_period(options);
    near(smallest_period.step(0x1p1000, 0.0), 0x1p-74, 0.0,
         "Halving a subnormal sample time must not erase a finite trapezoid");
    near(smallest_period.integral_state(), 0x1p-74, 0.0,
         "Small-period integral in original units");

    // A half-subnormal trapezoid rounds to zero on its own but changes
    // a previously accumulated odd subnormal by one representable unit.
    const double tiny = std::numeric_limits<double>::denorm_min();
    options.sample_time = 1.0;
    SampledPid subnormal_memory(options);
    subnormal_memory.reset(tiny);
    near(subnormal_memory.step(0.0,0.0),tiny,0.0,"Seed odd subnormal memory");
    near(subnormal_memory.step(tiny,0.0),2.0*tiny,0.0,
         "Keep half-subnormal increment until adding original integral");

    // Each half-subnormal P and I product rounds to zero independently.
    // Their sum is one representable subnormal command.
    options.kp = options.ki = tiny;
    SampledPid tiny_command(options);
    near(tiny_command.step(0.5,0.0),tiny,0.0,
         "Combine tiny command products before rounding them away");

    // The increment alone exceeds binary64 but its sum with prior memory
    // is representable. Keep exact dyadic products until the final sum.
    options = PidOptions{};
    options.ki = 0x1p-1022;
    options.sample_time = 2.0;
    SampledPid recovered_integral(options);
    recovered_integral.reset(-0x1p1023);
    near(recovered_integral.step(0x1p1023, 0.0), 2.0, 0.0,
         "Integral update retains representable cancellation");
    near(recovered_integral.integral_state(), 0x1p1023, 0.0,
         "Integral state after cancellation of an oversized increment");

    // The P and I products are +2^1200 and -2^1200, while their exact sum
    // is zero; a finite derivative term must still contribute to the command.
    options = PidOptions{};
    options.kp = options.ki = 0x1p600;
    options.kd = 3.0;
    options.sample_time = 0x1p-600;
    options.minimum_output = -10.0;
    options.maximum_output = 10.0;
    SampledPid cancelling_products(options);
    cancelling_products.reset(-0x1p600);
    near(cancelling_products.step(0x1p600, 0.0), 0.0, 0.0,
         "Opposing overflowing command terms cancel before saturation");
    near(cancelling_products.step(0x1p600, 0x1p-600), -3.0, 0.0,
         "Finite derivative contribution survives oversized P/I cancellation");
    near(cancelling_products.derivative_state(), 1.0, 0.0,
         "Measurement derivative remains consistent");

    // The exact unclamped command may exceed the numeric range, but a
    // finite configured bound still provides a valid command and latch.
    options = PidOptions{};
    options.kp = 0x1p1023;
    options.ki = 1.0;
    options.sample_time = 0.5;
    options.minimum_output = -1.0;
    options.maximum_output = 1.0;
    SampledPid limited(options);
    near(limited.step(2.0,0.0),1.0,0.0,"Representable finite clamp of oversized command");
    near(limited.step(2.0,0.0),1.0,0.0,"Oversized command keeps outward saturation latch");
    near(limited.integral_state(),1.0,0.0,"Anti-windup memory remains finite");

    // Do not reject an unrepresentable *rejected* integral increment.
    options = PidOptions{};
    options.ki = 1.0;
    options.sample_time = 4.0;
    options.minimum_output = -1.0;
    options.maximum_output = 1.0;
    SampledPid outward(options);
    near(outward.step(1.0,0.0),1.0,0.0,"Seed outward saturation");
    near(outward.step(0x1p1023,0.0),1.0,0.0,"Reject enormous outward trapezoid without failure");
    near(outward.integral_state(),4.0,0.0,"Exceptional anti-windup keeps the original memory");

    const auto rejects = [](SampledPid& pid, double r, double y) {
        bool failed = false;
        try { (void)pid.step(r,y); }
        catch (const std::overflow_error&) { failed = true; }
        check(failed,"Unrepresentable sample must fail explicitly");
    };
    const auto same = [](SampledPid& failed, SampledPid& reference, double r, double y) {
        check(failed.step(r,y) == reference.step(r,y) &&
                  failed.integral_state() == reference.integral_state() &&
                  failed.derivative_state() == reference.derivative_state(),
              "Failed PID sample must leave all history unchanged");
    };
    // Error overflow on the first sample must not seed the measurement history.
    options = PidOptions{};
    options.kp = options.kd = 1.0;
    options.sample_time = 1.0;
    SampledPid initial_failure(options), initial_reference(options);
    rejects(initial_failure,0x1p1023,-0x1p1023);
    same(initial_failure,initial_reference,2.0,1.0);
    same(initial_failure,initial_reference,3.0,2.0);

    // A failed sample must also keep a previously latched saturation state.
    options.ki = 1.0;
    options.minimum_output = -1.0;
    options.maximum_output = 1.0;
    SampledPid saturated_failure(options), saturated_reference(options);
    same(saturated_failure,saturated_reference,2.0,0.0);
    rejects(saturated_failure,0x1p1023,-0x1p1023);
    same(saturated_failure,saturated_reference,2.0,0.0);
    near(saturated_failure.integral_state(),2.0,0.0,"Failed sample preserves saturation latch");

    options = PidOptions{};
    options.kp = options.kd = 1.0;
    // A genuinely nonrepresentable derivative with finite supplied inputs.
    options.sample_time = 0x1p-1000;
    SampledPid derivative_failure(options), derivative_reference(options);
    same(derivative_failure,derivative_reference,0.0,0.0);
    rejects(derivative_failure,0x1p100,0x1p100);
    same(derivative_failure,derivative_reference,0x1p-1000,0x1p-1000);

    // The integral state is an exposed part of the controller contract even
    // when Ki=0. Do not retain infinity and then silently saturate a NaN.
    options = PidOptions{};
    options.kp = 1.0;
    options.sample_time = 4.0;
    SampledPid integral_failure(options), integral_reference(options);
    same(integral_failure,integral_reference,0.0,0.0);
    rejects(integral_failure,0x1p1023,0.0);
    same(integral_failure,integral_reference,1.0,0.0);

    // No finite saturation limit exists for this out-of-range command.
    options = PidOptions{};
    options.kp = 0x1p1023;
    options.sample_time = 0.5;
    SampledPid command_failure(options), command_reference(options);
    rejects(command_failure,2.0,0.0);
    same(command_failure,command_reference,0.0,0.0);
}

void test_pid_asymmetric_error_reversal() {
    // All values are exactly representable. Exercise both limits and both gain signs.
    for (double ki : {-1.0, 1.0}) {
        for (double sign : {-1.0, 1.0}) {
            PidOptions options;
            options.ki = ki;
            options.sample_time = 1.0;
            options.minimum_output = -1.0;
            options.maximum_output = 1.0;
            SampledPid pid(options);
            near(pid.step(sign * 4.0, 0.0), ki * sign, 0.0, "Saturate on first sample");
            (void)pid.step(-sign, 0.0);
            near(pid.integral_state(), sign * 4.0, 0.0,
                 "Reject outward trapezoid despite inward current error");
            // Opposite case: the integral starts outside the limit, but the
            // previous error dominates and the new trapezoid points inward.
            pid.reset(sign * 8.0);
            near(pid.step(-sign * 4.0, 0.0), ki * sign, 0.0, "Saturate after reset");
            (void)pid.step(sign, 0.0);
            near(pid.integral_state(), sign * 2.5, 0.0,
                 "Accept inward trapezoid despite outward current error");
        }
    }
}

void test_mrac_held_input_range() {
    MracOptions options;
    options.feedback_adaptation_rate = 0.0;
    options.feedforward_adaptation_rate = 0.0;
    options.reference_pole = -0x1p-1022;
    for (double period : {0x1p-54, 0x1.8p-52}) {
        options.sample_time = period;
        FirstOrderMrac controller(options);
        const auto initial = controller.step(0.0, 1.0);
        const auto next = controller.step(0.0, 1.0);
        near(initial.reference_state, 0.0, 0.0, "MRAC observes the pre-update reference");
        near(next.reference_state, period, 0.0, "Held-input integral near a zero pole step");
    }

    options.reference_pole = -0x1p1023;
    options.sample_time = 2.0;
    FirstOrderMrac fast_decay(options);
    fast_decay.reset(1.0);
    near(fast_decay.step(0.0, 1.0).reference_state, 1.0, 0.0, "Fast MRAC reset state");
    near(fast_decay.reference_state(), 0x1p-1023, 0.0,
         "Held-input integral when the negative pole step overflows");

    options.reference_pole = -0x1p-1022;
    options.sample_time = 0x1p1023;
    options.reference_input_gain = -8.0;
    FirstOrderMrac large_coefficient(options);
    (void)large_coefficient.step(0.0, 0x1p-4);
    near(large_coefficient.reference_state() / 0x1p1021, std::expm1(-2.0), 2e-15,
         "A small held input scales the large reference coefficient into range");

    options.reference_pole = -0x1p-54;
    options.sample_time = 0x1p-1022;
    options.reference_input_gain = 0x1p-100;
    FirstOrderMrac small_coefficient(options);
    (void)small_coefficient.step(0.0, 0x1p100);
    near(small_coefficient.reference_state(), 0x1p-1022, 0.0,
         "A large held input scales the tiny reference coefficient into range");
}

void test_pole_balancing_range() {
    // The full binary64 range: a safe similarity rescales both an enormous
    // normal value and a subnormal value without changing their product.
    constexpr double large = 0x1p1023, small = 0x1p-1023;
    Matrix a(2, 2);
    a << 0.0, large, small, 0.0;
    Matrix expected(2, 2);
    expected << 0.0, 1.0, 1.0, 0.0;
    check(detail::balanced_pole_matrix(a) == expected,
          "Extreme reversible similarity preserves the two-state spectrum");

    // If a later candidate would round away even one nonzero entry, return
    // the original matrix, including all earlier unmodified entries.
    Matrix unsafe = Matrix::Zero(5, 5);
    unsafe.topLeftCorner(2, 2) = a;
    unsafe.block(2, 2, 2, 2) = a;
    unsafe(2, 4) = std::numeric_limits<double>::denorm_min();
    unsafe(4, 4) = 3.0;
    const Matrix result = detail::balanced_pole_matrix(unsafe);
    check(result.allFinite() && result == unsafe &&
              result(2, 4) == std::numeric_limits<double>::denorm_min(),
          "Unsafe dyadic scaling falls back without erasing any subnormal entry");

    // Nonzero gain cancellation is not needed: A^2=I exactly and the desired
    // polynomial is z^2-1. Thus the original closed-loop eigenvalues are
    // analytically +1 and -1 even at extreme finite coordinate scaling.
    Matrix b = Matrix::Zero(2, 1);
    b(0, 0) = 1.0;
    ComplexVector poles(2);
    poles << -1.0, 1.0;
    const auto placement = pole_place_siso(a, b, poles, 0.0);
    check(placement.complete() && placement.K.isZero(0.0) &&
              placement.pole_error < 1e-12,
          "Extreme finite closed-loop spectrum must remain accurate");
}

void test_conjugate_pole_multisets() {
    // The nilpotent shift with B=e_n has an orthogonal (reversed identity)
    // controllability matrix. K stores the reversed monic characteristic
    // coefficients exactly in this realization. The roots are separated
    // and moderate, but the canonical closed-loop matrix has entries on
    // very different scales.
    for (const int n : {8, 10, 12}) {
        Matrix a = Matrix::Zero(n, n), b = Matrix::Zero(n, 1);
        a.diagonal(1).setOnes();
        b(n - 1, 0) = 1.0;
        ComplexVector grouped(n), adjacent(n);
        for (int i = 0; i < n / 2; ++i) {
            grouped(i) = Complex(-1.3 - 0.8 * i, 9.7 + 3.1 * i);
            grouped(i + n / 2) = std::conj(grouped(i));
            adjacent(2 * i) = grouped(i);
            adjacent(2 * i + 1) = grouped(i + n / 2);
        }
        ComplexVector reversed = grouped.reverse();
        // Independent, direct complex polynomial product as a gain oracle.
        // On platforms where long double == double, the looser relative
        // comparison still allows rounding of these many-term products.
        using WideComplex = std::complex<long double>;
        std::vector<WideComplex> expected{WideComplex(1.0L, 0.0L)};
        for (const auto& pole : grouped) {
            std::vector<WideComplex> next(expected.size() + 1, WideComplex{});
            const WideComplex z(pole.real(), pole.imag());
            for (std::size_t j = 0; j < expected.size(); ++j) {
                next[j] += expected[j];
                next[j + 1] -= expected[j] * z;
            }
            expected.swap(next);
        }
        Matrix canonical_gain;
        for (const auto* wanted : {&grouped, &adjacent, &reversed}) {
            const auto result = pole_place_siso(a, b, *wanted);
            check(result.complete() && result.controllability_rank == n,
                  "All permutations of exact conjugate poles must be accepted");
            for (int j = 0; j < n; ++j) {
                const double coefficient = static_cast<double>(expected[n - j].real());
                near(result.K(0, j) / coefficient, 1.0, 5e-14,
                     "Assigned canonical gain against direct polynomial product");
            }
            // Distinct target disks: every achieved root must match exactly
            // one requested root. Check independently of the reported metric.
            for (const auto& target : grouped) {
                int matched = 0;
                for (const auto& pole : result.poles)
                    if (std::abs(pole - target) < 1e-7)
                        ++matched;
                check(matched == 1, "Closed-loop eigenspectrum is accurate after balancing");
            }
            check(result.pole_error < 1e-7, "Accurate reported pole discrepancy");
            if (canonical_gain.size() == 0)
                canonical_gain = result.K;
            else
                check(result.K == canonical_gain, "Gain is independent of root ordering");
        }
        bool rejected = false;
        try {
            auto invalid = grouped;
            invalid(n - 1) = grouped(0); // multiplicities no longer agree
            (void)pole_place_siso(a, b, invalid);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected, "Unpaired complex multiplicity must still be rejected");
    }
}

void test_sliding_mode_range() {
    constexpr double large = 0x1p1023;
    const auto command = first_order_sliding_mode({2.0, 1.0, 0.0}, 0.0, large, 0.0, 0.0, large);
    near(command.surface, large, 0.0, "Large sliding surface");
    near(command.control, -large, 0.0, "Fused acceleration correction remains finite");

    const auto surface = first_order_sliding_mode({2.0, 1.0, 0.0}, large, -large, 0.0, 0.0, -large);
    near(surface.surface, large, 0.0, "Fused surface product and velocity cancellation");
    near(surface.control, large, 0.0, "Fused correction after recovering the surface");

    const auto regrouped = first_order_sliding_mode({1.0, large, 0.0}, 0x1.8p1023,
                                                     -large, 0.0, 0.0, large);
    near(regrouped.surface, 0x1p1022, 0.0, "Positive surface determines switching sign");
    near(regrouped.control, large, 0.0, "Cancel the acceleration and switching contributions");

    const auto out_of_range = first_order_sliding_mode({2.0, 1.0, 0.0}, 0.0, large, 0.0, 0.0, 0.0);
    check(std::isinf(out_of_range.control) && std::signbit(out_of_range.control),
          "A truly unrepresentable command retains its negative overflow");
}
} // namespace

int main() {
    {
        const Matrix a = Matrix::Constant(1, 1, 1.0);
        const Matrix b = Matrix::Constant(1, 1, 2.0);
        const ComplexVector desired = ComplexVector::Constant(1, Complex(-3.0, 0.0));
        const auto result = pole_place_siso(a, b, desired);
        check(result.complete() && result.controllability_rank == 1, "Scalar controllability");
        near(result.K(0, 0), 2.0, 1e-14, "One-state feedback gain");
    }
    {
        Matrix A(2, 2), B(2, 1);
        A << 0.0, 1.0, -2.0, -3.0;
        B << 0.0, 1.0;
        ComplexVector poles(2);
        poles << Complex(-4.0, 0.0), Complex(-5.0, 0.0);
        const auto result = pole_place_siso(A, B, poles);
        check(result.complete(), "controllable pole placement should succeed");
        check(result.controllability_rank == 2, "controllability rank should be two");
        near(result.K(0, 0), 18.0, 1e-10, "Ackermann first gain");
        near(result.K(0, 1), 6.0, 1e-10, "Ackermann second gain");
        check(result.pole_error < 1e-9, "closed-loop poles should match the request");
        ComplexVector complex_poles(2);
        complex_poles << Complex(-1.0, 2.0), Complex(-1.0, -2.0);
        const auto complex_result = pole_place_siso(A, B, complex_poles);
        check(complex_result.complete(), "conjugate pole pair should produce real gain");
        near(complex_result.K(0, 0), 3.0, 1e-10, "complex-pair first gain");
        near(complex_result.K(0, 1), -1.0, 1e-10, "complex-pair second gain");

        constexpr Eigen::Index n = 8;
        Matrix higher_order_A = Matrix::Zero(n, n);
        for (Eigen::Index i = 0; i + 1 < n; ++i)
            higher_order_A(i, i + 1) = 1.0;
        Matrix higher_order_B = Matrix::Zero(n, 1);
        higher_order_B(n - 1, 0) = 1.0;
        ComplexVector higher_order_poles(n);
        for (Eigen::Index i = 0; i < n; ++i)
            higher_order_poles(i) = Complex(-0.1 - 0.07 * static_cast<double>(i), 0.0);
        const auto higher_order = pole_place_siso(higher_order_A, higher_order_B, higher_order_poles);
        check(higher_order.complete() && higher_order.controllability_rank == n &&
                  higher_order.pole_error < 1e-6,
              "Higher-order Ackermann design preserves the assigned pole set");
        bool rejected_nonreal = false;
        try {
            ComplexVector invalid(2);
            invalid << Complex(-1.0, 1.0), Complex(-2.0, 0.0);
            (void)pole_place_siso(A, B, invalid);
        } catch (const std::invalid_argument&) {
            rejected_nonreal = true;
        }
        check(rejected_nonreal, "non-conjugate poles must be rejected");

        Matrix Au = Matrix::Zero(2, 2), Bu = Matrix::Zero(2, 1);
        Au.diagonal() << -1.0, -2.0;
        Bu(0, 0) = 1.0;
        const auto impossible = pole_place_siso(Au, Bu, poles);
        check(impossible.status == NumericalStatus::infeasible,
              "uncontrollable realization should report infeasible");
        check(impossible.controllability_rank == 1, "uncontrollable rank diagnostic");
    }
    {
        PidOptions options;
        options.kp = 0.0;
        options.ki = 1.0;
        options.kd = 0.0;
        options.sample_time = 1.0;
        options.minimum_output = -1.0;
        options.maximum_output = 1.0;
        SampledPid pid(options);
        for (int k = 0; k < 10; ++k)
            near(pid.step(2.0, 0.0), 1.0, 1e-12, "PID upper saturation");
        near(pid.integral_state(), 2.0, 1e-12, "conditional integration must stop positive windup");
        pid.step(-2.0, 0.0);
        near(pid.step(-2.0, 0.0), 0.0, 1e-12, "PID should unwind saturation after error reversal");

        SampledPid boundary(options);
        near(boundary.step(1.0, 0.0), 1.0, 0.0, "PID at the upper limit");
        near(boundary.integral_state(), 1.0, 0.0, "Equal command and limit do not latch saturation");
        (void)boundary.step(1.0, 0.0);
        near(boundary.integral_state(), 2.0, 0.0, "Integrate until the command exceeds the limit");
        (void)boundary.step(1.0, 0.0);
        near(boundary.integral_state(), 2.0, 0.0, "A prior latch inhibits further windup");
        (void)boundary.step(-1.0, 0.0);
        (void)boundary.step(-1.0, 0.0);
        near(boundary.step(-1.0, 0.0), 0.0, 0.0, "A reversal clears the latch at equality");

        options.kp = 0.0;
        options.ki = 0.0;
        options.kd = 1.0;
        options.derivative_filter_time_constant = 1.0;
        options.minimum_output = -10.0;
        options.maximum_output = 10.0;
        SampledPid derivative(options);
        near(derivative.step(0.0, 0.0), 0.0, 1e-12, "PID derivative initialization");
        near(derivative.step(0.0, 1.0), -0.5, 1e-12, "filtered derivative on measurement");
        derivative.reset();
        near(derivative.step(1.0, 0.0), 0.0, 1e-12, "PID reset clears derivative kick");
    }
    {
        MracOptions options;
        options.reference_pole = -2.0;
        options.reference_input_gain = 2.0;
        options.control_direction = 1.0;
        options.sample_time = 0.1;
        options.feedback_adaptation_rate = 0.5;
        options.feedforward_adaptation_rate = 0.5;
        FirstOrderMrac mrac(options);
        const auto first = mrac.step(0.0, 1.0);
        near(first.reference_state, 0.0, 1e-12, "MRAC uses current reference state");
        near(first.tracking_error, 0.0, 1e-12, "MRAC initial tracking error");
        near(mrac.reference_state(), 2.0 * (1.0 - std::exp(-0.2)) / 2.0, 1e-12,
             "MRAC exact sampled reference model step");
        const auto second = mrac.step(0.0, 1.0);
        check(second.tracking_error < 0.0, "MRAC tracking error sign");
        check(mrac.feedforward_parameter() > first.feedforward_parameter,
              "known positive control direction must increase feedforward gain for negative error");
        mrac.reset(0.0, 0.0, 0.0);
        near(mrac.reference_state(), 0.0, 0.0, "MRAC reset");

        options = {};
        options.reference_pole = -1.0;
        options.sample_time = 1e-20;
        options.reference_input_gain = 1.0;
        FirstOrderMrac small_step(options);
        (void)small_step.step(0.0, 1.0);
        near(small_step.reference_state() / options.sample_time, 1.0, 2e-15,
             "MRAC reference input integral remains representable for a tiny sample time");
    }
    {
        SlidingModeOptions options{2.0, 3.0, 0.0};
        const auto result = first_order_sliding_mode(options, 0.5, 1.0, 0.0, 0.0, 0.0);
        near(result.surface, 2.0, 1e-12, "sliding surface value");
        near(result.control, -5.0, 1e-12, "relay reaching law control");
        // For xddot=u+d, sdot=u+d+lambda*(v-v_ref); |d|<=0.5
        // gives s*sdot < 0 outside the surface because the gain is 3.
        const double worst_case_sdot = result.control + 0.5 + 2.0;
        check(result.surface * worst_case_sdot < 0.0,
              "sliding reaching condition under bounded disturbance");
        options.boundary_layer = 0.5;
        const auto inside = first_order_sliding_mode(options, 0.0, 0.1, 0.0, 0.0, 0.0);
        near(inside.control, -0.8, 1e-12, "boundary layer reduces switching near surface");
    }
    test_conjugate_pole_multisets();
    test_pole_balancing_range();
    test_pid_derivative_range();
    test_pid_transaction_and_range();
    test_pid_asymmetric_error_reversal();
    test_mrac_held_input_range();
    test_sliding_mode_range();
    std::cout << "controller checks passed\n";
    return 0;
}
