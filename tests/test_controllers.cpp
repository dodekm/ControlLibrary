#include <control_library/controllers.hpp>

#include <cmath>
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
    test_pid_derivative_range();
    test_mrac_held_input_range();
    test_sliding_mode_range();
    std::cout << "controller checks passed\n";
    return 0;
}
