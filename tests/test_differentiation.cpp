#include <control_library/differentiable_models.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace control_library;

namespace {

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void near(double actual, double expected, double tolerance, const char* message) {
    check(std::isfinite(actual) && std::abs(actual - expected) <= tolerance, message);
}

Vector one(double n) {
    return Vector::Constant(1, n);
}

struct AnalyticResidual {
    template <typename Scalar>
    Eigen::VectorX<Scalar> operator()(const Eigen::VectorX<Scalar>& x) const {
        using std::sin;
        Eigen::VectorX<Scalar> result(3);
        result(0) = sin(x(0)) + x(1) * x(1);
        result(1) = x(0) * x(1);
        result(2) = Scalar(2.0);
        return result;
    }
};

struct QuadraticDynamics {
    template <typename Scalar>
    Eigen::VectorX<Scalar> operator()(double time, const Eigen::VectorX<Scalar>& x,
                                      const Eigen::VectorX<Scalar>& u,
                                      const Eigen::VectorX<Scalar>& p) const {
        Eigen::VectorX<Scalar> y(1);
        y(0) = p(0) * x(0) * x(0) + u(0) + time;
        return y;
    }
};

struct FeedthroughOutput {
    template <typename Scalar>
    Eigen::VectorX<Scalar> operator()(double, const Eigen::VectorX<Scalar>& x,
                                      const Eigen::VectorX<Scalar>& u,
                                      const Eigen::VectorX<Scalar>& p) const {
        Eigen::VectorX<Scalar> y(1);
        y(0) = x(0) + p(0) * u(0);
        return y;
    }
};

void test_derivative_sources() {
    Vector point(2);
    point << 0.3, -2.0;
    Matrix expected(3, 2);
    expected << std::cos(0.3), -4, -2, 0.3, 0, 0;
    const auto automatic = make_automatic_vector_map(AnalyticResidual{});
    check(evaluate_jacobian(automatic, point).jacobian.isApprox(expected, 1e-14),
          "Forward automatic derivatives");
    auto finite = evaluate_central_jacobian(automatic.value, point);
    check(finite.jacobian.isApprox(expected, 1e-9),
          "Central differences agree with the analytical result");

    int analytical_calls = 0;
    auto model = automatic;
    model.jacobian = [&](const Vector&) {
        ++analytical_calls;
        return expected;
    };
    check(evaluate_jacobian(model, point).jacobian == expected && analytical_calls == 1,
          "Explicit Jacobian takes precedence");

    DifferentiationOptions scaled;
    scaled.scales = Vector::Constant(2, 1e-6);
    scaled.relative_step = 1e-5;
    const auto small_point = Vector::Constant(2, 0.0);
    const auto linear =
        evaluate_central_jacobian([](const Vector& x) { return 2.0 * x; }, small_point, scaled);
    check(linear.jacobian.isApprox(2.0 * Matrix::Identity(2, 2), 1e-14),
          "Physical per-coordinate perturbations");

    bool rejected = false;
    try {
        evaluate_central_jacobian([](const Vector& x) { return Vector::Zero(x(0) > 0 ? 2 : 1); },
                                  one(0));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "Changing output dimension is invalid");
}

void test_finite_difference_range() {
    constexpr double center = 0x1p958;
    constexpr double perturbation = 0x1p932;
    constexpr double slope = -0x1p91;
    DifferentiationOptions options;
    options.relative_step = 0x1p-26;
    const Vector point = (Vector(2) << center, 1.0).finished();
    std::vector<Vector> probes;
    const auto generic = evaluate_central_jacobian(
        [&](const Vector& x) {
            probes.push_back(x);
            return (Vector(2) << slope * (x(0) - center),
                    x(1) + 0x1p-958 * (x(0) - center)).finished();
        },
        point, options);
    Matrix exact(2, 2);
    exact << slope, 0.0, 0x1p-958, 1.0;
    check(generic.jacobian == exact, "Centered quotient with only one overflowing numerator");
    check(probes.size() == 5 && probes[0] == point &&
              probes[1] == (Vector(2) << center - perturbation, 1.0).finished() &&
              probes[2] == (Vector(2) << center + perturbation, 1.0).finished() &&
              probes[3] == (Vector(2) << center, 1.0 - 0x1p-26).finished() &&
              probes[4] == (Vector(2) << center, 1.0 + 0x1p-26).finished(),
          "Generic Jacobian preserves probe order and restores each coordinate");

    const TimedOperatingPoint timed_point{0.25, one(center), one(center), one(center)};
    const DifferentiableModelMap timed_map{
        [=](double, const Vector& x, const Vector& u, const Vector& p) {
            return (Vector(3) << slope * (x(0) - center), -slope * (u(0) - center),
                    slope * (p(0) - center)).finished();
        }, {}, {}};
    const auto timed = evaluate_model_jacobian(timed_map, timed_point, options);
    check(timed.jacobian.state.col(0) == (Vector(3) << slope, 0.0, 0.0).finished() &&
              timed.jacobian.input.col(0) == (Vector(3) << 0.0, -slope, 0.0).finished() &&
              timed.jacobian.parameters.col(0) == (Vector(3) << 0.0, 0.0, slope).finished(),
          "Timed Jacobian handles overflowing numerators in all three blocks");

    options.relative_step = 0x1p1023;
    const VectorMap wide_map = [](const Vector& x) {
        return (Vector(3) << x(0), 0x1p-1022 * x(0),
                std::numeric_limits<double>::denorm_min() * x(0)).finished();
    };
    const Vector wide_exact =
        (Vector(3) << 1.0, 0x1p-1022, std::numeric_limits<double>::denorm_min()).finished();
    const auto wide = evaluate_central_jacobian(wide_map, one(0.0), options);
    check(wide.jacobian.col(0) == wide_exact, "Width and numerator can both exceed binary64");
    const DifferentiableModelMap wide_timed{
        [&wide_map](double, const Vector& x, const Vector&, const Vector&) { return wide_map(x); },
        {}, {}};
    const auto wide_blocks = evaluate_model_jacobian(wide_timed, {0.0, one(0.0), {}, {}}, options);
    check(wide_blocks.jacobian.state.col(0) == wide_exact, "Timed Jacobian uses a scaled wide width");

    int calls = 0;
    options.relative_step = 0x1p-26;
    bool invalid_interval = false;
    try {
        evaluate_central_jacobian(
            [&](const Vector& x) {
                ++calls;
                return x;
            }, one(std::numeric_limits<double>::max()), options);
    } catch (const NonfiniteEvaluation&) {
        throw std::runtime_error("Invalid interval is not a callback failure");
    } catch (const std::invalid_argument&) {
        invalid_interval = true;
    }
    check(invalid_interval && calls == 1, "Reject nonfinite endpoints before calling either probe");

    options.relative_step = 0.75;
    bool invalid_derivative = false;
    try {
        evaluate_central_jacobian(
            [](const Vector& x) { return one(std::copysign(std::numeric_limits<double>::max(), x(0))); },
            one(0.0), options);
    } catch (const NonfiniteEvaluation&) {
        invalid_derivative = true;
    }
    check(invalid_derivative, "Reject a true derivative outside the floating-point range");
}

void test_timed_linearization() {
    const auto dynamics = make_automatic_model_map(QuadraticDynamics{});
    const auto output = make_automatic_model_map(FeedthroughOutput{});
    const TimedOperatingPoint point{0.25, one(2), one(-1), one(3)};
    const TimedContinuousSystem continuous{1, 1, 1, 1, dynamics, output};
    const auto c = linearize(continuous, point);
    near(c.state_drift(0), 11.25, 1e-14, "Continuous affine drift");
    near(c.output_offset(0), -1, 1e-14, "Output reference offset");
    near(c.model.A(0, 0), 12, 1e-14, "State Jacobian");
    near(c.model.B(0, 0), 1, 1e-14, "Input Jacobian");
    near(c.model.C(0, 0), 1, 1e-14, "Output-state Jacobian");
    near(c.model.D(0, 0), 3, 1e-14, "Output feedthrough");
    near(c.dynamics_parameters(0, 0), 4, 1e-14, "Dynamics parameter Jacobian");
    near(c.output_parameters(0, 0), -1, 1e-14, "Output parameter Jacobian");

    const DifferentiableModelMap finite_differences{
        [](double time, const Vector& x, const Vector& u, const Vector& p) {
            return Vector::Constant(1, p(0) * x(0) * x(0) + u(0) + time);
        },
        {},
        {}};
    const DifferentiableModelMap finite_output{
        [](double, const Vector& x, const Vector& u, const Vector& p) {
            return Vector::Constant(1, x(0) + p(0) * u(0));
        },
        {},
        {}};
    DifferentiationOptions scaled_steps;
    scaled_steps.relative_step = 1e-5;
    scaled_steps.scales = (Vector(3) << 0.5, 2.0, 1.5).finished();
    const TimedContinuousSystem numerical{1, 1, 1, 1, finite_differences, finite_output};
    const auto fd = linearize(numerical, point, scaled_steps);
    check((fd.model.A - c.model.A).norm() < 1e-8 &&
              (fd.model.B - c.model.B).norm() < 1e-10 &&
              (fd.model.C - c.model.C).norm() < 1e-10 &&
              (fd.model.D - c.model.D).norm() < 1e-10 &&
              (fd.dynamics_parameters - c.dynamics_parameters).norm() < 1e-10 &&
              (fd.output_parameters - c.output_parameters).norm() < 1e-10,
          "Timed finite differences preserve state/input/parameter blocks with explicit scales");

    const DifferentiableModelMap no_channel_map{
        [](double, const Vector& x, const Vector&, const Vector&) {
            return (Vector(2) << x(0) * x(0) + x(1), 0.5 * x(1)).finished();
        },
        {},
        {}};
    const TimedDiscreteSystem no_channels{2, 0, 0, 0, 0.1, no_channel_map, {}};
    const TimedOperatingPoint no_channel_point{0.0, (Vector(2) << 0.4, -0.2).finished(),
                                               Vector::Zero(0), Vector::Zero(0)};
    const auto empty_blocks = linearize(no_channels, no_channel_point);
    Matrix no_channel_reference(2, 2);
    no_channel_reference << 0.8, 1.0, 0.0, 0.5;
    check((empty_blocks.model.A - no_channel_reference).norm() < 1e-8 &&
              empty_blocks.model.B.rows() == 2 && empty_blocks.model.B.cols() == 0 &&
              empty_blocks.dynamics_parameters.rows() == 2 &&
              empty_blocks.dynamics_parameters.cols() == 0 && empty_blocks.model.C.rows() == 0,
          "Timed finite differences retain empty input, parameter, and output blocks");

    int changing_dimension_calls = 0;
    const DifferentiableModelMap changing_dimension{
        [&changing_dimension_calls](double, const Vector& x, const Vector&, const Vector&) {
            ++changing_dimension_calls;
            return Vector::Ones(x(0) >= 0.0 ? 1 : 2);
        },
        {},
        {}};
    bool rejected_dimension = false;
    try {
        evaluate_model_jacobian(changing_dimension,
                                {0.0, Vector::Zero(1), Vector::Zero(0), Vector::Zero(0)});
    } catch (const std::invalid_argument&) {
        rejected_dimension = true;
    }
    check(rejected_dimension && changing_dimension_calls == 3,
          "Timed finite differences reject changing callback dimensions after paired trials");

    const DifferentiableModelMap nonfinite_trial{
        [](double, const Vector& x, const Vector&, const Vector&) {
            return Vector::Constant(1, x(0) < 0.0 ? std::numeric_limits<double>::quiet_NaN() : 1.0);
        },
        {},
        {}};
    bool rejected_nonfinite = false;
    try {
        evaluate_model_jacobian(nonfinite_trial,
                                {0.0, Vector::Zero(1), Vector::Zero(0), Vector::Zero(0)});
    } catch (const NonfiniteEvaluation&) {
        rejected_nonfinite = true;
    }
    check(rejected_nonfinite, "Timed finite differences reject nonfinite perturbation values");

    const TimedDiscreteSystem discrete{1, 1, 1, 0, 0.1, dynamics, {}};
    const auto d = linearize(discrete, point);
    near(d.next_state(0), 11.25, 1e-14, "Discrete nominal next state");
    near(d.model.sample_time, 0.1, 0, "Sample time preserved");
    check(d.model.C.rows() == 0 && d.model.C.cols() == 1 && d.output_parameters.rows() == 0,
          "Zero-output model produces shaped empty matrices");
}

} // namespace

int main() {
    test_derivative_sources();
    test_finite_difference_range();
    test_timed_linearization();
}
