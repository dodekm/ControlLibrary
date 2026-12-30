#include <control_library/era.hpp>

#include <Eigen/LU>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace control_library;

namespace {

void check(bool valid, const char* message) {
    if (!valid) {
        throw std::runtime_error(message);
    }
}

void near(double actual, double expected, double tolerance, const char* message) {
    check(std::isfinite(actual) && std::abs(actual - expected) <= tolerance, message);
}

template <class Exception, class Function> void must_reject(Function function, const char* message) {
    bool rejected = false;
    try {
        function();
    } catch (const Exception&) {
        rejected = true;
    }
    check(rejected, message);
}

// Independent Markov sequence from two modal scalar contributions. No
// state-space realization function is used to generate this reference.
std::vector<Matrix> scalar_markov() {
    std::vector<Matrix> markov{Matrix::Constant(1, 1, 0.125)};
    for (int k = 1; k <= 12; ++k) {
        markov.push_back(Matrix::Constant(1, 1, std::pow(0.75, k - 1) -
                                                 0.25 * std::pow(-0.5, k - 1)));
    }
    return markov;
}

void test_scalar_realization() {
    const auto markov = scalar_markov();
    EraOptions options;
    options.block_rows = options.block_columns = 4;
    const auto result = eigensystem_realization(markov, 0.2, options);
    check(result.numerical_rank == 2 && result.retained_order == 2 &&
              result.block_rows == 4 && result.block_columns == 4 &&
              result.model.A.rows() == 2 && result.model.B.cols() == 1 &&
              result.model.C.rows() == 1 && result.model.D == markov.front() &&
              result.model.sample_time == 0.2,
          "ERA rank, state dimensions, and direct feedthrough match the two-mode reference");
    validate(result.model);
    near(result.model.A.trace(), 0.25, 1e-12, "Realization trace is the sum of modal poles");
    near(result.model.A.determinant(), -0.375, 1e-12, "Realization determinant is the pole product");
    check(result.reconstructed_lags == 12 && result.relative_fitting_error &&
              result.relative_validation_error && *result.relative_fitting_error < 1e-12 &&
              *result.relative_validation_error < 1e-12,
          "ERA reconstructs both the fitting lags and held-out analytic scalar lags");

    Matrix reach = result.model.B;
    for (std::size_t k = 1; k < markov.size(); ++k) {
        near((result.model.C * reach)(0, 0), markov[k](0, 0), 1e-12,
             "Independent direct Markov reconstruction matches the modal formula");
        reach = (result.model.A * reach).eval();
    }
    options.order = 1;
    const auto truncated = eigensystem_realization(markov, 0.2, options);
    check(truncated.numerical_rank == 2 && truncated.retained_order == 1 &&
              truncated.model.A.rows() == 1 && truncated.relative_hankel_truncation_error > 0.0 &&
              truncated.relative_fitting_error && *truncated.relative_fitting_error > 0.0 &&
              truncated.relative_validation_error,
          "User-selected truncation retains a lower-order finite approximation with error diagnostics");
    options.order = 3;
    must_reject<std::invalid_argument>([&] { (void)eigensystem_realization(markov, 0.2, options); },
                                       "ERA cannot claim more resolved states than its Hankel rank");
}

std::vector<Matrix> mimo_markov() {
    const Matrix direct = (Matrix(2, 2) << 0.125, -0.2, 0.0, 0.05).finished();
    const Matrix b = (Matrix(3, 2) << 1.0, 0.5, -0.5, 1.25, 0.75, -1.0).finished();
    const Matrix c = (Matrix(2, 3) << 1.0, 0.25, -0.5, -0.25, 1.0, 0.75).finished();
    const Vector poles = (Vector(3) << 0.75, 0.4, -0.5).finished();
    std::vector<Matrix> markov{direct};
    for (int k = 1; k <= 14; ++k) {
        Matrix response = Matrix::Zero(2, 2);
        for (Eigen::Index mode = 0; mode < 3; ++mode) {
            response.noalias() +=
                std::pow(poles(mode), k - 1) * c.col(mode) * b.row(mode);
        }
        markov.push_back(std::move(response));
    }
    return markov;
}

void test_mimo_realization_and_units() {
    const auto reference = mimo_markov();
    EraOptions options;
    options.block_rows = 3;
    options.block_columns = 4;
    for (int exponent : {-400, 0, 400}) {
        auto markov = reference;
        for (auto& block : markov) {
            block = block.unaryExpr([exponent](double value) { return std::scalbn(value, exponent); });
        }
        const auto result = eigensystem_realization(markov, 0.05, options);
        check(result.numerical_rank == 3 && result.retained_order == 3 &&
                  result.model.B.rows() == 3 && result.model.B.cols() == 2 &&
                  result.model.C.rows() == 2 && result.model.C.cols() == 3 &&
                  result.model.D == markov.front() && result.reconstructed_lags == 14,
              "Analytic MIMO ERA retains all three modes across input-output scale changes");
        validate(result.model);
        near(result.model.A.trace(), 0.65, 1e-12, "MIMO modal trace");
        near(result.model.A.determinant(), -0.15, 1e-12, "MIMO modal determinant");
        check(result.relative_fitting_error && result.relative_validation_error &&
                  *result.relative_fitting_error < 1e-12 && *result.relative_validation_error < 1e-12,
              "MIMO fitting and unused-lag reconstruction are accurate at each scale");
        Matrix reach = result.model.B;
        for (std::size_t k = 1; k < reference.size(); ++k) {
            const Matrix predicted = result.model.C * reach;
            const Matrix back = predicted.unaryExpr(
                [exponent](double value) { return std::scalbn(value, -exponent); });
            check((back - reference[k]).stableNorm() < 1e-12,
                  "Held-out MIMO Markov matrix agrees with independent outer-product modes");
            reach = (result.model.A * reach).eval();
        }
    }

    options.order = 2;
    const auto lower = eigensystem_realization(reference, 0.05, options);
    check(lower.numerical_rank == 3 && lower.retained_order == 2 &&
              lower.model.A.rows() == 2 && lower.relative_hankel_truncation_error > 0.0 &&
              lower.relative_validation_error,
          "MIMO ERA also supports a requested lower-order approximation");
}

void test_reconstruction_limits() {
    EraOptions options;
    options.block_rows = options.block_columns = 1;
    // A perfectly finite (unstable) one-state fit overflows only at the
    // held-out lag. No stability assertion or partial validation is reported.
    const std::vector<Matrix> growing{
        Matrix::Zero(1, 1), Matrix::Ones(1, 1), Matrix::Constant(1, 1, 0x1p600),
        Matrix::Zero(1, 1)};
    const auto unstable = eigensystem_realization(growing, 1.0, options);
    check(unstable.numerical_rank == 1 && unstable.model.A(0, 0) == 0x1p600 &&
              unstable.reconstructed_lags == 2 && unstable.relative_fitting_error &&
              *unstable.relative_fitting_error == 0.0 && !unstable.relative_validation_error,
          "Finite unstable realization reports unavailable incomplete held-out reconstruction");

    const std::vector<Matrix> zero_reference{
        Matrix::Zero(1, 1), Matrix::Ones(1, 1), Matrix::Constant(1, 1, 0.5),
        Matrix::Zero(1, 1)};
    const auto undefined = eigensystem_realization(zero_reference, 1.0, options);
    check(undefined.reconstructed_lags == 3 && undefined.relative_fitting_error &&
              *undefined.relative_fitting_error < 1e-14 && !undefined.relative_validation_error,
          "Relative error against a zero held-out reference is unavailable for a nonzero prediction");

    // H0 can be zero although a later supplied shifted lag is nonzero.
    // The rank diagnostic is only about the chosen first Hankel matrix.
    const std::vector<Matrix> delayed{
        Matrix::Zero(1, 1), Matrix::Zero(1, 1), Matrix::Ones(1, 1)};
    const auto unresolved = eigensystem_realization(delayed, 1.0, options);
    check(unresolved.numerical_rank == 0 && unresolved.retained_order == 0 &&
              unresolved.relative_fitting_error && *unresolved.relative_fitting_error == 1.0,
          "Zero numerical Hankel rank does not claim all supplied impulse lags vanish");
}

void test_static_and_dimension_errors() {
    const Matrix direct = (Matrix(2, 2) << 1.0, 0.25, -0.5, 2.0).finished();
    std::vector<Matrix> markov(7, Matrix::Zero(2, 2));
    markov.front() = direct;
    const auto automatic = eigensystem_realization(markov, 0.1);
    check(automatic.numerical_rank == 0 && automatic.retained_order == 0 &&
              automatic.model.A.rows() == 1 && automatic.model.A.isZero(0.0) &&
              automatic.model.B.isZero(0.0) && automatic.model.C.isZero(0.0) &&
              automatic.model.D == direct && automatic.relative_fitting_error &&
              *automatic.relative_fitting_error == 0.0 && !automatic.relative_validation_error,
          "Static feedthrough uses one dummy zero state without inventing a resolved order");
    validate(automatic.model);
    EraOptions options;
    options.block_rows = options.block_columns = 2;
    const auto held_out = eigensystem_realization(markov, 0.1, options);
    check(held_out.relative_validation_error && *held_out.relative_validation_error == 0.0,
          "An exactly zero unused Markov sequence has zero reconstruction error");
    options.order = 1;
    must_reject<std::invalid_argument>([&] { (void)eigensystem_realization(markov, 0.1, options); },
                                       "Explicit positive order is rejected for zero-rank data");

    const auto sequence = scalar_markov();
    options = {};
    must_reject<std::invalid_argument>([&] { (void)eigensystem_realization({sequence[0], sequence[1]}, 1.0); },
                                       "At least two non-feedthrough lags are required");
    must_reject<std::invalid_argument>([&] { (void)eigensystem_realization(sequence, 0.0); },
                                       "Sample time must be positive");
    auto malformed = sequence;
    malformed[2] = Matrix::Zero(2, 1);
    must_reject<std::invalid_argument>([&] { (void)eigensystem_realization(malformed, 1.0); },
                                       "Changing Markov dimensions are invalid");
    malformed = sequence;
    malformed[3](0, 0) = std::numeric_limits<double>::quiet_NaN();
    must_reject<std::invalid_argument>([&] { (void)eigensystem_realization(malformed, 1.0); },
                                       "Nonfinite Markov data are rejected");
    options.block_rows = 20;
    options.block_columns = 1;
    must_reject<std::invalid_argument>([&] { (void)eigensystem_realization(sequence, 1.0, options); },
                                       "Requested Hankel blocks require fitting lags");
    options = {};
    options.relative_rank_tolerance = 1.0;
    must_reject<std::invalid_argument>([&] { (void)eigensystem_realization(sequence, 1.0, options); },
                                       "Relative rank cutoff must be below one");
    options = {};
    options.max_hankel_entries = 4;
    must_reject<std::length_error>([&] { (void)eigensystem_realization(sequence, 1.0, options); },
                                   "Hankel allocation budget is enforced");
}


void test_automatic_rectangular_hankel_shape() {
    const auto optimal_rows = [](Eigen::Index p, Eigen::Index m, Eigen::Index lags) {
        const Eigen::Index legacy = lags / 2;
        Eigen::Index best = legacy;
        Eigen::Index cap = std::min(p * legacy, m * (lags - legacy));
        // Independent exhaustive small-integer oracle, not the production
        // monotonic crossing search.
        for (Eigen::Index r = 1; r < lags; ++r) {
            const Eigen::Index next = std::min(p * r, m * (lags - r));
            if (next > cap || (next == cap && std::abs(r - legacy) < std::abs(best - legacy))) {
                best = r;
                cap = next;
            }
        }
        return best;
    };

    for (const auto& dimensions : std::vector<std::pair<Eigen::Index, Eigen::Index>>{
             {4, 1}, {1, 4}, {2, 3}, {3, 2}}) {
        const auto [p, m] = dimensions;
        const Eigen::Index order = p * m;
        constexpr Eigen::Index lags = 5;
        Vector poles(order);
        Matrix B = Matrix::Zero(order, m), C = Matrix::Zero(p, order);
        for (Eigen::Index i = 0; i < order; ++i) {
            poles(i) = -0.35 + 0.21 * static_cast<double>(i);
            B(i, i % m) = 1.;
            C(i / m, i) = 1.;
        }
        const Matrix D = Matrix::Constant(p, m, .125);
        const auto markov_at = [&](Eigen::Index k) -> Matrix {
            if (k == 0) return D;
            return C * (poles.array().pow(static_cast<double>(k - 1)).matrix()).asDiagonal() * B;
        };
        std::vector<Matrix> markov;
        for (Eigen::Index k = 0; k <= lags; ++k)
            markov.push_back(markov_at(k));

        const Eigen::Index expected_rows = optimal_rows(p, m, lags);
        EraOptions reference_options;
        reference_options.block_rows = expected_rows;
        reference_options.block_columns = lags - expected_rows;
        reference_options.order = order;
        const auto reference = eigensystem_realization(markov, .1, reference_options);
        const std::size_t required_entries = static_cast<std::size_t>(expected_rows * p *
                                                           (lags - expected_rows) * m);
        for (int mode = 0; mode < 3; ++mode) {
            EraOptions options;
            if (mode == 1) options.order = order;
            if (mode == 2) options.max_hankel_entries = required_entries;
            const auto actual = eigensystem_realization(markov, .1, options);
            check(actual.block_rows == expected_rows &&
                      actual.block_columns == lags - expected_rows &&
                      actual.numerical_rank == order && actual.retained_order == order &&
                      actual.model.A == reference.model.A && actual.model.B == reference.model.B &&
                      actual.model.C == reference.model.C && actual.model.D == D &&
                      actual.model.sample_time == .1 &&
                      actual.hankel_singular_values == reference.hankel_singular_values &&
                      actual.relative_hankel_truncation_error == reference.relative_hankel_truncation_error &&
                      actual.relative_fitting_error == reference.relative_fitting_error &&
                      actual.relative_validation_error == reference.relative_validation_error,
                  "Automatic rectangular ERA must match the full-rank explicit shape");
            Matrix power = Matrix::Identity(order, order), reach = actual.model.B;
            for (Eigen::Index k = 1; k <= 12; ++k) {
                check((actual.model.C * reach - markov_at(k)).norm() < 1e-10,
                      "Independent fitted and unseen Markov responses must reconstruct");
                reach = actual.model.A * reach;
                if (k <= order) {
                    power *= actual.model.A;
                    check(std::abs(power.trace() - poles.array().pow(static_cast<double>(k)).sum()) < 1e-9,
                          "Independent modal power sums must match the original stable modes");
                }
            }
        }
        EraOptions too_small;
        too_small.max_hankel_entries = required_entries - 1;
        must_reject<std::length_error>([&] { (void)eigensystem_realization(markov, .1, too_small); },
                                       "Improved automatic balance must retain the Hankel allocation budget");

        EraOptions legacy;
        legacy.block_rows = lags / 2;
        legacy.block_columns = lags - legacy.block_rows;
        const auto explicit_legacy = eigensystem_realization(markov, .1, legacy);
        legacy.block_rows = 0;
        const auto auto_rows = eigensystem_realization(markov, .1, legacy);
        legacy.block_rows = lags / 2;
        legacy.block_columns = 0;
        const auto auto_columns = eigensystem_realization(markov, .1, legacy);
        check(auto_rows.block_rows == explicit_legacy.block_rows &&
                  auto_rows.block_columns == explicit_legacy.block_columns &&
                  auto_columns.block_rows == explicit_legacy.block_rows &&
                  auto_columns.block_columns == explicit_legacy.block_columns &&
                  auto_rows.model.A == explicit_legacy.model.A &&
                  auto_columns.model.A == explicit_legacy.model.A &&
                  auto_rows.model.B == explicit_legacy.model.B &&
                  auto_columns.model.B == explicit_legacy.model.B &&
                  auto_rows.model.C == explicit_legacy.model.C &&
                  auto_columns.model.C == explicit_legacy.model.C,
              "One supplied block count must retain its legacy complementary dimension");
    }

    for (Eigen::Index p = 1; p <= 8; ++p) {
        for (Eigen::Index m = 1; m <= 8; ++m) {
            for (Eigen::Index lags = 2; lags <= 14; ++lags) {
                const Eigen::Index r = optimal_rows(p, m, lags);
                const std::vector<Matrix> zero(static_cast<std::size_t>(lags + 1),
                                               Matrix::Zero(p, m));
                const auto actual = eigensystem_realization(zero, .1);
                check(actual.block_rows == r && actual.block_columns == lags - r &&
                          actual.numerical_rank == 0 && actual.retained_order == 0 &&
                          p * m * r * (lags - r) <= p * m * (lags / 2) * (lags - lags / 2),
                      "Exhaustive rectangular capacity, tie and nonincreasing-storage oracle");
            }
        }
    }
}


void test_strict_represented_rank_cutoff() {
    // All values are the actual represented binary64 numbers. For weak =
    // 0x1.3333333333334p-3 and strong=1.5, the exact product 0.1*strong is
    // below weak by 2^-56, although their rounded product ties.
    const double tolerance = .1;
    const double tied_up = 0x1.3333333333334p-3;
    check(1.5 * tolerance == tied_up, "The rounded-up threshold witness must tie");
    for (int exponent : {-500, 0, 500}) {
        for (int side : {-1, 0, 1}) {
            const double weak = side == -1 ? std::nextafter(tied_up, 0.) :
                                side == 1 ? std::nextafter(tied_up, 1.) : tied_up;
            const double strong = std::scalbn(1.5, exponent);
            const double scaled_weak = std::scalbn(weak, exponent);
            std::vector<Matrix> markov(3, Matrix::Zero(2, 2));
            markov[1].diagonal() << strong, scaled_weak;
            EraOptions options;
            options.block_rows = options.block_columns = 1;
            options.relative_rank_tolerance = tolerance;
            const auto result = eigensystem_realization(markov, .1, options);
            check(result.hankel_singular_values(0) == strong &&
                      result.hankel_singular_values(1) == scaled_weak &&
                      result.numerical_rank == (side < 0 ? 1 : 2),
                  "Exact rank decision on both sides and rounded-up tie at three scales");
            options.order = 2;
            if (side < 0) {
                must_reject<std::invalid_argument>([&] { (void)eigensystem_realization(markov, .1, options); },
                    "A singular value truly below the threshold cannot be retained");
            } else {
                const auto full = eigensystem_realization(markov, .1, options);
                check(full.numerical_rank == 2 && full.retained_order == 2 &&
                          full.model.A.isZero(0.) && full.model.A == result.model.A &&
                          full.model.B == result.model.B && full.model.C == result.model.C,
                      "Requested order two must match the strictly retained automatic rank");
            }
        }
    }

    // True equality and a product rounded down to the represented weak
    // value both remain excluded. Zero tolerance still excludes zero.
    for (int mode = 0; mode < 3; ++mode) {
        const double strong = mode == 1 ? 1.25 : 1.5;
        const double weak = mode == 0 ? .375 : mode == 1 ? .125 : 0.;
        std::vector<Matrix> markov(3, Matrix::Zero(2, 2));
        markov[1].diagonal() << strong, weak;
        EraOptions options;
        options.block_rows = options.block_columns = 1;
        options.relative_rank_tolerance = mode == 0 ? .25 : mode == 1 ? .1 : 0.;
        check(options.relative_rank_tolerance * strong == weak, "Equality/lower-rounding witness");
        const auto result = eigensystem_realization(markov, .1, options);
        check(result.hankel_singular_values(0) == strong &&
                  result.hankel_singular_values(1) == weak && result.numerical_rank == 1,
              "Strict threshold excludes exact equality, rounded-down ties and zero");
        options.order = 2;
        must_reject<std::invalid_argument>([&] { (void)eigensystem_realization(markov, .1, options); },
                                           "Explicit order still cannot exceed strict rank");
    }

    // All equal rounded-up boundary entries share the same exact ordering.
    std::vector<Matrix> repeated(3, Matrix::Zero(3, 3));
    repeated[1].diagonal() << 1.5, tied_up, tied_up;
    EraOptions options;
    options.block_rows = options.block_columns = 1;
    options.relative_rank_tolerance = tolerance;
    const auto repeat = eigensystem_realization(repeated, .1, options);
    check(repeat.hankel_singular_values(1) == tied_up &&
              repeat.hankel_singular_values(2) == tied_up && repeat.numerical_rank == 3,
          "Every positive rounded-up threshold tie must be counted");

    // In subnormal range, 1.5*tiny lies strictly between tiny and 2*tiny.
    // The rank check uses the computed singular values, not a claim that
    // the SVD represents all such original diagonal entries exactly.
    const double tiny = std::numeric_limits<double>::denorm_min();
    for (double weak : {tiny, 2. * tiny, 3. * tiny}) {
        std::vector<Matrix> markov(3, Matrix::Zero(2, 2));
        markov[1].diagonal() << 1.5, weak;
        options.relative_rank_tolerance = tiny;
        const auto result = eigensystem_realization(markov, .1, options);
        check(result.hankel_singular_values(0) == 1.5 &&
                  result.numerical_rank == (result.hankel_singular_values(1) >= 2. * tiny ? 2 : 1),
              "Subnormal rounded-up threshold uses exact scaled comparison");
    }
}

} // namespace

int main() {
    test_scalar_realization();
    test_mimo_realization_and_units();
    test_automatic_rectangular_hankel_shape();
    test_strict_represented_rank_cutoff();
    test_static_and_dimension_errors();
    test_reconstruction_limits();
}
