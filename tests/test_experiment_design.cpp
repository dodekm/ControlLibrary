#include <control_library/experiment_design.hpp>

#include <Eigen/Cholesky>
#include <cmath>
#include <stdexcept>

#define CHECK(x)                                                                                   \
    do {                                                                                           \
        if (!(x))                                                                                  \
            throw std::runtime_error("check failed: " #x);                                         \
    } while (false)
template <class F> void must_throw(F f) {
    bool ok = false;
    try {
        f();
    } catch (...) {
        ok = true;
    }
    CHECK(ok);
}

int main() {
    using namespace control_library;
    Matrix J(3, 2);
    J << 1, 0, 0, 1, 1, 1;
    ParameterInformationOptions o;
    o.observation_covariance = Matrix::Identity(3, 3);
    o.parameter_scales = (Vector(2) << 2, 3).finished();
    auto a = analyze_parameter_information(J, o);
    CHECK(a.rank == 2 && std::isfinite(a.log_determinant));
    Matrix scaled = J * o.parameter_scales.asDiagonal();
    CHECK((a.fisher_information - scaled.transpose() * scaled).norm() < 1e-10);
    ParameterInformationOptions default_scale;
    ParameterInformationOptions unit_scale;
    unit_scale.parameter_scales = Vector::Ones(J.cols());
    const auto identity_path = analyze_parameter_information(J, default_scale);
    const auto explicit_unit_path = analyze_parameter_information(J, unit_scale);
    CHECK((identity_path.fisher_information - explicit_unit_path.fisher_information).norm() <
          1e-14);
    CHECK((identity_path.singular_values - explicit_unit_path.singular_values).norm() < 1e-14);
    CHECK(std::abs(identity_path.log_determinant - explicit_unit_path.log_determinant) < 1e-14);
    Matrix R(3, 3);
    R << 2, .2, 0, .2, 1, 0, 0, 0, 4;
    o.observation_covariance = R;
    auto correlated = analyze_parameter_information(J, o);
    Matrix expected = scaled.transpose() * R.llt().solve(scaled);
    CHECK((correlated.fisher_information - expected).norm() < 1e-10);
    {
        // Independent errors can have very different physical units. Compare
        // against the same Jacobian explicitly normalized by the experimenter.
        Matrix design(4, 2);
        design << 1e-100, 2e-100, 2e100, -1e100, -3, 0.5, 0, 3e-80;
        ParameterInformationOptions diagonal;
        diagonal.observation_covariance =
            (Vector(4) << 1e-200, 1e200, 1, 1e-160).finished().asDiagonal();
        diagonal.parameter_scales = (Vector(2) << 0.25, 4.0).finished();
        Matrix normalized(4, 2);
        normalized << 1, 2, 2, -1, -3, 0.5, 0, 3;
        ParameterInformationOptions scaling;
        scaling.parameter_scales = diagonal.parameter_scales;
        const auto actual = analyze_parameter_information(design, diagonal);
        const auto reference = analyze_parameter_information(normalized, scaling);
        CHECK(actual.rank == 2 && actual.weak_directions.cols() == 0);
        CHECK((actual.fisher_information - reference.fisher_information).norm() < 1e-12);
        CHECK((actual.singular_values - reference.singular_values).norm() < 1e-12);
        CHECK(std::abs(actual.log_determinant - reference.log_determinant) < 1e-12);

        // A nonzero covariance below the raw matrix's global scale still
        // changes two conditional sensitivities and cannot use the fast path.
        auto asymmetry = diagonal;
        asymmetry.observation_covariance(0, 3) = 0.5e-180;
        must_throw([&] { (void)analyze_parameter_information(design, asymmetry); });
        auto weakly_coupled = diagonal;
        weakly_coupled.observation_covariance(0, 3) = 0.125e-180;
        weakly_coupled.observation_covariance(3, 0) = 0.125e-180;
        Matrix correlation = Matrix::Identity(4, 4);
        correlation(0, 3) = correlation(3, 0) = 0.125;
        Matrix js = normalized * diagonal.parameter_scales.asDiagonal();
        Matrix expected_info = js.transpose() * correlation.llt().solve(js);
        CHECK((analyze_parameter_information(design, weakly_coupled).fisher_information -
               expected_info).norm() < 1e-12);
    }
    Matrix deficient(2, 3);
    deficient << 1, 0, 1, 0, 1, 1;
    auto b = analyze_parameter_information(deficient);
    CHECK(b.rank == 2 && b.weak_directions.cols() == 1 && !std::isfinite(b.log_determinant));
    must_throw([&] {
        Matrix bad = Matrix::Identity(2, 2);
        ParameterInformationOptions q;
        q.observation_covariance = bad;
        analyze_parameter_information(J, q);
    });
    must_throw([&] {
        ParameterInformationOptions q;
        q.parameter_scales = Vector::Ones(3);
        analyze_parameter_information(J, q);
    });
}
