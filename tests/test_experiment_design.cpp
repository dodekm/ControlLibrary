#include <control_library/experiment_design.hpp>

#include <Eigen/Cholesky>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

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
    {
        // Each physical sensitivity product before row normalization is
        // 2^-1075, which rounds to zero. After whitening it is 2^-538, with
        // singular value 2^-537 and a representable Fisher information 2^-1074.
        const double tiny = std::numeric_limits<double>::denorm_min();
        ParameterInformationOptions tiny_noise;
        tiny_noise.observation_covariance =
            Vector::Constant(4, tiny).asDiagonal();
        tiny_noise.parameter_scales = Vector::Constant(1, 0x1p-475);
        const Matrix physical = Matrix::Constant(4, 1, 0x1p-600);
        const auto recovered = analyze_parameter_information(physical, tiny_noise);
        CHECK(recovered.rank == 1 && recovered.weak_directions.cols() == 0);
        CHECK(recovered.fisher_information(0, 0) == tiny);
        CHECK(std::abs(std::scalbn(recovered.singular_values(0), 537) - 1.0) < 1e-14);
        CHECK(std::abs(recovered.log_determinant + 1074.0 * std::log(2.0)) < 1e-11);

        // Independent, already-whitened reference with a different scale path.
        const auto direct = analyze_parameter_information(Matrix::Constant(4, 1, 0x1p-538));
        CHECK(direct.fisher_information == recovered.fisher_information);
        CHECK(direct.rank == recovered.rank && direct.singular_values == recovered.singular_values);

        // The small Gram direction coexists with a much larger direction. A
        // sufficiently small explicit relative cutoff retains both.
        Matrix mixed(4, 2);
        mixed.col(0).setConstant(0x1p-600);
        mixed.col(1) << 0x1p-637, -0x1p-637, 0x1p-637, -0x1p-637;
        auto mixed_options = tiny_noise;
        mixed_options.parameter_scales = (Vector(2) << 0x1p-475, 0x1p100).finished();
        mixed_options.relative_rank_tolerance = 0x1p-600;
        const auto mixed_result = analyze_parameter_information(mixed, mixed_options);
        const Matrix mixed_expected = (Matrix(2, 2) << tiny, 0.0, 0.0, 4.0).finished();
        CHECK(mixed_result.fisher_information == mixed_expected);
        CHECK(mixed_result.rank == 2 && mixed_result.weak_directions.cols() == 0);
        CHECK(std::abs(mixed_result.singular_values(0) - 2.0) < 1e-14);
        CHECK(std::abs(std::scalbn(mixed_result.singular_values(1), 537) - 1.0) < 1e-14);
        CHECK(std::abs(mixed_result.log_determinant + 1072.0 * std::log(2.0)) < 1e-11);
        // A diagonal two-scale problem also has an exact independent singular
        // spectrum. Here the intermediate product is 1.5 subnormals and
        // would round incorrectly before whitening.
        Matrix diagonal_mixed = Matrix::Zero(2, 2);
        diagonal_mixed(0, 0) = 3.0 * 0x1p-600;
        diagonal_mixed(1, 1) = 0x1p-637;
        mixed_options.observation_covariance = Vector::Constant(2, tiny).asDiagonal();
        const auto diagonal_result = analyze_parameter_information(diagonal_mixed, mixed_options);
        const Matrix diagonal_expected =
            (Matrix(2, 2) << 2.0 * tiny, 0.0, 0.0, 1.0).finished();
        CHECK(diagonal_result.fisher_information == diagonal_expected);
        CHECK(diagonal_result.rank == 2 && diagonal_result.weak_directions.cols() == 0);
        CHECK(diagonal_result.singular_values(0) == 1.0);
        CHECK(diagonal_result.singular_values(1) == 3.0 * 0x1p-538);
        CHECK(std::abs(diagonal_result.log_determinant -
                       (2.0 * std::log(1.5) - 1074.0 * std::log(2.0))) < 1e-11);
    }
    {
        // Each product is below the smallest subnormal, but the two-by-two
        // Gram matrix is exactly representable. Opposing signs yield its
        // nonzero symmetric cross term, with eigenvalues tiny and 3*tiny.
        const double tiny = std::numeric_limits<double>::denorm_min();
        Matrix small = Matrix::Constant(128, 2, 0x1p-540);
        small.col(1).tail(32).setConstant(-0x1p-540);
        const auto result = analyze_parameter_information(small);
        const Matrix expected = (Matrix(2, 2) << 2.0 * tiny, tiny, tiny, 2.0 * tiny).finished();
        CHECK(result.fisher_information == expected);
        CHECK(result.rank == 2 && result.weak_directions.cols() == 0);
        CHECK(result.fisher_information == result.fisher_information.transpose());
        CHECK(std::abs(std::scalbn(result.singular_values(0), 537) - std::sqrt(3.0)) < 1e-14);
        CHECK(std::abs(std::scalbn(result.singular_values(1), 537) - 1.0) < 1e-14);
        CHECK(std::abs(result.log_determinant -
                       (std::log(3.0) - 2148.0 * std::log(2.0))) < 1e-11);
        const Matrix normalized = result.fisher_information.unaryExpr(
            [](double value) { return std::scalbn(value, 1074); });
        CHECK(Eigen::LLT<Matrix>(normalized).info() == Eigen::Success);
    }
    {
        // Already-whitened tall sensitivities: their columns are orthogonal,
        // with norms 2^-537 and 2. A global QR scale previously lost one
        // third of the smaller norm, even though its rank stayed nonzero.
        Matrix design(4, 2);
        design.col(0).setConstant(0x1p-538);
        design.col(1) << 1.0, -1.0, 1.0, -1.0;
        ParameterInformationOptions cutoff;
        cutoff.relative_rank_tolerance = 0x1p-600;
        const double tiny = std::numeric_limits<double>::denorm_min();
        for (bool reverse : {false, true}) {
            if (reverse) {
                design.col(0).swap(design.col(1));
            }
            const auto result = analyze_parameter_information(design, cutoff);
            CHECK(result.rank == 2 && result.weak_directions.cols() == 0);
            CHECK(std::abs(result.singular_values(0) - 2.0) < 1e-14);
            CHECK(std::abs(std::scalbn(result.singular_values(1), 537) - 1.0) < 1e-14);
            CHECK(std::abs(result.log_determinant + 1072.0 * std::log(2.0)) < 1e-11);
            CHECK(result.fisher_information(reverse ? 1 : 0, reverse ? 1 : 0) == tiny);
            CHECK(result.fisher_information(reverse ? 0 : 1, reverse ? 0 : 1) == 4.0);
            CHECK(result.fisher_information(0, 1) == 0.0 &&
                  result.fisher_information(1, 0) == 0.0);

            const auto weak = analyze_parameter_information(design);
            CHECK(weak.rank == 1 && weak.weak_directions.cols() == 1);
            CHECK(std::abs(std::abs(weak.weak_directions(reverse ? 1 : 0, 0)) - 1.0) < 1e-14);
            CHECK(std::abs(weak.weak_directions(reverse ? 0 : 1, 0)) < 1e-14);
        }

        // A zero direction remains unresolved in the original coordinates,
        // even when the QR factor puts that column last.
        Matrix mixed_deficient = Matrix::Zero(4, 3);
        mixed_deficient.col(1).setConstant(0x1p-538);
        mixed_deficient.col(2) << 1.0, -1.0, 1.0, -1.0;
        const auto rank_deficient = analyze_parameter_information(mixed_deficient, cutoff);
        CHECK(rank_deficient.rank == 2 && rank_deficient.weak_directions.cols() == 1);
        CHECK(std::abs(std::abs(rank_deficient.weak_directions(0, 0)) - 1.0) < 1e-14);
        CHECK(rank_deficient.weak_directions.col(0).tail(2).norm() < 1e-14);
        CHECK(!std::isfinite(rank_deficient.log_determinant));

        // Nonorthogonal columns: ||large||^2=4, ||small||^2=4*t^2,
        // their product is 2*t, with t=2^-538. The square of the large
        // singular value rounds to 4, and the small singular value is
        // sqrt(det(A'A)/4)=sqrt(3)*t within binary64 precision.
        design.col(0) << 0x1p-538, 0x1p-538, 0x1p-538, -0x1p-538;
        design.col(1).setOnes();
        for (bool reverse : {false, true}) {
            if (reverse) {
                design.col(0).swap(design.col(1));
            }
            const auto result = analyze_parameter_information(design, cutoff);
            CHECK(result.rank == 2);
            CHECK(std::abs(result.singular_values(0) - 2.0) < 1e-14);
            CHECK(std::abs(std::scalbn(result.singular_values(1), 538) - std::sqrt(3.0)) <
                  1e-14);
            CHECK(std::abs(result.log_determinant -
                           (std::log(3.0) - 1074.0 * std::log(2.0))) < 1e-11);
            CHECK(result.fisher_information(0, 1) == 0x1p-537 &&
                  result.fisher_information(1, 0) == 0x1p-537);
        }
    }
    {
        // Exact represented ordinary integer singular covariance used to
        // acquire a positive rounded correlation pivot and very large Fisher
        // information despite violating the required SPD covariance model.
        const auto invalid_covariance=[](const Matrix& covariance,const char* diagnostic) {
            ParameterInformationOptions q;q.observation_covariance=covariance;
            bool rejected=false;
            try {(void)analyze_parameter_information(Matrix::Identity(covariance.rows(),covariance.cols()),q);}
            catch(const std::invalid_argument& error) {
                rejected=std::string(error.what()).find(diagnostic)!=std::string::npos;
            }
            CHECK(rejected);
        };
        Matrix singular2(2,2);singular2<<27.,9.,9.,3.;
        invalid_covariance(singular2,"exact principal minor");
        Matrix singular3(3,3);singular3<<1.,0.,1.,0.,1.,1.,1.,1.,2.;
        invalid_covariance(singular3,"exact principal minor");
        Matrix indefinite(2,2);indefinite<<1.,std::nextafter(1.,2.),std::nextafter(1.,2.),1.;
        invalid_covariance(indefinite,"exact principal minor");

        // A genuinely positive pivot one ulp from singular is distinct.
        // Compare with the explicit inverse, not another rounded Cholesky.
        const double rho=std::nextafter(1.,0.);
        Matrix near2(2,2);near2<<1.,rho,rho,1.;
        const double inverse_det=1./(1.-rho)/(1.+rho);
        Matrix reference2(2,2);reference2<<1.,-rho,-rho,1.;reference2*=inverse_det;
        ParameterInformationOptions options2;options2.observation_covariance=near2;
        const auto two=analyze_parameter_information(Matrix::Identity(2,2),options2);
        CHECK(two.rank==2);
        CHECK((two.fisher_information-reference2).cwiseAbs().maxCoeff()<=4e-15*inverse_det);
        const Matrix aligned2=Matrix::Ones(2,1);
        CHECK(std::abs(analyze_parameter_information(aligned2,options2).fisher_information(0,0)-
                       2./(1.+rho))<4e-15);
        // Keep a reversible congruence under very different observation units.
        Matrix unit2=Matrix::Zero(2,2);unit2.diagonal()<<0x1p400,0x1p-400;
        options2.observation_covariance=unit2*near2*unit2;
        const auto scaled_two=analyze_parameter_information(unit2,options2);
        CHECK((scaled_two.fisher_information-reference2).cwiseAbs().maxCoeff()<=4e-15*inverse_det);
        CHECK(scaled_two.rank==2);

        Matrix near3=singular3;near3(2,2)=std::nextafter(2.,3.);
        const double inverse_delta=1./(near3(2,2)-2.);
        Matrix reference3(3,3);
        reference3<<1.+inverse_delta,inverse_delta,-inverse_delta,
                     inverse_delta,1.+inverse_delta,-inverse_delta,
                     -inverse_delta,-inverse_delta,inverse_delta;
        ParameterInformationOptions options3;options3.observation_covariance=near3;
        const auto three=analyze_parameter_information(Matrix::Identity(3,3),options3);
        CHECK(three.rank==3);
        CHECK((three.fisher_information-reference3).cwiseAbs().maxCoeff()<=4e-15*inverse_delta);
        Matrix aligned3(3,1);aligned3<<1.,0.,1.;
        CHECK(std::abs(analyze_parameter_information(aligned3,options3).fisher_information(0,0)-1.)<4e-15);
        Matrix unit3=Matrix::Zero(3,3);unit3.diagonal()<<0x1p400,0x1p-400,0x1p300;
        options3.observation_covariance=unit3*near3*unit3;
        const auto scaled_three=analyze_parameter_information(unit3,options3);
        CHECK(scaled_three.rank==3);
        CHECK((scaled_three.fisher_information-reference3).cwiseAbs().maxCoeff()<=4e-15*inverse_delta);

        // A larger near-zero pivot is unresolved, not automatically a proof
        // that the covariance was singular. A well-resolved SPD counterpart
        // still uses the ordinary factorization.
        Matrix X(4,3);X.topRows(3).setIdentity();X.bottomRows(1).setOnes();
        Matrix larger=X*X.transpose();
        invalid_covariance(larger,"numerically unresolved");
        larger(3,3)=std::nextafter(larger(3,3),4.);
        invalid_covariance(larger,"numerically unresolved");
        larger.diagonal().array()+=1.;
        ParameterInformationOptions regular;regular.observation_covariance=larger;
        const auto ordinary=analyze_parameter_information(Matrix::Identity(4,4),regular);
        const Matrix expected=larger.llt().solve(Matrix::Identity(4,4));
        CHECK(ordinary.rank==4&&(ordinary.fisher_information-expected).norm()<1e-12);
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
