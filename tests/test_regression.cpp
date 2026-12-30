#include <control_library/regression.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

using namespace control_library;

namespace {
void check(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
void near(double actual, double expected, double tolerance, const char* message) {
    check(std::isfinite(actual) && std::abs(actual - expected) <= tolerance, message);
}

void test_diagonal_covariance() {
    constexpr double small = 1e-100, large = 1e100;
    Matrix x(2, 1);
    x << small, large;
    const Eigen::Vector2d y(small, 3. * large);
    const Matrix noise = Eigen::Vector2d(small * small, 4. * large * large).asDiagonal();
    const auto gls = generalized_least_squares(x, y, noise);
    check(gls.complete() && gls.rank == 1, "Diagonal GLS accepts mixed measurement units");
    // The whitened design is [1, 1/2] and the whitened observation is [1, 3/2].
    near(gls.coefficients(0), 7. / 5., 1e-13, "Mixed-scale diagonal GLS coefficient");
    near(gls.coefficient_covariance(0, 0), 4. / 5., 1e-13, "Mixed-scale diagonal GLS variance");
    near(gls.residual(0) / small, -2. / 5., 1e-13, "Small-unit diagonal GLS residual");
    near(gls.residual(1) / large, 8. / 5., 1e-13, "Large-unit diagonal GLS residual");

    const auto bayes = bayesian_linear_regression(
        x, y, noise, Vector::Constant(1, -1.), Matrix::Constant(1, 1, 2.));
    check(bayes.complete() && bayes.rank == 1, "Diagonal Bayesian regression completes");
    near(bayes.coefficients(0), 5. / 7., 1e-13, "Mixed-scale diagonal Bayesian mean");
    near(bayes.coefficient_covariance(0, 0), 4. / 7., 1e-13, "Mixed-scale diagonal Bayesian variance");
    near(bayes.residual(0) / small, 2. / 7., 1e-13, "Small-unit diagonal Bayesian residual");
    near(bayes.residual(1) / large, 16. / 7., 1e-13, "Large-unit diagonal Bayesian residual");

    // Tiny entries in observation units still encode a correlation of 1/2.
    // Direct application of the inverse normalized covariance gives mean 0
    // and variance 1/4. Ignoring the correlation would give mean 1/5.
    Matrix correlated(2, 2);
    correlated << 1., 0.5, 0.5, 1.;
    correlated *= small * small;
    x << small, 2. * small;
    const auto tiny_correlation =
        generalized_least_squares(x, Eigen::Vector2d(small, 0.), correlated);
    check(tiny_correlation.complete(), "Tiny nonzero covariance entries remain correlated");
    near(tiny_correlation.coefficients(0), 0., 1e-13, "Tiny covariance GLS coefficient");
    near(tiny_correlation.coefficient_covariance(0, 0), 1. / 4., 1e-13,
         "Tiny covariance GLS variance");
}
void test_zero_whitened_constant_rows() {
    Matrix x(3,2);
    x << 0.,0.,-3.,3.,-5.,0.;
    const Vector y=(Vector(3)<<1e15,3.,-5.).finished();
    const Matrix noise=Matrix::Identity(3,3),prior=Matrix::Identity(2,2);
    const Vector expected=(Vector(2)<<1.,2.).finished();
    // Two informative equations with exact solution (1,2). X'X
    // = [[34,-9],[-9,9]], giving an independent covariance oracle.
    Matrix expected_cov(2,2);
    expected_cov<<9.,9.,9.,34.;expected_cov/=225.;
    const auto gls=generalized_least_squares(x,y,noise);
    check(gls.complete() && gls.rank==2 && gls.coefficients.isApprox(expected,1e-13) &&
              gls.coefficient_covariance.isApprox(expected_cov,1e-13) &&
              gls.residual(0)==y(0) && gls.residual.tail(2).norm()<1e-12,
          "GLS zero whitened row must affect only constant objective and original residual");
    // Proper prior mean at the same exact solution; posterior covariance
    // is (X'X+I)^-1 = [[10,9],[9,35]]/269.
    Matrix posterior_cov(2,2);
    posterior_cov<<10.,9.,9.,35.;posterior_cov/=269.;
    const auto bayes=bayesian_linear_regression(x,y,noise,expected,prior);
    check(bayes.complete() && bayes.rank==2 && bayes.coefficients.isApprox(expected,1e-13) &&
              bayes.coefficient_covariance.isApprox(posterior_cov,1e-13) &&
              bayes.residual(0)==y(0) && bayes.residual.tail(2).norm()<1e-12,
          "Bayesian augmented SVD retains proper prior and constant original residual");

    // A raw zero design row can become nonzero AFTER correlated whitening.
    // R^-1=(4/3)*[[1,-.5],[-.5,1]], so X'R^-1*y=4 and
    // X'R^-1*X=4/3. Never mask that row before the triangular solve.
    Matrix correlated(2,2);correlated<<1.,.5,.5,1.;
    Matrix raw_zero(2,1);raw_zero<<1.,0.;
    const Vector observed=(Vector(2)<<5.,4.).finished();
    const auto correlated_gls=generalized_least_squares(raw_zero,observed,correlated);
    near(correlated_gls.coefficients(0),3.,1e-13,"Raw zero row still informs correlated GLS");
    near(correlated_gls.coefficient_covariance(0,0),.75,1e-13,"Correlated GLS covariance");
    near(correlated_gls.residual(1),4.,1e-13,"Correlated GLS original residual");
    const auto correlated_bayes=bayesian_linear_regression(raw_zero,observed,correlated,
                                                            Vector::Zero(1),Matrix::Identity(1,1));
    near(correlated_bayes.coefficients(0),12./7.,1e-13,"Correlated posterior mean");
    near(correlated_bayes.coefficient_covariance(0,0),3./7.,1e-13,"Correlated posterior variance");

    // Conversely this raw nonzero second row is exactly eliminated by
    // L^{-1}: x1=0.5*x0, L10=0.5. Only its whitened response is constant,
    // while original residuals must include the actual original row.
    Matrix dependent(3,2);dependent<<-3.,3.,-1.5,1.5,-5.,0.;
    Matrix mixed=Matrix::Identity(3,3);mixed(0,1)=mixed(1,0)=.5;
    const Vector mixed_y=(Vector(3)<<3.,1e15,-5.).finished();
    const auto transformed=generalized_least_squares(dependent,mixed_y,mixed);
    check(transformed.complete() && transformed.rank==2 &&
              transformed.coefficients.isApprox(expected,1e-13) &&
              transformed.coefficient_covariance.isApprox(expected_cov,1e-13) &&
              std::abs(transformed.residual(1)-(mixed_y(1)-1.5))<.25,
          "A true zero row after correlated whitening is constant only in transformed system");

    // Wide rank-one fit: equation (1,2,2)'b=9 has the exact minimum norm
    // solution (1,2,2), while the zero row and deficient rank are retained.
    Matrix wide(2,3);wide<<0.,0.,0.,1.,2.,2.;
    const Vector wy=(Vector(2)<<-1e15,9.).finished();
    const auto minimum=generalized_least_squares(wide,wy,Matrix::Identity(2,2));
    check(!minimum.complete() && minimum.rank==1 &&
              minimum.coefficients.isApprox((Vector(3)<<1.,2.,2.).finished(),1e-13) &&
              minimum.residual(0)==wy(0) && !minimum.coefficient_covariance.allFinite(),
          "Wide deficient GLS preserves minimum norm, unavailable covariance and residual");
    // The mask excludes exactly zero rows, never near-zero physical features.
    Matrix tiny(3,2);tiny<<0x1p-40,0.,1.,0.,0.,1.;
    const Vector tiny_y=(Vector(3)<<0x1p40,0.,2.).finished();
    const auto tiny_fit=generalized_least_squares(tiny,tiny_y,noise);
    check(tiny_fit.complete() && tiny_fit.coefficients.isApprox(expected,1e-12),
          "Any nonzero whitened design contribution remains informative");
}

void test_extreme_tall_column_scales() {
    const Matrix noise = Matrix::Identity(4,4);
    for (int exponent : {100,250,300,400,500}) {
        const double large=std::scalbn(1.0,exponent), small=std::scalbn(1.0,-exponent);
        Matrix X(4,2); X << large,0, -large,0, 0,small, 0,-small;
        Vector y(4); y << large,-large,3*small,-3*small;
        const auto verify = [&](const LinearRegressionResult& fit, bool swapped, bool posterior) {
            check(fit.complete() && fit.rank==2, "Severely mixed tall GLS/Bayes full rank and covariance");
            const Eigen::Index big_index=swapped?1:0, tiny_index=swapped?0:1;
            const double information=posterior?3.0:2.0;
            near(fit.coefficients(big_index), posterior?4./3:1., 1e-13, "Mixed-column large-direction coefficient");
            near(fit.coefficients(tiny_index), posterior?10./3:3., 1e-13, "Mixed-column small-direction coefficient");
            const double var_big=std::scalbn(1./information,-2*exponent), var_tiny=std::scalbn(1./information,2*exponent);
            near(fit.coefficient_covariance(big_index,big_index)/var_big,1.,2e-13,"Mixed-column large-direction variance");
            near(fit.coefficient_covariance(tiny_index,tiny_index)/var_tiny,1.,2e-13,"Mixed-column small-direction variance");
            near(fit.coefficient_covariance(big_index,tiny_index)*information,0.,1e-13,"Mixed-column orthogonal covariance");
            check(fit.coefficient_covariance(big_index,tiny_index)==fit.coefficient_covariance(tiny_index,big_index),"Mixed-column covariance symmetry");
        };
        const auto gls=generalized_least_squares(X,y,noise,0.0);
        verify(gls,false,false);
        near(gls.residual(0)/large,0.,2e-13,"Large raw residual scale");
        near(gls.residual(2)/small,0.,2e-13,"Small raw residual scale");
        Matrix swapped=X.rowwise().reverse();
        verify(generalized_least_squares(swapped,y,noise,0.0),true,false);
        // Independent Gaussian conditioning: prior information along each
        // direction is one scaled observation; the data contribute two.
        const Matrix prior=(Vector(2)<<std::scalbn(1.0,-2*exponent),std::scalbn(1.0,2*exponent)).finished().asDiagonal();
        const Vector prior_mean=(Vector(2)<<2.,4.).finished();
        verify(bayesian_linear_regression(X,y,noise,prior_mean,prior,0.0),false,true);
        const Matrix prior_swapped=prior.colwise().reverse().rowwise().reverse();
        verify(bayesian_linear_regression(swapped,y,noise,prior_mean.reverse(),prior_swapped,0.0),true,true);
        const auto truncated=generalized_least_squares(X,y,noise,1e-10);
        check(!truncated.complete() && truncated.rank==1 && !truncated.coefficient_covariance.allFinite(),
              "Orthogonal mode solve must not change caller's physical SVD cutoff");
        near(truncated.coefficients(0),1.,1e-13,"Truncated retained coordinate");
        near(truncated.coefficients(1),0.,1e-13,"Truncated weak coordinate");
    }

    // Non-disjoint orthogonal support. The observations excite only the
    // tiny column, so the exact coefficients are representable despite
    // the other direction's vastly larger physical scale.
    const double large=0x1p400, small=0x1p-400;
    Matrix overlapping(4,2);
    overlapping << large,small, large,-small, -large,small, -large,-small;
    const Vector y=3.*overlapping.col(1);
    const auto fit=generalized_least_squares(overlapping,y,noise,0.0);
    check(fit.complete() && fit.rank==2,"Overlapping orthogonal mixed-scale regressors");
    near(fit.coefficients(0)*(large/small),0.,1e-13,"Absent large-column physical response");
    near(fit.coefficients(1),3.,1e-13,"Overlapping weak coefficient");
    near(fit.coefficient_covariance(0,0)/0x1p-802,1.,2e-13,"Overlapping large-column covariance");
    near(fit.coefficient_covariance(1,1)/0x1p798,1.,2e-13,"Overlapping small-column covariance");
    near(fit.coefficient_covariance(0,1)*4.,0.,1e-13,"Overlapping orthogonal cross-covariance");
    check((fit.residual/small).norm()<1e-12,"Overlapping weak-signal residual");

    // Exact dependence must not become identifiable through extreme scaling.
    // Nonorthogonal columns retain the original truncated SVD solution.
    Matrix dependent=overlapping;
    dependent.col(1)=dependent.col(0)*0x1p-800;
    const Vector response=dependent.col(0);
    const auto deficient=generalized_least_squares(dependent,response,noise,0.0);
    check(!deficient.complete() && deficient.rank==1 && !deficient.coefficient_covariance.allFinite(),
          "Exact duplicate directions must not fabricate rank");
    near(deficient.coefficients(0),1.,1e-13,"Dependent retained direction");
    // Cross moment 2^-1200 rounds to zero in binary64, but is not exactly
    // zero. The exact cross-product certificate must not admit these columns
    // to the orthogonal shortcut. This is intentionally a conservatively
    // unresolved general SVD case, not an orthogonal reconstruction.
    Matrix diagonal_like(4,2); diagonal_like << large,0., 0.,small, 0x1p-600,0x1p-600, 0.,0.;
    check(diagonal_like.col(0).dot(diagonal_like.col(1))==0.0,"Underflowing cross-moment fixture");
    const auto resolved=generalized_least_squares(diagonal_like,diagonal_like.col(0),noise,0.0);
    check(resolved.complete() && resolved.rank==2,"Nonorthogonal diagonal-like case remains resolvable");
    // Add paired observations in both directions. The original tall QR
    // loses the tiny norm in this independently confirmed fixture. A
    // rounded-zero orthogonality test would spuriously enable the shortcut.
    Matrix almost(5,2); almost << large,0., -large,0., 0.,small, 0.,-small, 0x1p-600,0x1p-600;
    check(almost.col(0).dot(almost.col(1))==0.0,"Underflowing nonorthogonal paired fixture");
    const auto unresolved=generalized_least_squares(almost,almost.col(0),Matrix::Identity(5,5),0.0);
    check(!unresolved.complete() && unresolved.rank==1,"Rounded-zero nonorthogonal cross moment cannot activate shortcut");
    // A structural zero column cannot erase a second independent, very
    // small physical direction: report rank two and a zero null coordinate.
    Matrix with_zero(4,3);with_zero<<large,0.,0.,-large,0.,0.,0.,small,0.,0.,-small,0.;
    Vector response_two(4);response_two<<large,-large,3*small,-3*small;
    const auto partial=generalized_least_squares(with_zero,response_two,noise,0.0);
    check(!partial.complete() && partial.rank==2 && !partial.coefficient_covariance.allFinite(),"Zero column does not erase weak independent direction");
    near(partial.coefficients(0),1.,1e-13,"Zero-column strong coefficient");
    near(partial.coefficients(1),3.,1e-13,"Zero-column weak coefficient");
    near(partial.coefficients(2),0.,0.,"Minimum norm null coordinate");
}
void test_two_stage_least_squares() {
    // Orthogonal deterministic modes: the observed regressor contains an
    // endogenous error. The instrument is orthogonal to that error.
    const Vector ones = Vector::Ones(8);
    const Vector z = (Vector(8) << 1., 1., -1., -1., 1., 1., -1., -1.).finished();
    const Vector e = (Vector(8) << 1., -1., 1., -1., 1., -1., 1., -1.).finished();
    const Vector extra = (Vector(8) << 1., -1., -1., 1., 1., -1., -1., 1.).finished();
    Matrix design(8, 2), instruments(8, 2);
    design.col(0) = instruments.col(0) = ones;
    design.col(1) = 2.0 * z + e;
    instruments.col(1) = z;
    const Vector y = ones + 3.0 * design.col(1) + e;
    const Vector expected = (Vector(2) << 1.0, 3.0).finished();

    TwoStageLeastSquaresOptions known;
    known.observation_variance = 2.0;
    const auto fit = two_stage_least_squares(design, y, instruments, known);
    check(fit.complete() && fit.instrument_rank == 2 && fit.regression.rank == 2 &&
              fit.instrument_singular_values.size() == 2 &&
              fit.projected_singular_values.size() == 2,
          "Independent instruments identify both regressors");
    check(fit.regression.coefficients.isApprox(expected, 1e-13) &&
              fit.regression.residual.isApprox(e, 1e-13),
          "IV recovers structural coefficients despite endogenous regressor errors");
    // X'P_Z X = diag(8,32), and the supplied noise variance is 2.
    const Matrix known_covariance = (Vector(2) << 0.25, 0.0625).finished().asDiagonal();
    check(fit.regression.coefficient_covariance.isApprox(known_covariance, 1e-13) &&
              fit.observation_variance == 2.0 && !fit.observation_variance_estimated,
          "Known homoscedastic variance determines covariance without a residual multiplier");

    const auto ordinary = generalized_least_squares(design, y, 2.0 * Matrix::Identity(8, 8));
    near(ordinary.coefficients(1), 3.2, 1e-13,
         "Ordinary regression absorbs part of the endogenous error");
    const auto own_instruments = two_stage_least_squares(design, y, design, known);
    check(own_instruments.complete() &&
              own_instruments.regression.coefficients.isApprox(ordinary.coefficients, 1e-13) &&
              own_instruments.regression.coefficient_covariance.isApprox(
                  ordinary.coefficient_covariance, 1e-13),
          "With X itself as instrument space, 2SLS agrees with ordinary least squares");

    const auto estimated = two_stage_least_squares(design, y, instruments);
    // Structural residual e has squared norm 8, even though its projection is
    // zero. The estimate uses 8/(8-2), not projected residual energy.
    check(estimated.complete() && estimated.observation_variance_estimated,
          "Residual-based 2SLS variance estimate is available");
    near(estimated.observation_variance, 4.0 / 3.0, 1e-13, "Structural residual variance");
    const Matrix estimated_covariance = (Vector(2) << 1.0 / 6.0, 1.0 / 24.0).finished().asDiagonal();
    check(estimated.regression.coefficient_covariance.isApprox(estimated_covariance, 1e-13),
          "Estimated covariance uses the structural residual variance");

    Matrix redundant(8, 4);
    redundant.col(0) = 1e-100 * ones;
    redundant.col(1) = 1e100 * z;
    redundant.col(2) = 3.0 * z;
    redundant.col(3) = 2.0 * ones - z;
    const auto equivalent = two_stage_least_squares(design, y, redundant, known);
    check(equivalent.complete() && equivalent.instrument_rank == 2 &&
              equivalent.regression.coefficients.isApprox(expected, 1e-13) &&
              equivalent.regression.coefficient_covariance.isApprox(known_covariance, 1e-13),
          "Redundant instruments and very different instrument units retain the same space");

    Matrix overidentified(8, 3);
    overidentified.leftCols(2) = instruments;
    overidentified.col(2) = extra;
    const auto over = two_stage_least_squares(design, y, overidentified, known);
    check(over.complete() && over.instrument_rank == 3 && over.regression.rank == 2 &&
              over.regression.coefficients.isApprox(expected, 1e-13) &&
              over.regression.coefficient_covariance.isApprox(known_covariance, 1e-13),
          "An additional independent, exogenous instrument preserves the exact fit");

    // Two independent instruments do not guarantee that the projected
    // regressor has full rank: the extra instrument is irrelevant to x.
    Matrix irrelevant(8, 2);
    irrelevant.col(0) = ones;
    irrelevant.col(1) = extra;
    const auto under = two_stage_least_squares(design, y, irrelevant, known);
    check(!under.complete() && under.instrument_rank == 2 && under.regression.rank == 1 &&
              !under.regression.coefficient_covariance.allFinite(),
          "Projected rank deficiency is diagnosed separately from instrument rank");
    check(under.regression.coefficients.isApprox((Vector(2) << 1.0, 0.0).finished(), 1e-13),
          "Underidentified fit returns the truncated minimum-norm coefficients");
    const auto no_relevance = two_stage_least_squares(e, y, ones, known);
    check(!no_relevance.complete() && no_relevance.instrument_rank == 1 &&
              no_relevance.regression.rank == 0 &&
              no_relevance.regression.coefficients.isZero(0.0),
          "An instrument orthogonal to the entire regressor supplies no identifying information");
    const Vector orthogonal = (Vector(3) << 1.0, 1.0, -2.0).finished();
    const auto no_relevance_odd = two_stage_least_squares(
        orthogonal, Vector::Ones(3), Vector::Ones(3), known);
    check(!no_relevance_odd.complete() && no_relevance_odd.instrument_rank == 1 &&
              no_relevance_odd.regression.rank == 0,
          "Projection roundoff cannot manufacture relevance in an exactly orthogonal regressor");
    for (int a = 1; a <= 8; ++a) {
        for (int b = 1; b <= 8; ++b) {
            Vector exact_instrument(3), exact_regressor(3);
            exact_instrument << a, b, 1.0;
            exact_regressor << b, -a, 0.0;
            const auto null_moment = two_stage_least_squares(
                exact_regressor, Vector::Ones(3), exact_instrument, known);
            check(!null_moment.complete() && null_moment.regression.rank == 0,
                  "Exact zero instrument moments cannot be promoted by SVD projection roundoff");
        }
    }
    const Vector weak_regressor = (Vector(3) << 1.0, -1.0, 0x1p-48).finished();
    const auto weak = two_stage_least_squares(
        weak_regressor, 2.0 * weak_regressor, Vector::Ones(3), known);
    check(weak.complete() && weak.regression.rank == 1 &&
              weak.projected_singular_values(0) > 0.0,
          "The exact zero check preserves a genuinely nonzero weak instrument moment");
    near(weak.regression.coefficients(0), 2.0, 1e-13, "Weak but nonzero instrument fit");

    const Vector response_instrument = (Vector(3) << 1.0, 2.0, 1.0).finished();
    const Vector orthogonal_response = (Vector(3) << 2.0, -1.0, 0.0).finished();
    const auto zero_response = two_stage_least_squares(
        response_instrument, orthogonal_response, response_instrument, known);
    check(zero_response.complete() && zero_response.regression.coefficients(0) == 0.0 &&
              zero_response.regression.residual == orthogonal_response,
          "Exactly orthogonal response moments remain zero after instrument projection");
    const auto zero = two_stage_least_squares(design, y, Matrix::Zero(8, 2), known);
    check(!zero.complete() && zero.instrument_rank == 0 && zero.regression.rank == 0 &&
              zero.regression.coefficients.isZero(0.0) && zero.regression.residual == y &&
              !zero.regression.coefficient_covariance.allFinite(),
          "Zero instrument space retains the explicit no-information fit");

    // A just-identified square data set can recover point coefficients, but
    // cannot estimate an error variance without residual degrees of freedom.
    const Matrix square = Matrix::Identity(2, 2);
    const Vector square_y = (Vector(2) << 2.0, -3.0).finished();
    const auto no_dof = two_stage_least_squares(square, square_y, square);
    check(!no_dof.complete() && no_dof.regression.rank == 2 &&
              no_dof.regression.coefficients == square_y &&
              std::isnan(no_dof.observation_variance) &&
              !no_dof.regression.coefficient_covariance.allFinite(),
          "A variance estimate is unavailable without residual degrees of freedom");
    const auto square_known = two_stage_least_squares(square, square_y, square, known);
    check(square_known.complete() && square_known.regression.coefficients == square_y &&
              square_known.regression.coefficient_covariance.isApprox(2.0 * square, 1e-14),
          "A known variance supports a just-identified fit");
    const Matrix exact_design = (Matrix(2, 1) << 1.0, 0.0).finished();
    const auto exact = two_stage_least_squares(exact_design, 2.0 * exact_design.col(0), exact_design);
    check(exact.complete() && exact.observation_variance_estimated &&
              exact.observation_variance == 0.0 && exact.regression.coefficient_covariance.isZero(0.0),
          "An exact structural fit yields a zero residual variance estimate");

    // Compute covariance from the known deviation and singular factors
    // together, without constructing an unrepresentable unit-variance inverse.
    for (bool small_design : {true, false}) {
        const double magnitude = small_design ? 1e-180 : 1e180;
        const Matrix scaled = Matrix::Constant(2, 1, magnitude);
        TwoStageLeastSquaresOptions scaled_options;
        scaled_options.observation_variance = small_design ? 1e-100 : 1e100;
        const auto scaled_fit = two_stage_least_squares(
            scaled, 2.0 * scaled.col(0), Matrix::Ones(2, 1), scaled_options);
        const double expected_variance = small_design ? 0.5e260 : 0.5e-260;
        check(scaled_fit.complete() && scaled_fit.regression.rank == 1,
              "Known variance scaling preserves representable coefficient covariance");
        near(scaled_fit.regression.coefficients(0), 2.0, 1e-13, "Extreme-scale IV estimate");
        near(scaled_fit.regression.coefficient_covariance(0, 0) / expected_variance,
             1.0, 1e-13, "Extreme-scale IV covariance");
    }

    const auto must_reject = [&](const Matrix& z_matrix, TwoStageLeastSquaresOptions options) {
        bool rejected = false;
        try {
            (void)two_stage_least_squares(design, y, z_matrix, options);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected, "Invalid instrumental-variable data or options are rejected");
    };
    must_reject(Matrix::Ones(7, 2), known);
    Matrix nonfinite = instruments;
    nonfinite(0, 0) = std::numeric_limits<double>::quiet_NaN();
    must_reject(nonfinite, known);
    auto invalid = known;
    invalid.observation_variance = 0.0;
    must_reject(instruments, invalid);
    invalid = known;
    invalid.instrument_rank_tolerance = 1.0;
    must_reject(instruments, invalid);
    invalid = known;
    invalid.relative_rank_tolerance = -0.5;
    must_reject(instruments, invalid);
}
} // namespace

void test_original_residual_and_covariance_range() {
    const auto exact_returned_residual=[](const LinearRegressionResult& fit,int exponent) {
        // The large, nearby returned coefficients satisfy Sterbenz's exact
        // subtraction condition. A binary power then cancels the shared large
        // raw terms before the independent unit-scale coefficient is added.
        check(fit.coefficients(0)>0.0 && fit.coefficients(2)>0.0 &&
              fit.coefficients(0)/fit.coefficients(2)>.5 && fit.coefficients(0)/fit.coefficients(2)<2.,
              "Finite nearby physical coefficients for independent residual oracle");
        const double expected=-(std::scalbn(fit.coefficients(0)-fit.coefficients(2),exponent)+fit.coefficients(1));
        check(std::isfinite(expected) && fit.residual(3)==expected,
              "Raw diagnostic equals exact residual of the returned coefficients");
    };
    Matrix x=Matrix::Zero(4,3);x.topRows(3).setIdentity();x.row(3)<<0x1p60,1.,-0x1p60;
    Vector y=Vector::Ones(4);y(3)=0.;Matrix r=Matrix::Identity(4,4);r(3,3)=0x1p120;
    auto fit=generalized_least_squares(x,y,r);
    check(fit.complete()&&fit.rank==3,"GLS rank with very different raw observation units");
    exact_returned_residual(fit,60);
    auto bayes=bayesian_linear_regression(x,y,r,Vector::Ones(3),Matrix::Identity(3,3));
    check(bayes.complete()&&bayes.rank==3,"Bayesian rank preserved");
    exact_returned_residual(bayes,60);

    // Whitened rows are well scaled, even though opposite raw products
    // individually exceed binary64 when the finite model is evaluated.
    Matrix wide=Matrix::Zero(4,3);wide.topRows(3)=0x1p500*Matrix::Identity(3,3);
    wide.row(3)<<0x1p1010,1.,-0x1p1010;
    Vector yw=Vector::Constant(4,0x1p520);yw(3)=0.;Matrix rw=Matrix::Identity(4,4);rw(3,3)=0x1p1020;
    auto wide_fit=generalized_least_squares(wide,yw,rw);
    check(wide_fit.complete()&&wide_fit.rank==3,"Finite raw residual survives overflowing products");
    exact_returned_residual(wide_fit,1010);

    // Orthogonal instruments observe only the first three rows, so their
    // projected solution is exactly (1,1,1). The fourth-row *structural*
    // residual is -1, not zero after rounding a large raw dot product.
    Matrix instruments=Matrix::Zero(4,3);instruments.topRows(3).setIdentity();
    TwoStageLeastSquaresOptions known;known.observation_variance=1.;
    auto iv=two_stage_least_squares(x,y,instruments,known);
    check(iv.complete()&&iv.regression.rank==3&&iv.regression.coefficients.isOnes(0.) &&
              iv.regression.residual(3)==-1.,"2SLS known-variance structural residual");
    auto estimated=two_stage_least_squares(x,y,instruments);
    check(estimated.complete()&&estimated.observation_variance_estimated&&estimated.observation_variance==1.&&
              estimated.regression.coefficient_covariance.isIdentity(0.),
          "Recovered structural residual prevents a false zero estimated variance/covariance");
    const double largest=std::numeric_limits<double>::max(),tiny=std::numeric_limits<double>::denorm_min();
    Matrix ivwide=x;ivwide.row(3)<<largest,1.,-largest;
    Vector yy=Vector::Constant(4,2.);yy(3)=0.;
    auto wide_iv=two_stage_least_squares(ivwide,yy,instruments,known);
    check(wide_iv.complete()&&wide_iv.regression.residual(3)==-2.,
          "2SLS raw opposite overflows cancel before rounding");
    ivwide.row(3)<<largest,0.,0.;
    bool overflow=false;
    try {(void)two_stage_least_squares(ivwide,yy,instruments,known);}
    catch(const std::runtime_error&){overflow=true;}
    check(overflow,"Genuinely unrepresentable raw residual still rejected");

    // Single active products are recovered by fused subtraction. Two
    // half-denormal products add before final rounding of the residual.
    Matrix single(2,1);single<<1.,1.+0x1p-52;
    Vector single_y(2);single_y<<1.-0x1p-52,1.;
    const auto one_product=two_stage_least_squares(single,single_y,(Matrix(2,1)<<1.,0.).finished(),known);
    check(one_product.complete()&&one_product.regression.residual(1)==0x1p-104,
          "Fused one-product residual preserves rounded-product difference");
    Matrix half=Matrix::Zero(3,2);half.topRows(2).setIdentity();half.row(2).setConstant(tiny);
    Matrix half_iv=Matrix::Zero(3,2);half_iv.topRows(2).setIdentity();
    const auto two_products=two_stage_least_squares(half,(Vector(3)<<.5,.5,0.).finished(),half_iv,known);
    check(two_products.complete()&&two_products.regression.residual(2)==-tiny,
          "Exact residual accumulates two half-denormal products");

    // Independent dimensionless two-by-two Gram inverse, then rescale the
    // *finished covariance* to physical units. Both positive diagonals
    // round to one denormal although separate squared-factor entries do not.
    Matrix q(2,2);q<<.6,-.8,.8,.6;
    Matrix a=(Vector(2)<<1.1*0x1p537,1.2*0x1p537).finished().asDiagonal()*q.transpose();
    const Matrix unit=a/0x1p537, gram=unit.transpose()*unit;
    const double det=gram(0,0)*gram(1,1)-gram(0,1)*gram(1,0);
    Matrix expected=(Matrix(2,2)<<gram(1,1),-gram(0,1),-gram(1,0),gram(0,0)).finished()/det;
    expected=expected.unaryExpr([](double v){return std::scalbn(v,-1074);});
    check(expected(0,0)==tiny&&expected(1,1)==tiny&&expected(0,1)==0.,"Independent tiny covariance reference");
    const auto verify_covariance=[&](const LinearRegressionResult& result) {
        check(result.complete()&&result.rank==2&&result.coefficient_covariance==expected,
              "Representable subnormal physical covariance is available without changing rank");
    };
    verify_covariance(generalized_least_squares(a,Vector::Zero(2),Matrix::Identity(2,2)));
    verify_covariance(bayesian_linear_regression(a,Vector::Zero(2),Matrix::Identity(2,2),Vector::Zero(2),Matrix::Identity(2,2)));
    verify_covariance(two_stage_least_squares(a,Vector::Zero(2),Matrix::Identity(2,2),known).regression);
    const auto too_small=generalized_least_squares(0x1p600*Matrix::Identity(2,2),Vector::Zero(2),Matrix::Identity(2,2));
    check(!too_small.complete()&&too_small.rank==2&&!too_small.coefficient_covariance.allFinite(),
          "A genuinely unrepresentable positive covariance is not fabricated");
}

void test_scalar_iv_original_moments() {
    // Exactly identified scalar coefficient and known-variance covariance
    // are z'y/z'x and sigma²*z'z/(z'x)². Changing row order must not turn a
    // nonzero severe raw cancellation into another projected coefficient.
    for (double unit:{1.,-1.,0x1p300,-0x1p-300}) {
        Matrix Z=Matrix::Constant(3,1,unit),X=Matrix::Ones(3,1);
        std::array<double,3> values{-1e16,1.5,1e16};
        TwoStageLeastSquaresOptions o;o.observation_variance=1.;
        do {
            Vector y=Eigen::Map<Vector>(values.data(),3);
            const auto response=two_stage_least_squares(Matrix::Ones(3,1),y,Z,o);
            check(response.complete()&&response.regression.rank==1&&response.regression.coefficients[0]==.5,
                  "Scalar 2SLS exact nonzero numerator moment survives row order and instrument units");
            near(response.regression.coefficient_covariance(0,0),1./3.,2e-15,"Scalar exact-identified covariance (safe denominator)");
            X.col(0)=y;
            const auto denominator=two_stage_least_squares(X,Vector::Ones(3),Z,o);
            check(denominator.complete()&&denominator.regression.rank==1&&denominator.regression.coefficients[0]==2.,
                  "Scalar 2SLS exact nonzero denominator moment survives row order and instrument units");
            near(denominator.projected_singular_values(0),std::sqrt(.75),2e-15,"Restored scalar projected singular value");
            near(denominator.regression.coefficient_covariance(0,0),4./3.,5e-15,"Restored scalar known-variance coefficient covariance");
            auto both=two_stage_least_squares(X,2.*y,Z,o);
            check(both.complete()&&both.regression.coefficients[0]==2.,"Both severe exact raw moments recover consistent scalar ratio");
        }while(std::next_permutation(values.begin(),values.end()));
    }
    Matrix Z=Matrix::Ones(3,1),X=Matrix::Ones(3,1);
    TwoStageLeastSquaresOptions o;o.observation_variance=1.;
    const double tiny=std::numeric_limits<double>::denorm_min();
    Vector y(3);y<<-1e16,2.*tiny,1e16;
    const auto subnormal=two_stage_least_squares(X,y,Z,o);
    check(subnormal.complete()&&subnormal.regression.coefficients[0]==tiny,
          "Scalar 2SLS ratio rounded after exact signed raw moment accumulation");
    y<<-1e16,1e16,0.;X.col(0)=y;
    const auto zero=two_stage_least_squares(X,Vector::Ones(3),Z,o);
    check(!zero.complete()&&zero.regression.rank==0&&zero.regression.coefficients[0]==0.,
          "Exact zero instrument relevance remains rank deficient");
}

void test_iv_tiny_estimated_variance_rounding() {
    const double tiny=std::numeric_limits<double>::denorm_min();
    auto trial=[](int n,int k,double residual,double gain) {
        Matrix X=Matrix::Zero(n,1),Z=X;
        X(0,0)=gain;Z(0,0)=1.;
        Vector y=Vector::Zero(n);
        for(int i=1;i<=k;++i)y[i]=residual;
        return two_stage_least_squares(X,y,Z);
    };
    for(double gain:{1.,0x1p-200}) {
        auto tie=trial(5,2,0x1p-537,gain);
        check(!tie.complete()&&tie.regression.rank==1&&!tie.observation_variance_estimated&&
              std::isnan(tie.observation_variance),
              "Nonzero residual at exact half-min variance ties to unavailable zero");
        auto below=trial(4,2,0x1.bb67ae8584caap-538,gain);
        check(!below.complete()&&!below.observation_variance_estimated,
              "Nonzero residual below half-min variance must not fabricate a variance");
        auto minimum=trial(8,6,0x1.870be4c1c28b2p-538,gain);
        check(minimum.complete()&&minimum.observation_variance_estimated&&minimum.observation_variance==tiny,
              "Representable minimum subnormal estimated variance must not falsely fail");
        auto twice=trial(3,1,0x1.bb67ae8584cabp-537,gain);
        check(twice.complete()&&twice.observation_variance_estimated&&twice.observation_variance==2.*tiny,
              "Estimated residual variance must round once after integer division");
        if(gain==1.) {
            check(minimum.regression.coefficient_covariance(0,0)==tiny&&
                  twice.regression.coefficient_covariance(0,0)==2.*tiny,
                  "Scalar physical covariance follows exact unrounded residual variance at boundaries");
        } else {
            // Physical covariance is unrounded SSE/(dof*gain²), close to
            // 1.5*2^-674, not 2*2^-674 from rounded display variance.
            const double expected=0x1.8p-674;
            const double out=twice.regression.coefficient_covariance(0,0);
            check(std::abs(out/expected-1.)<2e-15&&out!=0x1p-673,
                  "Mixed physical coefficient units must not use rounded subnormal display variance");
        }
        const auto zero=trial(3,1,0.,gain);
        check(zero.complete()&&zero.observation_variance_estimated&&zero.observation_variance==0.&&
              zero.regression.coefficient_covariance(0,0)==0.,"True zero structural residual remains exact fit");
    }
}

int main() {
    test_iv_tiny_estimated_variance_rounding();
    test_scalar_iv_original_moments();
    test_zero_whitened_constant_rows();
    test_original_residual_and_covariance_range();
    test_extreme_tall_column_scales();
    test_diagonal_covariance();
    test_two_stage_least_squares();
    Matrix x(2, 1);
    x << 1, 1;
    Vector y(2);
    y << 1, 3;
    Matrix r(2, 2);
    r << 2, 1, 1, 2;
    const auto gls = generalized_least_squares(x, y, r);
    check(gls.complete() && gls.rank == 1, "GLS full rank status");
    near(gls.coefficients(0), 2.0, 1e-13, "Correlated GLS hand solution");
    near(gls.coefficient_covariance(0, 0), 1.5, 1e-13, "GLS covariance");
    // Whitening happens to preserve the norm here, but changes both entries.
    check(gls.residual.size() == y.size(), "One GLS residual per observation");
    near(gls.residual(0), -1.0, 1e-13, "First GLS residual in observation units");
    near(gls.residual(1), 1.0, 1e-13, "Second GLS residual in observation units");

    Matrix rank_deficient(3, 2);
    rank_deficient << 1, 2, 2, 4, 3, 6;
    Vector yr(3);
    yr << 1, 2, 3;
    Matrix identity = Matrix::Identity(3, 3);
    const auto deficient = generalized_least_squares(rank_deficient, yr, identity);
    check(!deficient.complete() && deficient.rank == 1 &&
              !deficient.coefficient_covariance.allFinite(),
          "Rank deficiency reported explicitly");

    // Independent Gaussian conditioning: prior N(0,4), measurement mean 2,
    // noise variance 1.5 (the covariance of the correlated sample mean).
    Vector prior_mean(1);
    prior_mean << 0;
    Matrix prior_cov(1, 1);
    prior_cov << 4;
    const auto bayes = bayesian_linear_regression(x, y, r, prior_mean, prior_cov);
    const double posterior_variance = 1.0 / (0.25 + 2.0 / 3.0);
    const double posterior_mean = posterior_variance * (4.0 / 3.0);
    check(bayes.complete() && bayes.rank == 1, "Bayesian regression status");
    near(bayes.coefficients(0), posterior_mean, 1e-13, "Gaussian conditional posterior mean");
    near(bayes.coefficient_covariance(0, 0), posterior_variance, 1e-13,
         "Gaussian conditional posterior variance");

    check(bayes.residual.size() == y.size(), "Bayesian residual excludes the prior block");
    near(bayes.residual(0), 1.0 - posterior_mean, 1e-13, "First raw Bayesian residual");
    near(bayes.residual(1), 3.0 - posterior_mean, 1e-13, "Second raw Bayesian residual");

    Matrix tight_prior(1, 1);
    tight_prior << 0.01;
    const auto stronger_prior = bayesian_linear_regression(x, y, r, prior_mean, tight_prior);
    check(std::abs(stronger_prior.coefficients(0)) < std::abs(bayes.coefficients(0)),
          "Stronger prior pulls posterior toward prior mean");

    // Two different units for the same fit. A single global covariance scale
    // would round the smaller variance to zero before factorization.
    Matrix units = Matrix::Zero(2, 2);
    units.diagonal() << 1e-100, 1e100;
    const Matrix mixed = units * r * units;
    const auto rescaled = generalized_least_squares(units * x, units * y, mixed);
    check(rescaled.complete(), "Mixed-scale covariance is positive definite");
    near(rescaled.coefficients(0), 2.0, 1e-13, "GLS coefficient unaffected by units");
    near(rescaled.coefficient_covariance(0, 0), 1.5, 1e-13, "GLS variance unaffected by units");
    near(rescaled.residual(0) / units(0, 0), -1.0, 1e-13, "Small-unit GLS residual");
    near(rescaled.residual(1) / units(1, 1), 1.0, 1e-13, "Large-unit GLS residual");

    for (double scale : {1e-180, 1e180}) {
        const auto unrepresentable =
            generalized_least_squares(scale * x, scale * y, Matrix::Identity(2, 2));
        check(unrepresentable.status == NumericalStatus::numerical_failure &&
                  unrepresentable.rank == 1 &&
                  std::isnan(unrepresentable.coefficient_covariance(0, 0)),
              "Variance overflow or underflow cannot be reported as success");
        near(unrepresentable.coefficients(0), 2.0, 1e-13, "Retain finite point estimate");
    }

    Matrix wide(1, 3);
    wide << 1, 0, 1;
    const auto minimum_norm =
        generalized_least_squares(wide, Vector::Constant(1, 4), Matrix::Identity(1, 1));
    check(!minimum_norm.complete() && minimum_norm.rank == 1 &&
              minimum_norm.coefficients.isApprox((Vector(3) << 2, 0, 2).finished(), 1e-13),
          "Underdetermined GLS returns the minimum-norm coefficients");

    Matrix bad_cov(2, 2);
    bad_cov << 1, 2, 2, 1;
    bool rejected = false;
    try {
        (void)generalized_least_squares(x, y, bad_cov);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "Indefinite observation covariance rejected");

    Matrix asymmetric = Matrix::Identity(3, 3);
    asymmetric(0, 1) = 0.5;
    asymmetric(2, 2) = 1e200;
    rejected = false;
    try {
        (void)generalized_least_squares(rank_deficient, yr, asymmetric);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "An unrelated large variance cannot mask a nonsymmetric block");
}
