#include <control_library/total_least_squares.hpp>

#include <Eigen/Eigenvalues>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

using namespace control_library;

namespace {

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
void near(double actual, double expected, double tolerance, const char* message) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance)
        throw std::runtime_error(std::string(message) + " actual=" + std::to_string(actual) +
                                 " expected=" + std::to_string(expected));
}

template <class F>
void rejects(F f, const char* message) {
    bool thrown = false;
    try {
        f();
    } catch (const std::invalid_argument&) {
        thrown = true;
    }
    require(thrown, message);
}

void analytic_deming() {
    Matrix x(5, 1);
    x << 1, 2, 4, 6, 8;
    Vector y(5);
    y << -1, 3, 5, 8, 14;
    for (double sx : {0.15, 0.5, 1.0, 3.0}) {
        for (double sy : {0.2, 1.0, 2.0}) {
            for (bool intercept : {false, true}) {
                TotalLeastSquaresOptions options;
                options.fit_intercept = intercept;
                options.channel_standard_deviations = Eigen::Vector2d(sx, sy);
                const auto fit = total_least_squares(x, y, options);
                require(fit.complete(), "finite Deming slope");
                const Vector xc = x.col(0).array() - (intercept ? x.mean() : 0.0);
                const Vector yc = y.array() - (intercept ? y.mean() : 0.0);
                const double xx = xc.squaredNorm(), yy = yc.squaredNorm(), xy = xc.dot(yc);
                // Closed-form Deming slope for the noise variance ratio sy²/sx².
                const double lambda = (sy / sx) * (sy / sx);
                const double d = yy - lambda * xx;
                const double slope = (d + std::hypot(d, 2.0 * std::sqrt(lambda) * xy)) / (2.0 * xy);
                near(fit.coefficients(0), slope, 3e-13, "analytic Deming slope");
                const double offset = intercept ? y.mean() - slope * x.mean() : 0.0;
                near(fit.intercept, offset, 2e-12, "analytic Deming intercept");
                const Vector fitted = (x + fit.design_correction) * fit.coefficients +
                                      Vector::Constant(y.size(), fit.intercept);
                require((fitted - y - fit.observation_correction).norm() < 5e-14,
                        "corrected observations satisfy Deming relation");
                const double correction = std::hypot(
                    fit.design_correction.norm() / sx, fit.observation_correction.norm() / sy);
                near(fit.whitened_correction_norm, correction, 1e-13,
                     "whitened correction norm");
                const double analytic_cost =
                    (yc - slope * xc).norm() / std::hypot(sy, slope * sx);
                near(correction, analytic_cost, 1e-13, "analytic orthogonal residual");
                if (intercept) {
                    near(fit.design_correction.mean(), 0.0, 5e-15, "centered predictor corrections");
                    near(fit.observation_correction.mean(), 0.0, 5e-15,
                         "centered response corrections");
                }
            }
        }
    }

    // Negative slope branch and an exactly horizontal finite slope.
    y *= -1.0;
    TotalLeastSquaresOptions options;
    options.fit_intercept = true;
    options.channel_standard_deviations = Eigen::Vector2d(0.5, 1.0);
    const auto negative = total_least_squares(x, y, options);
    const auto positive = total_least_squares(x, -y, options);
    require(negative.complete() && positive.complete(), "signed slopes complete");
    near(negative.coefficients(0), -positive.coefficients(0), 1e-14, "sign equivariance");
    const auto horizontal = total_least_squares(x, Vector::Constant(5, 7.0), options);
    require(horizontal.complete(), "horizontal graph finite and unique");
    near(horizontal.coefficients(0), 0.0, 1e-15, "horizontal slope");
    near(horizontal.intercept, 7.0, 1e-15, "horizontal intercept");
}

void multivariate_reference() {
    for (Eigen::Index n : {2, 3, 5}) {
        const Eigen::Index m = 20;
        Matrix x(m, n);
        Vector y(m), sigma(n + 1), theta(n);
        for (Eigen::Index j = 0; j < n; ++j) {
            theta(j) = 0.5 * (j + 1) - 0.75;
            sigma(j) = 0.25 + 0.2 * (j + 1);
            for (Eigen::Index i = 0; i < m; ++i)
                x(i, j) = std::sin(0.37 * (i + 1) * (j + 1)) + 1.5 * j;
        }
        sigma(n) = 0.8;
        y = x * theta + Vector::Constant(m, -0.5);
        for (Eigen::Index i = 0; i < m; ++i)
            y(i) += 0.1 * std::cos(i * 0.67);

        for (bool intercept : {false, true}) {
            TotalLeastSquaresOptions options;
            options.channel_standard_deviations = sigma;
            options.fit_intercept = intercept;
            const auto result = total_least_squares(x, y, options);
            require(result.complete(), "multivariate noisy TLS");
            Matrix a(m, n + 1);
            a.leftCols(n) = x;
            a.col(n) = y;
            if (intercept)
                a.rowwise() -= a.colwise().mean().eval();
            a.array().rowwise() /= sigma.transpose().array();
            // Moderate-size, well-conditioned independent eigenproblem on the
            // scatter matrix. Production uses SVD, not this squared spectrum.
            const Eigen::SelfAdjointEigenSolver<Matrix> eigen(a.transpose() * a);
            const Vector normal = eigen.eigenvectors().col(0);
            const Vector reference =
                (-sigma(n) / normal(n)) * normal.head(n).cwiseQuotient(sigma.head(n));
            require((result.coefficients - reference).norm() < 2e-12,
                    "multichannel TLS versus independent scatter eigenvector");
            const double expected = std::sqrt(std::max(0.0, eigen.eigenvalues()(0)));
            near(result.whitened_correction_norm, expected, 3e-12,
                 "minimum correction versus independent scatter eigenvalue");
            Matrix correction(m, n + 1);
            correction.leftCols(n) = result.design_correction;
            correction.col(n) = result.observation_correction;
            correction.array().rowwise() /= sigma.transpose().array();
            require((correction + a * normal * normal.transpose()).norm() < 4e-12,
                    "nearest rank-deficient correction versus orthogonal projection");
            const Vector fit = (x + result.design_correction) * result.coefficients +
                               Vector::Constant(m, result.intercept);
            require((fit - y - result.observation_correction).norm() < 5e-13,
                    "multichannel corrected relation");
        }
    }
}

void scale_and_range() {
    Matrix x(6, 2);
    x << -2, 1, -1, -1, 0, 2, 1, -2, 2, 1, 3, 3;
    const Vector theta = Eigen::Vector2d(2.0, -0.5);
    const Vector y = x * theta + Vector::Constant(6, 1.25);
    TotalLeastSquaresOptions options;
    options.fit_intercept = true;
    const auto exact = total_least_squares(x, y, options);
    require(exact.complete(), "exact centered relation");
    require((exact.coefficients - theta).norm() <= 2e-14, "exact multivariable coefficients");
    near(exact.intercept, 1.25, 2e-14, "exact intercept");

    // Identical dimensionless noisy observations in very different physical
    // units. The transformed slope is large/small but representable.
    Vector noisy = y;
    noisy(0) += 0.2;
    noisy(4) -= 0.2;
    const auto normalized = total_least_squares(x, noisy, options);
    require(normalized.complete(), "base noisy fit");
    const double small = std::ldexp(1.0, -300), large = std::ldexp(1.0, 300);
    Matrix units = x;
    units.col(0) *= small;
    units.col(1) *= large;
    options.channel_standard_deviations = Eigen::Vector3d(small, large, large);
    const auto mixed = total_least_squares(units, large * noisy, options);
    require(mixed.complete(), "mixed physical channel units");
    near(mixed.coefficients(0) * (small / large), normalized.coefficients(0), 2e-13,
         "large physical coefficient");
    near(mixed.coefficients(1), normalized.coefficients(1), 2e-13, "second physical coefficient");
    near(mixed.intercept / large, normalized.intercept, 2e-13, "physical intercept");
    near(mixed.relative_correction_norm, normalized.relative_correction_norm, 2e-14,
         "scale-free correction invariant");
    require((mixed.design_correction.col(0) / small - normalized.design_correction.col(0)).norm() <
                1e-13 &&
                (mixed.observation_correction / large - normalized.observation_correction).norm() <
                    1e-13,
            "restored corrections in original units");

    // Whitened numbers and the absolute diagnostic exceed binary64, while the
    // fit and physical corrections are still finite. Common scale preserves it.
    options.channel_standard_deviations =
        Vector::Constant(3, std::numeric_limits<double>::denorm_min());
    const double huge = std::ldexp(1.0, 900);
    const auto overflow = total_least_squares(huge * x, huge * noisy, options);
    require(overflow.complete() && std::isinf(overflow.whitened_correction_norm),
            "unrepresentable absolute whitened correction is explicitly infinite");
    require((overflow.coefficients - normalized.coefficients).norm() < 2e-13,
            "overflow-safe whitened fit");
    near(overflow.intercept / huge, normalized.intercept, 2e-13,
         "overflow-safe restored intercept");
    require((overflow.design_correction / huge - normalized.design_correction).norm() < 2e-13,
            "overflow-safe physical correction");

    options.channel_standard_deviations = Vector::Constant(3, std::ldexp(1.0, 900));
    const double tiny = std::ldexp(1.0, -900);
    const auto underflow = total_least_squares(tiny * x, tiny * noisy, options);
    require(underflow.complete() && underflow.whitened_correction_norm == 0.0 &&
                underflow.relative_correction_norm > 0.0,
            "absolute whitened norm may round to zero while relative correction remains finite");
    require((underflow.coefficients - normalized.coefficients).norm() < 2e-13,
            "underflow-safe whitened fit");
    require((underflow.design_correction / tiny - normalized.design_correction).norm() < 2e-13,
            "underflow-safe physical correction");

    // Constant offset far above unrelated variation, without making the
    // intercept a noisy predictor column; centering uses the channel's own scale.
    Matrix offset_x(6, 1);
    offset_x.col(0) = x.col(0) + Vector::Constant(6, std::ldexp(1.0, 48));
    const Vector offset_y = 2.0 * x.col(0) + Vector::Constant(6, 5.0);
    options.channel_standard_deviations.resize(0);
    const auto offset_fit = total_least_squares(offset_x, offset_y, options);
    require(offset_fit.complete(), "large-offset centered fit");
    near(offset_fit.coefficients(0), 2.0, 2e-14, "large-offset slope");
    near(offset_fit.intercept + std::ldexp(1.0, 49), 5.0, 1.0,
         "large-offset intercept restores original coordinates");

    // Opposite huge values cancel, but the third row determines a finite small
    // mean. Subtracting a large first sample, then adding it back to a rounded
    // mean of differences would erase both original centers. The intercept
    // still follows these centers (the tiny absolute correction relative to
    // the dominant observations is not claimed to be accurately resolved).
    const double amplitude = std::ldexp(1.0, 600);
    Matrix cancelling(3, 1);
    cancelling << -amplitude, amplitude, 1.0;
    const auto cancelling_fit = total_least_squares(
        cancelling, Eigen::Vector3d(-amplitude, amplitude, 2.0), options);
    require(cancelling_fit.complete(), "signed large-center cancellation");
    near(cancelling_fit.coefficients(0), 1.0, 2e-15, "large-center slope");
    near(cancelling_fit.intercept, 1.0 / 3.0, 2e-15, "exact small centered intercept");

}

void exact_affine_centroid_range() {
    const double d=std::numeric_limits<double>::denorm_min();
    Matrix x(2,1);Vector y(2);
    TotalLeastSquaresOptions options;
    options.fit_intercept=true;
    options.channel_standard_deviations=Eigen::Vector2d(d,0x1p-74);
    x<<d,2.0*d;y<<0x1p-74,0x1p-73;
    auto fit=total_least_squares(x,y,options);
    require(fit.complete()&&fit.coefficients(0)==0x1p1000&&fit.intercept==0.0&&
            fit.whitened_correction_norm==0.0,
            "Exact affine TLS line retains centroid half a subnormal before multiplying by huge slope");
    require((x*fit.coefficients-y).isZero(0.0),"Uncorrected exact subnormal predictor relation");
    // Both means are normal but round in opposite directions at adjacent
    // half-spacings. Their exact difference is one spacing, not two.
    const double a=std::nextafter(1.0,2.0),b=std::nextafter(a,2.0);
    x<<1.0,a;y<<a,b;options.channel_standard_deviations.resize(0);
    fit=total_least_squares(x,y,options);
    require(fit.complete()&&fit.coefficients(0)==1.0&&fit.intercept==0x1p-52&&
            fit.whitened_correction_norm==0.0,
            "Adjacent normal affine TLS intercept recovers unrounded centroid difference");
    require((x*fit.coefficients+Vector::Constant(2,fit.intercept)-y).isZero(0.0),
            "Adjacent normal exact returned affine relation");
    // Half-subnormal and one-and-a-half-subnormal intercepts must round
    // to even only after combining the original residuals; test both signs.
    x<<d,3.0*d;options.channel_standard_deviations=Eigen::Vector2d(2.0*d,d);
    for(double sign:{-1.0,1.0}) {
        y<<sign*d,sign*2.0*d;
        fit=total_least_squares(x,y,options);
        require(fit.complete()&&fit.coefficients(0)==sign*0.5&&fit.intercept==0.0&&
                std::signbit(fit.intercept)==std::signbit(sign),
                "Signed half-subnormal intercept rounds to signed even zero");
        y<<sign*2.0*d,sign*3.0*d;
        fit=total_least_squares(x,y,options);
        require(fit.complete()&&fit.coefficients(0)==sign*0.5&&fit.intercept==sign*2.0*d,
                "Signed one-and-a-half-subnormal intercept rounds to even quantum");
    }
    // The centroid fallback must divide before rounding an overflowing sum.
    const double m=std::numeric_limits<double>::max();
    x<<d,2.0*d;options.channel_standard_deviations=Eigen::Vector2d(d,m);
    for(double sign:{-1.0,1.0}) {
        y.setConstant(sign*m);
        fit=total_least_squares(x,y,options);
        require(fit.complete()&&fit.coefficients(0)==0.0&&fit.intercept==sign*m,
                "Finite average of an overflowing signed residual sum");
    }
}

void strict_represented_uniqueness_margin() {
    // Orthogonal one-entry columns have exactly known represented singular
    // values. A rounded quotient can alias the tolerance in either direction.
    for (int kind=0;kind<4;++kind) {
        const Eigen::Index n=kind==3?2:1;
        const double a=kind==0||kind==3?1.5:kind==1?1.25:2.0;
        const double b=kind==1?0.75:1.0;
        const double largest=kind==3?1.75:a;
        Matrix x=Matrix::Zero(n+2,n);x(0,0)=a;if(n==2)x(1,1)=largest;
        Vector y=Vector::Zero(n+2);y(n)=b;
        const double tie=(a-b)/largest;
        for (int side=-1;side<=1;++side) {
            TotalLeastSquaresOptions o;
            o.relative_gap_tolerance=side<0?std::nextafter(tie,0.0):side>0?std::nextafter(tie,1.0):tie;
            const auto result=total_least_squares(x,y,o);
            const bool expected=side<0||(side==0&&(kind==0||kind==3));
            require(result.relative_separation==tie && result.complete()==expected,
                    "Strict represented TLS gap distinguishes rounded and true equality");
            if(expected)require(result.coefficients.size()==n && result.coefficients.isZero(0.) &&
                                result.design_correction.isZero(0.) && result.observation_correction==-y &&
                                result.intercept==0.,"Strict gap recovery returns nearest analytic graph");
            else require(result.coefficients.size()==0 && result.design_correction.size()==0 &&
                         result.observation_correction.size()==0,"True rejected TLS gap has no fitted result");
        }
    }
    // Rounded subtraction followed by division can move the displayed
    // separation across a strict threshold. Orthogonal one-entry columns
    // have the exact represented singular values planted below.
    double positive_tolerance=.9;
    for(int i=0;i<10;++i)positive_tolerance=std::nextafter(positive_tolerance,1.);
    struct GapFixture { double a,b,tolerance; bool positive; };
    const GapFixture adjacent[] = {
        {1.5,0x1.0000000000002p-2,0x1.aaaaaaaaaaaaap-1,false}, // exact tie
        {1.25,0x1.fffffffffff98p-4,positive_tolerance,true}, // +2^-55
        {0x1.1p+0,0x1.ffffffffffff0p-5,0x1.e1e1e1e1e1e1fp-1,true}, // +2^-57
        {0x1.1p+0,0x1.fffffffffffd0p-5,0x1.e1e1e1e1e1e21p-1,false} // -2^-57
    };
    for(const auto& f:adjacent)for(int side=-1;side<=1;++side){
        Matrix design=Matrix::Zero(3,1);design(0,0)=f.a;
        Vector observations=Vector::Zero(3);observations(1)=f.b;
        TotalLeastSquaresOptions o;
        o.relative_gap_tolerance=side<0?std::nextafter(f.tolerance,0.):
            side>0?std::nextafter(f.tolerance,1.):f.tolerance;
        const auto result=total_least_squares(design,observations,o);
        const bool expected=side<0||(side==0&&f.positive);
        require(result.relative_separation==(f.a-f.b)/f.a&&result.complete()==expected,
                "Strict represented TLS gap survives rounded subtraction and division");
        if(expected)require(result.coefficients.size()==1&&result.coefficients(0)==0.&&
            result.design_correction.isZero(0.)&&result.observation_correction==-observations&&
            result.intercept==0.,"Fused gap decision preserves the nearest analytic graph");
        else require(result.coefficients.size()==0&&result.design_correction.size()==0&&
            result.observation_correction.size()==0,"Strict rejected adjacent gap returns no fitted result");
    }
    Matrix x=Matrix::Zero(3,1);x(0,0)=1.;Vector y=Vector::Zero(3);y(1)=1.;
    TotalLeastSquaresOptions exact_zero;exact_zero.relative_gap_tolerance=0.;
    require(!total_least_squares(x,y,exact_zero).complete(),"True zero uniqueness margin remains rejected");
}

void failures() {
    Matrix x(3, 1);
    x << 1, 0, 0;
    const Vector orthogonal = Eigen::Vector3d(0, 1, 0);
    auto result = total_least_squares(x, orthogonal);
    require(!result.complete() && result.coefficients.size() == 0 &&
                result.relative_separation == 0.0,
            "equal singular values: ambiguous, no arbitrary graph");
    result = total_least_squares(0.1 * x, orthogonal);
    require(!result.complete() && result.coefficients.size() == 0,
            "vertical nearest graph cannot be used as finite coefficient");
    Matrix deficient(4, 2);
    deficient << 1, 1, 2, 2, 3, 3, 4, 4;
    require(!total_least_squares(deficient, Vector::Ones(4)).complete(),
            "rank-deficient design");
    TotalLeastSquaresOptions options;
    options.fit_intercept = true;
    require(!total_least_squares(Matrix::Constant(6, 1, 7.0), Vector::Constant(6, 9.0),
                                options).complete(),
            "constant centered data are exactly zero, no artificial numerical slope");
    require(!total_least_squares(Matrix::Constant(6, 1, 0.1), Vector::LinSpaced(6, 0.0, 1.0),
                                options).complete(),
            "constant predictor with variable response is vertical");
    options.fit_intercept = false;
    options.relative_gap_tolerance = 0.9;
    require(!total_least_squares(x, 2.0 * x.col(0), options).complete(),
            "strict user-configured uniqueness gap enforced");
    options.relative_gap_tolerance = 1e-12;
    require(total_least_squares(x, 2.0 * x.col(0), options).complete(),
            "ordinary uniqueness gap accepts exact graph");

    // Distinct valid physical scales whose actual slope exceeds binary64.
    const double small = std::ldexp(1.0, -600), large = std::ldexp(1.0, 600);
    options.channel_standard_deviations = Eigen::Vector2d(small, large);
    require(!total_least_squares(small * x, large * x.col(0), options).complete(),
            "unrepresentable true coefficient fails, not infinity success");

    const double nan = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { total_least_squares(Matrix::Ones(1, 1), Vector::Ones(1)); }, "too few rows");
    rejects([&] { total_least_squares(x, Vector::Ones(2)); }, "response size mismatch");
    rejects([&] { total_least_squares(x, Vector::Constant(3, nan)); }, "nonfinite response");
    for (double invalid : {0.0, -1.0, nan}) {
        options.channel_standard_deviations = Eigen::Vector2d(1.0, invalid);
        rejects([&] { total_least_squares(x, orthogonal, options); }, "invalid channel sigma");
    }
    options.channel_standard_deviations = Vector::Ones(1);
    rejects([&] { total_least_squares(x, orthogonal, options); }, "scale dimension mismatch");
    options.channel_standard_deviations.resize(0);
    for (double invalid : {-1.0, 1.0, nan}) {
        options.relative_gap_tolerance = invalid;
        rejects([&] { total_least_squares(x, orthogonal, options); }, "invalid gap tolerance");
    }
}
} // namespace

int main() {
    analytic_deming();
    multivariate_reference();
    scale_and_range();
    exact_affine_centroid_range();
    strict_represented_uniqueness_margin();
    failures();
    return 0;
}
