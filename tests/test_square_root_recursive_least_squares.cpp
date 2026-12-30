#include <control_library/square_root_recursive_least_squares.hpp>

#include <Eigen/Cholesky>
#include <Eigen/QR>
#include <algorithm>
#include <array>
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
void relative_near(double actual, double expected, double relative, const char* message) {
    require(expected != 0.0, "relative reference must be nonzero");
    near(actual / expected, 1.0, relative, message);
}

template <class Exception, class F>
void throws(F f, const char* message) {
    bool thrown = false;
    try {
        f();
    } catch (const Exception&) {
        thrown = true;
    }
    require(thrown, message);
}

void weighted_batch_reference() {
    // Independent augmented column-pivoted Householder QR: factor the entire
    // weighted history from scratch at each sample, not the online recurrence.
    for (double forgetting : {1.0, 0.995, 0.8, 0.2}) {
        for (Eigen::Index n : {1, 2, 5, 9}) {
            Matrix r0 = Matrix::Zero(n, n);
            Vector theta0(n);
            for (Eigen::Index i = 0; i < n; ++i) {
                theta0(i) = 0.3 * (i + 1);
                for (Eigen::Index j = i; j < n; ++j)
                    r0(i, j) = i == j ? 0.5 + 0.1 * (i + 1) : 0.03 * (j + 1);
            }
            SquareRootRecursiveLeastSquares rls(theta0, r0, forgetting);
            constexpr Eigen::Index observations = 35;
            Matrix design(n + observations, n);
            Vector response(n + observations);
            design.topRows(n) = r0;
            response.head(n) = r0 * theta0;
            for (Eigen::Index k = 0; k < observations; ++k) {
                Vector regressor(n);
                for (Eigen::Index i = 0; i < n; ++i)
                    regressor(i) = std::sin(0.31 * (k + 1) * (i + 1)) + (i == k % n ? 0.2 : 0.0);
                if (k % 11 == 0)
                    regressor.setZero();
                const double y = regressor.dot(theta0.reverse()) + 0.25 * std::cos(k + 1);
                const double sigma = 0.4 + (k % 7) * 0.2;
                require(rls.update(regressor, y, sigma) == NumericalStatus::success,
                        "weighted recursive update");
                const Eigen::Index rows = n + k;
                design.topRows(rows) *= std::sqrt(forgetting);
                response.head(rows) *= std::sqrt(forgetting);
                design.row(rows) = regressor.transpose() / sigma;
                response(rows) = y / sigma;
                const Matrix a = design.topRows(rows + 1);
                const auto qr = a.colPivHouseholderQr();
                const Vector batch = qr.solve(response.head(rows + 1));
                require((rls.parameters() - batch).norm() <= 5e-11 * (1.0 + batch.norm()),
                        "online parameters versus independently refit weighted QR");
                const Matrix& r = rls.information_factor();
                const Matrix information = a.transpose() * a;
                require((r.transpose() * r - information).norm() <=
                            3e-13 * (1.0 + information.norm()),
                        "weighted factor versus direct information accumulation");
                const Matrix s = rls.covariance_factor();
                require((r * s - Matrix::Identity(n, n)).norm() <= 1e-10,
                        "inverse triangular factor");
                const Matrix covariance = s * s.transpose();
                const Matrix batch_root = qr.colsPermutation() *
                    qr.matrixR().topLeftCorner(n, n).triangularView<Eigen::Upper>().solve(
                        Matrix::Identity(n, n));
                const Matrix batch_covariance = batch_root * batch_root.transpose();
                require((covariance - batch_covariance).norm() <=
                            1e-9 * (1.0 + batch_covariance.norm()),
                        "covariance root versus independent pivoted-QR inverse");
                // Forming A^T A here is only a backward residual check. An
                // unscaled forward identity error is not meaningful when
                // forgetting leaves very weakly excited directions.
                require((information * covariance - Matrix::Identity(n, n)).norm() <=
                            2e-13 * (1.0 + information.norm() * covariance.norm()),
                        "covariance root as inverse weighted information");
                require((r.diagonal().array() > 0.0).all() &&
                            (s.diagonal().array() > 0.0).all(),
                        "positive triangular diagonal");
                for (Eigen::Index j = 0; j < n; ++j) {
                    require((r.col(j).tail(n - j - 1).array() == 0.0).all() &&
                                (s.col(j).tail(n - j - 1).array() == 0.0).all(),
                            "explicit upper triangular roots");
                }
            }
        }
    }
}

void scalar_known_answers() {
    auto rls = SquareRootRecursiveLeastSquares::from_covariance(
        Vector::Constant(1, 2.0), Matrix::Constant(1, 1, 4.0), 0.5);
    require(rls.update(Vector::Constant(1, 2.0), 6.0, 2.0) == NumericalStatus::success,
            "weighted scalar update");
    // Updated precision = 0.5/4 + 2^2/2^2 = 9/8.
    // Updated response = 0.5*2/4 + 2*6/4 = 13/4.
    near(rls.parameters()(0), 26.0 / 9.0, 2e-15, "weighted scalar mean");
    near(std::pow(rls.covariance_factor()(0, 0), 2), 8.0 / 9.0, 5e-16,
         "weighted scalar variance");
    const double before = rls.parameters()(0);
    require(rls.update(Vector::Zero(1), std::numeric_limits<double>::max(),
                       std::numeric_limits<double>::denorm_min()) == NumericalStatus::success,
            "zero regressor does not whiten irrelevant observation");
    require(rls.parameters()(0) == before, "zero regressor retains exact estimate");
    near(std::pow(rls.covariance_factor()(0, 0), 2), 16.0 / 9.0, 1e-15,
         "zero regressor still discounts information");
}

void covariance_initialization() {
    constexpr double small = 1e-150, large = 1e150;
    Matrix p(2, 2);
    p << small * small, 0.5, 0.5, large * large;
    const auto rls = SquareRootRecursiveLeastSquares::from_covariance(Vector::Zero(2), p);
    const Matrix s = rls.covariance_factor();
    const Matrix scaled_s = Eigen::Vector2d(1.0 / small, 1.0 / large).asDiagonal() * s;
    Matrix correlation(2, 2);
    correlation << 1, 0.5, 0.5, 1;
    require((scaled_s * scaled_s.transpose() - correlation).norm() <= 1e-14,
            "covariance prior factors in correlation coordinates");
    Matrix p3(3, 3);
    p3 << 5, 1, -0.5, 1, 2, 0.25, -0.5, 0.25, 1;
    const auto dense = SquareRootRecursiveLeastSquares::from_covariance(Vector::Ones(3), p3);
    const Matrix s3 = dense.covariance_factor();
    require((s3 * s3.transpose() - p3).norm() <= 5e-15, "dense prior covariance");
}

void conditioning_and_range() {
    // A prior direction of amplitude 2^-40 is smaller than the normal matrix's
    // ability to resolve its squared information relative to a unit regressor.
    // QR updates preserve this direction without rank truncation.
    const double prior_root = std::ldexp(1.0, -40);
    SquareRootRecursiveLeastSquares weak(Vector::Zero(2),
                                         prior_root * Matrix::Identity(2, 2));
    require(weak.update(Vector::Ones(2), 2.0) == NumericalStatus::success,
            "weak proper prior with collinear measurement");
    near(weak.parameters().sum(), 2.0, 2e-15, "well-observed direction");
    const Vector difference = Eigen::Vector2d(1.0, -1.0);
    const double difference_sd = (weak.covariance_factor().transpose() * difference).norm();
    relative_near(difference_sd, std::sqrt(2.0) / prior_root, 2e-15,
                  "unobserved covariance direction survives");

    // A second observation directly resolves the weak difference direction.
    require(weak.update(prior_root * difference, 3.0 * prior_root) == NumericalStatus::success,
            "weak-difference update");
    // Prior precision prior_root^2; difference measurement adds 2*prior_root^2
    // along the normalized difference direction. y = 3*prior_root -> difference = 2.
    near(weak.parameters().sum(), 2.0, 2e-12, "second update well-observed direction");
    // A condition near 1e12 permits about 1e-4 absolute parameter errors from
    // ordinary transformed-right-hand-side arithmetic; verify analytic direction.
    near(weak.parameters().dot(difference), 2.0, 5e-4, "second update difference");

    const double tiny = std::ldexp(1.0, -600);
    const double huge = std::ldexp(1.0, 600);
    SquareRootRecursiveLeastSquares mixed(Vector::Zero(2),
                                          Eigen::Vector2d(tiny, huge).asDiagonal());
    require(mixed.update(Eigen::Vector2d(tiny, 0), 2.0 * tiny) == NumericalStatus::success,
            "mixed-scale update when precision cannot be formed in binary64");
    near(mixed.parameters()(0), 1.0, 2e-15, "mixed-scale mean");
    relative_near(mixed.information_factor()(0, 0), std::sqrt(2.0) * tiny, 2e-15,
                  "tiny information root");
    relative_near(mixed.covariance_factor()(1, 1), tiny, 2e-15,
                  "tiny covariance root");

    // The rotation c = tiny/huge underflows, but c * huge remains tiny.
    // An ordinary explicitly stored c would erase this representable coupling.
    Matrix extreme(2, 2);
    extreme << tiny, huge, 0.0, huge;
    SquareRootRecursiveLeastSquares rotation(Vector::Zero(2), extreme);
    require(rotation.update(Eigen::Vector2d(huge, 0), 0.0) == NumericalStatus::success,
            "scaled extreme Givens update");
    relative_near(rotation.information_factor()(0, 1), tiny, 2e-15,
                  "recover underflowed Givens coefficient product");

    // Direct division by subnormal observation scale, not a precomputed reciprocal.
    const double sub = std::numeric_limits<double>::denorm_min();
    SquareRootRecursiveLeastSquares subnormal(Vector::Zero(1), Matrix::Identity(1, 1));
    require(subnormal.update(Vector::Constant(1, sub), 2.0 * sub, sub) ==
                NumericalStatus::success,
            "subnormal noise standard deviation");
    near(subnormal.parameters()(0), 1.0, 2e-15, "subnormal whitened observation");

    // Transform initialization can have an overflowing individual product but
    // finite signed sum. No arbitrary global factor or squared precision needed.
    Matrix cancellation = Matrix::Identity(4, 4);
    cancellation(0, 1) = huge;
    cancellation(0, 2) = -huge;
    const Vector theta = Eigen::Vector4d(1.0, huge, huge, 0.0);
    SquareRootRecursiveLeastSquares cancellative(theta, cancellation);
    // Measure the independent fourth coordinate: the first three transformed
    // equations survive unchanged and require exact cancellation in the solve.
    require(cancellative.update(Eigen::Vector4d(0.0, 0.0, 0.0, 1.0), 2.0) ==
                NumericalStatus::success,
            "finite triangular solution after overflowing products cancel");
    near(cancellative.parameters()(0), 1.0, 2e-15, "cancellation preserves small parameter");
    require(cancellative.parameters()(1) == huge && cancellative.parameters()(2) == huge,
            "cancellation preserves large parameters");
    near(cancellative.parameters()(3), 1.0, 2e-15, "independent measured parameter");
}

void exact_givens_cancellation() {
    const auto scalar = [](double x) { return Vector::Constant(1,x); };
    const auto root = [](double x) { return Matrix::Constant(1,1,x); };
    const auto verify = [&](double theta,double r,double discount,double h,double y,
                            double sigma,double expected) {
        SquareRootRecursiveLeastSquares f(scalar(theta),root(r),discount);
        require(f.update(scalar(h),y,sigma)==NumericalStatus::success,"Givens cancellation update");
        relative_near(f.parameters()(0),expected,2e-14,"Cancellation retains the small finite mean");
    };
    // In the represented data the two enormous RHS terms differ by 128,
    // giving mean 64, not ~90.51 after independently rounding each rotation.
    verify(0x1p60,1.,1.,1.,-0x1p60+128.,1.,64.);
    verify(-0x1p60,1.,1.,1.,0x1p60-128.,1.,-64.);
    verify(0x1p60,1.,1.,2.,-0x1p61+256.,2.,64.);
    verify(0x1p60,2.,.25,1.,-0x1p60+128.,1.,64.);
    // Both raw numerator products exceed max-double, but their exact
    // signed sum normalized by the Givens norm gives a finite small mean.
    verify(1.,0x1p600,1.,0x1p600,-0x1p600+0x1p547,1.,0x1p-54);

    SquareRootRecursiveLeastSquares chronology(scalar(0x1p60),root(2.),.25);
    require(chronology.update(scalar(1.),-0x1p60+128.)==NumericalStatus::success &&
            chronology.update(scalar(1.),1.)==NumericalStatus::success,"Cancellation followed by another discount/update");
    relative_near(chronology.parameters()(0),22.,2e-14,"Discounted information and RHS chronology");
    relative_near(chronology.information_factor()(0,0),std::sqrt(1.5),2e-14,"Discounted information factor chronology");

    SquareRootRecursiveLeastSquares rhs(Eigen::Vector2d(0x1p60,0.),Matrix::Identity(2,2));
    require(rhs.update(Vector::Ones(2),0x1p60+256.)==NumericalStatus::success,
            "Cancellation in eliminated RHS");
    relative_near(rhs.parameters()(1),256./3.,2e-14,
                  "Later parameter retains the represented innovation");

    const double largest=std::numeric_limits<double>::max();
    // A genuinely unrepresentable transformed RHS still cannot be stored;
    // preserve factor, estimate and future update chronology on failure.
    SquareRootRecursiveLeastSquares failed(scalar(largest),root(1.));
    auto control=failed;
    require(failed.update(scalar(1.),largest)==NumericalStatus::numerical_failure &&
            failed.parameters()(0)==largest && failed.information_factor()(0,0)==1.,
            "Overflowing rotated RHS rejected transactionally");
    require(failed.update(scalar(1.),-largest)==NumericalStatus::success &&
            control.update(scalar(1.),-largest)==NumericalStatus::success &&
            failed.parameters()==control.parameters() && failed.information_factor()==control.information_factor(),
            "Cancellation recovery leaves the same state after failed trial");
}

void exact_centered_prior() {
    // These exactly represented sums hold even when sequential binary64
    // evaluation loses the small tail between the large opposite terms.
    for (double offset : {1., 1024., 0x1p27, 0x1p53}) {
        for (double forgetting : {1., .99}) {
            for (double sigma : {.5, 1., 2.}) {
                std::array<int,4> permutation{0,1,2,3};
                const std::array<double,4> physical{offset,-offset,.5,0.};
                do {
                    Vector theta(4);
                    for (int i=0;i<4;++i) theta(i)=physical[permutation[i]];
                    SquareRootRecursiveLeastSquares estimate(theta,Matrix::Identity(4,4),forgetting);
                    Matrix precision=Matrix::Identity(4,4);
                    for (int i=0;i<5;++i) {
                        const double h= i%2==0?1.:-2.;
                        require(estimate.update(Vector::Constant(4,h),h*.5,sigma)==NumericalStatus::success,
                                "Consistent weighted observation succeeds");
                        precision=forgetting*precision+(h*h/(sigma*sigma))*Matrix::Ones(4,4);
                        require(estimate.parameters()==theta,"Exact equilibrium preserves every prior coordinate");
                        require((estimate.information_factor().transpose()*estimate.information_factor()-precision).norm()
                                  <= 2e-14*(1.+precision.norm()),"Centered updates retain discounted information");
                    }
                } while(std::next_permutation(permutation.begin(),permutation.end()));
            }
        }
    }
    // The safe factor-only shortcut must also fall back to original RHS
    // rotations when its conservative range bound is not satisfied.
    for (double offset : {0x1p1020,-0x1p1020}) {
        SquareRootRecursiveLeastSquares large(Vector::Constant(1,offset),Matrix::Identity(1,1));
        for (int k=0;k<2;++k)
            require(large.update(Vector::Ones(1),offset)==NumericalStatus::success &&
                    large.parameters()(0)==offset,"Original RHS rotation fallback retains exact center");
    }
    // Large intermediate partial sums require a quadratic-length error
    // allowance in the preliminary screen, not just n*epsilon*peak.
    Vector dense_theta=Vector::Constant(64,0x1p53);
    dense_theta.tail(32).setConstant(-0x1p53);
    dense_theta(63)+=16.;
    SquareRootRecursiveLeastSquares dense_center(dense_theta,Matrix::Identity(64,64));
    require(dense_center.update(Vector::Ones(64),16.)==NumericalStatus::success &&
            dense_center.parameters()==dense_theta,"Dense exact signed-product equilibrium");
    // A copy/rejected sample/zero-design discount cannot discard the retained
    // centered representation. A later genuinely different measurement must
    // still use all previously accepted information, not reset to the prior.
    const Vector theta=Eigen::Vector4d(1.,-1.,.5,0.);
    SquareRootRecursiveLeastSquares estimate(theta,Matrix::Identity(4,4),.25);
    for (int i=0;i<3;++i)
        require(estimate.update(Vector::Ones(4),.5)==NumericalStatus::success && estimate.parameters()==theta,
                "Consistent prefix");
    const auto factor=estimate.information_factor();
    auto copy=estimate;
    const double max=std::numeric_limits<double>::max(),d=std::numeric_limits<double>::denorm_min();
    require(estimate.update(Vector::Ones(4),max,d)==NumericalStatus::numerical_failure &&
            estimate.parameters()==theta && estimate.information_factor()==factor,
            "Rejected sample leaves exact center and factor unchanged");
    require(estimate.update(Vector::Zero(4),max,d)==NumericalStatus::success &&
            copy.update(Vector::Zero(4),max,d)==NumericalStatus::success && estimate.parameters()==theta,
            "Zero-design discount preserves exact center without whitening irrelevant observation");
    // Before the different sample: precision=(1/256)I+(21/64)11^T.
    // After that sample: (1/1024)I+(277/256)11^T, rhs increment = 1.
    const double delta=1024./4433.;
    require(estimate.update(Vector::Ones(4),1.5)==NumericalStatus::success &&
            copy.update(Vector::Ones(4),1.5)==NumericalStatus::success &&
            estimate.parameters()==copy.parameters() && estimate.information_factor()==copy.information_factor(),
            "First differing row exits the centered representation transactionally");
    require((estimate.parameters()-(theta+Vector::Constant(4,delta))).norm()<3e-13,
            "First differing row includes full discounted consistent history");
}

void factor_rotation_boundary() {
    const double root2=std::hypot(1.,1.);
    const double a=0x1.8000000000001p0,b=0x1.8000000000002p0;
    Matrix R(2,2);R<<1.,a,0.,1.;
    SquareRootRecursiveLeastSquares f(Vector::Zero(2),R);
    require(f.update(Eigen::Vector2d(1.,-b),0.)==NumericalStatus::success,
            "Ordinary inputs with a rounded-zero factor rotation");
    relative_near(f.information_factor()(0,1),(a-b)/root2,2e-15,
                  "Rounded-zero upper factor retains a representable normal tail");
    relative_near(f.covariance_factor()(0,1),-((a-b)/root2/f.information_factor()(0,0))/f.information_factor()(1,1),
                  3e-15,"Recovered upper factor tail reaches covariance root");
    // The eliminated component can also round to zero despite two ordinary
    // finite inputs. A small prior diagonal exposes the lost information in
    // the next diagonal and its inverse covariance root.
    R(1,1)=0x1p-60;
    SquareRootRecursiveLeastSquares eliminated(Vector::Zero(2),R);
    require(eliminated.update(Eigen::Vector2d(1.,b),0.)==NumericalStatus::success,
            "Ordinary inputs with a rounded-zero eliminated factor rotation");
    const double next=std::hypot(0x1p-60,(b-a)/root2);
    relative_near(eliminated.information_factor()(1,1),next,2e-15,
                  "Eliminated factor tail reaches later information diagonal");
    relative_near(eliminated.covariance_factor()(1,1),1./next,2e-15,
                  "Eliminated factor tail fixes covariance-root uncertainty");
    const double d=std::numeric_limits<double>::denorm_min();
    R<<1.,d,0.,1.;
    SquareRootRecursiveLeastSquares tiny(Vector::Zero(2),R);
    require(tiny.update(Eigen::Vector2d(1.,d),0.)==NumericalStatus::success&&tiny.information_factor()(0,1)==d,
            "Two rounded subnormal products do not double a quantum");
    SquareRootRecursiveLeastSquares zero_subnormal(Vector::Zero(2),R);
    require(zero_subnormal.update(Eigen::Vector2d(1.,-2.*d),0.)==NumericalStatus::success&&
            zero_subnormal.information_factor()(0,1)==-d,
            "Rounded-zero subnormal factor recovers signed quantum");
    const double max=std::numeric_limits<double>::max();
    R<<1.,max,0.,1.;
    SquareRootRecursiveLeastSquares rejected(Vector::Zero(2),R);
    require(rejected.update(Eigen::Vector2d(1.,max),0.)==NumericalStatus::numerical_failure&&
            rejected.information_factor()==R&&rejected.parameters().isZero(0.),
            "Genuinely overflowing factor rotation keeps prior state");
}

void invalid_and_transactional() {
    const double max = std::numeric_limits<double>::max();
    const double sub = std::numeric_limits<double>::denorm_min();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    Matrix identity = Matrix::Identity(2, 2);
    for (const double lambda : {-1.0, 0.0, 1.1, nan})
        throws<std::invalid_argument>([&] {
            SquareRootRecursiveLeastSquares bad(Vector::Zero(2), identity, lambda);
        }, "invalid forgetting rejected");
    Matrix lower = identity;
    lower(1, 0) = sub;
    throws<std::invalid_argument>([&] {
        SquareRootRecursiveLeastSquares bad(Vector::Zero(2), lower);
    }, "nonzero lower triangle rejected");
    Matrix singular = identity;
    singular(0, 0) = 0.0;
    throws<std::invalid_argument>([&] {
        SquareRootRecursiveLeastSquares bad(Vector::Zero(2), singular);
    }, "zero information diagonal rejected");
    Matrix asymmetric = identity;
    asymmetric(0, 1) = 0.01;
    throws<std::invalid_argument>([&] {
        SquareRootRecursiveLeastSquares::from_covariance(Vector::Zero(2), asymmetric);
    }, "asymmetric covariance rejected");
    Matrix indefinite(2, 2);
    indefinite << 1.0, 1.5, 1.5, 1.0;
    throws<std::invalid_argument>([&] {
        SquareRootRecursiveLeastSquares::from_covariance(Vector::Zero(2), indefinite);
    }, "indefinite covariance rejected");
    throws<std::runtime_error>([&] {
        SquareRootRecursiveLeastSquares bad(Vector::Constant(1, max),
                                             Matrix::Constant(1, 1, 2.0));
    }, "unrepresentable initial transformed RHS");
    throws<std::runtime_error>([&] {
        SquareRootRecursiveLeastSquares bad(Vector::Constant(1, 0.25),
                                             Matrix::Constant(1, 1, sub));
    }, "rounded-away initial RHS rejected rather than forgetting mean silently");

    SquareRootRecursiveLeastSquares rls(Vector::Ones(2), identity, 0.9);
    const auto control = rls;
    throws<std::invalid_argument>([&] { rls.update(Vector::Ones(1), 0); },
                                  "invalid dimension");
    throws<std::invalid_argument>([&] { rls.update(Vector::Ones(2), nan); },
                                  "nonfinite observation");
    for (const double sigma : {0.0, -1.0, nan})
        throws<std::invalid_argument>([&] { rls.update(Vector::Ones(2), 0, sigma); },
                                      "invalid standard deviation");
    require(rls.update(Vector::Constant(2, max), 1.0, sub) ==
                NumericalStatus::numerical_failure, "whitened overflow fails");
    require(rls.update(Vector::Constant(2, sub), 1.0, max) ==
                NumericalStatus::numerical_failure, "whitened direction underflow fails");
    require(rls.parameters() == control.parameters() &&
                rls.information_factor() == control.information_factor(),
            "failed update leaves state exactly unchanged");
    auto replay = control;
    require(rls.update(Vector::Ones(2), 2.5) == NumericalStatus::success &&
                replay.update(Vector::Ones(2), 2.5) == NumericalStatus::success &&
                rls.parameters() == replay.parameters() &&
                rls.information_factor() == replay.information_factor(),
            "failed update leaves transformed right-hand-side and discount unchanged");

    SquareRootRecursiveLeastSquares overflow(Vector::Zero(1), Matrix::Constant(1, 1, max));
    require(overflow.update(Vector::Constant(1, max), 0.0) ==
                NumericalStatus::numerical_failure && overflow.information_factor()(0, 0) == max,
            "unrepresentable true information norm preserves previous state");
    SquareRootRecursiveLeastSquares exhausted(Vector::Zero(1), Matrix::Constant(1, 1, sub), 0.01);
    require(exhausted.update(Vector::Zero(1), 0.0) == NumericalStatus::numerical_failure &&
                exhausted.information_factor()(0, 0) == sub,
            "forgetting must not silently erase the last diagonal");
    throws<std::runtime_error>([&] { exhausted.covariance_factor(); },
                               "unrepresentable covariance root fails explicitly");
}
void strict_small_covariance_prior() {
    // Exactly rank-one raw covariance. sqrt(2)*sqrt(8) rounds above 4,
    // so the normalized LLT can falsely resolve a positive second pivot.
    for (double sign:{1.,-1.}) {
        Matrix singular(2,2);singular<<2.,sign*4.,sign*4.,8.;
        throws<std::invalid_argument>([&]{
            (void)SquareRootRecursiveLeastSquares::from_covariance(Vector::Zero(2),singular);
        },"Exact singular correlated proper prior must not create spurious precision");
        Matrix positive=singular;
        positive(0,1)=positive(1,0)=std::nextafter(sign*4.,0.);
        const Vector initial=(Vector(2)<<1.,-2.).finished();
        const auto valid=SquareRootRecursiveLeastSquares::from_covariance(initial,positive,.9);
        require((valid.parameters().array()==initial.array()).all()&&
                    valid.information_factor().allFinite()&&valid.covariance_factor().allFinite(),
                "Nearby strictly positive represented prior remains admissible");
    }
    // All leading first/second minors positive, third determinant exactly 0.
    // This is a true three-coordinate singularity, not just a rank-one pair.
    Matrix rank2(3,3);rank2<<2.,0.,2.,0.,2.,2.,2.,2.,4.;
    throws<std::invalid_argument>([&]{
        (void)SquareRootRecursiveLeastSquares::from_covariance(Vector::Zero(3),rank2);
    },"Exact third Sylvester determinant must be positive for a proper prior");
    Matrix indefinite=rank2;indefinite(2,2)=std::nextafter(4.,0.);
    throws<std::invalid_argument>([&]{
        (void)SquareRootRecursiveLeastSquares::from_covariance(Vector::Zero(3),indefinite);
    },"Adjacent indefinite three-coordinate prior remains invalid");
    Matrix positive=rank2;positive(2,2)=4.+0x1p-47;
    auto valid=SquareRootRecursiveLeastSquares::from_covariance(Vector::Zero(3),positive,.95);
    require(valid.information_factor().allFinite()&&valid.covariance_factor().allFinite()&&
                valid.update(Vector::Ones(3),1.)==NumericalStatus::success,
            "Strictly positive near-singular prior keeps existing factor/update path");
    Matrix tolerated(2,2);tolerated<<1.,.25,.25+0x1p-50,2.;
    const auto near_symmetric=SquareRootRecursiveLeastSquares::from_covariance(Vector::Zero(2),tolerated);
    require(near_symmetric.information_factor().allFinite(),
            "Existing small accepted covariance asymmetry is unchanged");
}
} // namespace

int main() {
    strict_small_covariance_prior();
    factor_rotation_boundary();
    exact_centered_prior();
    weighted_batch_reference();
    scalar_known_answers();
    covariance_initialization();
    conditioning_and_range();
    exact_givens_cancellation();
    invalid_and_transactional();
    return 0;
}
