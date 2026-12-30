#include <control_library/kalman_smoother.hpp>

#include <Eigen/Cholesky>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

using namespace control_library;

namespace {

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

EstimatorResult snapshot(Vector mean, Matrix covariance) {
    return {std::move(mean), std::move(covariance), NumericalStatus::success, {}};
}

Matrix scalar(double value) {
    return Matrix::Constant(1, 1, value);
}

// Build all x[0:4] as a single affine transformation of independent Gaussian
// blocks (initial state, w[0], ..., w[3]). Condition this joint Gaussian once
// per data prefix. Neither the filter nor the RTS recursions enter this oracle.
void test_batch_conditioning() {
    constexpr int nodes = 5, n = 2, dim = nodes * n;
    Matrix transform = Matrix::Identity(dim, dim);
    Matrix noise = Matrix::Zero(dim, dim);
    Vector shifts(dim);
    shifts.head(n) << 0.4, -0.75;
    noise.topLeftCorner(n, n) << 1.0, -0.2, -0.2, 0.5;
    std::vector<RtsInterval> intervals;
    for (int k = 0; k < nodes - 1; ++k) {
        Matrix f(n, n), q(n, n);
        Vector offset(n);
        f << 0.9, 0.1 * (k + 1), -0.07 * k, 1.1 - 0.1 * k;
        q << 0.05 + 0.01 * k, 0.02, 0.02, 0.09;
        offset << -0.2 + k * 0.05, 0.3 - k * 0.15;
        intervals.push_back({f, q, offset});
        const int row = (k + 1) * n;
        transform.block(row, 0, n, row) = f * transform.block(row - n, 0, n, row);
        shifts.segment(row, n) = offset;
        noise.block(row, row, n, n) = q;
    }
    const Vector mean = transform * shifts;
    const Matrix prior = transform * noise * transform.transpose();

    // Two sensors in different directions; no observation at node 2.
    Matrix sensors = Matrix::Zero(4, dim);
    sensors.block(0, 0, 1, n) << 1.0, 0.3;
    sensors.block(1, 2, 1, n) << -0.2, 1.0;
    sensors.block(2, 6, 1, n) << 0.9, 0.1;
    sensors.block(3, 8, 1, n) << -0.1, 0.8;
    Vector observations(4), variances(4);
    observations << -0.5, 0.3, 1.1, -0.7;
    variances << 0.12, 0.25, 0.07, 0.18;
    const int prefix[nodes] = {1, 2, 2, 3, 4};
    Vector posterior_mean;
    Matrix posterior;
    std::vector<EstimatorResult> filtered;
    for (int k = 0; k < nodes; ++k) {
        const int count = prefix[k];
        const Matrix h = sensors.topRows(count);
        const Matrix cross = prior * h.transpose();
        Matrix observed = h * cross;
        observed.diagonal() += variances.head(count);
        const Eigen::LDLT<Matrix> factor(observed);
        check(factor.info() == Eigen::Success && factor.isPositive(), "Batch oracle solve");
        posterior_mean = mean + cross * factor.solve(observations.head(count) - h * mean);
        posterior = prior - cross * factor.solve(cross.transpose());
        filtered.push_back(snapshot(posterior_mean.segment(n * k, n),
                                    posterior.block(n * k, n * k, n, n)));
    }

    const auto result = smooth_rts(filtered, intervals);
    check(result.complete() && !result.failed_interval && result.smoothed.size() == nodes &&
              result.lag_one_covariances.size() == nodes - 1,
          "Time-varying smoothing status and indexing");
    for (int k = 0; k < nodes; ++k) {
        const int i = k * n;
        const auto& estimate = result.smoothed[k];
        check(estimate.complete() &&
                  estimate.state.isApprox(posterior_mean.segment(i, n), 1e-12),
              "Smoothed mean vs batch posterior");
        check(estimate.covariance.isApprox(posterior.block(i, i, n, n), 1e-12),
              "Smoothed covariance vs batch posterior");
        if (k + 1 < nodes) {
            check(result.lag_one_covariances[k].isApprox(posterior.block(i, i + n, n, n), 1e-12),
                  "Oriented lag covariance vs batch posterior");
        }
    }
    check(result.smoothed.back().state == filtered.back().state, "Terminal state unchanged");
    check(!result.smoothed.front().state.isApprox(filtered.front().state, 1e-4),
          "Future measurements refine the initial state");
}

void test_boundaries_and_scaling() {
    const auto node = snapshot(Vector::Ones(1), scalar(1.0));
    const auto single = smooth_rts({node}, {});
    check(single.complete() && single.smoothed.size() == 1 && single.lag_one_covariances.empty() &&
              single.smoothed[0].state == node.state &&
              single.smoothed[0].covariance == node.covariance,
          "One node is an identity pass");

    const RtsInterval identity{scalar(1.0), scalar(0.0)};
    const auto precise = snapshot(Vector::Zero(1), scalar(1e-24));
    const auto deterministic = smooth_rts({node, precise}, {identity});
    check(deterministic.complete() && deterministic.smoothed[0].state(0) == 0.0 &&
              deterministic.smoothed[0].covariance(0, 0) == 1e-24,
          "Preserve tiny conditional variance without cancellation");

    // A roundoff-sized residual in I-GF must not create artificial variance
    // when the conditional map is deterministic and highly informative.
    Matrix correlated(2, 2);
    correlated << 2.0, -0.5, -0.5, 1.0;
    const auto large = snapshot(Vector::Zero(2), 1e80 * correlated);
    const auto tiny = snapshot(Vector::Ones(2), 1e-40 * correlated);
    const auto exact = smooth_rts({large, tiny}, {{Matrix::Identity(2, 2), Matrix::Zero(2, 2)}});
    check(exact.complete() && exact.smoothed[0].covariance.isApprox(tiny.covariance, 1e-13),
          "No artificial uncertainty under deterministic dynamics");
    const auto prior = snapshot(Vector::Zero(1), scalar(2.0));
    const auto posterior = snapshot(Vector::Ones(1), scalar(1e-40));
    const auto walk = smooth_rts({prior, posterior}, {{scalar(1.0), scalar(2e-40)}});
    check(walk.complete() && std::abs(walk.smoothed[0].covariance(0, 0) / 3e-40 - 1.0) < 1e-13,
          "Independent random walk with tiny positive noise");

    Matrix p = Matrix::Zero(2, 2);
    p.diagonal() << 1e-200, 1e200;
    const auto start = snapshot(Vector::Zero(2), p);
    const auto end = snapshot(Vector::Ones(2), 0.25 * p);
    const auto mixed = smooth_rts({start, end}, {{Matrix::Identity(2, 2), p}});
    check(mixed.complete(), "Mixed physical units");
    for (int j = 0; j < 2; ++j) {
        check(std::abs(mixed.smoothed[0].covariance(j, j) / p(j, j) - 0.5625) < 1e-13 &&
                  std::abs(mixed.lag_one_covariances[0](j, j) / p(j, j) - 0.125) < 1e-13 &&
                  std::abs(mixed.smoothed[0].state(j) - 0.5) < 1e-13,
              "Mixed-unit scalar references");
    }
}

void test_independent_conditional_range() {
    // Adding an unrelated stochastic coordinate to a deterministic or
    // near-deterministic one must not create roundoff-squared uncertainty.
    const double a = 0.1, p = 0x1p200;
    for (double q : {0.0, 1.0, 0x1p-200}) {
        Vector d(2), noise(2), prior(2), posterior(2), mean(2);
        d << a, 1.0; noise << q, 1.0; prior << p, 2.0;
        posterior << 1.0, 0.5; mean << 1.0, 0.5;
        const auto mixed = smooth_rts({snapshot(Vector::Zero(2),prior.asDiagonal()),
                                       snapshot(mean,posterior.asDiagonal())},
                                      {{d.asDiagonal(),noise.asDiagonal()}});
        const auto scalar_result = smooth_rts({snapshot(Vector::Zero(1),scalar(p)),
                                               snapshot(Vector::Ones(1),scalar(1.0))},
                                              {{scalar(a),scalar(q)}});
        // Independent conditional Gaussian for x1=a*x0+w. The very large
        // P makes q/(a*a*P) negligible, but its contribution to P0|1 is not.
        const long double aa = a, pp = p, qq = q;
        const long double forecast = aa*aa*pp+qq;
        const long double g=aa*pp/forecast;
        const long double ref=pp*qq/forecast+g*g;
        const auto close = [](double actual,long double expected) {
            return std::isfinite(actual) && std::abs(static_cast<long double>(actual)/expected-1.0L) < 3e-14L;
        };
        check(mixed.complete() && scalar_result.complete() &&
                  close(mixed.smoothed[0].covariance(0,0),ref) &&
                  close(scalar_result.smoothed[0].covariance(0,0),ref) &&
                  close(mixed.smoothed[0].state(0),g) &&
                  close(mixed.lag_one_covariances[0](0,0),g) &&
                  mixed.smoothed[0].covariance(0,1)==0.0,
              "Independent deterministic/near-deterministic conditional variance is not polluted by a neighbor");
    }

    // A subnormal ratio Q/forecast rounds to zero alone, but its product
    // with P is representable. A zero terminal variance exposes the term.
    const double tiny = 0x1p-1000;
    const auto tiny_noise=smooth_rts({snapshot(Vector::Zero(1),scalar(0x1p1000)),
                                      snapshot(Vector::Zero(1),scalar(0.0))},
                                     {{scalar(1.0),scalar(tiny)}});
    check(tiny_noise.complete() && tiny_noise.smoothed[0].covariance(0,0)==tiny,
          "Keep the conditional variance when Q/forecast alone underflows");

    // The cross-covariance a*P underflows, but the ratio to a small
    // forecast remains representable and changes the smoothed mean.
    const auto small_cross=smooth_rts({snapshot(Vector::Zero(1),scalar(0x1p-600)),
                                       snapshot(Vector::Constant(1,0x1p150),scalar(0x1p-1051))},
                                      {{scalar(0x1p-600),scalar(0x1p-1050)}});
    check(small_cross.complete() && small_cross.smoothed[0].state(0)==1.0 &&
              small_cross.smoothed[0].covariance(0,0)==0x1p-600,
          "Representable gain and state correction survive underflowing a*P");

    // Even a positive subnormal forecast can have large relative rounding
    // error. The deterministic gain 1/a does not depend on that variance.
    const double f=0.75*0x1p-500;
    const auto tiny_forecast=smooth_rts({snapshot(Vector::Zero(1),scalar(0x1p-73)),
                                         snapshot(Vector::Constant(1,0x1p-500),
                                                  scalar(std::numeric_limits<double>::denorm_min()))},
                                        {{scalar(f),scalar(0.0)}});
    check(tiny_forecast.complete() && std::abs(tiny_forecast.smoothed[0].state(0)/(4.0/3.0)-1.0)<1e-14,
          "Deterministic state gain does not inherit subnormal forecast rounding");
    check(std::abs(tiny_forecast.smoothed[0].covariance(0,0)/(0x1p-74/0.5625)-1.0)<1e-14,
          "Deterministic covariance uses the exact scalar inverse transition");
}

void test_diagonal_state_cancellation_and_range() {
    const auto smooth = [](double x, double p, double next, double pnext,
                           double transition, double noise, double offset) {
        const EstimatorResult first{Vector::Constant(1, x), Matrix::Constant(1, 1, p),
                                    NumericalStatus::success, {}};
        const EstimatorResult last{Vector::Constant(1, next), Matrix::Constant(1, 1, pnext),
                                   NumericalStatus::success, {}};
        const RtsInterval link{Matrix::Constant(1, 1, transition), Matrix::Constant(1, 1, noise),
                               Vector::Constant(1, offset)};
        const auto result = smooth_rts({first, last}, {link});
        check(result.complete(), "Representable independent smoothing must succeed");
        check(result.smoothed[1].state == last.state && result.smoothed[1].covariance == last.covariance,
              "Terminal filtered estimate must be retained exactly");
        return result.smoothed.front();
    };
    const auto direct = smooth(0x1p54, 1.0, 1.0, 0.5, 1.0, 0.0, 0.0);
    check(direct.state(0) == 1.0 && direct.covariance(0, 0) == 0.5,
          "Deterministic smoothed posterior is not lost by subtracting a distant prior");
    check(smooth(1.0, 1.0, 0x1p54 + 4.0, 0.5, 1.0, 0.0, 0x1p54).state(0) == 4.0,
          "Inverse affine deterministic state does not inherit forecast offset rounding");
    check(smooth(0x1p1023, 1.0, 0.0, 0.5, 2.0, 0.0, -0x1p1023).state(0) == 0x1p1022,
          "Finite affine prediction after an individually overflowing transition product");
    check(smooth(0x1p1022, 1.0, 0x1p1023, 0.5, 2.0, 0.0, -0x1p1023).state(0) == 0x1p1023,
          "Inverse transition rescales an individually overflowing affine difference");
    // Conditional mean Q*x/(a^2*P+Q) is approximately one even though
    // gain rounds to one and the naive innovation update erases the prior.
    const auto almost = smooth(0x1p54, 0x1p54, 0.0, 1.0, 1.0, 1.0, 0.0);
    check(std::abs(almost.state(0) - 1.0) <= 2e-15,
          "Nearly deterministic stochastic conditional contribution survives");
    const auto tiny = smooth(0x1p1000, 0x1p600, 0.0, 1.0, 1.0, 0x1p-600, 0.0);
    check(std::abs(tiny.state(0) / 0x1p-200 - 1.0) <= 2e-15,
          "Conditional ratio smaller than binary64 range times a huge state remains finite");
    // Negative transition; exact numerator Q*x + aP*(next-offset) = 1,
    // even though each product is rounded at scale 2^53 or larger.
    const auto rare_future = smooth(0.0, 0x1p-600, 0x1p1000, 0.0, 1.0, 0x1p600, 0.0);
    check(std::abs(rare_future.state(0) / 0x1p-200 - 1.0) <= 2e-15,
          "Gain smaller than binary64 range times a huge future state remains finite");
    const EstimatorResult zero{Vector::Zero(1), Matrix::Ones(1,1), NumericalStatus::success, {}};
    const EstimatorResult maximum{Vector::Constant(1,std::numeric_limits<double>::max()),
                                  Matrix::Zero(1,1), NumericalStatus::success, {}};
    const auto impossible = smooth_rts({zero,maximum}, {{Matrix::Constant(1,1,0.5), Matrix::Zero(1,1)}});
    check(!impossible.complete() && impossible.failed_interval == 0 && impossible.smoothed.empty() &&
              impossible.lag_one_covariances.empty(), "True out-of-range inverse affine state returns no partial trajectory");
    const auto cancellation = smooth(0x1p53, 1.0, 0x1p53 - 1.0, 0.5, -1.0, 1.0, 0.0);
    check(cancellation.state(0) == 0.5,
          "Stochastic exact affine numerator retains its small cancellation tail");
}

void test_deterministic_triangular_mean() {
    const Matrix identity=Matrix::Identity(2,2),zero=Matrix::Zero(2,2);
    // Q=0 constrains the earlier state exactly by the inverse affine
    // transition. The prior can be arbitrarily far from that smoothed state.
    for(double H:{1.,1024.,0x1p27,0x1p40,0x1p53})
        for(double slope:{.5,1.,2.,-1.})for(bool lower:{false,true})for(double shift:{0.,.5}) {
            Matrix F=identity;F(lower?1:0,lower?0:1)=slope;
            const Vector target=Eigen::Vector2d(-1.,2.),offset=Vector::Constant(2,shift);
            const Vector endpoint=F*target+offset;
            const Matrix posterior=.25*(F*F.transpose());
            const std::vector<EstimatorResult> record{snapshot(Vector::Constant(2,H),identity),snapshot(endpoint,posterior)};
            const auto result=smooth_rts(record,{{F,zero,offset}});
            check(result.complete()&&result.smoothed.front().state==target&&result.smoothed.back().state==endpoint,
                  "Coupled deterministic affine inverse is independent of the filtered prior");
            check((result.smoothed.front().covariance-.25*identity).norm()<1e-14&&
                  (result.lag_one_covariances.front()-.25*F.transpose()).norm()<1e-14&&
                  record.front().state==Vector::Constant(2,H),"Triangular mean repair leaves covariance/lag/input chronology unchanged");
        }
    Matrix F=identity;F(0,1)=1.;
    const double H=0x1p53;
    auto result=smooth_rts({snapshot(Vector::Zero(2),identity),snapshot(Vector::Constant(2,H),.25*(F*F.transpose()))},
                           {{F,zero,Eigen::Vector2d(.5,0.)}});
    check(result.complete()&&result.smoothed.front().state==Eigen::Vector2d(-.5,H),
          "An affine offset tail survives cancellation with a solved coordinate");
    const double d=std::numeric_limits<double>::denorm_min();
    F=2.*identity;F(0,1)=1.;
    for(double m:{0.,1.,2.,3.,4.,5.,6.}) {
        result=smooth_rts({snapshot(Vector::Zero(2),identity),snapshot(Eigen::Vector2d(m*d,2.*d),.25*(F*F.transpose()))},{{F,zero}});
        const double expected=(m-1.)*.5*d;
        check(result.complete()&&result.smoothed.front().state(0)==expected&&result.smoothed.front().state(1)==d,
              "Triangular exact row quotient rounds subnormal midpoints to even");
    }
    // A genuinely out-of-range inverse state still returns an empty result.
    const double max=std::numeric_limits<double>::max();F=.5*identity;F(0,1)=.25;
    result=smooth_rts({snapshot(Vector::Zero(2),identity),snapshot(Eigen::Vector2d(max,0.),.25*(F*F.transpose()))},{{F,zero}});
    check(!result.complete()&&result.failed_interval==0&&result.smoothed.empty()&&result.lag_one_covariances.empty(),
          "Triangular unrepresentable physical inverse rejects atomically");
}

void test_dense_deterministic_covariance_range() {
    // Prior H*I, no measurements or a known posterior S<=I at the first
    // node: next covariance is H*F*S*F', so the exact conditional covariance
    // and oriented lag are H*S and H*S*F'. F's inverse has signed entries,
    // and direct binary64 intermediates overflow before cancelling.
    const double h=std::scalbn(1.0,1023);
    const Matrix prior=h*Matrix::Identity(2,2), zero=Matrix::Zero(2,2);
    const Vector mean=Vector::Zero(2);
    for (double shrink : {1.0,0.25}) {
        Matrix f(2,2); f<<0.5,0.5,0.5,0.75; f*=shrink;
        for (int kind=0;kind<3;++kind) {
            Matrix posterior=Matrix::Identity(2,2);
            if(kind==1)posterior<<0.75,0.0,0.0,0.5;
            if(kind==2)posterior<<0.75,-0.125,-0.125,0.5;
            const Matrix next=h*(f*posterior*f.transpose());
            const auto result=smooth_rts({snapshot(mean,prior),snapshot(mean,next)},{{f,zero,{}}});
            check(result.complete() && !result.failed_interval && result.smoothed.size()==2 &&
                  result.lag_one_covariances.size()==1,"Dense deterministic finite covariance despite product overflow");
            const Matrix covariance=result.smoothed[0].covariance/h;
            const Matrix lag=result.lag_one_covariances[0]/h;
            check((covariance-posterior).cwiseAbs().maxCoeff()<5e-14 &&
                  (lag-posterior*f.transpose()).cwiseAbs().maxCoeff()<5e-14,
                  "Dense deterministic covariance and oriented lag analytic reference");
            check(result.smoothed[0].state==mean && result.smoothed[1].covariance==next &&
                  result.smoothed[0].covariance==result.smoothed[0].covariance.transpose(),
                  "Dense covariance repair leaves means and terminal node unchanged");
        }
    }
    // The existing relative forecast consistency allowance admits this tiny
    // increase, but the exact inverse posterior exceeds binary64 range.
    // Do not clamp it or publish a partial trajectory.
    Matrix f(2,2); f<<0.125,0.125,0.125,0.1875;
    const double max=std::numeric_limits<double>::max();
    const Matrix pmax=max*Matrix::Identity(2,2);
    const Matrix outside=max*((1.0+std::scalbn(1.0,-38))*(f*f.transpose()));
    const auto rejected=smooth_rts({snapshot(mean,pmax),snapshot(mean,outside)},{{f,zero,{}}});
    check(!rejected.complete() && rejected.failed_interval==0 && rejected.smoothed.empty() &&
          rejected.lag_one_covariances.empty() &&
          rejected.message.find("invalid smoothed covariance")!=std::string::npos,
          "Truly unrepresentable deterministic covariance fails transactionally");
    // Clearly inconsistent filtered uncertainty remains a failure before any
    // replay, and stochastic covariance stays on the original Joseph path.
    const Matrix inconsistent=h*(1.125*(f*f.transpose()));
    const auto bad=smooth_rts({snapshot(mean,prior),snapshot(mean,inconsistent)},{{f,zero,{}}});
    check(!bad.complete() && bad.failed_interval==0 && bad.smoothed.empty() &&
          bad.lag_one_covariances.empty() &&
          bad.message.find("filtered covariance exceeds forecast")!=std::string::npos,
          "Dense covariance consistency remains strict");
}

void test_dense_mean_correction_range() {
    const double top = std::numeric_limits<double>::max();
    const double tiny = std::numeric_limits<double>::denorm_min();
    const Matrix identity = Matrix::Identity(2, 2);
    Matrix permutation(2, 2);
    permutation << 0.0, 1.0, 1.0, 0.0;
    const auto vector = [](double x, double y) {
        return (Vector(2) << x, y).finished();
    };
    const auto run = [&](double f, double q, const Vector& current, const Vector& next,
                         double next_variance, const Vector& expected_mean,
                         double expected_variance, double expected_lag,
                         const Vector& offset = Vector()) {
        const std::vector<EstimatorResult> filtered{
            snapshot(current, identity), snapshot(next, next_variance * identity)};
        const auto result = smooth_rts(filtered, {{f * permutation, q * identity, offset}});
        check(result.complete() && result.smoothed.size() == 2 &&
                  result.lag_one_covariances.size() == 1 &&
                  result.smoothed.front().state == expected_mean &&
                  result.smoothed.front().covariance == expected_variance * identity &&
                  result.lag_one_covariances.front() == expected_lag * permutation &&
                  result.smoothed.back().state == next &&
                  result.smoothed.back().covariance == next_variance * identity &&
                  filtered.front().state == current && filtered.front().covariance == identity,
              "Dense exact endpoint mean replay preserves independently known covariance and lag");
    };
    // F is a non-diagonal permutation. For Q=3I, G=F^T/4.
    // The mean innovation is 2*DBL_MAX, but the correction and output fit.
    run(1.0, 3.0, vector(0.0, -top), vector(top, 0.0), 1.0,
        vector(0.0, -top * .5), .8125, .25);
    // Deterministic F=permutation/2 gives G=2*permutation, so the
    // unrepresentable correction cancels the previous mean to a finite state.
    run(.5, 0.0, vector(0.0, -top), vector(top * .25, 0.0), .125,
        vector(0.0, top * .5), .5, .25);
    run(1.0, 0.0, vector(0.0, -top), vector(top, 0.0), .5,
        vector(0.0, top), .5, .5);
    // Known affine offset is already included in the finite prediction.
    run(1.0, 3.0, vector(0.0, -top * .5), vector(top, 0.0), 1.0,
        vector(0.0, 0.0), .8125, .25, vector(-top * .5, 0.0));
    // A zero gain entry must not contaminate the other valid coordinate.
    run(1.0, 0.0, vector(0.0, -top), vector(top, tiny), .5,
        vector(tiny, top), .5, .5);

    const auto overflow = smooth_rts(
        {snapshot(Vector::Zero(2), identity), snapshot(vector(top, 0.0), .03125 * identity)},
        {{.25 * permutation, Matrix::Zero(2, 2)}});
    check(overflow.status == NumericalStatus::numerical_failure &&
              overflow.failed_interval == 0 && overflow.smoothed.empty() &&
              overflow.lag_one_covariances.empty(),
          "Genuinely unrepresentable dense smoothed mean still rejects atomically");
    const auto inconsistent = smooth_rts(
        {snapshot(vector(0.0, -top), identity), snapshot(vector(top, 0.0), 5.0 * identity)},
        {{permutation, 3.0 * identity}});
    check(inconsistent.status == NumericalStatus::numerical_failure &&
              inconsistent.failed_interval == 0 && inconsistent.smoothed.empty() &&
              inconsistent.lag_one_covariances.empty(),
          "Dense mean range handling cannot bypass covariance consistency");
}

void test_diagonal_covariance_and_lag_range() {
    const auto smooth = [](double x, double p, double next_state, double next_variance,
                           double transition, double noise) {
        const EstimatorResult first{Vector::Constant(1, x), Matrix::Constant(1, 1, p),
                                    NumericalStatus::success, {}};
        const EstimatorResult last{Vector::Constant(1, next_state), Matrix::Constant(1, 1, next_variance),
                                   NumericalStatus::success, {}};
        return smooth_rts({first, last}, {{Matrix::Constant(1, 1, transition),
                                          Matrix::Constant(1, 1, noise)}});
    };
    // Gain ~2^-1200 alone is unrepresentable, but its product with the
    // finite next variance has the value 2^-600 to binary64 precision.
    const auto underflow = smooth(0.0, 0x1p-600, 0.0, 0x1p600, 1.0, 0x1p600);
    check(underflow.complete() && underflow.lag_one_covariances[0](0, 0) == 0x1p-600 &&
              underflow.smoothed[0].covariance(0, 0) == 0x1p-600,
          "Underflowed smoothing gain retains a representable lag product");
    // Deterministic gain 2^1024 is not a finite double; inverse state,
    // lag_one = 2^-1026 * 2^1024 and conditional variance 2^1022 are finite.
    const auto overflow = smooth(1.0, 0x1p1023, 0x1p-1024, 0x1p-1026, 0x1p-1024, 0.0);
    check(overflow.complete() && overflow.smoothed[0].state(0) == 1.0 &&
              overflow.lag_one_covariances[0](0, 0) == 0.25 &&
              overflow.smoothed[0].covariance(0, 0) == 0x1p1022,
          "Overflowed smoothing gain need not lose finite conditional moments");
    const double tiny = std::numeric_limits<double>::denorm_min();
    const auto deterministic = smooth(0.0, 8.0 * tiny, 0.0, tiny, 2.0 / 3.0, 0.0);
    check(deterministic.complete() && deterministic.lag_one_covariances[0](0, 0) == 2.0 * tiny &&
              deterministic.smoothed[0].covariance(0, 0) == 2.0 * tiny,
          "Smoothed variance must not square an already rounded subnormal lag");
    // Forecast = (1.5^2 + 1)*tiny = 3.25*tiny. Conditional variance
    // tiny/3.25 + tiny*(1.5/3.25)^2 > 0.5*tiny, rounds to one unit.
    const auto stochastic = smooth(0.0, tiny, 0.0, tiny, 1.5, tiny);
    check(stochastic.complete() && stochastic.lag_one_covariances[0](0, 0) == 0.0 &&
              stochastic.smoothed[0].covariance(0, 0) == tiny,
          "Aggregate conditional subnormal terms before final rounding");
    // 1.5^2*tiny rounds to two units, not the three units from an
    // intermediate-rounded product. A posterior of three is inconsistent.
    const auto inconsistent = smooth(0.0, tiny, 0.0, 3.0 * tiny, 1.5, 0.0);
    check(!inconsistent.complete() && inconsistent.failed_interval == 0 && inconsistent.smoothed.empty() &&
              inconsistent.lag_one_covariances.empty(), "Correctly rounded forecast rejects larger filtered covariance");
    const auto vanished = smooth(0.0, tiny, 0.0, 0.0, 0.6, 0.0);
    check(!vanished.complete() && vanished.failed_interval == 0 && vanished.smoothed.empty(),
          "True sub-half-subnormal forecast is not numerically positive definite");
}

void test_diagonal_independent_channels() {
    constexpr Eigen::Index dimensions = 5;
    constexpr Eigen::Index nodes = 12;
    Vector transition(dimensions), process(dimensions);
    transition << -0.75, 0.6, -1.05, 0.9, 0.4;
    process << 0.3, 0.25, 0.3, 0.35, 0.25;
    std::vector<EstimatorResult> filtered;
    std::vector<RtsInterval> intervals;
    Matrix expected_state(dimensions, nodes);
    Matrix expected_variance(dimensions, nodes);
    Matrix expected_lag(dimensions, nodes - 1);
    for (Eigen::Index node = 0; node < nodes; ++node) {
        Vector mean(dimensions);
        Matrix covariance = Matrix::Zero(dimensions, dimensions);
        for (Eigen::Index i = 0; i < dimensions; ++i) {
            mean(i) = 0.2 * std::sin(0.13 * static_cast<double>((i + 1) * node));
            covariance(i, i) = 0.1 + 0.01 * static_cast<double>((node + i) % 4);
        }
        filtered.push_back(snapshot(std::move(mean), std::move(covariance)));
        if (node + 1 < nodes) {
            intervals.push_back({transition.asDiagonal(), process.asDiagonal(),
                                 Vector::Constant(dimensions, 0.01 * static_cast<double>(node))});
        }
    }

    expected_state.col(nodes - 1) = filtered.back().state;
    expected_variance.col(nodes - 1) = filtered.back().covariance.diagonal();
    for (Eigen::Index node = nodes - 1; node-- > 0;) {
        for (Eigen::Index i = 0; i < dimensions; ++i) {
            const double a = transition(i);
            const double prior = filtered[static_cast<std::size_t>(node)].covariance(i, i);
            const double q = process(i);
            const double forecast = (prior * a) * a + q;
            const double gain = (prior * a) / forecast;
            const double prediction =
                a * filtered[static_cast<std::size_t>(node)].state(i) + intervals[node].offset(i);
            const double cross = gain * expected_variance(i, node + 1);
            const double left = 1.0 - gain * a;
            expected_state(i, node) = filtered[static_cast<std::size_t>(node)].state(i) +
                                      gain * (expected_state(i, node + 1) - prediction);
            expected_variance(i, node) = cross * gain + left * prior * left + gain * q * gain;
            expected_lag(i, node) = cross;
        }
    }

    const auto result = smooth_rts(filtered, intervals);
    check(result.complete(), "Independent diagonal smoothing must complete");
    for (Eigen::Index node = 0; node < nodes; ++node) {
        check(result.smoothed[static_cast<std::size_t>(node)].state.isApprox(
                  expected_state.col(node), 1e-12),
              "Independent diagonal smoothed mean");
        check(result.smoothed[static_cast<std::size_t>(node)].covariance.diagonal().isApprox(
                  expected_variance.col(node), 1e-12),
              "Independent diagonal smoothed covariance");
    }
    for (Eigen::Index node = 0; node + 1 < nodes; ++node) {
        check(result.lag_one_covariances[static_cast<std::size_t>(node)].diagonal().isApprox(
                  expected_lag.col(node), 1e-12),
              "Independent diagonal lag-one covariance");
    }
}

void invalid(const std::vector<EstimatorResult>& nodes, const std::vector<RtsInterval>& links) {
    try {
        smooth_rts(nodes, links);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Invalid smoothing argument accepted");
}

void test_failures() {
    const Matrix id = Matrix::Identity(2, 2);
    const Matrix zero = Matrix::Zero(2, 2);
    const auto node = snapshot(Vector::Zero(2), id);
    const RtsInterval link{id, zero};
    invalid({}, {});
    invalid({node, node}, {});
    invalid({snapshot(Vector(), Matrix())}, {});
    invalid({node, node}, {{id, id, Vector::Zero(1)}});
    invalid({node, node}, {{id, -id}});
    invalid({node, node}, {{scalar(1.0), id}});
    invalid({node, node}, {{id, id, Vector::Constant(2, std::numeric_limits<double>::infinity())}});
    auto bad = node;
    bad.status = NumericalStatus::numerical_failure;
    invalid({bad}, {});
    bad = node;
    bad.covariance(0, 1) = 0.01;
    invalid({bad}, {});
    bad = node;
    bad.covariance.diagonal() << 1.0, -0.01;
    invalid({bad}, {});
    bad.covariance(0, 1) = bad.covariance(1, 0) = 1.1;
    invalid({bad}, {});

    const auto singular = snapshot(Vector::Zero(2), Matrix::Ones(2, 2));
    const auto failed = smooth_rts({singular, node, node}, {link, link});
    check(failed.status == NumericalStatus::numerical_failure && failed.failed_interval == 0 &&
              !failed.message.empty() && failed.smoothed.empty() &&
              failed.lag_one_covariances.empty(),
          "Singular forecast exposes no partial trajectory");
    auto larger = node;
    larger.covariance << 0.9, 0.3, 0.3, 0.9;
    const auto mismatch = smooth_rts({node, node, larger}, {link, link});
    check(!mismatch.complete() && mismatch.failed_interval == 1,
          "Inconsistent covariance increase in a rotated direction");
    const auto overflow = smooth_rts({node, node}, {{id * 1e200, id}});
    check(!overflow.complete() && overflow.failed_interval == 0, "Forecast overflow");
}

void test_reused_workspace_mixed_intervals_and_failure() {
    // Alternate independent channels and a permutation link. The permutation
    // uses the general state/covariance path but leaves the covariance diagonal.
    const Matrix id=Matrix::Identity(2,2);
    Matrix covariance=0.2*id;
    covariance(0,1)=covariance(1,0)=-0.0;
    std::vector<EstimatorResult> filtered;
    for(int k=0;k<4;++k) {
        filtered.push_back(snapshot((Vector(2)<<0.1*k,-0.2+0.03*k).finished(),covariance));
    }
    Matrix first(2,2), permutation(2,2), last(2,2);
    first << 0.7, 0.0, 0.0, 0.8;
    permutation << 0.0,1.0,1.0,0.0;
    last << 0.6,0.0,0.0,0.9;
    std::vector<RtsInterval> intervals{{first,0.4*id},{permutation,0.4*id},{last,0.4*id}};
    const auto original=filtered;
    const auto result=smooth_rts(filtered,intervals);
    check(result.complete(), "Mixed diagonal and permutation RTS intervals complete");
    Vector next_mean=filtered.back().state;
    Matrix next_covariance=filtered.back().covariance;
    for(std::size_t end=intervals.size();end>0;--end) {
        const std::size_t k=end-1;
        const Matrix& f=intervals[k].transition;
        const Matrix forecast=f*filtered[k].covariance*f.transpose()+intervals[k].process_covariance;
        const Matrix gain=forecast.llt().solve(f*filtered[k].covariance).transpose();
        const Matrix lag=gain*next_covariance;
        const Vector mean=filtered[k].state+gain*(next_mean-f*filtered[k].state);
        const Matrix cov=filtered[k].covariance+gain*(next_covariance-forecast)*gain.transpose();
        check(result.smoothed[k].state.isApprox(mean,1e-14) &&
              result.smoothed[k].covariance.isApprox(cov,1e-14) &&
              result.lag_one_covariances[k].isApprox(lag,1e-14),
              "Mixed-branch RTS mean, covariance and lag agree with independent formulas");
        if(k!=1) {
            check(!std::signbit(result.smoothed[k].covariance(0,1)) &&
                  !std::signbit(result.smoothed[k].covariance(1,0)),
                  "Diagonal RTS covariance retains canonical positive-zero off-diagonals");
        }
        next_mean=mean;
        next_covariance=cov;
    }
    for(std::size_t k=0;k<filtered.size();++k) {
        check(filtered[k].state==original[k].state && filtered[k].covariance==original[k].covariance,
              "RTS leaves input records unchanged");
    }
    // First coordinate succeeds but second forecast variance is zero; even
    // after prior intervals and one coordinate, no partial result may escape.
    filtered[0].covariance(1,1)=0.0;
    intervals[0].process_covariance.setZero();
    intervals[0].process_covariance(0,0)=0.4;
    const auto before_failure=filtered;
    auto failed=smooth_rts(filtered,intervals);
    check(failed.status==NumericalStatus::numerical_failure && failed.failed_interval==0 &&
          failed.smoothed.empty() && failed.lag_one_covariances.empty(),
          "Partial backward and diagonal-coordinate failure exposes no estimate");
    for(std::size_t k=0;k<filtered.size();++k) {
        check(filtered[k].state==before_failure[k].state && filtered[k].covariance==before_failure[k].covariance,
              "RTS failure leaves input records unchanged");
    }
}

} // namespace

int main() {
    test_batch_conditioning();
    test_boundaries_and_scaling();
    test_independent_conditional_range();
    test_diagonal_state_cancellation_and_range();
    test_dense_mean_correction_range();
    test_dense_deterministic_covariance_range();
    test_deterministic_triangular_mean();
    test_diagonal_covariance_and_lag_range();
    test_diagonal_independent_channels();
    test_failures();
    test_reused_workspace_mixed_intervals_and_failure();
}
