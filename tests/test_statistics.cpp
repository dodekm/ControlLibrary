#include <control_library/statistics.hpp>

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace control_library;
#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition))                                                                          \
            throw std::runtime_error("check failed: " #condition);                                 \
    } while (false)

template <class F> void must_throw(F&& f) {
    bool threw = false;
    try {
        f();
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);
}

void test_partial_fft_autocorrelation() {
    Vector impulses = Vector::Zero(3072);
    impulses(0) = 1.0;
    impulses(impulses.size() - 1) = -1.0;
    // At 1024 the shorter transform fits exactly. One more lag needs
    // the next transform size to avoid wrapping the endpoint product.
    for (Eigen::Index limit : {1024, 1025}) {
        const Vector rho = residual_autocorrelation(impulses, limit);
        CHECK(rho(0) == 1.0 && rho.size() == limit + 1);
        CHECK(rho.tail(limit).cwiseAbs().maxCoeff() < 2e-14);
    }

    constexpr Eigen::Index count = 3071;
    constexpr Eigen::Index limit = 1025;
    Vector deviations(count);
    for (Eigen::Index i = 0; i < count; ++i)
        deviations(i) = static_cast<double>((i * 13 + (i % 7) * (i % 11)) % 91 - 45) / 32.0;
    const Vector record = deviations.array() + 0x1p40;
    const Vector centered = deviations.array() - deviations.mean();
    const double denominator = centered.squaredNorm();
    const Vector rho = residual_autocorrelation(record, limit);
    CHECK(rho(0) == 1.0 && rho.size() == limit + 1);
    double expected_sum = 0.0;
    for (Eigen::Index lag = 1; lag <= limit; ++lag) {
        const double reference = centered.head(count - lag).dot(centered.tail(count - lag)) /
                                 denominator;
        CHECK(std::abs(rho(lag) - reference) < 2e-12);
        expected_sum += reference * reference / static_cast<double>(count - lag);
    }
    const double expected_q = static_cast<double>(count) * (count + 2.0) * expected_sum;
    CHECK(std::abs(ljung_box_statistic(record, limit) - expected_q) < 2e-12 * expected_q);
}

void test_compensated_running_mean() {
    // Following the first two samples the exact mean lies halfway between
    // two binary64 values. The third centered difference is 1, not 2. A
    // rounded-mean-only Welford accumulator returns 7/3 instead of 4/3.
    const double origin = 0x1p53;
    Matrix data(3, 2);
    data << origin, -2*origin, origin + 2, -2*origin - 4, origin + 2, -2*origin - 4;
    const Matrix covariance = (Matrix(2, 2) << 4./3, -8./3, -8./3, 16./3).finished();
    const Vector mean = (Vector(2) << origin + 2, -2*origin - 4).finished();
    std::array<int, 3> order{{0,1,2}};
    do {
        RunningStatistics online(2);
        for (auto k : order) online.update(data.row(k).transpose());
        CHECK(online.count() == 3 && online.mean() == mean);
        CHECK(online.sample_covariance().isApprox(covariance, 1e-14));
        CHECK(online.population_covariance().isApprox((2./3)*covariance, 1e-14));
        for (int split : {1,2}) {
            RunningStatistics first(2), second(2), empty(2);
            for (int k = 0; k < split; ++k) first.update(data.row(order[static_cast<std::size_t>(k)]).transpose());
            for (int k = split; k < 3; ++k) second.update(data.row(order[static_cast<std::size_t>(k)]).transpose());
            // Copy via empty merge must preserve the compensation, not just public mean/scatter.
            empty.merge(first);
            empty.merge(second);
            CHECK(empty.count() == 3 && empty.mean() == mean);
            CHECK(empty.sample_covariance().isApprox(covariance, 1e-14));
            const Matrix pop = empty.population_covariance();
            empty.merge(empty);
            CHECK(empty.count() == 6 && empty.mean() == mean);
            CHECK(empty.population_covariance().isApprox(pop, 1e-14));
        }
    } while (std::next_permutation(order.begin(), order.end()));

    // Uneven group counts and differing units/offsets. The independent oracle
    // uses only small integer deviations, avoiding another large-offset mean.
    constexpr Eigen::Index N = 257;
    Matrix deviations(N, 3), shifted(N, 3);
    const Vector offsets = (Vector(3) << 0x1p53, -0x1p55, 0x1p45).finished();
    for (Eigen::Index k = 0; k < N; ++k) {
        deviations.row(k) << 2.0*((k*17)%19-9), 8.0*((k*11)%13-6), .25*((k*7)%23-11);
        shifted.row(k) = offsets.transpose()+deviations.row(k);
    }
    const Vector average = deviations.colwise().mean().transpose();
    const Matrix centered = deviations.rowwise()-average.transpose();
    const Matrix expected = centered.transpose()*centered/static_cast<double>(N-1);
    RunningStatistics sequential(3), a(3), b(3), c(3);
    for (Eigen::Index k = 0; k < N; ++k) {
        sequential.update(shifted.row(k).transpose());
        (k < 3 ? a : (k < 53 ? b : c)).update(shifted.row(k).transpose());
    }
    a.merge(b); a.merge(c);
    CHECK(sequential.count() == N && a.count() == N);
    CHECK(sequential.mean() == offsets+average && a.mean() == offsets+average);
    CHECK(sequential.sample_covariance().isApprox(expected, 2e-14));
    CHECK(a.sample_covariance().isApprox(expected, 2e-14));

    // Cancellation across large positive/negative measurements should not
    // erase the small exact mean. Check all stream orderings and merge splits.
    const double values[] = {1e16, 1.0, -1e16};
    order={{0,1,2}};
    do {
        RunningStatistics stream(1), left(1), right(1);
        for (auto k : order) stream.update(Vector::Constant(1,values[k]));
        left.update(Vector::Constant(1,values[order[0]]));
        right.update(Vector::Constant(1,values[order[1]]));
        right.update(Vector::Constant(1,values[order[2]]));
        left.merge(right);
        CHECK(std::abs(stream.mean()(0)-1./3)<2e-15);
        CHECK(std::abs(left.mean()(0)-1./3)<2e-15);
        CHECK(std::abs(stream.sample_covariance()(0,0)/1e32-1)<1e-14);
        CHECK(std::abs(left.sample_covariance()(0,0)/1e32-1)<1e-14);
    } while (std::next_permutation(order.begin(), order.end()));

    // Failed updates/merges must leave the small mean correction intact;
    // checking only the rounded public mean cannot detect a lost correction.
    RunningStatistics transaction(1), hostile(1);
    transaction.update(Vector::Constant(1, origin));
    transaction.update(Vector::Constant(1, origin+2));
    hostile.update(Vector::Constant(1, -std::numeric_limits<double>::max()));
    must_throw([&] { transaction.update(hostile.mean()); });
    must_throw([&] { transaction.merge(hostile); });
    CHECK(transaction.count()==2 && transaction.mean()(0)==origin && transaction.sample_covariance()(0,0)==2);
    RunningStatistics copied = transaction;
    copied.update(Vector::Constant(1, origin+2));
    CHECK(copied.count()==3 && copied.mean()(0)==origin+2);
    CHECK(std::abs(copied.sample_covariance()(0,0)-4./3)<1e-14);
    transaction.update(Vector::Constant(1, origin+2));
    CHECK(transaction.count()==3 && transaction.mean()(0)==origin+2);
    CHECK(std::abs(transaction.sample_covariance()(0,0)-4./3)<1e-14);
}

void test_tiny_running_mean_and_cross() {
    const double q = std::numeric_limits<double>::denorm_min(), high = 0x1p500;
    const Vector zero = Vector::Zero(2), same = (Vector(2) << q, high).finished();
    const double expected_cross = 0x1p-574 / 3.0;
    const auto verify = [&](const RunningStatistics& r) {
        CHECK(r.count() == 3 && r.mean()(0) == q && r.mean()(1) == 2.0 * high / 3.0);
        const Matrix cov = r.sample_covariance();
        CHECK(cov(0, 0) == 0.0 && cov(0, 1) == cov(1, 0));
        CHECK(std::abs(cov(0, 1) / expected_cross - 1.0) < 3e-15);
        CHECK(std::abs(cov(1, 1) / (0x1p1000 / 3.0) - 1.0) < 3e-15);
        CHECK(std::abs(r.population_covariance()(0, 1) / (2.0 * expected_cross / 3.0) - 1.0) < 3e-15);
    };
    RunningStatistics sequential(2);
    sequential.update(zero); sequential.update(same);
    CHECK(sequential.mean()(0) == 0.0); // exact half-quantum tie
    auto copy = sequential;
    sequential.update(same); verify(sequential);
    RunningStatistics singleton(2); singleton.update(same);
    copy.merge(singleton); verify(copy);
    RunningStatistics left(2), right(2);
    left.update(zero); right.update(same); right.update(same);
    left.merge(right); verify(left);
    RunningStatistics negative(1);
    negative.update(Vector::Zero(1)); negative.update(Vector::Constant(1,-q));
    CHECK(negative.mean()(0) == 0.0 && std::signbit(negative.mean()(0)));
    negative.update(Vector::Constant(1,-q)); CHECK(negative.mean()(0) == -q);
    RunningStatistics tie_left(1), tie_right(1);
    tie_left.update(Vector::Constant(1,-5*q));
    tie_right.update(Vector::Constant(1,-2*q));
    tie_right.update(Vector::Constant(1,-6*q));
    tie_right.update(Vector::Constant(1,3*q));
    auto tie_reverse = tie_right; tie_reverse.merge(tie_left); tie_left.merge(tie_right);
    CHECK(tie_left.mean()(0) == -2*q && tie_reverse.mean()(0) == -2*q);
    RunningStatistics repeated_tie(1);
    for (double v : {3*q,-q,2*q,-4*q,-6*q,-2*q,55*q,-3*q})
        repeated_tie.update(Vector::Constant(1,v));
    CHECK(repeated_tie.mean()(0) == 6*q);

    // Tiny and regular branches may be crossed in either merge order.
    RunningStatistics tiny(1), regular(1);
    tiny.update(Vector::Zero(1)); tiny.update(Vector::Constant(1,q));
    regular.update(Vector::Constant(1,0x1p-898));
    auto alternate = regular; alternate.merge(tiny); tiny.merge(regular);
    CHECK(tiny.mean()(0) == 0x1p-898 / 3.0 && alternate.mean()(0) == tiny.mean()(0));
    // Rejected mixed-unit scatter update retains the encoded tiny low part;
    // the subsequent valid update must still recover the previously lost half.
    RunningStatistics transaction(2); transaction.update(zero); transaction.update(same);
    const Matrix prior = transaction.sample_covariance();
    must_throw([&] { transaction.update((Vector(2) << q,std::numeric_limits<double>::max()).finished()); });
    CHECK(transaction.count() == 2 && transaction.mean()(0) == 0.0 &&
          (transaction.sample_covariance().array() == prior.array()).all());
    transaction.update(same); verify(transaction);
}

void test_running_signed_sum_cancellation() {
    for (double scale : {1.0, 0x1p500}) {
        RunningStatistics sequential(1), left(1), right(1);
        int row = 0;
        for (double factor : {14.0,-4.0,-5.0,-5.0}) {
            const Vector x = Vector::Constant(1,factor*scale);
            sequential.update(x);
            if (row++ < 3) left.update(x); else right.update(x);
        }
        // Sum is exactly zero in both scales. Repeated division of the mean
        // used to leave a residual of scale*2^-106.
        CHECK(sequential.mean()(0) == 0.0);
        auto reverse = right;
        left.merge(right); reverse.merge(sequential);
        CHECK(left.mean()(0) == 0.0);
        CHECK(std::abs(left.sample_covariance()(0,0) / ((262.0/3.0)*scale*scale) - 1.0) < 3e-15);
        CHECK(reverse.count() == 5 && reverse.mean()(0) == -scale);
    }
    // A wide signed pair leaves a small independently representable mean.
    RunningStatistics mixed(1), large(1), small(1);
    const double large_value=0x1p500, small_value=0x1p400;
    for (double v : {large_value,small_value,-large_value}) mixed.update(Vector::Constant(1,v));
    large.update(Vector::Constant(1,large_value)); large.update(Vector::Constant(1,-large_value));
    small.update(Vector::Constant(1,small_value)); large.merge(small);
    CHECK(mixed.mean()(0) == small_value/3.0 && large.mean()(0) == small_value/3.0);
    // Count multiplication can overflow although every observation is
    // identical and all centered moments are finite (zero).
    RunningStatistics constant(1); constant.update(Vector::Constant(1,std::numeric_limits<double>::max()));
    for (int i=0;i<10;++i) constant.merge(constant);
    CHECK(constant.count()==1024 && constant.mean()(0)==std::numeric_limits<double>::max() &&
          constant.sample_covariance()(0,0)==0.0);
    if constexpr (std::numeric_limits<Eigen::Index>::digits >= 61) {
        // Self merging a nonintegral mean exercises exact integer-count
        // multiplication beyond the binary64 integer precision limit.
        RunningStatistics many(1);
        for (double v : {1.0,2.0,4.0}) many.update(Vector::Constant(1,v));
        for (int i=0;i<54;++i) many.merge(many);
        CHECK(many.count()==static_cast<Eigen::Index>(std::uint64_t{3}<<54));
        CHECK(many.mean()(0)==7.0/3.0);
        CHECK(std::abs(many.population_covariance()(0,0)/(14.0/9.0)-1.0)<3e-15);
        many.update(Vector::Constant(1,1.0));
        CHECK(many.count()==static_cast<Eigen::Index>((std::uint64_t{3}<<54)+1));
        CHECK(many.mean()(0)==7.0/3.0);
    }
}

void test_original_small_covariance_spd_contract() {
    // Although rounded correlation LLT may succeed, the raw determinant
    // of [[5,15],[15,45]] is exactly zero and no proper Gaussian density
    // or standard chi-square diagnostic exists for that singular model.
    auto verify=[](const Matrix& P,bool valid) {
        const Vector residual=Vector::Ones(P.rows()),zero=Vector::Zero(P.rows());
        auto call=[&](int method) {
            switch(method) {
                case 0:return whiten_residual(residual,P).squaredNorm();
                case 1:return gaussian_log_likelihood(zero,zero,P);
                case 2:return normalized_innovation_squared(residual,P);
                default:return innovation_consistency(residual,P).statistic;
            }
        };
        for (int method=0;method<4;++method) {
            bool invalid=false;
            try {
                const double r=call(method);
                CHECK(valid && std::isfinite(r));
            } catch (const std::invalid_argument&) {invalid=true;}
            CHECK(invalid==!valid);
        }
    };
    for (double sign:{1.,-1.}) {
        Matrix p(2,2);p<<5.,sign*15.,sign*15.,45.;verify(p,false);
        Matrix positive=p;positive(0,1)=positive(1,0)=std::nextafter(sign*15.,0.);verify(positive,true);
        Matrix negative=p;negative(0,1)=negative(1,0)=std::nextafter(sign*15.,sign*30.);verify(negative,false);
    }
    // Gram of rows (2,1),(-3,-3),(-3,-2): positive first and second
    // leading minors with an exactly vanishing third determinant.
    Matrix p(3,3);p<<5.,-9.,-8.,-9.,18.,15.,-8.,15.,13.;verify(p,false);
    Matrix positive=p;positive(2,2)=std::nextafter(13.,14.);verify(positive,true);
    Matrix negative=p;negative(2,2)=std::nextafter(13.,0.);verify(negative,false);
    Matrix tolerated(2,2);tolerated<<1.,.25,.25+0x1p-50,2.;verify(tolerated,true);
    verify(Matrix::Identity(3,3),true);
}

int main() {
    test_original_small_covariance_spd_contract();
    test_running_signed_sum_cancellation();
    test_tiny_running_mean_and_cross();
    test_compensated_running_mean();
    test_partial_fft_autocorrelation();
    Matrix x(4, 2);
    x << 1, 2, 3, 4, 5, 6, 7, 8;
    const auto stats = sample_statistics(x);
    CHECK(stats.count == 4);
    CHECK((stats.mean - (Vector(2) << 4, 5).finished()).norm() < 1e-12);
    CHECK((stats.covariance -
           (Matrix(2, 2) << 20.0 / 3.0, 20.0 / 3.0, 20.0 / 3.0, 20.0 / 3.0).finished())
              .norm() < 1e-12);
    CHECK((sample_statistics(x.topRows(1)).covariance).isZero(0.0));
    // The tiny column's variance underflows, but its covariance with a
    // large signal does not. A huge constant column must stay centered at zero.
    Matrix heterogeneous(2, 3);
    heterogeneous << 0.0, 0.0, 0x1p1023, 0x1p-1040, 0x1p500, 0x1p1023;
    const auto mixed = sample_statistics(heterogeneous);
    CHECK(mixed.mean(0) == 0x1p-1041 && mixed.mean(1) == 0x1p499);
    CHECK(mixed.mean(2) == 0x1p1023 && mixed.covariance.col(2).isZero(0.0));
    CHECK(mixed.covariance(0, 0) == 0.0 && mixed.covariance(1, 1) == 0x1p999);
    CHECK(mixed.covariance(0, 1) == 0x1p-541 && mixed.covariance(1, 0) == 0x1p-541);
    // Opposite huge products cancel exactly. The small tails disappeared
    // when the original data were scaled and translated before their Gram
    // product, although their cross covariance is fully representable.
    const double huge_cross=0x1p500;
    for (double b : {1.0,0x1p-100,0x1p-500}) {
        const double c=0.25*b;
        Matrix crossed(6,2);
        crossed << huge_cross,huge_cross,-huge_cross,-huge_cross,
                   huge_cross,-huge_cross,-huge_cross,huge_cross,b,c,-b,-c;
        const auto covariance=sample_covariance(crossed);
        CHECK(covariance(0,1)==2.0*b*c/5.0 && covariance(0,1)==covariance(1,0));
        CHECK(sample_covariance(crossed.colwise().reverse())(0,1)==2.0*b*c/5.0);
        crossed.col(1)*=-1;
        CHECK(sample_covariance(crossed)(0,1)==-2.0*b*c/5.0);
        crossed << huge_cross,huge_cross,-huge_cross,-huge_cross,
                   huge_cross,-huge_cross,-huge_cross,huge_cross,b,c,2*b,3*c;
        CHECK(sample_covariance(crossed)(0,1)==b*c); // nonzero mean numerator correction
    }
    Matrix tiny_crossed(6,2);
    tiny_crossed << huge_cross,huge_cross,-huge_cross,-huge_cross,
                    huge_cross,-huge_cross,-huge_cross,huge_cross,
                    0x1p-537,0x1p-537,0x1p-536,0x1.8p-536;
    CHECK(sample_covariance(tiny_crossed)(0,1)==std::numeric_limits<double>::denorm_min());
    tiny_crossed.col(1)*=-1;
    CHECK(sample_covariance(tiny_crossed)(0,1)==-std::numeric_limits<double>::denorm_min());
    Matrix impossible_variance(3,1);impossible_variance << 0x1p512,-0x1p512,0.0;
    must_throw([&] { (void)sample_covariance(impossible_variance); });


    RunningStatistics a(2), b(2);
    for (int i = 0; i < 2; ++i)
        a.update(x.row(i).transpose());
    for (int i = 2; i < 4; ++i)
        b.update(x.row(i).transpose());
    a.merge(b);
    CHECK((a.mean() - stats.mean).norm() < 1e-12);
    CHECK((a.sample_covariance() - stats.covariance).norm() < 1e-12);

    // A useful mean must not depend on whether a square or a scatter fits in double.
    const double limit = std::numeric_limits<double>::max();
    Matrix extremes(2, 2);
    extremes << limit, -limit, -limit, -limit;
    const auto means = sample_mean(extremes);
    CHECK(means(0) == 0.0 && means(1) == -limit);
    must_throw([&] { (void)sample_mean(Matrix(0, 2)); });
    must_throw([&] { (void)sample_mean(Matrix::Constant(1, 1, std::numeric_limits<double>::infinity())); });
    Matrix cancellation(3, 1);
    cancellation << 1e16, 1.0, -1e16;
    CHECK(std::abs(sample_mean(cancellation)(0) - 1.0 / 3.0) < 1e-15);
    // A global downscale for possible high-end overflow used to erase the
    // exact least-subnormal mean of two tiny tails and opposite DBL_MAX.
    const double quantum = std::numeric_limits<double>::denorm_min();
    Matrix range_mean(4,4);
    range_mean << limit, limit, -limit, -limit, -limit, -limit, limit, limit,
                  2*quantum, 3*quantum, -2*quantum, -3*quantum,
                  2*quantum, 3*quantum, -2*quantum, -3*quantum;
    const Vector range_expected = (Vector(4) << quantum, 2*quantum, -quantum, -2*quantum).finished();
    CHECK((sample_mean(range_mean).array() == range_expected.array()).all());
    CHECK((sample_mean(range_mean.colwise().reverse()).array() == range_expected.array()).all());
    Matrix ties(4,4);
    ties << limit, limit, limit, -limit, -limit, -limit, -limit, limit,
            quantum, 2*quantum, 3*quantum, -quantum,
            quantum, 3*quantum, 3*quantum, -quantum;
    const Vector tie_mean = sample_mean(ties);
    CHECK(tie_mean(0) == 0.0 && tie_mean(1) == quantum && tie_mean(2) == 2*quantum);
    CHECK(tie_mean(3) == 0.0 && std::signbit(tie_mean(3)));
    Matrix twice_cancelled(5,1);
    twice_cancelled << 0x1p500, 1.0, 0x1p-54, -0x1p500, -1.0;
    CHECK(sample_mean(twice_cancelled)(0) == 0x1p-54 / 5.0);
    CHECK(sample_mean(-twice_cancelled)(0) == -0x1p-54 / 5.0);
    // The sum overflows while the mean is finite; division precedes rounding.
    Matrix large_sum(5,1); large_sum << limit, limit, limit, -limit, -limit;
    CHECK(sample_mean(large_sum)(0) == limit / 5.0);
    CHECK(sample_mean(Matrix::Constant(7,1,limit))(0) == limit);
    CHECK(sample_mean(Matrix::Constant(1,1,-limit))(0) == -limit);


    // If the updated mean rounds to an endpoint, the centered second moment
    // should still agree with an exact two-observation calculation.
    const double offset = 0x1p53;
    Matrix adjacent(2, 2);
    adjacent << offset, -offset, offset + 2.0, -offset - 2.0;
    const Matrix adjacent_cov = (Matrix(2, 2) << 2.0, -2.0, -2.0, 2.0).finished();
    CHECK(sample_covariance(adjacent).isApprox(adjacent_cov, 1e-14));
    CHECK(sample_covariance(adjacent.colwise().reverse()).isApprox(adjacent_cov, 1e-14));

    // Independent periodic oracle with a large offset and strongly mixed units.
    // Orthogonal four-sample patterns have known means and cross-products.
    Matrix mixed_scale(64, 3);
    const double pattern_u[] = {-1.5, -0.5, 0.5, 1.5};
    const double pattern_v[] = {-0.5, 1.5, -1.5, 0.5};
    for (Eigen::Index i = 0; i < mixed_scale.rows(); ++i) {
        const Eigen::Index k = i % 4;
        mixed_scale(i, 0) = 1e12 + 0.25 * pattern_u[k];
        mixed_scale(i, 1) = 1e-10 * pattern_v[k];
        mixed_scale(i, 2) = 1e3 * (pattern_u[k] + pattern_v[k]);
    }
    const auto mixed_stats = sample_statistics(mixed_scale);
    const double sample_correction = 64.0 / 63.0;
    Matrix mixed_covariance = Matrix::Zero(3, 3);
    mixed_covariance(0, 0) = sample_correction * 1.25 * 0.25 * 0.25;
    mixed_covariance(1, 1) = sample_correction * 1.25e-20;
    mixed_covariance(2, 2) = sample_correction * 2.5e6;
    mixed_covariance(0, 2) = mixed_covariance(2, 0) = sample_correction * 312.5;
    mixed_covariance(1, 2) = mixed_covariance(2, 1) = sample_correction * 1.25e-7;
    for (Eigen::Index row = 0; row < mixed_covariance.rows(); ++row) {
        for (Eigen::Index column = 0; column < mixed_covariance.cols(); ++column) {
            const double tolerance = 1e-12 * std::abs(mixed_covariance(row, column)) +
                                     (mixed_covariance(row, column) == 0.0 ? 1e-26 : 0.0);
            CHECK(std::abs(mixed_stats.covariance(row, column) - mixed_covariance(row, column)) <=
                  tolerance);
        }
    }
    CHECK((mixed_stats.covariance - mixed_stats.covariance.transpose()).norm() == 0.0);
    const Matrix mixed_scale_matrix =
        mixed_covariance.diagonal().cwiseSqrt().cwiseInverse().asDiagonal();
    const Matrix mixed_correlation =
        mixed_scale_matrix * mixed_stats.covariance * mixed_scale_matrix;
    Eigen::SelfAdjointEigenSolver<Matrix> mixed_eigenvalues(mixed_correlation);
    CHECK(mixed_eigenvalues.info() == Eigen::Success);
    CHECK(mixed_eigenvalues.eigenvalues().minCoeff() >= -1e-12);

    Matrix large_finite(2, 2);
    large_finite << 1e150, 2e150, -1e150, -2e150;
    const Matrix large_finite_covariance = sample_covariance(large_finite);
    CHECK(large_finite_covariance.isApprox((Matrix(2, 2) << 2e300, 4e300, 4e300, 8e300).finished(),
                                           1e-14));

    Matrix small_finite(2, 1);
    small_finite << 1e-154, -1e-154;
    const double small_finite_variance = sample_covariance(small_finite)(0, 0);
    CHECK(small_finite_variance > 0.0 && std::isfinite(small_finite_variance));
    CHECK(std::abs(small_finite_variance / 2e-308 - 1.0) < 1e-14);
    Matrix maximum_constant = Matrix::Constant(4, 1, limit);
    const auto maximum_stats = sample_statistics(maximum_constant);
    CHECK(maximum_stats.mean(0) == limit && maximum_stats.covariance(0, 0) == 0.0);
    Matrix minimum_subnormal(2, 1);
    minimum_subnormal << std::numeric_limits<double>::denorm_min(), 0.0;
    CHECK(sample_covariance(minimum_subnormal)(0, 0) == 0.0);
    RunningStatistics failed_update(1);
    failed_update.update(Vector::Constant(1, limit / 2));
    must_throw([&] { failed_update.update(Vector::Constant(1, -limit / 2)); });
    CHECK(failed_update.count() == 1 && failed_update.mean()(0) == limit / 2 &&
          failed_update.population_covariance()(0, 0) == 0.0);
    auto failed_copy = failed_update;
    failed_copy.update(Vector::Constant(1, limit/2));
    CHECK(failed_copy.count()==2 && failed_copy.mean()(0)==limit/2 && failed_copy.sample_covariance()(0,0)==0.0);
    bool invalid_dimension = false;
    try {
        RunningStatistics invalid(-1);
    } catch (const std::invalid_argument&) {
        invalid_dimension = true;
    }
    CHECK(invalid_dimension);

    // Isolated, balanced large pairs have exactly canceling lag-one
    // products. The only surviving numerator is two small products.
    for (int exponent : {54,200,267,300,500,536}) {
        const double a=std::scalbn(1.0,exponent);
        Vector signal(17);signal << a,a,0,a,-a,0,-a,-a,0,-a,a,0,1,1,0,-1,-1;
        const double expected=std::scalbn(1.0,-2*exponent-2);
        CHECK(residual_autocorrelation(signal,1)(1)==expected);
        CHECK(residual_autocorrelation(signal.reverse(),1)(1)==expected);
        if(exponent==267) CHECK(ljung_box_statistic(signal,1)==81.0*std::numeric_limits<double>::denorm_min());
        signal(13)=-1.0;signal(16)=1.0;
        CHECK(residual_autocorrelation(signal,1)(1)==-expected);
    }
    // Nonzero full-record mean; lag-one truncated means differ, so a
    // centered covariance of the two lag slices is not the autocorrelation.
    const double wide_lag=0x1p200;
    Vector shifted_lag(17);shifted_lag << wide_lag,wide_lag,0,wide_lag,-wide_lag,0,
       -wide_lag,-wide_lag,0,-wide_lag,wide_lag,0,1,1,0,-1,-2;
    const double shifted_expected=-std::scalbn(1.0/136.0,-200);
    CHECK(residual_autocorrelation(shifted_lag,1)(1)==shifted_expected);

    // This finite alternating series has exact scale-free correlations.
    Vector alternating(4);
    alternating << 1.0, -1.0, 1.0, -1.0;
    const Vector reference_rho = (Vector(4) << 1.0, -.75, .5, -.25).finished();
    for (double amplitude : {1e-200, 1.0, 1e200})
        CHECK(residual_autocorrelation(amplitude * alternating, 3).isApprox(reference_rho, 1e-14));

    Matrix covariance(2, 2);
    covariance << 4, 1, 1, 9;
    Vector residual(2);
    residual << 1, 2;
    CHECK(std::abs(normalized_innovation_squared(residual, covariance) - 0.6) < 1e-12);
    CHECK(std::abs(gaussian_log_likelihood(residual, Vector::Zero(2), covariance) -
                   (-0.5 * (2 * std::log(2 * std::acos(-1.0)) + std::log(35.0) + 0.6))) < 1e-12);
    // The true correlation 2^-1000 is representable, but dividing its
    // covariance by the large deviation first used to underflow one side.
    Matrix mixed_units(2, 2);
    mixed_units << 0x1p1000, 0x1p-1000, 0x1p-1000, 0x1p-1000;
    const Vector huge_residual = (Vector(2) << 0x1p1000, 0.0).finished();
    const Vector mixed_white = whiten_residual(huge_residual, mixed_units);
    CHECK(mixed_white(0) == 0x1p500 && mixed_white(1) == -0x1p-500);
    // Four products q/4 individually round to zero, but their sum does not.
    const double whitening_quantum=std::numeric_limits<double>::denorm_min();
    Matrix tiny_row=Matrix::Identity(5,5);
    for (int i=0;i<4;++i) tiny_row(i,4)=tiny_row(4,i)=0.25;
    Vector tiny_rhs=Vector::Constant(5,whitening_quantum);tiny_rhs(4)=0.0;
    CHECK(whiten_residual(tiny_rhs,tiny_row)(4)==-whitening_quantum);
    // Equally important: the factor coefficients, not the RHS, can be tiny.
    for (int i=0;i<4;++i) tiny_row(i,4)=tiny_row(4,i)=whitening_quantum;
    Vector normal_rhs=Vector::Constant(5,0.25);normal_rhs(4)=0.0;
    CHECK(whiten_residual(normal_rhs,tiny_row)(4)==-whitening_quantum);
    // The standardized RHS itself can round to zero before a small
    // Cholesky pivot amplifies its physically representable contribution.
    const double pivot_rho=std::nextafter(1.0,0.0);
    Matrix tiny_pivot(2,2);tiny_pivot << 1.0,pivot_rho*0x1p20,pivot_rho*0x1p20,0x1p40;
    const Vector pivot_rhs=(Vector(2)<<0.0,whitening_quantum).finished();
    CHECK(whiten_residual(pivot_rhs,tiny_pivot)(1)==64.0*whitening_quantum);
    // Signed first terms overflow an ordinary row summation even though
    // all exact solution components are finite.
    const double white_limit=std::numeric_limits<double>::max();
    for (int width : {6,8,10,16}) {
        const double a=width==6?0.375:width==8?0.3125:width==10?0.25:0.21875;
        Matrix wide=Matrix::Identity(width+1,width+1);
        for (int i=0;i<width;++i)wide(i,width)=wide(width,i)=i<width/2?a:-a;
        Vector rhs=Vector::Constant(width+1,0.9*white_limit);rhs(width)=-0.125*white_limit;
        const Vector got=whiten_residual(rhs,wide);
        CHECK((got.head(width).array()==rhs.head(width).array()).all());
        CHECK(std::abs(got(width)/(rhs(width)/std::sqrt(1.0-width*a*a))-1.0)<3e-15);
    }
    // A small physical diagonal scale makes r_i/D_i overflow; subtract the
    // previous row terms in physical units before dividing the final pivot.
    Matrix physical_wide=Matrix::Identity(5,5);
    for(int i=0;i<4;++i)physical_wide(i,4)=physical_wide(4,i)=0x1.cp-4;
    physical_wide(4,4)=0x1p-4;
    Vector physical_rhs=Vector::Constant(5,0x1.8p1023);physical_rhs(4)=0x1.5p1022;
    const Vector physical_z=whiten_residual(physical_rhs,physical_wide);
    CHECK((physical_z.head(4).array()==physical_rhs.head(4).array()).all() && physical_z(4)==0.0);

    mixed_units(0, 1) = mixed_units(1, 0) = -0x1p-1000;
    CHECK(whiten_residual(huge_residual, mixed_units)(1) == 0x1p-500);
    // Both deviations are small. A rounded subnormal intermediate quotient
    // must not lose accuracy before the second division rescales it to normal.
    const double nominal_root = 1.3 * 0x1p-27;
    const double small_variance = nominal_root * nominal_root;
    const double root = std::sqrt(small_variance);
    Matrix tiny_cross(2, 2);
    tiny_cross << small_variance, std::numeric_limits<double>::denorm_min(),
                  std::numeric_limits<double>::denorm_min(), small_variance;
    const auto restored = whiten_residual((Vector(2) << root * 0x1p500, 0.0).finished(), tiny_cross);
    int root_exponent = 0;
    const double root_fraction = std::frexp(root, &root_exponent);
    const double expected_component = -std::scalbn(1.0 / (root_fraction * root_fraction),
                                                  -1074 - 2 * root_exponent + 500);
    CHECK(std::abs(restored(1) / expected_component - 1.0) < 3e-15);
    // z^2=2^1024 is outside binary64, but -z^2/2 is finite.
    CHECK(gaussian_log_likelihood(Vector::Constant(1, 0x1p512), Vector::Zero(1),
                                  Matrix::Identity(1, 1)) == -0x1p1023);
    // Opposite finite observations need standardization before their difference
    // overflows, and the half squared norm still lies inside binary64 range.
    const double extreme_density = gaussian_log_likelihood(Vector::Constant(1, 0x1p1023),
        Vector::Constant(1, -0x1p1023), Matrix::Constant(1, 1, std::numeric_limits<double>::max()));
    CHECK(std::isfinite(extreme_density) && std::abs(extreme_density / -0x1p1023 - 1.0) < 3e-15);
    must_throw([] { (void)gaussian_log_likelihood(Vector::Constant(1, 0x1p513), Vector::Zero(1),
                                                 Matrix::Identity(1, 1)); });
    const double tiny_nis = std::numeric_limits<double>::denorm_min();
    const Vector tiny_quarters = (Vector(4) << 0x1p-538, -0x1p-538, 0x1p-538, -0x1p-538).finished();
    CHECK(normalized_innovation_squared(tiny_quarters, Matrix::Identity(4,4)) == tiny_nis);
    CHECK(innovation_consistency(tiny_quarters, Matrix::Identity(4,4)).statistic == tiny_nis);
    CHECK(normalized_innovation_squared(Vector::Constant(2, 0x1p-538), Matrix::Identity(2,2)) == 0.0);
    must_throw([] { (void)normalized_innovation_squared(Vector::Constant(1, 0x1p512),
                                                       Matrix::Identity(1,1)); });
    must_throw([] { (void)whiten_residual(Vector::Constant(1, 0x1p1023),
                                          Matrix::Constant(1,1,std::numeric_limits<double>::denorm_min())); });
    const auto diagnostic = innovation_consistency(residual, covariance);
    CHECK(diagnostic.degrees_of_freedom == 2 && std::abs(diagnostic.statistic - 0.6) < 1e-12);
    CHECK(std::abs(diagnostic.upper_tail_probability - std::exp(-0.3)) < 1e-13);
    CHECK(std::abs(chi_square_survival_probability(2.0, 2) - std::exp(-1.0)) < 1e-14);
    CHECK(std::abs(chi_square_survival_probability(3.841458820694124, 1) - 0.05) < 2e-8);
    CHECK(chi_square_survival_probability(0.0, 5) == 1.0);
    for (const Eigen::Index degrees : {static_cast<Eigen::Index>(100000000),
                                       static_cast<Eigen::Index>(1000000000),
                                       static_cast<Eigen::Index>(10000000000LL)}) {
        double previous = 1.0;
        const double count = static_cast<double>(degrees);
        for (double offset : {-4.0, -2.0, 0.0, 2.0, 4.0, 8.0}) {
            const double statistic = count + offset * std::sqrt(2.0 * count);
            const double probability = chi_square_survival_probability(statistic, degrees);
            CHECK(std::isfinite(probability) && probability >= 0.0 && probability <= previous);
            previous = probability;
        }
    }
    // Independent SciPy 1.17 gammaincc(a,x) reference values at the exact
    // binary64 statistic. Below 20M degrees, the old fixed iteration cap
    // threw for nine of these valid near-central cases. Far upper-tail
    // references also expose cancellation of the log-Gamma exponent.
    struct GammaReference { long long degrees; double statistic, probability; };
    const GammaReference gamma_references[] = {
        {64LL, 41.372583002030481, 0.98744933596610951},
        {64LL, 64, 0.47648830547625859},
        {64LL, 86.627416997969519, 0.031381381542076689},
        {64LL, 109.25483399593904, 0.0003665678327882626},
        {1000000LL, 994343.1457505076, 0.99996926503689298},
        {1000000LL, 1000000, 0.49981193680339447},
        {1000000LL, 1002828.4271247461, 0.022826432656559027},
        {1000000LL, 1005656.8542494924, 3.2627684238460384e-05},
        {1000000LL, 1011313.7084989848, 7.9017708369326541e-16},
        {1000000LL, 1028284.2712474619, 1.1059251746121404e-87},
        {4000000LL, 3988686.2915010154, 0.99996879940374628},
        {4000000LL, 3994343.1457505077, 0.97728805892084392},
        {4000000LL, 4000000, 0.49990596840248086},
        {4000000LL, 4005656.8542494923, 0.02278829582175133},
        {4000000LL, 4011313.7084989846, 3.2146928346410474e-05},
        {8000000LL, 7984000, 0.99996866207517499},
        {8000000LL, 7992000, 0.97727687028138255},
        {8000000LL, 8000000, 0.49993350961984073},
        {8000000LL, 8008000, 0.022777120680006493},
        {8000000LL, 8016000, 3.2007079309375806e-05},
        {16000000LL, 15977372.583002031, 0.99996856470929329},
        {16000000LL, 15988686.291501015, 0.97726896011461983},
        {16000000LL, 16000000, 0.49995298420133838},
        {16000000LL, 16011313.708498985, 0.022769217262112777},
        {16000000LL, 16022627.416997969, 3.190845319390373e-05},
        {19999998LL, 19974699.779983565, 0.99996853985867473},
        {19999998LL, 19987348.889991783, 0.97726694419429505},
        {19999998LL, 19999998, 0.49995794778917368},
        {19999998LL, 20012647.110008217, 0.022767202691567158},
        {19999998LL, 20025296.220016435, 3.1883350528581997e-05},
        {20000000LL, 19974701.778718654, 0.99996853985866418},
        {20000000LL, 19987350.889359325, 0.97726694419345717},
        {20000000LL, 20000000, 0.49995794779127628},
        {20000000LL, 20012649.110640675, 0.022767202690697624},
        {20000000LL, 20025298.221281346, 3.1883350517950344e-05},
        {10000000000LL, 9999434314.5750504, 0.99996833822038511},
        {10000000000LL, 9999717157.2875252, 0.97725063160486858},
        {10000000000LL, 10000000000, 0.49999811936805483},
        {10000000000LL, 10000282842.712475, 0.022750895490273065},
        {10000000000LL, 10000565685.42495, 3.1680706066976053e-05},
        {10000000000000000LL, 9999999434314576, 0.99996832876673192},
        {10000000000000000LL, 9999999717157288, 0.97724986863417129},
        {10000000000000000LL, 10000000000000000, 0.49999999811936807},
        {10000000000000000LL, 10000000282842712, 0.022750132892923883},
        {10000000000000000LL, 10000000565685424, 3.167125219463255e-05},
    };
    for (const auto& reference : gamma_references) {
        if (reference.degrees > std::numeric_limits<Eigen::Index>::max()) continue;
        const double probability = chi_square_survival_probability(reference.statistic,
            static_cast<Eigen::Index>(reference.degrees));
        CHECK(std::isfinite(probability));
        CHECK(std::abs(probability/reference.probability-1.0) < 5e-12);
    }
    // Integer shape has an independent finite-sum expression avoiding
    // asymptotic or iterative incomplete-gamma algorithms altogether.
    for (double x : {3.0,20.0,32.0,43.0,70.0}) {
        long double term = 1.0L, sum = term;
        for (int k = 1; k < 32; ++k) { term *= static_cast<long double>(x)/k; sum += term; }
        const double probability = static_cast<double>(std::exp(-static_cast<long double>(x))*sum);
        CHECK(std::abs(chi_square_survival_probability(2*x,64)/probability-1.0)<5e-14);
    }

    const double threshold_df = 20000000.0;
    CHECK(std::abs(chi_square_survival_probability(threshold_df, 20000000) -
                   0.4999579477912763) < 1e-12);
    CHECK(std::abs(chi_square_survival_probability(
                       threshold_df + 2.0 * std::sqrt(2.0 * threshold_df), 20000000) -
                   0.022767202690697624) < 1e-12);
    CHECK(std::abs(chi_square_survival_probability(
                       threshold_df + 4.0 * std::sqrt(2.0 * threshold_df), 20000000) -
                   3.1883350517950344e-5) < 1e-15);
    const double large_df = 100000000.0;
    CHECK(std::abs(chi_square_survival_probability(large_df, 100000000) -
                   0.4999811936805463) < 1e-12);
    CHECK(std::abs(chi_square_survival_probability(
                       large_df + 2.0 * std::sqrt(2.0 * large_df), 100000000) -
                   0.02275776688392221) < 1e-12);
    CHECK(std::abs(chi_square_survival_probability(
                       large_df + 4.0 * std::sqrt(2.0 * large_df), 100000000) -
                   3.176597495002537e-5) < 1e-15);

    // Rescale the coordinates and covariance by D=diag(1e-10,1e10). NIS is invariant.
    Matrix scaled_covariance(2, 2);
    scaled_covariance << 4e-20, 1.0, 1.0, 9e20;
    Vector scaled_residual(2);
    scaled_residual << 1e-10, 2e10;
    CHECK(std::abs(normalized_innovation_squared(scaled_residual, scaled_covariance) - 0.6) <
          1e-12);
    Matrix tiny_covariance = Matrix::Zero(2, 2);
    tiny_covariance.diagonal() << 1e-300, 4e-300;
    Vector tiny_residual(2);
    tiny_residual << 1e-150, 4e-150;
    CHECK(std::abs(normalized_innovation_squared(tiny_residual, tiny_covariance) - 5.0) < 1e-12);

    // Adjacent binary64 statistics across the least-subnormal survival
    // midpoint, independently checked with 100-digit integer gamma sums.
    // Forming a rounded subnormal exp(log_factor) first gave false zero
    // or false nonzero outputs even a long way from these halfway points.
    const double survival_quantum=std::numeric_limits<double>::denorm_min();
    struct TailBoundary { Eigen::Index dof; double last_nonzero,first_zero; };
    const TailBoundary tails[]={
        {2,0x1.74910d52d3051p+10,0x1.74910d52d3052p+10},
        {4,0x1.77e0e41d70b9ap+10,0x1.77e0e41d70b9bp+10},
        {6,0x1.7ada0593fdb09p+10,0x1.7ada0593fdb0ap+10},
        {10,0x1.8044e846d0304p+10,0x1.8044e846d0305p+10},
        {500,0x1.6441a42a69abep+11,0x1.6441a42a69abfp+11},
        {1,0x1.72a0c4dc874fap+10,0x1.72a0c4dc874fbp+10},
        {3,0x1.764828daebd73p+10,0x1.764828daebd74p+10},
        {11,0x1.818c5730596f7p+10,0x1.818c5730596f8p+10},
        {65,0x1.b77018ef4eaaep+10,0x1.b77018ef4eaafp+10},
        {501,0x1.6485364f8d90fp+11,0x1.6485364f8d910p+11}};
    for (const auto& boundary:tails) {
        CHECK(chi_square_survival_probability(boundary.last_nonzero,boundary.dof)==survival_quantum);
        CHECK(chi_square_survival_probability(boundary.first_zero,boundary.dof)==0.0);
        CHECK(std::nextafter(boundary.last_nonzero,std::numeric_limits<double>::infinity())==boundary.first_zero);
    }
    CHECK(chi_square_survival_probability(0x1.77e0e3f37f4eap+10,4)==survival_quantum);
    CHECK(chi_square_survival_probability(0x1.74910d533e64fp+10,2)==0.0);
    const auto aggregate = aggregate_independent_consistency({diagnostic, diagnostic});
    CHECK(aggregate.degrees_of_freedom == 4 && std::abs(aggregate.statistic - 1.2) < 1e-12);
    // The total is independent of report order. Each unit added separately
    // to 2^53 used to round back to that value, losing all 4096 units.
    if constexpr (std::numeric_limits<Eigen::Index>::digits >= 54) {
        const Eigen::Index large_dof = static_cast<Eigen::Index>(0x1p53);
        std::vector<ChiSquareConsistency> runs(4096, {1.0, 1, 0.5});
        runs.insert(runs.begin(), {0x1p53, large_dof, 0.5});
        const auto forward = aggregate_independent_consistency(runs);
        std::reverse(runs.begin(), runs.end());
        const auto reverse = aggregate_independent_consistency(runs);
        CHECK(forward.statistic == 0x1p53 + 4096.0 && forward.degrees_of_freedom == large_dof + 4096);
        CHECK(forward.statistic == reverse.statistic &&
              forward.upper_tail_probability == reverse.upper_tail_probability);
    }
    // DBL_MAX-ULP + (5/8+5/8)ULP rounds to DBL_MAX, despite an
    // overflowing intermediate rounded sum. Conversely two quarter-ULP
    // increments at DBL_MAX form the exact overflowing halfway tie.
    const double aggregate_max = std::numeric_limits<double>::max();
    const double aggregate_prev = std::nextafter(aggregate_max, 0.0);
    const double aggregate_ulp = aggregate_max - aggregate_prev;
    const auto finite_boundary = aggregate_independent_consistency({
        {aggregate_prev,1,0.0},{0.625*aggregate_ulp,1,0.0},{0.625*aggregate_ulp,1,0.0}});
    CHECK(finite_boundary.statistic == aggregate_max && finite_boundary.upper_tail_probability == 0.0);
    CHECK(aggregate_independent_consistency({{aggregate_max,1,0.0},
                                             {0.25*aggregate_ulp,1,0.0}}).statistic == aggregate_max);
    bool aggregate_overflow = false;
    try { (void)aggregate_independent_consistency({{aggregate_max,1,0.0},
                  {0.25*aggregate_ulp,1,0.0},{0.25*aggregate_ulp,1,0.0}}); }
    catch (const std::overflow_error&) { aggregate_overflow = true; }
    CHECK(aggregate_overflow);
    CHECK(aggregate_independent_consistency({{std::numeric_limits<double>::denorm_min(),1,1.0},
                  {std::numeric_limits<double>::denorm_min(),1,1.0}}).statistic ==
                  2.0 * std::numeric_limits<double>::denorm_min());
    must_throw([] { (void)aggregate_independent_consistency({
        {1.0,std::numeric_limits<Eigen::Index>::max(),0.5},{1.0,1,0.5}}); });
    CHECK(std::abs(aggregate.upper_tail_probability - chi_square_survival_probability(1.2, 4)) <
          1e-15);
    CHECK(std::abs(aggregate.upper_tail_probability - std::exp(-0.6) * (1.0 + 0.6)) < 1e-14);

    must_throw([] { (void)chi_square_survival_probability(-1.0, 2); });
    must_throw([] { (void)chi_square_survival_probability(1.0, 0); });
    must_throw([] { (void)innovation_consistency(Vector::Ones(2), Matrix::Identity(2, 2), -1); });
    must_throw([] {
        (void)normalized_innovation_squared(Vector::Ones(2),
                                            (Matrix(2, 2) << 1, 2, 0, 1).finished());
    });
    must_throw([] {
        (void)normalized_innovation_squared(Vector::Ones(2),
                                            (Matrix(2, 2) << 1, 1, 1, 1).finished());
    });
    must_throw([] { (void)aggregate_independent_consistency({}); });

    // Fixed LCG fixture, transformed to bounded zero-mean innovations. Compare
    // the implementation with direct finite-sum autocorrelations and Q formula.
    Vector white(1000);
    std::uint32_t state = 0x12345678u;
    for (Eigen::Index i = 0; i < white.size(); ++i) {
        double sum = 0.0;
        for (int j = 0; j < 12; ++j) {
            state = 1664525u * state + 1013904223u;
            sum += static_cast<double>(state) / 4294967296.0;
        }
        white(i) = sum - 6.0;
    }
    const Eigen::Index lag_count = 8;
    const Vector rho = residual_autocorrelation(white, lag_count);
    const Vector centered = white.array() - white.mean();
    const double denom = centered.squaredNorm();
    double expected_q = 0.0;
    for (Eigen::Index k = 1; k <= lag_count; ++k) {
        double numerator = 0.0;
        for (Eigen::Index i = k; i < centered.size(); ++i)
            numerator += centered(i) * centered(i - k);
        const double expected_rho = numerator / denom;
        CHECK(std::abs(rho(k) - expected_rho) < 2e-15);
        expected_q += expected_rho * expected_rho / static_cast<double>(white.size() - k);
    }
    expected_q *= static_cast<double>(white.size()) * static_cast<double>(white.size() + 2);
    CHECK(std::abs(ljung_box_statistic(white, lag_count) - expected_q) < 1e-11);
    const double whiteness_p = ljung_box_p_value(white, lag_count);
    CHECK(whiteness_p > 0.01 && whiteness_p < 0.99);
    CHECK(ljung_box_statistic(white, 5) >= 0.0);
    CHECK(ljung_box_p_value(white, 5) > 0.0);
    const Vector all_lags = residual_autocorrelation(white, white.size() - 1);
    for (Eigen::Index lag = 0; lag < white.size(); ++lag) {
        double expected_rho = 1.0;
        if (lag > 0) {
            double numerator = 0.0;
            for (Eigen::Index i = lag; i < centered.size(); ++i) {
                numerator += centered(i) * centered(i - lag);
            }
            expected_rho = numerator / denom;
        }
        CHECK(std::abs(all_lags(lag) - expected_rho) < 2e-12);
    }

    // Exercise the long-lag path when a small signal sits on a large offset.
    Vector base_record(4096), offset_record(4096);
    for (Eigen::Index i = 0; i < offset_record.size(); ++i) {
        const double time = static_cast<double>(i);
        const double periodic = std::sin(0.013 * time) + 0.45 * std::cos(0.037 * time);
        const double deterministic = 0.05 * static_cast<double>((17 * i) % 19 - 9);
        base_record(i) = 0.1 * (periodic + deterministic);
        offset_record(i) = 1e12 + base_record(i);
    }
    Vector offset_centered = offset_record.array() - offset_record(0);
    offset_centered.array() -= offset_centered.mean();
    const double offset_denominator = offset_centered.squaredNorm();
    const Vector offset_rho = residual_autocorrelation(offset_record, offset_record.size() - 1);
    CHECK(offset_rho(0) == 1.0 && offset_rho.allFinite());
    for (Eigen::Index lag = 1; lag < offset_record.size(); ++lag) {
        const double numerator = offset_centered.head(offset_centered.size() - lag)
                                     .dot(offset_centered.tail(offset_centered.size() - lag));
        CHECK(std::abs(offset_rho(lag) - numerator / offset_denominator) < 2e-12);
    }
    Vector base_centered = base_record.array() - base_record(0);
    base_centered.array() -= base_centered.mean();
    const double base_denominator = base_centered.squaredNorm();
    Vector base_reference(offset_record.size());
    base_reference(0) = 1.0;
    for (Eigen::Index lag = 1; lag < base_record.size(); ++lag) {
        const double numerator = base_centered.head(base_centered.size() - lag)
                                     .dot(base_centered.tail(base_centered.size() - lag));
        base_reference(lag) = numerator / base_denominator;
    }
    for (double amplitude : {1e-200, 1.0, 1e200}) {
        const Vector scaled_rho =
            residual_autocorrelation(amplitude * base_record, base_record.size() - 1);
        CHECK((scaled_rho - base_reference).stableNorm() <
              2e-12 * std::sqrt(double(base_record.size())));
    }
    must_throw([] { (void)ljung_box_p_value(Vector::Ones(10), 2, 2); });
}
