#include <control_library/interpolation.hpp>

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

using namespace control_library;

namespace {
void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}
void near(double actual, double expected, double tolerance, const char* message) {
    check(std::abs(actual - expected) <= tolerance, message);
}

void test_equal_width_endpoint_cancellation() {
    const double a=0x1.8000000000006p+0,y=std::nextafter(4.*a,0.);
    Vector x(3);x<<0.,1.,2.;Matrix samples(3,4);
    samples.col(0)<<0.,a,y;samples.col(1)<<0.,-a,-y;
    samples.col(2)<<-y,-a,0.;samples.col(3)<<y,a,0.;
    const PchipInterpolator p(x,samples);const double exact=0x1p-51;
    const auto left=p.derivative(0.),right=p.derivative(2.);
    check(left(0)==exact&&left(1)==-exact&&right(2)==exact&&right(3)==-exact,
          "Equal-width endpoint cancellation retains original signed slope and reflection");
    Vector xhalf(3);xhalf<<0.,.5,1.;const PchipInterpolator half(xhalf,samples);
    check(half.derivative(0.)(0)==2.*exact&&half.derivative(1.)(2)==2.*exact,
          "Equal-width exact signed endpoint residual uses physical coordinate units");
    Matrix control(3,2);control.col(0)<<0.,a,4.*a;
    control.col(1)<<0.,a,std::nextafter(4.*a,std::numeric_limits<double>::infinity());
    const PchipInterpolator clipped(x,control);
    check(clipped.derivative(0.)(0)==0.&&clipped.derivative(0.)(1)==0.,
          "True zero and true negative endpoint slope remain clipped");
    auto prev=p.evaluate(0.);for(int k=1;k<=256;++k){const double q=2.*k/256.;const auto current=p.evaluate(q),slope=p.derivative(q);
        check(current(0)>=prev(0)&&current(1)<=prev(1)&&current(2)>=prev(2)&&current(3)<=prev(3)&&
              slope(0)>=0.&&slope(1)<=0.&&slope(2)>=0.&&slope(3)<=0.,"Recovered endpoint slope retains monotone directions and reflection");prev=current;}
}

void test_nonuniform_endpoint_cancellation() {
    // Exact positive endpoint derivative with h=1,k=4:
    // [4*(2+4)*1 - (nextdown(25)-1)] / (1*4*5) = 2^-48/20.
    const double y=std::nextafter(25.,0.),exact=0x1.999999999999ap-53;
    Vector x(3);x<<0.,1.,5.;Matrix data(3,4);
    data.col(0)<<0.,1.,y;data.col(1)<<0.,-1.,-y;
    data.col(2)<<0.,1.,25.;data.col(3)<<0.,1.,std::nextafter(25.,std::numeric_limits<double>::infinity());
    const PchipInterpolator p(x,data);
    near(p.derivative(0.)(0),exact,4.*std::numeric_limits<double>::epsilon()*exact,
         "Unequal exact width endpoint must retain positive cancellation tail");
    near(p.derivative(0.)(1),-exact,4.*std::numeric_limits<double>::epsilon()*exact,
         "Unequal exact width endpoint retains reflected sample sign");
    check(p.derivative(0.)(2)==0.&&p.derivative(0.)(3)==0.,"True zero and negative endpoint stay clipped");
    const Vector reverse_x=-x.reverse();
    const Matrix reverse_data=data.colwise().reverse();
    const PchipInterpolator reversed(reverse_x,reverse_data);
    near(reversed.derivative(0.)(0),-exact,4.*std::numeric_limits<double>::epsilon()*exact,
         "Unequal physical grid reflection preserves signed derivative tail");
    near(reversed.derivative(0.)(1),exact,4.*std::numeric_limits<double>::epsilon()*exact,
         "Unequal physical grid and sample reflection preserves signed derivative tail");
    Vector query(5);query<<0.,1.,0.,5.,0.;
    check(p.evaluate(x)==data&&p.derivative(query).row(0).transpose()==p.derivative(0.)&&
          p.derivative(query).row(2).transpose()==p.derivative(0.),"Sample and repeated derivative stay consistent");
    auto previous=p.evaluate(0.);
    for(int i=1;i<=128;++i){const double q=5.*i/128.;const auto current=p.evaluate(q),slope=p.derivative(q);
        check(current(0)>=previous(0)&&current(1)<=previous(1)&&slope(0)>=0.&&slope(1)<=0.&&
              current(0)<=y&&current(1)>=-y,"Unequal near-cancelled endpoint retains shape");previous=current;}

    // Greater than 2^1022 physical coordinates exercise the exact width
    // certificate without overflowing a difference. All h,k are exact.
    Vector big_x(3);big_x<<0.,0x1p1020,0x1.4p1022;
    Matrix big_y(3,1);big_y<<0.,0x1p400,std::nextafter(25.*0x1p400,0.);
    const PchipInterpolator big(big_x,big_y);
    near(big.derivative(0.)(0),0x1.999999999999ap-673,4.*std::numeric_limits<double>::epsilon()*0x1.999999999999ap-673,
         "Unequal large represented widths retain scaled derivative");
    const double eta=std::numeric_limits<double>::denorm_min();
    Vector tiny_x(3);tiny_x<<0.,eta,5.*eta;
    Matrix tiny_y(3,1);tiny_y<<0.,0x1p-1022,std::nextafter(25.*0x1p-1022,0.);
    const PchipInterpolator tiny(tiny_x,tiny_y);
    near(tiny.derivative(0.)(0),0.8,4.*std::numeric_limits<double>::epsilon(),
         "Unequal subnormal exact widths and exponent-separated denominator");
}

void test_nonuniform_exact_reference() {
    const Vector knots = (Vector(3) << 0., 1., 3.).finished();
    Matrix data(3, 3);
    data << 0., 3., 0., 1., 0., 1., 5., -6., 0.;
    const PchipInterpolator p(knots, data);
    check(p.channels() == 3 && p.knots() == knots, "PCHIP input layout");
    // h = (1,2), d = (1,2); the weighted harmonic interior slope
    // is 9/7 and the one-sided slopes are 2/3 and 8/3.
    near(p.derivative(0.)(0), 2. / 3., 2e-15, "PCHIP left derivative");
    near(p.derivative(1.)(0), 9. / 7., 2e-15, "PCHIP weighted harmonic derivative");
    near(p.derivative(3.)(0), 8. / 3., 2e-15, "PCHIP right derivative");
    near(p.evaluate(.5)(0), 71. / 168., 2e-15, "PCHIP nonuniform first midpoint");
    near(p.derivative(.5)(0), 85. / 84., 2e-15, "PCHIP nonuniform first derivative");
    near(p.evaluate(2.)(0), 223. / 84., 2e-15, "PCHIP nonuniform second midpoint");
    near(p.derivative(2.)(0), 169. / 84., 2e-15, "PCHIP nonuniform second derivative");
    for (double t : {0., .2, .5, 1., 2., 2.8, 3.}) {
        near(p.evaluate(t)(1), 3. - 3. * t, 3e-15, "PCHIP affine channel");
        near(p.derivative(t)(1), -3., 2e-15, "PCHIP affine derivative");
    }
    check(p.derivative(1.)(2) == 0., "PCHIP derivative at a sampled extremum");
    check(p.evaluate(knots) == data, "PCHIP reproduces all samples exactly");

    const Vector queries = (Vector(5) << 2., .5, .5, 3., 0.).finished();
    const Matrix batch = p.evaluate(queries), derivatives = p.derivative(queries);
    for (Eigen::Index i = 0; i < queries.size(); ++i) {
        check(batch.row(i).transpose() == p.evaluate(queries(i)), "PCHIP batch preserves query order");
        check(derivatives.row(i).transpose() == p.derivative(queries(i)),
              "PCHIP batch derivatives match single queries");
    }
    check(p.evaluate(Vector()).rows() == 0 && p.evaluate(Vector()).cols() == 3,
          "PCHIP empty query batch retains channels");
}

void test_batch_hint_and_repeated_coordinates() {
    const auto same_bytes=[](const Vector& a,const Vector& b) {
        return a.size()==b.size() &&
               (a.size()==0 || std::memcmp(a.data(),b.data(),static_cast<std::size_t>(a.size())*sizeof(double))==0);
    };
    const auto verify=[&](const PchipInterpolator& p,const Vector& queries) {
        const Matrix values=p.evaluate(queries), slopes=p.derivative(queries);
        for(Eigen::Index i=0;i<queries.size();++i) {
            check(same_bytes(values.row(i).transpose(),p.evaluate(queries(i))),
                  "Repeated/hinted batch values preserve scalar bytes");
            check(same_bytes(slopes.row(i).transpose(),p.derivative(queries(i))),
                  "Repeated/hinted batch derivatives preserve scalar bytes");
        }
    };
    {
        Vector knots(129);Matrix samples(129,3);
        knots(0)=-3.;
        for(Eigen::Index i=1;i<knots.size();++i) knots(i)=knots(i-1)+.03125*(1+i%9);
        for(Eigen::Index i=0;i<knots.size();++i) {
            samples(i,0)=.5*i;
            samples(i,1)=std::sin(.1*i);
            samples(i,2)=i%2==0?0.:-0.;
        }
        const PchipInterpolator p(knots,samples);
        Vector q(6*(knots.size()-1));
        for(Eigen::Index i=0;i+1<knots.size();++i) {
            const double a=knots(i),b=knots(i+1);
            q.segment(6*i,6)<<a,std::nextafter(a,b),.5*(a+b),.5*(a+b),std::nextafter(b,a),b;
        }
        verify(p,q);
        std::reverse(q.data(),q.data()+q.size()); verify(p,q);
        for(Eigen::Index i=0;i<q.size();++i) std::swap(q(i),q((37*i+11)%q.size()));
        verify(p,q);
    }
    {
        const double tiny=std::numeric_limits<double>::denorm_min(),big=std::numeric_limits<double>::max();
        const Vector knots=(Vector(7)<<-big,-1.,-tiny,0.,tiny,1.,big).finished();
        Matrix y(knots.size(),3);y.col(0)=knots;y.col(1)=-knots;y.col(2).setZero();
        const PchipInterpolator p(knots,y);
        const Vector queries=(Vector(18)<<-big,-big,big,big,-0.,-0.,0.,0.,tiny,tiny,-tiny,-tiny,
                              -0.,0.,-.5,-.5,.5,.5).finished();
        verify(p,queries);
    }
    {
        const Vector knots=(Vector(2)<<0.,1.).finished();
        Matrix y=knots;
        const PchipInterpolator p(knots,y);
        for(double invalid:{std::numeric_limits<double>::quiet_NaN(),std::numeric_limits<double>::infinity(),2.}) {
            const Vector q=(Vector(4)<<.5,.5,invalid,invalid).finished();
            for(bool derivative:{false,true}) {
                bool caught=false;
                try {if(derivative)(void)p.derivative(q);else (void)p.evaluate(q);}
                catch(const std::invalid_argument&) {caught=!std::isfinite(invalid);}
                catch(const std::out_of_range&) {caught=std::isfinite(invalid);}
                check(caught,"Repeat cache cannot hide a first invalid coordinate");
            }
        }
    }
}

void test_shape_and_c1() {
    // Deterministic varied data: strictly increasing, decreasing, flat,
    // sign-changing and abrupt slope-ratio changes on irregular intervals.
    constexpr Eigen::Index n = 21;
    Vector knots(n);
    Matrix values(n, 4);
    knots(0) = -2.;
    values.row(0) << .1, 5., 0., .2;
    std::uint32_t random_state = 0x12345678U;
    const auto uniform = [&] {
        random_state = random_state * 1664525U + 1013904223U;
        return static_cast<double>(random_state) / 4294967296.;
    };
    for (Eigen::Index i = 1; i < n; ++i) {
        knots(i) = knots(i - 1) + std::pow(10., 3. * uniform() - 1.5);
        values(i, 0) = values(i - 1, 0) + std::pow(10., 4. * uniform() - 2.);
        values(i, 1) = values(i - 1, 1) - std::pow(10., 3. * uniform() - 1.5);
        values(i, 2) = i % 4 == 0 ? values(i - 1, 2) : 2. * uniform() - 1.;
        values(i, 3) = i % 2 == 0 ? values(i - 1, 3) : values(i - 1, 3) + .1;
    }
    const PchipInterpolator p(knots, values);
    check(p.evaluate(knots) == values, "PCHIP exact irregular knots");
    for (Eigen::Index i = 0; i + 1 < n; ++i) {
        Vector previous = p.evaluate(knots(i));
        for (int step = 1; step <= 64; ++step) {
            const double t = step == 64 ? knots(i + 1) :
                knots(i) + (static_cast<double>(step) / 64.) * (knots(i + 1) - knots(i));
            const Vector y = p.evaluate(t), dy = p.derivative(t);
            for (Eigen::Index j = 0; j < values.cols(); ++j) {
                const double a = values(i, j), b = values(i + 1, j);
                check(y(j) >= std::min(a, b) && y(j) <= std::max(a, b),
                      "PCHIP must not overshoot interval endpoints");
                if (b > a)
                    check(y(j) >= previous(j) && dy(j) >= 0., "PCHIP increasing segment");
                else if (b < a)
                    check(y(j) <= previous(j) && dy(j) <= 0., "PCHIP decreasing segment");
                else
                    check(y(j) == a && dy(j) == 0., "PCHIP flat segment");
            }
            previous = y;
        }
        if (i > 0) {
            const double epsilon = 1e-8 * std::min(knots(i) - knots(i - 1), knots(i + 1) - knots(i));
            const Vector slope = p.derivative(knots(i));
            const Vector left = p.derivative(knots(i) - epsilon);
            const Vector right = p.derivative(knots(i) + epsilon);
            const double scale = std::max({1., slope.stableNorm(),
                (values.row(i) - values.row(i - 1)).stableNorm() / (knots(i) - knots(i - 1)),
                (values.row(i + 1) - values.row(i)).stableNorm() / (knots(i + 1) - knots(i))});
            check((left - slope).stableNorm() < 3e-7 * scale &&
                      (right - slope).stableNorm() < 3e-7 * scale,
                  "PCHIP has matching continuous derivatives at interior knots");
        }
    }
    const Vector x = (Vector(3) << 0., 1., 2.).finished();
    const PchipInterpolator cap(x, (Vector(3) << 0., 1., -100.).finished());
    check(cap.derivative(0.)(0) == 3., "PCHIP one-sided slope is clipped at three secants");
    const PchipInterpolator zero(x, (Vector(3) << 0., 1., 100.).finished());
    check(zero.derivative(0.)(0) == 0., "PCHIP one-sided sign reversal is clipped to zero");
}

void test_binary_range() {
    const double limit = std::numeric_limits<double>::max();
    const double tiny = std::numeric_limits<double>::denorm_min();
    // Both coordinate and ordinate differences exceed ordinary binary64.
    const Vector symmetric = (Vector(2) << -limit, limit).finished();
    const PchipInterpolator identity(symmetric, symmetric);
    check(identity.evaluate(0.)(0) == 0. && identity.derivative(0.)(0) == 1.,
          "PCHIP across overflowing coordinate and ordinate differences");
    for (double x : {-limit / 2., limit / 2.})
        near(identity.evaluate(x)(0) / limit, x / limit, 2e-16, "PCHIP wide affine values");

    // Both normalized distances round to one half, but a small query
    // around a far midpoint still carries a representable affine value.
    near(identity.evaluate(1.)(0), 1., 2e-15, "PCHIP preserves a small departure from a huge midpoint");
    near(identity.evaluate(-1.)(0), -1., 2e-15, "PCHIP negative midpoint departure");
    check(identity.evaluate(tiny)(0) == tiny && identity.evaluate(-tiny)(0) == -tiny,
          "PCHIP preserves subnormal signed midpoint departures");

    // Symmetric nonaffine cubic with central secant 1/4 and adjacent
    // secants 3/4. The interior slopes are 27/68; the center derivative
    // is 3/17. Symmetric weights and a centered polynomial preserve that
    // finite local response even though all four samples are enormous.
    const PchipInterpolator symmetric_cubic(
        (Vector(4) << -limit, -limit / 2., limit / 2., limit).finished(),
        (Vector(4) << -limit / 2., -limit / 8., limit / 8., limit / 2.).finished());
    near(symmetric_cubic.derivative(0.)(0), 3. / 17., 2e-15, "PCHIP centered cubic derivative");
    check(symmetric_cubic.evaluate(0.)(0) == 0., "PCHIP reflected huge cubic remains exactly centered");
    near(symmetric_cubic.evaluate(1.)(0), 3. / 17., 2e-15, "PCHIP centered cubic local response");
    near(symmetric_cubic.evaluate(-1.)(0), -3. / 17., 2e-15, "PCHIP centered cubic reflected response");

    // The exact midpoint of an odd-width interval at a very large positive
    // origin is not itself representable. Neither the derivative nor the
    // value is allowed to depend on this fixed coordinate translation.
    const double origin = 0x1p52;
    const Vector local_grid = (Vector(3) << 0., 3., 5.).finished();
    const Vector local_samples = (Vector(3) << -2., 1., 3.).finished();
    const PchipInterpolator local(local_grid, local_samples);
    const PchipInterpolator translated((local_grid.array() + origin).matrix(), local_samples);
    for (double t : {1., 2., 4.}) {
        near(translated.evaluate(origin + t)(0), local.evaluate(t)(0), 2e-15,
             "PCHIP is invariant to a large fixed coordinate translation");
        near(translated.derivative(origin + t)(0), local.derivative(t)(0), 2e-15,
             "PCHIP midpoint correction preserves translated derivatives");
    }

    // Coordinate ratio underflows as a double, but the affine value is
    // exactly one subnormal quantum. Do not lose that quantum prematurely.
    const Vector range = (Vector(2) << 0., limit).finished();
    const PchipInterpolator near_endpoint(range, range);
    check(near_endpoint.evaluate(tiny)(0) == tiny && near_endpoint.derivative(tiny)(0) == 1.,
          "PCHIP preserves a tiny coordinate contribution on a huge interval");

    const PchipInterpolator steep((Vector(2) << 0., 2. * tiny).finished(),
                                  (Vector(2) << 0., 1.).finished());
    check(steep.evaluate(tiny)(0) == .5, "PCHIP value with an unrepresentably steep physical derivative");
    bool overflow = false;
    try { (void)steep.derivative(tiny); } catch (const std::overflow_error&) { overflow = true; }
    check(overflow, "PCHIP explicitly reports derivative overflow");

    // The left secant has exponent above 2000, but the harmonic interior
    // slope is finite and approaches 3 from the adjacent moderate interval.
    const PchipInterpolator unequal((Vector(3) << 0., 2. * tiny, 1.).finished(),
                                    (Vector(3) << -limit, 0., 1.).finished());
    near(unequal.derivative(2. * tiny)(0), 3., 2e-15, "PCHIP scaled harmonic knot slope");
    near(unequal.derivative(3. * tiny)(0), 3., 3e-15, "PCHIP derivative just beyond a disparate knot");
    check(unequal.evaluate(3. * tiny)(0) == 3. * tiny,
          "PCHIP value just beyond a disparate knot");
    check(unequal.evaluate(tiny)(0) >= -limit && unequal.evaluate(tiny)(0) <= 0.,
          "PCHIP extreme interval remains bounded");

    const PchipInterpolator shallow(range, (Vector(2) << 0., tiny).finished());
    check(shallow.evaluate(limit)(0) == tiny && shallow.derivative(0.)(0) == 0.,
          "PCHIP retains samples when the physical derivative underflows at conversion");
}

void test_affine_cancellation_away_from_midpoint() {
    // All the inputs and expected results here are exact binary64 values.
    // The true polynomial is y=q-7, and its root is not near s=1/2.
    const Vector local_knots = (Vector(2) << 0., 25.).finished();
    const Vector local_values = (Vector(2) << -7., 18.).finished();
    const PchipInterpolator local(local_knots, local_values);
    check(local.evaluate(7.)(0) == 0., "Affine PCHIP preserves a non-midpoint exact zero");
    for(double q : {std::nextafter(7., 0.), std::nextafter(7., 25.)})
        near(local.evaluate(q)(0), q-7., std::abs(q-7.)*1e-14,
             "Affine PCHIP preserves the sign and amplitude next to the root");
    const double origin = 0x1p52;
    const PchipInterpolator translated((local_knots.array()+origin).matrix(), local_values);
    check(translated.evaluate(origin+7.)(0) == 0.,
          "Affine PCHIP zero survives a large coordinate translation");

    // Asymmetry puts the zero crossing at s=7/25, outside the previous
    // midpoint-specific formula. The identity y=q is an independent oracle
    // even when the four products of the numerator cannot fit into binary64.
    for(double h : {0x1p900, 0x1p1000, std::numeric_limits<double>::denorm_min()}) {
        const Vector knots = (Vector(2) << -7.*h, 18.*h).finished();
        Matrix data(2, 2);
        data.col(0)=knots;
        data.col(1)=-knots;
        const PchipInterpolator affine(knots, data);
        const double tiny=std::numeric_limits<double>::denorm_min();
        const Vector queries=(Vector(3)<<-tiny,0.,tiny).finished();
        const Matrix batch=affine.evaluate(queries);
        for(Eigen::Index i=0;i<queries.size();++i) {
            check(batch(i,0)==queries(i) && batch(i,1)==-queries(i),
                  "Affine PCHIP recovers signed subnormal values far from a wide midpoint");
            check(affine.evaluate(queries(i))==batch.row(i).transpose(),
                  "Affine PCHIP scalar and batch values agree");
        }
        check(affine.derivative(0.)(0)==1. && affine.derivative(0.)(1)==-1.,
              "Affine PCHIP cancellation correction isolates values from slopes");
        if(h>=1.) {
            for(double q : {-1., 1.}) {
                const Vector value=affine.evaluate(q);
                check(value(0)==q && value(1)==-q,
                      "Affine PCHIP retains small signed values far from a wide midpoint");
            }
        }
        check(affine.evaluate(knots)==data, "Affine PCHIP reproduces endpoints");
    }

    // Evaluating on opposite sides of the ordinary arithmetic dispatch
    // must not introduce a step at adjacent binary64 coordinates.
    const double pivot = 0x1p-256;
    const PchipInterpolator branch_boundary((Vector(2)<<0.,2.*pivot).finished(),
                                             (Vector(2)<<-1.,1.).finished());
    for(double q : {std::nextafter(pivot,0.), pivot, std::nextafter(pivot,2.*pivot)})
        check(branch_boundary.evaluate(q)(0)==std::scalbn(q,256)-1.,
              "Ordinary and wide affine numerator rules agree across dispatch");
    // Previously a near-zero-only exact arithmetic guard introduced a
    // descending pair at this nonuniform root neighbourhood.
    const PchipInterpolator adjacent(
        (Vector(2)<<0.,0x1.897e0aa0ef9b4p+7).finished(),
        (Vector(2)<<-0x1.58cdde915e9fcp+6,0x1.bd3b9ff6d2f55p+7).finished());
    constexpr double q=0x1.b7585c0605418p+5;
    check(adjacent.evaluate(q)(0)<=adjacent.evaluate(std::nextafter(q,100.))(0),
          "Affine PCHIP is nondecreasing at adjacent binary64 coordinates");

    // Same exact affine polynomial on a multi-knot grid; existing cubic and
    // monotonicity/C1 fixtures above remain unchanged.
    const PchipInterpolator multi((Vector(3)<<0.,25.,50.).finished(),
                                   (Vector(3)<<-7.,18.,43.).finished());
    check(multi.evaluate(7.)(0)==0., "Affine PCHIP correction also applies within a multi-knot grid");
    double prior=local.evaluate(0.)(0);
    for(int k=1;k<=10000;++k) {
        const double q=25.*k/10000.;
        const double value=local.evaluate(q)(0);
        check(prior<=value && value>=-7. && value<=18.,
              "Affine PCHIP remains monotone and bounded across cancellation");
        prior=value;
    }
}

void test_directed_saturated_differences() {
    struct RestoreEnv {
        std::fenv_t saved{};
        RestoreEnv() { check(std::fegetenv(&saved) == 0, "Read floating-point environment"); }
        ~RestoreEnv() { std::fesetenv(&saved); }
    } restore;
    const double limit = std::numeric_limits<double>::max();
    for (const int mode : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
        if (std::fesetround(mode) != 0)
            continue;  // optional rounding mode is unavailable on this target
        for (const double t : {limit, 0x1.ep+1023, 0x1.8p+1023, 0x1.4p+1023}) {
            Vector wide(2), narrow(2);
            wide << -t, t;
            narrow << 0., t;
            Matrix y(2, 2);
            y << 0., t, t, 0.;
            const PchipInterpolator wide_grid(wide, y);
            const auto wide_d = wide_grid.derivative(wide);
            check((wide_d.col(0).array() == .5).all() && (wide_d.col(1).array() == -.5).all(),
                  "Out-of-range interval widths keep their exponent under directed rounding");
            y << -t, t, t, -t;
            const PchipInterpolator wide_values(narrow, y);
            const auto value_d = wide_values.derivative(narrow);
            check((value_d.col(0).array() == 2.).all() && (value_d.col(1).array() == -2.).all(),
                  "Out-of-range signed sample differences keep their exponent");
        }
        Vector controls(2); controls << 0.,limit;
        Matrix y(2,2); y << 0.,limit,limit,0.;
        const PchipInterpolator finite_edge(controls,y);
        const auto d = finite_edge.derivative(0.);
        check(d(0)==1. && d(1)==-1.,"A genuinely finite maximum span stays valid");
    }
}

void test_two_knot_directed_derivative_range() {
    struct RestoreEnv {
        std::fenv_t saved{};
        RestoreEnv() { check(std::fegetenv(&saved) == 0, "Read floating-point environment"); }
        ~RestoreEnv() { std::fesetenv(&saved); }
    } restore;
    const double M=std::numeric_limits<double>::max(), tiny=std::numeric_limits<double>::denorm_min();
    const auto rejects=[](const PchipInterpolator& p,double q) {
        try {(void)p.derivative(q);} catch(const std::overflow_error&) {return true;}
        return false;
    };
    const auto rejects_batch=[](const PchipInterpolator& p,const Vector& q) {
        try {(void)p.derivative(q);} catch(const std::overflow_error&) {return true;}
        return false;
    };
    for (const int mode : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
        if (std::fesetround(mode) != 0) continue;
        for (const double sign : {-1.,1.}) {
            Vector x(2), y(2), q(4); x<<0.,1.; q<<0.,.5,1.,.5;
            y<<-sign*M,sign*M;
            const PchipInterpolator overflow(x,y);
            for(const double point : {0.,.5,1.})
                check(rejects(overflow,point),"Unrepresentable affine derivative must throw");
            check(rejects_batch(overflow,q),"Overflowing affine batch must throw");
            check(overflow.evaluate(0.)(0)==y(0)&&overflow.evaluate(1.)(0)==y(1),
                  "Overflowing derivative leaves knot samples available");

            // Exact physical derivative is +/-DBL_MAX, independent of mode,
            // including intervals with opposite-signed coordinates or values.
            for (const bool symmetric : {false,true}) {
                if (symmetric) {x<<-.5,.5; y<<-sign*M/2.,sign*M/2.; q<<-.5,0.,.5,0.;}
                else {x<<0.,1.; y<<0.,sign*M; q<<0.,.5,1.,.5;}
                const PchipInterpolator finite(x,y);
                for(Eigen::Index i=0;i<q.size();++i)
                    check(finite.derivative(q(i))(0)==sign*M,"Genuine finite maximum remains exact");
                check((finite.derivative(q).array()==sign*M).all(),"Finite maximum batch remains exact");
            }
            // At this boundary the exact residual may be much smaller than
            // one ulp of DBL_MAX. Check both numerator and denominator tails.
            // Nearest rounding intentionally retains previous numerical policy.
            for (const bool above : {false,true}) {
                for (const bool ordinate : {false,true}) {
                    x<<0.,1.;y<<0.,sign*M;
                    if (ordinate) y(0)=above ? -sign*tiny : sign*tiny;
                    else x(0)=above ? tiny : -tiny;
                    q<<x(0),.5,1.,.5;
                    const PchipInterpolator boundary(x,y);
                    if (above && mode!=FE_TONEAREST) {
                        for(Eigen::Index i=0;i<q.size();++i)
                            check(rejects(boundary,q(i)),"Tiny exact tail above maximum must not saturate");
                        check(rejects_batch(boundary,q),"Exact boundary overflow batch throws");
                    } else {
                        // A valid but very close derivative can round to M or
                        // its predecessor; it must not falsely overflow.
                        const auto d=boundary.derivative(q);
                        for(Eigen::Index i=0;i<q.size();++i)
                            check(std::isfinite(d(i,0))&&d(i,0)*sign/M>=1.-8.*std::numeric_limits<double>::epsilon()&&
                                  boundary.derivative(q(i))(0)==d(i,0),"Near-boundary finite affine derivative");
                    }
                }
            }
        }
    }
}

void test_invalid_inputs() {
    const Vector x = (Vector(2) << 0., 1.).finished();
    const Vector y = (Vector(2) << 1., 2.).finished();
    const auto rejects = [](const Vector& knots, const Matrix& data) {
        try { const PchipInterpolator p(knots, data); (void)p; }
        catch (const std::invalid_argument&) { return true; }
        return false;
    };
    check(rejects(Vector::Zero(1), Matrix::Zero(1, 1)), "PCHIP too few knots");
    check(rejects(x, Matrix::Zero(2, 0)), "PCHIP zero channels");
    check(rejects(x, Matrix::Zero(3, 1)), "PCHIP row mismatch");
    check(rejects(Vector::Ones(2), y), "PCHIP duplicate knots");
    check(rejects((Vector(2) << 1., 0.).finished(), y), "PCHIP unsorted knots");
    check(rejects((Vector(2) << 0., std::numeric_limits<double>::infinity()).finished(), y),
          "PCHIP nonfinite knots");
    check(rejects(x, (Vector(2) << 0., std::numeric_limits<double>::quiet_NaN()).finished()),
          "PCHIP nonfinite samples");
    const PchipInterpolator p(x, y);
    for (double query : {-1., 2.}) {
        bool out = false;
        try { (void)p.evaluate(query); } catch (const std::out_of_range&) { out = true; }
        check(out, "PCHIP does not extrapolate");
    }
    bool invalid = false;
    try { (void)p.derivative(std::numeric_limits<double>::quiet_NaN()); }
    catch (const std::invalid_argument&) { invalid = true; }
    check(invalid, "PCHIP nonfinite query");
}
} // namespace

int main() {
    test_equal_width_endpoint_cancellation();
    test_nonuniform_endpoint_cancellation();
    test_nonuniform_exact_reference();
    test_batch_hint_and_repeated_coordinates();
    test_shape_and_c1();
    test_binary_range();
    test_directed_saturated_differences();
    test_two_knot_directed_derivative_range();
    test_affine_cancellation_away_from_midpoint();
    test_invalid_inputs();
}
