#include <control_library/quadrature.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {
// Positive nodes and weights of the classical embedded 7/15 rule. The
// seven nonzero Kronrod nodes are evaluated in pairs; odd indices are
// the shared Gauss abscissae. See QUADPACK (Piessens et al., 1983).
constexpr std::array<double, 7> nodes{
    0.991455371120812639206854697526329, 0.949107912342758524526189684047851,
    0.864864423359769072789712788640926, 0.741531185599394439863864773280788,
    0.586087235467691130294144838258730, 0.405845151377397166906606412076961,
    0.207784955007898467600689403773245};
constexpr std::array<double, 8> kronrod_weights{
    0.022935322010529224963732008058970, 0.063092092629978553290700663189204,
    0.104790010322250183839876322541518, 0.140653259715525918745189590510238,
    0.169004726639267902826583426598550, 0.190350578064785409913256402421014,
    0.204432940075298892414161999234649, 0.209482141084727828012999174891714};
constexpr std::array<double, 7> gauss_weights{
    0., 0.129484966168869693270611432679082, 0., 0.279705391489276667901467771423780,
    0., 0.381830050505118944950369775488975, 0.};
constexpr Eigen::Index panel_evaluations = 15;
constexpr auto no_node = std::numeric_limits<std::size_t>::max();
constexpr double roundoff_factor = 50. * std::numeric_limits<double>::epsilon();

// A binary-scaled quantity permits a finite integral of a huge sample on
// a tiny interval (or vice versa), and preserves subinterval contributions
// even if intermediate integral/error magnitudes exceed binary64 range.
struct Scaled {
    double mantissa{};
    int exponent{};
};
Scaled normalized(double mantissa, int exponent) {
    if (mantissa == 0.)
        return {mantissa, 0};
    int shift;
    const double fraction = std::frexp(mantissa, &shift);
    return {fraction, exponent + shift};
}
Scaled scaled(double x) { return normalized(x, 0); }
// All seven represented half-weight differences, and all eight half
// Kronrod weights, are exact binary64 values (subtraction/scaling exact).
// Normalize these fixed operands by exact powers of two at compile time;
// avoid repeatedly calling frexp for the same finite bit pattern while
// leaving every sample normalization and signed reduction untouched.
constexpr Scaled fixed_weight(double x) {
    if(x==0.)return {};
    int exponent=0;
    while(x>-.5&&x<.5){x*=2.;--exponent;}
    while(x<=-1.||x>=1.){x*=.5;++exponent;}
    return {x,exponent};
}
constexpr auto scaled_kronrod_weights=[]() constexpr {
    std::array<Scaled,8> result{};
    for(std::size_t k=0;k<result.size();++k)result[k]=fixed_weight(.5*kronrod_weights[k]);
    return result;
}();
constexpr auto scaled_difference_weights=[]() constexpr {
    std::array<Scaled,7> result{};
    for(std::size_t k=0;k<result.size();++k)
        result[k]=fixed_weight(.5*(kronrod_weights[k]-gauss_weights[k]));
    return result;
}();
Scaled negate(Scaled x) { return {-x.mantissa, x.exponent}; }
Scaled abs_scaled(Scaled x) { return {std::abs(x.mantissa), x.exponent}; }
Scaled add(Scaled a, Scaled b) {
    if (a.mantissa == 0.) return b;
    if (b.mantissa == 0.) return a;
    if (a.exponent < b.exponent) std::swap(a, b);
    return normalized(a.mantissa + std::scalbn(b.mantissa, b.exponent - a.exponent), a.exponent);
}
Scaled multiply(Scaled a, Scaled b) {
    return normalized(a.mantissa * b.mantissa, a.exponent + b.exponent);
}
Scaled multiply(Scaled a, double b) { return multiply(a, scaled(b)); }
Scaled divide(Scaled a, Scaled b) {
    return normalized(a.mantissa / b.mantissa, a.exponent - b.exponent);
}
bool less_magnitude(Scaled a, Scaled b) {
    if (a.mantissa == 0. || b.mantissa == 0.) return a.mantissa == 0. && b.mantissa != 0.;
    return a.exponent != b.exponent ? a.exponent < b.exponent :
                                      std::abs(a.mantissa) < std::abs(b.mantissa);
}
Scaled max_magnitude(Scaled a, Scaled b) { return less_magnitude(a, b) ? b : a; }
double as_double(Scaled x) { return std::scalbn(x.mantissa, x.exponent); }
Scaled positive_width(double a, double b) {
    const double h = b - a;
    if (std::isfinite(h)) return scaled(h);
    return add(scaled(b), negate(scaled(a)));
}

// A short expansion retains the rounding residual during cancellation.
// This also gives deterministic, pairwise aggregation of partition integrals.
struct Expansion {
    Scaled high;
    Scaled low;
};
Expansion two_sum(Scaled a, Scaled b) {
    if (a.mantissa == 0.) return {b, {}};
    if (b.mantissa == 0.) return {a, {}};
    if (a.exponent < b.exponent) std::swap(a, b);
    if (a.exponent - b.exponent > 54) return {a, b};
    const double shifted = std::scalbn(b.mantissa, b.exponent - a.exponent);
    const double sum = a.mantissa + shifted;
    const double virtual_b = sum - a.mantissa;
    const double error = (a.mantissa - (sum - virtual_b)) + (shifted - virtual_b);
    return {normalized(sum, a.exponent), normalized(error, a.exponent)};
}
void accumulate(Expansion& total, Scaled term) {
    const Expansion s = two_sum(total.high, term);
    const Expansion low = two_sum(total.low, s.low);
    const Expansion merged = two_sum(s.high, low.high);
    total = two_sum(merged.high, add(merged.low, low.low));
}
void accumulate(Expansion& total, const Expansion& term) {
    accumulate(total, term.high);
    accumulate(total, term.low);
}
Expansion weighted(Expansion value, Scaled weight) {
    return two_sum(multiply(value.high, weight), multiply(value.low, weight));
}
Scaled collapse(const Expansion& value) { return add(value.high, value.low); }
Scaled abs_difference(Scaled a, Scaled b) { return abs_scaled(add(a, negate(b))); }

bool has_interior(double a, double b) { return std::nextafter(a, b) < b; }
double midpoint(double a, double b) {
    // Avoid overflowing b-a across the origin, while retaining small
    // same-sign differences without halving both large coordinates.
    double middle = a < 0. && b > 0. ? .5 * a + .5 * b : a + .5 * (b - a);
    if (middle <= a) middle = std::nextafter(a, b);
    if (middle >= b) middle = std::nextafter(b, a);
    return middle;
}
double interior_coordinate(double a, double b, double value) {
    if (value <= a) value = std::nextafter(a, b);
    if (value >= b) value = std::nextafter(b, a);
    return value;
}
double sample_coordinate(double a, double b, double fraction) {
    double value;
    if (a < 0. && b > 0.) {
        value = (1. - fraction) * a + fraction * b;
    } else if (fraction <= .5) {
        value = a + fraction * (b - a);
    } else {
        value = b - (1. - fraction) * (b - a);
    }
    return interior_coordinate(a, b, value);
}
bool splittable(double a, double b) {
    const double m = midpoint(a, b);
    return a < m && m < b && has_interior(a, m) && has_interior(m, b);
}
struct UnrepresentablePanel : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Node {
    explicit Node(Eigen::Index dimension, double first, double last)
        : a(first), b(last), value(static_cast<std::size_t>(dimension)),
          error(static_cast<std::size_t>(dimension)), floor(static_cast<std::size_t>(dimension)) {}
    double a, b;
    std::vector<Expansion> value;
    std::vector<Scaled> error, floor;
    std::size_t parent{no_node}, left{no_node}, right{no_node};
};

class PanelEvaluator {
    const QuadratureIntegrand& f;
    QuadratureResult& result;
    Matrix samples;
    const Eigen::Index dimension;

    void sample(Eigen::Index row, double x) {
        ++result.evaluations;
        const Vector value = f(x);
        if (value.size() != dimension || !value.allFinite())
            throw std::runtime_error("Quadrature callback returned wrong-sized or nonfinite values");
        samples.row(row) = value.transpose();
    }

  public:
    PanelEvaluator(const QuadratureIntegrand& integrand, QuadratureResult& output,
                   Eigen::Index size)
        : f(integrand), result(output), samples(panel_evaluations, size), dimension(size) {}

    Node evaluate(double a, double b) {
        if (!has_interior(a, b))
            throw UnrepresentablePanel("No representable interior quadrature coordinate");
        const double middle = midpoint(a, b);
        const double half_width = a < 0. && b > 0. ? .5 * b - .5 * a : .5 * (b - a);
        sample(0, middle);
        for (std::size_t k = 0; k < nodes.size(); ++k) {
            double left, right;
            if (half_width >= std::numeric_limits<double>::min()) {
                // Share the rounded offset, instead of independently
                // constructing two nearly complementary fractions. This
                // preserves odd cancellation on symmetric wide intervals.
                const double offset = half_width * nodes[k];
                left = interior_coordinate(a, b, middle - offset);
                right = interior_coordinate(a, b, middle + offset);
            } else {
                left = sample_coordinate(a, b, .5 * (1. - nodes[k]));
                right = sample_coordinate(a, b, .5 * (1. + nodes[k]));
            }
            sample(static_cast<Eigen::Index>(2 * k + 1), left);
            sample(static_cast<Eigen::Index>(2 * k + 2), right);
        }
        Node node(dimension, a, b);
        const Scaled h = positive_width(a, b);
        for (Eigen::Index j = 0; j < dimension; ++j) {
            const std::size_t channel = static_cast<std::size_t>(j);
            const double center_sample = samples(0, j);
            const Scaled center = scaled(center_sample);
            // Constant integrands are integrated without normalizing or
            // rounding the mathematical weight sum of one.
            if ((samples.col(j).array() == center_sample).all()) {
                node.value[channel] = {multiply(center, h), {}};
                const Scaled absolute = multiply(abs_scaled(center), h);
                node.error[channel] = node.floor[channel] = multiply(absolute, roundoff_factor);
                continue;
            }
            Expansion mean{}, difference_mean{}, absolute_mean{};
            accumulate(mean, multiply(center, scaled_kronrod_weights[7]));
            accumulate(absolute_mean, multiply(abs_scaled(center), scaled_kronrod_weights[7]));
            for (std::size_t k = 0; k < nodes.size(); ++k) {
                const Scaled left = scaled(samples(static_cast<Eigen::Index>(2 * k + 1), j));
                const Scaled right = scaled(samples(static_cast<Eigen::Index>(2 * k + 2), j));
                Expansion pair = two_sum(left, right);
                const Scaled weight = scaled_kronrod_weights[k];
                accumulate(mean, weighted(pair, weight));
                accumulate(absolute_mean, weighted(two_sum(abs_scaled(left), abs_scaled(right)), weight));
                // Embedded differences are anchored at the common midpoint,
                // so a constant contribution cancels before rounding weights.
                accumulate(pair, multiply(center, -2.));
                accumulate(difference_mean, weighted(pair,
                    scaled_difference_weights[k]));
            }
            node.value[channel] = weighted(mean, h);
            const Scaled central_mean = collapse(mean);
            Expansion deviation{};
            accumulate(deviation, multiply(abs_difference(center, central_mean), scaled_kronrod_weights[7]));
            for (std::size_t k = 0; k < nodes.size(); ++k) {
                const Scaled left = scaled(samples(static_cast<Eigen::Index>(2 * k + 1), j));
                const Scaled right = scaled(samples(static_cast<Eigen::Index>(2 * k + 2), j));
                accumulate(deviation, weighted(two_sum(abs_difference(left, central_mean),
                                                       abs_difference(right, central_mean)),
                                                scaled_kronrod_weights[k]));
            }
            const Scaled raw = abs_scaled(collapse(difference_mean));
            const Scaled asc = collapse(deviation);
            Scaled estimate = raw;
            if (asc.mantissa != 0. && raw.mantissa != 0.) {
                const Scaled ratio = divide(multiply(raw, 200.), asc);
                if (!less_magnitude(ratio, scaled(1.)))
                    estimate = asc;
                else
                    estimate = multiply(asc, std::pow(as_double(ratio), 1.5));
            }
            const Scaled floor_mean = multiply(collapse(absolute_mean), roundoff_factor);
            node.floor[channel] = multiply(floor_mean, h);
            node.error[channel] = multiply(max_magnitude(estimate, floor_mean), h);
        }
        return node;
    }
};

struct HeapEntry {
    Scaled error;
    std::size_t node;
};
struct ErrorOrder {
    bool operator()(const HeapEntry& a, const HeapEntry& b) const {
        if (less_magnitude(a.error, b.error)) return true;
        if (less_magnitude(b.error, a.error)) return false;
        return a.node > b.node;
    }
};
using ErrorHeap = std::priority_queue<HeapEntry, std::vector<HeapEntry>, ErrorOrder>;

using ExactSum = detail::QuadraticCostAccumulator;

// A represented scaled mantissa already includes all local quadrature
// roundoff. Preserve its binary exponent without materializing a panel
// integral that may itself exceed (or lie below) binary64 range.
bool add_scaled_exact(ExactSum& sum, Scaled value) {
    if (value.mantissa == 0.0) return true;
    // Leave headroom for the exact accumulator's three-product exponent
    // envelope, including the integer significands of the finite factors.
    constexpr int safe_limit = 3 * std::numeric_limits<double>::max_exponent;
    if (value.exponent < -safe_limit || value.exponent > safe_limit) return false;
    auto factor = ExactSum::split(value.mantissa);
    factor.exponent += value.exponent;
    sum.add(factor, ExactSum::split(1.0), 1.0, false);
    return true;
}

// Recheck a successful channel against its corrected represented estimate.
// The error quantity is still the original heuristic local-error sum,
// not a rigorous bound.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
bool corrected_target_met(Scaled error, double integral, const QuadratureOptions& o) {
    ExactSum margin;
    if (!add_scaled_exact(margin, error)) return false;
    margin.add(ExactSum::split(-o.absolute_tolerance), ExactSum::split(1.0), 1.0, false);
    margin.add(ExactSum::split(-o.relative_tolerance), ExactSum::split(std::abs(integral)), 1.0, false);
    return margin.finish_scaled().fraction <= 0.0;
}

// The ordinary scaled tolerance uses one rounded product and one rounded
// addition. Near a possible decision alias, the normal represented error
// and estimate can instead use the original exact tolerance products.
// Compare mantissas in a common exponent without materializing physical
// values on the far-from-threshold path. Subnormal/out-of-range scaling
// retains its existing treatment; cancellation replay below remains separate.
bool nearby_tolerance(Scaled error, Scaled limit) {
    if (error.mantissa == 0. || limit.mantissa == 0.) return false;
    const int difference = error.exponent - limit.exponent;
    if (difference < -1 || difference > 1) return false;
    const double a = difference < 0 ? .5 * error.mantissa : error.mantissa;
    const double b = difference > 0 ? .5 * limit.mantissa : limit.mantissa;
    return std::abs(a-b) <= 4. * std::numeric_limits<double>::epsilon();
}

bool normal_or_zero(Scaled value) {
    return value.mantissa == 0. || (value.exponent >= std::numeric_limits<double>::min_exponent &&
                                    value.exponent <= std::numeric_limits<double>::max_exponent);
}

class Partition {
    std::vector<Node> nodes_;
    std::vector<ErrorHeap> heaps_;
    const Eigen::Index dimension_;

    void aggregate(std::size_t id) {
        auto& parent = nodes_[id];
        const auto& left = nodes_[parent.left];
        const auto& right = nodes_[parent.right];
        for (std::size_t j = 0; j < heaps_.size(); ++j) {
            parent.value[j] = left.value[j];
            accumulate(parent.value[j], right.value[j]);
            parent.error[j] = add(left.error[j], right.error[j]);
            parent.floor[j] = add(left.floor[j], right.floor[j]);
        }
    }
    void enqueue(std::size_t id) {
        const auto& node = nodes_[id];
        if (!splittable(node.a, node.b)) return;
        for (std::size_t j = 0; j < heaps_.size(); ++j)
            if (node.error[j].mantissa != 0.) heaps_[j].push({node.error[j], id});
    }

  public:
    explicit Partition(Eigen::Index dimension)
        : heaps_(static_cast<std::size_t>(dimension)), dimension_(dimension) {}
    std::size_t append_leaf(Node node) {
        const std::size_t id = nodes_.size();
        nodes_.push_back(std::move(node));
        enqueue(id);
        return id;
    }
    std::size_t build(const std::vector<std::size_t>& leaves, std::size_t begin, std::size_t end) {
        if (end - begin == 1) return leaves[begin];
        const std::size_t middle = begin + (end - begin) / 2;
        const std::size_t l = build(leaves, begin, middle);
        const std::size_t r = build(leaves, middle, end);
        const std::size_t id = nodes_.size();
        const double a = nodes_[l].a, b = nodes_[r].b;
        nodes_.emplace_back(dimension_, a, b);
        nodes_[id].left = l;
        nodes_[id].right = r;
        nodes_[l].parent = nodes_[r].parent = id;
        aggregate(id);
        return id;
    }
    const Node& operator[](std::size_t id) const { return nodes_[id]; }
    // A two-component parent expansion can lose a third, much smaller
    // band before two larger bands cancel at a higher level. In exceptional
    // cancellation replay the represented active leaves of this exact root,
    // without re-evaluating the integrand or retaining wider sums per node.
#if defined(__GNUC__) || defined(__clang__)
    [[gnu::cold, gnu::noinline]]
#elif defined(_MSC_VER)
    __declspec(noinline)
#endif
    bool exact_leaf_sum(std::size_t root, std::size_t channel, double& result) const {
        ExactSum sum;
        std::size_t current = root;
        for (;;) {
            const auto& node = nodes_[current];
            if (node.left != no_node) {
                current = node.left;
                continue;
            }
            const auto& leaf = node.value[channel];
            if (!add_scaled_exact(sum, leaf.high) || !add_scaled_exact(sum, leaf.low))
                return false;

            // Follow only links of the committed partition. In particular,
            // a node appended before a failed split cannot enter this sum.
            while (current != root && nodes_[nodes_[current].parent].right == current)
                current = nodes_[current].parent;
            if (current == root) break;
            current = nodes_[nodes_[current].parent].right;
        }
        result = sum.finish();
        return true;
    }
    void split(std::size_t id, Node left, Node right) {
        const std::size_t l = append_leaf(std::move(left));
        const std::size_t r = append_leaf(std::move(right));
        nodes_[l].parent = nodes_[r].parent = id;
        nodes_[id].left = l;
        nodes_[id].right = r;
        for (std::size_t current = id; current != no_node; current = nodes_[current].parent)
            aggregate(current);
    }
    // One max heap per channel lets the global relative scales change
    // without rebuilding a heap or rescanning every interval.
    std::size_t largest_scaled_error(std::size_t root, const QuadratureOptions& o,
                                     bool& satisfied, bool& roundoff_limited) {
        satisfied = true;
        roundoff_limited = false;
        std::size_t worst = no_node;
        Scaled best{};
        const auto& whole = nodes_[root];
        for (std::size_t j = 0; j < heaps_.size(); ++j) {
            const Scaled estimate = abs_scaled(collapse(whole.value[j]));
            const Scaled limit = add(scaled(o.absolute_tolerance), multiply(estimate, o.relative_tolerance));
            bool met = !less_magnitude(limit, whole.error[j]);
            if (nearby_tolerance(whole.error[j], limit) && normal_or_zero(whole.error[j]) &&
                normal_or_zero(limit) && normal_or_zero(estimate))
                met = corrected_target_met(whole.error[j], as_double(estimate), o);
            if (met) continue;
            satisfied = false;
            if (!less_magnitude(whole.floor[j], whole.error[j])) {
                roundoff_limited = true;
                continue;
            }
            auto& heap = heaps_[j];
            while (!heap.empty() && nodes_[heap.top().node].left != no_node) heap.pop();
            if (heap.empty()) continue;
            const Scaled score = divide(heap.top().error, limit);
            if (worst == no_node || less_magnitude(best, score) ||
                (!less_magnitude(score, best) && heap.top().node < worst)) {
                best = score;
                worst = heap.top().node;
            }
        }
        return worst;
    }
};

bool valid_options(const QuadratureOptions& o) {
    return std::isfinite(o.absolute_tolerance) && o.absolute_tolerance > 0. &&
           std::isfinite(o.relative_tolerance) && o.relative_tolerance >= 0. &&
           o.maximum_evaluations > 0 && o.maximum_intervals > 0;
}
} // namespace

QuadratureResult integrate_gauss_kronrod(const QuadratureIntegrand& integrand, double first_bound,
                                          double last_bound, Eigen::Index dimension,
                                          const QuadratureOptions& o) {
    QuadratureResult result;
    if (dimension <= 0 || !integrand || !std::isfinite(first_bound) ||
        !std::isfinite(last_bound) || !valid_options(o)) {
        result.message = "Invalid quadrature inputs, dimensions or tolerances";
        return result;
    }
    result.integral = Vector::Zero(dimension);
    result.estimated_absolute_error = Vector::Constant(dimension, std::numeric_limits<double>::infinity());
    const double a = std::min(first_bound, last_bound), b = std::max(first_bound, last_bound);
    std::vector<double> boundaries;
    boundaries.reserve(o.breakpoints.size() + 2);
    for (double t : o.breakpoints) {
        if (!std::isfinite(t) || !(a < t && t < b)) {
            result.message = "Quadrature breakpoints must be finite and strictly interior";
            return result;
        }
        boundaries.push_back(t);
    }
    if (a == b) {
        result.status = NumericalStatus::success;
        result.has_estimate = true;
        result.estimated_absolute_error.setZero();
        return result;
    }
    std::sort(boundaries.begin(), boundaries.end());
    boundaries.erase(std::unique(boundaries.begin(), boundaries.end()), boundaries.end());
    boundaries.insert(boundaries.begin(), a);
    boundaries.push_back(b);
    const std::size_t initial = boundaries.size() - 1;
    if (initial > static_cast<std::size_t>(o.maximum_intervals) ||
        initial > static_cast<std::size_t>(o.maximum_evaluations / panel_evaluations)) {
        result.status = NumericalStatus::max_iterations;
        result.message = "Quadrature budget cannot cover the initial partition";
        return result;
    }
    Partition partition(dimension);
    std::size_t root = no_node;
    try {
        PanelEvaluator evaluator(integrand, result, dimension);
        std::vector<std::size_t> leaves;
        leaves.reserve(initial);
        for (std::size_t i = 0; i < initial; ++i)
            leaves.push_back(partition.append_leaf(evaluator.evaluate(boundaries[i], boundaries[i + 1])));
        root = partition.build(leaves, 0, leaves.size());
        result.intervals = static_cast<Eigen::Index>(initial);
        for (;;) {
            bool satisfied, roundoff_limited;
            const auto worst = partition.largest_scaled_error(root, o, satisfied, roundoff_limited);
            if (satisfied) {
                result.status = NumericalStatus::success;
                break;
            }
            if (roundoff_limited || worst == no_node) {
                result.status = NumericalStatus::tolerance_not_met;
                result.message = roundoff_limited ? "Quadrature tolerance below estimated roundoff" :
                                                    "No representable quadrature refinement remains";
                break;
            }
            if (result.intervals >= o.maximum_intervals ||
                o.maximum_evaluations - result.evaluations < 2 * panel_evaluations) {
                result.status = NumericalStatus::max_iterations;
                result.message = "Quadrature work budget exhausted";
                break;
            }
            const double left = partition[worst].a, right = partition[worst].b;
            const double middle = midpoint(left, right);
            // Both children must evaluate before changing the partition.
            Node left_child = evaluator.evaluate(left, middle);
            Node right_child = evaluator.evaluate(middle, right);
            partition.split(worst, std::move(left_child), std::move(right_child));
            ++result.intervals;
        }
    } catch (const UnrepresentablePanel& e) {
        result.status = NumericalStatus::tolerance_not_met;
        result.message = e.what();
    } catch (const std::exception& e) {
        result.status = NumericalStatus::numerical_failure;
        result.message = e.what();
    } catch (...) {
        result.status = NumericalStatus::numerical_failure;
        result.message = "Quadrature callback failed";
    }
    if (root != no_node) {
        result.has_estimate = true;
        const auto& whole = partition[root];
        for (Eigen::Index j = 0; j < dimension; ++j) {
            const auto index = static_cast<std::size_t>(j);
            const Scaled estimate = collapse(whole.value[index]);
            result.integral(j) = as_double(first_bound <= last_bound ? estimate : negate(estimate));
            result.estimated_absolute_error(j) = as_double(whole.error[index]);
            if (result.intervals > 1 && whole.floor[index].mantissa != 0.0 &&
                !less_magnitude(whole.floor[index], abs_scaled(estimate))) {
                double recovered;
                if (!partition.exact_leaf_sum(root, index, recovered)) {
                    result.status = NumericalStatus::numerical_failure;
                    result.message = "Quadrature retained leaf exponent outside exact replay range";
                    continue;
                }
                result.integral(j) = first_bound <= last_bound ? recovered : -recovered;
                if (result.status == NumericalStatus::success && std::isfinite(recovered) &&
                    !corrected_target_met(whole.error[index], recovered, o)) {
                    result.status = NumericalStatus::tolerance_not_met;
                    result.message = "Quadrature tolerance not met after resolving partition cancellation";
                }
            }
        }
        if (!result.integral.allFinite() || !result.estimated_absolute_error.allFinite()) {
            result.status = NumericalStatus::numerical_failure;
            result.message = "Quadrature estimate or estimated error outside binary64 range";
        }
    }
    return result;
}

QuadratureResult integrate_gauss_kronrod(const ScalarQuadratureIntegrand& integrand,
                                          double first_bound, double last_bound,
                                          const QuadratureOptions& options) {
    QuadratureIntegrand wrapped;
    if (integrand)
        wrapped = [&integrand](double t) { return Vector::Constant(1, integrand(t)); };
    return integrate_gauss_kronrod(wrapped, first_bound, last_bound, 1, options);
}

} // namespace control_library
