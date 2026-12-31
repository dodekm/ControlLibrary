#include <control_library/scalar_root.hpp>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <utility>
#include <vector>

namespace cl = control_library;
using Status = cl::NumericalStatus;

const char* status_name(Status s) {
    switch (s) {
        case Status::success: return "success";
        case Status::max_iterations: return "max_iterations";
        case Status::infeasible: return "infeasible";
        case Status::numerical_failure: return "numerical_failure";
        case Status::tolerance_not_met: return "tolerance_not_met";
    }
    return "unknown";
}

template<class F>
cl::ScalarRootResult run(const char* label, F f, double lo, double hi,
                         const cl::ScalarRootOptions& opts, bool& ok) {
    std::vector<std::pair<double,double>> trace;
    auto r = cl::solve_scalar_root_bracketed([&](double x) {
        const auto y = f(x);
        trace.emplace_back(x,y);
        return y;
    }, lo, hi, opts);
    ok = ok && trace.size() == r.evaluations;
    for (std::size_t i = 0; i < trace.size(); ++i) {
        const auto [x,y] = trace[i];
        ok = ok && std::isfinite(x) && lo <= x && x <= hi;
        std::cout << label << ',' << i+1 << ',' << x << ',' << y << '\n';
    }
    std::cerr << label << ',' << status_name(r.status) << ','
              << r.estimate << ',' << r.residual << ','
              << r.bracket_lower << ',' << r.bracket_upper << ','
              << r.bracketed << ',' << r.evaluations << ','
              << r.iterations << '\n';
    return r;
}

int main() {
    std::cout.imbue(std::locale::classic());
    std::cerr.imbue(std::locale::classic());
    constexpr int digits = std::numeric_limits<double>::max_digits10;
    std::cout << std::setprecision(digits) << "case,call,x,residual\n";
    std::cerr << std::setprecision(digits)
              << "case,status,estimate,residual,lower,upper,bracketed,evaluations,iterations\n";
    cl::ScalarRootOptions options;
    options.absolute_tolerance = 1e-12;
    options.relative_tolerance = 0.0;
    bool ok = true;
    auto a = run("affine", [](double x){return x-1.25;},
                 -2., 4., options, ok);
    ok = ok && a.complete() && a.bracketed && a.estimate==1.25 &&
         a.residual==0. && a.bracket_lower==1.25 && a.bracket_upper==1.25 &&
         a.evaluations==3 && a.iterations==1;
    auto c = run("cosine", [](double x){return std::cos(x)-x;},
                 0., 1., options, ok);
    ok = ok && c.complete() && c.bracketed &&
         std::abs(c.estimate - 0.7390851332151607) < 2e-12;
    auto n = run("same_sign", [](double x){return x*x-1.;},
                 -2., 2., options, ok);
    ok = ok && n.status==Status::infeasible && !n.bracketed &&
         n.evaluations==2 && n.iterations==0;
    options.absolute_tolerance = std::ldexp(1.,-54);
    const auto b = std::nextafter(1.,2.);
    auto j = run("adjacent", [](double x){return (x-1.)-std::ldexp(1.,-53);},
                 1., b, options, ok);
    ok = ok && j.status==Status::tolerance_not_met && j.bracketed &&
         j.bracket_lower==1. && j.bracket_upper==b && j.evaluations==2 &&
         j.iterations==0;
    return ok ? 0 : 1;
}
