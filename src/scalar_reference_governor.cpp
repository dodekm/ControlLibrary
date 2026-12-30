#include <control_library/scalar_reference_governor.hpp>
#include "quadratic_cost_accumulator.hpp"

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace control_library {
namespace {
using Sum=detail::QuadraticCostAccumulator;
using I=Eigen::Index;
using Key=std::uint64_t;
constexpr Key sign_bit=Key{1}<<63;

Key representation(double x) {
    Key bits{};static_assert(sizeof(bits)==sizeof(x),"binary64 lattice layout");
    std::memcpy(&bits,&x,sizeof(bits));return bits;
}
Key key(double x) {
    const Key bits=representation(x);
    return (bits&sign_bit)?~bits:bits^sign_bit;
}
double number(Key k) {
    const Key bits=(k&sign_bit)?k^sign_bit:~k;
    double x{};std::memcpy(&x,&bits,sizeof(x));return x;
}

bool supported_environment() {
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0) || defined(_M_FP_FAST)
    return false;
#else
    if(!std::numeric_limits<double>::is_iec559||std::numeric_limits<double>::digits!=53||
       sizeof(double)!=8||representation(1.)!=0x3ff0000000000000ULL||
       representation(-0.)!=sign_bit||representation(std::numeric_limits<double>::max())!=0x7fefffffffffffffULL||
       representation(std::numeric_limits<double>::denorm_min())!=1U||
       std::fegetround()!=FE_TONEAREST)return false;
    std::fexcept_t flags{};
    if(std::fegetexceptflag(&flags,FE_ALL_EXCEPT)!=0)return false;
    volatile double m=std::numeric_limits<double>::denorm_min(),one=1.;
    volatile double normal=std::numeric_limits<double>::min(),half=.5;
    volatile double half_plus=0x1.0000000000001p-1,half_ulp=0x1p-53,three_quarter_ulp=0x1.8p-53;
    // Volatile *results* in separate full expressions, before restoring flags.
    volatile double input_probe=m*one;
    volatile double exact_probe=normal*half;
    volatile double inexact_probe=normal*half_plus;
    volatile double tie_probe=one+half_ulp;
    volatile double above_probe=one+three_quarter_ulp;
    const double input=input_probe,exact=exact_probe,inexact=inexact_probe;
    const double tie=tie_probe,above=above_probe;
    const bool pass=representation(input)==1U && representation(exact)==0x0008000000000000ULL &&
                    representation(inexact)==0x0008000000000000ULL &&
                    representation(tie)==0x3ff0000000000000ULL && representation(above)==0x3ff0000000000001ULL;
    const bool restored=std::fesetexceptflag(&flags,FE_ALL_EXCEPT)==0;
    return pass&&restored&&std::fegetround()==FE_TONEAREST;
#endif
}

void add_product(Sum& sum,double a,double b,double weight=1.) {
    if(a!=0.&&b!=0.&&weight!=0.)sum.add(Sum::split(a),Sum::split(b),weight,false);
}
// Add weight*(H_i*x-h_i) using signed original represented terms, without
// rounding H_i*x, the difference, or the weight multiplication first.
void add_offset(Sum& sum,const ScalarReferencePolytope& p,const Vector& x,I row,double weight=1.) {
    for(I j=0;j<x.size();++j)add_product(sum,p.state_coefficients(row,j),x(j),weight);
    add_product(sum,p.upper_bounds(row),1.,-weight);
}
Sum offset(const ScalarReferencePolytope& p,const Vector& x,I row) {
    Sum a;add_offset(a,p,x,row);return a;
}
// finish_scaled() is destructive, but its fraction sign preserves exact
// nonzero signs even below denorm_min or above maximum finite binary64.
bool feasible(Sum a,double coefficient,double v) {
    add_product(a,coefficient,v);
    return a.finish_scaled().fraction<=0.;
}
// For blocking rows i,j, b_i and b_j have the same nonzero sign.
// q_i = -(H_i*x-h_i)/b_i, so exact numerator of q_i-q_j is
// (H_j*x-h_j)*b_i - (H_i*x-h_i)*b_j, denominator b_i*b_j>0.
// No rounded ratio, overflow-prone dot product, or product of rounded offsets.
bool more_restrictive(const ScalarReferencePolytope& p,const Vector& x,I i,I j,bool ascending) {
    Sum cross;
    add_offset(cross,p,x,j,p.reference_coefficients(i));
    add_offset(cross,p,x,i,-p.reference_coefficients(j));
    const double s=cross.finish_scaled().fraction;
    return ascending?s<0.:s>0.; // Exact ties keep earliest row.
}
void fail(ScalarReferenceGovernorResult& r,ScalarReferenceGovernorReason reason,
          NumericalStatus status,const char* why) {
    r.reason=reason;r.status=status;r.message=why;
}
void accept(ScalarReferenceGovernorResult& r,double v,double previous,bool reached) {
    r.reference=v;r.changed=v!=previous;r.reached_requested_reference=reached;
    r.reason=ScalarReferenceGovernorReason::none;r.status=NumericalStatus::success;
    r.message=reached?"Requested scalar reference is exactly admissible on represented rows":
                      "Farthest admissible represented reference verified on original rows";
}
} // namespace

ScalarReferenceGovernorResult govern_scalar_reference(const ScalarReferencePolytope& p,const Vector& x,
    double previous,double desired,const ScalarReferenceGovernorOptions& options) {
    ScalarReferenceGovernorResult r;
    if(!supported_environment()) {
        fail(r,ScalarReferenceGovernorReason::unsupported_floating_environment,NumericalStatus::numerical_failure,
             "Unsupported detected reference governor floating environment or scalar lattice layout");
        return r;
    }
    const I m=p.state_coefficients.rows(),n=p.state_coefficients.cols();
    if(p.reference_coefficients.size()!=m||p.upper_bounds.size()!=m||x.size()!=n||
       !std::isfinite(previous)||!std::isfinite(desired))
        throw std::invalid_argument("Inconsistent scalar-reference polytope dimensions or nonfinite segment endpoint");
    const std::size_t rows=static_cast<std::size_t>(m),cols=static_cast<std::size_t>(n);
    if(rows>options.maximum_constraints||cols>options.maximum_state_dimension||
       (rows!=0&&cols>options.maximum_state_coefficients/rows)) {
        fail(r,ScalarReferenceGovernorReason::size_limit,NumericalStatus::max_iterations,
             "Scalar reference polytope exceeds configured size cap");return r;
    }
    if(!p.state_coefficients.allFinite()||!p.reference_coefficients.allFinite()||
       !p.upper_bounds.allFinite()||!x.allFinite())
        throw std::invalid_argument("Scalar-reference polytope and state must be finite");
    const bool ascending=desired>previous;
    for(I i=0;i<m;++i) {
        const Sum a=offset(p,x,i);
        const double b=p.reference_coefficients(i);
        ++r.previous_rows_checked;
        if(!feasible(a,b,previous)) {
            r.violated_previous_row=i;
            fail(r,ScalarReferenceGovernorReason::previous_reference_infeasible,NumericalStatus::infeasible,
                 "Previous scalar reference is infeasible at the supplied state; no update from this anchor");
            return r;
        }
        ++r.requested_rows_checked;
        if(feasible(a,b,desired))continue;
        ++r.blocking_rows;
        // If a row is feasible at the anchor and violated at the requested
        // endpoint, its reference coefficient must oppose that move.
        if((ascending&&b<=0.)||(!ascending&&(desired>=previous||b>=0.))) {
            fail(r,ScalarReferenceGovernorReason::numerical_failure,NumericalStatus::numerical_failure,
                 "Inconsistent exact affine segment monotonicity");return r;
        }
        if(r.limiting_row<0)r.limiting_row=i;
        else {
            ++r.limiting_comparisons;
            if(more_restrictive(p,x,i,r.limiting_row,ascending))r.limiting_row=i;
        }
    }
    r.previous_reference_feasible=true;
    if(r.limiting_row<0) {
        r.accepted_rows_verified=r.requested_rows_checked;
        accept(r,desired,previous,true);return r;
    }

    const I row=r.limiting_row;
    const Sum cap=offset(p,x,row);
    const double b=p.reference_coefficients(row);
    Key good=key(previous),bad=key(desired);
    // Exact anchor and request tests from the original scan establish the
    // invariant good passes, bad fails. Repeat the limiting-row endpoint checks
    // once to keep the discrete search independent of prior scratch state.
    if(good==bad||!feasible(cap,b,previous)||feasible(cap,b,desired)) {
        fail(r,ScalarReferenceGovernorReason::numerical_failure,NumericalStatus::numerical_failure,
             "Inconsistent scalar lattice bracket");return r;
    }
    for(;;) {
        const Key lo=good<bad?good:bad,hi=good<bad?bad:good;
        const Key width=hi-lo; // Unsigned range is ordered; no overflowing addition.
        if(width<=1U)break;
        if(r.lattice_checks>=64U) {
            fail(r,ScalarReferenceGovernorReason::numerical_failure,NumericalStatus::numerical_failure,
                 "Bounded binary64 lattice search did not close the bracket");return r;
        }
        const Key middle=lo+width/2U;
        const double candidate=number(middle);
        ++r.lattice_checks;
        if(!std::isfinite(candidate)) {
            fail(r,ScalarReferenceGovernorReason::numerical_failure,NumericalStatus::numerical_failure,
                 "Nonfinite value inside finite scalar lattice segment");return r;
        }
        if(feasible(cap,b,candidate))good=middle;else bad=middle;
    }
    const double result=number(good);
    // Signed zero has two adjacent lattice keys but only one numeric value.
    // nextafter selects the next numerically distinct point toward the request.
    const double witness=std::nextafter(result,desired);
    const bool in_segment=ascending?(result>=previous&&result<desired&&witness>result&&witness<=desired):
                                    (result<=previous&&result>desired&&witness<result&&witness>=desired);
    if(!std::isfinite(result)||!std::isfinite(witness)||!in_segment) {
        fail(r,ScalarReferenceGovernorReason::numerical_failure,NumericalStatus::numerical_failure,
             "Failed to verify represented segment and next-reference witness");return r;
    }
    // Independent full original-row acceptance check. The next distinct float
    // toward the request must violate one original row, which, by affine
    // monotonicity on the segment, rejects all farther represented references.
    for(I i=0;i<m;++i) {
        ++r.accepted_rows_verified;
        if(!feasible(offset(p,x,i),p.reference_coefficients(i),result)) {
            fail(r,ScalarReferenceGovernorReason::numerical_failure,NumericalStatus::numerical_failure,
                 "Final represented reference violated an original inequality");return r;
        }
    }
    if(feasible(offset(p,x,row),b,witness)) {
        fail(r,ScalarReferenceGovernorReason::numerical_failure,NumericalStatus::numerical_failure,
             "Next distinct represented reference was not rejected by limiting row");return r;
    }
    r.next_reference_infeasible_verified=true;
    accept(r,result,previous,false);return r;
}

} // namespace control_library
