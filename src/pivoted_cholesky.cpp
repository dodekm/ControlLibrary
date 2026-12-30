#include <control_library/pivoted_cholesky.hpp>
#include "quadratic_cost_accumulator.hpp"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <limits>
#include <new>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {
using Index=Eigen::Index;
using Sum=detail::QuadraticCostAccumulator;
using Scaled=Sum::Scaled;
constexpr double inf=std::numeric_limits<double>::infinity();
constexpr auto count_limit=std::numeric_limits<std::size_t>::max();

void product(Sum& s,double a,double b,double weight=1.) {
    if(a!=0. && b!=0. && weight!=0.) s.add(Sum::split(a),Sum::split(b),weight,false);
}
Scaled read_sum(Sum s) { return s.finish_scaled(); }
// Public diagnostics materialize the same exact sum directly, not through
// the rounded scaled significand (which can double-round at subnormal ties).
double read_value(Sum s) { return s.finish(); }

// Positive exponent-safe numerical envelope. Normalized fractions make every
// elementary arithmetic step safe from intermediate binary64 overflow/underflow;
// one outward step protects the rounded operation. Exponent range exhaustion is
// an unavailable estimate, not a clamp. Zero remains exact. This is not a
// formal interval-arithmetic implementation.
struct Positive {
    double fraction{};
    int exponent{};
    bool valid() const { return std::isfinite(fraction) && fraction>=0.; }
    bool zero() const { return fraction==0.; }
};
Positive unavailable() { return {inf,0}; }
Positive normalized(double f,long long e) {
    if(!std::isfinite(f) || f<0.) return unavailable();
    if(f==0.) return {};
    int shift=0;
    f=std::frexp(f,&shift);
    e+=shift;
    if(e<std::numeric_limits<int>::min() || e>std::numeric_limits<int>::max()) return unavailable();
    return {f,static_cast<int>(e)};
}
Positive represented(double x) { return normalized(x,0); }
Positive magnitude_upper(const Scaled& x) {
    if(x.fraction==0.) return {};
    return normalized(std::nextafter(std::abs(x.fraction),inf),x.exponent);
}
Positive magnitude_lower(const Scaled& x) {
    if(x.fraction<=0.) return {};
    return normalized(std::nextafter(x.fraction,0.),x.exponent);
}
int compare(Positive a,Positive b) {
    // Only called on valid values.
    if(a.zero() || b.zero()) return a.zero() ? (b.zero()?0:-1) : 1;
    if(a.exponent!=b.exponent) return a.exponent<b.exponent ? -1:1;
    return a.fraction<b.fraction ? -1:(a.fraction>b.fraction ? 1:0);
}
Positive add_upper(Positive a,Positive b) {
    if(!a.valid() || !b.valid()) return unavailable();
    if(a.zero()) return b;
    if(b.zero()) return a;
    if(compare(a,b)<0) std::swap(a,b);
    const long long shift=static_cast<long long>(b.exponent)-a.exponent;
    const double small=shift < -1075 ? 0. : std::scalbn(b.fraction,static_cast<int>(shift));
    return normalized(std::nextafter(a.fraction+small,inf),a.exponent);
}
Positive multiply_upper(Positive a,Positive b) {
    if(!a.valid() || !b.valid()) return unavailable();
    if(a.zero() || b.zero()) return {};
    return normalized(std::nextafter(a.fraction*b.fraction,inf),
                      static_cast<long long>(a.exponent)+b.exponent);
}
Positive multiply_lower(Positive a,Positive b) {
    if(!a.valid() || !b.valid()) return unavailable();
    if(a.zero() || b.zero()) return {};
    return normalized(std::nextafter(a.fraction*b.fraction,0.),
                      static_cast<long long>(a.exponent)+b.exponent);
}
Positive divide_upper(Positive a,Positive b) {
    if(!a.valid() || !b.valid() || b.zero()) return unavailable();
    if(a.zero()) return {};
    return normalized(std::nextafter(a.fraction/b.fraction,inf),
                      static_cast<long long>(a.exponent)-b.exponent);
}
Positive root(Positive a,bool upper) {
    if(!a.valid()) return unavailable();
    if(a.zero()) return {};
    long long e=a.exponent;
    double f=a.fraction;
    if(e%2!=0) { f*=2.; --e; }
    return normalized(std::nextafter(std::sqrt(f),upper?inf:0.),e/2);
}
Positive square_upper(Positive a) { return multiply_upper(a,a); }
double upper_value(Positive a) {
    if(!a.valid()) return inf;
    if(a.zero()) return 0.;
    const double v=std::scalbn(a.fraction,a.exponent);
    return std::isfinite(v) ? std::nextafter(v,inf):inf;
}
Positive lower_one_minus(Positive rho) {
    if(!rho.valid() || compare(rho,represented(1.))>=0) return unavailable();
    if(rho.zero()) return represented(1.);
    const double v=upper_value(rho);
    if(!(v<1.)) return unavailable();
    const double lower=std::nextafter(1.-v,0.);
    return lower>0. ? represented(lower):unavailable();
}

bool reversible(double x,int exponent,double& scaled) {
    scaled=std::scalbn(x,-2*exponent);
    return std::isfinite(scaled) && (x==0. || scaled!=0.) &&
           std::scalbn(scaled,2*exponent)==x;
}
int even_exponent(double largest) {
    if(largest==0.) return 0;
    const int e=std::ilogb(largest);
    return e/2-(e<0 && e%2!=0 ? 1:0);
}

double root_value(Scaled s) {
    if(!(s.fraction>0.)) return 0.;
    int e=s.exponent;
    double f=s.fraction;
    if(e%2!=0) { f*=2.; --e; }
    return std::scalbn(std::sqrt(f),e/2);
}
double quotient_value(Scaled s,double pivot) {
    if(s.fraction==0.) return 0.;
    int e=0;
    const double f=std::frexp(pivot,&e);
    const long long shift=static_cast<long long>(s.exponent)-e;
    if(shift<std::numeric_limits<int>::min() || shift>std::numeric_limits<int>::max()) return inf;
    return std::scalbn(s.fraction/f,static_cast<int>(shift));
}
int compare_positive_scaled(Scaled a,Scaled b) {
    return compare({a.fraction,a.exponent},{b.fraction,b.exponent});
}

std::size_t checked_product(std::size_t a,std::size_t b) {
    if(b!=0 && a>count_limit/b) throw std::length_error("Pivoted Cholesky workspace overflow");
    return a*b;
}
std::size_t checked_add(std::size_t a,std::size_t b) {
    if(a>count_limit-b) throw std::length_error("Pivoted Cholesky workspace overflow");
    return a+b;
}
void check_workspace(std::size_t n,std::size_t k,std::size_t slots,const PivotedCholeskyOptions& o) {
    const auto matrix_entries=checked_product(n,k);
    if(matrix_entries>static_cast<std::size_t>(std::numeric_limits<Index>::max()) ||
       matrix_entries>count_limit/sizeof(double) || slots>o.maximum_workspace_entries ||
       slots>count_limit/std::max(sizeof(double),sizeof(Index)))
        throw std::length_error("Pivoted Cholesky tracked workspace cap or size range exceeded");
}

struct Work {
    PivotedCholeskyResult& result;
    const PivotedCholeskyOptions& options;
    bool take(std::size_t terms,std::size_t reductions=1) {
        if(terms>options.maximum_reduction_terms-result.rank_factor_reduction_terms ||
           reductions>count_limit-result.exact_signed_reductions) return false;
        result.rank_factor_reduction_terms+=terms;
        result.exact_signed_reductions+=reductions;
        return true;
    }
};

bool residual(const Matrix& l,Index i,Index j,Index k,double original,Work& work,Scaled& out,
              double* rounded=nullptr) {
    if(!work.take(static_cast<std::size_t>(k))) return false;
    Sum a;
    product(a,original,1.);
    for(Index q=0;q<k;++q) product(a,l(i,q),l(j,q),-1.);
    if(rounded) *rounded=read_value(a);
    out=a.finish_scaled();
    return true;
}

bool compare_diagonals(const Matrix& l,const Vector& d,Index i,Index j,Index k,Work& work,int& order) {
    if(!work.take(2*static_cast<std::size_t>(k))) return false;
    Sum a;
    product(a,d(i),1.);
    product(a,d(j),1.,-1.);
    for(Index q=0;q<k;++q) {
        product(a,l(i,q),l(i,q),-1.);
        product(a,l(j,q),l(j,q));
    }
    const double sign=a.finish_scaled().fraction;
    order=sign<0.?-1:(sign>0.?1:0);
    return true;
}

bool strict_cutoff(const Matrix& l,const Vector& d,Index p,Index k,double maximum,
                   double tolerance,Work& work,bool& exceeds) {
    if(tolerance==0.) { exceeds=true; return true; }
    if(!work.take(static_cast<std::size_t>(k))) return false;
    Sum a;
    product(a,d(p),1.);
    product(a,maximum,tolerance,-1.);
    for(Index q=0;q<k;++q) product(a,l(p,q),l(p,q),-1.);
    exceeds=a.finish_scaled().fraction>0.;
    return true;
}

bool material_negative(const Matrix& l,const Vector& d,Index i,Index k,double tolerance,
                       Work& work,bool& material) {
    if(!work.take(2*static_cast<std::size_t>(k))) return false;
    Sum a;
    product(a,d(i),1.,-1.);
    for(Index q=0;q<k;++q) {
        product(a,l(i,q),l(i,q));
        product(a,l(i,q),l(i,q),-tolerance);
    }
    material=a.finish_scaled().fraction>0.;
    return true;
}

bool necessary_psd(double entry,double a,double b,Work& work,bool& valid) {
    if(!work.take(0)) return false;
    Sum compare_pair;
    product(compare_pair,entry,entry);
    product(compare_pair,a,b,-1.);
    valid=compare_pair.finish_scaled().fraction<=0.;
    return true;
}

struct Estimate {
    bool available{};
    double absolute{inf},relative{inf},inverse{inf},rho{inf};
};
Estimate conditional_estimate(Scaled trace_input,Scaled trace_residual,Scaled energy,
                              Positive d2,Positive r2,Positive q2) {
    Estimate result;
    if(!d2.valid() || !r2.valid()) return result;
    const Positive k=root(q2,true);
    result.inverse=upper_value(k);
    Positive delta;
    if(d2.zero()) {
        // Exact D=0: W=T T^T and N=L L^T, independent of inverse-growth arithmetic.
        if(!r2.zero() || trace_residual.fraction<0.) return result;
        result.rho=0.;
    } else {
        if(!k.valid() || k.zero()) return result;
        const Positive rho=multiply_upper(q2,root(r2,true));
        result.rho=upper_value(rho);
        const Positive denominator=lower_one_minus(rho);
        if(!denominator.valid()) return result;
        const Positive e=multiply_upper(k,root(d2,true));
        const Positive h=root(magnitude_upper(energy),true);
        const Positive z=add_upper(h,e);
        const Positive first=multiply_upper(divide_upper(rho,denominator),square_upper(z));
        const Positive cross=multiply_upper(represented(2.),multiply_upper(h,e));
        delta=add_upper(add_upper(first,cross),square_upper(e));
        if(!delta.valid()) return result;
    }
    const Positive positive_trace=trace_residual.fraction>0. ? magnitude_upper(trace_residual):Positive{};
    const Positive upper=add_upper(positive_trace,multiply_upper(represented(2.),delta));
    const Positive lower=magnitude_lower(trace_input);
    if(!upper.valid() || lower.zero() || !lower.valid()) return result;
    result.absolute=upper_value(upper);
    result.relative=upper_value(divide_upper(upper,lower));
    result.available=std::isfinite(result.absolute) && std::isfinite(result.relative);
    return result;
}

void put_estimate(PivotedCholeskyResult& r,const Estimate& e) {
    r.conditional_error_estimate_available=e.available;
    r.scaled_spectral_error_upper_estimate=e.absolute;
    r.relative_spectral_error_upper_estimate=e.relative;
    r.inverse_pivot_norm_upper=e.inverse;
    r.pivot_perturbation_upper=e.rho;
}
void put_diagonal(PivotedCholeskyResult& r,const std::vector<Scaled>& d,const Vector& rounded,
                  Scaled trace,double rounded_trace) {
    r.negative_residual_diagonals=0;
    r.residual_diagonal_underflows=0;
    for(Index i=0;i<r.scaled_residual_diagonal.size();++i) {
        const auto x=d[static_cast<std::size_t>(i)];
        const double v=rounded(i);
        r.scaled_residual_diagonal(i)=v;
        if(x.fraction<0.) ++r.negative_residual_diagonals;
        if(x.fraction!=0. && v==0.) ++r.residual_diagonal_underflows;
    }
    r.scaled_signed_residual_trace=rounded_trace;
    r.residual_trace_underflowed=trace.fraction!=0. && r.scaled_signed_residual_trace==0.;
}
void set_stop(PivotedCholeskyResult& r,NumericalStatus status,PivotedCholeskyStop stop,const char* message) {
    r.status=status;
    r.stop=stop;
    r.message=message;
}
void work_stop(PivotedCholeskyResult& r) {
    set_stop(r,NumericalStatus::max_iterations,PivotedCholeskyStop::reduction_limit,
             "Rank-factor reduction budget exhausted; retained previous prefix");
}
bool target_met(const PivotedCholeskyResult& r,const PivotedCholeskyOptions& o) {
    return r.conditional_error_estimate_available &&
           r.relative_spectral_error_upper_estimate<=o.maximum_relative_spectral_error;
}

struct CallbackRounding {
    bool changed{},restored{true};
};
CallbackRounding restore_callback_rounding(int entry_mode) noexcept {
    CallbackRounding state;
    state.changed=std::fegetround()!=entry_mode;
    if(state.changed)
        state.restored=std::fesetround(entry_mode)==0 && std::fegetround()==entry_mode;
    return state;
}

} // namespace

PivotedCholeskyResult pivoted_cholesky(const Vector& diagonal,const PSDColumnCallback& callback,
                                      const PivotedCholeskyOptions& o) {
    const int entry_rounding=std::fegetround();
    if(diagonal.size()<=0 || !callback || !diagonal.allFinite() || (diagonal.array()<0.).any() ||
       !std::isfinite(o.maximum_relative_spectral_error) || o.maximum_relative_spectral_error<0. ||
       o.maximum_relative_spectral_error>1. || !std::isfinite(o.minimum_relative_pivot) ||
       o.minimum_relative_pivot<0. || o.minimum_relative_pivot>1. ||
       !std::isfinite(o.verification_tolerance) || o.verification_tolerance<=0. ||
       o.verification_tolerance>=1. || entry_rounding!=FE_TONEAREST)
        throw std::invalid_argument("Invalid pivoted Cholesky inputs/options or non-nearest rounding mode");

    PivotedCholeskyResult result;
    Work work{result,o};
    const Index n=diagonal.size();
    const auto ns=static_cast<std::size_t>(n);
    const double raw_max=diagonal.maxCoeff();
    const int exponent=even_exponent(raw_max);
    result.factor_exponent=exponent;
    // Check reversible source normalization BEFORE allocation or callback.
    for(Index i=0;i<n;++i) {
        double v=0.;
        if(!reversible(diagonal(i),exponent,v)) {
            set_stop(result,NumericalStatus::numerical_failure,PivotedCholeskyStop::range_failure,
                     "Original diagonal loses represented data under common binary scale");
            return result;
        }
    }
    const auto initial_slots=checked_product(2,ns);
    check_workspace(ns,1,initial_slots,o);
    result.tracked_workspace_entries=initial_slots;
    Vector d(n);
    Sum trace_input;
    if(!work.take(0)) { work_stop(result); return result; }
    for(Index i=0;i<n;++i) {
        d(i)=std::scalbn(diagonal(i),-2*exponent);
        product(trace_input,d(i),1.);
    }
    const Scaled input_trace=read_sum(trace_input);
    result.scaled_input_trace=read_value(trace_input);
    result.scaled_signed_residual_trace=result.scaled_input_trace;
    result.scaled_residual_diagonal=d;
    result.normalized_factor.resize(n,0);
    result.verified_prefix=true;
    result.conditional_error_estimate_available=true;
    result.scaled_spectral_error_upper_estimate=upper_value(magnitude_upper(input_trace));
    result.relative_spectral_error_upper_estimate=input_trace.fraction==0.?0.:1.;
    result.scaled_queried_residual_norm_upper=0.;
    result.scaled_pivot_residual_norm_upper=0.;
    result.maximum_relative_queried_entry_error_upper=0.;
    result.inverse_pivot_norm_upper=0.;
    result.pivot_perturbation_upper=0.;
    if(target_met(result,o)) {
        set_stop(result,NumericalStatus::success,PivotedCholeskyStop::target_met,
                 "Conditional trace-based rank-zero target met under caller PSD assumption");
        return result;
    }
    if(o.maximum_rank==0) {
        set_stop(result,NumericalStatus::max_iterations,PivotedCholeskyStop::rank_limit,"Rank cap reached");
        return result;
    }
    if(o.maximum_column_queries==0) {
        set_stop(result,NumericalStatus::max_iterations,PivotedCholeskyStop::column_query_limit,"Column query cap reached");
        return result;
    }
    const auto cap=std::min({ns,o.maximum_rank,o.maximum_column_queries});
    const auto slots=checked_add(checked_add(checked_product(3,checked_product(ns,cap)),
                                             checked_product(12,ns)),checked_product(4,cap));
    check_workspace(ns,cap,slots,o);
    result.tracked_workspace_entries=slots;
    const Index capacity=static_cast<Index>(cap);
    Matrix l(n,capacity),columns(n,capacity);
    Vector query(n),trial_rounded(n);
    std::vector<Scaled> current(ns),trial(ns);
    std::vector<unsigned char> selected(ns,0);
    std::vector<Positive> inverse_rows;
    inverse_rows.reserve(cap);
    result.pivots.reserve(cap);
    for(Index i=0;i<n;++i) {
        int e=0;
        const double f=std::frexp(d(i),&e);
        current[static_cast<std::size_t>(i)]={f,e};
    }
    const double maximum=d.maxCoeff();
    Sum trace_remaining=trace_input,energy;
    Positive d2,r2,q2,max_entry_ratio;
    Index k=0;
    for(;;) {
        if(target_met(result,o)) {
            set_stop(result,NumericalStatus::success,PivotedCholeskyStop::target_met,
                     "Conditional numerical spectral-error estimate met target");
            break;
        }
        if(static_cast<std::size_t>(k)>=std::min(ns,o.maximum_rank)) {
            set_stop(result,NumericalStatus::max_iterations,PivotedCholeskyStop::rank_limit,"Rank cap reached");
            break;
        }
        if(result.column_queries>=o.maximum_column_queries) {
            set_stop(result,NumericalStatus::max_iterations,PivotedCholeskyStop::column_query_limit,"Column query cap reached");
            break;
        }
        Index p=-1;
        bool exhausted=false;
        for(Index i=0;i<n;++i) {
            const auto idx=static_cast<std::size_t>(i);
            if(selected[idx] || current[idx].fraction<=0.) continue;
            if(p<0) { p=i; continue; }
            int cmp=compare_positive_scaled(current[idx],current[static_cast<std::size_t>(p)]);
            if(cmp==0 && !compare_diagonals(l,d,i,p,k,work,cmp)) {
                exhausted=true;
                break;
            }
            if(cmp>0) p=i; // scanning upward leaves exact ties at lower index
        }
        if(exhausted) { work_stop(result); break; }
        bool exceeds=false;
        if(p>=0 && !strict_cutoff(l,d,p,k,maximum,o.minimum_relative_pivot,work,exceeds)) {
            work_stop(result); break;
        }
        if(p<0 || !exceeds) {
            set_stop(result,NumericalStatus::tolerance_not_met,PivotedCholeskyStop::pivot_cutoff,
                     "No unselected pivot strictly exceeds cutoff; conditional target not met");
            break;
        }
        const double pivot=root_value(current[static_cast<std::size_t>(p)]);
        if(!(pivot>0.) || !std::isfinite(pivot)) {
            set_stop(result,NumericalStatus::numerical_failure,PivotedCholeskyStop::range_failure,
                     "Positive pivot root cannot be represented");
            break;
        }
        query.setConstant(std::numeric_limits<double>::quiet_NaN());
        ++result.column_queries;
        try {
            callback(p,query);
        } catch(const std::bad_alloc&) {
            (void)restore_callback_rounding(entry_rounding);
            throw;
        } catch(...) {
            const auto rounding=restore_callback_rounding(entry_rounding);
            const char* message="Column callback threw; retained previous prefix";
            if(rounding.changed) message=rounding.restored ?
                "Column callback threw and changed rounding mode; restored entry mode and retained previous prefix" :
                "Column callback threw and changed rounding mode; restoration failed, retained previous prefix";
            set_stop(result,NumericalStatus::numerical_failure,PivotedCholeskyStop::callback_failure,message);
            break;
        }
        // The callback must preserve round-to-nearest. Check before inspecting
        // numeric output or doing any further candidate floating arithmetic.
        const auto rounding=restore_callback_rounding(entry_rounding);
        if(rounding.changed) {
            set_stop(result,NumericalStatus::numerical_failure,PivotedCholeskyStop::callback_failure,
                     rounding.restored ?
                     "Column callback changed rounding mode; restored entry mode and retained previous prefix" :
                     "Column callback changed rounding mode; restoration failed, retained previous prefix");
            break;
        }
        if(!query.allFinite()) {
            set_stop(result,NumericalStatus::numerical_failure,PivotedCholeskyStop::invalid_column,
                     "Column callback did not supply a complete finite column");
            break;
        }
        bool range_ok=true;
        for(Index i=0;i<n;++i) {
            double v=0.;
            if(!reversible(query(i),exponent,v)) { range_ok=false; break; }
            query(i)=v;
        }
        if(!range_ok) {
            set_stop(result,NumericalStatus::numerical_failure,PivotedCholeskyStop::range_failure,
                     "Queried original column loses represented data under common binary scale");
            break;
        }
        if(query(p)!=d(p)) {
            set_stop(result,NumericalStatus::numerical_failure,PivotedCholeskyStop::inconsistent_diagonal,
                     "Queried diagonal differs from supplied original diagonal");
            break;
        }
        bool symmetric=true;
        for(Index j=0;j<k;++j) {
            if(query(result.pivots[static_cast<std::size_t>(j)])!=columns(p,j)) {
                symmetric=false; break;
            }
        }
        if(!symmetric) {
            set_stop(result,NumericalStatus::numerical_failure,PivotedCholeskyStop::inconsistent_symmetry,
                     "Queried cross-pivot symmetry intersection differs exactly");
            break;
        }
        bool all_pairs=true;
        for(Index i=0;i<n;++i) {
            bool valid=false;
            if(!necessary_psd(query(i),d(i),d(p),work,valid)) { exhausted=true; break; }
            if(!valid) { all_pairs=false; break; }
        }
        if(exhausted) { work_stop(result); break; }
        if(!all_pairs) {
            set_stop(result,NumericalStatus::numerical_failure,PivotedCholeskyStop::psd_violation,
                     "Queried entry violates a necessary exact represented PSD pair condition");
            break;
        }

        // Work in the uncommitted column k. No accepted column or diagnostic is
        // mutated until all direct original-data checks have passed.
        for(Index i=0;i<n;++i) {
            if(selected[static_cast<std::size_t>(i)]) l(i,k)=0.;
            else if(i==p) l(i,k)=pivot;
            else {
                Scaled numerator;
                if(!residual(l,i,p,k,query(i),work,numerator)) { exhausted=true; break; }
                const double value=quotient_value(numerator,pivot);
                if(!std::isfinite(value) || (numerator.fraction!=0. && value==0.)) { range_ok=false; break; }
                l(i,k)=value;
            }
        }
        if(exhausted) { work_stop(result); break; }
        if(!range_ok) {
            set_stop(result,NumericalStatus::numerical_failure,PivotedCholeskyStop::range_failure,
                     "Computed nonzero factor entry cannot be represented in normalized units");
            break;
        }
        bool local_ok=true;
        const Index next=k+1;
        for(Index i=0;i<n;++i) {
            auto& out=trial[static_cast<std::size_t>(i)];
            if(!residual(l,i,i,next,d(i),work,out,&trial_rounded(i))) { exhausted=true; break; }
            if(out.fraction<0.) {
                bool material=false;
                if(!material_negative(l,d,i,next,o.verification_tolerance,work,material)) {
                    exhausted=true; break;
                }
                if(material) { local_ok=false; break; }
            }
        }
        if(exhausted) { work_stop(result); break; }
        if(!local_ok) {
            set_stop(result,NumericalStatus::numerical_failure,PivotedCholeskyStop::verification_failure,
                     "Original represented diagonal has material negative remainder");
            break;
        }
        Positive next_d2=d2,next_r2=r2,next_max=max_entry_ratio;
        const Positive tolerance=represented(o.verification_tolerance);
        const Positive pivot_diagonal=represented(d(p));
        for(Index i=0;i<n;++i) {
            Scaled raw;
            if(!residual(l,i,p,next,query(i),work,raw)) { exhausted=true; break; }
            const Positive absolute=magnitude_upper(raw);
            if(!absolute.zero()) {
                const Positive denominator=root(multiply_lower(represented(d(i)),pivot_diagonal),false);
                const Positive ratio=divide_upper(absolute,denominator);
                if(!ratio.valid() || compare(ratio,tolerance)>0 ||
                   upper_value(ratio)>o.verification_tolerance) { local_ok=false; break; }
                if(compare(ratio,next_max)>0) next_max=ratio;
            }
            const Positive square=square_upper(absolute);
            next_d2=add_upper(next_d2,square);
            if(i==p) next_r2=add_upper(next_r2,square);
            else if(selected[static_cast<std::size_t>(i)])
                next_r2=add_upper(next_r2,multiply_upper(represented(2.),square));
            if(!next_d2.valid() || !next_r2.valid()) { local_ok=false; break; }
        }
        if(exhausted) { work_stop(result); break; }
        if(!local_ok) {
            set_stop(result,NumericalStatus::numerical_failure,PivotedCholeskyStop::verification_failure,
                     "Original queried column residual exceeds local numerical envelope or is unresolved");
            break;
        }

        if(!work.take(2*ns,2)) { work_stop(result); break; }
        Sum next_trace=trace_remaining,next_energy=energy;
        for(Index i=0;i<n;++i) {
            product(next_trace,l(i,k),l(i,k),-1.);
            product(next_energy,l(i,k),l(i,k));
        }
        const Scaled signed_trace=read_sum(next_trace),represented_energy=read_sum(next_energy);
        const double rounded_trace=read_value(next_trace);
        Positive row=represented(1.);
        for(Index j=0;j<k;++j) {
            row=add_upper(row,multiply_upper(represented(std::abs(l(p,j))),
                                             inverse_rows[static_cast<std::size_t>(j)]));
        }
        row=divide_upper(row,represented(pivot));
        const Positive next_q2=add_upper(q2,square_upper(row));
        const Estimate estimate=conditional_estimate(input_trace,signed_trace,represented_energy,
                                                       next_d2,next_r2,next_q2);
        // Commit only this fully checked column. Conditional estimate may be
        // unavailable (e.g. inverse growth), but the local prefix remains valid.
        columns.col(k)=query;
        inverse_rows.push_back(row);
        result.pivots.push_back(p);
        selected[static_cast<std::size_t>(p)]=1;
        current.swap(trial);
        trace_remaining=next_trace;
        energy=next_energy;
        d2=next_d2; r2=next_r2; q2=next_q2; max_entry_ratio=next_max;
        k=next;
        put_diagonal(result,current,trial_rounded,signed_trace,rounded_trace);
        result.scaled_queried_residual_norm_upper=upper_value(root(d2,true));
        result.scaled_pivot_residual_norm_upper=upper_value(root(r2,true));
        result.maximum_relative_queried_entry_error_upper=upper_value(max_entry_ratio);
        put_estimate(result,estimate);
    }
    result.normalized_factor=l.leftCols(k);
    return result;
}

} // namespace control_library
