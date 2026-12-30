#include <control_library/pivoted_cholesky.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace control_library;
namespace {
using Index=Eigen::Index;
using Clock=std::chrono::steady_clock;
void check(bool ok,const char* message) {
    if(!ok) throw std::runtime_error(message);
}
struct Fixture {
    const char* name;
    Matrix x; // exact small dyadic Gram rows, not a dense covariance
    std::size_t rank_cap;
    bool disjoint;
    bool complete;
};
Fixture disjoint_rows(const char* name,Index n,Index groups,std::size_t cap) {
    Matrix x=Matrix::Zero(n,groups);
    const double pattern[]={1.,-1.,.5,-.5};
    for(Index i=0;i<n;++i) {
        const Index row=i/groups;
        x(i,i%groups)=row==0?2.:pattern[static_cast<std::size_t>((row-1)%4)];
    }
    return {name,std::move(x),cap,true,cap==static_cast<std::size_t>(groups)};
}
Fixture dense_rows() {
    constexpr Index n=512,rank=6;
    Matrix x=Matrix::Zero(n,rank);
    // The leading scaled identity makes mathematical rank exactly six.
    for(Index i=0;i<rank;++i) x(i,i)=2.;
    std::uint64_t state=0x5ca1ab1eULL;
    for(Index i=rank;i<n;++i) for(Index j=0;j<rank;++j) {
        state=state*6364136223846793005ULL+1442695040888963407ULL;
        x(i,j)=std::scalbn(static_cast<double>(static_cast<int>((state>>32)&15ULL)-8),-3);
    }
    return {"dense-dyadic-rank6",std::move(x),static_cast<std::size_t>(rank),false,true};
}
Vector diagonal(const Matrix& x) {
    Vector d(x.rows());
    for(Index i=0;i<x.rows();++i) {
        double v=0.;
        for(Index j=0;j<x.cols();++j) v+=x(i,j)*x(i,j);
        d(i)=v;
    }
    return d;
}
PSDColumnCallback callback(const Matrix& x,std::size_t& count) {
    return [&x,&count](Index p,Eigen::Ref<Vector> out) {
        ++count;
        for(Index i=0;i<x.rows();++i) {
            double dot=0.;
            // All fixture inputs/products/sums are small dyadics, exact in binary64.
            for(Index j=0;j<x.cols();++j) dot+=x(i,j)*x(p,j);
            out(i)=dot;
        }
    };
}
int scale_exponent(const Vector& diagonal_values) {
    const int e=std::ilogb(diagonal_values.maxCoeff());
    return e/2-(e<0 && e%2!=0 ? 1:0);
}
struct Ordinary {
    Matrix factor;
    int exponent{};
    std::vector<Index> pivots;
    std::size_t queries{},planned_slots{};
};
// Independent conventional matrix-free Cholesky reference. Same original
// data/callback and rank, but ordinary rounded diagonal selection and scalar
// reductions, no exact score, input/local certificate, caps or rollback.
Ordinary ordinary_reference(const Vector& d,const PSDColumnCallback& query,std::size_t rank) {
    const Index n=d.size(),k=static_cast<Index>(rank);
    Ordinary r; r.exponent=scale_exponent(d);
    const Vector normalized=d.unaryExpr([&r](double x){return std::scalbn(x,-2*r.exponent);});
    Matrix l(n,k);
    Vector col(n);
    std::vector<unsigned char> used(static_cast<std::size_t>(n),0);
    r.pivots.reserve(rank);
    Index j=0;
    for(;j<k;++j) {
        Index p=-1;
        double maximum=0.;
        for(Index i=0;i<n;++i) {
            if(used[static_cast<std::size_t>(i)]) continue;
            double remaining=normalized(i);
            for(Index s=0;s<j;++s) remaining-=l(i,s)*l(i,s);
            if(remaining>maximum) { maximum=remaining; p=i; }
        }
        if(p<0) break;
        const double alpha=std::sqrt(maximum);
        query(p,col); ++r.queries;
        for(Index i=0;i<n;++i) {
            if(used[static_cast<std::size_t>(i)]) l(i,j)=0.;
            else if(i==p) l(i,j)=alpha;
            else {
                double v=std::scalbn(col(i),-2*r.exponent);
                for(Index s=0;s<j;++s) v-=l(i,s)*l(p,s);
                l(i,j)=v/alpha;
            }
        }
        used[static_cast<std::size_t>(p)]=1;
        r.pivots.push_back(p);
    }
    r.factor=l.leftCols(j);
    // Named reference slots: L plus returned copy, normalized diagonal,
    // query and flags, and pivot indices. Not process RSS/allocator footprint.
    r.planned_slots=2*static_cast<std::size_t>(n)*rank+3*static_cast<std::size_t>(n)+rank;
    return r;
}
struct DirectResidual {
    double trace{},signed_trace{},relative_frobenius{};
};
DirectResidual original_residual(const Matrix& x,const Matrix& l,int exponent) {
    check(x.rows()==l.rows(),"independent reference shape");
    long double input_trace=0.L,remaining_trace=0.L,squared=0.L;
    // Independent direct original entry evaluation, no candidate reductions,
    // no stored full Gram matrix. Long double is a reference calculation,
    // not exact on all platforms; disjoint fixtures have separate exact answers.
    for(Index i=0;i<x.rows();++i) for(Index j=0;j<x.rows();++j) {
        long double original=0.L,fit=0.L;
        for(Index q=0;q<x.cols();++q)
            original+=static_cast<long double>(x(i,q))*static_cast<long double>(x(j,q));
        original=std::scalbn(original,-2*exponent);
        for(Index q=0;q<l.cols();++q)
            fit+=static_cast<long double>(l(i,q))*static_cast<long double>(l(j,q));
        const long double diff=original-fit;
        squared+=diff*diff;
        if(i==j) { input_trace+=original; remaining_trace+=diff; }
    }
    return {static_cast<double>(input_trace),static_cast<double>(remaining_trace),
            static_cast<double>(std::sqrt(squared)/input_trace)};
}
struct BlockAnswer { double trace{},spectral{},relative_frobenius{}; };
BlockAnswer block_answer(const Fixture& f,int exponent) {
    // Disjoint orthogonal Gram columns: residual eigenvalues are exactly the
    // unselected column squared norms, all computed exact small dyadic sums.
    double total=0.,trace=0.,max_eigenvalue=0.,squared=0.;
    for(Index j=0;j<f.x.cols();++j) {
        double energy=0.;
        for(Index i=0;i<f.x.rows();++i) energy+=f.x(i,j)*f.x(i,j);
        energy=std::scalbn(energy,-2*exponent);
        total+=energy;
        if(static_cast<std::size_t>(j)>=f.rank_cap) {
            trace+=energy;
            max_eigenvalue=std::max(max_eigenvalue,energy);
            squared+=energy*energy;
        }
    }
    return {trace,max_eigenvalue/total,std::sqrt(squared)/total};
}
double milliseconds(Clock::time_point begin,Clock::time_point end) {
    return std::chrono::duration<double,std::milli>(end-begin).count();
}
double median(std::vector<double> v) {
    std::sort(v.begin(),v.end());
    return v[v.size()/2];
}
void benchmark(const Fixture& f) {
    const Vector d=diagonal(f.x);
    const auto n=static_cast<std::size_t>(d.size());
    const auto r=f.rank_cap;
    PivotedCholeskyOptions o;
    o.maximum_rank=r;
    o.maximum_column_queries=r;
    o.maximum_relative_spectral_error=f.disjoint?0.:1e-8;
    const std::size_t planned=3*n*r+12*n+4*r;
    o.maximum_workspace_entries=planned;
    PivotedCholeskyResult verified_first;
    Ordinary ordinary_first;
    std::vector<double> verified_times,ordinary_times;
    for(int repeat=0;repeat<3;++repeat) {
        for(int pass=0;pass<2;++pass) {
            const bool verified=(pass+repeat)%2==0;
            std::size_t calls=0;
            const auto cb=callback(f.x,calls);
            const auto begin=Clock::now();
            if(verified) {
                auto result=pivoted_cholesky(d,cb,o);
                const auto end=Clock::now();
                verified_times.push_back(milliseconds(begin,end));
                check(result.verified_prefix && result.conditional_error_estimate_available &&
                      result.complete()==f.complete && result.pivots.size()==r &&
                      calls==r && result.column_queries==calls && result.tracked_workspace_entries==planned,
                      "verified benchmark target, exact callback/workspace counts");
                if(!f.complete) check(result.stop==PivotedCholeskyStop::rank_limit,"verified exact rank cap");
                if(repeat==0) verified_first=std::move(result);
                else {
                    check(verified_first.pivots==result.pivots &&
                          (verified_first.normalized_factor.array()==result.normalized_factor.array()).all() &&
                          verified_first.scaled_signed_residual_trace==result.scaled_signed_residual_trace &&
                          verified_first.relative_spectral_error_upper_estimate==result.relative_spectral_error_upper_estimate &&
                          verified_first.column_queries==result.column_queries &&
                          verified_first.rank_factor_reduction_terms==result.rank_factor_reduction_terms &&
                          verified_first.exact_signed_reductions==result.exact_signed_reductions,
                          "verified benchmark repeat identity");
                }
            } else {
                auto result=ordinary_reference(d,cb,r);
                const auto end=Clock::now();
                ordinary_times.push_back(milliseconds(begin,end));
                check(result.pivots.size()==r && result.queries==r && calls==r && result.factor.allFinite(),
                      "ordinary independent reference rank and callback count");
                if(repeat==0) ordinary_first=std::move(result);
                else check(ordinary_first.pivots==result.pivots &&
                           (ordinary_first.factor.array()==result.factor.array()).all(),"ordinary reference repeat identity");
            }
        }
    }
    check(verified_first.factor_exponent==ordinary_first.exponent,"matched normalized units");
    const auto actual=original_residual(f.x,verified_first.normalized_factor,verified_first.factor_exponent);
    const auto reference=original_residual(f.x,ordinary_first.factor,ordinary_first.exponent);
    const double slack=2e-12*actual.trace;
    check(std::abs(actual.trace-verified_first.scaled_input_trace)<=slack &&
          std::abs(actual.signed_trace-verified_first.scaled_signed_residual_trace)<=slack,
          "independent direct original trace reference");
    double known_spectral=0.;
    if(!f.disjoint) {
        check(d.maxCoeff()==139./32. && actual.trace==16737./64. && verified_first.factor_exponent==1,
              "independent exact dense dyadic fixture trace and scale");
    }
    if(f.disjoint) {
        const auto answer=block_answer(f,verified_first.factor_exponent);
        const double known_total=f.complete?175./2.:525./4.;
        check(actual.trace==known_total && verified_first.factor_exponent==1,
              "independent exact disjoint dyadic fixture trace and scale");
        known_spectral=answer.spectral;
        for(std::size_t j=0;j<r;++j) {
            check(verified_first.pivots[j]==static_cast<Index>(j) && ordinary_first.pivots[j]==static_cast<Index>(j),
                  "known exact block pivot order");
            for(Index i=0;i<f.x.rows();++i) {
                const double expected=std::scalbn(f.x(i,static_cast<Index>(j)),-verified_first.factor_exponent);
                check(verified_first.normalized_factor(i,static_cast<Index>(j))==expected &&
                      ordinary_first.factor(i,static_cast<Index>(j))==expected,"known exact block factor");
            }
        }
        check(verified_first.scaled_signed_residual_trace==answer.trace &&
              verified_first.relative_spectral_error_upper_estimate>=answer.spectral &&
              std::abs(actual.relative_frobenius-answer.relative_frobenius)<=2e-15 &&
              std::abs(reference.relative_frobenius-answer.relative_frobenius)<=2e-15,
              "known exact block trace/spectral and independent Frobenius answers");
    }
    if(f.complete) {
        // Both actual direct Frobenius residuals meet the common relative-to-
        // trace target; Frobenius bounds spectral in exact arithmetic. The
        // reference does not implement the guarded numerical certificate.
        check(actual.relative_frobenius<=o.maximum_relative_spectral_error &&
              reference.relative_frobenius<=o.maximum_relative_spectral_error,
              "matched independently measured full-rank residual target");
    }
    std::cout<<f.name<<" n="<<n<<" rank_cap="<<r<<" callback_queries="<<verified_first.column_queries
             <<" ordinary_queries="<<ordinary_first.queries<<" factor_terms="<<verified_first.rank_factor_reduction_terms
             <<" exact_reductions="<<verified_first.exact_signed_reductions<<" tracked_slots="<<verified_first.tracked_workspace_entries
             <<" ordinary_planned_slots="<<ordinary_first.planned_slots<<" hypothetical_full_matrix_entries="<<n*n
             <<" same_pivots="<<(verified_first.pivots==ordinary_first.pivots)
             <<" known_ideal_rank_cap_relative_spectral="<<known_spectral
             <<" measured_relative_frobenius="<<actual.relative_frobenius
             <<" ordinary_relative_frobenius="<<reference.relative_frobenius
             <<" conditional_spectral_upper_estimate="<<verified_first.relative_spectral_error_upper_estimate
             <<" signed_trace="<<verified_first.scaled_signed_residual_trace<<"\n";
    std::cout<<"  verified_ms=";
    for(double t:verified_times) std::cout<<t<<' ';
    std::cout<<" median="<<median(verified_times)<<"; ordinary_unguarded_ms=";
    for(double t:ordinary_times) std::cout<<t<<' ';
    std::cout<<" median="<<median(ordinary_times)<<'\n';
}
} // namespace
int main() {
    std::cout<<std::setprecision(17);
    std::cout<<"Same supplied diagonal and implicit dyadic Gram callback; ordinary comparator has non-equivalent numerical guards.\n";
    benchmark(disjoint_rows("disjoint-rank8-exact",512,8,8));
    benchmark(disjoint_rows("disjoint-rank12-cap4",768,12,4));
    benchmark(dense_rows());
    std::cout<<"Matched direct residual and callbacks verified; named slots are not process RSS.\n";
}
