#include <control_library/pivoted_cholesky.hpp>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <iostream>
#include <limits>
#include <new>
#include <random>
#include <stdexcept>
#include <string>

using namespace control_library;
namespace {
using Index=Eigen::Index;
void check(bool value,const char* message) {
    if(!value) throw std::runtime_error(message);
}
void close(double a,double b,double tolerance,const char* message) {
    check(std::isfinite(a) && std::isfinite(b) && std::abs(a-b)<=tolerance,message);
}
PSDColumnCallback dense_column(const Matrix& a,std::size_t& calls) {
    return [&a,&calls](Index p,Eigen::Ref<Vector> out) {
        ++calls;
        out=a.col(p);
    };
}
PivotedCholeskyOptions exact_options(std::size_t rank) {
    PivotedCholeskyOptions o;
    o.maximum_rank=rank;
    o.maximum_relative_spectral_error=0.;
    return o;
}
Matrix scaled_matrix(const Matrix& a,int e) {
    const Matrix result=a.unaryExpr([e](double x){return std::scalbn(x,-2*e);});
    return result;
}
void verify_direct(const Matrix& a,const PivotedCholeskyResult& r,double slack=2e-12) {
    check(r.verified_prefix,"direct reference prefix unavailable");
    check(r.normalized_factor.rows()==a.rows() && r.normalized_factor.cols()==static_cast<Index>(r.pivots.size()),
          "direct reference shape");
    check(r.normalized_factor.allFinite(),"factor finite");
    const Matrix b=scaled_matrix(a,r.factor_exponent);
    const Matrix residual=b-r.normalized_factor*r.normalized_factor.transpose();
    const double scale=b.trace();
    check(std::isfinite(scale) && scale>=0.,"direct trace scale");
    const double tol=slack*std::max(scale,1.);
    check((residual.diagonal()-r.scaled_residual_diagonal).cwiseAbs().maxCoeff()<=tol,"original signed residual diagonal");
    close(residual.trace(),r.scaled_signed_residual_trace,tol,"original signed trace");
    for(std::size_t k=0;k<r.pivots.size();++k) {
        const Index p=r.pivots[k];
        check(r.normalized_factor(p,static_cast<Index>(k))>0.,"positive pivot factor");
        for(std::size_t j=0;j<k;++j) {
            check(r.pivots[j]!=p,"distinct pivots");
            check(r.normalized_factor(r.pivots[j],static_cast<Index>(k))==0.,"exact structural pivot-row zero");
        }
        for(Index i=0;i<a.rows();++i) {
            const double bound=std::sqrt(b(i,i))*std::sqrt(b(p,p));
            check(std::abs(residual(i,p))<=r.maximum_relative_queried_entry_error_upper*bound+tol,
                  "queried original column residual upper");
        }
    }
    if(r.conditional_error_estimate_available) {
        Eigen::SelfAdjointEigenSolver<Matrix> eig(residual,Eigen::EigenvaluesOnly);
        check(eig.info()==Eigen::Success,"independent dense residual spectrum");
        const double norm=eig.eigenvalues().cwiseAbs().maxCoeff();
        check(norm<=r.scaled_spectral_error_upper_estimate+tol,"conditional absolute spectral reference");
        if(scale>0.) check(norm/scale<=r.relative_spectral_error_upper_estimate+slack,"conditional relative spectral reference");
    }
}
void same_prefix(const PivotedCholeskyResult& a,const PivotedCholeskyResult& b) {
    check(a.verified_prefix && b.verified_prefix && a.pivots==b.pivots && a.factor_exponent==b.factor_exponent,
          "prefix identity");
    check(a.normalized_factor.rows()==b.normalized_factor.rows() && a.normalized_factor.cols()==b.normalized_factor.cols(),
          "prefix factor shape");
    if(a.normalized_factor.size()>0)
        check((a.normalized_factor.array()==b.normalized_factor.array()).all(),"prefix factor changed");
    check((a.scaled_residual_diagonal.array()==b.scaled_residual_diagonal.array()).all(),"prefix diagonal changed");
    check(a.scaled_signed_residual_trace==b.scaled_signed_residual_trace &&
          a.negative_residual_diagonals==b.negative_residual_diagonals &&
          a.residual_diagonal_underflows==b.residual_diagonal_underflows &&
          a.residual_trace_underflowed==b.residual_trace_underflowed,"prefix trace diagnostics changed");
    check(a.scaled_queried_residual_norm_upper==b.scaled_queried_residual_norm_upper &&
          a.scaled_pivot_residual_norm_upper==b.scaled_pivot_residual_norm_upper &&
          a.maximum_relative_queried_entry_error_upper==b.maximum_relative_queried_entry_error_upper &&
          a.inverse_pivot_norm_upper==b.inverse_pivot_norm_upper &&
          a.pivot_perturbation_upper==b.pivot_perturbation_upper &&
          a.conditional_error_estimate_available==b.conditional_error_estimate_available &&
          a.scaled_spectral_error_upper_estimate==b.scaled_spectral_error_upper_estimate &&
          a.relative_spectral_error_upper_estimate==b.relative_spectral_error_upper_estimate,
          "prefix conditional diagnostics changed");
}

void exact_examples() {
    Matrix v(3,1); v<<2.,-1.,.5;
    Matrix a=v*v.transpose();
    std::size_t calls=0;
    auto r=pivoted_cholesky(a.diagonal(),dense_column(a,calls),exact_options(3));
    check(r.complete() && r.pivots==std::vector<Index>{0} && calls==1 && r.column_queries==1,"exact rank one");
    check((r.normalized_factor.array()==(v*.5).array()).all(),"rank one normalized factor");
    check(r.factor_exponent==1 && r.relative_spectral_error_upper_estimate==0. &&
          r.scaled_signed_residual_trace==0. && r.scaled_queried_residual_norm_upper==0.,"rank one exact diagnostics");
    verify_direct(a,r);

    Matrix x(4,2); x<<2.,0.,1.,1.,0.,2.,1.,-1.; a=x*x.transpose();
    calls=0;
    r=pivoted_cholesky(a.diagonal(),dense_column(a,calls),exact_options(4));
    check(r.complete() && r.pivots==std::vector<Index>({0,2}) && calls==2,"rank two exact deterministic ties");
    check((r.normalized_factor.array()==(x*.5).array()).all(),"rank two exact normalized factor");
    verify_direct(a,r);
    calls=0;
    auto prefix=pivoted_cholesky(a.diagonal(),dense_column(a,calls),exact_options(1));
    check(prefix.stop==PivotedCholeskyStop::rank_limit && calls==1 && prefix.scaled_signed_residual_trace==1.5,
          "rank two exact first trace");
    verify_direct(a,prefix);

    a=Matrix::Zero(3,3); a.diagonal()<<9.,4.,1.;
    const double traces[]={5.,1.,0.};
    for(std::size_t k=1;k<=3;++k) {
        calls=0;
        r=pivoted_cholesky(a.diagonal(),dense_column(a,calls),exact_options(k));
        check(calls==k && r.column_queries==k && r.pivots.size()==k,"diagonal prefix count");
        for(std::size_t j=0;j<k;++j) check(r.pivots[j]==static_cast<Index>(j),"diagonal deterministic order");
        close(std::scalbn(r.scaled_signed_residual_trace,2*r.factor_exponent),traces[k-1],0.,"diagonal exact physical trace");
        check(r.complete()==(k==3),"diagonal zero-only target");
        verify_direct(a,r);
    }

    // First selected p=0; exact residual d1=1-2^-54, d2=1 in raw units.
    // Both round nearest to 1, so a rounded-score tie would choose wrong index 1.
    a=Matrix::Zero(3,3); a.diagonal()<<4.,1.,1.;
    a(0,1)=a(1,0)=std::scalbn(1.,-26);
    calls=0;
    r=pivoted_cholesky(a.diagonal(),dense_column(a,calls),exact_options(2));
    check(r.pivots==std::vector<Index>({0,2}) && calls==2,"exact represented pivot-order alias");
    verify_direct(a,r);
    a(0,1)=a(1,0)=0.; calls=0;
    r=pivoted_cholesky(a.diagonal(),dense_column(a,calls),exact_options(2));
    check(r.pivots==std::vector<Index>({0,1}),"genuine equal pivot ties lower index");

    a=Matrix::Zero(2,2); a.diagonal()<<4.,1.;
    auto o=exact_options(2); o.minimum_relative_pivot=.25;
    calls=0; r=pivoted_cholesky(a.diagonal(),dense_column(a,calls),o);
    check(r.stop==PivotedCholeskyStop::pivot_cutoff && r.pivots==std::vector<Index>{0} && calls==1,"strict cutoff equality");
    a(1,1)=std::nextafter(1.,2.); calls=0;
    r=pivoted_cholesky(a.diagonal(),dense_column(a,calls),o);
    check(r.pivots==std::vector<Index>({0,1}) && calls==2,"strict adjacent cutoff above");
}

void caps_and_failures() {
    Matrix a=Matrix::Zero(3,3); a.diagonal()<<9.,4.,1.;
    std::size_t calls=0;
    auto o=exact_options(0);
    auto zero=pivoted_cholesky(a.diagonal(),dense_column(a,calls),o);
    check(zero.verified_prefix && !zero.complete() && zero.stop==PivotedCholeskyStop::rank_limit && calls==0 &&
          zero.column_queries==0 && zero.normalized_factor.cols()==0 && zero.tracked_workspace_entries==6,
          "zero rank cap");
    o=exact_options(3); o.maximum_column_queries=0;
    auto r=pivoted_cholesky(a.diagonal(),dense_column(a,calls),o);
    check(r.stop==PivotedCholeskyStop::column_query_limit && calls==0,"zero callback cap");
    same_prefix(zero,r);
    o.maximum_relative_spectral_error=1.;
    r=pivoted_cholesky(a.diagonal(),dense_column(a,calls),o);
    check(r.complete() && calls==0 && r.relative_spectral_error_upper_estimate==1.,"rank-zero conditional trace target");
    Vector emptydiag=Vector::Zero(3);
    r=pivoted_cholesky(emptydiag,[&calls](Index,Eigen::Ref<Vector>){++calls;},exact_options(3));
    check(r.complete() && r.column_queries==0 && calls==0 && r.relative_spectral_error_upper_estimate==0.,
          "all-zero diagonal conditional target no queries");

    o=exact_options(1); calls=0;
    auto first=pivoted_cholesky(a.diagonal(),dense_column(a,calls),o);
    check(first.pivots.size()==1 && first.rank_factor_reduction_terms>0 && calls==1,"first accepted reduction work");
    o=exact_options(2); o.maximum_reduction_terms=0; calls=0;
    r=pivoted_cholesky(a.diagonal(),dense_column(a,calls),o);
    check(r.stop==PivotedCholeskyStop::reduction_limit && r.column_queries==1 && calls==1 &&
          r.rank_factor_reduction_terms==0,"midtrial zero reduction cap");
    same_prefix(zero,r);
    o.maximum_reduction_terms=first.rank_factor_reduction_terms; calls=0;
    r=pivoted_cholesky(a.diagonal(),dense_column(a,calls),o);
    check(r.stop==PivotedCholeskyStop::reduction_limit && r.column_queries==2 && calls==2 &&
          r.rank_factor_reduction_terms==first.rank_factor_reduction_terms,"second trial reduction cap");
    same_prefix(first,r);
    o=exact_options(3); o.maximum_column_queries=1; calls=0;
    r=pivoted_cholesky(a.diagonal(),dense_column(a,calls),o);
    check(r.stop==PivotedCholeskyStop::column_query_limit && calls==1,"actual callback cap");
    same_prefix(first,r);

    o=exact_options(2); o.maximum_workspace_entries=61; calls=0;
    bool threw=false;
    try { (void)pivoted_cholesky(a.diagonal(),dense_column(a,calls),o); }
    catch(const std::length_error&) { threw=true; }
    check(threw && calls==0,"workspace one-below before callback");
    o.maximum_workspace_entries=62;
    r=pivoted_cholesky(a.diagonal(),dense_column(a,calls),o);
    check(r.tracked_workspace_entries==62 && calls==2,"workspace exact cap");
    o=exact_options(0); o.maximum_workspace_entries=5; calls=0; threw=false;
    try { (void)pivoted_cholesky(a.diagonal(),dense_column(a,calls),o); }
    catch(const std::length_error&) { threw=true; }
    check(threw && calls==0,"zero-work initial storage preflight");

    a=Matrix::Zero(3,3); a.diagonal()<<4.,2.,1.; a(0,1)=a(1,0)=1.;
    calls=0; first=pivoted_cholesky(a.diagonal(),dense_column(a,calls),exact_options(1));
    check(first.pivots==std::vector<Index>{0},"failure fixture first prefix");
    for(int failure=0;failure<4;++failure) {
        calls=0;
        PSDColumnCallback cb=[&](Index p,Eigen::Ref<Vector> out) {
            ++calls;
            if(calls==2 && failure==3) throw std::runtime_error("intentional callback failure");
            if(calls==2 && failure==2) { out(0)=a(0,p); return; } // remaining entries stay NaN
            out=a.col(p);
            if(calls==2 && failure==0) out(p)=std::nextafter(out(p),std::numeric_limits<double>::infinity());
            if(calls==2 && failure==1) out(0)=std::nextafter(out(0),std::numeric_limits<double>::infinity());
        };
        r=pivoted_cholesky(a.diagonal(),cb,exact_options(3));
        const PivotedCholeskyStop reasons[]={PivotedCholeskyStop::inconsistent_diagonal,
            PivotedCholeskyStop::inconsistent_symmetry,PivotedCholeskyStop::invalid_column,PivotedCholeskyStop::callback_failure};
        check(r.stop==reasons[failure] && r.status==NumericalStatus::numerical_failure && r.column_queries==2 && calls==2,
              "second callback failure reason and attempts");
        same_prefix(first,r);
    }
    bool allocation=false;
    try { (void)pivoted_cholesky(a.diagonal(),[](Index,Eigen::Ref<Vector>){throw std::bad_alloc();},exact_options(2)); }
    catch(const std::bad_alloc&) { allocation=true; }
    check(allocation,"callback allocation failure propagates");

    a=Matrix::Ones(2,2);
    for(double cross:{2.,std::nextafter(1.,2.)}) {
        a(0,1)=a(1,0)=cross;
        calls=0;r=pivoted_cholesky(a.diagonal(),dense_column(a,calls),exact_options(2));
        check(r.stop==PivotedCholeskyStop::psd_violation && r.pivots.empty() && r.verified_prefix && calls==1,
              "exact PSD Cauchy rejection including one ulp");
    }
    a.setOnes(); calls=0;
    r=pivoted_cholesky(a.diagonal(),dense_column(a,calls),exact_options(2));
    check(r.complete() && calls==1,"exact PSD Cauchy equality");

    // Hidden indefinite block: NOT a valid PSD caller. Same supplied diagonal
    // and first queried column as the PSD comparison, so no claim of detection.
    Matrix known=Matrix::Zero(3,3); known.diagonal()<<4.,1.,1.;
    Matrix hidden=known; hidden(1,2)=hidden(2,1)=2.;
    calls=0; first=pivoted_cholesky(known.diagonal(),dense_column(known,calls),exact_options(1));
    calls=0; r=pivoted_cholesky(hidden.diagonal(),dense_column(hidden,calls),exact_options(1));
    check(r.stop==PivotedCholeskyStop::rank_limit && calls==1,"hidden bad matrix cannot be globally certified");
    same_prefix(first,r);
    calls=0; r=pivoted_cholesky(hidden.diagonal(),dense_column(hidden,calls),exact_options(3));
    check(r.stop==PivotedCholeskyStop::psd_violation && calls==2 && r.pivots==std::vector<Index>{0},
          "hidden bad matrix detected only after relevant query");
    same_prefix(first,r);
}

void range_and_trace() {
    const double eta=std::numeric_limits<double>::denorm_min();
    const double largest=std::numeric_limits<double>::max();
    Matrix x(4,2); x<<2.,0.,1.,1.,0.,2.,1.,-1.; const Matrix a=x*x.transpose();
    std::size_t calls=0;
    const auto base=pivoted_cholesky(a.diagonal(),dense_column(a,calls),exact_options(4));
    check(base.complete(),"scale base exact factor");
    for(int shift:{-1000,-800,0,800,1000}) {
        Matrix b=a.unaryExpr([shift](double v){return std::scalbn(v,shift);});
        calls=0;auto r=pivoted_cholesky(b.diagonal(),dense_column(b,calls),exact_options(4));
        check(r.complete() && r.pivots==base.pivots && r.factor_exponent==base.factor_exponent+shift/2 &&
              (r.normalized_factor.array()==base.normalized_factor.array()).all(),"exact common even scale congruence");
        check(r.relative_spectral_error_upper_estimate==0. && calls==2,"scale exact-zero residual target");
        verify_direct(b,r);
    }
    Matrix b(1,1); b(0,0)=eta; calls=0;
    auto r=pivoted_cholesky(b.diagonal(),dense_column(b,calls),exact_options(1));
    check(r.complete() && r.factor_exponent==-537 && r.normalized_factor(0,0)==1. && calls==1,"minsub diagonal scale");
    b(0,0)=largest; calls=0;
    auto o=exact_options(1); o.maximum_relative_spectral_error=1e-8;
    r=pivoted_cholesky(b.diagonal(),dense_column(b,calls),o);
    check(r.complete() && r.factor_exponent==511 && r.normalized_factor.allFinite() && calls==1,"max finite diagonal scale");
    verify_direct(b,r);

    b(0,0)=2.; calls=0;
    r=pivoted_cholesky(b.diagonal(),dense_column(b,calls),exact_options(1));
    check(!r.complete() && r.verified_prefix && r.pivots==std::vector<Index>{0} &&
          r.scaled_signed_residual_trace<0. && r.negative_residual_diagonals==1 &&
          r.conditional_error_estimate_available && r.relative_spectral_error_upper_estimate>0.,
          "represented sqrt two negative trace not zero target");
    calls=0;r=pivoted_cholesky(b.diagonal(),dense_column(b,calls),o);
    check(r.complete() && r.relative_spectral_error_upper_estimate<=1e-8 &&
          r.scaled_spectral_error_upper_estimate>=std::abs(r.scaled_signed_residual_trace),"corrected conditional numerical upper");

    // Exact represented residual after two columns is -eta^2, which rounds
    // to zero as double but is nonzero in the exact signed scaled accumulator.
    b=Matrix::Zero(2,2); b.diagonal()<<1.,eta; b(0,1)=b(1,0)=eta;
    calls=0;r=pivoted_cholesky(b.diagonal(),dense_column(b,calls),exact_options(2));
    check(r.pivots==std::vector<Index>({0,1}) && calls==2 && !r.complete(),"sub-minsub represented square tail is nonzero");
    check(r.negative_residual_diagonals==1 && r.residual_diagonal_underflows==1 && r.residual_trace_underflowed,
          "exact negative sub-minsub sign and trace diagnostics");
    check(!r.conditional_error_estimate_available || r.relative_spectral_error_upper_estimate>0.,
          "no false zero error estimate from range loss");

    b=Matrix::Zero(2,2);b.diagonal()<<std::scalbn(1.,1000),eta;calls=0;
    r=pivoted_cholesky(b.diagonal(),dense_column(b,calls),exact_options(2));
    check(!r.verified_prefix && calls==0 && r.stop==PivotedCholeskyStop::range_failure && r.normalized_factor.size()==0,
          "nonreversible original diagonal loss rejected before query");
    b(1,1)=b(0,0);b(1,0)=b(0,1)=eta;calls=0;
    r=pivoted_cholesky(b.diagonal(),dense_column(b,calls),exact_options(2));
    check(r.verified_prefix && r.pivots.empty() && calls==1 && r.stop==PivotedCholeskyStop::range_failure,
          "nonreversible queried original entry rejects attempt transactionally");
}

Matrix diagnostic_psd(double v) {
    const double t=std::numeric_limits<double>::denorm_min();
    const double u=std::scalbn(1.,-538);
    Matrix a=Matrix::Zero(3,3);
    a.diagonal()<<1.,1.,t;
    a(0,2)=a(2,0)=u;
    a(1,2)=a(2,1)=v;
    return a;
}
void exact_diagnostic_rounding() {
    // Valid represented PSD: exact Schur r=t-u^2-v^2>0. Adjacent v below,
    // at and above u place r above, at and below half the smallest subnormal.
    // The above-half scaled significand rounds to the same value as half,
    // so using that materialization here would double-round the public result.
    const double t=std::numeric_limits<double>::denorm_min();
    const double u=std::scalbn(1.,-538);
    const double vv[]={std::nextafter(u,0.),u,std::nextafter(u,std::numeric_limits<double>::infinity())};
    const double expected[]={t,0.,0.};
    for(int j=0;j<3;++j) {
        const Matrix a=diagnostic_psd(vv[j]);
        std::size_t calls=0;
        const auto r=pivoted_cholesky(a.diagonal(),dense_column(a,calls),exact_options(2));
        Matrix factor(3,2);factor<<1.,0.,0.,1.,u,vv[j];
        check(r.verified_prefix && r.pivots==std::vector<Index>({0,1}) && calls==2 && r.column_queries==2 &&
              r.factor_exponent==0 && (r.normalized_factor.array()==factor.array()).all(),"diagnostic exact PSD factor path");
        check(r.conditional_error_estimate_available && r.relative_spectral_error_upper_estimate>0. &&
              !r.complete(),"positive exact Schur remainder cannot meet zero target");
        const bool underflow=j!=0;
        check(r.scaled_residual_diagonal(2)==expected[j] && !std::signbit(r.scaled_residual_diagonal(2)) &&
              r.scaled_signed_residual_trace==expected[j] && !std::signbit(r.scaled_signed_residual_trace) &&
              r.negative_residual_diagonals==0 && r.residual_diagonal_underflows==static_cast<std::size_t>(underflow) &&
              r.residual_trace_underflowed==underflow,"single-round exact subnormal diagonal and trace diagnostics");
    }
}
struct RestoreTestRounding {
    int mode=std::fegetround();
    ~RestoreTestRounding() { (void)std::fesetround(mode); }
};
void callback_rounding() {
    RestoreTestRounding restore;
    const int entry=std::fegetround();
    check(entry==FE_TONEAREST,"callback rounding fixture requires nearest mode");
    const double u=std::scalbn(1.,-538);
    const Matrix a=diagnostic_psd(std::nextafter(u,0.));
    std::size_t calls=0;
    const auto first=pivoted_cholesky(a.diagonal(),dense_column(a,calls),exact_options(1));
    check(first.verified_prefix && first.pivots==std::vector<Index>{0} && calls==1 && !first.complete(),
          "rounding mutation fixture first prefix");
    for(int mode:{FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}) {
        if(std::fesetround(mode)!=0) continue; // implementation may not support all modes
        check(std::fesetround(entry)==0,"restore test rounding mode before solver");
        for(int action=0;action<3;++action) {
            calls=0;
            const PSDColumnCallback cb=[&](Index p,Eigen::Ref<Vector> out) {
                ++calls;
                out=a.col(p);
                if(calls==2) {
                    if(std::fesetround(mode)!=0) throw std::runtime_error("rounding mutation setup failed");
                    if(action==1) throw std::runtime_error("callback threw after changing mode");
                    if(action==2) throw std::bad_alloc();
                }
            };
            bool allocation=false;
            PivotedCholeskyResult r;
            try { r=pivoted_cholesky(a.diagonal(),cb,exact_options(2)); }
            catch(const std::bad_alloc&) { allocation=true; }
            check(std::fegetround()==entry && calls==2,"callback persistent rounding mutation restored entry mode");
            if(action==2) check(allocation,"callback allocation failure still propagates after restoration");
            else {
                check(!allocation && r.status==NumericalStatus::numerical_failure &&
                      r.stop==PivotedCholeskyStop::callback_failure && r.column_queries==2 &&
                      r.message.find("rounding mode")!=std::string::npos && !r.complete(),
                      "persistent callback rounding change rejected before candidate arithmetic");
                same_prefix(first,r);
            }
        }
    }
}

void seeded_reference() {
    std::mt19937 rng(20261229);
    std::uniform_int_distribution<int> value(-7,7);
    double maximum_error=0.,maximum_estimate=0.;
    std::size_t accepted=0;
    for(int sample=0;sample<32;++sample) {
        const Index n=4+sample%4,rank=1+sample%3;
        Matrix x(n,rank);
        for(Index i=0;i<n;++i) for(Index j=0;j<rank;++j) x(i,j)=value(rng)/8.;
        // Bounded dyadic data: exact represented Gram arithmetic (small sums).
        const Matrix a=x*x.transpose();
        auto o=exact_options(static_cast<std::size_t>(n));
        o.maximum_relative_spectral_error=1e-7;
        std::size_t calls=0;
        const auto r=pivoted_cholesky(a.diagonal(),dense_column(a,calls),o);
        check(r.complete() && r.conditional_error_estimate_available && calls==r.column_queries &&
              calls==r.pivots.size() && calls<=static_cast<std::size_t>(rank),"seeded low rank conditional target and work");
        verify_direct(a,r);
        const Matrix b=scaled_matrix(a,r.factor_exponent);
        if(b.trace()>0.) {
            const Matrix residual=b-r.normalized_factor*r.normalized_factor.transpose();
            Eigen::SelfAdjointEigenSolver<Matrix> eig(residual,Eigen::EigenvaluesOnly);
            check(eig.info()==Eigen::Success,"seeded independent spectrum");
            maximum_error=std::max(maximum_error,eig.eigenvalues().cwiseAbs().maxCoeff()/b.trace());
            maximum_estimate=std::max(maximum_estimate,r.relative_spectral_error_upper_estimate);
        }
        accepted+=r.pivots.size();
        calls=0;const auto repeat=pivoted_cholesky(a.diagonal(),dense_column(a,calls),o);
        same_prefix(r,repeat);
        check(r.column_queries==repeat.column_queries && r.rank_factor_reduction_terms==repeat.rank_factor_reduction_terms &&
              r.exact_signed_reductions==repeat.exact_signed_reductions,"seeded repeat counters");
    }
    std::cout<<"32 exact-dyadic Gram cases; accepted="<<accepted<<" max measured relative spectral error="
             <<maximum_error<<" max conditional estimate="<<maximum_estimate<<"\n";
}

void invalid_inputs() {
    Vector d=Vector::Ones(2);
    PSDColumnCallback cb=[](Index p,Eigen::Ref<Vector> out){out.setZero();out(p)=1.;};
    auto invalid=[&](const Vector& in,const PSDColumnCallback& callback,const PivotedCholeskyOptions& o) {
        bool threw=false;
        try {(void)pivoted_cholesky(in,callback,o);}catch(const std::invalid_argument&) {threw=true;}
        check(threw,"invalid input must throw");
    };
    auto o=exact_options(2);
    invalid(Vector{},cb,o);invalid(d,PSDColumnCallback{},o);
    d(0)=-1.;invalid(d,cb,o);d(0)=std::numeric_limits<double>::infinity();invalid(d,cb,o);d(0)=1.;
    o.maximum_relative_spectral_error=std::numeric_limits<double>::quiet_NaN();invalid(d,cb,o);
    o=exact_options(2);o.minimum_relative_pivot=1.1;invalid(d,cb,o);
    o=exact_options(2);o.verification_tolerance=0.;invalid(d,cb,o);
    o=exact_options(2);
    const int old=std::fegetround();
    if(std::fesetround(FE_DOWNWARD)==0) {
        bool threw=false;
        try {(void)pivoted_cholesky(d,cb,o);}catch(const std::invalid_argument&) {threw=true;}
        const int restored=std::fesetround(old);
        check(restored==0 && threw,"unsupported rounding mode explicit rejection");
    }
}
} // namespace
int main() {
    exact_examples();
    caps_and_failures();
    range_and_trace();
    exact_diagnostic_rounding();
    callback_rounding();
    seeded_reference();
    invalid_inputs();
    std::cout<<"Pivoted Cholesky focused checks passed\n";
}
