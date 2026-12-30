#include <control_library/sandwich_covariance.hpp>

#include "quadratic_cost_accumulator.hpp"
#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace control_library {
namespace {
using Index=Eigen::Index;
using Sum=detail::QuadraticCostAccumulator;
using Scaled=Sum::Scaled;
constexpr double inf=std::numeric_limits<double>::infinity();
constexpr double eps=std::numeric_limits<double>::epsilon();

Scaled split(double x){int e=0;const double f=std::frexp(x,&e);return {f,e};}
Scaled multiply(Scaled a,Scaled b){if(a.fraction==0.||b.fraction==0.)return {};auto c=split(a.fraction*b.fraction);c.exponent+=a.exponent+b.exponent;return c;}
Scaled divide(Scaled a,Scaled b){if(a.fraction==0.)return {};auto c=split(a.fraction/b.fraction);c.exponent+=a.exponent-b.exponent;return c;}
Scaled square_root(Scaled a){if(a.fraction==0.)return {};if(a.exponent%2!=0){a.fraction*=2.;--a.exponent;}auto c=split(std::sqrt(a.fraction));c.exponent+=a.exponent/2;return c;}
double value(Scaled a){return std::scalbn(a.fraction,a.exponent);}
Scaled shifted(Scaled a,int e){if(a.fraction!=0.)a.exponent+=e;return a;}
std::size_t slot(Index row,Index col,Index rows){return static_cast<std::size_t>(row)+static_cast<std::size_t>(rows)*static_cast<std::size_t>(col);}
void require_entries(Index rows,Index cols,std::size_t cap){
    if(rows<0||cols<0||(cols>0&&static_cast<std::size_t>(rows)>cap/static_cast<std::size_t>(cols)))
        throw std::length_error("Sandwich covariance workspace exceeds entry budget");
}
void add_raw(Sum& sum,double a,double b,double sign=1.){if(a!=0.&&b!=0.)sum.add(Sum::split(a),Sum::split(b),sign,false);}
// Preserve the strict numerical comparison to the exact product of the
// represented maximum and relative tolerance. Correct rounding of that
// product can alias a slightly greater represented norm or singular value.
// Away from equality (and on the ordinary full-rank path) keep the existing
// vectorized count. A true exact tie or zero value remains excluded.
Index represented_rank(const Vector& spectrum,double maximum,double tolerance) {
    const double cutoff=tolerance*maximum;
    Index rank=(spectrum.array()>cutoff).count();
    if(rank!=spectrum.size()&&cutoff>0.) {
        const Index ties=(spectrum.array()==cutoff).count();
        if(ties!=0) {
            Sum margin;
            add_raw(margin,cutoff,1.);
            add_raw(margin,tolerance,maximum,-1.);
            if(margin.finish_scaled().fraction>0.)rank+=ties;
        }
    }
    return rank;
}
constexpr int digits=std::numeric_limits<double>::digits;
constexpr int base=3*(std::numeric_limits<double>::min_exponent-digits+1-digits)-1;
constexpr int limit=3*std::numeric_limits<double>::max_exponent+3*std::numeric_limits<std::size_t>::digits+2;
// Sum::add has a fixed exponent domain. Keep represented products within it,
// including enough room for the largest possible number of window terms.
constexpr int pair_low=base+3*digits;
constexpr int pair_high=limit-std::numeric_limits<std::size_t>::digits-32;
bool add_scaled(Sum& sum,Scaled a,Scaled b,double sign=1.) {
    if(a.fraction==0.||b.fraction==0.)return true;
    const int product_exponent=a.exponent+b.exponent;
    if(product_exponent<pair_low||product_exponent>pair_high)return false;
    auto fa=Sum::split(a.fraction),fb=Sum::split(b.fraction);fa.exponent+=a.exponent;fb.exponent+=b.exponent;
    sum.add(fa,fb,sign,false);return true;
}

struct Influence {
    Matrix equilibrated,ordinary; // normalized design and p-by-n normalized influence
    std::vector<int> exponents;
    std::vector<Scaled> disjoint_norm2,exceptional;
    std::vector<bool> replayed;
    bool disjoint{};
    Scaled score_factor(Index row,Index col) const {
        // For orthogonal disjoint columns the normal-energy denominator
        // is constant over *every* score in a column. Preserve the exact
        // represented normalized numerator through rolling windows and the
        // Gram reduction. Rounding each row's quotient first can invent
        // a residual after cancellation, even when the subsequent replay
        // is exact. Apply the common positive denominator to the completed
        // covariance pair instead. Dense factorizations retain their
        // existing computed influence factors.
        if(disjoint)return split(equilibrated(row,col));
        if(!replayed.empty()&&replayed[static_cast<std::size_t>(row)])return exceptional[slot(row,col,equilibrated.rows())];
        return split(ordinary(col,row));
    }
};

// A very small nonzero original design row can have an influence below the
// representable range of an ordinary thin-Q/SVD component. Normalize that
// original row before applying the already computed square-root factors,
// then retain its exponent separately until it is weighted by the residual.
// This does not form normal matrices or refactor the design.
template<class Solver> bool replay_small_rows(Influence& f,SandwichCovarianceResult& out,Solver solve){
    const Index n=f.equilibrated.rows(),p=f.equilibrated.cols();
    for(Index i=0;i<n;++i){
        const double magnitude=f.equilibrated.row(i).cwiseAbs().maxCoeff();
        if(magnitude==0.){f.ordinary.col(i).setZero();continue;}
        if(magnitude>=0x1p-450&&f.ordinary.col(i).cwiseAbs().maxCoeff()>=0x1p-450)continue;
        const int e=std::ilogb(magnitude);Vector rhs(p);
        for(Index j=0;j<p;++j){rhs(j)=std::scalbn(f.equilibrated(i,j),-e);
            if(!std::isfinite(rhs(j))||std::scalbn(rhs(j),e)!=f.equilibrated(i,j))return false;}
        const Vector row=solve(rhs);
        if(!row.allFinite()||row.isZero(0.))return false;
        if(f.replayed.empty()){
            f.replayed.resize(static_cast<std::size_t>(n));
            f.exceptional.resize(static_cast<std::size_t>(n)*static_cast<std::size_t>(p));
        }
        f.replayed[static_cast<std::size_t>(i)]=true;++out.replayed_influence_rows;
        for(Index j=0;j<p;++j)f.exceptional[slot(i,j,n)]=shifted(split(row(j)),e);
    }
    return true;
}

bool prepare(const Matrix& J,const SandwichCovarianceOptions& o,Influence& f,SandwichCovarianceResult& out){
    const Index n=J.rows(),p=J.cols();
    f.equilibrated.resize(n,p);f.exponents.resize(static_cast<std::size_t>(p));
    for(Index j=0;j<p;++j){
        const double m=J.col(j).cwiseAbs().maxCoeff();const int e=m==0.?0:std::ilogb(m);
        f.exponents[static_cast<std::size_t>(j)]=e;
        for(Index i=0;i<n;++i){const double a=std::scalbn(J(i,j),-e);f.equilibrated(i,j)=a;
            if(!std::isfinite(a)||std::scalbn(a,e)!=J(i,j))return false;}
    }
    f.disjoint=true;
    for(Index i=0;i<n&&f.disjoint;++i){Index nonzero=0;for(Index j=0;j<p;++j)if(J(i,j)!=0.&&++nonzero>1){f.disjoint=false;break;}}
    out.disjoint_support=f.disjoint;
    out.effective_relative_rank_tolerance=f.disjoint?o.relative_rank_tolerance:
        std::max(o.relative_rank_tolerance,eps*static_cast<double>(std::max(n,p)));
    if(f.disjoint){
        f.disjoint_norm2.resize(static_cast<std::size_t>(p));Vector norms(p);
        for(Index j=0;j<p;++j){Sum sum;for(Index i=0;i<n;++i)add_raw(sum,f.equilibrated(i,j),f.equilibrated(i,j));
            const auto v=sum.finish_scaled();f.disjoint_norm2[static_cast<std::size_t>(j)]=v;norms(j)=value(square_root(v));}
        out.rank=represented_rank(norms,norms.maxCoeff(),out.effective_relative_rank_tolerance);
        out.rank_available=true;return out.rank==p;
    }
    if(!o.force_svd&&n>=p&&out.effective_relative_rank_tolerance<=1e-12){
        ++out.qr_factorizations;
        Eigen::ColPivHouseholderQR<Matrix> qr(f.equilibrated);
        const Vector d=qr.matrixR().diagonal().cwiseAbs();
        if(qr.rank()==p&&d.maxCoeff()>0.&&d.minCoeff()/d.maxCoeff()>=1e-7){
            const Matrix R=qr.matrixR().topLeftCorner(p,p).template triangularView<Eigen::Upper>();
            const Matrix inverse=R.template triangularView<Eigen::Upper>().solve(Matrix::Identity(p,p));
            // Pivot magnitudes alone are insufficient to screen an ill-
            // conditioned triangular factor. The Frobenius norm bound
            // 1/(||R||_F ||R^-1||_F) is a conservative reciprocal-condition
            // estimate. Stay far from the requested numerical rank boundary.
            const double bound=1./R.stableNorm()/inverse.stableNorm();
            if(inverse.allFinite()&&std::isfinite(bound)&&bound>=std::max(1e-7,64.*out.effective_relative_rank_tolerance)){
                const Matrix Q=qr.householderQ()*Matrix::Identity(n,p);
                f.ordinary=qr.colsPermutation()*R.template triangularView<Eigen::Upper>().solve(Q.transpose());
                if(f.ordinary.allFinite()){
                    out.rank=p;out.rank_available=true;
                    const auto solve=[&](const Vector& row){
                        const Vector rhs=qr.colsPermutation().transpose()*row;
                        const Vector z=R.transpose().template triangularView<Eigen::Lower>().solve(rhs);
                        return Vector(qr.colsPermutation()*R.template triangularView<Eigen::Upper>().solve(z));
                    };
                    return replay_small_rows(f,out,solve);
                }
            }
        }
    }
    ++out.svd_factorizations;
    Eigen::JacobiSVD<Matrix> svd(f.equilibrated,Eigen::ComputeThinU|Eigen::ComputeThinV);
    if(svd.info()!=Eigen::Success||!svd.singularValues().allFinite()||!svd.matrixU().allFinite()||!svd.matrixV().allFinite())return false;
    const auto& s=svd.singularValues();
    out.rank=represented_rank(s,s(0),out.effective_relative_rank_tolerance);out.rank_available=true;
    if(out.rank!=p)return false;
    f.ordinary=svd.matrixV()*s.cwiseInverse().asDiagonal()*svd.matrixU().transpose();
    if(!f.ordinary.allFinite())return false;
    const auto solve=[&](const Vector& row){
        Vector z=svd.matrixV().transpose()*row;
        z.array()/=s.array();z.array()/=s.array();return Vector(svd.matrixV()*z);
    };
    return replay_small_rows(f,out,solve);
}

// Decompose an exact represented-score window into nonoverlapping signed
// binary components. Rounding just the leading component of a window can
// discard a tiny tail which becomes visible only after a later covariance
// cancellation. Subtract each leading component from the still-exact sum.
bool window_expansion(const Sum& raw,std::vector<Scaled>& pieces){
    pieces.clear();Sum remaining=raw;
    constexpr std::size_t maximum_pieces=static_cast<std::size_t>((limit-base)/(digits-1)+4);
    for(std::size_t i=0;i<maximum_pieces;++i){
        auto copy=remaining;const auto leading=copy.finish_scaled();
        if(leading.fraction==0.)return true;
        pieces.push_back(leading);
        if(!add_scaled(remaining,leading,split(1.),-1.))return false;
    }
    return false;
}

template<class F> bool replay_pair(const Influence& influence,const Vector& residual,Index width,Index a,Index b,F consume){
    const Index n=residual.size(),count=n+width-1;
    Sum x,y;std::vector<Scaled> xp,yp;
    const auto update=[&](Sum& sum,Index j,Index q){
        if(q<n&&!add_scaled(sum,influence.score_factor(q,j),split(residual(q))))return false;
        if(q>=width&&!add_scaled(sum,influence.score_factor(q-width,j),split(residual(q-width)),-1.))return false;
        return true;
    };
    for(Index q=0;q<count;++q){
        if(!update(x,a,q)||!window_expansion(x,xp))return false;
        if(a!=b&&(!update(y,b,q)||!window_expansion(y,yp)))return false;
        const auto& right=a==b?xp:yp;
        for(const auto u:xp)for(const auto v:right)if(!consume(u,v))return false;
    }
    return true;
}

struct ReplayBudget {
    std::size_t cap,used{};bool exhausted{};
    bool visit(){if(used>=cap){exhausted=true;return false;}++used;return true;}
};

bool exact_gram(const Influence& influence,const Vector& residual,Index width,Index a,Index b,Scaled& result,ReplayBudget& budget){
    int lo=std::numeric_limits<int>::max(),hi=std::numeric_limits<int>::min();
    if(!replay_pair(influence,residual,width,a,b,[&](Scaled x,Scaled y){
        if(!budget.visit())return false;
        const int e=x.exponent+y.exponent;lo=std::min(lo,e);hi=std::max(hi,e);return true;}))return false;
    if(lo>hi){result={};return true;}
    // Shift both signed sums by one common power of two, conserving every
    // exact score-window overlap term before a single rounding. Reject the
    // pair if its exponent span cannot fit the exact accumulation domain.
    const int min_shift=hi-pair_high,max_shift=lo-pair_low;
    if(min_shift>max_shift)return false;
    const int shift=std::min(std::max(0,min_shift),max_shift);
    Sum sum;
    if(!replay_pair(influence,residual,width,a,b,[&](Scaled x,Scaled y){return budget.visit()&&add_scaled(sum,shifted(x,-shift),y);}))return false;
    result=shifted(sum.finish_scaled(),shift);return true;
}

} // namespace

SandwichCovarianceResult estimate_sandwich_covariance(const Matrix& J,const Vector& residual,const SandwichCovarianceOptions& options){
    const Index n=J.rows(),p=J.cols();const auto kind=options.kind;
    const bool hac=kind==SandwichCovarianceKind::bartlett_hac;
    const bool correction=kind==SandwichCovarianceKind::hc1||(hac&&options.hac_degrees_of_freedom_correction);
    if(n<=0||p<=0||residual.size()!=n||!J.allFinite()||!residual.allFinite()||
        (!hac&&kind!=SandwichCovarianceKind::hc0&&kind!=SandwichCovarianceKind::hc1)||
        (!hac&&(options.maximum_lag!=0||options.hac_degrees_of_freedom_correction))||
        options.maximum_lag>=static_cast<std::size_t>(n)||(correction&&n<=p)||
        !std::isfinite(options.relative_rank_tolerance)||options.relative_rank_tolerance<0.||options.relative_rank_tolerance>=1.||
        options.maximum_workspace_entries==0)
        throw std::invalid_argument("Invalid residual sandwich covariance inputs or options");
    if(options.maximum_lag>static_cast<std::size_t>(std::numeric_limits<Index>::max()-n))
        throw std::length_error("Sandwich window count outside index range");
    const Index lag=static_cast<Index>(options.maximum_lag),width=lag+1,count=n+lag;
    require_entries(n,p,options.maximum_workspace_entries);require_entries(p,p,options.maximum_workspace_entries);
    require_entries(count,p,options.maximum_workspace_entries);
    SandwichCovarianceResult out;out.score_windows=static_cast<std::size_t>(count);
    if(correction)out.degrees_of_freedom_factor=static_cast<double>(n)/static_cast<double>(n-p);
    Influence influence;
    if(!prepare(J,options,influence,out)){
        out.message=out.rank_available&&out.rank<p?"Sandwich covariance requires resolved full numerical column rank":
            "Column equilibration or influence factorization unresolved";return out;}
    std::vector<Scaled> windows(static_cast<std::size_t>(count)*static_cast<std::size_t>(p));
    std::vector<int> max_exponent(static_cast<std::size_t>(p),std::numeric_limits<int>::min());
    std::vector<Sum> sums(static_cast<std::size_t>(p));
    // Zero-padded sliding score windows. An observation enters and leaves
    // exactly once. Copy each exact running sum before finishing because
    // finish_scaled mutates the positive/negative magnitude arrays.
    for(Index q=0;q<count;++q)for(Index j=0;j<p;++j){
        auto& sum=sums[static_cast<std::size_t>(j)];
        if(q<n&&!add_scaled(sum,influence.score_factor(q,j),split(residual(q)))){out.message="Score product outside exact window range";return out;}
        if(q>=width&&!add_scaled(sum,influence.score_factor(q-width,j),split(residual(q-width)),-1.)){out.message="Score removal outside exact window range";return out;}
        auto copy=sum;const auto v=copy.finish_scaled();windows[slot(q,j,count)]=v;
        if(v.fraction!=0.)max_exponent[static_cast<std::size_t>(j)]=std::max(max_exponent[static_cast<std::size_t>(j)],v.exponent);
    }
    Matrix gram,forward;
    std::vector<bool> exact_columns(static_cast<std::size_t>(p),false);
    for(auto& e:max_exponent)if(e==std::numeric_limits<int>::min())e=0;
    if(options.use_guarded_gram){
        Matrix normal(count,p);
        for(Index j=0;j<p;++j)for(Index i=0;i<count;++i){
            const auto a=windows[slot(i,j,count)];const int e=max_exponent[static_cast<std::size_t>(j)];
            normal(i,j)=std::scalbn(a.fraction,a.exponent-e);
            if(a.fraction!=0.&&std::scalbn(normal(i,j),e-a.exponent)!=a.fraction)exact_columns[static_cast<std::size_t>(j)]=true;
        }
        gram.noalias()=normal.transpose()*normal;
        forward.noalias()=normal.cwiseAbs().transpose()*normal.cwiseAbs();
    }
    const double nan=std::numeric_limits<double>::quiet_NaN();
    out.covariance=Matrix::Constant(p,p,nan);out.covariance_fractions=Matrix::Constant(p,p,nan);
    out.covariance_exponents=Eigen::Matrix<int,Eigen::Dynamic,Eigen::Dynamic>::Zero(p,p);
    out.standard_errors=Vector::Constant(p,nan);out.log_standard_errors=Vector::Constant(p,nan);
    bool covariance_representable=true,standard_errors_representable=true;
    const double guard=64.*eps*(static_cast<double>(count)+4.);
    ReplayBudget budget{options.maximum_exact_replay_products};
    for(Index a=0;a<p;++a)for(Index b=0;b<=a;++b){
        Scaled v;
        if(options.use_guarded_gram&&!exact_columns[static_cast<std::size_t>(a)]&&!exact_columns[static_cast<std::size_t>(b)]&&
            guard<.25&&std::isfinite(gram(a,b))&&std::isfinite(forward(a,b))&&std::isnormal(gram(a,b))&&
            std::abs(gram(a,b))>guard*forward(a,b)){
            v=shifted(split(gram(a,b)),max_exponent[static_cast<std::size_t>(a)]+max_exponent[static_cast<std::size_t>(b)]);
            ++out.guarded_gram_pairs;
        }else{
            ++out.exact_gram_pairs;
            bool overlap=false;
            for(Index q=0;q<count&&!overlap;++q)overlap=windows[slot(q,a,count)].fraction!=0.&&windows[slot(q,b,count)].fraction!=0.;
            if(overlap&&!exact_gram(influence,residual,width,a,b,v,budget)){
                out.exact_replay_products=budget.used;
                if(budget.exhausted){out.status=NumericalStatus::max_iterations;out.message="Exact covariance replay product budget exhausted";}
                else out.message="Covariance pair exceeds exact cancellation exponent span";
                return out;
            }
            out.exact_replay_products=budget.used;
        }
        v=divide(v,split(static_cast<double>(width)));
        if(influence.disjoint) {
            // Column norms were computed in equilibrated coordinates.
            // Their shared product is applied once, after all signed
            // score-window overlap terms have been reduced.
            v=divide(v,multiply(influence.disjoint_norm2[static_cast<std::size_t>(a)],
                                influence.disjoint_norm2[static_cast<std::size_t>(b)]));
        }
        if(correction)v=divide(multiply(v,split(static_cast<double>(n))),split(static_cast<double>(n-p)));
        v=shifted(v,-influence.exponents[static_cast<std::size_t>(a)]-influence.exponents[static_cast<std::size_t>(b)]);
        const double c=value(v);
        out.covariance(a,b)=out.covariance(b,a)=c;
        out.covariance_fractions(a,b)=out.covariance_fractions(b,a)=v.fraction;
        out.covariance_exponents(a,b)=out.covariance_exponents(b,a)=v.exponent;
        covariance_representable&=std::isfinite(c)&&(v.fraction==0.||c!=0.);
        if(a==b){
            if(v.fraction<0.){out.message="Negative computed covariance diagonal";return out;}
            const auto s=square_root(v);const double se=value(s);
            out.standard_errors(a)=se;
            out.log_standard_errors(a)=s.fraction==0.?-inf:std::log(s.fraction)+s.exponent*std::log(2.);
            standard_errors_representable&=std::isfinite(se)&&(s.fraction==0.||se!=0.);
        }
    }
    out.covariance_representable=covariance_representable;out.standard_errors_representable=standard_errors_representable;
    out.status=NumericalStatus::success;return out;
}

} // namespace control_library
