#include <control_library/nonnegative_matrix_factorization.hpp>
#include "quadratic_cost_accumulator.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace control_library {
namespace {
using Index=Eigen::Index;
using Sum=detail::QuadraticCostAccumulator;
using Scaled=Sum::Scaled;
using Row=Eigen::RowVectorXd;
constexpr double eps=std::numeric_limits<double>::epsilon();
constexpr double inf=std::numeric_limits<double>::infinity();
Scaled split(double x){int e=0;const double f=std::frexp(x,&e);return {f,e};}
Scaled shift(Scaled a,int e){if(a.fraction!=0.)a.exponent+=e;return a;}
Scaled product(Scaled a,Scaled b){return shift(split(a.fraction*b.fraction),a.exponent+b.exponent);}
Scaled divide(Scaled a,Scaled b){return shift(split(a.fraction/b.fraction),a.exponent-b.exponent);}
double value(Scaled a){return std::scalbn(a.fraction,a.exponent);}
void raw(Sum& s,double a,double b,double c=1.){
    if(a!=0.&&b!=0.&&c!=0.)s.add(Sum::split(a),Sum::split(b),c,false);
}
bool represent(Scaled a,double& out){
    out=value(a);return std::isfinite(out)&&(a.fraction==0.||out!=0.);
}
// A normal direct product or quotient has the same binary significand
// rounding as the split-exponent route. Exceptional scale conversions
// still use the original guarded representation checks.
bool checked_divide(double a,double b,double& out){
    const double v=a/b;
    if(a==0.||std::isnormal(v)){out=v;return true;}
    return represent(divide(split(a),split(b)),out);
}
bool checked_product(double a,double b,double& out){
    const double v=a*b;
    if(a==0.||b==0.||std::isnormal(v)){out=v;return true;}
    return represent(product(split(a),split(b)),out);
}
template<class Derived> double norm(const Eigen::MatrixBase<Derived>& x){
    const double s=x.squaredNorm();return std::isnormal(s)||x.size()==0?std::sqrt(s):x.stableNorm();
}
bool take(std::size_t& total,std::size_t cap,Index rows,Index cols){
    if(rows<0||cols<0||total>cap)return false;
    if(cols!=0&&static_cast<std::size_t>(rows)>(cap-total)/static_cast<std::size_t>(cols))return false;
    total+=static_cast<std::size_t>(rows)*static_cast<std::size_t>(cols);return true;
}
bool nonnegative(const Matrix& x){return x.allFinite()&&(x.array()>=0.).all();}
struct Factors {Matrix w,h;};
struct Residual {Matrix fit,r;double magnitude{};};
bool initialize(const Matrix& data,const Matrix& left,const Matrix& right,
                Matrix& b,Factors& f,int& exponent){
    exponent=split(data.maxCoeff()).exponent;
    b.resize(data.rows(),data.cols());
    for(Index j=0;j<data.cols();++j)for(Index i=0;i<data.rows();++i){
        if(!represent(shift(split(data(i,j)),-exponent),b(i,j)))return false;
        // A nonzero subnormal conversion may round without vanishing.
        // Require an exact common binary data scale, rather than silently
        // fitting a different weak original datum.
        if(b(i,j)!=0.&&!std::isnormal(b(i,j))&&std::scalbn(b(i,j),exponent)!=data(i,j))return false;
    }
    f.w=left;f.h=right;
    for(Index l=0;l<left.cols();++l){
        const double a=left.col(l).maxCoeff();
        if(a==0.){
            // A zero left column contributes nothing. Retain the shape of
            // any right direction in unit-maximum coordinates so that a
            // subsequent left block can reactivate it.
            const double h=right.row(l).maxCoeff();
            if(h==0.)continue;
            for(Index j=0;j<right.cols();++j)
                if(!checked_divide(right(l,j),h,f.h(l,j)))return false;
            continue;
        }
        for(Index i=0;i<left.rows();++i)
            if(!checked_divide(left(i,l),a,f.w(i,l)))return false;
        for(Index j=0;j<right.cols();++j)
            if(!represent(shift(product(split(right(l,j)),split(a)),-exponent),f.h(l,j)))return false;
    }
    return true;
}
bool refresh(const Matrix& b,const Factors& f,Residual& r,NonnegativeMatrixFactorizationResult& report){
    ++report.full_residual_evaluations;
    r.fit.noalias()=f.w*f.h;
    if(!r.fit.allFinite())return false;
    r.r=b-r.fit;
    const double allowance=32.*eps*(static_cast<double>(f.w.cols())+8.);
    for(Index j=0;j<b.cols();++j)for(Index i=0;i<b.rows();++i){
        const double a=b(i,j),v=r.fit(i,j),d=r.r(i,j),peak=std::max(a,v);
        if(std::isnormal(d)&&std::isnormal(peak)&&std::abs(d)>allowance*peak)continue;
        if(a==0.&&v==0.&&((f.w.row(i).array()==0.)||(f.h.col(j).transpose().array()==0.)).all())continue;
        Sum sum;raw(sum,a,1.);
        for(Index l=0;l<f.w.cols();++l)raw(sum,f.w(i,l),f.h(l,j),-1.);
        auto c=sum;const auto exact=c.finish_scaled();
        const double x=sum.finish();
        if(!std::isfinite(x)||(exact.fraction!=0.&&x==0.))return false;
        // A zero datum and rounded-zero fitted entry can still have a
        // nonzero original product after summing subnormal terms. Retain
        // its already recovered magnitude so the KKT scale cannot skip
        // a genuinely nonzero target row or column.
        if(a==0.&&v==0.&&x<0.)r.fit(i,j)=-x;
        r.r(i,j)=x;++report.exact_residual_entries;
    }
    r.magnitude=norm(r.r);
    return std::isfinite(r.magnitude);
}
double factor_bound(const Factors& f){return f.h.rowwise().maxCoeff().sum();}
double gamma(Index rows,Index cols,Index rank){
    return 32.*eps*(static_cast<double>(rows)+static_cast<double>(cols)+
        2.*static_cast<double>(rank)+8.);
}
bool exact_block(const Matrix& b,const Factors& f,Index l,Index target,const Vector& d,
                 bool right,double den,double& answer){
    Sum s;
    if(right){
        for(Index i=0;i<b.rows();++i){
            raw(s,d(i),b(i,target));
            for(Index t=0;t<f.w.cols();++t)if(t!=l)raw(s,d(i),f.w(i,t),-f.h(t,target));
        }
    }else{
        for(Index j=0;j<b.cols();++j){
            raw(s,d(j),b(target,j));
            for(Index t=0;t<f.w.cols();++t)if(t!=l)raw(s,d(j),f.h(t,j),-f.w(target,t));
        }
    }
    const auto a=s.finish_scaled();
    if(a.fraction<=0.){answer=0.;return true;}
    return represent(divide(a,split(den)),answer);
}
bool block_values(const Matrix& b,const Factors& f,Index l,const Vector& d,const Vector& old,
                  const Vector& step,bool right,double den,double history,bool force_exact,Vector& next,
                  NonnegativeMatrixFactorizationResult& report){
    next=old+step;
    const double allowance=gamma(b.rows(),b.cols(),f.w.cols());
    const double envelope=(1.+history)*d.sum()/den;
    double exact_den=0.;
    for(Index j=0;j<next.size();++j){
        // Update arithmetic includes the original product and every cached
        // rank-one correction since the last rebuild. Historical factor
        // magnitudes are retained even after a huge component disappears.
        const double bound=allowance*(std::abs(old(j))+std::abs(step(j))+envelope);
        const double x=next(j);
        if(!force_exact&&std::isfinite(x)&&std::isfinite(bound)&&std::isnormal(x)&&std::abs(x)>bound){
            next(j)=std::max(0.,x);continue;
        }
        if(right?b.col(j).isZero(0.):b.row(j).isZero(0.)){next(j)=0.;continue;}
        if(exact_den==0.){Sum dd;for(Index i=0;i<d.size();++i)raw(dd,d(i),d(i));exact_den=dd.finish();}
        if(!(exact_den>0.)||!std::isfinite(exact_den)||!exact_block(b,f,l,j,d,right,exact_den,next(j)))return false;
        ++report.exact_block_entries;
    }
    return next.allFinite()&&(next.array()>=0.).all();
}
bool update_right(const Matrix& b,Factors& f,Residual& r,Index l,double history,bool force_exact,
                  NonnegativeMatrixFactorizationResult& report){
    ++report.block_updates;
    const Vector d=f.w.col(l);const double den=d.squaredNorm();
    if(den==0.)return true;
    const Vector old=f.h.row(l).transpose(),step=r.r.transpose()*d/den;
    Vector next;
    if(!block_values(b,f,l,d,old,step,true,den,history,force_exact,next,report))return false;
    f.h.row(l)=next.transpose();
    r.r.noalias()-=d*(next-old).transpose();
    return true;
}
bool direction(const Row& h,Vector& d,double& peak){
    peak=h.maxCoeff();d.resize(h.size());
    if(peak==0.){d.setZero();return true;}
    for(Index j=0;j<h.size();++j)if(!checked_divide(h(j),peak,d(j)))return false;
    return true;
}
bool update_left(const Matrix& b,Factors& f,Residual& r,Index l,double history,bool force_exact,
                 NonnegativeMatrixFactorizationResult& report){
    ++report.block_updates;
    const Row oldh=f.h.row(l);const Vector oldw=f.w.col(l);
    Vector d;double peak{};
    if(!direction(oldh,d,peak))return false;
    if(peak==0.)return true;
    const double den=d.squaredNorm();Vector old(oldw.size());
    for(Index i=0;i<old.size();++i)
        if(!checked_product(oldw(i),peak,old(i)))return false;
    const Vector step=r.r*d/den;Vector next;
    if(!block_values(b,f,l,d,old,step,false,den,history,force_exact,next,report))return false;
    const double scale=next.maxCoeff();
    if(scale==0.){
        f.w.col(l).setZero();f.h.row(l)=d.transpose();
    }else{
        for(Index i=0;i<next.size();++i)
            if(!checked_divide(next(i),scale,f.w(i,l)))return false;
        for(Index j=0;j<d.size();++j)
            if(!checked_product(d(j),scale,f.h(l,j)))return false;
    }
    // Use the actually stored normalized factor pair so future updates
    // see its represented product rather than an ideal rescaling.
    r.r.noalias()+=oldw*oldh;
    r.r.noalias()-=f.w.col(l)*f.h.row(l);
    return true;
}
bool exact_gradient(const Matrix& b,const Factors& f,const Vector& d,Index target,
                    bool right,double scale,double den,double& result){
    Sum s;
    if(right){
        for(Index i=0;i<b.rows();++i){
            raw(s,d(i),b(i,target));
            for(Index l=0;l<f.w.cols();++l)raw(s,d(i),f.w(i,l),-f.h(l,target));
        }
    }else{
        for(Index j=0;j<b.cols();++j){
            raw(s,d(j),b(target,j));
            for(Index l=0;l<f.w.cols();++l)raw(s,d(j),f.h(l,j),-f.w(target,l));
        }
    }
    const auto a=divide(divide(s.finish_scaled(),split(scale)),split(den));
    result=value(a);return std::isfinite(result);
}
struct Check {double left{},right{};bool resolved{true},stationary{true};};
Check check(const Matrix& b,const Factors& f,const Residual& r,double tol,
            NonnegativeMatrixFactorizationResult& report){
    Check c;Matrix col=r.r,row=r.r;
    const Vector col_scale=b.cwiseMax(r.fit).colwise().maxCoeff().transpose();
    const Vector row_scale=b.cwiseMax(r.fit).rowwise().maxCoeff();
    for(Index j=0;j<b.cols();++j)if(col_scale(j)!=0.){
        if(std::isnormal(col_scale(j)))col.col(j)/=col_scale(j);
        else for(Index i=0;i<b.rows();++i)col(i,j)/=col_scale(j);
    }
    Vector row_divisors=row_scale;
    bool ordinary_rows=true;
    for(Index i=0;i<b.rows();++i){
        if(row_divisors(i)==0.)row_divisors(i)=1.;
        else if(!std::isnormal(row_divisors(i)))ordinary_rows=false;
    }
    if(ordinary_rows)row.array().colwise()/=row_divisors.array();
    else for(Index i=0;i<b.rows();++i)if(row_scale(i)!=0.)
        for(Index j=0;j<b.cols();++j)row(i,j)/=row_scale(i);
    const double allowance=gamma(b.rows(),b.cols(),f.w.cols());
    Matrix hdir(f.h.rows(),f.h.cols());
    for(Index l=0;l<f.h.rows();++l){
        Vector d;double peak{};
        if(!direction(f.h.row(l),d,peak)){c.resolved=false;return c;}
        hdir.row(l)=d.transpose();
    }
    const Matrix gr=f.w.transpose()*col,gl=row*hdir.transpose();
    if(!gr.allFinite()||!gl.allFinite()){c.resolved=false;return c;}
    auto inspect=[&](const Vector& d,const Vector& scales,Index target,double raw_gradient,
                     double den,double bound,bool active,bool right,double& maximum){
        const double scale=scales(target);
        if(scale==0.||den==0.)return true;
        double g=raw_gradient/den;
        auto violation=[&](double v){return active?std::abs(v):std::max(0.,v);};
        double v=violation(g);
        // Only boundary-ambiguous decisions require exact original H/W
        // gradient reductions. A safe ordinary margin avoids doing an
        // expensive exact dot merely because a converged gradient is tiny.
        if(std::abs(v-tol)<=bound){
            if(!exact_gradient(b,f,d,target,right,scale,den,g))return false;
            v=violation(g);++report.exact_stationarity_entries;
        }
        maximum=std::max(maximum,v);
        if(v>tol)c.stationary=false;
        return std::isfinite(v);
    };
    for(Index l=0;l<f.w.cols();++l){
        const Vector w=f.w.col(l),h=hdir.row(l).transpose();
        const double wn=norm(w),hn=norm(h);
        const double wb=wn==0.?0.:allowance*w.sum()/wn,hb=hn==0.?0.:allowance*h.sum()/hn;
        for(Index j=0;j<b.cols();++j)
            if(!inspect(w,col_scale,j,gr(l,j),wn,wb,f.h(l,j)>0.,true,c.right)){
                c.resolved=false;return c;
            }
        for(Index i=0;i<b.rows();++i)
            if(!inspect(h,row_scale,i,gl(i,l),hn,hb,f.w(i,l)>0.,false,c.left)){
                c.resolved=false;return c;
            }
    }
    return c;
}
double exact_norm(Scaled energy){
    if(energy.fraction==0.)return 0.;
    const bool odd=energy.exponent%2!=0;
    return value(shift(split(std::sqrt(odd?2.*energy.fraction:energy.fraction)),
                     (energy.exponent-static_cast<int>(odd))/2));
}
bool nonincrease(Residual& previous,Residual& candidate,NonnegativeMatrixFactorizationResult& report,bool& near_tie){
    const double scale=std::max(previous.magnitude,candidate.magnitude);
    const double error=32.*eps*(static_cast<double>(previous.r.size())+8.)*scale;
    near_tie=std::abs(previous.magnitude-candidate.magnitude)<=error;
    if(!near_tie)return candidate.magnitude<previous.magnitude;
    // Near a plateau, separately rounded norms can reverse a real
    // decrease or hide an increase. Compare original represented
    // residual squares in one exact signed binary reduction.
    Sum delta,old_energy,new_energy;
    for(Index j=0;j<previous.r.cols();++j)for(Index i=0;i<previous.r.rows();++i){
        const double a=previous.r(i,j),b=candidate.r(i,j);
        raw(delta,b,b);raw(delta,a,a,-1.);raw(old_energy,a,a);raw(new_energy,b,b);
    }
    const double sign=delta.finish_scaled().fraction;
    previous.magnitude=exact_norm(old_energy.finish_scaled());
    candidate.magnitude=exact_norm(new_energy.finish_scaled());
    ++report.exact_objective_comparisons;
    if(report.accepted_sweeps==0)report.initial_residual_norm=previous.magnitude;
    return sign<=0.;
}
void publish(const Matrix& b,const Factors& f,const Residual& r,const Check& c,
             NonnegativeMatrixFactorizationResult& report){
    report.left=f.w;report.scaled_right=f.h;report.residual_norm=r.magnitude;
    const double n=norm(b);report.relative_residual=n==0.?(r.magnitude==0.?0.:inf):r.magnitude/n;
    report.left_stationarity=c.left;report.right_stationarity=c.right;
    report.right=f.h;report.right_available=true;report.zero_components=0;
    for(Index l=0;l<f.w.cols();++l){
        if(f.w.col(l).isZero(0.)||f.h.row(l).isZero(0.))++report.zero_components;
        for(Index j=0;j<f.h.cols();++j){
            if(!represent(shift(split(f.h(l,j)),report.data_exponent),report.right(l,j)))
                report.right_available=false;
        }
    }
    if(!report.right_available)report.right.resize(0,0);
}
} // namespace

NonnegativeMatrixFactorizationResult fit_nonnegative_matrix_factorization(
    const Matrix& data,const Matrix& initial_left,const Matrix& initial_right,
    const NonnegativeMatrixFactorizationOptions& o){
    const Index m=data.rows(),n=data.cols(),k=initial_left.cols();
    if(m<=0||n<=0||k<=0||initial_left.rows()!=m||initial_right.rows()!=k||initial_right.cols()!=n||
       !nonnegative(data)||!nonnegative(initial_left)||!nonnegative(initial_right)||
       !(o.stationarity_tolerance>0.&&o.stationarity_tolerance<1.))
        throw std::invalid_argument("Invalid nonnegative matrix factorization data, initialization or tolerance");
    NonnegativeMatrixFactorizationResult report;
    const auto cap=o.maximum_workspace_entries;std::size_t entries=0;
    for(int i=0;i<8;++i)if(!take(entries,cap,m,n))throw std::length_error("NMF tracked matrix workspace exceeded");
    for(int i=0;i<8;++i)
        if(!take(entries,cap,m,k)||!take(entries,cap,k,n))throw std::length_error("NMF factor workspace exceeded");
    if(!take(entries,cap,m,12)||!take(entries,cap,n,12)||!take(entries,cap,k,4))
        throw std::length_error("NMF diagnostic workspace exceeded");
    report.tracked_workspace_entries=entries;
    auto stop=[&](NumericalStatus status,const char* why){report.status=status;report.message=why;return std::move(report);};
    Matrix b;Factors f;Residual current;
    if(!initialize(data,initial_left,initial_right,b,f,report.data_exponent)||!refresh(b,f,current,report))
        return stop(NumericalStatus::numerical_failure,"Initial normalized factors or residual outside numerical range");
    report.initial_residual_norm=current.magnitude;
    auto c=check(b,f,current,o.stationarity_tolerance,report);
    if(!c.resolved)return stop(NumericalStatus::numerical_failure,"Initial projected KKT check unresolved");
    auto finish=[&](NumericalStatus status,const char* why){
        publish(b,f,current,c,report);return stop(status,why);
    };
    if(c.stationary)return finish(NumericalStatus::success,"Initial factors satisfy local projected stationarity");
    const auto rank=static_cast<std::size_t>(k);
    if(rank>std::numeric_limits<std::size_t>::max()/2)
        return finish(NumericalStatus::max_iterations,"Whole-sweep block budget unavailable");
    const auto sweep_work=2*rank;
    bool force_exact=false;
    for(std::size_t sweep=0;sweep<o.maximum_sweeps;++sweep){
        if(sweep_work>o.maximum_block_updates-report.block_updates)
            return finish(NumericalStatus::max_iterations,"Whole-sweep block budget exhausted");
        ++report.attempted_sweeps;
        Factors trial=f;Residual work=current;bool resolved=true;
        double history=factor_bound(trial);
        auto after=[&](bool last){
            if(!o.refresh_each_block&&!last){
                history=std::max(history,factor_bound(trial));
                // After a finite original rebuild the magnitude of the
                // cached residual is bounded by the data peak plus the
                // old product and at most two product corrections per
                // block. Since normalized W has maximum one, each
                // contribution is bounded by the retained H peak sum.
                // With this conservative range margin there is no need
                // to reread the entire residual for a finiteness scan.
                const double safe=std::numeric_limits<double>::max()/
                    (8.*(static_cast<double>(k)+1.));
                if(std::isfinite(history)&&history<=safe)return true;
                if(work.r.allFinite())return true;
            }
            if(!refresh(b,trial,work,report))return false;
            history=factor_bound(trial);return true;
        };
        for(Index l=0;l<k&&resolved;++l)
            resolved=update_right(b,trial,work,l,history,force_exact,report)&&after(l==k-1);
        for(Index l=0;l<k&&resolved;++l)
            resolved=update_left(b,trial,work,l,history,force_exact,report)&&after(l==k-1);
        if(!resolved)return finish(NumericalStatus::numerical_failure,"A trial component update or residual rebuild was unresolved; previous sweep retained");
        bool near_tie=false;
        if(!nonincrease(current,work,report,near_tie)){
            // At a represented objective plateau, one additional full
            // sweep may use original exact block numerators. It consumes
            // the same sweep and block limits; no tolerance is relaxed.
            if(near_tie&&!force_exact&&sweep+1<o.maximum_sweeps&&
               sweep_work<=o.maximum_block_updates-report.block_updates){
                force_exact=true;++report.exact_sweep_retries;continue;
            }
            return finish(NumericalStatus::tolerance_not_met,"Recomputed residual increased; previous sweep retained");
        }
        force_exact=false;
        auto next=check(b,trial,work,o.stationarity_tolerance,report);
        if(!next.resolved)return finish(NumericalStatus::numerical_failure,"Trial projected KKT check unresolved; previous sweep retained");
        const bool unchanged=(trial.w.array()==f.w.array()).all()&&(trial.h.array()==f.h.array()).all();
        f=std::move(trial);current=std::move(work);c=next;++report.accepted_sweeps;
        if(c.stationary)return finish(NumericalStatus::success,"Verified local nonnegative projected stationarity");
        if(unchanged)return finish(NumericalStatus::tolerance_not_met,"Represented factors stopped changing before projected stationarity");
    }
    return finish(NumericalStatus::max_iterations,"Alternating sweep budget exhausted");
}
} // namespace control_library
