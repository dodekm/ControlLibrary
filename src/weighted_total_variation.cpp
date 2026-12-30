#include <control_library/weighted_total_variation.hpp>
#include "quadratic_cost_accumulator.hpp"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace control_library {
namespace {
using Sum=detail::QuadraticCostAccumulator;
using Scaled=Sum::Scaled;
constexpr std::size_t checkpoint_stride=32;
static_assert(sizeof(double)==8 && std::numeric_limits<double>::is_iec559 &&
              std::numeric_limits<double>::radix==2 && std::numeric_limits<double>::digits==53 &&
              std::numeric_limits<double>::min_exponent==-1021 &&
              std::numeric_limits<double>::max_exponent==1024,
              "Weighted total variation requires IEC 559 binary64");
const auto one=Sum::split(1.);

// Exact binary accumulation and subnormal comparisons require the ordinary
// gradual-underflow domain. Read the actual caller's rounding mode and do
// not force a mode; volatile operands exercise current subnormal arithmetic,
// and object-representation comparisons do not themselves treat denormals
// as zero under a DAZ mode. The arithmetic probe's standard exception flags
// are restored, without altering rounding or nonstandard controls.
bool supported_floating_environment() {
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0) || defined(_M_FP_FAST)
    return false;
#else
    if(std::fegetround()!=FE_TONEAREST)return false;
    std::fexcept_t saved{};
    if(std::fegetexceptflag(&saved,FE_ALL_EXCEPT)!=0)return false;
    volatile double denormal=std::numeric_limits<double>::denorm_min(),one_value=1.;
    volatile double normal=std::numeric_limits<double>::min(),half=.5;
    const double input_denormal=denormal*one_value;
    const double output_denormal=normal*half;
    const double expected_input=std::numeric_limits<double>::denorm_min();
    const double expected_output=0x1p-1023;
    const bool gradual=std::memcmp(&input_denormal,&expected_input,sizeof(double))==0 &&
                       std::memcmp(&output_denormal,&expected_output,sizeof(double))==0;
    const bool restored=std::fesetexceptflag(&saved,FE_ALL_EXCEPT)==0;
    return gradual&&restored&&std::fegetround()==FE_TONEAREST;
#endif
}

double weight(const Vector& w,Eigen::Index i) {return w.size()==0?1.:w(i);}
void scalar(Sum& s,double x,double sign=1.) {
    if(x!=0.)s.add(Sum::split(x),one,sign,false);
}

// Root locations remain in an extended exponent representation even outside
// binary64's physical range. Comparisons of approximate roots are not used
// as certificates. The original-data stationarity check below is decisive.
Scaled ratio(Scaled a,Scaled b) {
    if(a.fraction==0.)return {};
    int e=0;
    const double m=std::frexp(a.fraction/b.fraction,&e);
    return {m,e+a.exponent-b.exponent};
}
int compare(Scaled a,Scaled b) {
    const int sa=(a.fraction>0.)-(a.fraction<0.),sb=(b.fraction>0.)-(b.fraction<0.);
    if(sa!=sb)return (sa>sb)-(sa<sb);
    if(sa==0)return 0;
    if(a.exponent!=b.exponent)return sa*(a.exponent>b.exponent?1:-1);
    return (a.fraction>b.fraction)-(a.fraction<b.fraction);
}
Scaled max_scaled(Scaled a,Scaled b){return compare(a,b)<0?b:a;}
Scaled min_scaled(Scaled a,Scaled b){return compare(a,b)>0?b:a;}
double represented(Scaled a){return std::scalbn(a.fraction,a.exponent);}

struct Checkpoint {Sum negative_weight,negative_moment;};
struct Segment {
    Scaled left{};
    Eigen::Index birth{};
    double constant{};
    bool bounded_left{false};
};
struct Bracket {Scaled lo,hi;};

// Every active derivative piece at stage i is
// sum_{j=birth}^i w_j*(t-(y_j-origin)) + constant.
// Prefix subtraction uses exact dyadic accumulators; hence a tiny positive
// suffix weight is not lost by subtracting two rounded prefix slopes.
// Checkpoints bound the direct tail work without storing a large accumulator
// for every sample or segment.
class Moments {
  public:
    Moments(const Vector& yy,const Vector& ww,Eigen::Index begin,Eigen::Index length,double center)
        : y(yy),w(ww),start(begin),origin(center),
          checkpoints((static_cast<std::size_t>(length)-1)/checkpoint_stride+1) {}

    void advance(Eigen::Index local) {
        const auto i=static_cast<std::size_t>(local);
        if(i%checkpoint_stride==0)
            checkpoints[i/checkpoint_stride]={negative_weight,negative_moment};
        append(total_weight,total_moment,local,1.);
        append(negative_weight,negative_moment,local,-1.);
    }

    bool root(const Segment& piece,double target,Scaled& result) const {
        Sum a=total_weight,b=total_moment;
        const auto checkpoint=static_cast<std::size_t>(piece.birth)/checkpoint_stride;
        const auto& cp=checkpoints[checkpoint];
        if(!a.merge(cp.negative_weight)||!b.merge(cp.negative_moment))return false;
        const auto first=static_cast<Eigen::Index>(checkpoint*checkpoint_stride);
        for(Eigen::Index j=first;j<piece.birth;++j)append(a,b,j,-1.);
        scalar(b,target);scalar(b,piece.constant,-1.);
        const auto denominator=a.finish_scaled();
        if(!(denominator.fraction>0.))return false;
        result=ratio(b.finish_scaled(),denominator);
        return std::isfinite(result.fraction);
    }

  private:
    void append(Sum& sw,Sum& sy,Eigen::Index local,double sign) const {
        const auto i=start+local;
        const auto wf=Sum::split(weight(w,i));
        sw.add(wf,one,sign,false);
        if(y(i)!=0.)sy.add(wf,Sum::split(y(i)),sign,false);
        if(origin!=0.)sy.add(wf,Sum::split(origin),-sign,false);
    }
    const Vector& y;
    const Vector& w;
    Eigen::Index start;
    double origin;
    std::vector<Checkpoint> checkpoints;
    Sum total_weight,total_moment,negative_weight,negative_moment;
};

double origin_for(double lo,double hi) {
    // Center only same-sign narrow runs. This helps keep root distinctions
    // in high-offset data, and avoids catastrophic final cancellation in
    // wide/mixed-sign data. hi/2 cannot overflow.
    if(lo>0.&&lo>=hi/2.)return lo;
    if(hi<0.&&-hi>=-lo/2.)return hi;
    return 0.;
}

bool solve_run(const Vector& y,const Vector& a,const Vector& w,
               Eigen::Index start,Eigen::Index end,WeightedTotalVariationResult& out) {
    const auto count=end-start;
    const double lo=y.segment(start,count).minCoeff(),hi=y.segment(start,count).maxCoeff();
    if(lo==hi) {out.fitted.segment(start,count)=y.segment(start,count);return true;}
    const double origin=origin_for(lo,hi);
    const auto n=static_cast<std::size_t>(count);
    Moments moments(y,w,start,count,origin);
    std::vector<Segment> arena(2*n+1);
    std::vector<Bracket> brackets(n-1);
    // Each clipping step adds at most one segment at each end. Starting in
    // the middle therefore leaves enough capacity without dynamic deque growth.
    std::size_t front=n,back=n;
    arena[front]=Segment{};
    auto eval=[&](const Segment& seg,double t,Scaled& r){
        ++out.root_evaluations;return moments.root(seg,t,r);
    };
    auto lower=[&](double target,Scaled& r){
        while(true){
            if(!eval(arena[front],target,r))return false;
            if(front==back||compare(r,arena[front+1].left)<0)break;
            ++front;++out.discarded_segments;
        }
        // A collapsed or rounded knot can create a small derivative jump.
        // Keep the crossing in its retained interval; no correctness claim
        // is made without the subsequent original-coordinate certificate.
        if(arena[front].bounded_left)r=max_scaled(r,arena[front].left);
        return true;
    };
    auto upper=[&](double target,Scaled& r){
        bool bounded_right=false;Scaled right{};
        while(true){
            if(!eval(arena[back],target,r))return false;
            if(back==front||compare(r,arena[back].left)>0)break;
            right=arena[back].left;bounded_right=true;
            --back;++out.discarded_segments;
        }
        if(bounded_right)r=min_scaled(r,right);
        if(arena[back].bounded_left)r=max_scaled(r,arena[back].left);
        return true;
    };
    for(Eigen::Index local=0;local<count;++local) {
        moments.advance(local);
        Scaled left{},right{};
        if(local+1==count) {
            if(!lower(0.,left))return false;
            for(Eigen::Index k=count;k--!=0;){
                // Wide roots are confined by the data hull, a necessary
                // property of the exact minimizer. Never publish Inf/NaN.
                const double level=std::clamp(origin+represented(left),lo,hi);
                if(!std::isfinite(level))return false;
                out.fitted(start+k)=level;
                if(k!=0){
                    const auto& b=brackets[static_cast<std::size_t>(k-1)];
                    left=min_scaled(b.hi,max_scaled(b.lo,left));
                }
            }
            return true;
        }
        const double edge=a(start+local); // positive: zero edges split runs
        if(!lower(-edge,left)||!upper(edge,right)||compare(left,right)>0)return false;
        brackets[static_cast<std::size_t>(local)]={left,right};
        const Segment low{{},local+1,-edge,false},high{right,local+1,edge,true};
        if(compare(left,right)==0){
            out.discarded_segments+=back-front+1;
            back=front;arena[front]=low;
            arena[++back]=high;
        }else{
            arena[front].left=left;arena[front].bounded_left=true;
            arena[--front]=low;arena[++back]=high;
        }
    }
    return false;
}

// Exact residual terms separately, without forming a potentially overflowing
// or prematurely rounded x-y difference.
void residual(Sum& s,double w,double x,double y,double sign=1.) {
    if(x==y)return;
    const auto f=Sum::split(w);
    if(x!=0.)s.add(f,Sum::split(x),sign,false);
    if(y!=0.)s.add(f,Sum::split(y),-sign,false);
}

bool certify(const Vector& y,const Vector& a,const Vector& w,
             const WeightedTotalVariationOptions& o,WeightedTotalVariationResult& out) {
    const auto& x=out.fitted;
    out.edge_dual.resize(y.size()-1);
    Sum prefix;
    double previous=0.;
    bool pass=true;
    double largest=0.;
    for(Eigen::Index i=0;i<y.size();++i) {
        const double wi=weight(w,i);
        residual(prefix,wi,x(i),y(i));
        double next=0.;
        bool fixed=i+1==y.size();
        if(!fixed) {
            const double edge=a(i);
            if(edge==0.)fixed=true;
            else if(x(i+1)>x(i)){next=edge;fixed=true;}
            else if(x(i+1)<x(i)){next=-edge;fixed=true;}
            else {Sum rounded=prefix;next=std::clamp(rounded.finish(),-edge,edge);}
            out.edge_dual(i)=next;
        }
        // Verify both signs of the original physical inequality exactly.
        // With |u_i|<=a_i and the forced sign on nonzero differences,
        // stationarity is the only remaining KKT requirement.
        const double scale=std::max(std::abs(x(i)),std::abs(y(i)));
        for(double direction:{1.,-1.}) {
            Sum margin;
            residual(margin,wi,x(i),y(i),direction);
            scalar(margin,previous,direction);scalar(margin,next,-direction);
            const auto wf=Sum::split(wi);
            margin.add(wf,Sum::split(o.absolute_observation_tolerance),-1.,false);
            margin.add(wf,Sum::split(scale),-o.relative_observation_tolerance,false);
            if(margin.finish_scaled().fraction>0.)pass=false;
        }
        Sum diagnostic;
        residual(diagnostic,wi,x(i),y(i));
        scalar(diagnostic,previous);scalar(diagnostic,next,-1.);
        int exp=0;
        const Scaled wf{std::frexp(wi,&exp),exp};
        largest=std::max(largest,std::abs(represented(ratio(diagnostic.finish_scaled(),wf))));
        previous=next;
        if(fixed) {prefix=Sum{};scalar(prefix,next);}
    }
    out.maximum_observation_perturbation_estimate=largest;
    return pass;
}

// Independent candidate repair for rounded block constants. The dual at a
// strict jump is fixed by its sign, so exact block moments and endpoint
// dual differences give its stationary value. Accept only if the resulting
// candidate passes a completely fresh certificate (including any new signs).
Vector relevel(const Vector& y,const Vector& a,const Vector& w,const Vector& old) {
    Vector x=old;
    Eigen::Index beg=0;
    double left=0.;
    while(beg<y.size()){
        Eigen::Index end=beg+1;
        while(end<y.size()&&old(end)==old(beg)&&a(end-1)!=0.)++end;
        double right=0.;
        if(end<y.size()){
            if(old(end)>old(end-1))right=a(end-1);
            else if(old(end)<old(end-1))right=-a(end-1);
        }
        Sum moment,sw;
        const double level=old(beg);
        for(Eigen::Index j=beg;j<end;++j){
            const auto f=Sum::split(weight(w,j));
            sw.add(f,one,1.,false);
            residual(moment,weight(w,j),y(j),level);
        }
        scalar(moment,right);scalar(moment,left,-1.);
        const double correction=represented(ratio(moment.finish_scaled(),sw.finish_scaled()));
        const double next=level+correction;
        if(std::isfinite(next))x.segment(beg,end-beg).setConstant(next);
        beg=end;left=right;
    }
    return x;
}

bool workspace_fits(std::size_t n,std::size_t run,std::size_t cap) {
    auto take=[&](std::size_t count,std::size_t bytes){
        if(count>cap/bytes)return false;
        cap-=count*bytes;return true;
    };
    // Two full fit vectors (candidate and repair), one dual. Count the
    // largest single run's temporary payload, conservatively including
    // its workspace during repair, even though the arrays don't coexist.
    if(run>(std::numeric_limits<std::size_t>::max()-1)/2)return false;
    return take(n,3*sizeof(double)) &&
           take(2*run+1,sizeof(Segment)) &&
           take(run,sizeof(Bracket)) &&
           take((run-1)/checkpoint_stride+1,sizeof(Checkpoint));
}
} // namespace

WeightedTotalVariationResult solve_weighted_total_variation(
    const Vector& y,const Vector& a,const Vector& w,const WeightedTotalVariationOptions& o) {
    WeightedTotalVariationResult out;
    if(!supported_floating_environment()){
        out.unsupported_floating_environment=true;return out;
    }
    if(y.size()==0||a.size()!=y.size()-1||(w.size()!=0&&w.size()!=y.size())||
       !y.allFinite()||!a.allFinite()||(a.array()<0.).any()||
       (w.size()!=0&&(!w.allFinite()||(w.array()<=0.).any()))||
       !std::isfinite(o.absolute_observation_tolerance)||o.absolute_observation_tolerance<0.||
       !std::isfinite(o.relative_observation_tolerance)||o.relative_observation_tolerance<0.||
       o.relative_observation_tolerance>=1.)
        throw std::invalid_argument("Invalid weighted total variation problem");
    Eigen::Index longest=1,start=0;
    for(Eigen::Index i=0;i<y.size();++i)
        if(i+1==y.size()||a(i)==0.){longest=std::max(longest,i+1-start);start=i+1;}
    if(!workspace_fits(static_cast<std::size_t>(y.size()),static_cast<std::size_t>(longest),
                       o.maximum_workspace_bytes)){
        out.workspace_limit_reached=true;return out;
    }
    out.fitted.resize(y.size());start=0;
    for(Eigen::Index i=0;i<y.size();++i)
        if(i+1==y.size()||a(i)==0.){
            if(!solve_run(y,a,w,start,i+1,out)){out.fitted.resize(0);return out;}
            start=i+1;
        }
    if(certify(y,a,w,o,out)){out.status=NumericalStatus::success;return out;}
    out.refined_blocks=true;
    const double lo=y.minCoeff(),hi=y.maxCoeff();
    Vector candidate=relevel(y,a,w,out.fitted);
    // Data hull is exact and necessary; preserve the hull of each independent
    // run, including reset edges.
    start=0;
    for(Eigen::Index i=0;i<y.size();++i){
        if(i+1==y.size()||a(i)==0.){
            const auto n=i+1-start;
            const double lower=std::max(lo,y.segment(start,n).minCoeff());
            const double upper=std::min(hi,y.segment(start,n).maxCoeff());
            for(Eigen::Index j=start;j<=i;++j)candidate(j)=std::clamp(candidate(j),lower,upper);
            start=i+1;
        }
    }
    out.fitted.swap(candidate);
    if(certify(y,a,w,o,out)){out.status=NumericalStatus::success;return out;}
    // Retain a finite candidate with feasible dual, explicitly not complete.
    out.status=NumericalStatus::tolerance_not_met;
    return out;
}

} // namespace control_library
