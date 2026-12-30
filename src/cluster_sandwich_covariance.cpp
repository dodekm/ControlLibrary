#include <control_library/cluster_sandwich_covariance.hpp>
#include "quadratic_cost_accumulator.hpp"
#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>
namespace control_library {
namespace {
using Index=Eigen::Index;
using Sum=detail::QuadraticCostAccumulator;
using Scaled=Sum::Scaled;
constexpr double eps=std::numeric_limits<double>::epsilon();
constexpr int digits=std::numeric_limits<double>::digits;
constexpr int base=3*(std::numeric_limits<double>::min_exponent-digits+1-digits)-1;
constexpr int limit=3*std::numeric_limits<double>::max_exponent+3*std::numeric_limits<std::size_t>::digits+2;
constexpr int pair_low=base+3*digits;
constexpr int pair_high=limit-std::numeric_limits<std::size_t>::digits-32;
constexpr std::size_t maximum_pieces=static_cast<std::size_t>((limit-base)/(digits-1)+4);
constexpr double inf=std::numeric_limits<double>::infinity();
Scaled split(double x){int e=0;const double f=std::frexp(x,&e);return {f,e};}
double value(Scaled a){return std::scalbn(a.fraction,a.exponent);}
bool shift(Scaled& a,long long e){
    if(a.fraction==0.)return true;
    const long long z=static_cast<long long>(a.exponent)+e;
    if(z<std::numeric_limits<int>::min()||z>std::numeric_limits<int>::max())return false;
    a.exponent=static_cast<int>(z);return true;
}
bool multiply(Scaled a,Scaled b,Scaled& c){
    if(a.fraction==0.||b.fraction==0.){c={};return true;}
    c=split(a.fraction*b.fraction);return shift(c,static_cast<long long>(a.exponent)+b.exponent);
}
bool divide(Scaled a,Scaled b,Scaled& c){
    if(b.fraction==0.)return false;
    if(a.fraction==0.){c={};return true;}
    c=split(a.fraction/b.fraction);return shift(c,static_cast<long long>(a.exponent)-b.exponent);
}
bool root(Scaled a,Scaled& c){
    if(a.fraction<0.)return false;
    if(a.fraction==0.){c={};return true;}
    if(a.exponent%2!=0){a.fraction*=2.;--a.exponent;}
    c=split(std::sqrt(a.fraction));return shift(c,a.exponent/2);
}
std::size_t checked_entries(std::size_t rows,std::size_t cols,std::size_t cap){
    const auto index_cap=static_cast<std::size_t>(std::numeric_limits<Index>::max());
    if(rows>index_cap||cols>index_cap||(cols!=0&&rows>std::min(cap,index_cap)/cols))
        throw std::length_error("Cluster sandwich workspace entry cap exceeded");
    return rows*cols;
}
// Check the explicitly requested value type before Eigen or the STL attempts
// an impossible byte-size multiplication. This is not a bound on internal
// decomposition allocations or an assurance that valid-sized allocation succeeds.
template<class T> void require_matrix(std::size_t rows,std::size_t cols,std::size_t cap){
    const auto count=checked_entries(rows,cols,cap);
    if(count>std::numeric_limits<std::size_t>::max()/sizeof(T))
        throw std::length_error("Cluster sandwich matrix byte size exceeds addressable range");
}
template<class T> void require_vector(std::size_t count,std::size_t cap){
    checked_entries(count,1,cap);
    if(count>std::numeric_limits<std::size_t>::max()/sizeof(T)||count>std::vector<T>{}.max_size())
        throw std::length_error("Cluster sandwich vector size exceeds addressable range");
}
// Check the exponent domain before passing shifted factors to the shared accumulator.
bool add_scaled(Sum& sum,Scaled a,Scaled b,double sign=1.){
    if(a.fraction==0.||b.fraction==0.)return true;
    const long long e=static_cast<long long>(a.exponent)+b.exponent;
    if(e<pair_low||e>pair_high)return false;
    auto fa=Sum::split(a.fraction),fb=Sum::split(b.fraction);
    const long long ea=static_cast<long long>(fa.exponent)+a.exponent;
    const long long eb=static_cast<long long>(fb.exponent)+b.exponent;
    if(ea<std::numeric_limits<int>::min()||ea>std::numeric_limits<int>::max()||
       eb<std::numeric_limits<int>::min()||eb>std::numeric_limits<int>::max())return false;
    // The accumulator always adds six product words, even if the high
    // words are zero. With unit signed weight its exponent is 1-digits.
    // Verify the exact nonnegative bit offset and every possible word write;
    // pair_high leaves size_t term-count carry bits plus 32 extra bits.
    // Extraction subtractions are bounded by maximum_pieces, also inside
    // that extra margin. The exponent sum itself must be int-representable.
    constexpr long long words=(static_cast<long long>(limit)-base+31)/32;
    const long long exponent_sum=ea+eb;
    const long long weighted=exponent_sum+1-digits;
    const long long offset=weighted-base;
    if(exponent_sum<std::numeric_limits<int>::min()||exponent_sum>std::numeric_limits<int>::max()||
       weighted<std::numeric_limits<int>::min()||weighted>std::numeric_limits<int>::max()||
       offset<0||offset>std::numeric_limits<int>::max()||offset/32+6>words)return false;
    fa.exponent=static_cast<int>(ea);fb.exponent=static_cast<int>(eb);sum.add(fa,fb,sign,false);return true;
}
bool represented_rank(const Vector& spectrum,double maximum,double tolerance,Index& r){
    const double cutoff=maximum*tolerance;
    r=(spectrum.array()>cutoff).count();
    if(r!=spectrum.size()&&cutoff>0.){
        const Index ties=(spectrum.array()==cutoff).count();
        if(ties!=0){Sum margin;
            if(!add_scaled(margin,split(cutoff),split(1.))||
               !add_scaled(margin,split(tolerance),split(maximum),-1.))return false;
            if(margin.finish_scaled().fraction>0.)r+=ties;}
    }
    return true;
}
struct Budget {
    const ClusterSandwichOptions& o;ClusterSandwichResult& out;
    std::size_t live{};bool capped{};
    bool visit(){if(out.exact_products>=o.maximum_exact_products){capped=true;return false;}++out.exact_products;return true;}
    bool component(){if(live>=o.maximum_expansion_components){capped=true;return false;}++live;
        out.peak_expansion_components=std::max(out.peak_expansion_components,live);return true;}
};
// One compact pool per retained table or temporary group. Count actual live
// elements; vector capacity/allocator internals are not a byte-budget claim.
struct Pool {
    explicit Pool(Budget& work):budget(work){}
    Pool(const Pool&)=delete;Pool& operator=(const Pool&)=delete;
    ~Pool(){budget.live-=pieces.size();}
    bool append(Scaled a){
        // Configured component caps remain ordinary budget failure. Also
        // reject an intrinsically impossible dynamic vector size explicitly.
        if(!budget.component())return false;
        if(pieces.size()>=pieces.max_size()||pieces.size()>=std::numeric_limits<std::size_t>::max()/sizeof(Scaled))
            throw std::length_error("Cluster sandwich expansion vector size exceeds addressable range");
        pieces.push_back(a);return true;
    }
    Budget& budget;std::vector<Scaled> pieces;
};
bool expand(Sum& remaining,long long restore,Pool& dest){
    for(std::size_t j=0;j<maximum_pieces;++j){
        auto copy=remaining;const auto leading=copy.finish_scaled();
        if(leading.fraction==0.)return true;
        Scaled v=leading;if(!shift(v,restore)||!dest.append(v))return false;
        if(!add_scaled(remaining,leading,split(1.),-1.))return false;
    }
    return false;
}
// An emitter enumerates only structurally present represented component products,
// identically on both passes. Shift the entire signed reduction, never individual
// terms independently. Restore the shift only after reducing/expanding.
template<class Emit> bool reduce(Emit emit,Budget& budget,Sum& sum,long long& common){
    long long lo=std::numeric_limits<long long>::max(),hi=std::numeric_limits<long long>::min();
    if(!emit([&](Scaled a,Scaled b){if(!budget.visit())return false;
        const long long e=static_cast<long long>(a.exponent)+b.exponent;
        lo=std::min(lo,e);hi=std::max(hi,e);return true;}))return false;
    if(lo>hi){common=0;return true;}
    const long long minimum=hi-pair_high,maximum=lo-pair_low;
    if(minimum>maximum)return false;
    common=std::min(std::max(0LL,minimum),maximum);
    return emit([&](Scaled a,Scaled b){return budget.visit()&&shift(a,-common)&&add_scaled(sum,a,b);});
}
struct Factor {Matrix equilibrated,k;std::vector<int> exponents;std::vector<Scaled> energy;};
bool prepare(const Matrix& j,const ClusterSandwichOptions& o,Factor& f,ClusterSandwichResult& out,Budget& budget){
    const Index n=j.rows(),p=j.cols();f.equilibrated.resize(n,p);f.exponents.resize(static_cast<std::size_t>(p));
    for(Index a=0;a<p;++a){const double m=j.col(a).cwiseAbs().maxCoeff();const int e=m==0.?0:std::ilogb(m);
        f.exponents[static_cast<std::size_t>(a)]=e;
        for(Index i=0;i<n;++i){const double v=std::scalbn(j(i,a),-e);
            if(!std::isfinite(v)||std::scalbn(v,e)!=j(i,a))return false;
            f.equilibrated(i,a)=v;}}
    out.disjoint_support=true;
    for(Index i=0;i<n&&out.disjoint_support;++i){Index nz=0;for(Index a=0;a<p;++a)
        if(j(i,a)!=0.&&++nz>1){out.disjoint_support=false;break;}}
    out.effective_relative_rank_tolerance=out.disjoint_support?o.relative_rank_tolerance:
        std::max(o.relative_rank_tolerance,eps*static_cast<double>(std::max(n,p)));
    if(out.disjoint_support){
        require_vector<Scaled>(static_cast<std::size_t>(p),o.maximum_workspace_entries);
        f.energy.resize(static_cast<std::size_t>(p));Vector norms(p);
        for(Index a=0;a<p;++a){Sum sum;for(Index i=0;i<n;++i){if(!budget.visit())return false;
            const Scaled z=split(f.equilibrated(i,a));if(!add_scaled(sum,z,z))return false;}
            const auto v=sum.finish_scaled();f.energy[static_cast<std::size_t>(a)]=v;
            Scaled q;if(!root(v,q))return false;norms(a)=value(q);}
        if(!norms.allFinite()||!represented_rank(norms,norms.maxCoeff(),out.effective_relative_rank_tolerance,out.rank))return false;
        out.rank_available=true;return out.rank==p;}
    if(!o.force_svd&&n>=p&&out.effective_relative_rank_tolerance<=1e-12){
        ++out.qr_factorizations;Eigen::ColPivHouseholderQR<Matrix> qr(f.equilibrated);
        const Vector d=qr.matrixR().diagonal().cwiseAbs();
        if(qr.rank()==p&&d.maxCoeff()>0.&&d.minCoeff()/d.maxCoeff()>=1e-7){
            const Matrix r=qr.matrixR().topLeftCorner(p,p).template triangularView<Eigen::Upper>();
            const Matrix inverse=r.template triangularView<Eigen::Upper>().solve(Matrix::Identity(p,p));
            const double bound=1./r.stableNorm()/inverse.stableNorm();
            if(inverse.allFinite()&&std::isfinite(bound)&&bound>=std::max(1e-7,64.*out.effective_relative_rank_tolerance)){
                f.k=qr.colsPermutation()*inverse;
                if(f.k.allFinite()){out.rank=p;out.rank_available=true;return true;}}}}
    ++out.svd_factorizations;Eigen::JacobiSVD<Matrix> svd(f.equilibrated,Eigen::ComputeThinV);
    if(svd.info()!=Eigen::Success||!svd.singularValues().allFinite()||!svd.matrixV().allFinite())return false;
    const auto& s=svd.singularValues();
    if(!represented_rank(s,s(0),out.effective_relative_rank_tolerance,out.rank))return false;
    out.rank_available=true;
    if(out.rank!=p)return false;
    f.k=svd.matrixV()*s.cwiseInverse().asDiagonal();return f.k.allFinite();
}
// Column vectors of represented K form a square-root bread. Each stage reduces
// the original score expansion against that fixed represented factor exactly.
bool transform(const Matrix& k,bool transpose,const Pool& input,const std::vector<std::size_t>& offsets,
               Pool& output,std::vector<std::size_t>& next,Budget& budget){
    const auto p=static_cast<std::size_t>(k.rows());
    next[0]=output.pieces.size();
    for(std::size_t a=0;a<p;++a){
        const auto emit=[&](auto visit){for(std::size_t b=0;b<p;++b){
            const auto row=static_cast<Index>(transpose?b:a),col=static_cast<Index>(transpose?a:b);
            const auto v=split(k(row,col));if(v.fraction==0.)continue;
            for(std::size_t z=offsets[b];z<offsets[b+1];++z)if(!visit(v,input.pieces[z]))return false;}
            return true;};
        Sum sum;long long common=0;
        if(!reduce(emit,budget,sum,common)||!expand(sum,common,output))return false;
        next[a+1]=output.pieces.size();
    }
    return true;
}
} // namespace
ClusterSandwichResult estimate_cluster_sandwich_covariance(const Matrix& j,const Vector& residual,
    const std::vector<std::size_t>& labels,const ClusterSandwichOptions& o){
    const Index ni=j.rows(),pi=j.cols();
    const bool correction=o.kind==ClusterSandwichKind::cr1;
    if(ni<=0||pi<=0||residual.size()!=ni||labels.size()!=static_cast<std::size_t>(ni)||
       !j.allFinite()||!residual.allFinite()||(!correction&&o.kind!=ClusterSandwichKind::cr0)||
       !std::isfinite(o.relative_rank_tolerance)||o.relative_rank_tolerance<0.||o.relative_rank_tolerance>=1.||
       o.maximum_workspace_entries==0||o.maximum_expansion_components==0||std::fegetround()!=FE_TONEAREST)
        throw std::invalid_argument("Invalid cluster sandwich input, options or rounding mode");
    const auto n=static_cast<std::size_t>(ni),p=static_cast<std::size_t>(pi);
    if(static_cast<std::uintmax_t>(n)>(std::uintmax_t{1}<<53)||
       static_cast<std::uintmax_t>(p)>(std::uintmax_t{1}<<53)||
       n==std::numeric_limits<std::size_t>::max()||p==std::numeric_limits<std::size_t>::max())
        throw std::length_error("Cluster sandwich dimension outside count range");
    require_matrix<double>(n,p,o.maximum_workspace_entries);require_matrix<double>(p,p,o.maximum_workspace_entries);
    require_matrix<int>(p,p,o.maximum_workspace_entries);
    require_vector<std::size_t>(n+1,o.maximum_workspace_entries);require_vector<std::size_t>(p+1,o.maximum_workspace_entries);
    require_vector<int>(p,o.maximum_workspace_entries);require_vector<bool>(p,o.maximum_workspace_entries);
    ClusterSandwichResult out;out.observations=n;
    std::map<std::size_t,std::size_t> intern;std::vector<std::size_t> ids(n);
    for(std::size_t i=0;i<n;++i){
        auto it=intern.find(labels[i]);
        if(it==intern.end()){
            if(intern.size()>=intern.max_size())throw std::length_error("Cluster label map size exceeds addressable range");
            it=intern.emplace(labels[i],out.group_labels.size()).first;
            out.group_labels.push_back(labels[i]);out.group_sizes.push_back(0);
        }
        ids[i]=it->second;++out.group_sizes[ids[i]];
    }
    const std::size_t g=out.group_labels.size();out.groups=g;
    if(correction&&(n<=p||g<=1))throw std::invalid_argument("CR1 requires n>p and multiple clusters");
    require_matrix<double>(g,p,o.maximum_workspace_entries);
    // g*p is safe after the checked multiplication above; also cap the sentinel.
    const std::size_t cells=g*p;
    if(cells==std::numeric_limits<std::size_t>::max())throw std::length_error("Cluster sandwich offset overflow");
    require_vector<std::size_t>(cells+1,o.maximum_workspace_entries);
    Scaled correction_factor=split(1.);
    if(correction){Scaled a,b;
        if(!divide(split(static_cast<double>(g)),split(static_cast<double>(g-1)),a)||
           !divide(split(static_cast<double>(n-1)),split(static_cast<double>(n-p)),b)||!multiply(a,b,correction_factor)){
            out.message="CR1 factor outside scaled range";return out;}
        out.degrees_of_freedom_factor=value(correction_factor);}
    std::vector<std::size_t> starts(g+1),rows(n);
    for(std::size_t a=0;a<g;++a)starts[a+1]=starts[a]+out.group_sizes[a];
    auto cursor=starts;for(std::size_t i=0;i<n;++i)rows[cursor[ids[i]]++]=i;
    Budget budget{o,out};
    const auto failure=[&](const char* why){out.status=budget.capped?NumericalStatus::max_iterations:NumericalStatus::numerical_failure;
        out.message=budget.capped?"Cluster sandwich exact work or expansion cap reached":why;};
    Factor f;if(!prepare(j,o,f,out,budget)){failure(out.rank_available&&out.rank<pi?
        "Cluster sandwich requires full numerical column rank":"Equilibration or numerical factor unresolved");return out;}
    Pool global(budget);std::vector<std::size_t> offsets(cells+1);
    for(std::size_t c=0;c<g;++c){
        Pool raw(budget);std::vector<std::size_t> local(p+1);
        Pool& score=out.disjoint_support?global:raw;
        for(std::size_t a=0;a<p;++a){Sum sum;for(std::size_t q=starts[c];q<starts[c+1];++q){
            if(!budget.visit()){failure("Raw group score cap");return out;}
            const auto i=static_cast<Index>(rows[q]);
            if(!add_scaled(sum,split(f.equilibrated(i,static_cast<Index>(a))),split(residual(i)))){
                failure("Raw cluster score outside exact range");return out;}}
            if(!expand(sum,0,score)){failure("Raw cluster score expansion unresolved");return out;}
            if(out.disjoint_support)offsets[c*p+a+1]=global.pieces.size();else local[a+1]=score.pieces.size();}
        if(!out.disjoint_support){Pool middle(budget);std::vector<std::size_t> mo(p+1),go(p+1);
            if(!transform(f.k,true,raw,local,middle,mo,budget)||!transform(f.k,false,middle,mo,global,go,budget)){
                failure("Cluster score factor projection outside exact range");return out;}
            for(std::size_t a=0;a<=p;++a)offsets[c*p+a]=go[a];}
        ++out.groups_completed;
    }
    const auto gi=static_cast<Index>(g);
    Matrix gram,forward;std::vector<int> scale(p,0);std::vector<bool> exact(p,false);
    if(o.use_guarded_gram){Matrix normal=Matrix::Zero(gi,pi);
        for(std::size_t a=0;a<p;++a){bool present=false;
            for(std::size_t c=0;c<g;++c){const auto at=c*p+a;
                if(offsets[at+1]-offsets[at]>1)exact[a]=true;
                if(offsets[at+1]!=offsets[at]){const int e=global.pieces[offsets[at]].exponent;
                    if(!present||e>scale[a]){scale[a]=e;}
                    present=true;}}
            if(exact[a])continue;
            for(std::size_t c=0;c<g;++c){const auto at=c*p+a;if(offsets[at]==offsets[at+1])continue;
                auto v=global.pieces[offsets[at]];
                if(!shift(v,-static_cast<long long>(scale[a]))){exact[a]=true;break;}
                const double x=value(v);
                // Exclude normalization loss and any potentially subnormal pair product.
                if(!std::isfinite(x)||std::abs(x)<0x1p-450||std::scalbn(x,-v.exponent)!=v.fraction){exact[a]=true;break;}
                normal(static_cast<Index>(c),static_cast<Index>(a))=x;}
            if(exact[a])normal.col(static_cast<Index>(a)).setZero();}
        gram.noalias()=normal.transpose()*normal;forward.noalias()=normal.cwiseAbs().transpose()*normal.cwiseAbs();}
    const double nan=std::numeric_limits<double>::quiet_NaN();
    out.covariance=Matrix::Constant(pi,pi,nan);out.covariance_fractions=Matrix::Constant(pi,pi,nan);
    out.covariance_exponents=Eigen::Matrix<int,Eigen::Dynamic,Eigen::Dynamic>::Zero(pi,pi);
    out.standard_errors=Vector::Constant(pi,nan);out.log_standard_errors=Vector::Constant(pi,nan);
    bool cov_range=true,se_range=true;const double guard=64.*eps*(static_cast<double>(g)+4.);
    for(std::size_t a=0;a<p;++a)for(std::size_t b=0;b<=a;++b){
        const Index ia=static_cast<Index>(a),ib=static_cast<Index>(b);Scaled v;bool guarded=false;
        if(o.use_guarded_gram&&!exact[a]&&!exact[b]&&guard<.25&&std::isnormal(gram(ia,ib))&&std::isfinite(forward(ia,ib))&&
           std::abs(gram(ia,ib))>guard*forward(ia,ib)){
            v=split(gram(ia,ib));if(!shift(v,static_cast<long long>(scale[a])+scale[b])){failure("Guarded covariance scale unresolved");return out;}guarded=true;
        }else{
            const auto emit=[&](auto visit){for(std::size_t c=0;c<g;++c){const auto x=c*p+a,y=c*p+b;
                for(std::size_t i=offsets[x];i<offsets[x+1];++i)for(std::size_t k=offsets[y];k<offsets[y+1];++k)
                    if(!visit(global.pieces[i],global.pieces[k]))return false;}return true;};
            Sum sum;long long common=0;if(!reduce(emit,budget,sum,common)){failure("Cluster covariance pair outside exact cancellation range");return out;}
            v=sum.finish_scaled();if(!shift(v,common)){failure("Cluster covariance scale unresolved");return out;}
        }
        if(out.disjoint_support){Scaled denom;
            if(!multiply(f.energy[a],f.energy[b],denom)||!divide(v,denom,v)){failure("Disjoint column energy outside scaled range");return out;}}
        if(!multiply(v,correction_factor,v)||!shift(v,-static_cast<long long>(f.exponents[a])-f.exponents[b])){
            failure("Physical covariance scale unresolved");return out;}
        if(a==b&&v.fraction<0.){failure("Negative computed covariance diagonal");return out;}
        Scaled sd;if(a==b&&!root(v,sd)){failure("Cannot resolve scaled standard error");return out;}
        const double physical=value(v);
        out.covariance(ia,ib)=out.covariance(ib,ia)=physical;
        out.covariance_fractions(ia,ib)=out.covariance_fractions(ib,ia)=v.fraction;
        out.covariance_exponents(ia,ib)=out.covariance_exponents(ib,ia)=v.exponent;
        cov_range&=std::isfinite(physical)&&(v.fraction==0.||physical!=0.);
        if(a==b){const double s=value(sd);out.standard_errors(ia)=s;
            out.log_standard_errors(ia)=sd.fraction==0.?-inf:std::log(sd.fraction)+sd.exponent*std::log(2.);
            se_range&=std::isfinite(s)&&(sd.fraction==0.||s!=0.);}
        ++out.completed_covariance_pairs;if(guarded)++out.guarded_gram_pairs;else ++out.exact_gram_pairs;
    }
    out.covariance_representable=cov_range;out.standard_errors_representable=se_range;out.status=NumericalStatus::success;return out;
}
} // namespace control_library
