#include <control_library/snapshot_pod.hpp>
#include "quadratic_cost_accumulator.hpp"
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <vector>

namespace control_library {
namespace {
using Index=Eigen::Index;
using Sum=detail::QuadraticCostAccumulator;
using Scaled=Sum::Scaled;
constexpr double eps=std::numeric_limits<double>::epsilon();
constexpr double inf=std::numeric_limits<double>::infinity();
Scaled split(double x){int e=0;const double f=std::frexp(x,&e);return {f,e};}
Scaled shift(Scaled a,int e){if(a.fraction!=0.)a.exponent+=e;return a;}
Scaled div(Scaled a,Scaled b){return shift(split(a.fraction/b.fraction),a.exponent-b.exponent);}
double val(Scaled a){return std::scalbn(a.fraction,a.exponent);}
void raw(Sum& s,double a,double b,double sign=1.){
    if(a!=0.&&b!=0.)s.add(Sum::split(a),Sum::split(b),sign,false);
}
constexpr int digits=std::numeric_limits<double>::digits;
constexpr int base=3*(std::numeric_limits<double>::min_exponent-digits+1-digits)-1;
constexpr int limit=3*std::numeric_limits<double>::max_exponent+3*std::numeric_limits<std::size_t>::digits+2;
constexpr int low=base+3*digits+1,high=limit-std::numeric_limits<std::size_t>::digits-16;
bool raw_scaled(Sum& s,Scaled a,Scaled b,double sign=1.){
    if(a.fraction==0.||b.fraction==0.)return true;
    const int e=a.exponent+b.exponent;if(e<low||e>high)return false;
    auto fa=Sum::split(a.fraction),fb=Sum::split(b.fraction);fa.exponent+=a.exponent;fb.exponent+=b.exponent;
    s.add(fa,fb,sign,false);return true;
}
Scaled difference(double a,double b){
    const double d=a-b;
    if(std::isfinite(d))return split(d);
    Sum s;raw(s,a,1.);raw(s,b,1.,-1.);return s.finish_scaled();
}
Scaled scaled_difference(double a,double b,double scale){
    return div(difference(a,b),split(scale));
}
bool odd_binary64(double x){
    std::uint64_t bits{};static_assert(sizeof(bits)==sizeof(x),"binary64 required");
    std::memcpy(&bits,&x,sizeof(bits));return (bits&1U)!=0;
}
struct Center {double high{};Scaled tail;};
// FastTwoSum residual with the larger-magnitude operand first. For finite
// binary64 operands and a finite rounded sum, this reconstructs the exact
// discarded addition tail (also with gradual subnormal underflow).
double center_addition_error(double a,double b,double sum){
    return std::abs(a)>=std::abs(b)?b-(sum-a):a-(sum-b);
}
bool exact_center_pair(const Eigen::Ref<const Vector>& a,double& high,double& low){
    high=0.;low=0.;
    for(Index i=0;i<a.size();++i){
        const double x=a(i),next=high+x;
        if(!std::isfinite(next))return false;
        const double error=center_addition_error(high,x,next);
        if(error!=0.){
            const double tail=low+error;
            // Never replace a three-component exact sum by its rounded
            // two-component approximation. If the second addition has a
            // tail or either sum overflows, replay the whole original data.
            if(!std::isfinite(tail)||center_addition_error(low,error,tail)!=0.)return false;
            low=tail;
        }
        high=next;
    }
    return true;
}
std::optional<Center> exact_mean(const Eigen::Ref<const Vector>& a){
    const double count=static_cast<double>(a.size());Sum total;
    double hi=0.,lo=0.;
    if(exact_center_pair(a,hi,lo)){
        // The two represented components sum to the exact original column
        // sum, so the existing signed accumulator and midpoint logic see
        // the same total, not a compensated approximation. Common exactly
        // symmetric centered data need no accumulator work at all.
        if(hi==0.&&lo==0.)return Center{};
        raw(total,hi,1.);raw(total,lo,1.);
    }else for(Index i=0;i<a.size();++i)raw(total,a(i),1.);
    auto t=total;const auto ideal=div(t.finish_scaled(),split(count));
    double high_part=val(ideal);
    if(!std::isfinite(high_part))high_part=std::copysign(std::numeric_limits<double>::max(),ideal.fraction);
    // Compare the exact product remainder at adjacent *physical* mean
    // midpoints. This also handles a subnormal rounded mean rather than
    // double-rounding its scaled significand.
    for(int attempt=0;attempt<5;++attempt){
        auto remainder=total;raw(remainder,high_part,count,-1.);
        auto c=remainder;const auto r=c.finish_scaled();
        if(r.fraction==0.)return Center{high_part,{}};
        const bool positive=r.fraction>0.;
        const double next=std::nextafter(high_part,positive?inf:-inf);
        if(!std::isfinite(next))return Center{high_part,div(r,split(count))};
        const double step=next-high_part;
        auto midpoint=remainder;raw(midpoint,step,count,-.5);
        const double sign=midpoint.finish_scaled().fraction;
        if((positive?sign>0.:sign<0.)||(sign==0.&&odd_binary64(high_part))){high_part=next;continue;}
        return Center{high_part,div(r,split(count))};
    }
    return std::nullopt;
}
template<class Derived> bool ordinary_range(const Eigen::MatrixBase<Derived>& x){
    constexpr double lo=0x1p-200,hi=0x1p200;
    return((x.array()==0.)||((x.array().abs()>=lo)&&(x.array().abs()<=hi))).all();
}
Center ordinary_center(const Eigen::Ref<const Vector>& a,bool& resolved){
    const double minimum=a.minCoeff(),maximum=a.maxCoeff();
    if(minimum==maximum){resolved=true;return {minimum,{}};}
    // Compensated raw sum plus product remainder preserves a center
    // below the physical high part. Severe mean cancellation or a
    // nearly constant high-offset column instead uses exact products.
    double sum=0.,correction=0.,magnitude=0.;
    for(Index i=0;i<a.size();++i){
        const double x=a(i),next=sum+x;
        correction+=(std::abs(sum)>=std::abs(x))?(sum-next)+x:(x-next)+sum;
        sum=next;magnitude+=std::abs(x);
    }
    const double peak=std::max(std::abs(minimum),std::abs(maximum));
    if(maximum-minimum<1e-4*peak||std::abs(sum+correction)<1e-4*magnitude){
        resolved=false;return {};
    }
    const double n=static_cast<double>(a.size()),mean=(sum+correction)/n;
    const double remainder=std::fma(-n,mean,sum)+correction;
    resolved=std::isfinite(mean)&&std::isfinite(remainder);
    return {mean,div(split(remainder),split(n))};
}
bool take(std::size_t& total,std::size_t cap,Index rows,Index cols){
    if(rows<0||cols<0||total>cap)return false;
    const auto left=cap-total;
    if(cols!=0&&static_cast<std::size_t>(rows)>left/static_cast<std::size_t>(cols))return false;
    total+=static_cast<std::size_t>(rows)*static_cast<std::size_t>(cols);return true;
}
bool positive_finite(double x){return std::isfinite(x)&&x>0.&&x<1.;}
bool nonnegative_relative(double x){return std::isfinite(x)&&x>=0.&&x<1.;}
bool strictly_above(double s,double cutoff,double leading){
    if(s==0.)return false;
    const double product=cutoff*leading;
    if(s!=product)return s>product;
    // The rounded product is an alias at the boundary. All represented
    // factors are normalized by the common exponent and the numerical
    // cutoff has a positive dimension roundoff floor.
    return std::fma(-cutoff,leading,s)>0.;
}
Index rank(const Vector& s,double cutoff){
    if(s.size()==0||s(0)==0.)return 0;
    Index k=0;while(k<s.size()&&strictly_above(s(k),cutoff,s(0)))++k;return k;
}
bool cluster(const Vector& s,Index k,double tolerance){
    if(k<=0||k>=s.size()||s(k)==0.)return false;
    return (s(k-1)-s(k))<=tolerance*s(0);
}
struct Prepared {Matrix thin;};
std::optional<Prepared> prepare(const Matrix& x,const SnapshotPODOptions& o,SnapshotPODResult& r){
    const Index m=x.rows(),p=x.cols(),rows=r.working_rows;
    const bool centered=o.centering==SnapshotCentering::sample_mean;
    const bool ordinary=ordinary_range(x)&&ordinary_range(r.variable_scales)&&
        (o.origin.size()==0||ordinary_range(o.origin));
    std::vector<Scaled> tails(static_cast<std::size_t>(p));
    r.center.resize(p);r.scaled_center_offset=Vector::Zero(p);
    for(Index j=0;j<p;++j){
        if(!centered){r.center(j)=o.centering==SnapshotCentering::fixed_origin?o.origin(j):0.;continue;}
        const auto col=x.col(j);
        if(col.minCoeff()==col.maxCoeff()){r.center(j)=col(0);continue;}
        bool resolved=false;Center c;
        if(ordinary)c=ordinary_center(col,resolved);
        if(!resolved){
            const auto v=exact_mean(col);if(!v)return std::nullopt;
            c=*v;++r.exact_center_columns;
        }
        r.center(j)=c.high;tails[static_cast<std::size_t>(j)]=c.tail;
    }
    Matrix b(rows,p);Vector first=Vector::Zero(p);
    int exponent=std::numeric_limits<int>::min();
    if(ordinary){
        for(Index j=0;j<p;++j){
            b.col(j)=(x.col(j).tail(rows).array()-r.center(j))/r.variable_scales(j);
            if(centered)first(j)=(x(0,j)-r.center(j))/r.variable_scales(j);
        }
        if(!b.allFinite()||!first.allFinite())return std::nullopt;
        double peak=std::max(rows?b.cwiseAbs().maxCoeff():0.,first.cwiseAbs().maxCoeff());
        if(peak!=0.)exponent=split(peak).exponent;
        for(Index j=0;j<p;++j){
            const auto z=div(tails[static_cast<std::size_t>(j)],split(r.variable_scales(j)));
            if(z.fraction!=0.)exponent=std::max(exponent,z.exponent);
        }
        if(exponent==std::numeric_limits<int>::min())exponent=0;
        const double factor=std::scalbn(1.,-exponent);
        b*=factor;first*=factor;
    }else{
        for(Index j=0;j<p;++j){
            for(Index i=0;i<m;++i){
                const auto z=scaled_difference(x(i,j),r.center(j),r.variable_scales(j));
                if(z.fraction!=0.)exponent=std::max(exponent,z.exponent);
            }
            const auto z=div(tails[static_cast<std::size_t>(j)],split(r.variable_scales(j)));
            if(z.fraction!=0.)exponent=std::max(exponent,z.exponent);
        }
        if(exponent==std::numeric_limits<int>::min())exponent=0;
        for(Index j=0;j<p;++j)for(Index i=0;i<m;++i){
            const auto z=scaled_difference(x(i,j),r.center(j),r.variable_scales(j));
            const double v=val(shift(z,-exponent));
            if(z.fraction!=0.&&v==0.)++r.lost_scaled_entries;
            if(centered&&i==0)first(j)=v;
            else b(i-(centered?1:0),j)=v;
        }
    }
    r.snapshot_exponent=exponent;
    for(Index j=0;j<p;++j){
        const auto z=shift(div(tails[static_cast<std::size_t>(j)],split(r.variable_scales(j))),-exponent);
        r.scaled_center_offset(j)=val(z);
        if(z.fraction!=0.&&r.scaled_center_offset(j)==0.)++r.lost_scaled_entries;
    }
    if(r.lost_scaled_entries!=0||!b.allFinite()||!r.scaled_center_offset.allFinite())return std::nullopt;
    if(centered&&rows>0){
        // Householder mapping ones/sqrt(m) to -e0. The remaining rows
        // are orthonormal contrasts spanning the sample-mean-free space.
        // For y=(x-center_high)/scale/2^exponent, sum(y)=m*center_offset.
        const double n=static_cast<double>(m),q=std::sqrt(n);
        const Vector correction=(n*r.scaled_center_offset+q*first)/(n+q);
        b.rowwise()-=correction.transpose();
    }
    if(!b.allFinite())return std::nullopt;
    return Prepared{std::move(b)};
}

struct Factor {Vector singular;Matrix basis;};
// A represented residual or discarded singular magnitude can have a
// perfectly representable relative norm although its square is below
// the binary64 range. Recompute just the exceptional energy in units of
// its largest component, retaining the square's exponent to the ratio.
template<class Derived> Scaled tiny_squared_energy(const Eigen::MatrixBase<Derived>& x){
    if(x.size()==0)return {};
    const double peak=x.cwiseAbs().maxCoeff();if(peak==0.)return {};
    const int exponent=split(peak).exponent;
    double sum=0.,correction=0.;
    for(Index j=0;j<x.cols();++j)for(Index i=0;i<x.rows();++i){
        const double v=std::scalbn(x(i,j),-exponent),term=v*v,next=sum+term;
        correction+=(sum>=term)?(sum-next)+term:(term-next)+sum;
        sum=next;
    }
    return shift(split(sum+correction),2*exponent);
}
Scaled add_positive_energy(Scaled a,Scaled b){
    if(a.fraction==0.)return b;
    if(b.fraction==0.)return a;
    if(a.exponent<b.exponent)std::swap(a,b);
    return shift(split(a.fraction+std::scalbn(b.fraction,b.exponent-a.exponent)),a.exponent);
}
// Do not round the square root to an absolute subnormal before dividing
// by the normal scaled snapshot norm; form the relative norm first.
double relative_energy_norm(Scaled energy,double total){
    if(energy.fraction==0.)return 0.;
    const bool odd=energy.exponent%2!=0;
    const auto root=shift(split(std::sqrt(odd?2.*energy.fraction:energy.fraction)),
                          (energy.exponent-static_cast<int>(odd))/2);
    return val(div(root,split(total)));
}
bool verify(const Matrix& b,const Vector& singular,const Matrix& basis,SnapshotPODResult& r,const SnapshotPODOptions& o){
    const Index k=basis.cols();const double total=b.norm();
    if(k==0){
        r.orthogonality_error=0.;r.maximum_mode_error=0.;
        r.relative_reconstruction_error=total==0.?0.:1.;
        r.relative_spectral_tail=total==0.?0.:singular.norm()/total;
        r.explained_energy_fraction=0.;
        return std::abs(r.relative_reconstruction_error-r.relative_spectral_tail)<=o.verification_tolerance;
    }
    if(!basis.allFinite()||!singular.allFinite()||total==0.)return false;
    const auto orth=(basis.transpose()*basis-Matrix::Identity(k,k)).eval();
    const double ortho=orth.norm();if(!std::isfinite(ortho)||ortho>o.verification_tolerance)return false;
    const Matrix projected=b*basis;
    const Matrix relation=b.transpose()*projected;
    double modes=0.;
    for(Index j=0;j<k;++j){
        const double s=singular(j);if(!(s>0.))return false;
        const double projected_norm=projected.col(j).norm();
        const double norm_error=std::abs(projected_norm-s)/s;
        const double eigen_error=(relation.col(j)-s*s*basis.col(j)).norm()/(singular(0)*s);
        modes=std::max(modes,std::max(norm_error,eigen_error));
    }
    // Compute actual projection residual in bounded row blocks instead
    // of subtracting retained energy from total near a full projection.
    double residual_energy=0.,compensation=0.;Scaled exceptional_energy;
    constexpr Index block=64;
    for(Index i=0;i<b.rows();i+=block){
        const Index count=std::min(block,b.rows()-i);
        const Matrix residual=b.middleRows(i,count)-projected.middleRows(i,count)*basis.transpose();
        const double x=residual.squaredNorm();
        if(x<std::numeric_limits<double>::min()){
            exceptional_energy=add_positive_energy(exceptional_energy,tiny_squared_energy(residual));
            continue;
        }
        const double next=residual_energy+x;
        compensation+=(residual_energy>=x)?(residual_energy-next)+x:(x-next)+residual_energy;residual_energy=next;
    }
    const double ordinary_energy=residual_energy+compensation;
    double actual=std::sqrt(ordinary_energy)/total;
    if(exceptional_energy.fraction!=0.&&std::isfinite(ordinary_energy))
        actual=relative_energy_norm(add_positive_energy(split(ordinary_energy),exceptional_energy),total);
    const auto discarded=singular.tail(singular.size()-k);
    const double discarded_norm=discarded.norm();
    double tail=discarded_norm/total;
    if(discarded.size()!=0&&discarded_norm<0x1p-511)
        tail=relative_energy_norm(tiny_squared_energy(discarded),total);
    const double explained=projected.squaredNorm()/(total*total);
    if(!std::isfinite(modes)||!std::isfinite(actual)||!std::isfinite(tail)||!std::isfinite(explained)||
        modes>o.verification_tolerance||std::abs(actual-tail)>o.verification_tolerance||
        explained>1.+o.verification_tolerance)return false;
    r.orthogonality_error=ortho;r.maximum_mode_error=modes;
    r.relative_reconstruction_error=actual;r.relative_spectral_tail=tail;
    // Clamp only the harmless rounded overshoot of the verified energy
    // fraction, not a spectral value or rank decision.
    r.explained_energy_fraction=std::clamp(explained,0.,1.);return true;
}
// Exactly disjoint represented column supports imply every off-diagonal
// element of B^T B is mathematically zero. Check all entries, including
// arbitrarily small nonzeros. A small row-block mask uses fixed stack
// storage and walks each column contiguously, with immediate dense exit.
bool disjoint_snapshot_columns(const Matrix& b){
    bool first=false;
    for(Index j=0;j<b.cols();++j)if(b(0,j)!=0.){
        if(first)return false;
        first=true;
    }
    constexpr Index block=64;
    for(Index i=0;i<b.rows();i+=block){
        std::array<unsigned char,static_cast<std::size_t>(block)> used{};
        const Index count=std::min(block,b.rows()-i);
        for(Index j=0;j<b.cols();++j){
            const double* column=b.col(j).data()+i;
            for(Index w=0;w<count;++w)if(column[w]!=0.){
                auto& slot=used[static_cast<std::size_t>(w)];
                if(slot)return false;
                slot=1;
            }
        }
    }
    return true;
}
// Rectangular direct SVD reduction can erase tiny, discarded singular
// values because an internal squared norm underflows. For exactly
// disjoint prepared column supports, there is independent evidence: the
// singular magnitudes are the original represented column norms. Restore
// only the extreme tail below the square's normal range, and never use
// this diagnostic restoration to alter the already decided rank, order,
// cluster status, retained spectrum, basis, or factorization counters.
void restore_disjoint_discarded_spectrum(const Matrix& b,SnapshotPODResult& r,
                                         Index selected,const SnapshotPODOptions& o){
    auto& s=r.scaled_singular_values;
    constexpr double tiny=0x1p-511;
    if(b.rows()==b.cols()||s.size()<2||s(s.size()-1)>=tiny||s(0)<=0.)return;
    Index first=s.size()-1;
    while(first>0&&s(first-1)<tiny)--first;
    if(first<r.numerical_rank)return;
    // Reject a plainly coupled first row immediately. A nonzero disjoint
    // column norm below tiny necessarily has a nonzero column maximum
    // below tiny. This cheap column-max screen avoids scanning supports and
    // recomputing spectra for ordinary rank-deficient or true-zero tails.
    bool first_row=false;
    for(Index j=0;j<b.cols();++j)if(b(0,j)!=0.){
        if(first_row)return;
        first_row=true;
    }
    bool possible=false;
    for(Index j=0;j<b.cols();++j){
        const double peak=b.col(j).cwiseAbs().maxCoeff();
        if(peak!=0.&&peak<tiny){possible=true;break;}
    }
    if(!possible||!disjoint_snapshot_columns(b))return;
    // Reuse the already allocated physical output spectrum as scratch;
    // restore its physical units on every exit after this point. For
    // disjoint columns the number of nonzero columns cannot exceed dim
    // = min(rows,cols), including wide matrices with many zero columns.
    auto& analytic=r.singular_values;analytic.setZero();Index count=0;
    bool resolved=true;
    for(Index j=0;j<b.cols();++j){
        const auto col=b.col(j);const double squared=col.squaredNorm();
        const double magnitude=squared<std::numeric_limits<double>::min()?
            relative_energy_norm(tiny_squared_energy(col),1.):std::sqrt(squared);
        if(!std::isfinite(magnitude)){resolved=false;break;}
        if(magnitude!=0.){
            if(count==analytic.size()){resolved=false;break;}
            analytic(count++)=magnitude;
        }
    }
    if(resolved){
        std::sort(analytic.data(),analytic.data()+count,[](double a,double b){return a>b;});
        // Both independently computed spectra must agree on the start of
        // the extreme tail. Keep ordinary singular estimates as they were,
        // requiring a conservative agreement check on that prefix first.
        if(analytic(first)>=tiny||(first>0&&analytic(first-1)<tiny))resolved=false;
        const double envelope=64.*eps*(static_cast<double>(b.rows())+static_cast<double>(b.cols())+8.);
        for(Index j=0;resolved&&j<first;++j)
            if(std::abs(s(j)-analytic(j))>envelope*std::max(s(j),analytic(j)))resolved=false;
        if(resolved&&strictly_above(analytic(first),r.effective_relative_rank_tolerance,s(0)))resolved=false;
        // The only selected cutoff neighbor that might be changed is
        // exactly the first discarded extreme value. Preserve the existing
        // no-cluster outcome, even for an unusually large cluster option.
        if(resolved&&selected==first&&selected>0&&analytic(first)!=0.&&
            (s(selected-1)-analytic(first))<=o.relative_cluster_tolerance*s(0))resolved=false;
        if(resolved)s.tail(s.size()-first)=analytic.tail(analytic.size()-first);
    }
    for(Index j=0;j<s.size();++j)analytic(j)=val(shift(split(s(j)),r.snapshot_exponent));
}
std::optional<Factor> gram_factor(const Matrix& b,SnapshotPODResult& r,const SnapshotPODOptions& o){
    const bool right=b.cols()<=b.rows();const Index d=std::min(b.rows(),b.cols()),inner=std::max(b.rows(),b.cols());
    ++r.gram_factorizations;r.gram_dimension=d;
    Matrix g(d,d);
    if(right){
        // For sufficiently wide *tall* problems, the certified diagonal
        // construction avoids the dense cross-products. The existing
        // eigensolver, roundoff screens, verification and route counters
        // remain active; zero/tiny diagonal energies still fall back.
        if(d>=8&&disjoint_snapshot_columns(b)){
            g.setZero();g.diagonal()=b.colwise().squaredNorm().transpose();
        }else g.noalias()=b.transpose()*b;
    }else g.noalias()=b*b.transpose();
    // SelfAdjointEigenSolver uses one triangle. Symmetrize explicitly
    // to make the residual check refer to the same numerical Gram.
    g=(.5*(g+g.transpose())).eval();if(!g.allFinite())return std::nullopt;
    Eigen::SelfAdjointEigenSolver<Matrix> eig(g);
    if(eig.info()!=Eigen::Success||!eig.eigenvalues().allFinite()||!eig.eigenvectors().allFinite())return std::nullopt;
    const Vector lambda=eig.eigenvalues().reverse();
    const Matrix u=eig.eigenvectors().rowwise().reverse();
    if(lambda.size()==0||!(lambda(0)>0.))return std::nullopt;
    const double orth=(u.transpose()*u-Matrix::Identity(d,d)).norm();
    const double residual=(g*u-u*lambda.asDiagonal()).norm();
    const double energy=b.squaredNorm();
    // Bound a Gram product perturbation by gamma * ||B||_F^2; include
    // computed eigensystem residual and its orthogonality defect.
    const double gamma=8.*eps*(static_cast<double>(inner)+static_cast<double>(d)+8.);
    const double delta=gamma*energy+4.*(residual+orth*g.norm());
    if(!std::isfinite(delta)||!std::isfinite(orth)||lambda(d-1)<=delta||orth>.01)return std::nullopt;
    const double relative=delta/(lambda(d-1)-delta);r.gram_relative_error_estimate=relative;
    if(relative>o.gram_relative_spectrum_tolerance)return std::nullopt;
    const double cutoff=r.effective_relative_rank_tolerance;
    const double lower_threshold=cutoff*cutoff*(lambda(0)-delta),upper_threshold=cutoff*cutoff*(lambda(0)+delta);
    for(Index j=0;j<d;++j)
        if(!(lambda(j)-delta>upper_threshold)&&!(lambda(j)+delta<=lower_threshold))return std::nullopt;
    Vector s=lambda.cwiseSqrt();const Index resolved=rank(s,cutoff),k=o.order==0?resolved:o.order;
    if(k>resolved||cluster(s,k,o.relative_cluster_tolerance))return std::nullopt;
    r.gram_subspace_error_estimate=0.;
    if(k>0&&k<d){
        const double gap=lambda(k-1)-lambda(k);
        if(!(gap>2.*delta))return std::nullopt;
        r.gram_subspace_error_estimate=delta/(gap-2.*delta);
        if(r.gram_subspace_error_estimate>o.gram_subspace_tolerance)return std::nullopt;
    }
    Matrix v(b.cols(),k);
    if(k!=0){
        if(right)v=u.leftCols(k);
        else{v.noalias()=b.transpose()*u.leftCols(k);for(Index j=0;j<k;++j)v.col(j)/=s(j);}
    }
    if(!verify(b,s,v,r,o))return std::nullopt;
    return Factor{std::move(s),std::move(v)};
}
// Physical lift is a signed sum of the separately represented affine
// origin, center tail, and basis/coordinate/variable-scale products.
// Rebase their powers of two before adding so a large cancelling lift
// cannot discard a small remaining physical term.
template<class Emit> std::optional<double> physical_reduce(Emit emit,bool reject_lost_nonzero=false){
    int lo=std::numeric_limits<int>::max(),hi=std::numeric_limits<int>::min();
    emit([&](Scaled a,Scaled b,Scaled c){
        if(a.fraction==0.||b.fraction==0.||c.fraction==0.)return;
        const int e=a.exponent+b.exponent+c.exponent;lo=std::min(lo,e);hi=std::max(hi,e);
    });
    if(lo>hi)return 0.;
    const int min_shift=hi-high,max_shift=lo-low;
    if(min_shift>max_shift)return std::nullopt;
    const int exponent=std::min(std::max(0,min_shift),max_shift);Sum total;
    emit([&](Scaled a,Scaled b,Scaled c){
        if(a.fraction==0.||b.fraction==0.||c.fraction==0.)return;
        auto fa=Sum::split(a.fraction),fb=Sum::split(b.fraction);
        fa.exponent+=a.exponent+c.exponent-exponent;fb.exponent+=b.exponent;
        total.add(fa,fb,c.fraction,false);
    });
    auto copy=total;const auto exact=copy.finish_scaled();
    if(exact.fraction==0.)return 0.;
    const auto checked=[&](double v)->std::optional<double>{
        if(!std::isfinite(v)||(reject_lost_nonzero&&v==0.))return std::nullopt;
        return v;
    };
    if(exponent==0)return checked(total.finish());
    double x=val(shift(exact,exponent));
    if(!std::isfinite(x))return std::nullopt;
    if(std::isnormal(x))return checked(x);
    // A scaled significand followed by a physical subnormal rounding
    // can round twice. Check the rebased exact physical midpoint.
    for(int attempt=0;attempt<5;++attempt){
        auto remainder=total;
        if(!raw_scaled(remainder,shift(split(x),-exponent),split(1.),-1.))return std::nullopt;
        auto c=remainder;const double direction=c.finish_scaled().fraction;
        if(direction==0.)return checked(x);
        const double next=std::nextafter(x,direction>0.?inf:-inf);
        if(!std::isfinite(next))return std::nullopt;
        auto midpoint=remainder;
        if(!raw_scaled(midpoint,shift(split(next-x),-exponent),split(.5),-1.))return std::nullopt;
        const double sign=midpoint.finish_scaled().fraction;
        if((direction>0.?sign>0.:sign<0.)||(sign==0.&&odd_binary64(x))){x=next;continue;}
        return checked(x);
    }
    return std::nullopt;
}
// Exact two-term original physical difference before rounded scaling.
// A large x-center can round away a nonzero center contribution even
// though that contribution matters after projecting opposing variables.
bool projected_parts(double x,double center,double scale,int exponent,
    double offset,std::vector<Scaled>& out){
    Sum difference;raw(difference,x,1.);raw(difference,center,1.,-1.);
    out.clear();
    constexpr std::size_t cap=static_cast<std::size_t>((limit-base)/(digits-1)+4);
    for(std::size_t i=0;i<cap;++i){
        auto copy=difference;const auto part=copy.finish_scaled();
        if(part.fraction==0.){
            if(offset!=0.)out.push_back(split(-offset));
            return true;
        }
        out.push_back(shift(div(part,split(scale)),-exponent));
        if(!raw_scaled(difference,part,split(1.),-1.))return false;
    }
    return false;
}
bool valid_fit(const SnapshotPODResult& r){
    return r.complete()&&r.dimension>0&&r.basis.rows()==r.dimension&&r.basis.cols()==r.retained_order&&
        r.variable_scales.size()==r.dimension&&r.center.size()==r.dimension&&r.scaled_center_offset.size()==r.dimension&&
        r.basis.allFinite()&&r.variable_scales.allFinite()&&(r.variable_scales.array()>0.).all()&&
        r.center.allFinite()&&r.scaled_center_offset.allFinite()&&r.snapshot_exponent> -4096&&r.snapshot_exponent<4096;
}
} // namespace

SnapshotPODResult fit_snapshot_pod(const Matrix& x,const SnapshotPODOptions& o){
    const Index m=x.rows(),p=x.cols();
    if(m<=0||p<=0||!x.allFinite()||o.order<0||o.order>p||!nonnegative_relative(o.relative_rank_tolerance)||
        !nonnegative_relative(o.relative_cluster_tolerance)||!positive_finite(o.gram_relative_spectrum_tolerance)||
        !positive_finite(o.gram_subspace_tolerance)||!positive_finite(o.verification_tolerance)||
        (o.centering!=SnapshotCentering::sample_mean&&o.centering!=SnapshotCentering::fixed_origin&&o.centering!=SnapshotCentering::uncentered)||
        (o.centering==SnapshotCentering::fixed_origin?(o.origin.size()!=p||!o.origin.allFinite()):o.origin.size()!=0)||
        (o.variable_scales.size()!=0&&(o.variable_scales.size()!=p||!o.variable_scales.allFinite()||(o.variable_scales.array()<=0.).any())))
        throw std::invalid_argument("Invalid snapshot POD input or options");
    SnapshotPODResult r;
    r.sample_count=m;r.dimension=p;r.centering=o.centering;r.working_rows=m-(o.centering==SnapshotCentering::sample_mean?1:0);
    r.variable_scales=o.variable_scales.size()?o.variable_scales:Vector::Ones(p);
    const Index d=std::min(r.working_rows,p),maxk=o.order==0?d:std::min(d,o.order);
    r.effective_relative_rank_tolerance=std::max(o.relative_rank_tolerance,
        std::min(.99,8.*eps*(static_cast<double>(std::max(m,p))+1.)));
    const std::size_t cap=o.maximum_workspace_entries;
    std::size_t entries=0;
    // Includes thin snapshot, several smaller eigensystem matrices,
    // worst-case thin right basis for fallback, projection and verification
    // blocks, and coordinate/centering scratch. Eigen private SVD
    // allocations are not a process-wide memory bound.
    if(!take(entries,cap,r.working_rows,p)||!take(entries,cap,d,d)||!take(entries,cap,d,d)||
        !take(entries,cap,d,d)||!take(entries,cap,p,d)||!take(entries,cap,p,maxk)||
        !take(entries,cap,r.working_rows,maxk)||!take(entries,cap,std::min<Index>(64,r.working_rows),p)||
        !take(entries,cap,p,12)||!take(entries,cap,d,8))
        throw std::length_error("Snapshot POD workspace exceeds entry limit");
    r.tracked_workspace_entries=entries;
    auto fail=[&](NumericalStatus status,const char* message){r.status=status;r.message=message;r.basis.resize(p,0);r.retained_order=0;return std::move(r);};
    auto prepared=prepare(x,o,r);if(!prepared)return fail(NumericalStatus::numerical_failure,"Scaled snapshot or sample center is not representable");
    const auto& b=prepared->thin;
    auto finish_spectrum=[&](const Vector& s){
        r.scaled_singular_values=s;r.singular_values.resize(s.size());
        for(Index i=0;i<s.size();++i)r.singular_values(i)=val(shift(split(s(i)),r.snapshot_exponent));
        r.numerical_rank=rank(s,r.effective_relative_rank_tolerance);
    };
    if(d==0||b.isZero(0.)){
        finish_spectrum(Vector::Zero(d));
        if(o.order>0)return fail(NumericalStatus::tolerance_not_met,"Requested order exceeds zero snapshot rank");
        r.basis.resize(p,0);r.retained_order=0;r.orthogonality_error=0.;r.maximum_mode_error=0.;
        r.relative_reconstruction_error=0.;r.relative_spectral_tail=0.;r.explained_energy_fraction=0.;
        r.status=NumericalStatus::success;r.message="Zero snapshot energy";return r;
    }
    // Small rectangular Gram option. The direct SVD remains the
    // general method (including rank-deficient or near-degenerate cases).
    if(o.prefer_gram&&d<=512&&static_cast<double>(std::max(r.working_rows,p))>=2.*static_cast<double>(d)){
        auto factor=gram_factor(b,r,o);
        if(factor){
            finish_spectrum(factor->singular);r.basis=std::move(factor->basis);
            r.retained_order=r.basis.cols();r.used_gram=true;r.status=NumericalStatus::success;
            r.message="Verified guarded smaller-Gram snapshot basis";return r;
        }
    }
    ++r.direct_svd_factorizations;
    Eigen::JacobiSVD<Matrix> svd(b,Eigen::ComputeThinV);
    if(svd.info()!=Eigen::Success||!svd.singularValues().allFinite()||!svd.matrixV().allFinite())
        return fail(NumericalStatus::numerical_failure,"Direct snapshot SVD failed");
    finish_spectrum(svd.singularValues());const Index k=o.order==0?r.numerical_rank:o.order;
    if(k>r.numerical_rank)return fail(NumericalStatus::tolerance_not_met,"Requested order exceeds resolved numerical rank");
    r.split_cluster=cluster(r.scaled_singular_values,k,o.relative_cluster_tolerance);
    if(r.split_cluster)return fail(NumericalStatus::tolerance_not_met,"Requested cutoff divides unresolved singular-value cluster");
    restore_disjoint_discarded_spectrum(b,r,k,o);
    Matrix basis=svd.matrixV().leftCols(k);
    if(!verify(b,r.scaled_singular_values,basis,r,o))return fail(NumericalStatus::numerical_failure,"Original thin snapshot projection verification failed");
    r.basis=std::move(basis);r.retained_order=k;r.status=NumericalStatus::success;
    r.message="Verified direct thin-SVD snapshot basis";return r;
}
Vector project_snapshot_pod(const SnapshotPODResult& r,const Vector& x){
    if(!valid_fit(r)||x.size()!=r.dimension||!x.allFinite())throw std::invalid_argument("Invalid fitted POD or snapshot");
    if(r.retained_order==0)return Vector(0);
    Vector delta(r.dimension);bool ordinary=true;
    for(Index j=0;j<r.dimension;++j){
        // A normal common physical divisor is an exact binary scaling
        // of the represented variable scale. Use it directly in ordinary
        // transforms, rather than decomposing every finite difference.
        const double factor=std::scalbn(r.variable_scales(j),r.snapshot_exponent);
        const double d=x(j)-r.center(j);
        if(std::isnormal(factor)&&std::isfinite(d)){
            const double v=d/factor;
            if(std::isnormal(v)||(v==0.&&d==0.)){delta(j)=v;continue;}
        }
        const auto v=shift(scaled_difference(x(j),r.center(j),r.variable_scales(j)),-r.snapshot_exponent);
        delta(j)=val(v);
        if(!std::isfinite(delta(j))||(!std::isnormal(delta(j))&&v.fraction!=0.))ordinary=false;
    }
    Vector score=Vector::Zero(r.retained_order),forward=Vector::Constant(r.retained_order,inf);
    if(ordinary){
        const Vector normalized=delta-r.scaled_center_offset;
        score.noalias()=r.basis.transpose()*normalized;
        forward.noalias()=r.basis.cwiseAbs().transpose()*(delta.cwiseAbs()+r.scaled_center_offset.cwiseAbs());
    }
    const double allowance=32.*eps*(static_cast<double>(r.dimension)+8.);
    std::vector<std::vector<Scaled>> terms;
    for(Index k=0;k<r.retained_order;++k){
        if(ordinary&&std::isnormal(score(k))&&std::isnormal(forward(k))&&std::abs(score(k))>allowance*forward(k))continue;
        // Exact original differencing exposes every retained binary
        // part of x-center before division by the represented variable
        // scale. Keep the separately represented normalized mean tail.
        // This is crucial when an enormous affine difference rounds
        // away its unit center, then cancels another variable's value.
        if(terms.empty()){
            terms.resize(static_cast<std::size_t>(r.dimension));
            for(Index j=0;j<r.dimension;++j)
                if(!projected_parts(x(j),r.center(j),r.variable_scales(j),r.snapshot_exponent,
                    r.scaled_center_offset(j),terms[static_cast<std::size_t>(j)]))
                    throw std::overflow_error("POD original difference could not be resolved");
        }
        const auto z=physical_reduce([&](auto emit){
            for(Index j=0;j<r.dimension;++j)
                for(const auto a:terms[static_cast<std::size_t>(j)])emit(a,split(r.basis(j,k)),split(1.));
        },true);
        if(!z)throw std::overflow_error("POD coordinate outside represented range");
        score(k)=*z;
    }
    if(!score.allFinite())throw std::overflow_error("POD coordinates outside range");
    return score;
}
Vector reconstruct_snapshot_pod(const SnapshotPODResult& r,const Vector& c){
    if(!valid_fit(r)||c.size()!=r.retained_order||!c.allFinite())throw std::invalid_argument("Invalid fitted POD or coordinates");
    const Vector z=r.basis*c+r.scaled_center_offset;
    const Vector forward=r.basis.cwiseAbs()*c.cwiseAbs()+r.scaled_center_offset.cwiseAbs();
    const double allowance=32.*eps*(static_cast<double>(r.retained_order)+8.);
    Vector x(r.dimension);
    for(Index j=0;j<r.dimension;++j){
        const double divisor=std::scalbn(r.variable_scales(j),r.snapshot_exponent);
        // Fused lift for normal physical units, guarded against severe
        // basis cancellation and cancellation against the affine center.
        // Wide exponents and subnormal results use the original exact
        // products below instead of a rounded intermediate.
        if(std::isnormal(divisor)&&std::isfinite(z(j))&&std::isfinite(forward(j))&&
            (std::abs(z(j))>allowance*forward(j)||forward(j)==0.)){
            const double reconstructed=std::fma(divisor,z(j),r.center(j));
            const double magnitude=std::abs(r.center(j))+divisor*forward(j);
            if(std::isnormal(reconstructed)&&std::isfinite(magnitude)&&std::abs(reconstructed)>allowance*magnitude){
                x(j)=reconstructed;continue;
            }
            if(reconstructed==0.&&magnitude==0.){x(j)=0.;continue;}
        }
        const auto scale=split(r.variable_scales(j));
        const auto physical=physical_reduce([&](auto emit){
            emit(split(r.center(j)),split(1.),split(1.));
            emit(shift(split(r.scaled_center_offset(j)),r.snapshot_exponent),scale,split(1.));
            for(Index k=0;k<r.retained_order;++k)
                emit(shift(split(c(k)),r.snapshot_exponent),split(r.basis(j,k)),scale);
        });
        if(!physical)throw std::overflow_error("Physical POD reconstruction outside range");
        x(j)=*physical;
    }
    return x;
}
} // namespace control_library
