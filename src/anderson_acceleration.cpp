#include <control_library/anderson_acceleration.hpp>

#include "quadratic_cost_accumulator.hpp"
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <deque>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {
using Sum = detail::QuadraticCostAccumulator;
constexpr double eps = std::numeric_limits<double>::epsilon();
constexpr double tiny = std::numeric_limits<double>::denorm_min();

// Signed binary significand/exponent. A scaled residual can span twice the
// physical double exponent range, so do not divide physical doubles first.
using Scaled = Sum::Scaled;
Scaled split(double x) {
    int e = 0;
    const double m = std::frexp(x, &e);
    return {m,e};
}
Scaled ratio(Scaled x, double scale) {
    if (x.fraction == 0.) return {};
    const auto s = split(scale);
    auto q = split(x.fraction/s.fraction);
    q.exponent += x.exponent-s.exponent;
    return q;
}
Scaled multiply(Scaled x, double factor) {
    if (x.fraction == 0.) return {};
    const auto a = split(factor);
    auto q = split(x.fraction*a.fraction);
    q.exponent += x.exponent+a.exponent;
    return q;
}
// Distinguish reliable floating-point ordering from near ties. Zero is
// unambiguous against any nonzero represented magnitude.
int estimated_order(Scaled a,Scaled b) {
    if (a.fraction==0. || b.fraction==0.)
        return (a.fraction>0.)-(b.fraction>0.);
    const int exponent=std::max(a.exponent,b.exponent);
    const double x=std::scalbn(a.fraction,a.exponent-exponent);
    const double y=std::scalbn(b.fraction,b.exponent-exponent);
    const double error=32.*eps*std::max(x,y);
    return x-y>error?1:(y-x>error?-1:0);
}
Scaled difference(double a,double b) {
    const double r = a-b;
    if (std::isfinite(r)) return split(r);
    Sum sum;
    const auto one = Sum::split(1.);
    sum.add(Sum::split(a),one,1.,false);
    sum.add(Sum::split(b),one,-1.,false);
    return sum.finish_scaled();
}

// Convex physical interpolation, not x + beta*(g-x) when that difference
// overflows. Preserve the represented residual through severe cancellation.
double relaxed(double x,double g,double beta) {
    if (beta == 1.) return g;
    if (x==g) return x;
    const double r = g-x;
    const double v = std::fma(beta,r,x);
    const double magnitude = std::abs(x)+beta*std::abs(r);
    if (std::isfinite(v) && std::isfinite(magnitude) &&
        std::abs(v)>64.*eps*magnitude) return v;
    Sum sum;
    const auto one = Sum::split(1.);
    sum.add(Sum::split(x),one,1.,false);
    sum.add(Sum::split(g),Sum::split(beta),1.,false);
    sum.add(Sum::split(x),Sum::split(beta),-1.,false);
    return sum.finish();
}

struct Point {
    Vector x, image, relaxed_image;
    std::vector<Scaled> residual;
    Scaled norm;
    Eigen::Index norm_index{0};
};

// Sign of |G_i(x)-x_i|/scale_i - factor*|G_j(y)-y_j|/scale_j.
// Cross-multiply positive scales and expand both represented differences,
// without overflowing their products or rounding a near-tied quotient.
int exact_order(const Point& a,Eigen::Index i,const Point& b,Eigen::Index j,
                const Vector& scales,double factor) {
    const double ai=a.image(i), ax=a.x(i), bi=b.image(j), bx=b.x(j);
    // Equal positive scales and the same unordered pair of finite represented
    // operands prove identical absolute differences without forming either
    // difference or product. This is exact equality, including reversed
    // operands and signed zeros; rounded quotient ties with different data
    // still require the original signed-binary comparison.
    if(factor==1.&&scales(i)==scales(j)&&
       ((ai==bi&&ax==bx)||(ai==bx&&ax==bi)))return 0;
    const double sa=ai>=ax?1.:-1., sb=bi>=bx?factor:-factor;
    const auto si=Sum::split(scales(i)),sj=Sum::split(scales(j));
    Sum sum;
    sum.add(Sum::split(ai),sj,sa,false);
    sum.add(Sum::split(ax),sj,-sa,false);
    sum.add(Sum::split(bi),si,-sb,false);
    sum.add(Sum::split(bx),si,sb,false);
    const double difference=sum.finish_scaled().fraction;
    return (difference>0.)-(difference<0.);
}

int norm_order(const Point& a,const Point& b,const Vector& scales,double factor) {
    const auto scaled_b=multiply(b.norm,factor);
    const int estimated=estimated_order(a.norm,scaled_b);
    if(estimated!=0)return estimated;
    if(a.norm.fraction==0.&&b.norm.fraction==0.)return 0;
    return exact_order(a,a.norm_index,b,b.norm_index,scales,factor);
}

std::optional<Point> evaluate(const VectorMap& map,const Vector& scales,Vector x,double beta,
                              AndersonAccelerationResult& result) {
    ++result.evaluations;
    Vector image;
    try {
        image = map(x);
    } catch (const std::domain_error&) {
        return std::nullopt;
    } catch (const NonfiniteEvaluation&) {
        return std::nullopt;
    }
    if (image.size()!=x.size())
        throw std::invalid_argument("Anderson fixed-point map requires equal input and output dimensions");
    if (!image.allFinite()) return std::nullopt;
    Point point{std::move(x),std::move(image),Vector(scales.size()),
        std::vector<Scaled>(static_cast<std::size_t>(scales.size())),{}};
    for (Eigen::Index i=0;i<scales.size();++i) {
        const auto r = ratio(difference(point.image(i),point.x(i)),scales(i));
        point.residual[static_cast<std::size_t>(i)] = r;
        const Scaled abs_r{std::abs(r.fraction),r.exponent};
        const int estimated=estimated_order(abs_r,point.norm);
        if(estimated>0||(estimated==0&&abs_r.fraction!=0.&&
           exact_order(point,i,point,point.norm_index,scales,1.)>0)) {
            point.norm=abs_r;point.norm_index=i;
        }
        point.relaxed_image(i)=relaxed(point.x(i),point.image(i),beta);
    }
    return point;
}

// The rounded residual quotient is only a merit diagnostic. Check the
// physical inequality |G_i(x)-x_i| <= tolerance*scale_i, including the
// residual subtraction and represented product, exactly at ambiguous bounds.
bool meets(const Point& point,const Vector& scales,double tolerance) {
    for (Eigen::Index i=0;i<scales.size();++i) {
        const double a=point.image(i), b=point.x(i);
        if (a==b) continue;
        const double r=std::abs(a-b), bound=tolerance*scales(i);
        const double error=16.*eps*std::max(r,bound)+16.*tiny;
        const double margin=r-bound;
        if (std::isfinite(margin)&&std::isfinite(error)) {
            if (margin < -error) continue;
            if (margin > error) return false;
        }
        Sum sum;
        const auto one=Sum::split(1.);
        const double sign=a>b?1.:-1.;
        sum.add(Sum::split(a),one,sign,false);
        sum.add(Sum::split(b),one,-sign,false);
        sum.add(Sum::split(tolerance),Sum::split(scales(i)),-1.,false);
        if (sum.finish_scaled().fraction>0.) return false;
    }
    return true;
}

bool valid(const AndersonAccelerationOptions& o,Eigen::Index n) {
    return o.maximum_evaluations>0 && o.maximum_backtracking_trials>0 &&
        std::isfinite(o.residual_tolerance) && o.residual_tolerance>0. &&
        std::isfinite(o.damping) && o.damping>0. && o.damping<=1. &&
        std::isfinite(o.acceptance_factor) && o.acceptance_factor>0. && o.acceptance_factor<=1. &&
        (o.rank_tolerance==-1. || (std::isfinite(o.rank_tolerance) &&
          o.rank_tolerance>=0. && o.rank_tolerance<1.)) &&
        std::isfinite(o.coefficient_limit) && o.coefficient_limit>0. &&
        (o.residual_scales.size()==0 || (o.residual_scales.size()==n &&
          o.residual_scales.allFinite() && o.residual_scales.minCoeff()>0.));
}

std::optional<Vector> normalized(const Point& p,int exponent) {
    Vector r(p.x.size());
    for (Eigen::Index i=0;i<r.size();++i) {
        const auto a=p.residual[static_cast<std::size_t>(i)];
        r(i)=std::scalbn(a.fraction,a.exponent-exponent);
        if (!std::isfinite(r(i)) || (a.fraction!=0. && r(i)==0.)) return std::nullopt;
    }
    return r;
}

// Type-II Anderson: minimize ||D_F gamma - F_k|| in scaled coordinates,
// D_F columns are consecutive residual differences. The damped-map secants
// use identical coefficients in original decision coordinates:
// x_trial = P_k - D_P gamma where P_j = x_j + beta F_j.
std::optional<Vector> accelerated(const std::deque<Point>& history,const Point& current,
                                 const AndersonAccelerationOptions& options,
                                 AndersonAccelerationResult& result) {
    const Eigen::Index m=static_cast<Eigen::Index>(history.size());
    const Eigen::Index n=current.x.size();
    if (m==0) return std::nullopt;
    int exponent=current.norm.exponent;
    for (const auto& p:history)
        if (p.norm.fraction!=0.) exponent=std::max(exponent,p.norm.exponent);
    const auto at=[&](Eigen::Index i)->const Point& {
        return i==m?current:history[static_cast<std::size_t>(i)];
    };
    Matrix Y(n,m);
    auto previous=normalized(at(0),exponent);
    if (!previous) return std::nullopt;
    auto q=normalized(current,exponent);
    if (!q) return std::nullopt;
    for (Eigen::Index j=0;j<m;++j) {
        auto next=j+1==m?q:normalized(at(j+1),exponent);
        if (!next) return std::nullopt;
        Y.col(j)=*next-*previous;
        previous=std::move(next);
    }
    const double ymax=Y.cwiseAbs().maxCoeff();
    if (ymax==0.) {
        result.last_rank=0;
        ++result.rank_deficient_histories;
        return std::nullopt;
    }
    // Normalize the secant system itself as well; near-constant residuals
    // should not send subnormal pivots to the small dense SVD.
    const int ye=std::ilogb(ymax);
    for (Eigen::Index j=0;j<m;++j)
        for (Eigen::Index i=0;i<n;++i) {
            const double a=Y(i,j);
            Y(i,j)=std::scalbn(a,-ye);
            if (a!=0. && Y(i,j)==0.) return std::nullopt;
        }
    for (Eigen::Index i=0;i<q->size();++i) {
        const double a=(*q)(i);
        (*q)(i)=std::scalbn(a,-ye);
        if (!std::isfinite((*q)(i)) || (a!=0. && (*q)(i)==0.)) return std::nullopt;
    }
    if (!Y.allFinite()) return std::nullopt;
    ++result.factorizations;
    Eigen::JacobiSVD<Matrix> svd(Y,Eigen::ComputeThinU|Eigen::ComputeThinV);
    if (svd.info()!=Eigen::Success || !svd.singularValues().allFinite()) return std::nullopt;
    const auto& singular=svd.singularValues();
    const double cutoff=options.rank_tolerance<0.?
        std::max(1e-12,64.*eps*static_cast<double>(std::max(n,m))):options.rank_tolerance;
    Eigen::Index rank=0;
    while(rank<singular.size()&&singular(rank)>cutoff*singular(0))++rank;
    result.last_rank=rank;
    if (rank<m) ++result.rank_deficient_histories;
    if (rank==0) return std::nullopt;
    Vector coordinates=svd.matrixU().leftCols(rank).transpose()*(*q);
    coordinates.array()/=singular.head(rank).array();
    const Vector gamma=svd.matrixV().leftCols(rank)*coordinates;
    if (!gamma.allFinite() || gamma.cwiseAbs().maxCoeff()>options.coefficient_limit)
        return std::nullopt;
    Vector trial(n);
    for(Eigen::Index i=0;i<n;++i) {
        double value=current.relaxed_image(i);
        double magnitude=std::abs(value);
        for(Eigen::Index j=0;j<m;++j) {
            const double d=at(j+1).relaxed_image(i)-at(j).relaxed_image(i);
            value=std::fma(-gamma(j),d,value);
            magnitude+=std::abs(gamma(j)*d);
        }
        if (!std::isfinite(value)||!std::isfinite(magnitude)||
            std::abs(value)<=64.*eps*static_cast<double>(m+1)*magnitude) {
            Sum sum;
            const auto one=Sum::split(1.);
            sum.add(Sum::split(current.relaxed_image(i)),one,1.,false);
            for(Eigen::Index j=0;j<m;++j) {
                const auto coefficient=Sum::split(gamma(j));
                sum.add(Sum::split(at(j).relaxed_image(i)),coefficient,1.,false);
                sum.add(Sum::split(at(j+1).relaxed_image(i)),coefficient,-1.,false);
            }
            value=sum.finish();
        }
        trial(i)=value;
    }
    if (!trial.allFinite()) return std::nullopt;
    return trial;
}

bool acceptable(const Point& base,const Point& trial,const Vector& scales,
                const AndersonAccelerationOptions& o,double factor) {
    if (meets(trial,scales,o.residual_tolerance)) return true;
    if(norm_order(trial,base,scales,1.)>=0)return false;
    return factor==1.||norm_order(trial,base,scales,factor)<=0;
}

} // namespace

AndersonAccelerationResult solve_fixed_point_anderson(
    const VectorMap& map,const Vector& initial,const AndersonAccelerationOptions& options) {
    const Eigen::Index n=initial.size();
    if(!map||n==0||!initial.allFinite()||!valid(options,n))
        throw std::invalid_argument("Invalid Anderson fixed-point problem or options");
    const Vector scales=options.residual_scales.size()==0?Vector::Ones(n):options.residual_scales;
    AndersonAccelerationResult result;
    result.solution=initial;
    auto first=evaluate(map,scales,initial,options.damping,result);
    if(!first)return result;
    Point current=std::move(*first);
    std::deque<Point> history;
    const std::size_t depth=std::min(options.history_depth,static_cast<std::size_t>(n));
    const auto publish=[&]() {
        result.solution=current.x;
        result.map_value=current.image;
        result.residual=current.image-current.x;
        result.scaled_residual_norm=std::scalbn(current.norm.fraction,current.norm.exponent);
    };
    while(true) {
        if(meets(current,scales,options.residual_tolerance)) {
            result.status=NumericalStatus::success;publish();return result;
        }
        if(result.iterations==options.maximum_iterations||
           result.evaluations==options.maximum_evaluations) {
            result.status=NumericalStatus::max_iterations;publish();return result;
        }
        std::optional<Point> accepted;
        bool accelerated_step=false;
        bool had_invalid=false,had_valid=false;
        std::optional<Vector> evaluated_acceleration;
        std::optional<Point> rejected_acceleration_point;
        const auto same_as_current=[&](const Vector& x) {
            return (x.array()==current.x.array()).all();
        };
        if(!history.empty()) {
            auto proposal=accelerated(history,current,options,result);
            if(proposal && !same_as_current(*proposal)) {
                evaluated_acceleration=*proposal;
                auto trial=evaluate(map,scales,std::move(*proposal),options.damping,result);
                had_valid=trial.has_value();had_invalid=!had_valid;
                if(trial&&acceptable(current,*trial,scales,options,options.acceptance_factor)) {
                    accepted=std::move(trial);accelerated_step=true;
                } else {
                    if(trial)rejected_acceleration_point=std::move(trial);
                    ++result.rejected_evaluations;
                }
            }
            if(!accepted) {
                ++result.rejected_accelerations;++result.restarts;history.clear();
            }
        }
        double beta=options.damping;
        std::optional<Vector> previous_trial;
        if(!accepted) for(std::size_t k=0;k<options.maximum_backtracking_trials;++k) {
            Vector x(n);
            if(k==0)x=current.relaxed_image;
            else for(Eigen::Index i=0;i<n;++i)x(i)=relaxed(current.x(i),current.image(i),beta);
            if(same_as_current(x))break;
            if(!x.allFinite()) {had_invalid=true;}
            else if(evaluated_acceleration&&(x.array()==evaluated_acceleration->array()).all()) {
                // A stricter acceleration factor can reject a perfectly
                // valid Picard decrease. Reuse its actual callback result.
                if(rejected_acceleration_point&&acceptable(current,*rejected_acceleration_point,scales,options,1.)) {
                    accepted=std::move(rejected_acceleration_point);break;
                }
            } else if(!previous_trial||(x.array()!=previous_trial->array()).any()) {
                if(result.evaluations==options.maximum_evaluations)break;
                previous_trial=x;
                auto trial=evaluate(map,scales,std::move(x),options.damping,result);
                if(trial) {
                    had_valid=true;
                    if(acceptable(current,*trial,scales,options,1.)) {
                        accepted=std::move(trial);break;
                    }
                } else had_invalid=true;
                ++result.rejected_evaluations;
            }
            beta*=.5;
            if(beta==0.)break;
        }
        if(!accepted) {
            result.status=result.evaluations==options.maximum_evaluations?NumericalStatus::max_iterations:
                (had_invalid&&!had_valid?NumericalStatus::numerical_failure:NumericalStatus::tolerance_not_met);
            publish();return result;
        }
        if(depth>0) {
            if(history.size()==depth)history.pop_front();
            history.push_back(std::move(current));
        }
        current=std::move(*accepted);
        ++result.iterations;
        if(accelerated_step)++result.accelerated_steps;
        else ++result.picard_steps;
    }
}

} // namespace control_library
