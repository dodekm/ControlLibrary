#include <control_library/multivariate_whiteness.hpp>
#include <control_library/statistics.hpp>

#include "quadratic_cost_accumulator.hpp"
#include <Eigen/SVD>
#include <unsupported/Eigen/FFT>
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace control_library {
namespace {
using Index=Eigen::Index;
using Sum=detail::QuadraticCostAccumulator;

// Shift in reversible binary units before centering. An unrounded physical
// mean at a huge offset need not be representable, while the centered variation
// is perfectly well resolved. Exact signed sums of the shifted values avoid
// introducing a false small residual direction through mean accumulation.
double accumulated_mean(const Eigen::Ref<const Vector>& values) {
    Sum sum;
    const auto one=Sum::split(1.);
    for(Index i=0;i<values.size();++i)if(values(i)!=0.)sum.add(Sum::split(values(i)),one,1.,false);
    const auto total=sum.finish_scaled();
    return std::scalbn(total.fraction/static_cast<double>(values.size()),total.exponent);
}
double addition_error(double a,double b,double sum) {
    return std::abs(a)>=std::abs(b)?b-(sum-a):a-(sum-b);
}
// Preserve the exact represented sum with two represented components when
// every FastTwoSum residual fits in the second component. If a third
// component is needed, replay the original signed-binary accumulation rather
// than round it away. The final scaled reduction/division is unchanged.
double compressed_mean(const Eigen::Ref<const Vector>& values) {
    double hi=0.,lo=0.;
    for(Index i=0;i<values.size();++i) {
        const double v=values(i);
        if(v==0.)continue;
        const double next=hi+v;
        if(!std::isfinite(next))return accumulated_mean(values);
        const double e=addition_error(hi,v,next),low=lo+e;
        if(!std::isfinite(low)||addition_error(lo,e,low)!=0.)return accumulated_mean(values);
        hi=next;lo=low;
    }
    Sum sum;
    const auto one=Sum::split(1.);
    if(hi!=0.)sum.add(Sum::split(hi),one,1.,false);
    if(lo!=0.)sum.add(Sum::split(lo),one,1.,false);
    const auto total=sum.finish_scaled();
    return std::scalbn(total.fraction/static_cast<double>(values.size()),total.exponent);
}

double accurate_mean(const Eigen::Ref<const Vector>& values) {
    // The error-free transform behind this guard assumes round-to-nearest.
    // Retain the original reduction for short and non-nearest records.
    if(values.size()>=16&&std::fegetround()==FE_TONEAREST)return compressed_mean(values);
    return accumulated_mean(values);
}
bool normalized_channels(const Matrix& residuals,Matrix& x,std::vector<bool>& variable,
                         std::vector<bool>* channel_replay) {
    const Index n=residuals.rows(),d=residuals.cols();
    x.resize(n,d);variable.assign(static_cast<std::size_t>(d),false);
    if(channel_replay)channel_replay->assign(static_cast<std::size_t>(d),false);
    for(Index j=0;j<d;++j) {
        const double maximum=residuals.col(j).cwiseAbs().maxCoeff();
        if(maximum==0.){x.col(j).setZero();continue;}
        const int exponent=std::ilogb(maximum);
        const double anchor=std::scalbn(residuals(0,j),-exponent);
        for(Index i=0;i<n;++i) {
            const double original=residuals(i,j),v=std::scalbn(original,-exponent);
            if(!std::isfinite(v)||std::scalbn(v,exponent)!=original)return false;
            x(i,j)=v-anchor;
        }
        const double shift_mean=accurate_mean(x.col(j));
        x.col(j).array()-=shift_mean;
        const double tail_cutoff=64.*std::numeric_limits<double>::epsilon()*(std::abs(anchor)+std::abs(shift_mean));
        const double centered_max=x.col(j).cwiseAbs().maxCoeff();
        if(centered_max==0.){x.col(j).setZero();continue;}
        const int centered_exponent=std::ilogb(centered_max);
        for(Index i=0;i<n;++i) {
            const double original=x(i,j),v=std::scalbn(original,-centered_exponent);
            if(channel_replay && anchor!=0. && std::abs(original)<=tail_cutoff &&
               !(*channel_replay)[static_cast<std::size_t>(j)]) {
                // A large anchor can round a tiny physical variation away
                // before subtracting the shifted mean. Inspect only small
                // recentered entries; substantial lost shift bits mark this
                // original channel for diagnostic-only exact replay.
                const double raw=std::scalbn(residuals(i,j),-exponent);
                const double error=addition_error(raw,-anchor,raw-anchor);
                if(error!=0. && std::abs(original)<=32.*std::abs(error))
                    (*channel_replay)[static_cast<std::size_t>(j)]=true;
            }
            if(!std::isfinite(v)||(original!=0.&&v==0.))return false;
            x(i,j)=v;
        }
        // A second small mean correction in centered units, followed by unit
        // Euclidean column norm, makes the rank cutoff a correlation-space
        // test rather than a comparison of arbitrary measurement amplitudes.
        x.col(j).array()-=accurate_mean(x.col(j));
        const double norm=x.col(j).stableNorm();
        if(!(norm>0.)||!std::isfinite(norm))return false;
        x.col(j)/=norm;
        variable[static_cast<std::size_t>(j)]=true;
    }
    return x.allFinite();
}

// Add a represented value times the exact positive integer record length,
// with optional half-gap for adjacent-double midpoint comparisons.
void count_product(Sum& sum,std::uint64_t count,double value,double sign,bool half=false) {
    const auto v=Sum::split(value);
    const std::uint64_t low=count&0xffffffffULL,high=count>>32;
    if(low!=0)sum.add(Sum::split(static_cast<double>(low)),v,sign,half);
    if(high!=0)sum.add(Sum::split(std::scalbn(static_cast<double>(high),32)),v,sign,half);
}
bool odd_significand(double value) {
    const double x=std::abs(value);
    if(x<std::numeric_limits<double>::min())
        return (static_cast<std::uint64_t>(x/std::numeric_limits<double>::denorm_min())&1U)!=0;
    int exponent=0;
    const double f=std::frexp(x,&exponent);
    return (static_cast<std::uint64_t>(std::scalbn(f,std::numeric_limits<double>::digits))&1U)!=0;
}
double centered_quotient(const Sum& numerator,std::uint64_t count) {
    auto copy=numerator;
    const auto total=copy.finish_scaled();
    if(total.fraction==0.)return 0.;
    double q=std::scalbn(total.fraction/static_cast<double>(count),total.exponent);
    const double inf=std::numeric_limits<double>::infinity();
    // These are centered coordinates in common reversible binary units,
    // hence the final quotient is bounded in magnitude by four.
    for(int attempt=0;attempt<8;++attempt) {
        const double up=std::nextafter(q,inf),down=std::nextafter(q,-inf);
        const bool odd=odd_significand(q);
        const auto compare=[&](double gap){
            auto difference=numerator;
            count_product(difference,count,q,-1.);
            count_product(difference,count,gap,-1.,true);
            return difference.finish_scaled().fraction;
        };
        const double above=compare(up-q);
        if(above>0.||(above==0.&&odd)){q=up;continue;}
        const double below=compare(down-q);
        if(below<0.||(below==0.&&odd)){q=down;continue;}
        return q;
    }
    return std::numeric_limits<double>::quiet_NaN();
}

// Keep the pre-existing compressed replay path, independent of the primary
// normalization length and rounding guard.
double replay_mean(const Eigen::Ref<const Vector>& values) {
    return compressed_mean(values);
}

// Repair only original-channel diagnostics: the original input to the
// sample-whitening SVD, its retained coordinates and rank policy are untouched.
// Form each exact centered numerator n*v-sum(v) before division, rather than
// subtracting and then restoring a rounded large anchor. Efficiently use a
// directly representable mean when its exact integer equation is certified.
bool replay_channel_center(const Matrix& residuals,Index j,Matrix& channels) {
    const Index n=residuals.rows();
    const auto count=static_cast<std::uint64_t>(n);
    const int exponent=std::ilogb(residuals.col(j).cwiseAbs().maxCoeff());
    Sum negative_total;
    const auto one=Sum::split(1.);
    for(Index i=0;i<n;++i) {
        const double v=std::scalbn(residuals(i,j),-exponent);
        if(v!=0.)negative_total.add(Sum::split(v),one,-1.,false);
    }
    auto copy=negative_total;
    const auto total=copy.finish_scaled();
    const double mean=-std::scalbn(total.fraction/static_cast<double>(count),total.exponent);
    copy=negative_total;count_product(copy,count,mean,1.);
    const bool mean_exact=copy.finish_scaled().fraction==0.;
    // Sparse residual records often contain many zero entries. Their exact
    // centered numerator is identical, so round the value only once.
    const double centered_zero=mean_exact?-mean:centered_quotient(negative_total,count);
    for(Index i=0;i<n;++i) {
        const double v=std::scalbn(residuals(i,j),-exponent);
        if(v==0.)channels(i,j)=centered_zero;
        else if(mean_exact)channels(i,j)=v-mean;
        else {
            auto numerator=negative_total;
            count_product(numerator,count,v,1.);
            channels(i,j)=centered_quotient(numerator,count);
        }
        if(!std::isfinite(channels(i,j)))return false;
    }
    const double peak=channels.col(j).cwiseAbs().maxCoeff();
    if(!(peak>0.))return false;
    const int shift=std::ilogb(peak);
    for(Index i=0;i<n;++i) {
        const double original=channels(i,j),v=std::scalbn(original,-shift);
        if(!std::isfinite(v)||(original!=0.&&v==0.))return false;
        channels(i,j)=v;
    }
    channels.col(j).array()-=replay_mean(channels.col(j));
    const double norm=channels.col(j).stableNorm();
    if(!(norm>0.)||!std::isfinite(norm))return false;
    channels.col(j)/=norm;
    return channels.col(j).allFinite();
}

// The constant direction is explicitly removed using one Householder reflection.
// This reduces the SVD row dimension to N-1 and ensures its right covariance rank
// cannot include an artificial mean direction. Reflect the retained left singular
// vectors back into N sample coordinates: they are the sample-whitened scores
// divided by sqrt(N), up to an orthogonal rotation.
bool whitened_scores(const Matrix& x,double tolerance,Matrix& scores,Vector& singular,
                     Index& rank,double& cutoff) {
    const Index n=x.rows(),d=x.cols();
    Vector v=Vector::Constant(n,1./std::sqrt(static_cast<double>(n)));
    v(0)-=1.;v.normalize();
    const Eigen::RowVectorXd projection=v.transpose()*x;
    Matrix reduced=x.bottomRows(n-1)-2.*v.tail(n-1)*projection;
    Eigen::JacobiSVD<Matrix> svd(reduced,Eigen::ComputeThinU);
    if(svd.info()!=Eigen::Success||!svd.singularValues().allFinite()||!svd.matrixU().allFinite())return false;
    singular=svd.singularValues();
    cutoff=std::max(tolerance,4.*std::numeric_limits<double>::epsilon()*static_cast<double>(std::max(n,d)));
    rank=0;
    const double threshold=cutoff*singular(0);
    while(rank<singular.size()&&singular(rank)>threshold)++rank;
    // Strict comparison of represented singular values against the original
    // represented cutoff product: only a rounded equality can hide a positive
    // gap. Keep the SVD, cutoff floor and genuine equality policy unchanged.
    if(rank<singular.size()&&singular(rank)>0.&&singular(rank)==threshold){
        Sum margin;
        margin.add(Sum::split(singular(rank)),Sum::split(1.),1.,false);
        margin.add(Sum::split(cutoff),Sum::split(singular(0)),-1.,false);
        if(margin.finish_scaled().fraction>0.)
            while(rank<singular.size()&&singular(rank)==threshold)++rank;
    }
    if(rank==0){scores.resize(n,0);return true;}
    scores=Matrix::Zero(n,rank);
    scores.bottomRows(n-1)=svd.matrixU().leftCols(rank);
    const Eigen::RowVectorXd score_projection=v.transpose()*scores;
    scores.noalias()-=2.*v*score_projection;
    if(!scores.allFinite())return false;
    const double orthogonality=(scores.transpose()*scores-Matrix::Identity(rank,rank)).cwiseAbs().maxCoeff();
    const double mean_error=scores.colwise().sum().cwiseAbs().maxCoeff()/std::sqrt(static_cast<double>(n));
    const double error_limit=256.*std::numeric_limits<double>::epsilon()*static_cast<double>(std::max(n,d));
    return orthogonality<=error_limit&&mean_error<=error_limit;
}

std::size_t series_entries(Index dimension,Index lags,std::size_t budget) {
    const auto d=static_cast<std::size_t>(dimension),h=static_cast<std::size_t>(lags)+1U;
    if(d==0)return 0;
    if(d>budget/d||d*d>budget/h)throw std::length_error("Multivariate lag matrices exceed diagnostic budget");
    return d*d*h;
}

struct CorrelationPlan { bool fft{};Index length{}; };
CorrelationPlan correlation_plan(Index n,Index d,Index h,const MultivariateWhitenessOptions& options) {
    if(options.correlation_method==ResidualCorrelationMethod::direct)return {};
    const bool forced=options.correlation_method==ResidualCorrelationMethod::fft;
    const auto unavailable=[&](){
        if(forced)throw std::length_error("Required cross-FFT exceeds workspace or backend range");
        return CorrelationPlan{};
    };
    if(h>std::numeric_limits<Index>::max()-n)return unavailable();
    Index length=1;
    const Index needed=n+h;
    while(length<needed) {
        if(length>std::numeric_limits<int>::max()/2)return unavailable();
        length*=2;
    }
    if(length>std::numeric_limits<int>::max())return unavailable();
    const auto L=static_cast<std::size_t>(length),half=L/2+1,budget=options.maximum_fft_entries;
    // d spectra plus product spectrum, padded input and inverse scratch.
    if(L>budget/2||half>(budget-2*L)/(static_cast<std::size_t>(d)+1U))return unavailable();
    const double direct_work=static_cast<double>(h)*static_cast<double>(n);
    const double fft_work=static_cast<double>(length)*std::log2(static_cast<double>(length));
    if(!forced&&(h<16||direct_work<8.*fft_work))return {};
    return {true,length};
}

void allocate_lags(std::vector<Matrix>* matrices,Vector* energies,Index d,Index h) {
    if(matrices) {
        matrices->clear();matrices->reserve(static_cast<std::size_t>(h+1));
        for(Index k=0;k<=h;++k)matrices->emplace_back(Matrix::Zero(d,d));
    }
    if(energies)*energies=Vector::Zero(h+1);
}

bool direct_lags(const Matrix& x,Index h,std::vector<Matrix>* matrices,Vector* energies) {
    const Index n=x.rows(),d=x.cols();
    allocate_lags(matrices,energies,d,h);
    for(Index k=0;k<=h;++k) {
        // Current row/channel i, past column/channel j.
        Matrix cross=x.bottomRows(n-k).transpose()*x.topRows(n-k);
        if(!cross.allFinite())return false;
        if(energies)(*energies)(k)=cross.squaredNorm();
        if(matrices)(*matrices)[static_cast<std::size_t>(k)]=std::move(cross);
    }
    return !energies||energies->allFinite();
}

bool fft_lags(const Matrix& x,Index h,Index length,std::vector<Matrix>* matrices,Vector* energies) {
    const Index n=x.rows(),d=x.cols();
    allocate_lags(matrices,energies,d,h);
    // Enough zero padding for every desired positive and negative lag. One
    // forward transform per column and one inverse per unordered channel pair
    // suffice: the opposite directed correlation is its negative circular lag.
    Eigen::FFT<double> fft;fft.SetFlag(Eigen::FFT<double>::HalfSpectrum);
    std::vector<Eigen::VectorXcd> spectrum(static_cast<std::size_t>(d));
    Vector padded=Vector::Zero(length);
    for(Index j=0;j<d;++j) {
        padded.head(n)=x.col(j);
        fft.fwd(spectrum[static_cast<std::size_t>(j)],padded);
        if(!spectrum[static_cast<std::size_t>(j)].allFinite())return false;
    }
    Eigen::VectorXcd product(length/2+1);Vector correlations(length);
    for(Index i=0;i<d;++i)for(Index j=i;j<d;++j) {
        product=spectrum[static_cast<std::size_t>(i)].array()*
                spectrum[static_cast<std::size_t>(j)].conjugate().array();
        product(0)=std::complex<double>(product(0).real(),0.);
        product(length/2)=std::complex<double>(product(length/2).real(),0.);
        fft.inv(correlations,product,length);
        if(!correlations.allFinite())return false;
        for(Index k=0;k<=h;++k) {
            const double forward=correlations(k);
            if(matrices)(*matrices)[static_cast<std::size_t>(k)](i,j)=forward;
            if(energies)(*energies)(k)+=forward*forward;
            if(i!=j) {
                const double reverse=correlations(k==0?0:length-k);
                if(matrices)(*matrices)[static_cast<std::size_t>(k)](j,i)=reverse;
                if(energies)(*energies)(k)+=reverse*reverse;
            }
        }
    }
    return !energies||energies->allFinite();
}
bool lag_correlations(const Matrix& data,Index h,const CorrelationPlan& plan,
                      std::vector<Matrix>* matrices,Vector* energies) {
    return plan.fft?fft_lags(data,h,plan.length,matrices,energies):direct_lags(data,h,matrices,energies);
}

double portmanteau(const Vector& energies,Index count,Vector* contributions=nullptr) {
    const double n=static_cast<double>(count),weight=n*(n+2.);
    double sum=0.,correction=0.;
    if(contributions)*contributions=Vector::Zero(energies.size());
    for(Index lag=1;lag<energies.size();++lag) {
        const double term=weight*energies(lag)/(n-static_cast<double>(lag));
        if(contributions)(*contributions)(lag)=term;
        const double next=sum+term;
        correction+=(sum>=term)?(sum-next)+term:(term-next)+sum;
        sum=next;
    }
    return sum+correction;
}

// Unbiased bounded integer selection using the standardized mt19937_64
// engine, not a platform-specific uniform_integer_distribution/shuffle.
std::uint64_t uniform_below(std::mt19937_64& random,std::uint64_t bound) {
    const std::uint64_t threshold=(std::uint64_t{0}-bound)%bound;
    std::uint64_t x;
    do{x=random();}while(x<threshold);
    return x%bound;
}
void permute_rows(const Matrix& scores,Matrix& permuted,std::vector<Index>& order,std::mt19937_64& random) {
    std::iota(order.begin(),order.end(),Index{0});
    for(Index i=scores.rows()-1;i>0;--i) {
        const Index j=static_cast<Index>(uniform_below(random,static_cast<std::uint64_t>(i)+1U));
        std::swap(order[static_cast<std::size_t>(i)],order[static_cast<std::size_t>(j)]);
    }
    for(Index i=0;i<scores.rows();++i)permuted.row(i)=scores.row(order[static_cast<std::size_t>(i)]);
}
bool permutation_tail(const Matrix& scores,const CorrelationPlan& plan,const MultivariateWhitenessOptions& options,
                      MultivariateWhitenessResult& result) {
    if(options.permutations==0)return true;
    Matrix permuted(scores.rows(),scores.cols());
    std::vector<Index> order(static_cast<std::size_t>(scores.rows()));
    std::mt19937_64 random(options.permutation_seed);Vector energies;
    // The sample covariance, mean and whitened subspace are unchanged by row
    // permutations. Reorder orthonormal scores; never re-fit a model or
    // re-estimate a whitening transform on each permutation.
    for(int k=0;k<options.permutations;++k) {
        permute_rows(scores,permuted,order,random);
        if(!lag_correlations(permuted,options.maximum_lag,plan,nullptr,&energies))return false;
        const double q=portmanteau(energies,scores.rows());
        if(!std::isfinite(q))return false;
        const double ties=64.*std::numeric_limits<double>::epsilon()*std::max({1.,q,result.statistic});
        if(q>=result.statistic-ties)++result.permutation_exceedances;
        ++result.permutations_completed;
    }
    result.permutation_p_value=(static_cast<double>(result.permutation_exceedances)+1.)/
                               (static_cast<double>(result.permutations_completed)+1.);
    return true;
}
} // namespace

MultivariateWhitenessResult analyze_multivariate_whiteness(
    const Matrix& residuals,const MultivariateWhitenessOptions& options) {
    const Index n=residuals.rows(),d=residuals.cols(),h=options.maximum_lag;
    if(n<2||d<1||h<1||h>=n||!residuals.allFinite()||
       !std::isfinite(options.relative_rank_tolerance)||options.relative_rank_tolerance<0.||
       options.relative_rank_tolerance>=1.||options.fitted_degrees_of_freedom<0||
       options.permutations<0||(options.permutations>0&&options.fitted_degrees_of_freedom!=0)||
       options.maximum_diagnostic_entries==0||options.maximum_fft_entries==0||
       (options.correlation_method!=ResidualCorrelationMethod::automatic&&
        options.correlation_method!=ResidualCorrelationMethod::direct&&options.correlation_method!=ResidualCorrelationMethod::fft))
        throw std::invalid_argument("Invalid multivariate whiteness record or options");
    if(d>std::numeric_limits<Index>::max()/d||d*d>std::numeric_limits<Index>::max()/h)
        throw std::length_error("Nominal multivariate portmanteau degrees of freedom outside index range");
    const Index nominal=d*d*h;
    if(options.fitted_degrees_of_freedom>=nominal)
        throw std::invalid_argument("Fitted degree subtraction must be below nominal multivariate degrees of freedom");
    MultivariateWhitenessResult result;result.sample_count=n;result.channel_count=d;
    const std::size_t channel_entries=options.include_channel_correlations?
        series_entries(d,h,options.maximum_diagnostic_entries):0;
    Matrix channels,scores;std::vector<bool> channel_replay;
    if(!normalized_channels(residuals,channels,result.variable_channels,
                            options.include_channel_correlations?&channel_replay:nullptr)) {
        result.message="Centered residual channel is outside resolved numerical range";return result;
    }
    if(!whitened_scores(channels,options.relative_rank_tolerance,scores,result.centered_singular_values,
                        result.covariance_rank,result.effective_relative_rank_tolerance)) {
        result.message="Residual sample-whitening factorization or orthogonality check failed";return result;
    }
    if(result.covariance_rank==0) {
        result.message="No variable residual direction; whiteness statistic is undefined";return result;
    }
    series_entries(result.covariance_rank,h,options.maximum_diagnostic_entries-channel_entries);
    const auto score_plan=correlation_plan(n,scores.cols(),h,options);
    result.used_fft_whitened=score_plan.fft;
    if(!lag_correlations(scores,h,score_plan,&result.whitened_lag_correlations,&result.lag_energies)) {
        result.message="Whitened lag reduction failed";return result;
    }
    if(options.include_channel_correlations) {
        for(Index j=0;j<d;++j)if(channel_replay[static_cast<std::size_t>(j)] &&
                                 !replay_channel_center(residuals,j,channels)) {
            result.message="Original-channel exact centering replay failed";return result;
        }
        const auto channel_plan=correlation_plan(n,d,h,options);
        result.used_fft_channels=channel_plan.fft;
        if(!lag_correlations(channels,h,channel_plan,&result.channel_lag_correlations,nullptr)) {
            result.message="Original-channel lag reduction failed";return result;
        }
    }
    result.statistic=portmanteau(result.lag_energies,n,&result.lag_contributions);
    if(!std::isfinite(result.statistic)) {result.message="Portmanteau statistic outside numerical range";return result;}
    if(result.covariance_rank==d&&options.compute_asymptotic_tail) {
        result.asymptotic_degrees_of_freedom=nominal-options.fitted_degrees_of_freedom;
        try {
            result.asymptotic_p_value=chi_square_survival_probability(result.statistic,result.asymptotic_degrees_of_freedom);
        } catch(const std::runtime_error&) {
            result.message="Asymptotic chi-square upper-tail evaluation failed";return result;
        }
        if(!std::isfinite(result.asymptotic_p_value)||result.asymptotic_p_value<0.||result.asymptotic_p_value>1.) {
            result.asymptotic_p_value=std::numeric_limits<double>::quiet_NaN();
            result.message="Asymptotic chi-square upper-tail evaluation is not representable";return result;
        }
        result.asymptotic_reference_available=true;
    } else if(result.covariance_rank<d) {
        result.message="Rank-deficient residual covariance; statistic is retained-subspace only, full-rank chi-square reference unavailable";
    }
    if(!permutation_tail(scores,score_plan,options,result)) {
        result.message="Permutation calibration failed";return result;
    }
    result.status=NumericalStatus::success;
    return result;
}

} // namespace control_library
