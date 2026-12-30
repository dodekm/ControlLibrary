#include <control_library/multivariate_whiteness.hpp>
#include <control_library/statistics.hpp>

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

using namespace control_library;
namespace {
using Index=Eigen::Index;
void require(bool ok,const char* msg){if(!ok){std::cerr<<msg<<'\n';std::exit(1);}}
void success(const MultivariateWhitenessResult& result,const char* msg){
    if(!result.complete()){std::cerr<<msg<<": "<<result.message<<'\n';std::exit(1);}
}
void near(double a,double b,double tolerance,const char* label){
    if(!(std::abs(a-b)<=tolerance)){std::cerr<<label<<": "<<a<<" versus "<<b<<'\n';std::exit(1);}
}
void near_matrix(const Matrix& a,const Matrix& b,double tolerance,const char* label){
    require(a.rows()==b.rows()&&a.cols()==b.cols(),"Matrix shape mismatch");
    if((a-b).cwiseAbs().maxCoeff()>tolerance){std::cerr<<label<<": max difference "<<(a-b).cwiseAbs().maxCoeff()<<'\n';std::exit(1);}
}
Matrix independent_center(const Matrix& residuals){return residuals.rowwise()-residuals.colwise().mean();}
Matrix independent_channel(const Matrix& residuals){
    Matrix x=independent_center(residuals);
    for(Index j=0;j<x.cols();++j){const double norm=x.col(j).norm();if(norm>0.)x.col(j)/=norm;}
    return x;
}
// Independent sample-covariance Cholesky whitening, only for moderate full-rank
// fixtures. This shares neither SVD coordinates nor the lag implementation.
Matrix independent_scores(const Matrix& residuals){
    const Matrix x=independent_center(residuals);
    const Matrix covariance=x.transpose()*x;
    Eigen::LLT<Matrix> llt(covariance);require(llt.info()==Eigen::Success,"Reference covariance SPD");
    return llt.matrixL().solve(x.transpose()).transpose();
}
Matrix lag_reference(const Matrix& x,Index k){
    Matrix r=Matrix::Zero(x.cols(),x.cols());
    for(Index i=k;i<x.rows();++i)r.noalias()+=x.row(i).transpose()*x.row(i-k);
    return r;
}
double q_reference(const Matrix& unit_scores,Index max_lag){
    const double n=static_cast<double>(unit_scores.rows());double q=0.;
    for(Index k=1;k<=max_lag;++k)q+=n*(n+2.)*lag_reference(unit_scores,k).squaredNorm()/(n-static_cast<double>(k));
    return q;
}
double even_chi_square_tail(double q,Index degrees){
    require(degrees%2==0&&degrees>0,"Even chi-square reference");
    const double x=.5*q;double sum=1.,term=1.;
    for(Index j=1;j<degrees/2;++j){term*=x/static_cast<double>(j);sum+=term;}
    return std::exp(-x)*sum;
}
std::uint64_t reference_bounded(std::mt19937_64& random,std::uint64_t bound){
    // Independently derive accepted interval [remainder, 2^64) for unbiased modulo.
    const std::uint64_t remainder=(std::numeric_limits<std::uint64_t>::max()%bound+1)%bound;
    std::uint64_t draw=random();while(draw<remainder)draw=random();return draw%bound;
}
int permutation_reference(const Matrix& scores,Index lag,int repetitions,std::uint64_t seed){
    std::mt19937_64 random(seed);std::vector<Index> order(static_cast<std::size_t>(scores.rows()));
    Matrix permuted(scores.rows(),scores.cols());const double q=q_reference(scores,lag);int tail=0;
    for(int i=0;i<repetitions;++i){
        std::iota(order.begin(),order.end(),Index{0});
        for(Index k=scores.rows()-1;k>0;--k){
            const Index j=static_cast<Index>(reference_bounded(random,static_cast<std::uint64_t>(k)+1));
            std::swap(order[static_cast<std::size_t>(k)],order[static_cast<std::size_t>(j)]);
        }
        for(Index k=0;k<scores.rows();++k)permuted.row(k)=scores.row(order[static_cast<std::size_t>(k)]);
        const double value=q_reference(permuted,lag);
        const double ties=64.*std::numeric_limits<double>::epsilon()*std::max({1.,q,value});
        if(value>=q-ties)++tail;
    }
    return tail;
}

void exact_whiteness_rank_cutoff(){
    // Derive the boundary from the actual represented SVD on this build,
    // not frozen compiler-specific singular values or a relaxed tolerance.
    int positive=0,negative=0,equal=0;
    const auto probe=[&](const Matrix& x){
        MultivariateWhitenessOptions o;o.maximum_lag=1;o.relative_rank_tolerance=0.;
        o.correlation_method=ResidualCorrelationMethod::direct;
        const auto full=analyze_multivariate_whiteness(x,o);
        if(!full.complete()||full.covariance_rank!=2||full.centered_singular_values.size()!=2)return;
        const double a=full.centered_singular_values(0),b=full.centered_singular_values(1),tol=b/a;
        if(!(tol>0.&&tol<1.)||std::nextafter(tol,1.)>=1.||tol*a!=b)return;
        const double gap=std::fma(-tol,a,b);const Index expected=gap>0.?2:1;
        o.relative_rank_tolerance=tol;const auto tied=analyze_multivariate_whiteness(x,o);
        success(tied,"Represented rank cutoff boundary");
        require(tied.covariance_rank==expected&&tied.asymptotic_reference_available==(expected==2),"Strict represented cutoff product and full-rank nominal reference eligibility");
        require(tied.centered_singular_values==full.centered_singular_values,"Rank cutoff does not change SVD spectrum");
        for(std::size_t k=0;k<full.channel_lag_correlations.size();++k)
            require(tied.channel_lag_correlations[k]==full.channel_lag_correlations[k],"Original-channel correlations unchanged at rank boundary");
        if(gap>0.){
            ++positive;require(tied.statistic==full.statistic&&tied.asymptotic_p_value==full.asymptotic_p_value&&
                tied.lag_energies==full.lag_energies,"Recovered full rank returns the same full-dimensional statistic, not a rescaled tail");
            if(positive==1){o.permutations=7;const auto random_tied=analyze_multivariate_whiteness(x,o);o.relative_rank_tolerance=0.;const auto random_full=analyze_multivariate_whiteness(x,o);
                require(random_tied.complete()&&random_full.complete()&&random_tied.permutations_completed==random_full.permutations_completed&&
                    random_tied.permutation_exceedances==random_full.permutation_exceedances&&random_tied.permutation_p_value==random_full.permutation_p_value,
                    "Recovered rank preserves full-rank seeded permutation chronology");}
        }else if(gap<0.)++negative;else ++equal;
        o.permutations=0;o.relative_rank_tolerance=std::nextafter(tol,0.);
        const auto down=analyze_multivariate_whiteness(x,o);success(down,"Adjacent lower represented cutoff");
        require(down.covariance_rank==(std::fma(-o.relative_rank_tolerance,a,b)>0.?2:1),"Adjacent lower strict product");
        o.relative_rank_tolerance=std::nextafter(tol,1.);const auto up=analyze_multivariate_whiteness(x,o);success(up,"Adjacent upper represented cutoff");
        require(up.covariance_rank==(std::fma(-o.relative_rank_tolerance,a,b)>0.?2:1),"Adjacent upper strict product");
    };
    Matrix x(5,2);x<<5.,-1.,-2.,-2.,-5.,2.,1.,-2.,-4.,1.;probe(x);
    x.resize(4,2);x<<3.,2.,1.,5.,-5.,5.,3.,2.;probe(x);
    x<<-2.,-1.,-2.,-1.,-1.,-4.,1.,-1.;probe(x);
    std::mt19937_64 random(0x70b0);
    for(int k=0;k<256&&(positive<12||negative<12);++k){x.resize(4+k%8,2);for(Index i=0;i<x.size();++i)x.data()[i]=static_cast<double>(random()%11)-5.;probe(x);}
    require(positive>0&&negative>0,"Actual positive and negative represented cutoff ties exercised");
    std::cout<<"represented cutoff aliases positive="<<positive<<" negative="<<negative<<" exact equal="<<equal<<'\n';
}
void exact_mean_compression_paths(){
    // There are three separated dyadic components in this prefix: the third
    // cannot fit in a two-component error-free sum. Its signed cancellation
    // must not be discarded. Both channels have exact zero mean.
    Matrix x=Matrix::Zero(32,2);
    x(1,0)=1.;x(3,0)=0x1p-60;x(5,0)=0x1p-120;
    x(7,0)=-1.;x(9,0)=-0x1p-60;x(11,0)=-0x1p-120;
    x(5,1)=1.;x(11,1)=-1.;
    MultivariateWhitenessOptions o;o.maximum_lag=3;o.correlation_method=ResidualCorrelationMethod::direct;
    o.permutations=13;o.permutation_seed=56;
    const auto direct=analyze_multivariate_whiteness(x,o);success(direct,"Third-component exact mean replay");
    require(direct.covariance_rank==2&&direct.permutations_completed==13,"Exact mean replay retains rank and seeded calibration");
    near(direct.channel_lag_correlations[0](0,1)/0x1p-120,1.,4e-15,"Tiny original channel correlation retains third-component terms");
    o.include_channel_correlations=false;const auto white=analyze_multivariate_whiteness(x,o);
    success(white,"Third-component whitened-only analysis");
    require(white.statistic==direct.statistic&&white.centered_singular_values==direct.centered_singular_values&&
        white.permutation_exceedances==direct.permutation_exceedances,"Mean optimization independent of optional original diagnostics");
    // Cross both sides of the short-record guard with nonzero exact dyadic
    // means. The independent lag and covariance whitening reference remains
    // in the original centered sample coordinates.
    for(Index n:{Index{15},Index{16},Index{17},Index{64}}){
        x.resize(n,2);for(Index i=0;i<n;++i){x(i,0)=8.+double((i*3)%13)*0x1p-8;
            x(i,1)=-4.+double((i*7)%17)*0x1p-7;}
        o=MultivariateWhitenessOptions{};o.maximum_lag=3;
        o.correlation_method=ResidualCorrelationMethod::direct;
        const auto a=analyze_multivariate_whiteness(x,o);success(a,"Exact compression length boundary");
        const auto y=independent_channel(x);const auto z=independent_scores(x);
        for(Index k=0;k<=o.maximum_lag;++k)near_matrix(a.channel_lag_correlations[static_cast<std::size_t>(k)],lag_reference(y,k),2e-13,"Independent compressed mean channel lag");
        near(a.statistic,q_reference(z,o.maximum_lag),2e-11,"Independent compressed mean whitened statistic");
    }
}
void independent_dense_family(){
    std::mt19937_64 random(0xac26ULL);std::uniform_real_distribution<double> value(-1.,1.);
    double q_error=0.,energy_error=0.,channel_error=0.,fft_error=0.;
    for(int k=0;k<64;++k){
        const Index n=19+k%23,d=2+k%4,h=1+k%8;
        Matrix R(n,d);for(Index i=0;i<R.size();++i)R.data()[i]=value(random);
        // Nontrivial cross-channel contemporaneous covariance, plus offsets.
        for(Index j=1;j<d;++j)R.col(j)+=.4*R.col(j-1);
        for(Index j=0;j<d;++j)R.col(j).array()+=.1*(j+1);
        MultivariateWhitenessOptions options;options.maximum_lag=h;options.correlation_method=ResidualCorrelationMethod::direct;
        const auto direct=analyze_multivariate_whiteness(R,options);success(direct,"Direct independent dense case");
        options.correlation_method=ResidualCorrelationMethod::fft;
        const auto fft=analyze_multivariate_whiteness(R,options);success(fft,"FFT independent dense case");
        require(direct.covariance_rank==d&&fft.covariance_rank==d&&direct.asymptotic_reference_available&&
                fft.asymptotic_reference_available,"Full-rank reference availability");
        const Matrix scores=independent_scores(R),channels=independent_channel(R);
        const double q=q_reference(scores,h);
        near(direct.statistic,q,3e-10,"Independent Cholesky Q");near(fft.statistic,q,3e-10,"Independent FFT Q");
        q_error=std::max(q_error,std::abs(direct.statistic-q));
        for(Index j=0;j<=h;++j){
            const Matrix raw=lag_reference(channels,j),white=lag_reference(scores,j);
            near_matrix(direct.channel_lag_correlations[static_cast<std::size_t>(j)],raw,3e-13,"Independent channel orientation");
            near_matrix(fft.channel_lag_correlations[static_cast<std::size_t>(j)],raw,3e-13,"Independent FFT orientation");
            near_matrix(fft.whitened_lag_correlations[static_cast<std::size_t>(j)],direct.whitened_lag_correlations[static_cast<std::size_t>(j)],3e-13,"FFT/direct whitened matrices");
            near(direct.lag_energies(j),white.squaredNorm(),3e-13,"Independent lag energy");
            near(fft.lag_energies(j),white.squaredNorm(),3e-13,"Independent FFT energy");
            channel_error=std::max(channel_error,(direct.channel_lag_correlations[static_cast<std::size_t>(j)]-raw).cwiseAbs().maxCoeff());
            fft_error=std::max(fft_error,(fft.channel_lag_correlations[static_cast<std::size_t>(j)]-raw).cwiseAbs().maxCoeff());
            energy_error=std::max(energy_error,std::abs(direct.lag_energies(j)-white.squaredNorm()));
        }
    }
    std::cout<<"dense Cholesky reference families=64 max_q_error="<<q_error<<" max_energy_error="<<energy_error
             <<" max_direct_channel_error="<<channel_error<<" max_fft_channel_error="<<fft_error<<'\n';
}
}

int main(){
    Vector e(23);for(Index i=0;i<e.size();++i)e(i)=std::sin(.3*i)+.1*std::cos(.8*i)+1.2;
    Matrix R=e;
    MultivariateWhitenessOptions options;options.maximum_lag=5;options.fitted_degrees_of_freedom=1;
    auto fit=analyze_multivariate_whiteness(R,options);success(fit,"Scalar Ljung-Box reduction");
    near(fit.statistic,ljung_box_statistic(e,5),2e-13,"Scalar Q agreement");
    near(fit.asymptotic_p_value,ljung_box_p_value(e,5,1),2e-14,"Scalar p agreement");
    require(fit.asymptotic_degrees_of_freedom==4,"Explicit scalar fitted df");
    near(fit.asymptotic_p_value,even_chi_square_tail(fit.statistic,4),2e-14,"Independent chi-square even tail");
    const Vector rho=residual_autocorrelation(e,5);
    for(Index k=0;k<=5;++k){near(fit.channel_lag_correlations[static_cast<std::size_t>(k)](0,0),rho(k),2e-14,"Scalar lag agreement");}

    // A directed delay: current channel 1 follows past channel 0. Check both
    // off-diagonal directions independently, including FFT signed-lag indexing.
    R=Matrix::Zero(19,2);R(3,0)=1.;R(4,1)=1.;R(18,0)=.7;R(0,1)=-.4;
    options=MultivariateWhitenessOptions{};options.maximum_lag=6;options.correlation_method=ResidualCorrelationMethod::fft;
    fit=analyze_multivariate_whiteness(R,options);success(fit,"Delay orientation and no circular wrap");
    require(fit.used_fft_channels&&fit.used_fft_whitened,"Forced FFT route");
    const Matrix independent=independent_channel(R);
    for(Index k=0;k<=6;++k)near_matrix(fit.channel_lag_correlations[static_cast<std::size_t>(k)],lag_reference(independent,k),1e-14,"Independent linear directed correlation");
    require(fit.channel_lag_correlations[1](1,0)>.6&&std::abs(fit.channel_lag_correlations[1](0,1))<.2,"Current/past channel convention");
    options.fitted_degrees_of_freedom=2;
    fit=analyze_multivariate_whiteness(R,options);success(fit,"Multivariate explicit degrees");
    require(fit.asymptotic_degrees_of_freedom==22,"d-squared times lag minus fitted df");
    near(fit.asymptotic_p_value,even_chi_square_tail(fit.statistic,22),1e-13,"Independent multivariate chi-square tail");

    // The sample-whitened Frobenius energy is invariant to nonsingular linear
    // reparameterization of the contemporary residual channels.
    std::mt19937_64 random(0x621dULL);std::uniform_real_distribution<double> value(-1.,1.);
    R.resize(37,3);for(Index i=0;i<R.size();++i)R.data()[i]=value(random);
    options=MultivariateWhitenessOptions{};options.maximum_lag=7;
    const auto base=analyze_multivariate_whiteness(R,options);success(base,"Reference residual record");
    Matrix M(3,3);M<<2.,.5,-.4,0.,1.,.7,.3,0.,1.5;
    const auto mixed=analyze_multivariate_whiteness(R*M,options);success(mixed,"Nonsingular mixed channels");
    near(mixed.statistic,base.statistic,2e-12,"Whitened mixing invariant Q");
    Matrix units=R;units.col(0)*=0x1p900;units.col(1)*=0x1p-900;units.col(2)*=0x1p250;
    fit=analyze_multivariate_whiteness(units,options);success(fit,"Extreme independent channel units");
    near(fit.statistic,base.statistic,2e-12,"Whitened unit invariant Q");
    for(Index k=0;k<=7;++k)near_matrix(fit.channel_lag_correlations[static_cast<std::size_t>(k)],base.channel_lag_correlations[static_cast<std::size_t>(k)],2e-14,"Channel scale invariant matrices");

    // First large anchor can erase much smaller signed variations before
    // the shifted mean is removed. Original-channel diagnostics must retain
    // them without perturbing the previously computed whitening basis.
    Matrix tiny_tail(6,2);
    const double tail=0x1p-100;
    tiny_tail<<1.,0.,-1.,0.,0.,0.,tail,1.,-tail,-1.,0.,0.;
    MultivariateWhitenessOptions tail_options;tail_options.maximum_lag=2;
    tail_options.correlation_method=ResidualCorrelationMethod::direct;
    tail_options.compute_asymptotic_tail=false;
    const auto tail_fit=analyze_multivariate_whiteness(tiny_tail,tail_options);
    success(tail_fit,"Original-channel anchor-tail replay");
    require(tail_fit.covariance_rank==2,"Original-channel replay preserves established whitening rank");
    require(std::abs(tail_fit.channel_lag_correlations[0](0,1)/tail-1.)<2e-15,
            "Zero-lag original-axis correlation preserves tiny signed variation");
    require(std::abs(tail_fit.channel_lag_correlations[1](0,1)/tail+.5)<2e-15,
            "Directed positive lag preserves tiny signed variation");
    tail_options.include_channel_correlations=false;
    const auto no_channel=analyze_multivariate_whiteness(tiny_tail,tail_options);
    success(no_channel,"Whitened-only original anchor-tail fixture");
    require(no_channel.statistic==tail_fit.statistic&&no_channel.covariance_rank==tail_fit.covariance_rank&&
            no_channel.centered_singular_values.isApprox(tail_fit.centered_singular_values,0.),
            "Diagnostic replay never changes the whitened statistic or rank basis");
    // The true mean now is tail/12 and is not representable. Center the
    // exact original numerator before integer division, not a rounded mean.
    tiny_tail(4,0)=-.5*tail;
    tail_options.include_channel_correlations=true;
    const auto fractional=analyze_multivariate_whiteness(tiny_tail,tail_options);
    success(fractional,"Original-channel anchor-tail nonrepresentable mean replay");
    require(std::abs(fractional.channel_lag_correlations[0](0,1)/tail-.75)<2e-15,
            "Fractional-mean original-axis zero-lag correlation");
    require(std::abs(fractional.channel_lag_correlations[1](0,1)/tail+.25)<2e-15,
            "Fractional-mean original-axis directed positive lag");

    // Preserve representable within-spacing variations around huge offsets.
    Matrix pattern(16,2),offset(16,2);
    for(Index i=0;i<16;++i){pattern(i,0)=static_cast<double>(i%7);pattern(i,1)=-static_cast<double>((i*3)%11);
        offset(i,0)=0x1p900+0x1p848*pattern(i,0);offset(i,1)=-0x1p-700+0x1p-752*pattern(i,1);}
    options.maximum_lag=4;
    const auto known=analyze_multivariate_whiteness(pattern,options);success(known,"Within-spacing reference pattern");
    fit=analyze_multivariate_whiteness(offset,options);success(fit,"Huge-offset small centered variations");
    near(fit.statistic,known.statistic,2e-12,"Offset-invariant Q");
    for(Index k=0;k<=4;++k)near_matrix(fit.channel_lag_correlations[static_cast<std::size_t>(k)],known.channel_lag_correlations[static_cast<std::size_t>(k)],2e-14,"Offset-invariant channel correlations");

    R.resize(17,3);R.col(0)=e.head(17);R.col(1)=2.*R.col(0);R.col(2).setConstant(4.);
    options=MultivariateWhitenessOptions{};options.maximum_lag=3;options.relative_rank_tolerance=0.;options.permutations=49;
    fit=analyze_multivariate_whiteness(R,options);success(fit,"Rank-deficient retained-subspace diagnosis");
    require(fit.covariance_rank==1&&!fit.asymptotic_reference_available&&fit.asymptotic_degrees_of_freedom==0&&
        std::isnan(fit.asymptotic_p_value)&&fit.variable_channels[0]&&fit.variable_channels[1]&&!fit.variable_channels[2],"No false full covariance reference");
    require(fit.permutations_completed==49&&fit.permutation_p_value>0.&&fit.permutation_p_value<=1.,"Retained-subspace permutation reference");
    for(const auto& lag:fit.channel_lag_correlations)require(lag.col(2).isZero(0.)&&lag.row(2).isZero(0.),"Constant-channel placeholder flagged");
    near(fit.statistic,ljung_box_statistic(e.head(17),3),2e-13,"Duplicate channels do not inflate retained-subspace statistic");
    R.setConstant(2.);fit=analyze_multivariate_whiteness(R,options);
    require(!fit.complete()&&fit.covariance_rank==0&&std::isnan(fit.statistic)&&std::isnan(fit.asymptotic_p_value)&&
            fit.permutations_completed==0,"Constant residual does not establish whiteness");
    R.resize(3,5);for(Index i=0;i<R.size();++i)R.data()[i]=value(random);
    options=MultivariateWhitenessOptions{};options.maximum_lag=1;
    fit=analyze_multivariate_whiteness(R,options);success(fit,"Structural short-record covariance rank");
    require(fit.covariance_rank==2&&!fit.asymptotic_reference_available,"Centering rank at most N-1");

    // Independent seeded permutation test using Cholesky whitening and explicit
    // time-lag sums. The same row draws verify the actual exceedance count.
    R.resize(8,2);R<<1,0,2,1,-1,3,0,2,3,-2,-2,1,1,-1,0,-3;
    options=MultivariateWhitenessOptions{};options.maximum_lag=3;options.permutations=127;options.permutation_seed=2027;
    const auto score_reference=independent_scores(R);
    const int exceedances=permutation_reference(score_reference,3,127,2027);
    fit=analyze_multivariate_whiteness(R,options);success(fit,"Seeded direct row permutation");
    require(fit.permutation_exceedances==exceedances&&fit.permutations_completed==127,"Independent seeded exceedance count");
    near(fit.permutation_p_value,(exceedances+1.)/128.,0.,"Monte Carlo plus-one p-value");
    options.correlation_method=ResidualCorrelationMethod::fft;
    const auto perm_fft=analyze_multivariate_whiteness(R,options);success(perm_fft,"Seeded FFT row permutation");
    require(perm_fft.permutation_exceedances==exceedances,"Same permutation decisions via FFT");
    std::cout<<"seeded permutation exceedances="<<exceedances<<" /127 p="<<fit.permutation_p_value<<'\n';

    // Zero-padding boundary and the single-product last lag. In particular a
    // record with N+h exactly a power of two must not wrap a pair of endpoint
    // impulses into an admitted positive or negative lag.
    Matrix long_record(385,3);
    for(Index i=0;i<long_record.size();++i)long_record.data()[i]=value(random);
    long_record(0,0)=8.;long_record(384,1)=-7.;long_record(384,2)=6.;
    const Matrix long_channels=independent_channel(long_record);
    double long_error=0.;
    for(Index h:{Index{127},Index{128},Index{384}}) {
        MultivariateWhitenessOptions long_options;long_options.maximum_lag=h;
        long_options.compute_asymptotic_tail=false;long_options.correlation_method=ResidualCorrelationMethod::fft;
        const auto long_fit=analyze_multivariate_whiteness(long_record,long_options);
        success(long_fit,"Long zero-padded cross-FFT");
        require(long_fit.used_fft_whitened&&long_fit.used_fft_channels&&!long_fit.asymptotic_reference_available,
                "Long FFT and explicit no-reference option");
        for(Index lag=0;lag<=h;++lag) {
            const Matrix reference=lag_reference(long_channels,lag);
            near_matrix(long_fit.channel_lag_correlations[static_cast<std::size_t>(lag)],reference,3e-13,"Independent long linear directed lag");
            long_error=std::max(long_error,(long_fit.channel_lag_correlations[static_cast<std::size_t>(lag)]-reference).cwiseAbs().maxCoeff());
        }
        if(h==384) {
            long_options.correlation_method=ResidualCorrelationMethod::automatic;
            const auto automatic=analyze_multivariate_whiteness(long_record,long_options);
            success(automatic,"Automatic long-range cross-FFT");
            require(automatic.used_fft_channels&&automatic.used_fft_whitened,"Automatic route admitted long FFT");
            near(automatic.statistic,long_fit.statistic,1e-12,"Automatic/directly forced FFT statistic");
        }
    }
    std::cout<<"padding-boundary/last-lag directed checks max_error="<<long_error<<'\n';

    // Budget failures are explicit; automatic mode may choose direct products.
    options.permutations=0;options.maximum_fft_entries=10;
    bool invalid=false;try{analyze_multivariate_whiteness(R,options);}catch(const std::length_error&){invalid=true;}
    require(invalid,"Forced FFT budget guard");
    options.correlation_method=ResidualCorrelationMethod::automatic;
    fit=analyze_multivariate_whiteness(R,options);success(fit,"Automatic direct fallback");
    require(!fit.used_fft_channels&&!fit.used_fft_whitened,"No out-of-budget FFT");
    options.maximum_diagnostic_entries=16;
    invalid=false;try{analyze_multivariate_whiteness(R,options);}catch(const std::length_error&){invalid=true;}
    require(invalid,"Combined diagnostic matrix budget guard");
    options.include_channel_correlations=false;fit=analyze_multivariate_whiteness(R,options);success(fit,"Whitened-only output within budget");
    require(fit.channel_lag_correlations.empty()&&fit.whitened_lag_correlations.size()==4,"Explicit omit-channel option");
    options.fitted_degrees_of_freedom=1;options.permutations=1;invalid=false;
    try{analyze_multivariate_whiteness(R,options);}catch(const std::invalid_argument&){invalid=true;}
    require(invalid,"Permutation with fitted degree reference rejected");
    options=MultivariateWhitenessOptions{};R.resize(3,1);R<<0x1p900,0x1p-900,-0x1p900;
    fit=analyze_multivariate_whiteness(R,options);require(!fit.complete()&&fit.status==NumericalStatus::numerical_failure,"Unrepresentable within-channel scaling reported");
    exact_mean_compression_paths();
    independent_dense_family();
    exact_whiteness_rank_cutoff();
}
