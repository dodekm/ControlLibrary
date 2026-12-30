#include <control_library/recursive_residual_diagnostics.hpp>
#include <Eigen/Cholesky>
#include <Eigen/QR>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

using namespace control_library;
namespace {
Vector v(std::initializer_list<double> list){Vector x(static_cast<Eigen::Index>(list.size()));Eigen::Index i=0;for(double a:list)x(i++)=a;return x;}
void require(bool b,const char* why){if(!b)throw std::runtime_error(why);}
template<class F> void invalid(F fn){try{fn();}catch(const std::invalid_argument&){return;}throw std::runtime_error("Expected invalid input");}
double reference(const Matrix& X,const Vector& y,Eigen::Index row){
    const Matrix prior=X.topRows(row);const Vector prior_y=y.head(row),x=X.row(row).transpose();
    const Vector fit=prior.colPivHouseholderQr().solve(prior_y);
    // Independent ordinary-range leverage reference; normal matrix used
    // only in the analytical/reference test and never in production.
    const Matrix info=prior.transpose()*prior;
    const double h=x.dot(info.ldlt().solve(x));
    return (y(row)-x.dot(fit))/std::sqrt(1.+h);
}
void analytic(){
    const Matrix X=Matrix::Ones(5,1);const auto y=v({1.,3.,5.,2.,-1.});
    const auto out=analyze_recursive_residuals(X,y,2);
    require(out.complete()&&out.initial_rank==1&&out.training_rows_processed==2&&
        out.recursive_rows_attempted==3&&out.samples.size()==3&&!out.known_noise_boundaries,"Analytic intercept-only diagnostic");
    double sum=0.,energy=0.;
    for(Eigen::Index i=2;i<5;++i){const auto& a=out.samples[static_cast<std::size_t>(i-2)];
        const double w=(y(i)-y.head(i).mean())*std::sqrt(static_cast<double>(i)/static_cast<double>(i+1));
        sum+=w;energy+=w*w;
        require(a.row==i&&std::abs(a.residual.value-w)<1e-14&&std::abs(a.cumulative_sum.value-sum)<1e-14&&
            std::abs(a.cumulative_energy.value-energy)<1e-13&&std::isnan(a.standardized_residual.value)&&
            std::isnan(a.absolute_sum_boundary)&&!a.energy_boundary_resolved&&!a.sum_exceeds_boundary&&!a.energy_exceeds_boundary,
            "Independent recursive intercept variance normalization and descriptive statistics");
    }
}
void family(){
    std::mt19937_64 gen(519987);std::uniform_real_distribution<double> d(-1.,1.);
    double error=0.,sum_error=0.,energy_error=0.;std::size_t count=0;
    for(int trial=0;trial<96;++trial){
        const Eigen::Index p=2+trial%5,m=p+3,n=m+9+trial%13;
        Matrix X(n,p);Vector y(n);
        for(Eigen::Index i=0;i<n;++i){y(i)=d(gen)*(1.+.1*i);for(Eigen::Index j=0;j<p;++j)X(i,j)=d(gen)+(i==j?3.:0.);}
        const auto out=analyze_recursive_residuals(X,y,m);
        if(!out.complete())std::cerr<<"Trial "<<trial<<" failure "<<out.message<<'\n';
        require(out.complete()&&out.initial_rank==p&&out.samples.size()==static_cast<std::size_t>(n-m),"Full-rank recursive prefix family");
        double sum=0.,energy=0.;
        for(Eigen::Index i=m;i<n;++i){const double w=reference(X,y,i);const auto& a=out.samples[static_cast<std::size_t>(i-m)];
            sum+=w;energy+=w*w;++count;
            error=std::max(error,std::abs(a.residual.value-w));sum_error=std::max(sum_error,std::abs(a.cumulative_sum.value-sum));
            energy_error=std::max(energy_error,std::abs(a.cumulative_energy.value-energy));
            require(a.row==i&&std::abs(a.residual.value-w)<1e-11&&std::abs(a.cumulative_sum.value-sum)<1e-10&&
                std::abs(a.cumulative_energy.value-energy)<1e-10,
                "Independent prefix QR plus leverage reference");
        }
    }
    std::cout<<count<<" recursive residuals vs independent prefix QR: max residual "<<error<<" sum "<<sum_error<<" energy "<<energy_error<<'\n';
}
void null_orthogonality(){
    constexpr Eigen::Index n=18,p=4,m=6;Matrix X(n,p);
    for(Eigen::Index i=0;i<n;++i)for(Eigen::Index j=0;j<p;++j)X(i,j)=std::sin(.37*(i+1)*(j+1))+(i==j?2.:0.);
    Matrix W(n-m,n);
    for(Eigen::Index j=0;j<n;++j){const auto out=analyze_recursive_residuals(X,Vector::Unit(n,j),m);
        require(out.complete(),"Fixed-design null transform basis");
        for(Eigen::Index k=0;k<n-m;++k){const auto& a=out.samples[static_cast<std::size_t>(k)];W(k,j)=a.residual.value;
            if(j>k+m)require(W(k,j)==0.,"No future observation enters causal recursive residual");}}
    const double cov=(W*W.transpose()-Matrix::Identity(n-m,n-m)).cwiseAbs().maxCoeff();
    const double mean=(W*X).cwiseAbs().maxCoeff();
    require(cov<2e-14&&mean<2e-14,"Independent fixed-design linear null transform has identity covariance and annihilates model");
    std::cout<<"Fixed design null transform covariance error "<<cov<<" model annihilation "<<mean<<'\n';
}
void calibration(){
    const Matrix J=Matrix::Ones(64,1);Vector y=Vector::Zero(64);
    RecursiveResidualOptions o;o.known_noise_standard_deviation=1.;o.familywise_alpha=.05;
    auto out=analyze_recursive_residuals(J,y,8,o);
    require(out.complete()&&out.known_noise_boundaries&&!out.first_boundary_exceedance&&out.horizon==56,
        "Zero-residual null fixture and known-noise finite horizon");
    for(std::size_t i=0;i<out.samples.size();++i){const auto& a=out.samples[i];const double k=static_cast<double>(i+1);
        const double mean=std::sqrt(2*k*std::log(4.*56./.05));
        const double x=std::log(2.*56./.05),energy=k+2.*std::sqrt(k*x)+2.*x;
        require(a.absolute_sum_boundary>=mean&&a.absolute_sum_boundary-mean<1e-11&&a.upper_energy_boundary>=energy&&
            a.upper_energy_boundary-energy<1e-11&&a.energy_boundary_resolved&&!a.sum_exceeds_boundary&&!a.energy_exceeds_boundary,
            "Independent conservative finite-horizon simultaneous boundaries");
    }
    y.tail(56).setConstant(20.);out=analyze_recursive_residuals(J,y,8,o);
    require(out.complete()&&out.first_boundary_exceedance&&*out.first_boundary_exceedance==8&&
        out.samples[0].sum_exceeds_boundary&&out.samples[0].energy_exceeds_boundary&&
        std::abs(out.samples[0].standardized_residual.value-20.*std::sqrt(8./9.))<1e-12,
        "Known-noise synthetic abrupt coefficient change exceeds both bounds");
    o.known_noise_standard_deviation.reset();out=analyze_recursive_residuals(J,y,8,o);
    require(out.complete()&&!out.known_noise_boundaries&&!out.first_boundary_exceedance&&
        std::isnan(out.samples[0].absolute_sum_boundary)&&!out.samples[0].energy_boundary_resolved,
        "Unknown noise produces descriptive statistics only, no calibrated decision");
}
void range_and_causality(){
    Matrix X(7,2);X<<1.,2.,3.,1.,-2.,1.,1.,-1.,2.,5.,3.,-4.,-1.,2.;const auto y=v({1.,2.,4.,-1.,2.,3.,.5});
    const auto ref=analyze_recursive_residuals(X,y,3);
    X.col(0)*=std::scalbn(1.,900);X.col(1)*=std::scalbn(1.,-900);
    const auto scaled=analyze_recursive_residuals(X,y,3);
    require(ref.complete()&&scaled.complete(),"Independent extreme column unit scaling");
    for(std::size_t i=0;i<ref.samples.size();++i)
        require(std::abs(scaled.samples[i].residual.value-ref.samples[i].residual.value)<1e-13,
            "Recursive residual invariant to 1800 binary exponents of independent parameter units");
    // Exact huge model response must not create spurious residuals and
    // known-noise boundary crossings from ordinary transformed-RHS roundoff.
    const double H=std::scalbn(1.,800);
    Matrix huge=Matrix::Ones(5,1);Vector hy=Vector::Constant(5,H);
    RecursiveResidualOptions ho;ho.known_noise_standard_deviation=1.;
    auto exact=analyze_recursive_residuals(huge,hy,2,ho);
    require(exact.complete()&&exact.training_centering_replays>0&&exact.centered_training_magnitude.fraction==0.&&
        !exact.first_boundary_exceedance,"Training-only response center prevents false huge constant-model alarm");
    for(const auto& z:exact.samples)require(z.residual.value==0.&&!z.sum_exceeds_boundary&&!z.energy_exceeds_boundary,
        "Exact constant model has zero recursive residual");
    // The true coefficient H/3 is not a finite dyadic. Keep corrective
    // baseline components separately, reducing the centering scale until
    // the known-noise statistic is resolved rather than inventing a change.
    huge=Matrix::Constant(5,1,3.);
    exact=analyze_recursive_residuals(huge,hy,2,ho);
    require(exact.complete()&&!exact.first_boundary_exceedance&&exact.centered_training_magnitude.value<1e-10,
        "Non-dyadic huge constant model remains quiet after bounded training response refinement");
    for(const auto& z:exact.samples)require(std::abs(z.residual.value)<1e-10,"Rational baseline residual stays below numeric alarm scale");
    huge.resize(7,2);huge.col(0).setOnes();huge.col(1)=v({-2.,1.,3.,-1.,2.,4.,0.});
    hy=huge*v({3.*H,H});exact=analyze_recursive_residuals(huge,hy,3,ho);
    require(exact.complete()&&exact.centered_training_magnitude.fraction==0.&&!exact.first_boundary_exceedance,
        "Training-only compensated baseline for huge coupled exactly modeled response");
    for(const auto& z:exact.samples)require(z.residual.value==0.,"Exact coupled model has zero recursive residual");

    // Same-column feature magnitude changes by 1600 exponents. A causal
    // column scaling preserves earlier information; the true one-step
    // forecast and leverage would each overflow, but their normalized
    // recursive residual is approximately -2^-400 and remains finite.
    Matrix one(2,1);one<<std::scalbn(1.,-800),std::scalbn(1.,800);
    auto out=analyze_recursive_residuals(one,v({std::scalbn(1.,-400),0.}),1);
    require(out.complete()&&out.column_rescalings==1&&out.samples[0].residual.value==-std::scalbn(1.,-400),
        "Causal extreme feature rescaling and normalized residual without raw prediction overflow");
    // Structural zero recursive residual although raw response is huge and
    // rotation coefficient tiny; only represented factor products are used.
    one.resize(3,1);one<<1.,std::scalbn(1.,-1000),0.;
    out=analyze_recursive_residuals(one,v({std::scalbn(1.,1000),1.,std::scalbn(1.,-1000)}),1);
    require(out.complete()&&out.samples[0].residual.value==0.&&
        out.samples[1].residual.value==std::scalbn(1.,-1000)&&out.samples[1].cumulative_energy.value==0.&&
        out.samples[1].cumulative_energy.fraction==.5&&out.samples[1].cumulative_energy.exponent==-1999,
        "Exact tiny weighted response cancellation and subrange prefix energy");
    RecursiveResidualOptions o;o.known_noise_standard_deviation=std::scalbn(1.,-900);
    one.resize(2,1);one<<1.,0.;out=analyze_recursive_residuals(one,v({0.,std::scalbn(1.,900)}),1,o);
    require(out.complete()&&out.samples[0].standardized_residual.value==std::numeric_limits<double>::infinity()&&
        out.samples[0].standardized_residual.exponent==1801&&out.samples[0].cumulative_energy.exponent==3601&&
        out.samples[0].energy_boundary_resolved&&out.samples[0].sum_exceeds_boundary&&out.samples[0].energy_exceeds_boundary,
        "Known-noise scaled statistics beyond binary64 and exact conservative boundary crossing");

    const double nan=std::numeric_limits<double>::quiet_NaN();
    Matrix full(6,1);full<<1.,1.,2.,-1.,nan,1.;const auto yy=v({1.,2.,3.,4.,nan,0.});
    const auto short_run=analyze_recursive_residuals(full.topRows(4),yy.head(4),2);
    auto long_run=analyze_recursive_residuals(full,yy,2);
    require(short_run.complete()&&!long_run.complete()&&long_run.failed_row&&*long_run.failed_row==4&&
        long_run.samples.size()==2&&long_run.recursive_rows_attempted==3,
        "Future invalid design/value does not invalidate completed chronological prefix");
    for(std::size_t i=0;i<2;++i)require(short_run.samples[i].residual.value==long_run.samples[i].residual.value&&
        short_run.samples[i].cumulative_energy.value==long_run.samples[i].cumulative_energy.value,
        "Identical prefix regardless of future values and horizon");
    o={};o.maximum_recursive_rows=2;long_run=analyze_recursive_residuals(full,yy,2,o);
    require(!long_run.complete()&&long_run.status==NumericalStatus::max_iterations&&long_run.recursive_rows_attempted==2&&
        !long_run.failed_row&&long_run.samples.size()==2,"Actual row cap preserves prefix without reading invalid future row");
    o.maximum_recursive_rows=0;long_run=analyze_recursive_residuals(full,yy,2,o);
    require(!long_run.complete()&&long_run.status==NumericalStatus::max_iterations&&long_run.training_rows_processed==2&&
        long_run.recursive_rows_attempted==0&&long_run.samples.empty(),"Zero actual recursive row budget permits training only");

    // First coordinate can be rescaled reversibly on the failed row, but
    // the second cannot. Local scratch mutation must never commit a public
    // scale count or alter the previously accepted causal sample.
    Matrix partial=Matrix::Zero(5,2);partial(0,0)=1.;partial(1,1)=0x1p-1000;
    partial(2,0)=1.;partial(2,1)=0x1p-1000;
    partial(3,0)=0x1p1000;partial(3,1)=0x1p1023;
    Vector response=Vector::Zero(5);response(2)=.5;
    const auto accepted=analyze_recursive_residuals(partial.topRows(3),response.head(3),2);
    const auto failed=analyze_recursive_residuals(partial,response,2);
    require(accepted.complete()&&!failed.complete()&&failed.status==NumericalStatus::numerical_failure&&
        failed.failed_row&&*failed.failed_row==3&&failed.recursive_rows_attempted==2&&
        failed.samples.size()==1&&failed.column_rescalings==0&&
        accepted.samples[0].row==failed.samples[0].row&&
        accepted.samples[0].residual.value==failed.samples[0].residual.value&&
        accepted.samples[0].residual.fraction==failed.samples[0].residual.fraction&&
        accepted.samples[0].residual.exponent==failed.samples[0].residual.exponent&&
        accepted.samples[0].cumulative_sum.value==failed.samples[0].cumulative_sum.value&&
        accepted.samples[0].cumulative_energy.value==failed.samples[0].cumulative_energy.value,
        "Failed partial local rescaling preserves committed counter and accepted causal prefix");
}
void validation(){
    Matrix X(4,2);X<<1.,1.,2.,2.,1.,-1.,2.,-2.;Vector y=Vector::Ones(4);
    const auto rank=analyze_recursive_residuals(X,y,2);
    require(!rank.complete()&&rank.rank_available&&rank.initial_rank==1&&rank.recursive_rows_attempted==0,
        "Future excitation cannot retroactively repair initial rank deficiency");
    invalid([&]{analyze_recursive_residuals(X,y,1);});
    invalid([&]{analyze_recursive_residuals(X,y,4);});
    invalid([&]{analyze_recursive_residuals(X,Vector::Ones(3),2);});
    RecursiveResidualOptions o;o.known_noise_standard_deviation=0.;invalid([&]{analyze_recursive_residuals(X,y,2,o);});
    o={};o.familywise_alpha=1.;invalid([&]{analyze_recursive_residuals(X,y,2,o);});
    o={};o.maximum_workspace_entries=3;bool length=false;
    try{analyze_recursive_residuals(X,y,2,o);}catch(const std::length_error&){length=true;}
    require(length,"Initial factorization entry budget");
    X(0,0)=std::numeric_limits<double>::quiet_NaN();invalid([&]{analyze_recursive_residuals(X,y,2);});
}
}
namespace {
void represented_rank_cutoff_alias(){
    Matrix X=Matrix::Zero(4,2);X(0,0)=1.;X(1,0)=.25;X(2,1)=1.;X.row(3).setOnes();
    Vector y=Vector::Zero(4);y(3)=1.;
    RecursiveResidualOptions options;options.relative_rank_tolerance=0x1.f0b6848d2af1cp-1;
    const auto alias=analyze_recursive_residuals(X,y,3,options);
    require(alias.complete()&&alias.rank_available&&alias.initial_rank==2&&alias.training_rows_processed==3&&
            alias.samples.size()==1&&alias.samples[0].row==3,"Strict represented cutoff alias must retain larger singular direction");
    require(std::abs(alias.samples[0].residual.value-std::sqrt(17./50.))<1e-14,
            "Recovered full-rank training proceeds to exact known chronological residual");
    options.relative_rank_tolerance=std::nextafter(options.relative_rank_tolerance,1.);
    const auto above=analyze_recursive_residuals(X,y,3,options);
    require(!above.complete()&&above.initial_rank==1&&above.training_rows_processed==0&&above.samples.empty(),
            "Adjacent true exclusion remains strictly rank deficient");
    Matrix multi=Matrix::Zero(5,3);multi(0,0)=1.;multi(1,0)=.25;multi(2,1)=1.;multi(3,2)=1.;multi.row(4).setOnes();
    Vector multi_y=Vector::Zero(5);multi_y(4)=1.;options.relative_rank_tolerance=0x1.f0b6848d2af1cp-1;
    const auto repeated=analyze_recursive_residuals(multi,multi_y,4,options);
    require(repeated.complete()&&repeated.initial_rank==3&&repeated.samples.size()==1 &&
            std::abs(repeated.samples[0].residual.value-std::sqrt(17./67.))<1e-14,
            "Every aliased positive tied mode retained with known chronological residual");
    Matrix tie=Matrix::Zero(6,2);tie.col(0).head(4).setOnes();tie(4,1)=1.;tie.row(5).setOnes();
    Vector tie_y=Vector::Zero(6);tie_y(5)=1.;options.relative_rank_tolerance=.5;
    const auto equality=analyze_recursive_residuals(tie,tie_y,5,options);
    require(!equality.complete()&&equality.initial_rank==1&&equality.training_rows_processed==0,
            "An exact represented threshold equality remains excluded");
    options.relative_rank_tolerance=std::nextafter(.5,0.);
    const auto below=analyze_recursive_residuals(tie,tie_y,5,options);
    require(below.complete()&&below.initial_rank==2&&std::abs(below.samples[0].residual.value-2./3.)<1e-14,
            "Adjacent represented threshold below tie remains admitted");
}
}
int main(){represented_rank_cutoff_alias();analytic();family();null_orthogonality();calibration();range_and_causality();validation();}
