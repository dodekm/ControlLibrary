#include <control_library/parameter_estimability.hpp>

#include <Eigen/Cholesky>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

using namespace control_library;
namespace {
using Index=Eigen::Index;
void require(bool ok,const char* msg){if(!ok){std::cerr<<msg<<'\n';std::exit(1);}}
void success(const ParameterEstimabilityResult& fit,const char* msg){
    if(!fit.complete()){std::cerr<<msg<<": "<<fit.message<<'\n';std::exit(1);}
}
void near(double a,double b,double tol,const char* label){
    if(!(std::abs(a-b)<=tol)){std::cerr<<label<<": "<<a<<" versus "<<b<<'\n';std::exit(1);}
}
void near_vector(const Vector& a,const Vector& b,double tol,const char* label){
    require(a.size()==b.size(),"Vector shape mismatch");
    if((a-b).stableNorm()>tol){std::cerr<<label<<": "<<a.transpose()<<" versus "<<b.transpose()<<'\n';std::exit(1);}
}
Matrix subset(const Matrix& a,const std::vector<Index>& selected){
    Matrix out(a.rows(),static_cast<Index>(selected.size()));
    for(Index k=0;k<out.cols();++k)out.col(k)=a.col(selected[static_cast<std::size_t>(k)]);
    return out;
}

// Moderate full-rank known covariance reference: independently whiten by raw
// covariance Cholesky, then solve the small information matrix for the physical
// covariance. Normal equations appear only in this well-conditioned test oracle.
void covariance_reference_family(){
    std::mt19937_64 random(0xb27cULL);std::uniform_real_distribution<double> value(-.7,.7);
    double std_error=0.,contrast_error=0.,paired_error=0.;Index guarded_columns=0;
    for(int k=0;k<64;++k){
        const Index n=2+k%7,m=n+5;
        Matrix J(m,n),L=Matrix::Identity(m,m);
        for(Index i=0;i<J.size();++i)J.data()[i]=value(random);
        for(Index i=0;i<n;++i)J(i,i)+=2.;
        for(Index i=0;i<m;++i){L(i,i)=1.+.2*std::abs(value(random));for(Index c=0;c<i;++c)L(i,c)=.15*value(random);}
        ParameterEstimabilityOptions options;options.observation_covariance=L*L.transpose();
        options.parameter_scales.resize(n);for(Index i=0;i<n;++i)options.parameter_scales(i)=std::scalbn(1.,static_cast<int>(i%5)-2);
        options.contrasts.resize(4,n);for(Index i=0;i<options.contrasts.size();++i)options.contrasts.data()[i]=value(random);
        const Matrix whitened=L.triangularView<Eigen::Lower>().solve(J);
        const Matrix information=whitened.transpose()*whitened;
        const Matrix covariance=information.ldlt().solve(Matrix::Identity(n,n));
        const auto fit=analyze_parameter_estimability(J,options);success(fit,"Full-rank covariance reference");
        auto exact_options=options;exact_options.use_guarded_whitening=false;
        const auto exact=analyze_parameter_estimability(J,exact_options);success(exact,"Exact correlated reference");
        guarded_columns+=fit.guarded_whitening_columns;
        require(exact.exact_whitening_columns==n&&exact.guarded_whitening_columns==0,"Forced exact whitening path");
        paired_error=std::max(paired_error,(fit.parameters.standard_error-exact.parameters.standard_error).cwiseAbs().maxCoeff());
        near_vector(fit.parameters.standard_error,exact.parameters.standard_error,2e-11,"Matched guarded/exact uncertainty");
        require(fit.rank==n&&fit.conditional_rank==n&&fit.conditional_resolves_rank,"Full-rank conditional subset");
        for(Index i=0;i<n;++i){
            require(fit.parameters.estimable[static_cast<std::size_t>(i)],"Full-rank individual estimability");
            const double expected=std::sqrt(covariance(i,i));near(fit.parameters.standard_error(i),expected,2e-11,"Independent coordinate standard error");
            std_error=std::max(std_error,std::abs(fit.parameters.standard_error(i)-expected));
        }
        for(Index i=0;i<options.contrasts.rows();++i){
            const double expected=std::sqrt((options.contrasts.row(i)*covariance*options.contrasts.row(i).transpose())(0,0));
            require(fit.contrasts.estimable[static_cast<std::size_t>(i)],"Full-rank contrast estimability");
            near(fit.contrasts.standard_error(i),expected,2e-11,"Independent contrast standard error");
            contrast_error=std::max(contrast_error,std::abs(fit.contrasts.standard_error(i)-expected));
        }
    }
    require(guarded_columns>0,"Ordinary correlated path exercised");
    std::cout<<"covariance reference families=64 max_parameter_std_error="<<std_error<<" max_contrast_std_error="<<contrast_error
             <<" guarded_exact_difference="<<paired_error<<" guarded_columns="<<guarded_columns<<'\n';
}

// A full-row-rank wide sensitivity matrix has observable contrasts given by
// its rows; with known identity noise each has standard error one. Independently
// enumerate all rank-size subsets of these small matrices to bound the actual
// determinant, and verify the selected dependencies in the original coordinates.
void subset_reference_family(){
    std::mt19937_64 random(0x720bULL);std::uniform_real_distribution<double> value(-1.,1.);
    double max_reconstruction=0.,max_contrast_std_error=0.,worst_global_volume_ratio=1.,largest_gain=1.;
    int refined_cases=0,swaps=0;
    for(int k=0;k<144;++k){
        const Index r=2+k%4,n=r+3+(k/4)%3;
        Matrix J(r,n);for(Index i=0;i<J.size();++i)J.data()[i]=value(random);
        for(Index i=0;i<r;++i)J(i,i)+=1.;
        ParameterEstimabilityOptions options;options.parameter_scales.resize(n);
        for(Index j=0;j<n;++j)options.parameter_scales(j)=std::scalbn(1.,static_cast<int>((j+k)%5)-2);
        options.contrasts=J;options.maximum_dependency_coefficient=1.;
        auto initial=options;initial.maximum_subset_swaps=0;
        const auto before=analyze_parameter_estimability(J,initial);success(before,"Pivot-only subset reference");
        const auto fit=analyze_parameter_estimability(J,options);success(fit,"Refined subset reference");
        require(fit.rank==r&&fit.conditional_rank==r&&fit.conditional_resolves_rank,"Wide conditional rank");
        require(fit.dependency_bound_met&&fit.maximum_dependency_coefficient<=1.+1e-11,"Certified one-swap dependency bound");
        require(fit.retained_log_volume+1e-12>=fit.initial_retained_log_volume,"Nondecreasing retained volume");
        const Matrix A=J*options.parameter_scales.asDiagonal();
        const Matrix selected=subset(A,fit.selected_parameters);
        const double reconstruction=(A-selected*fit.dependency_coefficients).cwiseAbs().maxCoeff();
        require(reconstruction<3e-12,"Independent actual dependency reconstruction");
        max_reconstruction=std::max(max_reconstruction,reconstruction);
        for(Index i=0;i<r;++i){
            require(fit.contrasts.estimable[static_cast<std::size_t>(i)],"Observable row contrast estimable");
            near(fit.contrasts.standard_error(i),1.,2e-11,"Observable row known noise uncertainty");
            max_contrast_std_error=std::max(max_contrast_std_error,std::abs(fit.contrasts.standard_error(i)-1.));
        }
        const double old_volume=std::abs(subset(A,before.selected_parameters).determinant());
        const double volume=std::abs(selected.determinant());
        require(volume+1e-10>=old_volume,"Physical retained determinant nondecreasing");
        if(fit.subset_swaps>0){++refined_cases;swaps+=fit.subset_swaps;largest_gain=std::max(largest_gain,volume/old_volume);}
        double global=0.;
        for(unsigned mask=1;mask<(1U<<static_cast<unsigned>(n));++mask){
            std::vector<Index> cols;for(Index j=0;j<n;++j)if(mask&(1U<<static_cast<unsigned>(j)))cols.push_back(j);
            if(static_cast<Index>(cols.size())!=r)continue;
            global=std::max(global,std::abs(subset(A,cols).determinant()));
        }
        require(volume<=global*(1.+1e-12),"Exhaustive determinant upper bound");
        worst_global_volume_ratio=std::min(worst_global_volume_ratio,volume/global);
        // Independent local one-swap determinant check; no global-optimality assumption.
        for(Index row=0;row<r;++row)for(Index j=0;j<n;++j){
            if(std::find(fit.selected_parameters.begin(),fit.selected_parameters.end(),j)!=fit.selected_parameters.end())continue;
            auto swapped=fit.selected_parameters;swapped[static_cast<std::size_t>(row)]=j;
            require(std::abs(subset(A,swapped).determinant())<=volume*(1.+1e-10),"Independent one-swap maximum-volume check");
        }
    }
    std::cout<<"enumerated subset families=144 cases_refined="<<refined_cases<<" swaps="<<swaps
             <<" max_reconstruction_error="<<max_reconstruction<<" max_contrast_std_error="<<max_contrast_std_error
             <<" largest_volume_gain="<<largest_gain<<" worst_selected_over_global="<<worst_global_volume_ratio<<'\n';
}
}

void contrast_subnormal_tolerance() {
    const double d=std::numeric_limits<double>::denorm_min();
    Matrix J(1,2);J<<1.,0.;
    ParameterEstimabilityOptions options;
    options.estimability_tolerance=d;
    options.parameter_scales=Eigen::Vector2d(1.,1.25);
    options.contrasts.resize(4,2);options.contrasts<<1.,d,1.,-d,2.,d,1.,0.;
    const auto above=analyze_parameter_estimability(J,options);
    success(above,"Exponent-separated subnormal contrast tolerance");
    require(above.rank==1&&above.contrasts.unresolved_fraction(0)==d&&
            above.contrasts.unresolved_fraction(1)==d&&above.contrasts.unresolved_fraction(2)==d,
            "Distinct scaled ratios alias to same displayed subnormal fraction");
    require(!above.contrasts.estimable[0]&&!above.contrasts.estimable[1]&&
            std::isinf(above.contrasts.standard_error(0))&&std::isinf(above.contrasts.log_standard_error(1))&&
            above.contrasts.estimable[2]&&above.contrasts.standard_error(2)==2.&&above.contrasts.estimable[3],
            "Above-threshold discarded covector remains unresolved despite displayed tie");
    for(double scale:{.75,1.}) {
        options.parameter_scales(1)=scale;
        const auto at_or_below=analyze_parameter_estimability(J,options);
        success(at_or_below,"Subnormal tolerance at or below threshold");
        require(at_or_below.contrasts.unresolved_fraction(0)==d&&at_or_below.contrasts.estimable[0]&&
                at_or_below.contrasts.standard_error(0)==1.,"Exact scaled equality or lower accepted");
    }
    options.estimability_tolerance=2.*d;options.parameter_scales(1)=2.5;
    const auto midpoint=analyze_parameter_estimability(J,options);
    success(midpoint,"Above-threshold even midpoint display");
    require(midpoint.contrasts.unresolved_fraction(0)==2.*d&&!midpoint.contrasts.estimable[0]&&
            midpoint.contrasts.estimable[2],"Even display midpoint does not change tolerance decision");
}

void represented_rank_cutoff_alias(){
    // The strictly positive represented product margin is 2^-56,
    // despite the ordinary rounded product tying the weak singular value.
    constexpr double leading=1.5,tolerance=.1,weak=0x1.3333333333334p-3;
    for(int je:{-900,0,900})for(int pe:{-900,0,900})for(bool swapped:{false,true}){
        for(double b:{std::nextafter(weak,0.),weak,std::nextafter(weak,1.),.75,0.}){
            Matrix J=Matrix::Zero(3,2);J(0,swapped?1:0)=std::scalbn(leading,je);
            J(2,swapped?0:1)=-std::scalbn(b,je);
            ParameterEstimabilityOptions opt;opt.parameter_scales=Vector::Constant(2,std::scalbn(1.,pe));
            opt.relative_rank_tolerance=b==.75?.5:tolerance;opt.contrasts=Matrix::Identity(2,2);
            const auto r=analyze_parameter_estimability(J,opt);success(r,"Represented strict disjoint rank cutoff");
            const Index expected=b==weak||b==std::nextafter(weak,1.)?2:1;
            require(r.rank==expected&&r.conditional_rank==expected&&r.conditional_resolves_rank,
                    "Global and conditional strict relative cutoff agree beyond physical range");
            require(r.selected_parameters.size()==static_cast<std::size_t>(expected)&&r.selected_parameters[0]==(swapped?1:0),
                    "Strong axis and exact rank-size conditional subset");
            const auto j=static_cast<std::size_t>(swapped?0:1);
            require(r.parameters.estimable[j]==(expected==2)&&r.contrasts.estimable[j]==(expected==2),
                    "Strict threshold controls physical coordinate and contrast estimability");
            if(expected==2){
                require(r.selected_parameters[1]==(swapped?0:1),"Retain resolved weak axis in conditional subset");
                near(r.parameters.standard_error(static_cast<Index>(j))*std::scalbn(b,je),1.,1e-14,"Resolved weak coordinate SE");
                near(r.contrasts.standard_error(static_cast<Index>(j))*std::scalbn(b,je),1.,1e-14,"Resolved weak contrast SE");
            }else require(std::isinf(r.parameters.standard_error(static_cast<Index>(j)))&&
                          std::isinf(r.contrasts.standard_error(static_cast<Index>(j))),"True cutoff equality/weak zero remains unresolved");
        }
    }
    // Dense numerical singular values themselves are not claimed exact.
    // Compare the actual represented spectra at ordinary physical scales
    // against their original global leading singular and tolerance.
    const auto check=[&](const Matrix& J,double t){
        ParameterEstimabilityOptions opt;opt.relative_rank_tolerance=t;
        const auto r=analyze_parameter_estimability(J,opt);success(r,"Dense represented strict cutoff");
        const auto strict_count=[&](const Vector& v){Index rank=0;
            for(Index i=0;i<v.size();++i){
                if(std::fma(-r.effective_relative_rank_tolerance,r.singular_values(0),v(i))>0.)++rank;
            }
            return rank;};
        require(r.rank==strict_count(r.singular_values)&&r.conditional_rank==strict_count(r.conditional_singular_values),
                "Dense selected spectrum uses the same unrounded represented global cutoff");
        require(r.conditional_resolves_rank==(r.rank>0&&r.conditional_rank==r.rank),"Conditional strict rank diagnostic");
    };
    for(int i=0;i<8;++i){
        Matrix J(3,2);const double a=1.+i/8.,b=.25+((i*5)%11)/16.;J<<a,b,a,-b,.125*a,(i%2?.125:-.125)*b;
        ParameterEstimabilityOptions zero;zero.relative_rank_tolerance=0.;const auto f=analyze_parameter_estimability(J,zero);
        success(f,"Dense cutoff anchor");const double t=f.singular_values(1)/f.singular_values(0);
        for(double v:{std::nextafter(t,0.),t,std::nextafter(t,1.)})check(J,v);
        Matrix row(1,2+i%6);for(Index j=0;j<row.cols();++j)row(0,j)=(j%2?-1.:1.)*(1.+((i*7+j*5)%13)/8.);
        const auto c=analyze_parameter_estimability(row,zero);success(c,"Conditional cutoff anchor");
        const double q=c.conditional_singular_values(0)/c.singular_values(0);
        for(double v:{std::nextafter(q,0.),q,std::nextafter(q,1.)})check(row,v);
    }
}

int main(){
    contrast_subnormal_tolerance();
    Matrix J=Matrix::Identity(2,2);
    ParameterEstimabilityOptions options;options.observation_covariance.resize(2,2);options.observation_covariance<<4,1,1,9;
    options.parameter_scales.resize(2);options.parameter_scales<<2.,.5;
    options.contrasts.resize(2,2);options.contrasts<<1,-1,0,0;
    auto fit=analyze_parameter_estimability(J,options);success(fit,"Known correlated covariance");
    require(fit.rank==2&&fit.parameters.estimable[0]&&fit.parameters.estimable[1],"Full rank coordinate estimability");
    near(fit.parameters.standard_error(0),2.,1e-14,"Known first coordinate scale");near(fit.parameters.standard_error(1),3.,1e-14,"Known second coordinate scale");
    near(fit.contrasts.standard_error(0),std::sqrt(11.),1e-14,"Known correlated contrast");
    require(fit.contrasts.estimable[1]&&fit.contrasts.standard_error(1)==0.&&std::isinf(fit.contrasts.log_standard_error(1))&&fit.contrasts.log_standard_error(1)<0.,"Zero contrast exactly estimable");
    // The first standardized sensitivity lies exactly along one Cholesky
    // column, so direct substitution cancels a row. The guarded route must
    // use signed-product fallback for this column, not accept a small tail.
    J.resize(2,2);J<<1,0,.5,1;options=ParameterEstimabilityOptions{};
    options.observation_covariance.resize(2,2);options.observation_covariance<<1,.5,.5,1;
    fit=analyze_parameter_estimability(J,options);success(fit,"Correlated cancellation fallback");
    require(fit.exact_whitening_columns>=1&&fit.rank==2,"Actual signed-product fallback exercised");
    auto forced_exact=options;forced_exact.use_guarded_whitening=false;
    const auto exact_fallback=analyze_parameter_estimability(J,forced_exact);success(exact_fallback,"Forced exact cancellation reference");
    near_vector(fit.parameters.standard_error,exact_fallback.parameters.standard_error,1e-14,"Fallback uncertainty consistency");
    J(1,1)=std::sqrt(.75)*1e-8;options.relative_rank_tolerance=1e-8;
    fit=analyze_parameter_estimability(J,options);success(fit,"Guarded rank-boundary exact confirmation");
    forced_exact=options;forced_exact.use_guarded_whitening=false;
    const auto exact_rank=analyze_parameter_estimability(J,forced_exact);success(exact_rank,"Forced exact rank-boundary reference");
    require(fit.exact_rank_confirmation&&fit.rank==exact_rank.rank,"Identical exact-confirmed rank threshold");

    J.resize(1,2);J<<1,1;
    options=ParameterEstimabilityOptions{};options.parameter_scales.resize(2);options.parameter_scales<<2.,1.;
    options.contrasts.resize(3,2);options.contrasts<<1,1,1,-1,0,0;
    fit=analyze_parameter_estimability(J,options);success(fit,"Confounded parameters and identifiable sum");
    require(fit.rank==1&&!fit.parameters.estimable[0]&&!fit.parameters.estimable[1]&&
            std::isinf(fit.parameters.standard_error(0))&&std::isinf(fit.parameters.standard_error(1)),"Neither original coordinate separately estimable");
    near(fit.parameters.unresolved_fraction(0),1./std::sqrt(5.),1e-14,"Scaled parameter 0 null projection");
    near(fit.parameters.unresolved_fraction(1),2./std::sqrt(5.),1e-14,"Scaled parameter 1 null projection");
    require(fit.contrasts.estimable[0]&&!fit.contrasts.estimable[1]&&fit.contrasts.estimable[2],"Physical sum vs difference");
    near(fit.contrasts.standard_error(0),1.,1e-14,"Observable sum standard error");
    require(fit.selected_parameters.size()==1&&fit.selected_parameters[0]==0&&fit.conditional_resolves_rank,"Conditional subset of confounded parameter");
    near(fit.dependency_coefficients(0,1),.5,1e-14,"Scaled dependency coefficient");
    require(fit.global_relative_reconstruction_error.maxCoeff()<1e-14,"Exact local dependency");

    // Independent known-noise confounded model. The two measured combinations
    // q=(theta1+theta2,theta3) have exact covariance [[5,-1],[-1,5]]/6.
    // Although a minimum-norm representation would give a finite entry for
    // theta1, its physical functional is not estimable with theta2 free.
    J.resize(3,3);J<<1,1,0,1,1,1,0,0,1;
    options=ParameterEstimabilityOptions{};Vector variances(3);variances<<1.,4.,1.;options.observation_covariance=variances.asDiagonal();
    options.contrasts.resize(4,3);options.contrasts<<1,1,-1,1,1,1,1,0,0,1,1,0;
    fit=analyze_parameter_estimability(J,options);success(fit,"Independent confounded three-parameter covariance");
    require(fit.rank==2&&!fit.parameters.estimable[0]&&!fit.parameters.estimable[1]&&fit.parameters.estimable[2]&&
            !fit.contrasts.estimable[2]&&std::isinf(fit.contrasts.standard_error(2)),"Min-norm representative variance not an identifiable functional");
    near(fit.contrasts.standard_error(0),std::sqrt(2.),1e-14,"Exact difference-combination standard error");
    near(fit.contrasts.standard_error(1),std::sqrt(4./3.),1e-14,"Exact sum-combination standard error");
    near(fit.parameters.standard_error(2),std::sqrt(5./6.),1e-14,"Exact third-coordinate standard error");
    near(fit.contrasts.standard_error(3),std::sqrt(5./6.),1e-14,"Exact first-pair sum standard error");
    Matrix T(3,3);T<<1,0,0,1,1,0,0,0,1;
    auto recoded_options=options;recoded_options.observation_covariance=T*options.observation_covariance*T.transpose();
    const auto recoded=analyze_parameter_estimability(T*J,recoded_options);success(recoded,"Dense recoding invariance");
    near_vector(recoded.parameters.unresolved_fraction,fit.parameters.unresolved_fraction,1e-14,"Recoded estimability invariance");
    for(Index i:{Index{0},Index{1},Index{3}})near(recoded.contrasts.standard_error(i),fit.contrasts.standard_error(i),1e-14,"Recoded known-noise uncertainty");
    require(!recoded.contrasts.estimable[2]&&recoded.rank==2,"Recoded nonestimability unchanged");

    // A reproducible integer rank-three fixture where pivoted QR alone is
    // not one-swap max-volume: exact |det| increases 85 -> 95.
    J.resize(3,7);J<<-3,1,2,-1,-2,-2,3, -2,-5,4,4,4,-5,-5, 3,1,-3,-1,0,-1,-1;
    options=ParameterEstimabilityOptions{};options.maximum_dependency_coefficient=1.;
    auto no_swaps=options;no_swaps.maximum_subset_swaps=0;
    const auto initial_subset=analyze_parameter_estimability(J,no_swaps);success(initial_subset,"Integer pivot-only fixture");
    fit=analyze_parameter_estimability(J,options);success(fit,"Integer max-volume fixture");
    near(std::abs(subset(J,initial_subset.selected_parameters).determinant()),85.,1e-10,"Exact pivot determinant");
    near(std::abs(subset(J,fit.selected_parameters).determinant()),95.,1e-10,"Exact refined determinant");
    near(fit.initial_maximum_dependency_coefficient,19./17.,1e-13,"Exact initial dependency coefficient");
    near(fit.maximum_dependency_coefficient,17./19.,1e-13,"Exact refined dependency coefficient");
    require(fit.subset_swaps==1&&fit.dependency_bound_met&&!initial_subset.dependency_bound_met,"One verified max-volume swap");

    // Conditional subset may fail the same global rank threshold despite a
    // valid retained-space basis. Do not equate any QR-selected coordinate
    // with an individually identifiable or sufficiently informative parameter.
    J=Matrix::Ones(1,4);options=ParameterEstimabilityOptions{};options.relative_rank_tolerance=.8;
    fit=analyze_parameter_estimability(J,options);success(fit,"Weak conditional subset at global threshold");
    require(fit.rank==1&&fit.conditional_rank==0&&!fit.conditional_resolves_rank&&fit.selected_parameters.size()==1,
            "Conditional rank assessed at original absolute cutoff");
    require(!fit.parameters.estimable[static_cast<std::size_t>(fit.selected_parameters[0])],"Selected parameter not individually estimable");

    // Exact disjoint support can preserve a weak independent parameter in very
    // different units without ever forming a Gram matrix or normalizing it away.
    J=Matrix::Zero(2,2);J(0,0)=0x1p900;J(1,1)=0x1p-900;
    options=ParameterEstimabilityOptions{};options.relative_rank_tolerance=0.;
    fit=analyze_parameter_estimability(J,options);success(fit,"Independent 1800-exponent directions");
    require(fit.rank==2&&fit.conditional_resolves_rank&&fit.parameters.estimable[0]&&fit.parameters.estimable[1],"Disjoint exact-support rank");
    require(fit.singular_values(0)==0x1p900&&fit.singular_values(1)==0x1p-900&&
            fit.parameters.standard_error(0)==0x1p-900&&fit.parameters.standard_error(1)==0x1p900,"Exponent-separated uncertainty");
    options.relative_rank_tolerance=1e-10;fit=analyze_parameter_estimability(J,options);success(fit,"Requested cutoff discards weak direction");
    require(fit.rank==1&&!fit.parameters.estimable[1]&&fit.column_relative_reconstruction_error(1)==1.,"Explicit unresolved weak direction");
    J.resize(1,1);J<<std::numeric_limits<double>::denorm_min();options=ParameterEstimabilityOptions{};
    fit=analyze_parameter_estimability(J,options);success(fit,"Known-noise uncertainty overflow");
    require(fit.parameters.estimable[0]&&std::isinf(fit.parameters.standard_error(0))&&
            std::isfinite(fit.parameters.log_standard_error(0)),"Finite log for overflowing estimable uncertainty");
    J<<0x1p900;options.parameter_scales=Vector::Constant(1,0x1p900);
    fit=analyze_parameter_estimability(J,options);success(fit,"Scaled sensitivity outside absolute range");
    require(std::isinf(fit.singular_values(0))&&std::isfinite(fit.log_singular_values(0))&&
            fit.parameters.standard_error(0)==0x1p-900,"Physical uncertainty despite scaled singular overflow");

    // The physical contrast covector combines scales spanning 1000 exponents.
    // It aligns exactly with the observable row in scaled units.
    J.resize(1,2);J<<0x1p500,0x1p-500;options=ParameterEstimabilityOptions{};
    options.parameter_scales.resize(2);options.parameter_scales<<0x1p-500,0x1p500;
    options.contrasts=J;fit=analyze_parameter_estimability(J,options);success(fit,"Extreme physical observable contrast");
    require(fit.contrasts.estimable[0],"Extreme physical row contrast estimable");
    near(fit.contrasts.standard_error(0),1.,1e-14,"Known physical row uncertainty");

    J=Matrix::Zero(3,2);options=ParameterEstimabilityOptions{};options.contrasts=Matrix::Zero(1,2);
    fit=analyze_parameter_estimability(J,options);success(fit,"Zero sensitivity diagnostic");
    require(fit.rank==0&&fit.selected_parameters.empty()&&!fit.conditional_resolves_rank&&
            !fit.parameters.estimable[0]&&fit.contrasts.estimable[0]&&fit.contrasts.standard_error(0)==0.,"Zero-information diagnosis");

    J.resize(2,2);J<<0x1p900,0x1p-900,0x1p900,-0x1p-900;options=ParameterEstimabilityOptions{};
    fit=analyze_parameter_estimability(J,options);require(!fit.complete()&&fit.status==NumericalStatus::numerical_failure,"Unrepresentable coupled design cannot falsely resolve rank");
    options.parameter_scales.resize(2);options.parameter_scales<<0x1p-900,0x1p900;
    fit=analyze_parameter_estimability(J,options);success(fit,"User characteristic parameter scales resolve coupled design");
    require(fit.rank==2&&fit.conditional_resolves_rank,"Scaled coupled rank");

    bool invalid=false;options.observation_covariance.resize(2,2);options.observation_covariance<<1,2,2,1;
    try{analyze_parameter_estimability(J,options);}catch(const std::invalid_argument&){invalid=true;}
    require(invalid,"Reject indefinite covariance");
    options=ParameterEstimabilityOptions{};options.contrasts=Matrix::Ones(1,3);invalid=false;
    try{analyze_parameter_estimability(J,options);}catch(const std::invalid_argument&){invalid=true;}
    require(invalid,"Reject invalid contrast dimension");
    options=ParameterEstimabilityOptions{};options.maximum_workspace_entries=1;invalid=false;
    try{analyze_parameter_estimability(J,options);}catch(const std::length_error&){invalid=true;}
    require(invalid,"Workspace entry budget");
    {
        const auto singular=[](const Matrix& covariance) {
            ParameterEstimabilityOptions opt;opt.observation_covariance=covariance;
            bool rejected=false;
            try{(void)analyze_parameter_estimability(Matrix::Identity(covariance.rows(),covariance.cols()),opt);}
            catch(const std::invalid_argument& error){rejected=std::string(error.what()).find("exact principal minor")!=std::string::npos;}
            require(rejected,"Exact integer singular observation covariance must not report estimability");
        };
        Matrix singular2(2,2);singular2<<2.,2.,2.,2.;
        singular(singular2);
        Matrix singular3(3,3);singular3<<1.,0.,1.,0.,1.,1.,1.,1.,2.;
        singular(singular3);

        // A truly SPD covariance one represented ULP above equality gives
        // exact conditional information for aligned sensitivities.
        Matrix near2=singular2;near2(1,1)=std::nextafter(2.,3.);
        ParameterEstimabilityOptions opt2;opt2.observation_covariance=near2;
        const Matrix aligned2=Matrix::Ones(2,1);
        auto p2=analyze_parameter_estimability(aligned2,opt2);
        success(p2,"Positive near-singular two-observation covariance");
        require(p2.rank==1&&p2.exact_whitening_columns==1&&p2.guarded_whitening_columns==0&&
                p2.parameters.estimable[0],"Exact small conditional whitening retains estimability diagnostics");
        near(p2.parameters.standard_error(0),std::sqrt(2.),1e-14,"Aligned exact conditional standard error");
        auto coordinate2=analyze_parameter_estimability(Matrix::Identity(2,2),opt2);
        success(coordinate2,"Positive near-singular identity sensitivities");
        require(coordinate2.rank==2&&coordinate2.conditional_rank==2,"Positive full coordinate rank");
        for(Index i=0;i<2;++i)
            near(coordinate2.parameters.standard_error(i),std::sqrt(near2(i,i)),5e-8,
                 "Known physical identity-coordinate standard error");
        opt2.relative_rank_tolerance=1e-7;
        auto limited_rank=analyze_parameter_estimability(Matrix::Identity(2,2),opt2);
        success(limited_rank,"Positive near-singular strict relative rank threshold");
        require(limited_rank.rank==1,"Existing strict rank cutoff continues to exclude the weak direction");
        opt2.relative_rank_tolerance=1e-10;
        Matrix physical2=Matrix::Zero(2,2);physical2.diagonal()<<0x1p400,0x1p-400;
        opt2.observation_covariance=physical2*near2*physical2;
        auto scaled2=analyze_parameter_estimability(physical2*aligned2,opt2);
        success(scaled2,"Near-singular reversible physical observation units");
        near(scaled2.parameters.standard_error(0),std::sqrt(2.),1e-14,"Binary congruence preserves standard error");

        Matrix near3=singular3;near3(2,2)=std::nextafter(2.,3.);
        Matrix aligned3(3,2);aligned3<<1.,0.,0.,1.,1.,1.;
        ParameterEstimabilityOptions opt3;opt3.observation_covariance=near3;
        const auto p3=analyze_parameter_estimability(aligned3,opt3);
        success(p3,"Exact three-observation conditional numerator");
        require(p3.rank==2&&p3.exact_whitening_columns==2&&p3.conditional_resolves_rank,
                "Exact positive covariance leaves both aligned parameters estimable");
        for(Index i=0;i<2;++i)near(p3.parameters.standard_error(i),1.,1e-14,"Independent aligned unit standard error");
        Matrix physical3=Matrix::Zero(3,3);physical3.diagonal()<<0x1p400,0x1p-400,0x1p300;
        opt3.observation_covariance=physical3*near3*physical3;
        opt3.use_guarded_whitening=false;
        const auto scaled3=analyze_parameter_estimability(physical3*aligned3,opt3);
        success(scaled3,"Exact conditional three-observation extreme units");
        require(scaled3.rank==2&&scaled3.exact_whitening_columns==2,"Exact small path independent of ordinary whitening guard");
        for(Index i=0;i<2;++i)near(scaled3.parameters.standard_error(i),1.,1e-14,"Binary congruence preserves exact aligned standard error");

        Matrix X(4,3);X.topRows(3).setIdentity();X.bottomRows(1).setOnes();
        ParameterEstimabilityOptions opt4;opt4.observation_covariance=X*X.transpose();
        auto large=analyze_parameter_estimability(Matrix::Identity(4,4),opt4);
        require(!large.complete()&&large.status==NumericalStatus::numerical_failure&&large.rank==0,
                "Unresolved larger singular covariance cannot report full rank");
        opt4.observation_covariance(3,3)=std::nextafter(opt4.observation_covariance(3,3),4.);
        large=analyze_parameter_estimability(Matrix::Identity(4,4),opt4);
        require(!large.complete()&&large.status==NumericalStatus::numerical_failure,
                "Unresolved larger positive pivot is not a proof of singular covariance");
        opt4.observation_covariance.diagonal().array()+=1.;
        large=analyze_parameter_estimability(Matrix::Identity(4,4),opt4);
        success(large,"Ordinary positive definite larger covariance");
        require(large.rank==4,"Resolved larger covariance preserves ordinary full rank");
    }
    covariance_reference_family();subset_reference_family();represented_rank_cutoff_alias();
}
