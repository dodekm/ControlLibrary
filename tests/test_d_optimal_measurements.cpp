#include <control_library/d_optimal_measurements.hpp>

#include <Eigen/Cholesky>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

using namespace control_library;
namespace {
using Index=Eigen::Index;
void require(bool ok,const char* msg){if(!ok){std::cerr<<msg<<'\n';std::exit(1);}}
void success(const DOptimalMeasurementResult& result,const char* label){
    if(!result.complete()){std::cerr<<label<<": "<<result.message<<" accepted="<<result.selected_indices.size()<<'\n';std::exit(1);}
    auto sorted=result.selected_indices;std::sort(sorted.begin(),sorted.end());
    require(std::adjacent_find(sorted.begin(),sorted.end())==sorted.end(),"Distinct selected indices");
}
void near(double a,double b,double tol,const char* msg){if(!(std::abs(a-b)<=tol)){std::cerr<<msg<<": "<<a<<" vs "<<b<<'\n';std::exit(1);}}
void near_vector(const Vector& a,const Vector& b,double tol,const char* msg){require(a.size()==b.size(),"Shape");if((a-b).stableNorm()>tol){std::cerr<<msg<<": "<<a.transpose()<<" vs "<<b.transpose()<<'\n';std::exit(1);}}
Matrix physical_root(const DOptimalMeasurementResult& fit){
    require(fit.information_root_available,"Root available for moderate oracle");
    return fit.information_root.unaryExpr([&](double v){return std::scalbn(v,fit.information_root_exponent);});
}
struct Reference {std::vector<Index> selected;Vector gains;Matrix information;};
// Independent moderate-range reference deliberately forms the physical
// information matrix and re-factorizes it at every greedy step. The production
// method neither forms this Gram matrix nor uses this selection code.
Reference greedy_reference(const Matrix& a,const Matrix& prior,Index count,double tie){
    Reference out;out.information=prior.transpose()*prior;out.gains.resize(count);
    std::vector<bool> used(static_cast<std::size_t>(a.rows()),false);
    for(Index k=0;k<count;++k){
        Eigen::LLT<Matrix> factor(out.information);require(factor.info()==Eigen::Success,"Independent SPD reference");
        Vector q=Vector::Zero(a.rows());double largest=0.;
        for(Index i=0;i<a.rows();++i)if(!used[static_cast<std::size_t>(i)]){
            q(i)=a.row(i).dot(factor.solve(a.row(i).transpose()));largest=std::max(largest,q(i));
        }
        Index selected=-1;for(Index i=0;i<a.rows();++i)if(!used[static_cast<std::size_t>(i)]&&q(i)>=largest*(1.-tie)){selected=i;break;}
        require(selected>=0,"Reference index");out.selected.push_back(selected);used[static_cast<std::size_t>(selected)]=true;
        out.gains(k)=std::log1p(q(selected));out.information.noalias()+=a.row(selected).transpose()*a.row(selected);
    }
    return out;
}

double logdet(const Matrix& information){Eigen::LLT<Matrix> factor(information);require(factor.info()==Eigen::Success,"Reference logdet SPD");
    double out=0.;const Matrix L=factor.matrixL();for(Index i=0;i<L.rows();++i)out+=2.*std::log(L(i,i));return out;}

void near_unit_log_determinants(){
    const double u=std::ldexp(1.,-27),eps=std::numeric_limits<double>::epsilon();
    DOptimalMeasurementOptions options;options.measurement_count=1;
    Matrix J(1,1);J(0,0)=u;
    auto fit=select_d_optimal_measurements(J,options);success(fit,"Tiny scalar unit-prior gain");
    const double scalar_gain=std::log1p(u*u);
    require(fit.exact_disjoint_path&&fit.final_log_determinant>0.,"Do not lose tiny scalar final determinant");
    near(fit.final_log_determinant,scalar_gain,eps*scalar_gain,"Analytic tiny scalar final logdet");
    near(fit.total_log_gain,scalar_gain,eps*scalar_gain,"Analytic tiny scalar marginal gain");
    near(physical_root(fit)(0,0),1.,0.,"Returned rounded root unchanged");

    J=Matrix::Constant(1,2,u);
    for(bool reuse:{false,true}){
        options.reuse_projected_scores=reuse;
        fit=select_d_optimal_measurements(J,options);success(fit,"Tiny coupled unit-prior gain");
        const double dense_gain=std::log1p(2.*u*u);
        require(!fit.exact_disjoint_path&&fit.final_log_determinant>0.,"Do not lose tiny coupled final determinant");
        near(fit.final_log_determinant,dense_gain,eps*dense_gain,"Analytic rank-one determinant lemma");
        near(fit.total_log_gain,dense_gain,eps*dense_gain,"Analytic coupled marginal gain");
    }

    J=Matrix::Constant(4,1,u);options.measurement_count=4;
    fit=select_d_optimal_measurements(J,options);success(fit,"Accumulate sub-ULP scalar updates");
    const double four=std::log1p(4.*u*u);
    near(fit.final_log_determinant,four,2.*eps*four,"Four exact scalar square additions");

    options.measurement_count=0;J=Matrix::Zero(1,2);options.prior_information_root=Matrix::Identity(2,2);
    options.prior_information_root.diagonal()<<1.+u,1.-u;
    fit=select_d_optimal_measurements(J,options);success(fit,"Unit-product cancellation in prior");
    const double two=-2.*std::abs(std::log1p(-u*u));
    near(fit.prior_log_determinant,two,eps*std::abs(two),"Exact dyadic two-factor prior determinant");
    near(fit.final_log_determinant,two,eps*std::abs(two),"Zero budget final determinant equals prior");
    // Product of three physical diagonals is exactly 1-u^2; the first and
    // third cancel extreme binary units, and the triangular offdiagonal
    // cannot affect the determinant. Retain the tiny negative residual.
    J=Matrix::Zero(1,3);options.prior_information_root=Matrix::Identity(3,3);
    options.prior_information_root.diagonal()<<std::ldexp(1.+u,900),1.-u,std::ldexp(1.,-900);
    options.prior_information_root(0,1)=.3;
    fit=select_d_optimal_measurements(J,options);success(fit,"Unit-product cancellation in wide triangular prior");
    near(fit.prior_log_determinant,two,eps*std::abs(two),"Exact dyadic three-factor prior determinant");
    near(fit.final_log_determinant,two,eps*std::abs(two),"Wide triangular final determinant");
    // All three diagonal mantissas nonbinary; analytically (1-u^2)(1+eps)-1.
    options.prior_information_root(2,2)=std::ldexp(1.+eps,-900);
    fit=select_d_optimal_measurements(J,options);success(fit,"Three nonbinary diagonal factors near unit product");
    const double three=2.*std::log1p(std::fma(-u*u,1.+eps,eps));
    near(fit.prior_log_determinant,three,eps*std::abs(three),"Exact nonbinary three-factor prior product residual");
    near(fit.final_log_determinant,three,eps*std::abs(three),"Nonbinary three-factor final determinant");

    // Huge opposite prior/gain logs cancel in the lemma. The physical final
    // root, not subtraction of two rounded logs, resolves its near-unity value.
    J=Matrix::Constant(1,1,std::nextafter(1.,2.));options.prior_information_root=Matrix::Constant(1,1,std::ldexp(1.,-1000));
    options.measurement_count=1;
    fit=select_d_optimal_measurements(J,options);success(fit,"Severe prior/gain log cancellation");
    const double positive=2.*std::log1p(J(0,0)-1.);
    near(fit.final_log_determinant,positive,eps*positive,"Retain posterior-root determinant under severe log cancellation");
    near(physical_root(fit)(0,0),J(0,0),0.,"Wide cancelled root still exact");

    options=DOptimalMeasurementOptions{};options.measurement_count=1;J(0,0)=std::ldexp(1.,-537);
    fit=select_d_optimal_measurements(J,options);success(fit,"Smallest subnormal determinant gain");
    require(fit.final_log_determinant==std::numeric_limits<double>::denorm_min(),"Preserve minimum representable final logdet");
    J(0,0)=std::ldexp(1.,-538);
    fit=select_d_optimal_measurements(J,options);success(fit,"Truly unrepresentable determinant gain");
    require(fit.final_log_determinant==0.&&std::isfinite(fit.log_quadratic_scores(0)),"Gain underflow does not erase score diagnostic");
}

// Compare all numerical/result fields bitwise, except the direct-score work
// counter whose exact reduction is checked from the selected chronology.
void independent_score_cache(){
    const auto bits=[](double a,double b){return std::memcmp(&a,&b,sizeof(double))==0;};
    const auto same=[](const auto& a,const auto& b){return a.rows()==b.rows()&&a.cols()==b.cols()&&
        (a.size()==0||std::memcmp(a.data(),b.data(),static_cast<std::size_t>(a.size())*sizeof(double))==0);};
    for(int fixture=0;fixture<140;++fixture){
        const Index n=1+fixture%12,m=5+fixture%29;
        Matrix J=Matrix::Zero(m,n);std::vector<Index> axes(static_cast<std::size_t>(m),-1);
        DOptimalMeasurementOptions options;options.measurement_count=fixture%(m+1);
        options.prior_information_root=Matrix::Identity(n,n);options.standard_deviations=Vector::Ones(m);
        options.parameter_scales=Vector::Ones(n);options.relative_score_tolerance=fixture%3==0?0.:1e-12;
        for(Index c=0;c<n;++c){
            options.prior_information_root(c,c)=fixture%7==0?std::scalbn(1.,static_cast<int>(c%3)*700-700):.5+.25*(c%5);
            options.parameter_scales(c)=fixture%11==0?std::scalbn(1.,static_cast<int>(c%3)*500-500):1.;
        }
        if(fixture%13==0)options.prior_root_exponent=1048576;
        if(fixture%13==1)options.prior_root_exponent=-1048576;
        for(Index i=0;i<m;++i)if(fixture%17!=0&&(i+fixture)%7!=0){
            const Index axis=fixture%5==0?0:(i*7+fixture)%n;axes[static_cast<std::size_t>(i)]=axis;
            J(i,axis)=fixture%7==0?std::scalbn(i%2?-1.:1.,static_cast<int>(i%3)*900-900):static_cast<double>(i%2?-1:1)*(.5+.25*(i%9));
            options.standard_deviations(i)=fixture%11==0?std::scalbn(1.,static_cast<int>(i%3)*500-500):1.;
        }
        options.reuse_projected_scores=false;const auto eager=select_d_optimal_measurements(J,options);
        options.reuse_projected_scores=true;const auto cached=select_d_optimal_measurements(J,options);
        success(eager,"Independent eager cache oracle");success(cached,"Independent cached design");
        require(eager.selected_indices==cached.selected_indices&&eager.status==cached.status&&eager.message==cached.message&&
            eager.information_root_available==cached.information_root_available&&eager.information_root_exponent==cached.information_root_exponent&&
            same(eager.marginal_log_gains,cached.marginal_log_gains)&&same(eager.log_quadratic_scores,cached.log_quadratic_scores)&&
            same(eager.cumulative_log_gains,cached.cumulative_log_gains)&&same(eager.information_root,cached.information_root)&&
            same(eager.log_information_root_diagonal,cached.log_information_root_diagonal)&&bits(eager.total_log_gain,cached.total_log_gain)&&
            bits(eager.prior_log_determinant,cached.prior_log_determinant)&&bits(eager.final_log_determinant,cached.final_log_determinant)&&
            eager.exact_disjoint_path==cached.exact_disjoint_path&&eager.full_score_refreshes==cached.full_score_refreshes&&
            eager.factor_updates==cached.factor_updates&&eager.verified_projected_selections==cached.verified_projected_selections&&
            eager.projected_candidate_updates==cached.projected_candidate_updates,"Independent eager/cached exact result parity");
        std::uint64_t full=0,actual=options.measurement_count>0?static_cast<std::uint64_t>(m):0;
        std::vector<bool> used(static_cast<std::size_t>(m),false);
        for(Index k=0;k<options.measurement_count;++k){
            full+=static_cast<std::uint64_t>(m-k);const auto chosen=cached.selected_indices[static_cast<std::size_t>(k)];
            used[static_cast<std::size_t>(chosen)]=true;const auto axis=axes[static_cast<std::size_t>(chosen)];
            if(k+1<options.measurement_count&&axis>=0)for(Index j=0;j<m;++j)
                if(!used[static_cast<std::size_t>(j)]&&axes[static_cast<std::size_t>(j)]==axis)++actual;
        }
        require(eager.direct_score_evaluations==full&&cached.direct_score_evaluations==actual,"Actual changed-axis score work accounting");
    }
}

void coupled_direct_scratch_zero_overwrite(){
    // Alternating zero and dense candidates exercise scratch reuse across
    // exact solves. An earlier nonzero coordinate must never enter a later
    // zero candidate, including on direct projected-winner verification.
    Matrix J=Matrix::Zero(12,16);
    for(Index i=0;i<12;i+=2)for(Index j=0;j<16;++j)
        J(i,j)=.125*static_cast<double>((i*3+j*5)%17-8);
    J.row(2)=J.row(0);
    Matrix prior=Matrix::Identity(16,16);
    for(Index j=1;j<16;++j)for(Index i=0;i<j;++i)prior(i,j)=((i+j)%2==0?.03125:-.03125);
    DOptimalMeasurementOptions o;o.measurement_count=J.rows();o.prior_information_root=prior;
    const auto ref=greedy_reference(J,prior,J.rows(),o.relative_score_tolerance);
    for(bool reuse:{false,true}){
        o.reuse_projected_scores=reuse;
        const auto fit=select_d_optimal_measurements(J,o);success(fit,"Coupled reused direct solve scratch");
        require(!fit.exact_disjoint_path&&fit.selected_indices==ref.selected,"Reused exact coordinates preserve coupled greedy order");
        near_vector(fit.marginal_log_gains,ref.gains,2e-13,"Coupled direct scratch marginal gains");
        for(Index i=6;i<12;++i){
            require(fit.selected_indices[static_cast<std::size_t>(i)]==2*(i-6)+1,
                    "Zero rows select last in stable smallest-index order");
            require(fit.marginal_log_gains(i)==0.&&std::isinf(fit.log_quadratic_scores(i))&&fit.log_quadratic_scores(i)<0.,
                    "Zero direct solve overwrites prior scratch factors");
        }
        const Matrix root=physical_root(fit);
        require((root.transpose()*root-ref.information).norm()<1e-12,"Unchanged information root after zero-row selections");
    }
}

void independent_family(){
    std::mt19937_64 random(0xd028ULL);std::uniform_real_distribution<double> value(-1.,1.);
    double gain_error=0.,root_error=0.,paired_error=0.;Index reused=0;
    for(int k=0;k<96;++k){
        const Index n=2+k%6,m=n+5+k%7,count=1+k%m;
        Matrix J(m,n),R=Matrix::Identity(n,n);for(Index i=0;i<J.size();++i)J.data()[i]=value(random);
        for(Index i=0;i<n;++i){R(i,i)=.5+std::abs(value(random));for(Index j=i+1;j<n;++j)R(i,j)=.15*value(random);}
        DOptimalMeasurementOptions options;options.measurement_count=count;options.prior_information_root=R;
        options.standard_deviations.resize(m);for(Index i=0;i<m;++i)options.standard_deviations(i)=.5+std::abs(value(random));
        options.parameter_scales.resize(n);for(Index i=0;i<n;++i)options.parameter_scales(i)=.5+std::abs(value(random));
        options.maximum_projection_steps=4;
        Matrix a=J*options.parameter_scales.asDiagonal();a.array().colwise()/=options.standard_deviations.array();
        const auto reference=greedy_reference(a,R,count,options.relative_score_tolerance);
        const auto fit=select_d_optimal_measurements(J,options);success(fit,"Projected independent design family");
        auto eager_options=options;eager_options.reuse_projected_scores=false;
        const auto eager=select_d_optimal_measurements(J,eager_options);success(eager,"Eager independent design family");
        require(fit.selected_indices==reference.selected&&eager.selected_indices==reference.selected,"Independent greedy selections agree");
        near_vector(fit.marginal_log_gains,reference.gains,2e-11,"Independent greedy gains");
        near_vector(eager.marginal_log_gains,reference.gains,2e-11,"Independent eager gains");
        const Matrix root=physical_root(fit);const double error=(root.transpose()*root-reference.information).cwiseAbs().maxCoeff();
        require(error<2e-11,"Independent original information root reconstruction");
        near(fit.total_log_gain,reference.gains.sum(),2e-11,"Independent total gain");
        near(fit.final_log_determinant,logdet(reference.information),2e-11,"Independent final log determinant");
        gain_error=std::max(gain_error,(fit.marginal_log_gains-reference.gains).cwiseAbs().maxCoeff());
        paired_error=std::max(paired_error,(fit.marginal_log_gains-eager.marginal_log_gains).cwiseAbs().maxCoeff());
        root_error=std::max(root_error,error);reused+=fit.verified_projected_selections;
    }
    require(reused>0,"Actual verified orthogonal score reuse");
    std::cout<<"independent greedy families=96 max_gain_error="<<gain_error<<" max_root_error="<<root_error
             <<" eager_projected_difference="<<paired_error<<" verified_projected_selections="<<reused<<'\n';
}
}

int main(){
    near_unit_log_determinants();
    Matrix J(4,1);J<<1,3,2,0;DOptimalMeasurementOptions options;options.measurement_count=2;
    auto fit=select_d_optimal_measurements(J,options);success(fit,"Analytic scalar greedy");
    require(fit.selected_indices==std::vector<Index>({1,2})&&fit.exact_disjoint_path,"Scalar ordered choices");
    near(fit.marginal_log_gains(0),std::log(10.),1e-14,"First scalar gain");
    near(fit.marginal_log_gains(1),std::log(1.4),1e-14,"Second scalar gain");
    near(fit.total_log_gain,std::log(14.),1e-14,"Scalar logdet improvement");
    near(physical_root(fit)(0,0),std::sqrt(14.),1e-14,"Scalar root");

    J=Matrix::Zero(4,2);J(0,0)=4.;J(1,0)=3.;J(2,1)=2.;J(3,1)=1.;options.measurement_count=3;
    fit=select_d_optimal_measurements(J,options);success(fit,"Analytic independent directional choices");
    require(fit.selected_indices==std::vector<Index>({0,2,1}),"Marginal gain balances independent axes");
    near(fit.total_log_gain,std::log(26.*5.),1e-14,"Analytic independent final determinant");

    // Rank-deficient candidate pool is valid with SPD prior; deterministic ties
    // include repeated equal candidate rows but never repeat a selected index.
    J.resize(4,2);J<<1,1,1,1,0,0,1,1;options= DOptimalMeasurementOptions{};options.measurement_count=4;
    fit=select_d_optimal_measurements(J,options);success(fit,"Rank-deficient candidate pool and ties");
    require(fit.selected_indices==std::vector<Index>({0,1,3,2})&&fit.factor_updates==4,"No repeated indices, smallest exact tie");
    near(fit.total_log_gain,std::log(7.),1e-13,"Rank-one regularized information determinant");
    require(fit.full_score_refreshes>1,"Near ties refresh direct scores");
    // A highly anisotropic but positive prior prevents certification of early
    // projected scores. The guarded route must refresh and match direct greedy
    // scores rather than assuming a well-conditioned information metric.
    J.resize(6,2);J<<1,.2,-.4,1,.6,-.8,1.1,.4,.1,1.2,-.7,.3;
    options=DOptimalMeasurementOptions{};options.measurement_count=4;
    options.prior_information_root=Matrix::Identity(2,2);options.prior_information_root(0,0)=1e-6;
    fit=select_d_optimal_measurements(J,options);success(fit,"Ill-conditioned prior refresh guard");
    auto eager_guard=options;eager_guard.reuse_projected_scores=false;
    const auto direct_guard=select_d_optimal_measurements(J,eager_guard);success(direct_guard,"Ill-conditioned eager reference");
    require(fit.selected_indices==direct_guard.selected_indices&&fit.full_score_refreshes>=2,"Projected range/condition guard refresh");
    near_vector(fit.marginal_log_gains,direct_guard.marginal_log_gains,1e-12,"Ill-conditioned paired scores");

    // Greedy D-optimal choice is not globally optimal. An independent exact
    // determinant enumeration gives 52 while this greedy solution gives 41.
    J.resize(3,2);J<<-3,-3,-3,-2,-2,-3;options=DOptimalMeasurementOptions{};options.measurement_count=2;
    fit=select_d_optimal_measurements(J,options);success(fit,"Greedy versus exhaustive counterexample");
    require(fit.selected_indices==std::vector<Index>({0,1}),"Expected greedy order, not global optimum");
    double optimum=0.;for(Index i=0;i<3;++i)for(Index j=i+1;j<3;++j){
        const Matrix F=Matrix::Identity(2,2)+J.row(i).transpose()*J.row(i)+J.row(j).transpose()*J.row(j);
        optimum=std::max(optimum,F.determinant());
    }
    near(std::exp(fit.total_log_gain),41.,1e-12,"Exact greedy determinant");near(optimum,52.,1e-12,"Exact globally best determinant");

    // Prior and candidate units spanning 1800 binary exponents. The second
    // finite mathematical marginal score is below physical binary64 range,
    // but its log and greedy choice remain meaningful.
    J=Matrix::Zero(3,2);J(0,0)=0x1p900;J(1,1)=0x1p-900;options=DOptimalMeasurementOptions{};options.measurement_count=2;
    options.prior_information_root=Matrix::Zero(2,2);options.prior_information_root(0,0)=0x1p-900;options.prior_information_root(1,1)=0x1p900;
    fit=select_d_optimal_measurements(J,options);success(fit,"Extreme independent prior/candidate units");
    require(fit.selected_indices==std::vector<Index>({0,1})&&fit.marginal_log_gains(1)==0.&&std::isfinite(fit.log_quadratic_scores(1)),"Underflowing score still outranks zero");
    near(fit.log_quadratic_scores(0),3600.*std::log(2.),1e-12,"Extreme positive log score");
    near(fit.log_quadratic_scores(1),-3600.*std::log(2.),1e-12,"Extreme negative log score");
    require(fit.information_root_available,"Final balanced root available");
    // A max-normalized factor would lose the tiny axis, although a different
    // common scale can preserve both represented values.
    J.setZero();options.measurement_count=1;fit=select_d_optimal_measurements(J,options);success(fit,"Common root uses full binary64 range");
    require(fit.information_root_available,"1800-exponent prior remains reusable");
    const Matrix prior_again=physical_root(fit);require(prior_again(0,0)==0x1p-900&&prior_again(1,1)==0x1p900,"Exact reusable unbalanced prior");
    // For an exponent separation greater than binary64's full representable
    // range, only the logarithmic diagonal can be returned.
    J=Matrix::Zero(1,2);J(0,0)=0x1p900;options.parameter_scales.resize(2);options.parameter_scales<<0x1p900,1.;
    options.prior_information_root=Matrix::Zero(2,2);options.prior_information_root(0,0)=1.;options.prior_information_root(1,1)=0x1p-900;
    fit=select_d_optimal_measurements(J,options);success(fit,"No common binary64 root, valid logarithmic design");
    require(!fit.information_root_available&&fit.information_root.size()==0&&fit.log_information_root_diagonal.allFinite(),"Explicit non-reusable range");

    // A scaled physical information root may itself overflow double yet be
    // returned as a reusable mantissa/exponent and maintain the design gain.
    J.resize(2,1);J<<0x1p900,0x1p899;options=DOptimalMeasurementOptions{};options.measurement_count=1;
    options.parameter_scales=Vector::Constant(1,0x1p900);
    const auto first=select_d_optimal_measurements(J,options);success(first,"Root outside physical binary64 range");
    require(first.information_root_available&&first.information_root_exponent>1024,"Reusable scaled root");
    auto next_options=options;next_options.prior_information_root=first.information_root;next_options.prior_root_exponent=first.information_root_exponent;
    Matrix remaining(1,1);remaining<<0x1p899;
    auto next=select_d_optimal_measurements(remaining,next_options);success(next,"Chained scaled prior");
    options.measurement_count=2;const auto both=select_d_optimal_measurements(J,options);success(both,"One-shot two measurement design");
    near(first.total_log_gain+next.total_log_gain,both.total_log_gain,1e-12,"Chained logdet gain");
    near(next.final_log_determinant,both.final_log_determinant,1e-12,"Chained final information");

    // Extreme dense but representable normalized root and candidate. The
    // direct quadratic score can exceed double although the logarithmic gain
    // and square-root update remain representable.
    J.resize(1,2);J<<0x1p500,0x1p500;options=DOptimalMeasurementOptions{};options.measurement_count=1;
    options.prior_information_root=0x1p-500*Matrix::Identity(2,2);
    fit=select_d_optimal_measurements(J,options);success(fit,"Extreme dense exponent-separated score");
    near(fit.total_log_gain,2001.*std::log(2.),1e-11,"Extreme dense exact gain");
    require(fit.information_root_available&&!fit.exact_disjoint_path,"Dense scaled-root update");

    // A single score comparison close enough to be considered a tie is
    // anchored to the global maximum rather than a pairwise ordering.
    J.resize(3,1);J<<1.,1.+2e-13,1.+4e-13;options=DOptimalMeasurementOptions{};options.measurement_count=1;
    options.relative_score_tolerance=1e-12;fit=select_d_optimal_measurements(J,options);success(fit,"Global relative tie set");
    require(fit.selected_indices[0]==0,"Smallest tie index");
    options.relative_score_tolerance=0.;fit=select_d_optimal_measurements(J,options);success(fit,"Strict distinct scores");
    require(fit.selected_indices[0]==2,"Strict maximum score");

    J.resize(1,2);J<<0x1p900,0x1p-900;options=DOptimalMeasurementOptions{};options.measurement_count=1;
    fit=select_d_optimal_measurements(J,options);require(!fit.complete()&&fit.selected_indices.empty(),"Unrepresentable coupled design cannot silently erase candidate direction");
    options.measurement_count=0;fit=select_d_optimal_measurements(J,options);success(fit,"Zero budget returns prior");
    require(fit.selected_indices.empty()&&fit.information_root_available&&fit.total_log_gain==0.&&fit.direct_score_evaluations==0,"Zero budget exact work");
    bool invalid=false;options.measurement_count=2;try{select_d_optimal_measurements(J,options);}catch(const std::invalid_argument&){invalid=true;}
    require(invalid,"Reject excessive distinct budget");
    options.measurement_count=1;options.standard_deviations=Vector::Zero(1);invalid=false;
    try{select_d_optimal_measurements(J,options);}catch(const std::invalid_argument&){invalid=true;}require(invalid,"Reject zero noise variance scale");
    options.standard_deviations=Vector::Constant(1,-1.);invalid=false;
    try{select_d_optimal_measurements(J,options);}catch(const std::invalid_argument&){invalid=true;}require(invalid,"Reject negative noise scale");
    options=DOptimalMeasurementOptions{};options.prior_information_root=Matrix::Ones(2,2);invalid=false;
    try{select_d_optimal_measurements(J,options);}catch(const std::invalid_argument&){invalid=true;}require(invalid,"Reject non-triangular prior");
    options.prior_information_root=Matrix::Zero(2,2);invalid=false;
    try{select_d_optimal_measurements(J,options);}catch(const std::invalid_argument&){invalid=true;}require(invalid,"Reject singular prior");
    options=DOptimalMeasurementOptions{};options.maximum_workspace_entries=1;invalid=false;
    try{select_d_optimal_measurements(J,options);}catch(const std::length_error&){invalid=true;}require(invalid,"Workspace budget guard");
    coupled_direct_scratch_zero_overwrite();independent_family();
    independent_score_cache();
}
