#include <control_library/cluster_sandwich_covariance.hpp>
#include <Eigen/QR>
#include <algorithm>
#include <initializer_list>
#include <cfenv>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
using namespace control_library;
namespace {
using Index=Eigen::Index;
void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
Vector vec(std::initializer_list<double> list){Vector x(static_cast<Index>(list.size()));Index i=0;for(double a:list)x(i++)=a;return x;}
template<class F> void invalid(F fn){try{fn();}catch(const std::invalid_argument&){return;}throw std::runtime_error("Expected invalid input");}
template<class F> void length(F fn){try{fn();}catch(const std::length_error&){return;}throw std::runtime_error("Expected workspace rejection");}
void close(const Matrix& actual,const Matrix& expected,double tol,const char* why){
    require(actual.rows()==expected.rows()&&actual.cols()==expected.cols()&&actual.allFinite(),why);
    require((actual-expected).cwiseAbs().maxCoeff()<=tol*std::max(1.,expected.cwiseAbs().maxCoeff()),why);
}
void checks(const ClusterSandwichResult& a,std::size_t groups,std::size_t p){
    require(a.complete()&&a.rank_available&&a.rank==static_cast<Index>(p)&&a.groups==groups&&a.groups_completed==groups&&
        a.completed_covariance_pairs==p*(p+1)/2&&a.guarded_gram_pairs+a.exact_gram_pairs==a.completed_covariance_pairs,
        "Complete cluster and triangle accounting");
    require((a.covariance_fractions-a.covariance_fractions.transpose()).isZero(0.)&&
        (a.covariance_exponents.array()==a.covariance_exponents.transpose().array()).all(),"Scaled covariance symmetry");
}
Matrix direct_pairs(const Matrix& j,const Vector& r,const std::vector<std::size_t>& g){
    // Independent small direct influence solve and ordered within-cluster pair sum.
    const Matrix z=j.colPivHouseholderQr().solve(Matrix::Identity(j.rows(),j.rows()));
    Matrix c=Matrix::Zero(j.cols(),j.cols());
    for(Index i=0;i<j.rows();++i)for(Index k=0;k<j.rows();++k)if(g[static_cast<std::size_t>(i)]==g[static_cast<std::size_t>(k)])
        c.noalias()+=(r(i)*r(k))*z.col(i)*z.col(k).transpose();
    return c;
}
void analytic(){
    Matrix j(5,2);j.col(0).setOnes();j.col(1)=vec({-2.,-1.,0.,1.,2.});const auto r=vec({1.,-2.,2.,-2.,1.});
    const std::vector<std::size_t> labels{17,17,908,908,2};Matrix expected(2,2);expected<<2./25.,1./25.,1./25.,2./25.;
    auto s=estimate_cluster_sandwich_covariance(j,r,labels);checks(s,3,2);
    require(s.qr_factorizations==1&&s.svd_factorizations==0&&s.group_labels==std::vector<std::size_t>{17,908,2}&&
        s.group_sizes==std::vector<std::size_t>{2,2,1},"First appearance/group sizes and screened QR");
    close(s.covariance,expected,1e-14,"Exact dense CR0 fixture");
    ClusterSandwichOptions o;o.kind=ClusterSandwichKind::cr1;o.force_svd=true;o.use_guarded_gram=false;
    auto t=estimate_cluster_sandwich_covariance(j,r,labels,o);checks(t,3,2);
    require(t.svd_factorizations==1&&t.degrees_of_freedom_factor==2.,"Explicit CR1 DOF and SVD");
    close(t.covariance,2.*expected,1e-14,"Exact dense CR1 fixture");
    o={};const std::vector<std::size_t> singleton{5,4,3,2,1};
    Matrix hc(2,2);hc<<14./25.,0.,0.,4./25.;
    close(estimate_cluster_sandwich_covariance(j,r,singleton,o).covariance,hc,1e-14,"Singleton groups HC0 formula");
    o.kind=ClusterSandwichKind::cr1;close(estimate_cluster_sandwich_covariance(j,r,singleton,o).covariance,(5./3.)*hc,1e-14,"Singleton groups HC1 formula");
    o={};Matrix reordered(5,2);Vector rr(5);std::vector<std::size_t> rg;
    const Index order[]{0,4,2,1,3};for(Index i=0;i<5;++i){reordered.row(i)=j.row(order[i]);rr(i)=r(order[i]);
        rg.push_back(std::numeric_limits<std::size_t>::max()-labels[static_cast<std::size_t>(order[i])]);}
    close(estimate_cluster_sandwich_covariance(reordered,rr,rg).covariance,expected,1e-14,"Noncontiguous labels and row reordering");
    const std::vector<std::size_t> one(5,0);s=estimate_cluster_sandwich_covariance(j,r,one);checks(s,1,2);
    require(s.covariance.isZero(0.)&&s.standard_errors.isZero(0.)&&
        (s.log_standard_errors.array()==-std::numeric_limits<double>::infinity()).all(),"Exactly stationary one-cluster descriptive zero");
    o.kind=ClusterSandwichKind::cr1;invalid([&]{estimate_cluster_sandwich_covariance(j,r,one,o);});
    o={};s=estimate_cluster_sandwich_covariance(j,Vector::Zero(5),labels);checks(s,3,2);require(s.covariance.isZero(0.),"Zero residuals covariance zero");
    const Matrix scalar=Matrix::Ones(2,1);s=estimate_cluster_sandwich_covariance(scalar,vec({1.,1.}),{4,4});
    require(s.complete()&&s.covariance(0,0)==1.,"One-cluster nonstationary descriptive diagnostic");
    const Matrix identity=Matrix::Identity(2,2);s=estimate_cluster_sandwich_covariance(identity,vec({1.,2.}),{4,5});
    require(s.complete()&&s.covariance(0,0)==1.&&s.covariance(1,1)==4.,"Full rank n=p CR0 algebraic diagnostic");
    o.kind=ClusterSandwichKind::cr1;invalid([&]{estimate_cluster_sandwich_covariance(identity,vec({1.,2.}),{4,5},o);});
    std::cout<<"Dense CR0/CR1 analytic; singleton, label order, one cluster, n=p, zero exact score PASS\n";
}
void cancellation(){
    Matrix j=Matrix::Zero(8,2);j.topRows(4).col(0).setOnes();j.bottomRows(4).col(1).setOnes();
    const double m=0x1p53;Vector r=vec({m,1.,-m,-1.,m,-1.,-m,1.});const std::vector<std::size_t> g{9,9,9,1,9,9,9,1};
    auto a=estimate_cluster_sandwich_covariance(j,r,g);checks(a,2,2);Matrix e(2,2);e<<.125,-.125,-.125,.125;
    require(a.disjoint_support&&(a.covariance-e).isZero(0.),"Grouped score cancellation exact rank-one covariance");
    ClusterSandwichOptions o;o.kind=ClusterSandwichKind::cr1;a=estimate_cluster_sandwich_covariance(j,r,g,o);
    close(a.covariance,(7./3.)*e,1e-14,"CR1 for two exact cancellation groups");
    for(int exp:{53,500,900}){
        const double big=std::scalbn(1.,exp);j=Matrix::Zero(12,2);r.resize(12);std::vector<std::size_t> labels;
        const double u[]{big,big,-big,-big,1.,-1.},v[]{big,-big,big,-big,1.,-1.};
        for(Index i=0;i<6;++i){j(2*i,0)=1.;j(2*i+1,1)=1.;r(2*i)=u[i];r(2*i+1)=v[i];
            labels.push_back(static_cast<std::size_t>(i));labels.push_back(static_cast<std::size_t>(i));}
        o={};auto q=estimate_cluster_sandwich_covariance(j,r,labels,o);checks(q,6,2);
        require(std::abs(q.covariance(0,1)-1./18.)<1e-16&&q.exact_gram_pairs>0&&q.standard_errors_representable,
            "Exact huge signed Gram cancellation preserves 1/18");
        if(exp==900)require(!q.covariance_representable&&std::isinf(q.covariance(0,0))&&std::isfinite(q.standard_errors(0)),"Physical covariance overflow, finite scaled standard error");
        Matrix scaled=j;scaled.col(0)*=0x1p450;scaled.col(1)*=0x1p-450;
        auto z=estimate_cluster_sandwich_covariance(scaled,r,labels,o);checks(z,6,2);
        require(std::abs(z.covariance(0,1)-1./18.)<1e-16&&
            z.covariance_fractions(0,0)==q.covariance_fractions(0,0)&&z.covariance_exponents(0,0)==q.covariance_exponents(0,0)-900&&
            z.covariance_fractions(1,1)==q.covariance_fractions(1,1)&&z.covariance_exponents(1,1)==q.covariance_exponents(1,1)+900,
            "Extreme parameter rescaling leaves cross and exponent-separated diagonals covariant");
        j.setZero();r=vec({big,1.,1.,-big,-1.,-1.,big,0.,-1.,-big,0.,1.});labels.clear();
        for(Index i=0;i<4;++i){j(3*i,0)=1.;j(3*i+1,0)=1.;j(3*i+2,1)=1.;
            for(int k=0;k<3;++k)labels.push_back(static_cast<std::size_t>(i));}
        q=estimate_cluster_sandwich_covariance(j,r,labels,o);checks(q,4,2);
        require(q.covariance(0,1)==1./16.&&q.covariance(1,1)==.25&&q.exact_gram_pairs>=2,
            "Full exact grouped score tail survives Gram: 1/16, not rounded-score zero");
        o.use_guarded_gram=false;z=estimate_cluster_sandwich_covariance(j,r,labels,o);checks(z,4,2);
        require(z.covariance(0,1)==q.covariance(0,1)&&z.covariance_fractions(0,0)==q.covariance_fractions(0,0)&&
            z.covariance_exponents(0,0)==q.covariance_exponents(0,0),"Forced exact pair route preserves tail");
    }
    j.resize(5,2);j<<1.,0.,0.,1.,0.,0.,1.,0.,0.,1.;r=vec({1.,2.,0x1p900,-1.,-2.});
    a=estimate_cluster_sandwich_covariance(j,r,{7,7,9,8,8});e<<.5,1.,1.,2.;
    require(a.complete()&&(a.covariance-e).isZero(0.),"Zero design row huge residual ignored in score");
    j=Matrix::Constant(2,1,0x1p900);a=estimate_cluster_sandwich_covariance(j,vec({1.,-1.}),{0,1});
    require(a.complete()&&!a.covariance_representable&&a.covariance(0,0)==0.&&a.covariance_fractions(0,0)>0.&&
        a.standard_errors_representable&&a.standard_errors(0)>0.,"Physical covariance underflow with nonzero scaled entry and finite standard error");
    std::cout<<"Signed range/cross cancellation, full group-score tail at three exponents, scaled physical range PASS\n";
}
void reviewed_controls(){
    // Nontrivial QR column pivot (second column has the larger norm) and
    // physical recoding, with exact stationary residuals and analytic CR0.
    Matrix j(4,2);j<<1.,1.,1.,1.,0.,1.,0.,1.;Vector r=vec({1.,-1.,2.,-2.});
    const std::vector<std::size_t> labels{9,7,9,7};Matrix expected(2,2);expected<<.5,-1.,-1.,2.;
    for(bool svd:{false,true}){
        ClusterSandwichOptions o;o.force_svd=svd;
        auto a=estimate_cluster_sandwich_covariance(j,r,labels,o);checks(a,2,2);
        require(svd?a.svd_factorizations==1:(a.qr_factorizations==1&&a.svd_factorizations==0),"Dense pivot/SVD fixture route");
        close(a.covariance,expected,1e-14,"Nontrivial pivot covariance in original order");
        o.kind=ClusterSandwichKind::cr1;a=estimate_cluster_sandwich_covariance(j,r,labels,o);
        require(a.complete()&&a.degrees_of_freedom_factor==3.,"Pivot CR1 exact factor");
        close(a.covariance,3.*expected,2e-14,"Pivot CR1 formula");
        Matrix recoded=j;recoded.col(0)*=0x1p500;recoded.col(1)*=0x1p-500;
        o.kind=ClusterSandwichKind::cr0;const auto b=estimate_cluster_sandwich_covariance(recoded,r,labels,o);checks(b,2,2);
        require(b.covariance_representable&&std::abs(b.covariance(0,1)+1.)<2e-14&&
            std::abs(std::scalbn(b.covariance(0,0),1000)-.5)<2e-14&&
            std::abs(std::scalbn(b.covariance(1,1),-1000)-2.)<3e-14,"Dense pivot recoding 2^+-500");
    }
    const double tiny=std::numeric_limits<double>::denorm_min();
    // Normalized leading Gram and envelope can both be zero for this overlap.
    // The surviving physical covariance is nevertheless representable.
    j=Matrix::Zero(6,2);for(Index i=0;i<3;++i){j(2*i,0)=0x1p-1000;j(2*i+1,1)=0x1p-1000;}
    r=vec({1.,0.,0.,1.,tiny,tiny});
    auto a=estimate_cluster_sandwich_covariance(j,r,{0,0,1,1,2,2});checks(a,3,2);
    const double cross=0x1p-148/9.;
    require(a.covariance(0,1)>0.&&std::abs(a.covariance(0,1)/cross-1.)<2e-15&&
        !a.covariance_representable&&std::isinf(a.covariance(0,0))&&a.standard_errors_representable,
        "Tiny true normalized overlap must not be discarded by rounded Gram zero");
    // Independent scaled variance and SE range flags at the binary64 boundary.
    j=Matrix::Ones(2,1);r=vec({tiny,-tiny});
    ClusterSandwichOptions o;
    a=estimate_cluster_sandwich_covariance(j,r,{0,1},o);checks(a,2,1);
    require(a.covariance(0,0)==0.&&!a.covariance_representable&&a.covariance_fractions(0,0)==.5&&
        a.covariance_exponents(0,0)==-2148&&a.standard_errors(0)==tiny&&a.standard_errors_representable&&
        std::isfinite(a.log_standard_errors(0)),"CR0 d^2/2 variance underflow but SE rounds d");
    o.kind=ClusterSandwichKind::cr1;a=estimate_cluster_sandwich_covariance(j,r,{0,1},o);checks(a,2,1);
    require(a.covariance(0,0)==0.&&!a.covariance_representable&&a.covariance_fractions(0,0)==.5&&
        a.covariance_exponents(0,0)==-2147&&a.standard_errors(0)==tiny&&a.standard_errors_representable,
        "CR1 d^2 variance underflow and representable d SE");
    j=Matrix::Ones(4,1);r=vec({tiny,0.,-tiny,0.});
    for(bool cr1:{false,true}){o.kind=cr1?ClusterSandwichKind::cr1:ClusterSandwichKind::cr0;
        a=estimate_cluster_sandwich_covariance(j,r,{0,0,1,1},o);checks(a,2,1);
        require(a.covariance(0,0)==0.&&!a.covariance_representable&&a.covariance_fractions(0,0)==.5&&
            a.covariance_exponents(0,0)==(cr1?-2149:-2150)&&a.standard_errors(0)==0.&&!a.standard_errors_representable&&
            std::isfinite(a.log_standard_errors(0)),"CR0/CR1 nonzero variance and SE zero/tie, finite log");}
    j.resize(2,1);j<<0x1p100,tiny;r=vec({0.,0x1p1023});o={};
    a=estimate_cluster_sandwich_covariance(j,r,{0,1},o);require(!a.complete(),"Irreversible equilibration can conceal real finite covariance, reject");
    // Count exact logical disjoint energies, raw scores and both Gram passes.
    j=Matrix::Ones(2,1);r=vec({1.,-1.});o.use_guarded_gram=false;o.maximum_exact_products=7;
    a=estimate_cluster_sandwich_covariance(j,r,{0,1},o);
    require(!a.complete()&&a.status==NumericalStatus::max_iterations&&a.exact_products==7&&a.groups_completed==2&&
        a.completed_covariance_pairs==0&&a.exact_gram_pairs==0,"Exact cap7 stops before committing singleton pair");
    o.maximum_exact_products=8;a=estimate_cluster_sandwich_covariance(j,r,{0,1},o);checks(a,2,1);
    require(a.exact_products==8&&a.covariance(0,0)==.5&&a.exact_gram_pairs==1,"Exact cap8 complete 2 energy +2 score +4 replay visits");
    o.maximum_exact_products=4;a=estimate_cluster_sandwich_covariance(j,Vector::Zero(2),{0,1},o);checks(a,2,1);
    require(a.exact_products==4&&a.covariance(0,0)==0.&&a.exact_gram_pairs==1,"All-zero scores still charge energy/raw, Gram needs no visits");
    o.maximum_exact_products=3;a=estimate_cluster_sandwich_covariance(j,Vector::Zero(2),{0,1},o);
    require(!a.complete()&&a.exact_products==3&&a.groups_completed==1&&a.completed_covariance_pairs==0,"All-zero cap3 incomplete second group");
    o.maximum_exact_products=0;a=estimate_cluster_sandwich_covariance(j,Vector::Zero(2),{0,1},o);
    require(!a.complete()&&a.exact_products==0&&!a.rank_available&&a.groups_completed==0,"Zero cap before first energy visit");
    std::cout<<"Reviewed dense pivot, masked tiny overlap, variance/SE flags, finite lost-scale witness and crisp cap controls PASS\n";
}
void random_cases(){
    std::mt19937 gen(170431);std::uniform_int_distribution<int> d(-4,4),rd(-9,9);double worst=0.;
    for(int test=0;test<96;++test){const Index p=1+test%4,n=p+5+test%5;Matrix j(n,p);Vector r(n);std::vector<std::size_t> labels;
        for(Index i=0;i<n;++i){r(i)=rd(gen)/4.;labels.push_back(static_cast<std::size_t>((i+test)%3));
            for(Index a=0;a<p;++a)j(i,a)=i<p?(i==a?1.:0.):static_cast<double>(d(gen))/2.;}
        const Matrix ref=direct_pairs(j,r,labels);
        for(int variant=0;variant<3;++variant){ClusterSandwichOptions o;o.force_svd=variant==1;o.use_guarded_gram=variant!=2;
            const auto s=estimate_cluster_sandwich_covariance(j,r,labels,o);checks(s,3,static_cast<std::size_t>(p));
            const double error=(s.covariance-ref).cwiseAbs().maxCoeff()/std::max(1.,ref.cwiseAbs().maxCoeff());worst=std::max(worst,error);
            require(error<2e-12&&s.covariance_representable&&s.standard_errors_representable,"Independent direct ordered row-pair covariance");}
    }
    std::cout<<"96 direct paired references, 3 routes, max scaled error "<<worst<<'\n';
}
void failures(){
    Matrix j=Matrix::Zero(5,2);j.topRows(4).col(0).setOnes();j(4,1)=1.;const Vector r=Vector::Ones(5);const std::vector<std::size_t> g{1,1,2,2,2};
    ClusterSandwichOptions o;o.relative_rank_tolerance=.5;auto a=estimate_cluster_sandwich_covariance(j,r,g,o);
    require(!a.complete()&&a.rank_available&&a.rank==1,"Exact represented disjoint rank cutoff tie excluded");
    o.relative_rank_tolerance=std::nextafter(.5,0.);a=estimate_cluster_sandwich_covariance(j,r,g,o);require(a.complete()&&a.rank==2,"Strictly above threshold retained");
    o={};o.use_guarded_gram=false;a=estimate_cluster_sandwich_covariance(j,r,g,o);require(a.complete()&&a.exact_products>0,"Exact product accounting baseline");
    const auto full=a.exact_products;o.maximum_exact_products=full-1;auto b=estimate_cluster_sandwich_covariance(j,r,g,o);
    require(!b.complete()&&b.status==NumericalStatus::max_iterations&&b.exact_products==full-1&&b.completed_covariance_pairs<3,"Exact pair budget stop and accepted prefix");
    o.maximum_exact_products=0;b=estimate_cluster_sandwich_covariance(j,r,g,o);require(!b.complete()&&b.exact_products==0&&b.status==NumericalStatus::max_iterations,"Zero exact work cap");
    o={};o.maximum_expansion_components=1;b=estimate_cluster_sandwich_covariance(j,r,g,o);
    require(!b.complete()&&b.status==NumericalStatus::max_iterations&&b.peak_expansion_components<=1,"Live expansion cap");
    o={};o.maximum_workspace_entries=4;length([&]{estimate_cluster_sandwich_covariance(j,r,g,o);});
    o={};Matrix deficient=Matrix::Ones(5,2);b=estimate_cluster_sandwich_covariance(deficient,r,g,o);
    require(!b.complete()&&b.rank_available&&b.rank==1,"Deficient dense design no covariance");
    Matrix under=Matrix::Ones(2,3);b=estimate_cluster_sandwich_covariance(under,Vector::Ones(2),{0,1},o);
    require(!b.complete()&&b.rank_available&&b.rank<3,"Underdetermined design no covariance");
    Matrix range(2,1);range<<std::numeric_limits<double>::max(),std::numeric_limits<double>::denorm_min();
    b=estimate_cluster_sandwich_covariance(range,Vector::Ones(2),{0,1},o);require(!b.complete(),"Irreversible column scale loss rejected");
    invalid([&]{estimate_cluster_sandwich_covariance(j,r,{0},o);});
    invalid([&]{estimate_cluster_sandwich_covariance(j,Vector::Constant(5,std::numeric_limits<double>::quiet_NaN()),g,o);});
    o.relative_rank_tolerance=1.;invalid([&]{estimate_cluster_sandwich_covariance(j,r,g,o);});
    o={};o.maximum_expansion_components=0;invalid([&]{estimate_cluster_sandwich_covariance(j,r,g,o);});
    o={};const int mode=std::fegetround();if(std::fesetround(FE_DOWNWARD)==0){bool rejected=false;
        try{estimate_cluster_sandwich_covariance(j,r,g,o);}catch(const std::invalid_argument&){rejected=true;}
        const int after=std::fegetround();const int restored=std::fesetround(mode);
        require(rejected&&after==FE_DOWNWARD&&restored==0,"Unsupported directed rounding rejected without mutation");}
    std::cout<<"Rank, resource, validation and rounding mode controls PASS\n";
}
} // namespace
int main(){analytic();cancellation();reviewed_controls();random_cases();failures();return 0;}
