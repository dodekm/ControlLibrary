#include <control_library/randomized_svd.hpp>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <cfenv>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
using namespace control_library;
namespace {
void require(bool v,const char* why){if(!v)throw std::runtime_error(why);}
void near(double a,double b,double tol,const char* why){
    if(!std::isfinite(a)||!std::isfinite(b)||std::abs(a-b)>tol){
        std::cerr<<why<<": "<<a<<" vs "<<b<<" tolerance "<<tol<<'\n';throw std::runtime_error(why);
    }
}
Matrix approximation(const RandomizedSVDResult& r){
    require(r.verified_approximation&&r.left.cols()==r.retained_order&&r.right.cols()==r.retained_order,"verified dimensions");
    return r.left*r.scaled_singular_values.asDiagonal()*r.right.transpose();
}
long double independent_error(const Matrix& a,const RandomizedSVDResult& r){
    long double error=0.,total=0.;
    for(Eigen::Index j=0;j<a.cols();++j)for(Eigen::Index i=0;i<a.rows();++i){
        const long double x=std::scalbn(static_cast<long double>(a(i,j)),-r.data_exponent);
        long double p=0.;
        for(Eigen::Index l=0;l<r.retained_order;++l)
            p+=static_cast<long double>(r.left(i,l))*r.scaled_singular_values(l)*r.right(j,l);
        const long double residual=x-p;error+=residual*residual;total+=x*x;
    }
    return total==0.?0.:std::sqrt(error/total);
}
void verify(const Matrix& a,const RandomizedSVDResult& r,double tol){
    require(r.verified_approximation&&r.left.rows()==a.rows()&&r.right.rows()==a.cols(),"verified original orientation");
    require(r.retained_order<=r.requested_order&&r.matrix_passes>=5,"rank and passes");
    const double e=static_cast<double>(independent_error(a,r));
    near(r.relative_frobenius_error,e,tol,"independent original-data residual");
    const Matrix reconstructed=approximation(r);
    const Matrix normalized=a*std::scalbn(1.,-r.data_exponent);
    if(normalized.allFinite()&&normalized.norm()>0.)
        near(r.relative_frobenius_error,(normalized-reconstructed).norm()/normalized.norm(),tol,
             "independent ordinary direct reconstruction");
    require(r.relative_frobenius_error_upper>=r.relative_frobenius_error,"upper exceeds measured");
    // Extended precision itself can round a tiny cancellation. In
    // ordinary range with an independently resolvable residual the
    // computed upper estimate must contain the independent observation.
    if(e>1e-12)require(r.relative_frobenius_error_upper>=e,"upper contains independent residual");
    const Matrix id=Matrix::Identity(r.retained_order,r.retained_order);
    require((r.left.transpose()*r.left-id).norm()<tol&&
            (r.right.transpose()*r.right-id).norm()<tol,"actual orthogonality");
    require(r.energy_consistency_error<tol,"energy identity");
    const Matrix x=a*std::scalbn(1.,-r.data_exponent);
    if(x.allFinite()){
        const double n=x.norm();
        if(n>0.){
            near(r.forward_relation_error,(x*r.right-r.left*r.scaled_singular_values.asDiagonal()).norm()/n,tol,"forward relation");
            near(r.adjoint_relation_error,(x.transpose()*r.left-r.right*r.scaled_singular_values.asDiagonal()).norm()/n,tol,"adjoint relation");
        }
    }
}
void examples(){
    Matrix a=Matrix::Zero(5,4);
    RandomizedSVDOptions o;o.order=2;o.maximum_matrix_passes=0;
    auto r=randomized_svd(a,o);
    require(r.complete()&&r.verified_approximation&&r.retained_order==0&&r.relative_frobenius_error_upper==0.&&r.matrix_passes==0,"zero matrix");
    Vector u(5),v(4);u<<1.,-2.,.5,0.,3.;v<<-.5,2.,0.,1.;
    a=u*v.transpose();
    o=RandomizedSVDOptions{};o.order=3;o.maximum_relative_frobenius_error=1e-12;
    r=randomized_svd(a,o);
    require(r.complete()&&r.retained_order==1&&r.compressed_rank==1&&r.singular_values_available,"rank one");
    near(r.singular_values(0),u.norm()*v.norm(),1e-13,"rank one magnitude");
    require(r.exact_residual_entries>0&&r.matrix_passes==9&&r.completed_power_iterations==2,"rank one original guards and passes");
    verify(a,r,1e-12);
    r=randomized_svd(a.transpose(),o);
    require(r.complete()&&r.transposed_working_matrix&&r.retained_order==1,"wide orientation");
    verify(a.transpose(),r,1e-12);
    a=Matrix::Zero(7,4);a(0,0)=8.;a(1,1)=4.;a(2,2)=2.;a(3,3)=1.;
    o=RandomizedSVDOptions{};o.order=2;o.oversampling=2;o.power_iterations=0;o.maximum_relative_frobenius_error=.25;
    r=randomized_svd(a,o);
    const double expected=std::sqrt(5./85.);
    require(r.complete()&&r.retained_order==2&&r.matrix_passes==5,"full width truncated");
    near(r.singular_values(0),8.,1e-12,"first singular");
    near(r.singular_values(1),4.,1e-12,"second singular");
    near(r.relative_frobenius_error,expected,1e-13,"known optimal tail");
    near(r.retained_energy_fraction,80./85.,1e-13,"known retained energy");
    require(r.relative_frobenius_error_upper>=expected,"known tail upper");
    verify(a,r,1e-12);
    o.maximum_relative_frobenius_error=.2;r=randomized_svd(a,o);
    require(r.status==NumericalStatus::tolerance_not_met&&r.verified_approximation&&r.left.cols()==2,"verified missed target");
    // Unverified budget failure never exposes a candidate.
    o.maximum_relative_frobenius_error=.25;o.maximum_matrix_passes=4;r=randomized_svd(a,o);
    require(r.status==NumericalStatus::max_iterations&&!r.verified_approximation&&r.left.cols()==0&&r.matrix_passes==4,"pass budget");
    o.maximum_matrix_passes=1;r=randomized_svd(a,o);
    require(r.status==NumericalStatus::max_iterations&&r.matrix_passes==1&&r.qr_factorizations==1,"compression budget");
    o.maximum_matrix_passes=2;o.power_iterations=2;r=randomized_svd(a,o);
    require(r.status==NumericalStatus::max_iterations&&r.completed_power_iterations==0&&r.qr_factorizations==2,"power budget");
}
void ranges(){
    Matrix a(2,2);a<<0x1p900,0.,0.,0x1p899;
    RandomizedSVDOptions o;o.order=2;o.power_iterations=0;o.maximum_relative_frobenius_error=1e-12;
    auto r=randomized_svd(a,o);
    require(r.complete()&&r.data_exponent==901&&r.singular_values_available,"large units");
    near(r.singular_values(0)/0x1p900,1.,1e-13,"large singular");
    a<<0x1p-900,0.,0.,0x1p-901;r=randomized_svd(a,o);
    require(r.complete()&&r.data_exponent==-899&&r.singular_values_available,"small units");
    near(r.singular_values(1)/0x1p-901,1.,1e-13,"small singular");
    a.resize(2,1);a<<std::numeric_limits<double>::max(),std::numeric_limits<double>::max();
    o.order=1;r=randomized_svd(a,o);
    require(r.complete()&&r.verified_approximation&&!r.singular_values_available&&r.singular_values.size()==0,"physical singular overflow");
    require(r.scaled_singular_values(0)>1.,"scaled spectrum");
    a.resize(2,2);a<<0x1p900,0.,0.,0x1p-900;r=randomized_svd(a,o);
    require(!r.complete()&&!r.verified_approximation&&r.left.cols()==0,"lost normalized component");
    a<<1.,0.,0.,3.*std::numeric_limits<double>::denorm_min();r=randomized_svd(a,o);
    require(!r.complete()&&!r.verified_approximation,"rounded nonzero normalized component");
    // Tiny discarded component remains in the direct original residual
    // even if its square would vanish in standard squaredNorm arithmetic.
    a<<1.,0.,0.,0x1p-1073;
    o.maximum_relative_frobenius_error=1e-8;r=randomized_svd(a,o);
    require(r.complete()&&r.retained_order==1&&r.relative_frobenius_error_upper>0.,"tiny residual upper");
    require(r.scaled_residual_norm>=std::numeric_limits<double>::denorm_min(),"nonzero tiny observed residual");
    const Matrix ordinary=a*std::scalbn(1.,-r.data_exponent)-approximation(r);
    std::cout<<"tiny direct norm "<<ordinary.norm()<<", guarded "<<r.scaled_residual_norm
             <<", upper "<<r.scaled_frobenius_error_upper<<'\n';
    o.maximum_relative_frobenius_error=0.;r=randomized_svd(a,o);
    require(r.status==NumericalStatus::tolerance_not_met&&r.verified_approximation,"no zero error alias");
}
void physical_convenience_rounding_modes(){
    struct Restore {int mode;~Restore(){std::fesetround(mode);}} restore{std::fegetround()};
    const double maximum=std::numeric_limits<double>::max(),d=std::numeric_limits<double>::denorm_min();
    int maximum_exponent=0;const double maximum_fraction=std::frexp(maximum,&maximum_exponent);
    RandomizedSVDOptions o;o.order=1;o.oversampling=0;o.power_iterations=0;o.maximum_matrix_passes=5;
    for(int mode:{FE_TONEAREST,FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO})if(std::fesetround(mode)==0){
        for(int k=0;k<5;++k){
            Matrix a;
            if(k==0)a=Matrix::Constant(2,1,maximum);
            else if(k==1)a=Matrix::Constant(1,1,maximum);
            else if(k==2)a=Matrix::Constant(1,1,std::nextafter(maximum,0.));
            else if(k==3)a=Matrix::Constant(1,1,0x1p1023);
            else a=Matrix::Constant(2,1,d);
            const auto r=randomized_svd(a,o);
            // Arithmetic-dependent singular verification may be unresolved
            // on another stack. Never publish physical factors in that case.
            if(!r.verified_approximation){
                require(mode!=FE_TONEAREST&&!r.singular_values_available&&r.singular_values.size()==0,
                        "unverified rounding-mode factors unavailable");continue;
            }
            require(r.complete()&&r.retained_order==1&&r.matrix_passes==5,"verified directed convenience dimensions and budget");
            const double scaled=r.scaled_singular_values(0);
            int exponent=0;const double fraction=std::frexp(scaled,&exponent);
            const long physical_exponent=static_cast<long>(exponent)+r.data_exponent;
            const bool overflow=physical_exponent>maximum_exponent||
                (physical_exponent==maximum_exponent&&fraction>maximum_fraction);
            if(k==0){
                require(overflow&&!r.singular_values_available&&r.singular_values.size()==0,
                        "out-of-range physical singular magnitude unavailable in directed rounding");
            }else{
                volatile double significand=scaled;volatile int power=r.data_exponent;
                const double converted=std::scalbn(significand,power);
                require(!overflow&&std::isfinite(converted)&&converted!=0.&&r.singular_values_available&&
                        r.singular_values.size()==1&&r.singular_values(0)==converted,
                        "finite physical singular conversion retained");
                if(k==4)require(std::fpclassify(converted)==FP_SUBNORMAL&&std::scalbn(converted,-r.data_exponent)!=scaled,
                        "finite rounded nonreversible subnormal convenience retained");
            }
        }
    }
}
void invalid(){
    const Matrix a=Matrix::Identity(2,2);
    auto check=[&](Matrix x,RandomizedSVDOptions o){
        bool caught=false;try{(void)randomized_svd(x,o);}catch(const std::invalid_argument&){caught=true;}require(caught,"invalid");
    };
    RandomizedSVDOptions o;o.order=0;check(a,o);o.order=3;check(a,o);
    o=RandomizedSVDOptions{};o.relative_rank_tolerance=-1.;check(a,o);
    o=RandomizedSVDOptions{};o.maximum_relative_frobenius_error=1.1;check(a,o);
    o=RandomizedSVDOptions{};Matrix x=a;x(0,0)=std::numeric_limits<double>::quiet_NaN();check(x,o);
    o.maximum_workspace_entries=10;bool caught=false;try{(void)randomized_svd(a,o);}
    catch(const std::length_error&){caught=true;}require(caught,"workspace");
}
void references(){
    std::mt19937_64 rng(20261230);
    auto random=[&](Eigen::Index m,Eigen::Index n){
        Matrix a(m,n);for(Eigen::Index j=0;j<n;++j)for(Eigen::Index i=0;i<m;++i)
            a(i,j)=std::ldexp(static_cast<double>(static_cast<int>(rng()%2049)-1024),-10);
        return a;
    };
    double worst_tail=0.,worst_spectrum=0.,worst_res=0.,worst_energy=0.,worst_ratio=0.;
    std::size_t wide=0,repeatable=0,power_improvement=0;
    for(int t=0;t<100;++t){
        const Eigen::Index m=t<50?18+t%13:5+t%6,n=t<50?5+t%6:18+t%13;
        const Matrix a=random(m,n);
        Eigen::JacobiSVD<Matrix> ref(a,Eigen::ComputeThinU|Eigen::ComputeThinV);
        const Eigen::Index k=1+t%(std::min(m,n)-1);
        RandomizedSVDOptions o;o.order=k;o.oversampling=static_cast<std::size_t>(std::min(m,n)-k);
        o.power_iterations=1;o.seed=static_cast<std::uint64_t>(t+17);
        const auto r=randomized_svd(a,o);
        require(r.complete()&&r.singular_values_available&&r.retained_order==k,"full-width independent SVD");
        wide+=r.transposed_working_matrix;
        const double direct=ref.singularValues().tail(ref.singularValues().size()-k).norm()/a.norm();
        worst_tail=std::max(worst_tail,std::abs(r.relative_frobenius_error-direct));
        worst_spectrum=std::max(worst_spectrum,(r.singular_values-ref.singularValues().head(k)).norm()/a.norm());
        worst_res=std::max(worst_res,std::abs(r.relative_frobenius_error-static_cast<double>(independent_error(a,r))));
        worst_energy=std::max(worst_energy,r.energy_consistency_error);
        verify(a,r,1e-11);
        const auto again=randomized_svd(a,o);
        require(again.complete()&&(again.left.array()==r.left.array()).all()&&(again.right.array()==r.right.array()).all()&&
                (again.scaled_singular_values.array()==r.scaled_singular_values.array()).all()&&
                again.relative_frobenius_error_upper==r.relative_frobenius_error_upper,"same-seed repeatability");
        ++repeatable;
        // A genuine reduced sketch on an independently known decaying
        // spectrum. Do not equate any sampled approximation to the
        // exact optimum, or require universal power improvement.
        Matrix diagonal=Matrix::Zero(30,18);
        for(Eigen::Index j=0;j<18;++j)diagonal(j,j)=std::pow(.7,static_cast<double>(j));
        if(t%2)diagonal.transposeInPlace();
        o.order=4;o.oversampling=3;o.power_iterations=0;
        auto initial=randomized_svd(diagonal,o);
        o.power_iterations=2;auto powered=randomized_svd(diagonal,o);
        require(initial.complete()&&powered.complete()&&powered.sketch_width==7,"reduced sample range");
        verify(diagonal,initial,1e-11);verify(diagonal,powered,1e-11);
        double tail2=0.,all2=0.;
        for(int j=0;j<18;++j){const double x=std::pow(.7,static_cast<double>(j));all2+=x*x;if(j>=4)tail2+=x*x;}
        const double optimal=std::sqrt(tail2/all2);
        require(powered.relative_frobenius_error+1e-12>=optimal,"independent optimal lower limit");
        worst_ratio=std::max(worst_ratio,powered.relative_frobenius_error/optimal);
        if(powered.relative_frobenius_error<initial.relative_frobenius_error)++power_improvement;
    }
    std::cout<<"100 independent full-width SVD + 200 independent spectrum approximations; wide "<<wide
             <<", repeatable "<<repeatable<<", power improvement "<<power_improvement
             <<", max tail "<<worst_tail<<", spectrum "<<worst_spectrum<<", residual "<<worst_res
             <<", energy "<<worst_energy<<", powered/optimal residual ratio "<<worst_ratio<<'\n';
    require(worst_tail<1e-11&&worst_spectrum<1e-11&&worst_res<1e-11&&worst_energy<1e-11&&
            worst_ratio<1.005&&wide==50&&repeatable==100&&power_improvement>=90,"independent references");
}
} // namespace
int main(){examples();ranges();physical_convenience_rounding_modes();invalid();references();std::cout<<"randomized SVD passed\n";}
