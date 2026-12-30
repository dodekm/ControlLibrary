#include <control_library/simpls_regression.hpp>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace control_library;
namespace {
using Index=Eigen::Index;
using Clock=std::chrono::steady_clock;
struct Reference {Matrix coefficients,scores,fitted;Vector errors;};
Matrix normalized(const Matrix& x,const Vector& d){
    Matrix z=x.rowwise()-x.colwise().mean();
    z.array().rowwise()/=d.transpose().array();return z;
}
Reference conventional(const Matrix& X,const Matrix& Y,Index k){
    const Index p=X.cols(),q=Y.cols();Matrix S=X.transpose()*Y;
    Matrix R(p,k),Q(q,k),T(X.rows(),k),V(p,k);Vector errors(k);
    for(Index a=0;a<k;++a){
        Eigen::JacobiSVD<Matrix> svd(S,Eigen::ComputeThinU);
        Vector r=svd.matrixU().col(0),t=X*r;const double norm=t.norm();if(norm==0.)throw std::runtime_error("independent score zero");
        r/=norm;t/=norm;Vector pl=X.transpose()*t,ql=Y.transpose()*t,v=pl;
        if(a){const Vector c=V.leftCols(a).transpose()*v;v.noalias()-=V.leftCols(a)*c;}
        v.normalize();R.col(a)=r;Q.col(a)=ql;T.col(a)=t;V.col(a)=v;
        const Eigen::RowVectorXd proj=v.transpose()*S;S.noalias()-=v*proj;
        errors(a)=(Y-T.leftCols(a+1)*Q.leftCols(a+1).transpose()).norm()/Y.norm();
    }
    const Matrix coef=R*Q.transpose();
    return {coef,T,X*coef,errors};
}
Reference nipals(const Matrix& X,const Vector& y,Index k){
    const Index p=X.cols();Matrix E=X,W(p,k),P(p,k),T(X.rows(),k);Vector f=y,ql(k),errors(k);
    for(Index a=0;a<k;++a){
        Vector w=E.transpose()*f;w.normalize();Vector t=E*w;
        const double energy=t.squaredNorm();if(energy==0.)throw std::runtime_error("NIPALS score zero");
        Vector pl=E.transpose()*t/energy;const double q=f.dot(t)/energy;
        W.col(a)=w;P.col(a)=pl;T.col(a)=t/t.norm();ql(a)=q;
        E.noalias()-=t*pl.transpose();f.noalias()-=q*t;
        errors(a)=f.norm()/y.norm();
    }
    const Vector coef=W*(P.transpose()*W).colPivHouseholderQr().solve(ql);
    return {coef,T,X*coef,errors};
}
template<class F> auto timed(F f){const auto start=Clock::now();auto r=f();
    return std::pair{std::move(r),std::chrono::duration<double,std::milli>(Clock::now()-start).count()};}
double median(std::vector<double> x){std::sort(x.begin(),x.end());return x[x.size()/2];}
void check(bool yes,const char* what){if(!yes)throw std::runtime_error(what);}
double subspace_error(const Matrix& a,const Matrix& b){return(a-b*(b.transpose()*a)).norm();}
void benchmark(bool scalar){
    constexpr Index m=4096,p=64,k=12;const Index q=scalar?1:6;
    Matrix X(m,p),Y(m,q),B(p,q);SIMPLSOptions o;o.maximum_components=k;
    o.predictor_scales.resize(p);o.response_scales.resize(q);std::mt19937_64 gen(scalar?0x49a8:0x50c5);std::normal_distribution<double> normal(0.,1.);
    for(Index j=0;j<p;++j){
        o.predictor_scales(j)=std::exp(.25*normal(gen));
        for(Index i=0;i<m;++i)X(i,j)=o.predictor_scales(j)*(normal(gen)+.3);
    }
    // Mild collinearity and variable predictor scales, with noisy
    // supervised responses. Not a perfectly orthogonal toy.
    for(Index j=1;j<p;++j)X.col(j)+=.65*X.col(j-1);
    for(Index j=0;j<q;++j){
        o.response_scales(j)=std::exp(.25*normal(gen));
        for(Index i=0;i<p;++i)B(i,j)=normal(gen)/std::sqrt(static_cast<double>(p));
    }
    Y.noalias()=X*B;
    for(Index j=0;j<q;++j)for(Index i=0;i<m;++i)Y(i,j)+=.5*normal(gen)+1.;
    auto independent=[&](){
        const Matrix x=normalized(X,o.predictor_scales),y=normalized(Y,o.response_scales);
        return scalar?nipals(x,y.col(0),k):conventional(x,y,k);
    };
    const auto warm=fit_simpls_regression(X,Y,o);const auto ref=independent();
    if(!warm.complete()||warm.components!=k)std::cerr<<"warm "<<warm.message<<" components="<<warm.components<<'\n';
    check(warm.complete()&&warm.components==k,"matched warm supervised path");
    std::vector<double> lm,rm,paired;double max_coef=0.,max_fit=0.,max_space=0.,max_path=0.,max_orth=0.,max_map=0.,checksum=0.;
    std::size_t exact_cross=0,screened=0,factors=0;
    for(int run=0;run<7;++run){
        SIMPLSResult r;Reference independent_ref;double la,ra;
        if(run%2==0){
            auto a=timed([&]{return fit_simpls_regression(X,Y,o);});r=std::move(a.first);la=a.second;
            auto b=timed(independent);independent_ref=std::move(b.first);ra=b.second;
        }else{
            auto b=timed(independent);independent_ref=std::move(b.first);ra=b.second;
            auto a=timed([&]{return fit_simpls_regression(X,Y,o);});r=std::move(a.first);la=a.second;
        }
        check(r.complete()&&r.components==k,"matched verified component count");
        lm.push_back(la);rm.push_back(ra);paired.push_back(ra/la);
        const Matrix coef=r.normalized_coefficients.unaryExpr([&](double v){return std::scalbn(v,r.responses.data_exponent-r.predictors.data_exponent);});
        const Matrix fitted=r.training_fitted_responses.unaryExpr([&](double v){return std::scalbn(v,r.responses.data_exponent);});
        max_coef=std::max(max_coef,(coef-independent_ref.coefficients).norm()/(1.+independent_ref.coefficients.norm()));
        max_fit=std::max(max_fit,(fitted-independent_ref.fitted).norm()/(1.+independent_ref.fitted.norm()));
        max_space=std::max(max_space,subspace_error(r.training_scores,independent_ref.scores));
        max_path=std::max(max_path,(r.path_relative_response_errors-independent_ref.errors).cwiseAbs().maxCoeff());
        max_orth=std::max(max_orth,r.score_orthogonality_error);max_map=std::max(max_map,r.coefficient_map_error);
        checksum+=coef.norm()+r.relative_response_error+independent_ref.fitted.norm();
        exact_cross=r.exact_cross_entries;screened=r.screened_cross_entries;factors=r.cross_factorizations;
        std::cout<<(scalar?"single":"multi")<<" pair="<<run<<" library_ms="<<la<<" independent_ms="<<ra<<'\n';
    }
    check(max_coef<1e-10&&max_fit<1e-10&&max_space<1e-9&&max_path<1e-10&&max_orth<1e-8&&max_map<1e-8,"matched supervised numerical accuracy");
    std::cout<<std::setprecision(12)<<"shape="<<(scalar?"single":"multi")<<" rows="<<m<<" predictors="<<p<<" responses="<<q
        <<" retained="<<k<<" screened_cross="<<screened<<" exact_cross="<<exact_cross<<" actual_cross_svds="<<factors
        <<" max_relative_coeff_error="<<max_coef<<" max_relative_fit_error="<<max_fit<<" max_score_subspace="<<max_space
        <<" max_path_error="<<max_path<<" max_orthogonality="<<max_orth<<" max_map_error="<<max_map
        <<" median_library_ms="<<median(lm)<<" median_independent_ms="<<median(rm)<<" independent_over_library="<<median(rm)/median(lm)
        <<" paired_min="<<*std::min_element(paired.begin(),paired.end())<<" paired_max="<<*std::max_element(paired.begin(),paired.end())
        <<" checksum="<<checksum<<'\n';
}
}
int main(){try{benchmark(true);benchmark(false);return 0;}
catch(const std::exception& e){std::cerr<<"SIMPLS benchmark failed: "<<e.what()<<'\n';return 1;}}
