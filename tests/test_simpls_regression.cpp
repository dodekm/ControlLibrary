#include <control_library/simpls_regression.hpp>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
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
void check(bool yes,const char* what){if(!yes)throw std::runtime_error(what);}
void near(double got,double want,double tol,const char* what){
    if(!std::isfinite(got)||std::abs(got-want)>tol*(1.+std::abs(want))){
        std::cerr<<what<<" actual="<<got<<" expected="<<want<<'\n';throw std::runtime_error(what);}
}
void relative(double got,double want,double tol,const char* what){
    if(!std::isfinite(got)||std::abs(got-want)>tol*std::abs(want)){
        std::cerr<<what<<" actual="<<got<<" expected="<<want<<'\n';throw std::runtime_error(what);}
}
Matrix data_units_fit(const SIMPLSResult& r){
    return r.training_fitted_responses.unaryExpr([&](double v){return std::scalbn(v,r.responses.data_exponent);});
}
double subspace_error(const Matrix& a,const Matrix& b){return(a-b*(b.transpose()*a)).norm();}
void analytic(){
    Matrix X=Matrix::Identity(3,3),Y(3,1);Y<<3.,-2.,1.;
    SIMPLSOptions o;o.center=false;o.maximum_components=3;
    auto r=fit_simpls_regression(X,Y,o);
    check(r.complete()&&r.components==1&&r.stop==SIMPLSStop::cross_tolerance&&r.cross_factorizations==0,"single-response orthogonal full fit in one component");
    check(r.physical_coefficients_available&&(r.physical_coefficients-Y).norm()<1e-14,"orthogonal one-component regression");
    check(r.relative_response_error<1e-14&&r.explained_response_energy>1.-1e-14,"orthogonal response fit");
    Vector sample=Vector::Ones(3);near(predict_simpls(r,sample)(0),2.,1e-14,"physical single-response prediction");
    X=Matrix::Zero(2,2);X.diagonal()<<3.,1.;Y.resize(2,1);Y<<2.,2.;o.maximum_components=1;
    auto first=fit_simpls_regression(X,Y,o);
    check(first.complete()&&first.components==1&&first.relative_response_error>.1,"one supervised component not all OLS");
    o.maximum_components=2;r=fit_simpls_regression(X,Y,o);
    check(r.complete()&&r.components==2&&r.relative_response_error<1e-14,"two components recover full diagonal least squares");
    near(r.physical_coefficients(0,0),2./3.,1e-14,"diagonal coefficient0");
    near(r.physical_coefficients(1,0),2.,1e-14,"diagonal coefficient1");
    check(r.path_relative_response_errors(1)<r.path_relative_response_errors(0),"path residual decreases");

    X=Matrix::Zero(2,2);X.diagonal()<<2.,1.;Y=Matrix::Zero(2,2);Y.diagonal()<<3.,1.;
    o={};o.center=false;o.maximum_components=1;r=fit_simpls_regression(X,Y,o);
    check(r.complete()&&r.components==1&&r.cross_factorizations==1,"multiresponse analytic first component");
    near(r.physical_coefficients(0,0),1.5,1e-14,"dominant covariance first response");
    near(r.physical_coefficients(1,1),0.,1e-14,"discard second response direction");
    o.maximum_components=2;r=fit_simpls_regression(X,Y,o);
    check(r.complete()&&r.components==2&&r.cross_factorizations==2&&r.relative_response_error<1e-14,"multiresponse two components");
    near(r.physical_coefficients(1,1),1.,1e-14,"second response coefficient");
    X=Y=Matrix::Identity(2,2);o.maximum_components=1;r=fit_simpls_regression(X,Y,o);
    check(!r.complete()&&r.stop==SIMPLSStop::tied_direction&&r.components==0,"tied dominant SIMPLS direction unresolved");

    X.resize(5,1);Y.resize(5,2);
    for(Index i=0;i<5;++i){X(i,0)=static_cast<double>(i)-2.;Y(i,0)=2.*X(i,0)+3.;Y(i,1)=-X(i,0)+5.;}
    o={};r=fit_simpls_regression(X,Y,o);
    check(r.complete()&&r.components==1&&r.predictors.center(0)==0.&&r.responses.center(0)==3.&&r.responses.center(1)==5.,"multiresponse affine centers");
    sample=Vector::Constant(1,7.);const auto prediction=predict_simpls(r,sample);
    near(prediction(0),17.,1e-14,"affine response0");near(prediction(1),-2.,1e-14,"affine response1");
    for(Index i=0;i<5;++i)check((predict_simpls(r,X.row(i).transpose())-Y.row(i).transpose()).norm()<1e-14,"exact affine training prediction");

    X.resize(5,2);for(Index i=0;i<5;++i){X(i,0)=X(i,1)=static_cast<double>(i)-2.;}
    Y.resize(5,1);for(Index i=0;i<5;++i)Y(i,0)=3.*X(i,0);
    o.maximum_components=2;r=fit_simpls_regression(X,Y,o);
    check(r.complete()&&r.components==1&&(r.stop==SIMPLSStop::cross_tolerance||r.stop==SIMPLSStop::rank_exhausted),"rank-def duplicate latent predictor");
    near(r.physical_coefficients(0,0),1.5,1e-14,"duplicate symmetric coefficient0");
    near(r.physical_coefficients(1,0),1.5,1e-14,"duplicate symmetric coefficient1");
    Y.setConstant(7.);r=fit_simpls_regression(X,Y,o);
    check(r.complete()&&r.components==0&&r.relative_response_error==0.&&r.explained_response_energy==0.,"zero centered response energy");
    near(predict_simpls(r,Vector::Ones(2))(0),7.,1e-14,"constant response center");
    X.setConstant(3.);Y=Vector::LinSpaced(5,-2.,2.);r=fit_simpls_regression(X,Y,o);
    check(r.complete()&&r.components==0&&r.relative_response_error==1.,"zero predictor rank affine only");
    X.resize(1,2);X<<3.,5.;Y.resize(1,1);Y<<8.;r=fit_simpls_regression(X,Y,o);
    check(r.complete()&&r.components==0&&r.stop==SIMPLSStop::rank_exhausted,"one sample centered no latent score");
    near(predict_simpls(r,Vector::Ones(2))(0),8.,1e-14,"one sample affine center");
}
void extreme_budget(){
    Matrix X(2,1),Y(2,1);X<<0x1p-900,-0x1p-900;Y<<0x1p900,-0x1p900;
    SIMPLSOptions o;o.center=false;o.predictor_scales=Vector::Constant(1,0x1p-900);o.response_scales=Vector::Constant(1,0x1p900);
    auto r=fit_simpls_regression(X,Y,o);
    check(r.complete()&&r.components==1&&!r.physical_coefficients_available,"physical coefficient outside absolute range");
    relative(predict_simpls(r,X.row(0).transpose())(0),Y(0,0),1e-14,"normalized map predicts finite physical response");

    // Opposing huge cross products leave a weak scalar covariance.
    // The true least-squares coefficient is 1/(2 H^2+1).
    const double H=0x1p400;X.resize(3,1);Y.resize(3,1);X<<H,1.,H;Y<<H,1.,-H;
    o={};o.center=false;r=fit_simpls_regression(X,Y,o);
    check(r.complete()&&r.components==1&&r.exact_cross_entries==1&&r.cross_exponent< -790,"signed weak cross covariance retained");
    relative(r.physical_coefficients(0,0),0x1p-801,2e-14,"hidden scalar coefficient");
    relative(predict_simpls(r,X.row(0).transpose())(0),0x1p-401,2e-14,"hidden prediction");
    X<<0x1p800,1.,0x1p800;Y<<0x1p800,1.,-0x1p800;
    r=fit_simpls_regression(X,Y,o);
    check(!r.complete()&&r.components==0&&r.lost_cross_entries==0&&r.cross_exponent< -1500,"nonrepresentable loading not falsely zero covariance");

    X<<0x1p800,0x1p800,0x1p800+0x1p748;Y<<0.,0.,1.;
    o={};o.predictor_scales=Vector::Constant(1,0x1p748);
    r=fit_simpls_regression(X,Y,o);
    check(r.complete()&&r.predictors.exact_center_columns==1&&r.predictors.center(0)==0x1p800,"huge affine predictor keeps mean tail");
    for(Index i=0;i<3;++i)near(predict_simpls(r,X.row(i).transpose())(0),Y(i,0),1e-14,"large offset physical training prediction");

    // Exact cancelling represented physical coefficients reveal the
    // small third predictor and its affine offset.
    X.resize(2,3);Y.resize(2,1);X<<2.,1.,2.,0.,-1.,0.;Y<<3.,1.;
    o={};r=fit_simpls_regression(X,Y,o);
    check(r.complete()&&r.physical_coefficients_available&&r.components==1,"affine cancellation regression fixture");
    Vector b(3);b<<std::scalbn(r.physical_coefficients(2,0),800),1.,-std::scalbn(r.physical_coefficients(0,0),800);
    const double expected=2.+r.physical_coefficients(1,0)-r.physical_coefficients(0,0)-r.physical_coefficients(2,0);
    near(predict_simpls(r,b)(0),expected,1e-14,"held-out original affine cancellation");

    X=Matrix::Zero(2,2);X(0,0)=0x1p900;X(1,1)=0x1p-900;Y=Matrix::Ones(2,1);
    o={};o.center=false;o.predictor_scales.resize(2);o.predictor_scales<<0x1p-900,0x1p900;
    r=fit_simpls_regression(X,Y,o);check(!r.complete()&&r.predictors.lost_scaled_entries==1,"lost common scaled feature rejected");
    X=Matrix::Zero(2,2);X.diagonal()<<2.,1.;Y=Matrix::Identity(2,2);
    o={};o.center=false;o.maximum_cross_factorizations=0;
    r=fit_simpls_regression(X,Y,o);
    check(!r.complete()&&r.stop==SIMPLSStop::work_limit&&r.components==0&&r.cross_factorizations==0,"actual multivariate cross factorization cap");
    Y.resize(2,1);Y<<1.,2.;r=fit_simpls_regression(X,Y,o);
    check(r.complete()&&r.components==1&&r.cross_factorizations==0,"single response no SVD budget");
    o.maximum_components=0;r=fit_simpls_regression(X,Y,o);
    check(r.complete()&&r.components==0&&r.stop==SIMPLSStop::component_limit&&r.component_trials==0,"zero requested components");

    o={};o.maximum_workspace_entries=0;bool thrown=false;try{(void)fit_simpls_regression(X,Y,o);}catch(const std::length_error&){thrown=true;}check(thrown,"workspace cap before matrices");
    o={};o.predictor_scales=Vector::Zero(2);thrown=false;try{(void)fit_simpls_regression(X,Y,o);}catch(const std::invalid_argument&){thrown=true;}check(thrown,"positive predictor scales");
    thrown=false;try{(void)fit_simpls_regression(X,Y.topRows(1));}catch(const std::invalid_argument&){thrown=true;}check(thrown,"paired rows required");
}
Matrix centered_scaled(const Matrix& X,const Vector& d,bool center){
    Matrix z(X.rows(),X.cols());
    for(Index j=0;j<X.cols();++j){
        long double mu=0.;if(center){for(Index i=0;i<X.rows();++i)mu+=static_cast<long double>(X(i,j));mu/=static_cast<long double>(X.rows());}
        const double scale=d.size()?d(j):1.;
        for(Index i=0;i<X.rows();++i)z(i,j)=static_cast<double>((static_cast<long double>(X(i,j))-mu)/scale);
    }
    return z;
}
struct Reference {Matrix coefficients,scores,fitted;Vector errors;};
// Independent textbook SIMPLS recurrence with ordinary full cross SVD
// and *recursive* deflation rather than the candidate recomputing from
// initial cross and reorthogonalized mapped scores.
Reference conventional(const Matrix& X,const Matrix& Y,Index k){
    const Index p=X.cols(),q=Y.cols();Matrix S=X.transpose()*Y;
    Matrix R(p,k),P(p,k),Q(q,k),T(X.rows(),k),V(p,k);Vector errors(k);
    for(Index a=0;a<k;++a){
        Eigen::JacobiSVD<Matrix> svd(S,Eigen::ComputeThinU);
        Vector r=svd.matrixU().col(0),t=X*r;const double norm=t.norm();check(norm>1e-14,"independent SIMPLS score");
        r/=norm;t/=norm;Vector pl=X.transpose()*t,ql=Y.transpose()*t,v=pl;
        if(a){const Vector c=V.leftCols(a).transpose()*v;v.noalias()-=V.leftCols(a)*c;}
        v.normalize();R.col(a)=r;P.col(a)=pl;Q.col(a)=ql;T.col(a)=t;V.col(a)=v;
        const Eigen::RowVectorXd proj=v.transpose()*S;S.noalias()-=v*proj;
        errors(a)=(Y-T.leftCols(a+1)*Q.leftCols(a+1).transpose()).norm()/Y.norm();
    }
    return {R*Q.transpose(),T,T*Q.transpose(),errors};
}
Reference nipals(const Matrix& X,const Vector& y,Index k){
    // Independent single-response PLS via explicit data deflation,
    // with triangular latent coefficient reconstruction W(P^T W)^-1 q.
    const Index p=X.cols();Matrix E=X,W(p,k),P(p,k),T(X.rows(),k);Vector f=y,ql(k),errors(k);
    for(Index a=0;a<k;++a){
        Vector w=E.transpose()*f;w.normalize();Vector t=E*w;
        const double energy=t.squaredNorm();check(energy>1e-14,"independent NIPALS score");
        Vector pl=E.transpose()*t/energy;const double q=f.dot(t)/energy;
        W.col(a)=w;P.col(a)=pl;T.col(a)=t/t.norm();ql(a)=q;
        E.noalias()-=t*pl.transpose();f.noalias()-=q*t;
        errors(a)=f.norm()/y.norm();
    }
    const Vector coef=W*(P.transpose()*W).colPivHouseholderQr().solve(ql);
    return {coef,T,X*coef,errors};
}
void exact_center_compression(){
    const int prior=std::fegetround();
    struct Restore{int mode;~Restore(){std::fesetround(mode);}} restore{prior};
    constexpr Index n=64;
    const double tiny=std::numeric_limits<double>::denorm_min(),top=std::numeric_limits<double>::max();
    SIMPLSOptions o;o.maximum_components=0;
    for(int mode:{FE_TONEAREST,FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}){
        check(std::fesetround(mode)==0,"Supported floating-point rounding mode");
        Matrix X(n,1),Y(n,1);
        for(Index i=0;i<n;++i){
            X(i,0)=i%2==0?1.:-1.;
            Y(i,0)=i%2==0?0x1p20:std::nextafter(0x1p20,2.*0x1p20);
        }
        auto r=fit_simpls_regression(X,Y,o);
        check(r.complete()&&r.predictors.exact_center_columns==1&&r.responses.exact_center_columns==1&&
              r.predictors.center(0)==0.&&r.predictors.scaled_center_offset(0)==0.&&
              r.responses.center(0)==0x1p20&&
              std::scalbn(r.responses.scaled_center_offset(0),r.responses.data_exponent)==0x1p-33,
              "Exact cancellation and physical midpoint remainder");
        // Preserve the third component's signed residual, whether it
        // occurs early or late. The 2^-120 term is not cancelled.
        for(Index off:{Index(0),n-6}){
            X.col(0).setZero();Y.col(0).setZero();
            for(Index i=0;i<n;i+=2){X(i,0)=1.;X(i+1,0)=-1.;}
            X.col(0).segment(off,6)<<1.,0x1p-60,0x1p-120,-1.,-0x1p-60,0.;
            Y=X;
            r=fit_simpls_regression(X,Y,o);
            check(r.complete()&&r.predictors.exact_center_columns==1&&r.responses.exact_center_columns==1&&
                  r.predictors.center(0)==0x1p-126&&r.responses.center(0)==0x1p-126&&
                  r.predictors.scaled_center_offset(0)==0.&&r.responses.scaled_center_offset(0)==0.,
                  "Whole-column exact replay retains the third-component tail");
        }
        for(Index off:{Index(0),n-4}){
            for(Index i=0;i<n;i+=2){X(i,0)=top;X(i+1,0)=-top;}
            X.col(0).segment(off,4)<<top,top,-top,-top;
            Y=X;r=fit_simpls_regression(X,Y,o);
            check(r.complete()&&r.predictors.exact_center_columns==1&&r.responses.exact_center_columns==1&&
                  r.predictors.center(0)==0.&&r.responses.center(0)==0.&&
                  r.predictors.scaled_center_offset(0)==0.&&r.responses.scaled_center_offset(0)==0.,
                  "Whole-column overflow replay retains finite exact mean");
        }
        // Subnormal physical mean is halfway between represented 2*t and
        // 3*t. Check the normalized remainder without first underflowing
        // that physical half-subnormal to zero.
        for(Index i=0;i<n;++i)X(i,0)=i%2==0?2.*tiny:3.*tiny;
        Y=X;r=fit_simpls_regression(X,Y,o);
        check(r.complete()&&r.predictors.exact_center_columns==1&&r.responses.exact_center_columns==1&&
              r.predictors.center(0)==2.*tiny&&r.responses.center(0)==2.*tiny&&
              r.predictors.scaled_center_offset(0)==.5*std::scalbn(tiny,-r.predictors.data_exponent)&&
              r.responses.scaled_center_offset(0)==.5*std::scalbn(tiny,-r.responses.data_exponent),
              "Subnormal midpoint retains normalized half-subnormal remainder");
    }
}
void random_references(){
    std::mt19937_64 gen(0x56a28);std::normal_distribution<double> normal(0.,1.);
    std::size_t multi=0,single=0,steps=0;double max_coef=0.,max_fit=0.,max_space=0.,max_path=0.,max_map=0.;
    for(int t=0;t<160;++t){
        const bool scalar=t%2;const Index m=25+t%13,p=6+t%5,q=scalar?1:2+t%4,k=1+t%4;
        Matrix X(m,p),Y(m,q),B(p,q);SIMPLSOptions o;o.center=t%3!=0;o.maximum_components=k;
        o.predictor_scales.resize(p);o.response_scales.resize(q);
        for(Index j=0;j<p;++j){o.predictor_scales(j)=std::exp(.4*normal(gen));for(Index i=0;i<m;++i)X(i,j)=o.predictor_scales(j)*(normal(gen)+.3);}
        for(Index j=1;j<p;++j)X.col(j)+=.22*X.col(j-1);
        for(Index j=0;j<q;++j){o.response_scales(j)=std::exp(.4*normal(gen));for(Index i=0;i<p;++i)B(i,j)=normal(gen);}
        Y.noalias()=X*B;
        for(Index j=0;j<q;++j)for(Index i=0;i<m;++i)Y(i,j)+=.5*normal(gen)+1.;
        const Matrix x=centered_scaled(X,o.predictor_scales,o.center),y=centered_scaled(Y,o.response_scales,o.center);
        const auto ref=scalar?nipals(x,y.col(0),k):conventional(x,y,k);
        const auto r=fit_simpls_regression(X,Y,o);
        if(!r.complete()||r.components!=k)std::cerr<<"case "<<t<<" "<<r.message<<" components="<<r.components<<'\n';
        check(r.complete()&&r.components==k&&r.physical_coefficients_available,"independent SIMPLS/NIPALS fit");
        if(scalar){++single;check(r.cross_factorizations==0,"single response direct cross vector");}else{++multi;check(r.cross_factorizations==static_cast<std::size_t>(k),"multiresponse cross SVD work");}
        Matrix coef=r.normalized_coefficients.unaryExpr([&](double v){return std::scalbn(v,r.responses.data_exponent-r.predictors.data_exponent);});
        max_coef=std::max(max_coef,(coef-ref.coefficients).norm()/(1.+ref.coefficients.norm()));
        const auto fitted=data_units_fit(r);
        max_fit=std::max(max_fit,(fitted-ref.fitted).norm()/(1.+ref.fitted.norm()));
        max_space=std::max(max_space,subspace_error(r.training_scores,ref.scores));
        max_path=std::max(max_path,(r.path_relative_response_errors-ref.errors).cwiseAbs().maxCoeff());
        const Index i=t%m;const Vector physical=predict_simpls(r,X.row(i).transpose());
        const Vector row=(fitted.row(i).transpose().array()*o.response_scales.array()).matrix()+r.responses.center; // high mean plus explicit tail handled below
        Vector expected=row;
        for(Index j=0;j<q;++j)expected(j)+=std::scalbn(r.responses.scaled_center_offset(j),r.responses.data_exponent)*o.response_scales(j);
        max_map=std::max(max_map,(physical-expected).norm()/(1.+expected.norm()));
        check(r.score_orthogonality_error<=o.verification_tolerance&&r.coefficient_map_error<=o.verification_tolerance,"verified score and coefficient map");
        steps+=static_cast<std::size_t>(k);
    }
    check(max_coef<1e-10&&max_fit<1e-10&&max_space<1e-9&&max_path<1e-10&&max_map<1e-10,"independent SIMPLS/NIPALS references");
    std::cout<<"multiresponse_refs="<<multi<<" nipals_single_refs="<<single<<" components="<<steps
        <<" max_relative_coeff_error="<<max_coef<<" max_relative_fit_error="<<max_fit<<" max_score_subspace="<<max_space
        <<" max_path_error="<<max_path<<" max_physical_map_error="<<max_map<<'\n';
}
}
int main(){try{analytic();extreme_budget();exact_center_compression();random_references();std::cout<<"SIMPLS regression tests passed\n";return 0;}
catch(const std::exception& e){std::cerr<<"test failed: "<<e.what()<<'\n';return 1;}}
