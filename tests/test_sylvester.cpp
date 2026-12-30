#include <control_library/sylvester.hpp>

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace control_library;
using Index=Eigen::Index;
namespace {
void require(bool condition,const char* message) {
    if(!condition)throw std::runtime_error(message);
}
template<class F> void refuses(F run) {
    bool rejected=false;try{run();}catch(const std::runtime_error&){rejected=true;}
    require(rejected,"Unresolved or nonunique Sylvester problem was accepted");
}
template<class F> void invalid(F run) {
    bool rejected=false;try{run();}catch(const std::invalid_argument&){rejected=true;}
    require(rejected,"Invalid Sylvester shape/data was accepted");
}
void known(const Matrix& a,const Matrix& b,const Matrix& x,double tolerance) {
    const Matrix q=a*x+x*b;
    const auto result=solve_sylvester(a,b,q);
    require(result.solution.rows()==x.rows()&&result.solution.cols()==x.cols(),"Rectangular Sylvester shape");
    require((result.solution-x).stableNorm()<=tolerance*x.stableNorm(),"Independent constructed solution");
    require(result.relative_residual<1e-12&&result.minimum_relative_modal_separation>0.,
            "Resolved residual/separation diagnostics");
}
void rectangular() {
    Matrix a(2,2),b(3,3),x(2,3);
    a<<-2.,1.,0.,-4.;
    b<<1.,2.,-3.,0.,3.,1.,0.,0.,6.;
    x<<1.,-2.,3.,-4.,5.,-6.;
    known(a,b,x,1e-15);
    known(a.transpose(),b,x,1e-15);
    known(a,b.transpose(),x,1e-15);
    known(a.transpose(),b.transpose(),x,1e-15);
    known(b,a,x.transpose(),1e-15);
    // Larger exact triangular operators use the cubic Schur-column route.
    Matrix t=Matrix::Zero(6,6),u=Matrix::Zero(5,5),z(6,5);
    for(Index i=0;i<6;++i)for(Index j=0;j<6;++j)if(i<=j)t(i,j)=i==j?-(i+2.):.125;
    for(Index i=0;i<5;++i)for(Index j=0;j<5;++j)if(i<=j)u(i,j)=i==j?i+.5:.25;
    for(Index i=0;i<6;++i)for(Index j=0;j<5;++j)z(i,j)=(i-2.)*(j+1.);
    known(t,u,z,1e-13);known(t.transpose(),u.transpose(),z,1e-13);
}
void complex_and_dense() {
    Matrix a(2,2),b(2,2),x(2,2);
    a<<0.,-1.,1.,0.;b<<2.,.3,-.4,-2.;x<<2.,-3.,5.,-7.;
    known(a,b,x,4e-14);
    Matrix u=Matrix::Identity(3,3),v(2,2);
    u(0,0)=.6;u(0,1)=-.8;u(1,0)=.8;u(1,1)=.6;
    v<<.8,-.6,.6,.8;
    Vector lambda(3),mu(2);lambda<<-4.,-1.,2.;mu<<.25,5.;
    const Matrix left=u*lambda.asDiagonal()*u.transpose(),right=v*mu.asDiagonal()*v.transpose();
    Matrix y(3,2);y<<1.,-2.,3.,4.,-5.,6.;
    known(left,right,y,4e-14);
    known(left,Matrix::Constant(1,1,.5),Vector::Ones(3),4e-14);
    const auto zero=solve_sylvester(left,right,Matrix::Zero(3,2));
    require(zero.solution.isZero(0.)&&zero.relative_residual==0.,"Unique zero forcing");
}
void wide_and_cancellation() {
    const double tiny=std::numeric_limits<double>::denorm_min();
    auto solve=[](double a,double b,double q){return solve_sylvester(Matrix::Constant(1,1,a),
                                Matrix::Constant(1,1,b),Matrix::Constant(1,1,q));};
    auto s=solve(tiny,tiny,tiny);require(s.solution(0,0)==.5&&s.relative_residual==0.,
                                         "Subnormal diagonal denominator");
    s=solve(0x1p1023,0x1p1023,0x1p1023);require(s.solution(0,0)==.5&&s.relative_residual==0.,
                                               "Overflowing diagonal sum solved in binary units");
    s=solve(1.,std::nextafter(-1.,0.),0x1p-53);require(s.solution(0,0)==1.&&s.relative_residual==0.,
                                                     "Exactly separated near cancelling poles");
    Matrix a=Matrix::Zero(2,2),b=Matrix::Zero(2,2),q(2,2);
    a.diagonal()<<0x1p-900,0x1p900;b.diagonal()<<0x1p-900,0x1p900;
    q<<0x1p-899,0x1p900,0x1p900,0x1p901;
    const auto wide=solve_sylvester(a,b,q);
    require(wide.solution==Matrix::Ones(2,2)&&wide.relative_residual<1e-15,
            "Independent diagonal extreme scales without common normalization");
    const double big=0x1p600;
    Matrix t(3,3),rhs(3,1),v=Matrix::Constant(1,1,1.);
    t<<1.,big,big,0.,1.,0.,0.,0.,1.;rhs<<2.,2.*big,-2.*big;
    const auto cancel=solve_sylvester(t,v,rhs);
    require(cancel.solution(0,0)==1.&&cancel.solution(1,0)==big&&cancel.solution(2,0)==-big&&
            cancel.relative_residual==0.,"Cancelling overflowing triangular products preserve small coefficient");
    Matrix two(2,2),rhs2(2,1);two<<big,big,0.,1.;rhs2<<-big,2.*big;
    const auto sum=solve_sylvester(two,v,rhs2);
    require(sum.solution(0,0)==-big&&sum.solution(1,0)==big&&sum.relative_residual==0.,
            "Overflowing effective forcing divided before materialization");
}
void failures() {
    const Matrix ones=Matrix::Ones(1,1),zero=Matrix::Zero(1,1);
    refuses([&]{(void)solve_sylvester(ones,-ones,zero);});
    refuses([&]{(void)solve_sylvester(ones,-ones,ones);});
    refuses([&]{(void)solve_sylvester(Matrix::Constant(1,1,std::numeric_limits<double>::denorm_min()),
        zero,Matrix::Constant(1,1,std::numeric_limits<double>::max()));});
    // Exact singular rank-one nonnormal A; a backward-stable Schur
    // splitting can move the zero pole by ~sqrt(eps). The coupled solver
    // must not claim unique solely from those computed nonzero sums.
    const double s=0x1p-23;
    Matrix a(2,2);a<<8.-s,8.-0x1p-49,-8.,-8.-s;
    refuses([&]{(void)solve_sylvester(a,zero,Matrix::Zero(2,1));});
    refuses([&]{(void)solve_sylvester(a,zero,Matrix::Ones(2,1));});
    Matrix ambiguous(2,2);ambiguous<<0.,-1.,1.,0.;
    refuses([&]{(void)solve_sylvester(ambiguous,ambiguous,Matrix::Zero(2,2));});
    invalid([&]{(void)solve_sylvester(Matrix(0,0),ones,Matrix(0,1));});
    invalid([&]{(void)solve_sylvester(Matrix::Ones(2,3),ones,Matrix::Ones(2,1));});
    invalid([&]{(void)solve_sylvester(ones,ones,Matrix::Ones(2,2));});
    invalid([&]{(void)solve_sylvester(Matrix::Constant(1,1,std::numeric_limits<double>::infinity()),ones,ones);});
}
}

int main() {
    try{rectangular();complex_and_dense();wide_and_cancellation();failures();}
    catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
