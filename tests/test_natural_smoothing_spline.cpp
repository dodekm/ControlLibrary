#include <control_library/natural_smoothing_spline.hpp>
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
using namespace control_library;
namespace {
using Index=Eigen::Index;
Vector vec(std::initializer_list<double> values){Vector r(static_cast<Index>(values.size()));Index i=0;for(double a:values)r(i++)=a;return r;}
void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
bool near(double a,double b,double relative=5e-11,double absolute=2e-13){return std::isfinite(a)&&std::isfinite(b)&&std::abs(a-b)<=relative*std::abs(b)+absolute;}
void vector_near(const Vector& a,const Vector& b,const char* why){require(a.size()==b.size(),why);for(Index i=0;i<a.size();++i)require(near(a(i),b(i)),why);}
template<class E,class F> void expect(F fn){try{fn();}catch(const E&){return;}throw std::runtime_error("Expected natural spline exception");}
void complete(const NaturalSmoothingSplineResult& z,Index n){
    require(z.complete()&&z.knots.size()==n&&z.fitted_values.size()==n&&z.second_derivatives.size()==n&&z.second_derivative_fractions.size()==n&&
        z.second_derivative_exponents.size()==n&&z.fitted_values.allFinite()&&z.second_derivative_fractions(0)==0.&&z.second_derivative_fractions(n-1)==0.&&
        z.relative_consistency_residual<=1e-10&&z.relative_stationarity_residual<=1e-10&&z.factorization_attempts<=1&&z.refinement_attempts<=3,
        "Complete actual knot/curvature and original physical residual checks");
    for(Index i=0;i<n;++i)require(z.evaluate(z.knots(i))==z.fitted_values(i),"Exact stored knot query");
}
void analytic(){
    const Vector x=vec({0.,1.,2.}),y=vec({0.,1.,0.});
    auto z=fit_natural_smoothing_spline(x,y,0.);complete(z,3);
    require((z.fitted_values-y).isZero(0.)&&near(z.second_derivatives(1),-3.)&&z.weighted_residual_squared.value==0.&&
        near(z.integrated_curvature_squared.value,6.)&&z.objective.value==0.,"Lambda0 natural minimum-curvature interpolation");
    z=fit_natural_smoothing_spline(x,y,1./9.);complete(z,3); // binary64 lambda from independent Fraction.from_float oracle
    vector_near(z.fitted_values,vec({1./6.,2./3.,1./6.}),"Lambda1/9 known rounded-reference fit");
    vector_near(z.second_derivatives,vec({0.,-1.5,0.}),"Lambda1/9 natural curvature");
    require(near(z.weighted_residual_squared.value,1./6.)&&near(z.integrated_curvature_squared.value,1.5)&&near(z.objective.value,1./3.),"Lambda1/9 known objective");
    z=fit_natural_smoothing_spline(x,y,1.);complete(z,3);
    require(near(z.evaluate(.5),59./160.)&&near(z.derivative(.5),9./80.)&&near(z.second_derivative(.5),-.15),"Independent polynomial midpoint value/slope/curvature");
    require(near(z.evaluate(1.5),59./160.)&&near(z.derivative(1.5),-9./80.)&&near(z.second_derivative(1.5),-.15),"Reflected midpoint value/slope/curvature");
    require(z.second_derivative(0.)==0.&&z.second_derivative(2.)==0.,"Natural endpoint curvatures zero");
    const Vector q=vec({0.,1.,3.,4.}),v=vec({0.,2.,-1.,3.});NaturalSmoothingSplineOptions o;o.weights=vec({1.,2.,4.,1.});
    z=fit_natural_smoothing_spline(q,v,.5,o);complete(z,4);
    vector_near(z.fitted_values,vec({1941./2222.,1073./1111.,-358./1111.,3297./2222.}),"Unequal knot/weight exact fit");
    vector_near(z.second_derivatives,vec({0.,-1941./1111.,3369./1111.,0.}),"Unequal knot/weight exact curvature");
    require(near(z.objective.value,25323./2222.),"Unequal knot/weight direct polynomial objective");
    for(int s:{-200,200}){Vector xx=q;xx*=std::scalbn(1.,s);
        const auto a=fit_natural_smoothing_spline(xx,v,std::scalbn(.5,3*s),o);complete(a,4);
        vector_near(a.fitted_values,z.fitted_values,"Coordinate power-of-two recode fit");
        Vector cc=a.second_derivatives;cc*=std::scalbn(1.,2*s);vector_near(cc,z.second_derivatives,"Coordinate derivative units");
        require(near(a.objective.value,z.objective.value),"Coordinate recode objective");}
    for(int s:{-300,300}){NaturalSmoothingSplineOptions w=o;w.weights*=std::scalbn(1.,s);
        const auto a=fit_natural_smoothing_spline(q,v,std::scalbn(.5,s),w);complete(a,4);
        vector_near(a.fitted_values,z.fitted_values,"Common weight/penalty recode");
        require(near(std::scalbn(a.objective.value,-s),z.objective.value),"Common weight objective scale");}
    const auto a=fit_natural_smoothing_spline(vec({0.,2.,3.,8.}),vec({5.,11.,14.,29.}),23./7.,o);complete(a,4);
    require(a.factorization_attempts==0&&a.second_derivatives.isZero(0.)&&a.objective.value==0.&&a.evaluate(4.)==17.&&a.derivative(4.)==3.,"Exact affine nullspace, no factorization");
    std::cout<<"Natural lambda0, analytical fit/objective, midpoint derivatives, units and affine controls PASS\n";
}
void delivered(std::initializer_list<double> xx,std::initializer_list<double> yy,std::initializer_list<double> ww,double lam,
               std::initializer_list<double> expected,std::initializer_list<double> second,double sse,double rough,double objective){
    NaturalSmoothingSplineOptions o;o.weights=vec(ww);const Vector x=vec(xx),y=vec(yy);
    const auto z=fit_natural_smoothing_spline(x,y,lam,o);complete(z,x.size());
    vector_near(z.fitted_values,vec(expected),"Independent actual delivered binary64 primal fit");
    vector_near(z.second_derivatives,vec(second),"Independent actual delivered binary64 curvature");
    require(near(z.weighted_residual_squared.value,sse)&&near(z.integrated_curvature_squared.value,rough)&&near(z.objective.value,objective),"Integrated polynomial objective from exact delivered input");
}
void delivered_fixtures(){
    // Generated by smoothing_spline_exact_reference.py --emit-cpp. Each
    // expected result recomputed from Fraction.from_float of exact inputs.
    delivered({-0x1.0000000000000p+1,-0x1.0000000000000p+0,-0x1.0000000000000p-1},{0x1.0000000000000p+0,0x1.0000000000000p+1,0x1.4000000000000p+1},{0x1.0000000000000p-1,0x1.0000000000000p+1,0x1.8000000000000p+0},0x0.0p+0,{0x1.0000000000000p+0,0x1.0000000000000p+1,0x1.4000000000000p+1},{0x0.0p+0,0x0.0p+0,0x0.0p+0},0x0.0p+0,0x0.0p+0,0x0.0p+0);
    delivered({-0x1.0000000000000p+1,-0x1.0000000000000p+0,0x1.0000000000000p+1,0x1.8000000000000p+2},{0x1.2aaaaaaaaaaabp+1,0x1.0000000000000p+1,-0x1.c000000000000p+1,0x1.8000000000000p+1},{0x1.4000000000000p+2,0x1.0000000000000p+2,0x1.0000000000000p+1,0x1.0000000000000p-1},0x1.5555555555555p-2,{0x1.36beb55f1e776p+1,0x1.cbe384cda2ff1p+0,-0x1.a1325dee203ddp+1,0x1.5c72f9756efc1p+1},{0x0.0p+0,-0x1.6a59412591fcbp+0,0x1.aa9c4e7ecc2f8p+0,0x0.0p+0},0x1.7569f23f52961p-2,0x1.b2b4bedfd7cbbp+2,0x1.507b12dd24da8p+1);
    delivered({-0x1.0000000000000p+1,0x1.0000000000000p+0,0x1.0000000000000p+1,0x1.0000000000000p+2,0x1.6000000000000p+2},{-0x1.0000000000000p+0,-0x1.0000000000000p+0,0x1.0000000000000p+0,-0x1.8000000000000p+2,-0x1.aaaaaaaaaaaabp+0},{0x1.0000000000000p-1,0x1.aaaaaaaaaaaabp+0,0x1.0000000000000p+1,0x1.0000000000000p+0,0x1.8000000000000p+0},0x1.5555555555555p-1,{-0x1.eccced8274253p-1,-0x1.b2040aef92b45p-3,-0x1.af7412c5a8cadp-2,-0x1.b35af285a1c4dp+1,-0x1.3233ff86e7b61p+1},{0x0.0p+0,-0x1.59974cd3d5625p-4,-0x1.0a95ac28b9f7fp+1,0x1.396f7e674e067p+1,0x0.0p+0},0x1.93d364384256ap+3,0x1.000aa6a385eedp+3,0x1.1f429452a3259p+4);
    delivered({-0x1.0000000000000p+1,-0x1.8000000000000p+0,-0x1.0000000000000p-1},{0x1.4000000000000p+1,0x0.0p+0,-0x1.0000000000000p+0},{0x1.4000000000000p+2,0x1.8000000000000p+0,0x1.0000000000000p+0},0x1.0000000000000p+0,{0x1.275346f0940c5p+1,0x1.ed7e75346f094p-1,-0x1.7b5f9d4d1bc25p+0},{0x0.0p+0,0x1.ed7e75346f094p-2,0x0.0p+0},0x1.cfc3f2c552c1cp+0,0x1.dba826f1c477fp-4,0x1.ed7e75346f094p+0);
    delivered({-0x1.0000000000000p+1,-0x1.0000000000000p+0,0x1.0000000000000p+0,0x1.8000000000000p+1},{0x1.8000000000000p+0,-0x1.5555555555555p-2,0x1.4000000000000p+1,0x1.5555555555555p-1},{0x1.5555555555555p+0,0x1.0000000000000p+0,0x1.4000000000000p+2,0x1.4000000000000p+1},0x1.5555555555555p+0,{0x1.01b5016387a37p+0,0x1.4759586b664ebp+0,0x1.178fa99624b9dp+1,0x1.d56915c1f7aadp-1},{0x0.0p+0,0x1.f92bfa71e1726p-2,-0x1.e04a119760c0ap-1,0x0.0p+0},0x1.ca11c89292325p+1,0x1.1baf787bf2177p+0,0x1.4398b71d44765p+2);
    delivered({-0x1.0000000000000p+1,-0x1.0000000000000p+0,-0x1.5555555555555p-1,0x1.5555555555555p-2,0x1.1555555555555p+2},{0x1.8000000000000p+1,-0x1.0000000000000p+0,0x1.8000000000000p+1,-0x1.8000000000000p+0,0x1.0000000000000p+0},{0x1.0000000000000p+0,0x1.0000000000000p+1,0x1.8000000000000p+1,0x1.4000000000000p+1,0x1.8000000000000p+0},0x0.0p+0,{0x1.8000000000000p+1,-0x1.0000000000000p+0,0x1.8000000000000p+1,-0x1.8000000000000p+0,0x1.0000000000000p+0},{0x0.0p+0,0x1.4d2d9faee41e6p+5,-0x1.696cfd7720f35p+5,0x1.e5f0cac5b3f5ep+2,0x0.0p+0},0x0.0p+0,0x1.6aad74981446fp+10,0x0.0p+0);
    delivered({-0x1.0000000000000p+1,-0x1.5555555555555p-1,0x1.aaaaaaaaaaaabp+1},{-0x1.c000000000000p+2,-0x1.c000000000000p+2,0x1.aaaaaaaaaaaabp+0},{0x1.4000000000000p+1,0x1.0000000000000p+1,0x1.0000000000000p+2},0x1.5555555555555p-2,{-0x1.c6d9523b1803ep+2,-0x1.b495cc482d4eep+2,0x1.a4f590cec1522p+0},{0x0.0p+0,0x1.11f4d93bc09a8p+0,0x0.0p+0},0x1.8202a3938b73fp-4,0x1.0499015590e9ep+1,0x1.8bb700e487fbap-1);
    delivered({-0x1.0000000000000p+1,-0x1.5555555555555p+0,-0x1.5555555555555p-2,0x1.aaaaaaaaaaaabp+0},{-0x1.5555555555555p-1,-0x1.2aaaaaaaaaaabp+1,-0x1.5555555555555p-1,0x1.0000000000000p+0},{0x1.0000000000000p+2,0x1.0000000000000p+0,0x1.5555555555555p-2,0x1.0000000000000p+0},0x1.5555555555555p-1,{-0x1.caa81b82eb495p-1,-0x1.26f2a4e8913c1p+0,-0x1.e1b0813d5740cp-1,0x1.a74ec67f7aebfp-1},{0x0.0p+0,0x1.d54b18b657d02p-1,0x1.0a13ac818f3c4p-1,0x0.0p+0},0x1.a909fe2375a0dp+0,0x1.ca8a8776c04e6p-1,0x1.20f16afadadd8p+1);
    delivered({-0x1.0000000000000p+1,-0x1.5555555555555p+0,0x1.5555555555555p-1,0x1.2aaaaaaaaaaabp+0,0x1.5555555555555p+1},{-0x1.0000000000000p-1,0x1.0000000000000p+0,-0x1.0000000000000p+0,0x1.8000000000000p+1,0x1.2aaaaaaaaaaabp+1},{0x1.0000000000000p+2,0x1.0000000000000p+0,0x1.4000000000000p+1,0x1.0000000000000p+2,0x1.5555555555555p+0},0x1.0000000000000p+0,{-0x1.991e473fdab1ap-2,-0x1.c7b16dba592a2p-4,0x1.0b6371848c8c6p+0,0x1.b97a4b9cbfcc3p+0,0x1.6ddf821d974e6p+1},{0x0.0p+0,-0x1.1259ecab0e266p-2,0x1.269c410c3cfeep+0,-0x1.0cd35dcbb28eap+0,0x0.0p+0},0x1.2999a75428a2bp+4,0x1.7ee23567968b9p+0,0x1.4187caaaa20b7p+4);
    delivered({-0x1.0000000000000p+1,0x1.0000000000000p+1,0x1.8000000000000p+1},{0x1.8000000000000p+1,0x1.c000000000000p+2,0x1.5555555555555p-2},{0x1.8000000000000p+0,0x1.0000000000000p+0,0x1.8000000000000p+0},0x1.5555555555555p+0,{0x1.ae742255d6988p+1,0x1.11cc7f3e1b443p+2,0x1.c8f668040a194p+0},{0x0.0p+0,-0x1.a21535048b5c7p+0,0x0.0p+0},0x1.588ddbd488bb5p+3,0x1.1c7e8689e8ad8p+2,0x1.0b1bc56d91ecdp+4);
    delivered({-0x1.0000000000000p+1,-0x1.0000000000000p+0,0x1.0000000000000p+1,0x1.c000000000000p+1},{0x1.8000000000000p+0,-0x1.c000000000000p+2,-0x1.0000000000000p+1,-0x1.2aaaaaaaaaaabp+1},{0x1.0000000000000p+2,0x1.5555555555555p-2,0x1.0000000000000p+0,0x1.4000000000000p+2},0x0.0p+0,{0x1.8000000000000p+0,-0x1.c000000000000p+2,-0x1.0000000000000p+1,-0x1.2aaaaaaaaaaabp+1},{0x0.0p+0,0x1.2820820820821p+3,-0x1.1602b580ad603p+2,0x0.0p+0},0x0.0p+0,0x1.99261390a155fp+6,0x0.0p+0);
    delivered({-0x1.0000000000000p+1,-0x1.0000000000000p+0,-0x1.0000000000000p-1,0x1.8000000000000p+0,0x1.0000000000000p+1},{0x0.0p+0,-0x1.0000000000000p-1,0x0.0p+0,0x1.0000000000000p+1,-0x1.aaaaaaaaaaaabp+0},{0x1.8000000000000p+0,0x1.4000000000000p+1,0x1.aaaaaaaaaaaabp+0,0x1.5555555555555p-2,0x1.8000000000000p+0},0x1.5555555555555p-2,{-0x1.0419976d0780dp-3,-0x1.f9b6a33a6f182p-3,-0x1.57bca2aeaefadp-3,-0x1.3d7808159509fp-1,-0x1.31565392a62a8p+0},{0x0.0p+0,0x1.249cca5aa870fp-1,-0x1.77ccbb89d9807p-4,-0x1.10fdc3f60a206p+0,0x0.0p+0},0x1.6d9f2f620f086p+1,0x1.2ca7dc79f885cp+0,0x1.9fbb2976631eap+1);
    delivered({-0x1.0000000000000p+1,-0x1.0000000000000p+0,0x1.0000000000000p+0},{0x1.8000000000000p+0,0x1.8000000000000p+1,0x1.0000000000000p+0},{0x1.0000000000000p+0,0x1.0000000000000p+1,0x1.8000000000000p+1},0x1.5555555555555p-1,{0x1.164ac9592b256p+1,0x1.3f47e8fd1fa3fp+1,0x1.1cc398730e61dp+0},{0x0.0p+0,-0x1.02e05c0b81703p+0,0x0.0p+0},0x1.00efeff83e4fbp+0,0x1.05c8fe286620fp+0,0x1.af75eebdd7bafp+0);
    delivered({-0x1.0000000000000p+1,-0x1.0000000000000p+0,0x1.0000000000000p+0,0x1.8000000000000p+1},{0x1.8000000000000p+2,0x1.c000000000000p+1,0x1.8000000000000p+0,-0x1.4000000000000p+2},{0x1.0000000000000p+0,0x1.aaaaaaaaaaaabp+0,0x1.5555555555555p+0,0x1.4000000000000p+2},0x1.0000000000000p+0,{0x1.6d0f8982d4dfap+2,0x1.02bddbb2bff6bp+2,0x1.6541c75e879f9p-1,-0x1.3a19eb616f156p+2},{0x0.0p+0,0x1.2f0767d2b2062p-2,-0x1.d7e6718d49546p-1,0x0.0p+0},0x1.7ab18fadfa4b4p+0,0x1.09d476fffaf5fp+0,0x1.42430356faa0ap+1);
    delivered({-0x1.0000000000000p+1,-0x1.5555555555555p+0,0x0.0p+0,0x1.5555555555555p+0,0x1.5555555555555p+1},{-0x1.4000000000000p+2,-0x1.5555555555555p-2,0x1.8000000000000p+1,-0x1.8000000000000p+0,-0x1.8000000000000p+0},{0x1.0000000000000p+0,0x1.4000000000000p+1,0x1.0000000000000p+2,0x1.5555555555555p-1,0x1.0000000000000p+1},0x1.5555555555555p+0,{-0x1.65f551399ecafp+1,-0x1.2ce815e00eb07p-1,0x1.07a6beb09959dp+1,0x1.13876f5af5874p+0,-0x1.43171650649b3p+0},{0x0.0p+0,-0x1.1a0aaec661352p+0,-0x1.55a9a328334c0p+1,-0x1.e7474d7cdb266p-2,0x0.0p+0},0x1.a2ea451ae2da0p+3,0x1.26e2f0f24cc4fp+3,0x1.960c6dd9a49afp+4);
    delivered({-0x1.0000000000000p+1,0x1.0000000000000p+1,0x1.8000000000000p+1},{0x1.c000000000000p+1,-0x1.0000000000000p-1,0x1.c000000000000p+2},{0x1.5555555555555p-2,0x1.8000000000000p+1,0x1.0000000000000p-1},0x0.0p+0,{0x1.c000000000000p+1,-0x1.0000000000000p-1,0x1.c000000000000p+2},{0x0.0p+0,0x1.4666666666666p+2,0x0.0p+0},0x0.0p+0,0x1.5accccccccccdp+5,0x0.0p+0);
    delivered({-0x1.0000000000000p+1,-0x1.0000000000000p-1,0x0.0p+0,0x1.5555555555555p+0},{0x0.0p+0,-0x1.0000000000000p-1,-0x1.8000000000000p+1,-0x1.c000000000000p+2},{0x1.0000000000000p+1,0x1.0000000000000p+0,0x1.5555555555555p-1,0x1.5555555555555p-1},0x1.5555555555555p-2,{0x1.8ddc850578ef2p-3,-0x1.69e7ebe3f3d41p+0,-0x1.494833177d3d6p+1,-0x1.a8f19a7749483p+2},{0x0.0p+0,-0x1.bf9815a6280d0p+0,-0x1.ebddcb648f512p-1,0x0.0p+0},0x1.1e611cbf69c0fp+0,0x1.70e24c5cf729cp+1,0x1.0a26a7d40743bp+1);
    delivered({-0x1.0000000000000p+1,0x1.0000000000000p+0,0x1.8000000000000p+1,0x1.d555555555555p+1,0x1.4aaaaaaaaaaabp+2},{-0x1.4000000000000p+2,0x1.5555555555555p+0,-0x1.4000000000000p+1,-0x1.8000000000000p+1,-0x1.c000000000000p+2},{0x1.0000000000000p+0,0x1.0000000000000p+1,0x1.5555555555555p-1,0x1.5555555555555p-1,0x1.0000000000000p-1},0x1.5555555555555p-1,{-0x1.261e8f11c5097p+2,0x1.be9fcb00224edp-1,-0x1.b9dc39c332525p+0,-0x1.964d2c510cb74p+1,-0x1.b0eb413ac329ap+2},{0x0.0p+0,-0x1.d1d9f0c02556bp+0,-0x1.112a73ad3f491p-2,-0x1.0f7569de47126p-2,0x0.0p+0},0x1.09359f8ecb04ep+0,0x1.7e3ba5f25f248p+2,0x1.411fd68547843p+2);
    delivered({-0x1.0000000000000p+1,0x1.0000000000000p+1,0x1.8000000000000p+1},{-0x1.5555555555555p+0,-0x1.8000000000000p+1,0x1.5555555555555p+0},{0x1.5555555555555p+0,0x1.5555555555555p+0,0x1.4000000000000p+1},0x1.0000000000000p+0,{-0x1.9abb1dd0b4f2ap+0,-0x1.a503159721ed8p+0,0x1.8291fdf19b3ebp-1},{0x0.0p+0,0x1.721ed7e75346fp+0,0x0.0p+0},0x1.b11b9c42bd980p+1,0x1.bdeda482a8307p+1,0x1.b784a062b2e44p+2);
    delivered({-0x1.0000000000000p+1,0x0.0p+0,0x1.0000000000000p+1,0x1.0000000000000p+2},{-0x1.4000000000000p+1,0x1.8000000000000p+2,-0x1.0000000000000p+1,0x1.0000000000000p+1},{0x1.8000000000000p+0,0x1.5555555555555p-2,0x1.0000000000000p+0,0x1.5555555555555p-1},0x1.5555555555555p+0,{-0x1.034a3e135e1b5p+1,0x1.7d649003f90bbp-5,-0x1.52af4d38dc7e5p-3,0x1.28596391c0ee6p+0},{0x0.0p+0,-0x1.1131e8a8d8851p+0,0x1.af4d38dc7e234p-1,0x0.0p+0},0x1.ffb525626520bp+3,0x1.dd8489b815ef8p+0,0x1.27a59e2b34645p+4);
    delivered({-0x1.0000000000000p+1,-0x1.8000000000000p+0,0x1.0000000000000p-1,0x1.c000000000000p+1,0x1.6000000000000p+2},{0x1.0000000000000p+0,0x1.5555555555555p-2,0x1.0000000000000p-1,0x1.4000000000000p+2,-0x1.2aaaaaaaaaaabp+1},{0x1.4000000000000p+1,0x1.8000000000000p+0,0x1.0000000000000p-1,0x1.5555555555555p+0,0x1.5555555555555p+0},0x0.0p+0,{0x1.0000000000000p+0,0x1.5555555555555p-2,0x1.0000000000000p-1,0x1.4000000000000p+2,-0x1.2aaaaaaaaaaabp+1},{0x0.0p+0,0x1.018acb90f6bf4p+0,0x1.bc2503159721fp+0,-0x1.cf6bf3a9a3785p+1,0x0.0p+0},0x0.0p+0,0x1.696bf3a9a3785p+4,0x0.0p+0);
    delivered({-0x1.0000000000000p+1,-0x1.8000000000000p+0,-0x1.0000000000000p-1},{0x1.0000000000000p+1,-0x1.0000000000000p+2,-0x1.0000000000000p+1},{0x1.4000000000000p+2,0x1.0000000000000p+1,0x1.8000000000000p+1},0x1.5555555555555p-2,{0x1.37072d753bd02p+0,-0x1.0e5aea77a04c9p+0,-0x1.53bd02647c694p+1},{0x0.0p+0,0x1.78d28ac42fd9cp+2,0x0.0p+0},0x1.5b2e7118d78d0p+4,0x1.1555926420d32p+4,0x1.b7a04c8f8d28bp+4);
    delivered({-0x1.0000000000000p+1,-0x1.5555555555555p+0,-0x1.5555555555555p-2,0x1.2aaaaaaaaaaabp+0},{0x0.0p+0,-0x1.5555555555555p-1,0x1.8000000000000p+0,0x0.0p+0},{0x1.5555555555555p-2,0x1.0000000000000p+1,0x1.5555555555555p-2,0x1.8000000000000p+0},0x1.5555555555555p-1,{-0x1.2ca2b3606be8dp-1,-0x1.8e0feb911d9a6p-2,-0x1.458eb7b4f495cp-5,0x1.a2143ba9071edp-4},{0x0.0p+0,0x1.90d8ef2b3a8bdp-3,-0x1.60c112569e021p-2,0x0.0p+0},0x1.1347e582fbd82p+0,0x1.902df968a7f6fp-4,0x1.23f47a9202d7cp+0);
    delivered({-0x1.0000000000000p+1,-0x1.0000000000000p+0,-0x1.0000000000000p-1,0x1.8000000000000p+0,0x1.6aaaaaaaaaaabp+1},{0x1.4000000000000p+2,0x1.c000000000000p+1,0x1.4000000000000p+2,-0x1.0000000000000p+1,0x1.2aaaaaaaaaaabp+1},{0x1.4000000000000p+1,0x1.8000000000000p+1,0x1.0000000000000p-1,0x1.4000000000000p+2,0x1.8000000000000p+1},0x1.0000000000000p+0,{0x1.4e2097e80cd3dp+2,0x1.991e5f592c825p+1,0x1.03e823cd8f1c9p+1,-0x1.223c5b5ffe1c6p+0,0x1.81187df8f409cp+0},{0x0.0p+0,-0x1.1a8bde21008c3p-1,-0x1.7d10129117c09p-2,0x1.a879aeb8c2974p+1,0x0.0p+0},0x1.53e42ca9139d1p+3,0x1.7659177ae56dep+3,0x1.651ea211fc857p+4);
    std::cout<<"24 delivered binary64 exact polynomial/primal references PASS\n";
}
void extremes(){
    const double m=0x1p100;NaturalSmoothingSplineOptions o;
    auto z=fit_natural_smoothing_spline(vec({-m,m}),vec({-m,m}),1.,o);complete(z,2);
    require(z.factorization_attempts==0&&z.evaluate(1.)==1.&&z.derivative(1.)==1.&&z.second_derivative(1.)==0.,"Balanced huge affine knots have exact query1, not midpoint blend0");
    o.maximum_exact_terms=0;z=fit_natural_smoothing_spline(vec({-m,m}),vec({-m,m}),1.,o);complete(z,2);require(z.exact_terms==0,"Two-knot no-fit-work route");
    o={};const Vector x=vec({0.,1.,2.});const double delta=0x1p-51;
    z=fit_natural_smoothing_spline(x,vec({0.,1.,2.+delta}),1.,o);
    if(z.complete())require(z.second_derivative_fractions(1)!=0.&&near(z.second_derivatives(1),3.*delta/20.,1e-9,0.),"Near-affine exact nonzero RHS cannot be erased");
    else require(z.status!=NumericalStatus::success,"Explicit resolution failure permitted for nearly affine rounded physical fit");
    const double eta=std::numeric_limits<double>::denorm_min();o.weights=Vector::Constant(3,eta);
    z=fit_natural_smoothing_spline(x,vec({0.,.5,0.}),eta,o);complete(z,3);
    vector_near(z.fitted_values,vec({3./20.,1./5.,3./20.}),"Minsub weights and lambda normalize without dropping penalty");
    require(near(z.second_derivatives(1),-3./20.)&&z.weighted_residual_squared.value==0.&&z.objective.value==0.&&
        z.weighted_residual_squared.exponent==-1076&&near(z.weighted_residual_squared.fraction,27./50.,2e-12,0.)&&
        z.objective.exponent==-1076&&near(z.objective.fraction,3./5.,2e-12,0.)&&near(z.integrated_curvature_squared.value,3./200.),
        "Nonzero weighted residual/objective preserved in scaled quantities despite physical underflow");
    o={};o.weights=vec({0x1p-400,0x1p400,1.});
    z=fit_natural_smoothing_spline(vec({-0x1p-500,0.,0x1p500}),vec({0.,1.,0.}),0x1p900,o);
    require(!z.complete()&&z.status==NumericalStatus::numerical_failure,"Unsupported very wide gap/weight span explicitly fails closed");
    o={};for(double lam:{0x1p-1000,0x1p900}){z=fit_natural_smoothing_spline(x,vec({0.,1.,0.}),lam,o);
        if(z.complete())require(z.second_derivative_fractions(1)!=0.&&z.relative_stationarity_residual<=o.relative_stationarity_tolerance,"Finite extreme lambda cannot silently return affine fit");}
    std::cout<<"Huge affine query, near-affine RHS, minsub positive scaled objective and explicit range controls PASS\n";
}
void query_cancellation(){
    const double h=0x1p100;const Vector x=vec({-9.*h,-3.*h,3.*h,9.*h});
    // Both distance fractions round .5 despite q=1. Opposite curvatures
    // produce a genuine finite nonzero central value, not zero.
    auto a=fit_natural_smoothing_spline(x,vec({9./8.,0.,0.,-9./8.}),0.);complete(a,4);
    require(a.second_derivatives(1)==0x1p-204&&a.second_derivatives(2)==-0x1p-204,"Exact represented opposite-curvature fixture");
    bool resolved=false,refused=false;
    try{const double v=a.evaluate(1.);resolved=true;require(v==0x1p-105,"Finite opposite-curvature query must not alias to zero");}
    catch(const std::runtime_error& e){refused=std::string(e.what())=="Natural spline query cancellation/range unresolved";if(!refused)throw;}
    require(resolved||refused,"Explicit unresolved inner curvature query or correct value");
    // Equal central curvatures and equal fitted interior values give
    // f'(1)=2^-204. Naive rounded u=v=.5 erases the derivative inner sum.
    a=fit_natural_smoothing_spline(x,vec({15./8.,0.,0.,15./8.}),0.);complete(a,4);
    require(a.second_derivatives(1)==0x1p-204&&a.second_derivatives(2)==0x1p-204,"Exact represented equal-curvature fixture");
    resolved=false;refused=false;
    try{const double v=a.derivative(1.);resolved=true;require(v==0x1p-204,"Finite equal-curvature derivative must not alias to zero");}
    catch(const std::runtime_error& e){refused=std::string(e.what())=="Natural spline query cancellation/range unresolved";if(!refused)throw;}
    require(resolved||refused,"Explicit unresolved inner derivative query or correct derivative");
    std::cout<<"Inner curvature value/derivative alias controls PASS\n";
}
void failures(){
    const Vector x=vec({0.,1.,2.}),y=vec({0.,1.,0.});NaturalSmoothingSplineOptions o;
    auto z=fit_natural_smoothing_spline(x,y,1.,o);complete(z,3);require(z.exact_terms>0,"Actual counted operations");
    const auto cap=z.exact_terms;o.maximum_exact_terms=cap-1;auto q=fit_natural_smoothing_spline(x,y,1.,o);
    require(!q.complete()&&q.status==NumericalStatus::max_iterations&&q.exact_terms==cap-1,"Exact terms stop before exceeding cap");
    expect<std::domain_error>([&]{q.evaluate(1.);});o.maximum_exact_terms=0;q=fit_natural_smoothing_spline(x,y,1.,o);
    require(!q.complete()&&q.status==NumericalStatus::max_iterations&&q.exact_terms==0,"No exact work cap");
    o={};o.maximum_workspace_entries=10;expect<std::length_error>([&]{fit_natural_smoothing_spline(x,y,1.,o);});
    o={};o.maximum_knots=2;expect<std::length_error>([&]{fit_natural_smoothing_spline(x,y,1.,o);});
    o={};o.weights=vec({1.,0.,1.});expect<std::invalid_argument>([&]{fit_natural_smoothing_spline(x,y,1.,o);});
    o={};expect<std::invalid_argument>([&]{fit_natural_smoothing_spline(vec({0.,1.,1.}),y,1.,o);});
    expect<std::invalid_argument>([&]{fit_natural_smoothing_spline(x,y,-1.,o);});
    expect<std::invalid_argument>([&]{fit_natural_smoothing_spline(x,y,std::numeric_limits<double>::infinity(),o);});
    expect<std::out_of_range>([&]{z.evaluate(-1.);});expect<std::invalid_argument>([&]{z.evaluate(std::numeric_limits<double>::quiet_NaN());});
    const int mode=std::fegetround();if(std::fesetround(FE_DOWNWARD)==0){bool rejected=false;
        try{fit_natural_smoothing_spline(x,y,1.,o);}catch(const std::invalid_argument&){rejected=true;}
        const int after=std::fegetround();const int restored=std::fesetround(mode);
        require(rejected&&after==FE_DOWNWARD&&restored==0,"Unsupported directed rounding rejected without mutation");}
    std::cout<<"Invalid inputs, cap and query controls PASS\n";
}
// Scaled physical-range controls for the balanced three-knot exact natural interpolant.
// On first interval s(h*t)=3t/2-t^3/2; reflect about h. The curvature
// is -3/h^2 at the centre, roughness 6/h^3, midpoint value 11/16 and
// midpoint derivative 9/(8h). The fitted floating coefficient is numerical,
// so the half-quantum subnormal midpoint accepts either adjacent nonzero value.
template<typename E,typename F> void expect_range(F fn,const char* why){
    try{fn();}catch(const E&){return;}throw std::runtime_error(why);
}
bool range_near(double a,double b){return std::isfinite(a)&&std::abs(a-b)<=1e-12*std::max(1.,std::abs(b));}
struct RangeFixture{int power;bool stored_finite,midpoint_finite,rough_finite;};
void scaled_curvature_contract(){
    const RangeFixture fixtures[]={{-600,false,false,false},{-512,false,false,false},{-511,true,true,false},
        {0,true,true,true},{537,true,true,false},{538,true,false,false},{539,false,false,false},{600,false,false,false}};
    const double minsub=std::numeric_limits<double>::denorm_min();
    Vector y(3);y<<0.,1.,0.;
    for(const auto& f:fixtures){
        const int k=f.power;double h=std::scalbn(1.,k);
        Vector x(3);x<<0.,h,2.*h;
        const auto z=fit_natural_smoothing_spline(x,y,0.);
        require(z.complete(),"Balanced scaled fit should resolve without losing physical curvature");
        require((z.fitted_values-y).isZero(0.)&&z.evaluate(h)==1.,"Exact interpolation knot values");
        require(z.second_derivatives_representable==f.stored_finite,"All-curvature materialization flag");
        require(range_near(z.second_derivative_fractions(1),-.75)&&z.second_derivative_exponents(1)==2-2*k,
                "Nonzero signed scaled physical curvature retained");
        require(range_near(z.integrated_curvature_squared.fraction,.75)&&z.integrated_curvature_squared.exponent==3-3*k,
                "Scaled positive integrated curvature retained");
        require(z.weighted_residual_squared.fraction==0.&&z.weighted_residual_squared.value==0.&&
                z.objective.fraction==0.&&z.objective.value==0.,"Zero penalty must not form 0*inf or erase exact fit");
        if(f.rough_finite)require(range_near(z.integrated_curvature_squared.value,6.),"ordinary roughness");
        else if(k<0)require(std::isinf(z.integrated_curvature_squared.value)&&z.integrated_curvature_squared.value>0.,"roughness overflow display");
        else require(z.integrated_curvature_squared.value==0.,"roughness underflow display");
        require(range_near(z.evaluate(h/2),11./16.)&&range_near(std::scalbn(z.derivative(h/2),k),9./8.),
                "Finite value and derivative survive unavailable curvature display");
        require(z.second_derivative(0.)==0.&&z.second_derivative(2.*h)==0.,"Natural endpoint curvature remains zero");
        if(f.stored_finite){
            const double c=z.second_derivative(h);
            require(std::isfinite(c)&&c<0.,"Stored finite curvature returned");
            require(c==z.second_derivatives(1),"Query at exact knot uses stored scaled curvature");
            if(k==537)require(c==-3.*minsub,"Three subnormal quanta at knot");
            else if(k==538)require(c==-minsub,"One subnormal quantum at knot");
            else require(range_near(std::scalbn(c,2*k),-3.),"Physical curvature units");
        }else{
            if(k<0)require(std::isinf(z.second_derivatives(1))&&z.second_derivatives(1)<0.,"Unavailable overflow display");
            else require(z.second_derivatives(1)==0.,"Unavailable underflow display");
            expect_range<std::overflow_error>([&]{(void)z.second_derivative(h);},"Nonzero physical curvature out of range at knot");
        }
        if(f.midpoint_finite){
            const double cm=z.second_derivative(h/2);
            // At k=537 exact midpoint is halfway between 1 and 2 subnormal
            // quanta. Allow either for the numerical stored coefficient, not zero.
            if(k==537)require(cm==-minsub||cm==-2.*minsub,"Subnormal midpoint nonzero; no exact rounding claim");
            else require(range_near(std::scalbn(cm,2*k),-1.5),"Physical midpoint curvature");
        }else expect_range<std::overflow_error>([&]{(void)z.second_derivative(h/2);},"Nonzero physical midpoint curvature out of range");
        std::cout<<"h=2^"<<k<<" scaled curvature/roughness and query range controls PASS\n";
    }
}
void affine_range_and_caps(){
    const double h=0x1p1023,eta=std::numeric_limits<double>::denorm_min();
    Vector x(2),y(2);x<<0.,h;y<<0.,eta;
    NaturalSmoothingSplineOptions o;o.maximum_exact_terms=0;o.maximum_workspace_entries=144;o.maximum_knots=2;
    const auto z=fit_natural_smoothing_spline(x,y,0.,o);
    require(z.complete()&&z.exact_terms==0&&z.planned_workspace_entries==144,"Two-knot no-work cap exact boundary");
    require(z.evaluate(0.)==0.&&z.evaluate(h)==eta&&z.second_derivative(h/2)==0.,"Preserved exact endpoint and zero affine curvature");
    expect_range<std::overflow_error>([&]{(void)z.derivative(h/2);},"True nonzero slope rounded to zero must throw");
    expect_range<std::overflow_error>([&]{(void)z.evaluate(h/2);},"True positive halfway subnormal tie rounded to zero must throw");
    o.maximum_workspace_entries=143;
    expect_range<std::length_error>([&]{(void)fit_natural_smoothing_spline(x,y,0.,o);},"One below mandatory workspace must refuse");
    for(double bad:{-1.,1.,std::numeric_limits<double>::quiet_NaN(),std::numeric_limits<double>::infinity()}){
        o={};o.relative_consistency_tolerance=bad;
        expect_range<std::invalid_argument>([&]{(void)fit_natural_smoothing_spline(x,y,0.,o);},"Invalid consistency tolerance");
        o={};o.relative_stationarity_tolerance=bad;
        expect_range<std::invalid_argument>([&]{(void)fit_natural_smoothing_spline(x,y,0.,o);},"Invalid stationarity tolerance");
    }
    const int original=std::fegetround();
    if(std::fesetround(FE_DOWNWARD)==0){
        bool rejected=false;
        try{(void)z.evaluate(h);}catch(const std::invalid_argument&){rejected=true;}
        const bool mode_preserved=std::fegetround()==FE_DOWNWARD;
        const bool restored=std::fesetround(original)==0;
        require(mode_preserved,"Query must not change caller rounding mode");
        require(rejected&&restored,"Rounding validation must precede exact-knot shortcut");
    }
    std::cout<<"Affine physical-underflow queries, exact budget and invalid-option controls PASS\n";
}
} // namespace
int main(){analytic();delivered_fixtures();extremes();query_cancellation();failures();
    scaled_curvature_contract();affine_range_and_caps();return 0;}
