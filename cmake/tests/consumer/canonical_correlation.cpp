#include <control_library/control_library.hpp>
#include <cmath>
int main(){
    using namespace control_library;
    Matrix x=Matrix::Zero(4,2),y=Matrix::Zero(4,2);
    x(0,0)=1.;x(1,1)=1.;y(0,0)=.8;y(2,0)=.6;y(1,1)=.3;y(3,1)=std::sqrt(.91);
    CanonicalCorrelationOptions o;o.center=false;
    const auto r=canonical_correlation_analysis(x,y,o);
    if(!r.complete()||r.retained_order!=2||std::abs(r.correlations(0)-.8)>1e-12||std::abs(r.correlations(1)-.3)>1e-12)return 1;
    return 0;
}
