#include <control_library/polynomial_endpoint_filter.hpp>
#include <iostream>

int main(){
    using namespace control_library;
    SampledPolynomialEndpointFilter f({1.,4.},{3,EndpointPolynomialDegree::quadratic,1.,8});
    const auto a=f.preview(9.);
    if(a.value!=9.||a.derivative!=6.||!a.finite_value||!a.finite_derivative||f.sample_index()!=0)return 1;
    const auto b=f.step(9.),c=f.step(16.);
    if(b.value!=9.||b.derivative!=6.||c.value!=16.||c.derivative!=8.||f.sample_index()!=2)return 2;
    auto forced=SampledPolynomialEndpointFilter::constant_prehistory(2.,{5,EndpointPolynomialDegree::linear,1.,0});
    const auto v=forced.step(2.);
    if(v.value!=2.||v.derivative!=0.||!v.value_rounding.used_lattice||v.derivative_rounding.used_lattice)return 3;
    std::cout<<"Polynomial endpoint filter consumer passed\n";return 0;
}
