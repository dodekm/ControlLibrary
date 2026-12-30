#include <control_library/covariance_intersection.hpp>
#include <iostream>

int main() {
    using namespace control_library;
    // Two site surveys of the same (east,north) displacement. Their shared
    // reference station may introduce unknown correlation in the estimates.
    const Vector first=(Vector(2)<<2.0,1.0).finished();
    const Vector second=(Vector(2)<<1.5,1.4).finished();
    Matrix p=Matrix::Zero(2,2),q=p;
    p.diagonal()<<0.04,0.36;q.diagonal()<<0.36,0.04;
    const auto fused=covariance_intersection(first,p,second,q);
    if (!fused.complete()) {std::cerr<<fused.message<<'\n';return 1;}
    std::cout<<"First estimate weight: "<<fused.first_weight<<"\nFused estimate: "
             <<fused.state.transpose()<<"\nConservative covariance (assuming valid individual bounds):\n"
             <<fused.covariance<<'\n';
}
