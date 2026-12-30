#include <control_library/control_library.hpp>
#include <cmath>
int main(){
    using namespace control_library;
    Matrix u(1,8),y(1,8);u<<1.,0.,2.,-1.,0.,1.,-2.,1.;y<<5./4.,5./2.,7./4.,35./8.,5./16.,13./32.,101./64.,-347./128.;
    DeterministicSubspaceOptions o;o.order=1;o.block_rows=2;
    const auto r=deterministic_subspace_realization(u,y,.25,o);
    if(!r.complete()||r.input_rank!=2||r.projected_rank!=1||r.parameter_rank!=3)return 1;
    const Matrix cb=r.model.C*r.model.B;
    return std::abs(r.model.A(0,0)-.5)<1e-10&&std::abs(cb(0,0)-2.)<1e-10&&std::abs(r.model.D(0,0)-.25)<1e-10?0:2;
}
