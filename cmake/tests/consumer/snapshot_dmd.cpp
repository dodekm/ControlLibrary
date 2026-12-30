#include <control_library/control_library.hpp>
#include <cmath>
int main(){
    using namespace control_library;
    Matrix x(4,2);x<<2,0,-2,0,0,1,0,-1;
    Matrix a(2,2);a<<.5,.25,-.75,1.25;
    auto r=fit_snapshot_dmd(x,(x*a.transpose()).eval());
    if(!r.complete()||!r.transition_available||r.relative_one_step_error>1e-12)return 1;
    const Matrix actual=r.input_pod.basis*r.transition*r.input_pod.basis.transpose();
    return (actual-a).norm()<1e-12?0:2;
}
