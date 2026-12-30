#include <control_library/backstepping.hpp>

int main(){
    using namespace control_library;
    const auto r=backstepping_strict_feedback({1.,1.,0.,0.,0.},1.,0.,{},{});
    if(!r.complete()||!r.control||*r.control!=-2.||!r.diagnostics.lyapunov_value||
       *r.diagnostics.lyapunov_value!=1.||!r.diagnostics.lyapunov_derivative||
       *r.diagnostics.lyapunov_derivative!=-2.)return 1;
    return r.diagnostics.lyapunov_derivative_sign&&*r.diagnostics.lyapunov_derivative_sign==-1?0:2;
}
