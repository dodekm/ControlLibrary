#include <control_library/control_library.hpp>
int main() {
    using namespace control_library;
    Vector y(3);y<<3.,1.,4.;
    Vector w(3);w<<1.,3.,1.;
    auto result=solve_isotonic_regression(y,w);
    return result.complete()&&result.blocks.size()==2&&
        result.fitted(0)==1.5&&result.fitted(1)==1.5&&result.fitted(2)==4.?0:1;
}
