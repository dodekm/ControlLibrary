#include <control_library/control_library.hpp>
int main(){
    using namespace control_library;
    Matrix w(3,1),h(1,4);w<<.25,1,.5;h<<2.,0.,4.,.75;
    const Matrix a=w*h;
    auto r=fit_nonnegative_matrix_factorization(a,w,Matrix::Ones(1,4));
    if(!r.complete()||!r.right_available||r.zero_components!=0)return 1;
    return (r.left*r.right-a).norm()<1e-12?0:2;
}
