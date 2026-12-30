#include <control_library/control_library.hpp>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace control_library;
namespace {
void require(bool ok,const char* message) {
    if(!ok) throw std::runtime_error(message);
}
}
int main() {
    Matrix x(4,2);
    x<<2.,0.,1.,1.,0.,2.,1.,-1.;
    const Vector d=x.rowwise().squaredNorm();
    std::size_t calls=0;
    const PSDColumnCallback column=[&](Eigen::Index p,Eigen::Ref<Vector> out) {
        ++calls;
        out.noalias()=x*x.row(p).transpose();
    };
    PivotedCholeskyOptions o;
    o.maximum_rank=2;
    o.maximum_column_queries=2;
    o.maximum_relative_spectral_error=0.;
    o.maximum_workspace_entries=80;
    auto result=pivoted_cholesky(d,column,o);
    require(result.complete() && result.verified_prefix && result.conditional_error_estimate_available &&
            result.pivots==std::vector<Eigen::Index>({0,2}) && result.column_queries==2 && calls==2,
            "public umbrella known exact rank-two Gram");
    require(result.factor_exponent==1 && result.normalized_factor.rows()==4 && result.normalized_factor.cols()==2 &&
            (result.normalized_factor.array()==(x*.5).array()).all() && result.scaled_signed_residual_trace==0. &&
            result.relative_spectral_error_upper_estimate==0. && result.tracked_workspace_entries==80,
            "known factor, conditional zero error, workspace");
    calls=0;
    o.maximum_rank=1;
    result=pivoted_cholesky(d,column,o);
    require(!result.complete() && result.stop==PivotedCholeskyStop::rank_limit && result.verified_prefix &&
            result.pivots==std::vector<Eigen::Index>{0} && result.column_queries==1 && calls==1 &&
            result.scaled_signed_residual_trace==1.5 && result.conditional_error_estimate_available,
            "public umbrella rank cap and exact trace");
    calls=0;
    const Vector zero=Vector::Zero(4);
    result=pivoted_cholesky(zero,column,o);
    require(result.complete() && result.column_queries==0 && calls==0 &&
            result.relative_spectral_error_upper_estimate==0. && result.tracked_workspace_entries==8,
            "public umbrella conditional zero-diagonal path");
    std::cout<<"Pivoted Cholesky public consumer exact Gram, cap, zero-query known answers passed\n";
}
