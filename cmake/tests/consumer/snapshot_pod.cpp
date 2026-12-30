#include <control_library/control_library.hpp>
#include <cmath>
int main(){
    using namespace control_library;
    Matrix x(4,2);x<<2.,0.,-2.,0.,0.,1.,0.,-1.;
    SnapshotPODOptions o;o.order=1;const auto fit=fit_snapshot_pod(x,o);
    if(!fit.complete()||fit.retained_order!=1||std::abs(fit.explained_energy_fraction-.8)>1e-12)return 1;
    Vector sample(2);sample<<3.,5.;
    const auto reconstructed=reconstruct_snapshot_pod(fit,project_snapshot_pod(fit,sample));
    if(std::abs(reconstructed(0)-3.)>1e-12||std::abs(reconstructed(1))>1e-12)return 1;
    return 0;
}
