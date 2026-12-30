#include <control_library/cluster_sandwich_covariance.hpp>
#include <cmath>
#include <vector>
int main(){
    using namespace control_library;
    Matrix j=Matrix::Ones(4,1);Vector r(4);r<<1.,1.,-1.,-1.;
    const std::vector<std::size_t> groups{10,10,5,5};
    const auto c=estimate_cluster_sandwich_covariance(j,r,groups);
    ClusterSandwichOptions o;o.kind=ClusterSandwichKind::cr1;
    const auto d=estimate_cluster_sandwich_covariance(j,r,groups,o);
    return c.complete()&&d.complete()&&c.groups==2&&c.covariance(0,0)==.5&&
        d.degrees_of_freedom_factor==2.&&std::abs(d.covariance(0,0)-1.)<1e-14?0:1;
}
