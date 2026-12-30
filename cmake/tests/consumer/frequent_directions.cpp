#include <control_library/control_library.hpp>
#include <cmath>
int main(){
    using namespace control_library;
    Matrix a=Matrix::Zero(4,4);a.diagonal()<<4.,3.,2.,1.;
    FrequentDirectionsOptions o;o.sketch_rows=2;o.data_exponent=3;
    FrequentDirectionsAccumulator stream(4,o);
    if(!stream.append(a.topRows(2)).complete()||!stream.append(a.bottomRows(2)).complete())return 1;
    const auto r=stream.finish();
    if(!r.complete()||!r.verified_sketch||r.sketch.rows()!=2)return 2;
    return std::abs(r.energy_loss_fraction-13./30.)<1e-12?0:3;
}
