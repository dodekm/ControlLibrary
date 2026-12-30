#include <control_library/frequent_directions.hpp>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
using namespace control_library;
namespace {
void require(bool v,const char* why){if(!v)throw std::runtime_error(why);}
void near(double a,double b,double tol,const char* why){
    if(!std::isfinite(a)||!std::isfinite(b)||std::abs(a-b)>tol){
        std::cerr<<why<<": "<<a<<" vs "<<b<<" tolerance "<<tol<<'\n';throw std::runtime_error(why);
    }
}
Matrix normalized(const Matrix& a,int e){
    Matrix b(a.rows(),a.cols());
    for(Eigen::Index j=0;j<a.cols();++j)for(Eigen::Index i=0;i<a.rows();++i)b(i,j)=std::scalbn(a(i,j),-e);
    return b;
}
struct Independent {double low{},high{},loss{},input_norm{};};
Independent verify(const Matrix& a,const FrequentDirectionsResult& r,double tol){
    require(r.verified_sketch&&r.sketch.cols()==a.cols()&&r.sketch.rows()<=r.requested_sketch_rows,"verified dimension");
    require(r.accepted_rows==static_cast<std::size_t>(a.rows())&&r.peak_buffer_rows<=r.buffer_capacity,"prefix and workspace");
    const Matrix x=normalized(a,r.data_exponent);
    const Matrix difference=x.transpose()*x-r.sketch.transpose()*r.sketch;
    Eigen::SelfAdjointEigenSolver<Matrix> eig(difference);
    require(eig.info()==Eigen::Success,"independent Gram eigenvalues");
    const double n=x.norm(),loss=difference.trace();
    near(r.scaled_input_norm,n,tol*std::max(1.,n),"input norm");
    near(r.scaled_sketch_norm,r.sketch.norm(),tol*std::max(1.,n),"sketch norm");
    near(r.energy_loss_fraction,n==0.?0.:loss/(n*n),tol,"trace fraction");
    const double lo=eig.eigenvalues()(0),hi=eig.eigenvalues()(a.cols()-1);
    require(lo>=-r.covariance_negative_allowance_root*r.covariance_negative_allowance_root-tol*n*n,
            "independent negative-side covariance allowance");
    require(hi<=r.covariance_error_upper_root*r.covariance_error_upper_root+tol*n*n,
            "independent covariance upper");
    require(r.maximum_reconstruction_error<1e-8&&r.maximum_orthogonality_error<1e-8&&r.maximum_conversion_error<1e-8,"local numerical verification");
    return {lo,hi,loss,n};
}
// Independent buffered shrink implementation, no normalization or
// cumulative error helper from the library.
Matrix independent(const Matrix& a,Eigen::Index ell){
    Matrix b(2*ell,a.cols());Eigen::Index used=0;
    auto compress=[&]{
        Eigen::JacobiSVD<Matrix> svd(b.topRows(used),Eigen::ComputeThinV);
        const auto& s=svd.singularValues();
        const double delta=ell<s.size()?s(ell)*s(ell):0.;
        Vector sh(ell);
        for(Eigen::Index l=0;l<ell;++l)sh(l)=std::sqrt(std::max(0.,s(l)*s(l)-delta));
        b.topRows(ell)=sh.asDiagonal()*svd.matrixV().leftCols(ell).transpose();used=ell;
    };
    for(Eigen::Index i=0;i<a.rows();++i){
        if(a.row(i).isZero(0.))continue;
        b.row(used++)=a.row(i);if(used==2*ell)compress();
    }
    if(used>ell)compress();
    return b.topRows(used);
}
void examples(){
    FrequentDirectionsOptions o;o.sketch_rows=2;
    Matrix a(2,4);a<<1.,2.,3.,4.,-1.,0.,1.,-2.;
    auto r=frequent_directions(a,o);
    require(r.complete()&&r.compressions==0&&r.svd_factorizations==0&&r.sketch.rows()==2&&r.shrinkage_root==0.,"no compression");
    require((r.sketch.array()==normalized(a,r.data_exponent).array()).all(),"exact no-shrink rows");
    verify(a,r,1e-13);
    a=Matrix::Zero(4,4);a.diagonal()<<4.,3.,2.,1.;
    r=frequent_directions(a,o);
    require(r.complete()&&r.svd_factorizations==1&&r.compressions==1&&r.data_exponent==3,"one buffered compression");
    const Matrix cov=(r.sketch.transpose()*r.sketch)*64.;
    Matrix expected=Matrix::Zero(4,4);expected.diagonal()<<12.,5.,0.,0.;
    require((cov-expected).norm()<1e-13,"known shrinked Gram");
    near(r.shrinkage_root,2./8.,1e-15,"known shrink threshold");
    near(r.energy_loss_fraction,13./30.,1e-14,"known energy loss");
    near(r.shrinkage_fraction,4./30.,1e-14,"known shrinkage fraction");
    const auto measured=verify(a,r,1e-13);
    near(measured.high,4./64.,1e-14,"theoretical directional error");
    // All d directions may be retained when ell=d; no theoretical loss.
    o.sketch_rows=4;
    Matrix b(9,4);b.setRandom();
    r=frequent_directions(b,o);
    require(r.complete()&&r.shrinkage_root==0.,"full column sketch");
    require((normalized(b,r.data_exponent).transpose()*normalized(b,r.data_exponent)-r.sketch.transpose()*r.sketch).norm()<1e-12,"full covariance");
    verify(b,r,1e-11);
    // Zero rows count but never consume a compression slot.
    o.sketch_rows=2;o.maximum_compressions=0;
    a=Matrix::Zero(27,4);r=frequent_directions(a,o);
    require(r.complete()&&r.accepted_rows==27&&r.sketch.rows()==0&&r.svd_factorizations==0&&r.scaled_input_norm==0.,"zero stream");
    r=frequent_directions(Matrix(0,4),o);
    require(r.complete()&&r.accepted_rows==0&&r.sketch.rows()==0,"empty stream");
}
void streaming(){
    const Matrix a=(Matrix(7,3)<<1.,0.,2., 0.,1.,3., -2.,1.,4., 1.,3.,2.,4.,0.,-2., -1.,2.,1., 0.,0.,1.).finished();
    FrequentDirectionsOptions o;o.sketch_rows=2;o.data_exponent=3;
    FrequentDirectionsAccumulator stream(3,o);
    require(stream.append(a.topRows(1)).complete(),"first chunk");
    require(stream.append(a.middleRows(1,3)).complete(),"second chunk");
    require(stream.append(a.bottomRows(3)).complete(),"third chunk");
    const auto x=stream.finish(),y=frequent_directions(a,o),again=stream.finish();
    const auto short_stream=frequent_directions(a.topRows(1),o);
    require(short_stream.tracked_workspace_entries==x.tracked_workspace_entries,"row-count-independent workspace");
    require(x.complete()&&y.complete()&&again.complete()&&x.svd_factorizations==y.svd_factorizations&&
            (x.sketch.array()==y.sketch.array()).all()&&(x.sketch.array()==again.sketch.array()).all(),"chunk and finish invariance");
    verify(a,x,1e-12);
    bool threw=false;try{(void)stream.append(a);}catch(const std::logic_error&){threw=true;}require(threw,"finish lifecycle");
    o.maximum_compressions=0;
    FrequentDirectionsAccumulator cap(3,o);
    const auto prefix=cap.append(a);
    require(prefix.status==NumericalStatus::max_iterations&&prefix.accepted_rows==2&&prefix.total_rows==2,"no compression prefix");
    const auto p=cap.finish();
    require(p.complete()&&p.accepted_rows==2&&p.svd_factorizations==0,"finalize accepted prefix");
    const auto batch=frequent_directions(a,o);
    require(batch.status==NumericalStatus::max_iterations&&batch.verified_sketch&&batch.accepted_rows==2,"batch explicit partial");
    o.maximum_compressions=1;
    const auto partial=frequent_directions(a,o);
    require(partial.status==NumericalStatus::max_iterations&&partial.verified_sketch&&partial.accepted_rows==4&&partial.svd_factorizations==1,"one compression prefix");
    const auto final=frequent_directions(a.topRows(3),o);
    require(final.complete()&&final.accepted_rows==3&&final.svd_factorizations==1,"reserved final compression");
    // Caller fixed scale and exact accepted prefix.
    o.maximum_compressions=10;o.data_exponent=0;
    Matrix z(3,3);z<<.5,.25,0., 2.,0.,0.,0.,0.,1.;
    FrequentDirectionsAccumulator range(3,o);const auto nr=range.append(z);
    require(nr.status==NumericalStatus::numerical_failure&&nr.accepted_rows==1&&range.finish().accepted_rows==1,"scale prefix");
    FrequentDirectionsAccumulator moved(3,o);auto dest=std::move(moved);
    require(dest.append(Matrix::Zero(2,3)).complete()&&dest.finish().accepted_rows==2,"move ownership");
}
void ranges(){
    FrequentDirectionsOptions o;o.sketch_rows=2;
    Matrix a=Matrix::Zero(4,4);a.diagonal()<<0x1p900,0x1p899,0x1p898,0x1p897;
    const auto high=frequent_directions(a,o);
    require(high.complete()&&high.data_exponent==901,"large data exponent");
    a=Matrix::Zero(4,4);a.diagonal()<<0x1p-900,0x1p-901,0x1p-902,0x1p-903;
    const auto low=frequent_directions(a,o);
    require(low.complete()&&low.data_exponent==-899&&
            (high.sketch.array()==low.sketch.array()).all()&&high.shrinkage_root==low.shrinkage_root,"power scale invariance");
    // In fixed stream units, accepted represented subnormals preserve
    // energy even though naive squaredNorm erases it.
    o.data_exponent=0;Matrix tiny(1,3);tiny<<0x1p-1073,0.,0.;
    auto r=frequent_directions(tiny,o);
    require(r.complete()&&r.scaled_input_norm==0x1p-1073&&r.scaled_sketch_norm==0x1p-1073&&tiny.norm()==0.,"subnormal original energy");
    // A truly tiny discarded diagonal energy cannot vanish merely
    // because its square falls below binary64.
    o.sketch_rows=1;Matrix x=Matrix::Zero(2,2);x(0,0)=1.;x(1,1)=0x1p-600;
    r=frequent_directions(x,o);
    require(r.complete()&&r.scaled_energy_loss_root>0.,"tiny discarded original energy");
    near(r.scaled_energy_loss_root/0x1p-600,1.,1e-13,"tiny discarded root");
    // Batch auto-normalization must not alter a rounded positive datum.
    o.data_exponent.reset();x<<1.,3.*std::numeric_limits<double>::denorm_min(),0.,0.;
    r=frequent_directions(x,o);
    require(!r.complete()&&r.verified_sketch&&r.accepted_rows==0,"rounded nonzero rejected");
    o.data_exponent=0;const auto explicit_scale=frequent_directions(x,o);
    require(explicit_scale.complete()&&explicit_scale.accepted_rows==2&&explicit_scale.svd_factorizations==0&&
            explicit_scale.sketch(0,0)==1.&&explicit_scale.sketch(0,1)==3.*std::numeric_limits<double>::denorm_min(),
            "Explicit power-of-two boundary scale preserves tiny data");
}
bool same_report(const FrequentDirectionsResult&a,const FrequentDirectionsResult&b){
    const auto bits=[](double x,double y){return std::memcmp(&x,&y,sizeof(double))==0;};
    return a.status==b.status&&a.message==b.message&&a.verified_sketch==b.verified_sketch&&
        a.data_exponent==b.data_exponent&&a.columns==b.columns&&a.requested_sketch_rows==b.requested_sketch_rows&&
        a.buffer_capacity==b.buffer_capacity&&a.peak_buffer_rows==b.peak_buffer_rows&&a.accepted_rows==b.accepted_rows&&
        a.svd_factorizations==b.svd_factorizations&&a.compressions==b.compressions&&a.tracked_workspace_entries==b.tracked_workspace_entries&&
        a.sketch.rows()==b.sketch.rows()&&a.sketch.cols()==b.sketch.cols()&&
        (a.sketch.size()==0||std::memcmp(a.sketch.data(),b.sketch.data(),static_cast<std::size_t>(a.sketch.size())*sizeof(double))==0)&&
        bits(a.scaled_input_norm,b.scaled_input_norm)&&bits(a.scaled_sketch_norm,b.scaled_sketch_norm)&&
        bits(a.shrinkage_root,b.shrinkage_root)&&bits(a.covariance_error_upper_root,b.covariance_error_upper_root)&&
        bits(a.covariance_negative_allowance_root,b.covariance_negative_allowance_root)&&bits(a.energy_loss_fraction,b.energy_loss_fraction)&&
        bits(a.scaled_energy_loss_root,b.scaled_energy_loss_root)&&bits(a.scaled_energy_gain_root,b.scaled_energy_gain_root)&&
        bits(a.shrinkage_fraction,b.shrinkage_fraction)&&bits(a.roundoff_fraction,b.roundoff_fraction)&&
        bits(a.maximum_reconstruction_error,b.maximum_reconstruction_error)&&bits(a.maximum_orthogonality_error,b.maximum_orthogonality_error)&&
        bits(a.maximum_conversion_error,b.maximum_conversion_error);
}
void failed_candidate_budget(){
    const double t=std::numeric_limits<double>::denorm_min();
    FrequentDirectionsOptions o;o.sketch_rows=2;o.data_exponent=0;o.maximum_compressions=1;
    Matrix a=Matrix::Zero(4,3);a(0,0)=37.*t;a(1,1)=20.*t;a(2,2)=12.*t;a(3,2)=12.*t;
    const auto expected=frequent_directions(a.topRows(3),o);
    require(expected.complete()&&expected.accepted_rows==3&&expected.svd_factorizations==1&&expected.compressions==1,"Exact independently feasible prefix");
    require(std::abs(expected.sketch(0,0))==35.*t&&std::abs(expected.sketch(1,1))==16.*t&&
            expected.sketch(0,1)==0.&&expected.sketch(0,2)==0.&&expected.sketch(1,0)==0.&&expected.sketch(1,2)==0.&&
            expected.shrinkage_root==12.*t,"Pythagorean exact shrinkage");
    near(expected.energy_loss_fraction,432./1913.,1e-14,"Exact independent prefix covariance trace loss");
    near(expected.shrinkage_fraction,144./1913.,1e-14,"Exact independent prefix threshold");
    for(std::size_t cap:{std::size_t(1),std::size_t(2)}){
        o.maximum_compressions=cap;FrequentDirectionsAccumulator stream(3,o);
        const auto append=stream.append(a);
        require(append.status==NumericalStatus::numerical_failure&&append.accepted_rows==3&&append.total_rows==3,"Failed staged row retained prefix");
        const auto finished=stream.finish(),batch=frequent_directions(a,o);
        require(same_report(finished,stream.finish()),"Failed work finalization remains idempotent");
        require(batch.accepted_rows==3&&batch.svd_factorizations==cap&&batch.peak_buffer_rows==4,"No refunded actual compression attempt");
        if(cap==1){
            require(batch.status==NumericalStatus::max_iterations&&!batch.verified_sketch&&batch.sketch.rows()==0&&batch.compressions==0,"No verified over-budget prefix");
            auto intended=finished;intended.message=append.message+"; finalization failed: "+finished.message;
            require(same_report(batch,intended),"Report both original append and finalization failures without changing data/work/status");
        }else{
            require(finished.complete()&&batch.verified_sketch&&batch.status==NumericalStatus::numerical_failure&&batch.compressions==1&&
                    (batch.sketch.array()==expected.sketch.array()).all(),"Cap2 still finalizes exact accepted prefix");
            auto intended=finished;intended.status=append.status;intended.message=append.message+"; sketch represents accepted prefix";
            require(same_report(batch,intended),"Verified prefix failure message and data unchanged");
        }
    }
    o.sketch_rows=1;o.maximum_compressions=1;
    Matrix b=Matrix::Zero(2,2);b(0,0)=2.*t;b(1,1)=t;
    FrequentDirectionsAccumulator committed(2,o);const auto fail=committed.append(b);
    require(fail.status==NumericalStatus::numerical_failure&&fail.accepted_rows==1,"Actual failed SVD rollback");
    require(committed.append(b.bottomRows(1)).status==NumericalStatus::max_iterations,"Retry cannot use consumed slot");
    const auto final=committed.finish();require(final.complete()&&final.accepted_rows==1&&final.svd_factorizations==1&&final.compressions==0&&final.sketch(0,0)==2.*t,"Earlier small prefix remains available after last attempt");
    b(0,0)=1.;FrequentDirectionsAccumulator unused(2,o);
    require(unused.append(b).status==NumericalStatus::numerical_failure,"Failure before SVD");
    b(1,1)=.5;require(unused.append(b.bottomRows(1)).complete(),"Retry permitted with genuinely unused compression slot");
    const auto retry=unused.finish();require(retry.complete()&&retry.accepted_rows==2&&retry.svd_factorizations==1&&retry.compressions==1,"Pre-SVD rollback/work budget exact");
}
void invalid(){
    FrequentDirectionsOptions o;o.sketch_rows=0;
    bool caught=false;try{FrequentDirectionsAccumulator bad(3,o);}catch(const std::invalid_argument&){caught=true;}require(caught,"invalid row count");
    o.sketch_rows=2;o.maximum_workspace_entries=10;caught=false;
    try{FrequentDirectionsAccumulator bad(3,o);}catch(const std::length_error&){caught=true;}require(caught,"workspace cap");
    o=FrequentDirectionsOptions{};o.sketch_rows=2;FrequentDirectionsAccumulator p(3,o);
    Matrix a=Matrix::Zero(2,3);a(1,0)=std::numeric_limits<double>::quiet_NaN();caught=false;
    try{(void)p.append(a);}catch(const std::invalid_argument&){caught=true;}require(caught&&p.finish().accepted_rows==0,"nonfinite atomic validation");
}
void references(){
    std::mt19937_64 rng(20261230);
    double max_reference=0.,max_negative=0.,max_theory_excess=0.,max_trace_defect=0.;
    std::size_t compressions=0;
    for(int t=0;t<120;++t){
        const Eigen::Index m=7+t%29,d=3+t%9,ell=1+t%d;
        Matrix a(m,d);
        for(Eigen::Index j=0;j<d;++j)for(Eigen::Index i=0;i<m;++i)
            a(i,j)=std::ldexp(static_cast<double>(static_cast<int>(rng()%2049)-1024),-10);
        if(t%3==0)a.row(2).setZero();
        FrequentDirectionsOptions o;o.sketch_rows=ell;o.data_exponent=0;
        const auto r=frequent_directions(a,o);
        require(r.complete(),"random buffered FD");
        const auto ref=independent(a,ell);const Matrix actual=r.sketch.transpose()*r.sketch,expected=ref.transpose()*ref;
        max_reference=std::max(max_reference,(actual-expected).norm()/a.squaredNorm());
        const auto z=verify(a,r,1e-11);
        const double energy=z.input_norm*z.input_norm;
        max_negative=std::max(max_negative,-z.low/energy);
        max_theory_excess=std::max(max_theory_excess,(z.high-r.shrinkage_root*r.shrinkage_root)/energy);
        max_trace_defect=std::max(max_trace_defect,static_cast<double>(ell)*r.shrinkage_fraction-r.energy_loss_fraction);
        compressions+=r.compressions;
        // Exact chunk boundary invariance, no full input retained by accumulator.
        FrequentDirectionsAccumulator stream(d,o);
        for(Eigen::Index i=0;i<m;){
            const auto count=std::min<Eigen::Index>(1+t%5,m-i);
            require(stream.append(a.middleRows(i,count)).complete(),"stream chunks");i+=count;
        }
        const auto b=stream.finish();
        require(b.complete()&&b.tracked_workspace_entries==r.tracked_workspace_entries&&b.svd_factorizations==r.svd_factorizations&&
                (b.sketch.array()==r.sketch.array()).all(),"exact chunk equivalence");
    }
    std::cout<<"120 independent direct Gram + FD comparisons, "<<compressions<<" compressions; max sketch Gram "<<max_reference
             <<", negative covariance fraction "<<max_negative<<", theoretical upper excess "<<max_theory_excess
             <<", trace defect "<<max_trace_defect<<'\n';
    require(max_reference<1e-10&&max_negative<1e-10&&max_theory_excess<1e-10&&max_trace_defect<1e-10,"independent reference");
}
} // namespace
int main(){examples();streaming();ranges();failed_candidate_budget();invalid();references();std::cout<<"Frequent Directions passed\n";}
