#include <control_library/deterministic_subspace_realization.hpp>
#include "../src/subspace_affine_replay.hpp"
#include <cfenv>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace control_library;
namespace {
using Index=Eigen::Index;
void check(bool v,const char* why){if(!v)throw std::runtime_error(why);}
void near(double a,double b,double tolerance,const char* why){
    if(!std::isfinite(a)||std::abs(a-b)>tolerance){std::cerr<<why<<": "<<a<<" vs "<<b<<'\n';throw std::runtime_error(why);}
}
void matrix_near(const Matrix& a,const Matrix& b,double tolerance,const char* why){
    check(a.rows()==b.rows()&&a.cols()==b.cols(),why);
    if(!a.allFinite()||(a-b).stableNorm()>tolerance*std::max(1.,b.stableNorm())){
        std::cerr<<why<<":\n"<<a<<"\nexpected\n"<<b<<'\n';throw std::runtime_error(why);}
}
using ReplayPair=std::pair<double,double>;
using ReplayFixture=std::vector<ReplayPair>;
std::uint64_t replay_bits(double x){
    std::uint64_t bits=0;static_assert(sizeof(bits)==sizeof(x),"binary64 storage");
    std::memcpy(&bits,&x,sizeof(x));return bits;
}
double replay_from_bits(std::uint64_t bits){double x=0.;std::memcpy(&x,&bits,sizeof(x));return x;}
void exact_replay_tests(){
    using Sum=detail::QuadraticCostAccumulator;
    namespace replay=detail::subspace_replay;
    const double eta=std::numeric_limits<double>::denorm_min(),M=std::numeric_limits<double>::max();
    const double inf=std::numeric_limits<double>::infinity();
    // Independently known exact dyadic midpoint and cancellation cases.
    const std::vector<std::pair<ReplayFixture,double>> known={
        {{},0.},{{{0.,-M},{-0.,1.}},0.},
        {{{eta,.5}},0.},{{{eta,-.5}},-0.},{{{eta,.5},{eta,.5}},eta},
        {{{eta,1.},{eta,-.5},{eta,-.5}},0.},
        {{{eta,1.},{eta,.5}},2.*eta},{{{eta,-1.},{eta,-.5}},-2.*eta},
        {{{1.,1.},{1.,0x1p-53}},1.},
        {{{1.+0x1p-52,1.},{1.,0x1p-53}},1.+0x1p-51},
        {{{M,2.},{M,-2.},{M,1.}},M},{{{M,2.}},inf},{{{-M,2.}},-inf},
        {{{M,2.},{M,-2.},{1.,1.}},1.},
        {{{1.,1.},{1.,-1.},{0x1p-100,1.}},0x1p-100},
        {{{1.+0x1p-52,1.-0x1p-52},{-1.,1.}},-0x1p-104},
        {{{1.+0x1p-52,-(1.-0x1p-52)},{1.,1.}},0x1p-104},
        {{{M,1.},{std::nextafter(0x1p970,0.),1.}},M},
        {{{M,1.},{0x1p970,1.}},inf},{{{M,1.},{std::nextafter(0x1p970,inf),1.}},inf},
        {{{eta,std::nextafter(.5,0.)}},0.},{{{eta,std::nextafter(.5,1.)}},eta},
        {{{-eta,std::nextafter(.5,0.)}},-0.},{{{-eta,std::nextafter(.5,1.)}},-eta},
        {{{0x1p-1022,1.},{eta,-.5}},0x1p-1022},
        {{{0x1p-1022,1.},{eta,-std::nextafter(.5,1.)}},std::nextafter(0x1p-1022,0.)},
        {{{eta,eta},{eta,-eta},{eta,.5}},0.},
        {{{M,eta},{M,-eta},{M,2.*eta}},0x1.fffffffffffffp-50}
    };
    std::vector<ReplayFixture> fixtures;
    for(const auto& item:known)fixtures.push_back(item.first);
    fixtures.emplace_back(17,ReplayPair{1.,1.}); // count fallback
    ReplayFixture sparsely_zero(100,ReplayPair{0.,M});sparsely_zero.push_back({1.,1.});fixtures.push_back(sparsely_zero);
    ReplayFixture width(15,ReplayPair{1.,1.});width.emplace_back(0x1p146,1.);fixtures.push_back(width);
    width.back().first=0x1p147;fixtures.push_back(width); // one bit beyond cap
    // Carry across all used limbs, common high subtraction, negative sign,
    // narrow underflow, arbitrary represented full significands and ranges.
    ReplayFixture carry(15,ReplayPair{1.+0x1.ffffffffffffep-1,1.+0x1.ffffffffffffep-1});
    carry.emplace_back(0x1.fffffffffffffp146,0x1.fffffffffffffp0);fixtures.push_back(carry);
    carry.emplace_back(-0x1.fffffffffffffp146,0x1.fffffffffffffp0);fixtures.push_back(carry);
    std::mt19937_64 rng(20261230);
    auto binary=[&](int biased){
        const auto sign=(rng()&std::uint64_t{1})<<63;
        return replay_from_bits(sign|(static_cast<std::uint64_t>(biased)<<52)|(rng()&((std::uint64_t{1}<<52)-1)));
    };
    for(int k=0;k<12000;++k){
        ReplayFixture f;const auto n=1U+static_cast<unsigned>(rng()%24);
        const int center=static_cast<int>(rng()%2047);
        for(unsigned j=0;j<n;++j){
            double a=0.,b=0.;
            switch(k%4){
                case 0:a=binary(std::clamp(center+static_cast<int>(rng()%81)-40,0,2046));b=binary(1010+static_cast<int>(rng()%27));break;
                case 1:a=binary(static_cast<int>(rng()%2047));b=binary(static_cast<int>(rng()%2047));break;
                case 2:a=binary(static_cast<int>(rng()%20));b=binary(static_cast<int>(rng()%80)+950);break;
                default:a=binary(1000+static_cast<int>(rng()%47));b=binary(1000+static_cast<int>(rng()%47));break;
            }
            if(rng()%13==0)a=0.;
            if(rng()%17==0)b=-0.;
            f.emplace_back(a,b);
        }
        if(k%7==0){const auto pair=f.front();f.emplace_back(pair.first,-pair.second);f.emplace_back(pair.first,pair.second);}
        fixtures.push_back(std::move(f));
    }
    struct Restore{int mode{std::fegetround()};~Restore(){std::fesetround(mode);}} restore;
    std::size_t compact_count=0,fallback_count=0,underflow_count=0,negative_zero_count=0;
    for(int mode:{FE_TONEAREST,FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}){
        check(std::fesetround(mode)==0,"Set actual replay rounding mode");
        for(std::size_t i=0;i<fixtures.size();++i){
            const auto& f=fixtures[i];
            auto visit=[&](auto emit){for(const auto& pair:f)if(!emit(pair.first,pair.second))return false;return true;};
            Sum sum;std::size_t n=0;int low=std::numeric_limits<int>::max(),high=std::numeric_limits<int>::min();
            for(auto pair:f)if(pair.first!=0.&&pair.second!=0.){
                const auto a=Sum::split(pair.first),b=Sum::split(pair.second);
                sum.add(a,b,1.,false);const int e=a.exponent+b.exponent;low=std::min(low,e);high=std::max(high,e);++n;
            }
            auto copy=sum;const bool expected_nonzero=copy.finish_scaled().fraction!=0.;const double expected=sum.finish();
            int carry_bits=0;if(n!=0)for(auto z=n-1;z!=0;z>>=1)++carry_bits;
            const bool eligible=n==0||(n<=16&&high-low+106+carry_bits<=256);
            double result=42.;bool exact_nonzero=false,used=false;
            check(replay::reduce(visit,result,exact_nonzero,&used),"Finite exact replay completion");
            if(replay_bits(result)!=replay_bits(expected)||exact_nonzero!=expected_nonzero||used!=eligible){
                std::cerr<<"Exact compact replay mismatch mode "<<mode<<" fixture "<<i<<" bits "<<std::hex
                         <<replay_bits(result)<<" vs "<<replay_bits(expected)<<std::dec<<" compact "<<used<<" expected "<<eligible<<'\n';
                throw std::runtime_error("Exact compact replay parity");
            }
            if(mode==FE_TONEAREST&&i<known.size())check(replay_bits(result)==replay_bits(known[i].second),"Independent exact dyadic replay fixture");
            if(used)++compact_count;else ++fallback_count;
            if(exact_nonzero&&result==0.)++underflow_count;
            if(replay_bits(result)==replay_bits(-0.))++negative_zero_count;
        }
    }
    check(compact_count>0&&fallback_count>0&&underflow_count>0&&negative_zero_count>0,"Exact replay coverage");
    // Defensive exceptional fallback cannot publish a partial result.
    double result=42.;bool nz=true,used=true;
    const auto bad=[&](auto emit){return emit(1.,1.)&&emit(inf,1.);};
    check(!replay::reduce(bad,result,nz,&used)&&result==42.&&nz&&!used,"Nonfinite replay is not a partial result");
    std::cout<<4*fixtures.size()<<" exact replay legacy bit comparisons in all four rounding modes; compact "<<compact_count
             <<", fallback "<<fallback_count<<", nonzero rounded zero "<<underflow_count
             <<", negative zero "<<negative_zero_count<<"; "<<known.size()<<" independent dyadic nearest fixtures\n";
}

Matrix scalar(double v){return Matrix::Constant(1,1,v);}
struct Fixture {DiscreteStateSpace model;Vector x0;Matrix U,Y,held,held_Y;};
// Independent direct recurrence on small exactly dyadic test models.
Matrix record(const DiscreteStateSpace& m,Vector x,const Matrix& u){
    Matrix y(m.C.rows(),u.cols());
    for(Index k=0;k<u.cols();++k){y.col(k)=m.C*x+m.D*u.col(k);if(k+1<u.cols())x=(m.A*x+m.B*u.col(k)).eval();}
    return y;
}
Fixture siso(){
    Fixture f;f.model={scalar(.5),scalar(1.),scalar(2.),scalar(.25),.25};f.x0=Vector::Constant(1,.5);
    f.U.resize(1,8);f.U<<1.,0.,2.,-1.,0.,1.,-2.,1.;f.Y=record(f.model,f.x0,f.U);
    Matrix exact(1,8);exact<<5./4.,5./2.,7./4.,35./8.,5./16.,13./32.,101./64.,-347./128.;check(f.Y==exact,"Exact SISO fixture");
    f.held.resize(1,5);f.held<<0.,1.,-1.,2.,0.;f.held_Y=record(f.model,f.x0,f.held);
    Matrix held(1,5);held<<1.,3./4.,2.,-3./8.,57./16.;
    check(f.held_Y==held,"Independent exact SISO held record");
    return f;
}
Fixture mimo(){
    Fixture f;f.model.A.resize(2,2);f.model.A<<.5,.25,-.25,.75;
    f.model.B.resize(2,2);f.model.B<<1.,.5,.25,-1.;
    f.model.C.resize(2,2);f.model.C<<1.,.5,-.25,1.;
    f.model.D.resize(2,2);f.model.D<<.25,-.5,0.,.125;f.model.sample_time=.125;
    f.x0.resize(2);f.x0<<.5,-.25;
    f.U.resize(2,12);f.U<<1.,0.,2.,-1.,0.,1.,-2.,1.,0.,-1.,2.,0.,
                             0.,1.,-1.,2.,-2.,1.,0.,-1.,2.,0.,1.,-1.;
    f.Y=record(f.model,f.x0,f.U);
    f.held.resize(2,6);f.held<<0.,1.,-2.,0.,1.,-1.,0.,-1.,1.,2.,0.,-1.;
    f.held_Y.resize(2,6);f.held_Y<<3./8.,25./32.,0.,-1255./512.,-1411./2048.,-159./4096.,
                                      -3./8.,-31./64.,247./256.,-103./256.,-10221./4096.,-31069./16384.;
    check(record(f.model,f.x0,f.held)==f.held_Y,"Independent exact MIMO held record");return f;
}
DeterministicSubspaceOptions options(Index n,Index h){DeterministicSubspaceOptions o;o.order=n;o.block_rows=h;return o;}
void empty_model(const DeterministicSubspaceResult& r){check(!r.complete()&&!r.verified_model&&r.model.A.size()==0&&r.model.B.size()==0&&r.model.C.size()==0&&r.model.D.size()==0&&r.initial_state.size()==0,"Incomplete result must not publish model");}
void verified(const DeterministicSubspaceResult& r,const DeterministicSubspaceOptions& o,Index q,Index n,Index l){
    if(!r.complete())std::cerr<<"subspace status "<<static_cast<int>(r.status)<<" "<<r.message<<", ranks "<<r.input_rank<<'/'<<r.projected_rank<<'/'<<r.shift_rank<<'/'<<r.parameter_rank<<'\n';
    check(r.complete()&&r.input_rank==q&&r.projected_rank>=n&&r.shift_rank==n&&r.parameter_rank==l,"Verified full-rank requested model");
    check(r.model.A.rows()==n&&r.model.A.cols()==n&&r.initial_state.size()==n,"Returned model shapes");
    check(r.qr_factorizations==(q?1U:0U)&&r.svd_factorizations==3&&r.tracked_workspace_entries<=o.maximum_workspace_entries,"Actual factorization work");
    check(r.relative_input_null_error<=o.orthogonality_tolerance&&r.basis_orthogonality_error<=o.orthogonality_tolerance&&
          r.relative_projected_tail<=o.relative_projected_tail_tolerance&&r.relative_shift_error<=o.relative_shift_tolerance&&
          r.relative_parameter_fit_error<=o.relative_fit_tolerance&&r.parameter_stationarity<=o.stationarity_tolerance&&
          r.relative_normalized_recurrence_error<=o.relative_fit_tolerance&&r.relative_physical_recurrence_error<=o.relative_fit_tolerance,"Verified actual numerical checks");
}
Matrix markov(const DiscreteStateSpace& m,int lag){if(lag==0)return m.D;Matrix g=m.B;for(int k=1;k<lag;++k)g=(m.A*g).eval();return m.C*g;}
void exact_models(){
    auto f=siso();auto o=options(1,2);
    auto r=deterministic_subspace_realization(f.U,f.Y,f.model.sample_time,o);
    verified(r,o,2,1,3);near(r.model.A(0,0),.5,2e-12,"Scalar eigenvalue invariant");
    near(r.model.sample_time,.25,0.,"Sample period retained");
    for(int k=0;k<=3;++k)matrix_near(markov(r.model,k),markov(f.model,k),2e-12,"Exact SISO Markov invariants");
    matrix_near(record(r.model,r.initial_state,f.held),f.held_Y,2e-12,"Same-initial-state held SISO response");
    f=mimo();o=options(2,2);r=deterministic_subspace_realization(f.U,f.Y,f.model.sample_time,o);
    verified(r,o,4,2,10);check(r.projected_rank==2,"Exact MIMO rank2");
    Matrix c0(2,2),c1(2,2),c2(2,2),c3(2,2);
    c0<<.25,-.5,0.,.125;c1<<9./8.,0.,0.,-9./8.;c2<<17./32.,-7./16.,-13./64.,-7./8.;c3<<11./64.,-35./64.,-65./256.,-77./128.;
    for(const auto& item:std::vector<std::pair<int,Matrix>>{{0,c0},{1,c1},{2,c2},{3,c3}})
        matrix_near(markov(r.model,item.first),item.second,3e-12,"Independent exact MIMO Markov invariants");
    near(r.model.A.trace(),1.25,2e-12,"Trace similarity invariant");
    near(r.model.A(0,0)*r.model.A(1,1)-r.model.A(1,0)*r.model.A(0,1),7./16.,2e-12,"Determinant similarity invariant");
    matrix_near(record(r.model,r.initial_state,f.held),f.held_Y,3e-12,"Same-initial-state held MIMO exact response");
}
void autonomous_and_rank(){
    Matrix y(1,8);for(Index i=0;i<8;++i)y(0,i)=std::scalbn(1.,-static_cast<int>(i))+std::scalbn(1.,-2*static_cast<int>(i));
    auto o=options(2,3);auto r=deterministic_subspace_realization(Matrix(),y,1.,o);
    verified(r,o,0,2,2);check(r.model.B.rows()==2&&r.model.B.cols()==0&&r.model.D.rows()==1&&r.model.D.cols()==0,"Autonomous model has zero-width input matrices");
    near(r.model.A.trace(),.75,2e-12,"Autonomous trace");
    near(r.model.A(0,0)*r.model.A(1,1)-r.model.A(0,1)*r.model.A(1,0),.125,2e-12,"Autonomous determinant");
    matrix_near(record(r.model,r.initial_state,Matrix(0,8)),y,2e-12,"Autonomous deterministic original record");
    auto same=deterministic_subspace_realization(Matrix(0,8),y,1.,o);verified(same,o,0,2,2);
    for(Index i=0;i<8;++i)y(0,i)=std::scalbn(1.,-static_cast<int>(i));
    r=deterministic_subspace_realization(Matrix(),y,1.,o);empty_model(r);check(r.projected_rank==1,"Unexcited autonomous hidden state rejected");
    Matrix u(1,8);u<<1.,0.,-1.,0.,1.,0.,-1.,0.;y<<0.,1.,0.,-1.,0.,1.,0.,-1.;
    o=options(1,2);r=deterministic_subspace_realization(u,y,1.,o);empty_model(r);
    check(r.input_rank==2&&r.projected_rank==0,"Full future-input rank cannot fabricate state rank from projection roundoff");
    u.setOnes();r=deterministic_subspace_realization(u,y,1.,o);empty_model(r);check(r.input_rank==1,"Insufficient input row rank");
    auto f=mimo();o=options(1,2);r=deterministic_subspace_realization(f.U,f.Y,1.,o);empty_model(r);check(r.projected_rank==2,"Default exact-order policy rejects wrong lower order");
}
void approximate_policy(){
    auto f=siso();f.Y(0,0)+=0x1p-20;auto o=options(1,2);
    auto r=deterministic_subspace_realization(f.U,f.Y,1.,o);empty_model(r);check(r.projected_rank==2,"Default deterministic order rejects genuinely extra projected direction");
    o.allow_approximate_order=true;o.relative_projected_tail_tolerance=1e-3;o.relative_shift_tolerance=1e-3;o.relative_fit_tolerance=1e-3;
    r=deterministic_subspace_realization(f.U,f.Y,1.,o);verified(r,o,2,1,3);check(r.projected_rank==2,"Explicit approximate truncation records actual rank");
    o.relative_projected_tail_tolerance=1e-13;r=deterministic_subspace_realization(f.U,f.Y,1.,o);empty_model(r);
    check(r.status==NumericalStatus::tolerance_not_met&&r.relative_projected_tail>o.relative_projected_tail_tolerance,"No arbitrary truncation past actual tail budget");
}
void scales(){
    auto f=siso();auto o=options(1,2);const Matrix u=f.U*0x1p500,y=f.Y*0x1p-400;
    auto r=deterministic_subspace_realization(u,y,1.,o);verified(r,o,2,1,3);
    for(int k=0;k<=3;++k)near(std::scalbn(markov(r.model,k)(0,0),900),markov(f.model,k)(0,0),3e-12,"Original-unit recoding Markov invariant");
    matrix_near(record(r.model,r.initial_state,f.held*0x1p500)*0x1p400,f.held_Y,3e-12,"Original physical recoding held response");
    r=deterministic_subspace_realization(f.U*0x1p-600,f.Y*0x1p600,1.,o);empty_model(r);
    check(r.status==NumericalStatus::numerical_failure&&r.parameter_rank==3&&r.svd_factorizations==3,"Unrepresentable physical direct feedthrough must not publish a model");
    Matrix lost=f.U;lost(0,0)=0x1p900;lost(0,1)=0x1p-900;
    r=deterministic_subspace_realization(lost,f.Y,1.,o);empty_model(r);check(r.qr_factorizations==0&&r.svd_factorizations==0,"Exact input unit loss detected before work");
    lost=f.Y;lost(0,0)=0x1p900;lost(0,1)=0x1p-900;
    r=deterministic_subspace_realization(f.U,lost,1.,o);empty_model(r);check(r.qr_factorizations==0&&r.svd_factorizations==0,"Exact output unit loss detected before work");
    // A nonzero subnormal can round to a different *nonzero* value in
    // channel normalization. Exact round-trip, not merely nonzero, is required.
    const double eta=std::numeric_limits<double>::denorm_min();
    lost=f.U;lost(0,0)=1.;lost(0,1)=3.*eta;
    r=deterministic_subspace_realization(lost,f.Y,1.,o);empty_model(r);check(r.qr_factorizations==0&&r.svd_factorizations==0,"Nonzero subnormal input unit rounding detected");
    lost=f.Y;lost(0,0)=2.;lost(0,1)=eta;
    r=deterministic_subspace_realization(f.U,lost,1.,o);empty_model(r);check(r.qr_factorizations==0&&r.svd_factorizations==0,"Minsub original output loss detected");
}
void stable_long_record(){
    // The generated initial-state map A^k decays below minsub, even
    // though nonzero original input/output samples and the actual forced
    // record stay in ordinary range. In the exact affine replay, two
    // half-minsub terms would sum to minsub before materialization; only
    // an actually nonzero sum rounding to zero counts as natural underflow.
    const DiscreteStateSpace truth{scalar(.125),scalar(.5),scalar(1.),scalar(.25),1.};
    const Vector initial=Vector::Constant(1,.5);Matrix U(1,768);std::mt19937_64 gen(20261230);
    for(Index k=0;k<U.cols();++k)U(0,k)=std::ldexp(double(int(gen()%33)-16),-3);
    const Matrix Y=record(truth,initial,U);const auto o=options(1,3);
    const auto r=deterministic_subspace_realization(U,Y,1.,o);verified(r,o,3,1,3);
    check(r.rounded_affine_to_zero>0&&r.rounded_affine_to_zero<=r.exact_affine_replays,
          "Healthy long stable record counts natural computed underflow without dropping original data");
    for(int lag=0;lag<=4;++lag)matrix_near(markov(r.model,lag),markov(truth,lag),1e-10,"Long stable exact Markov invariant");
}
template<class F> void invalid(F fn,const char* why){try{fn();}catch(const std::invalid_argument&){return;}throw std::runtime_error(why);}
template<class F> void length(F fn,const char* why){try{fn();}catch(const std::length_error&){return;}throw std::runtime_error(why);}
void limits(){
    const auto f=siso();auto o=options(1,2);
    for(std::size_t cap=0;cap<4;++cap){o.maximum_factorizations=cap;const auto r=deterministic_subspace_realization(f.U,f.Y,1.,o);empty_model(r);
        check(r.status==NumericalStatus::max_iterations&&r.qr_factorizations+r.svd_factorizations==cap,"Actual factor budget prefix");}
    o=options(1,2);o.maximum_workspace_entries=1;length([&]{(void)deterministic_subspace_realization(f.U,f.Y,1.,o);},"Workspace cap refusal");
    o=options(1,2);invalid([&]{(void)deterministic_subspace_realization(f.U,f.Y,0.,o);},"Positive sample period");
    invalid([&]{(void)deterministic_subspace_realization(Matrix(1,7),f.Y,1.,o);},"Input column mismatch");
    invalid([&]{(void)deterministic_subspace_realization(f.U,Matrix(0,8),1.,o);},"No outputs");
    auto bad=f.Y;bad(0,2)=std::numeric_limits<double>::quiet_NaN();invalid([&]{(void)deterministic_subspace_realization(f.U,bad,1.,o);},"Missing output disallowed");
    o.order=2;invalid([&]{(void)deterministic_subspace_realization(f.U,f.Y,1.,o);},"Shift horizon too short for order");
    o.order=1;o.block_rows=8;invalid([&]{(void)deterministic_subspace_realization(f.U,f.Y,1.,o);},"Insufficient Hankel columns");
    o=options(1,2);o.relative_rank_tolerance=0.;invalid([&]{(void)deterministic_subspace_realization(f.U,f.Y,1.,o);},"Invalid rank cutoff");
}
void family(){
    // Independently generated benign stable 2x2 records, varying dyadic
    // initial states, two inputs and full direct feedthrough. None uses the
    // implementation's projection or fitted state coordinates as reference.
    std::mt19937_64 rng(20261230);double markov_error=0.,held_error=0.;
    for(int case_id=0;case_id<32;++case_id){
        auto f=mimo();f.model.A(0,1)=std::ldexp(double(1+case_id%4),-4);
        f.x0(0)=std::ldexp(double(int(rng()%17)-8),-3);f.x0(1)=std::ldexp(double(int(rng()%17)-8),-3);
        f.U.resize(2,24);for(Index j=0;j<f.U.cols();++j)for(Index i=0;i<2;++i)f.U(i,j)=std::ldexp(double(int(rng()%17)-8),-2);
        f.Y=record(f.model,f.x0,f.U);f.held_Y=record(f.model,f.x0,f.held);
        const auto o=options(2,3);const auto r=deterministic_subspace_realization(f.U,f.Y,1.,o);verified(r,o,6,2,10);
        for(int lag=0;lag<=4;++lag){const Matrix ref=markov(f.model,lag),got=markov(r.model,lag);
            markov_error=std::max(markov_error,(got-ref).stableNorm()/std::max(1.,ref.stableNorm()));}
        held_error=std::max(held_error,(record(r.model,r.initial_state,f.held)-f.held_Y).stableNorm()/std::max(1.,f.held_Y.stableNorm()));
    }
    check(markov_error<1e-9&&held_error<1e-9,"32 independent deterministic model/held references");
    std::cout<<"32 independently generated deterministic models; max Markov relative "<<markov_error<<", held same-initial relative "<<held_error<<'\n';
}
}
int main(){exact_replay_tests();exact_models();autonomous_and_rank();approximate_policy();scales();stable_long_record();limits();family();std::cout<<"Deterministic subspace realization tests passed\n";}
