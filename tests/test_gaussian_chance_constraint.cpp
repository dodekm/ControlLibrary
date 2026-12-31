#include <control_library/gaussian_chance_constraint.hpp>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
using namespace control_library;
namespace {
unsigned controls=0;
void check(bool v,const char* why){++controls;if(!v){std::fprintf(stderr,"Gaussian chance bound: %s\n",why);std::abort();}}
std::uint64_t raw(double v){std::uint64_t b{};std::memcpy(&b,&v,sizeof(b));return b;}
template<class E,class Fun>void rejects(Fun f,const char* why){bool ok=false;try{f();}catch(const E&){ok=true;}catch(...){}check(ok,why);}
struct Row{double b,v,k,mean;bool finite,exact;std::size_t steps,comparisons;};
void test(const Row& r){
 const double max=std::numeric_limits<double>::max(),inf=std::numeric_limits<double>::infinity();
 const auto x=gaussian_upper_chance_mean_bound(r.b,r.v,r.k);
 check(x.complete()==r.finite&&x.status==(r.finite?GaussianChanceBoundStatus::finite_mean_bound:GaussianChanceBoundStatus::no_finite_mean),"finite-domain status");
 check(x.exact_boundary==r.exact,"exact real equality flag");
 check(x.lattice_midpoints==r.steps&&x.comparisons==r.comparisons&&x.lattice_midpoints<=64&&x.comparisons<=67,"bounded lattice work equals source model");
 if(!r.finite){
  check(std::isnan(x.maximum_mean),"no finite bound must not publish spurious mean");
  check(!gaussian_upper_chance_feasible(-max,r.b,r.v,r.k),"no finite mean first witness");
  check(!gaussian_upper_chance_feasible(max,r.b,r.v,r.k),"no finite mean last witness");
 }else{
  check(raw(x.maximum_mean)==raw(r.mean),"exact inward finite-lattice bound");
  check(gaussian_upper_chance_feasible(x.maximum_mean,r.b,r.v,r.k),"maximum mean admissible");
  check(x.maximum_mean==max||!gaussian_upper_chance_feasible(std::nextafter(x.maximum_mean,inf),r.b,r.v,r.k),"next finite lattice value violates");
  check(x.maximum_mean==-max||gaussian_upper_chance_feasible(std::nextafter(x.maximum_mean,-inf),r.b,r.v,r.k),"preceding finite lattice value remains feasible");
 }
}
void seeded(){
 const Row rows[]={
  {0x1.4000000000000p+6,0x1.0000000000000p+2,0x1.0000000000000p+1,0x1.3000000000000p+6,true,true,64,67}, // ordinary
  {-0x0.0p+0,0x0.0p+0,0x1.fffffffffffffp+1023,0x0.0p+0,true,true,0,0}, // zero_variance_negative_zero
  {-0x1.0000000000000p+3,0x1.fffffffffffffp+1023,0x0.0p+0,-0x1.0000000000000p+3,true,true,0,0}, // zero_quantile
  {-0x0.0p+0,0x1.fffffffffffffp+1023,-0x0.0p+0,0x0.0p+0,true,true,0,0}, // zero_quantile_negative_zero
  {0x1.fffffffffffffp+1023,0x0.0p+0,0x0.0p+0,0x1.fffffffffffffp+1023,true,true,0,0}, // deterministic_max
  {0x1.0000000000000p+1,0x1.0000000000000p+1,0x1.0000000000000p+0,0x1.2bec333018866p-1,true,false,64,67}, // irrational_positive
  {-0x1.0000000000000p+1,0x1.0000000000000p+1,0x1.0000000000000p+0,-0x1.b504f333f9de7p+1,true,false,62,65}, // irrational_negative
  {0x0.0p+0,0x0.0000000000001p-1022,0x0.0000000000001p-1022,-0x0.0000000000001p-1022,true,false,63,66}, // underflow_positive_margin
  {0x0.0000000000001p-1022,0x0.0000000000001p-1022,0x0.0000000000001p-1022,0x0.0p+0,true,false,63,66}, // underflow_margin_positive_limit
  {-0x0.0000000000001p-1022,0x0.0000000000001p-1022,0x0.0000000000001p-1022,-0x0.0000000000002p-1022,true,false,63,66}, // smallest_negative_limit
  {-0x1.fffffffffffffp+1023,0x0.0000000000001p-1022,0x0.0000000000001p-1022,std::numeric_limits<double>::quiet_NaN(),false,false,0,1}, // strict_below_negative_max
  {0x1.fffffffffffffp+1023,0x1.0000000000000p+0,0x1.fffffffffffffp+1023,0x0.0p+0,true,true,1,4}, // cancellation_max
  {0x1.fffffffffffffp+1023,0x1.0000000000000p+2,0x1.fffffffffffffp+1023,-0x1.fffffffffffffp+1023,true,true,0,3}, // exact_minimum
  {0x1.fffffffffffffp+1023,0x1.0000000000001p+2,0x1.fffffffffffffp+1023,std::numeric_limits<double>::quiet_NaN(),false,false,0,1}, // over_minimum
  {0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1,0x1.fffffffffffffp+1023,-0x1.fffffffffffffp+1023,true,false,63,66}, // below_extreme_margin
  {0x0.0p+0,0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023,std::numeric_limits<double>::quiet_NaN(),false,false,0,1}, // supermax_margin
  {0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023,0x0.0000000000001p-1022,0x1.ffffffffffffep+1023,true,false,64,67}, // max_tiny_quantile
  {0x1.fffffffffffffp+1023,0x0.0000000000001p-1022,0x1.fffffffffffffp+1023,0x1.ffffffffffffep+1023,true,false,64,67}, // max_tiny_variance
  {0x0.0p+0,0x0.0000000000001p-1022,0x1.fffffffffffffp+1023,-0x1.fffffffffffffp+486,true,true,63,66}, // minsubvariance_scaled
  {0x0.0p+0,0x1.0000000000000p-1022,0x1.fffffffffffffp+1023,-0x1.fffffffffffffp+512,true,true,63,66}, // normal_minvar_scaled
  {0x0.0p+0,0x1.fffffffffffffp+1023,0x1.0000000000000p+0,-0x1.0000000000000p+512,true,false,63,66}, // max_variance
  {0x1.0000000000000p+0,0x1.0000000000000p+0,0x1.0000000000000p+0,0x0.0p+0,true,true,64,67}, // zero_bound_exact
  {-0x1.0000000000000p+0,0x1.0000000000000p+2,0x1.0000000000000p+1,-0x1.4000000000000p+2,true,true,12,15}, // negative_exact
  {0x0.0p+0,0x1.0000000000000p+0,0x0.0000000000001p-1022,-0x0.0000000000001p-1022,true,true,63,66}, // subnormal_exact
  {0x0.0000000000002p-1022,0x1.0000000000000p+0,0x0.0000000000001p-1022,0x0.0000000000001p-1022,true,true,63,66}, // tiny_positive_limit
  {-0x0.0000000000002p-1022,0x1.0000000000000p+0,0x0.0000000000001p-1022,-0x0.0000000000003p-1022,true,true,63,66}, // tiny_negative_limit
  {0x1.0000000000000p+0,0x1.0000000000000p+0,0x1.0000000000000p-54,0x1.fffffffffffffp-1,true,false,64,67}, // one_half_ulp_margin
  {-0x1.0000000000000p+0,0x0.0000000000001p-1022,0x0.0000000000001p-1022,-0x1.0000000000001p+0,true,false,62,65}, // negative_tiny_margin
  {0x1.0000000000000p+5,0x1.0000000000000p-2,0x1.0000000000000p+3,0x1.c000000000000p+4,true,true,63,66}, // quantile_pow2_variance_pow2
  {0x1.fffffffffffffp+1023,0x1.0000000000000p+0,0x1.0000000000000p+0,0x1.ffffffffffffep+1023,true,false,64,67}, // small_margin_large_limit
  {-0x1.0000000000000p-1022,0x0.0000000000001p-1022,0x0.0000000000001p-1022,-0x1.0000000000001p-1022,true,false,63,66}, // negative_normal_limit
  {0x1.0000000000000p-1022,0x0.0000000000001p-1022,0x0.0000000000001p-1022,0x0.fffffffffffffp-1022,true,false,63,66}, // positive_normal_limit
  {-0x1.0000000000000p+0,0x1.0000000000000p+2,0x1.fffffffffffffp+1023,std::numeric_limits<double>::quiet_NaN(),false,false,0,1}, // negative_limit_supermax
  {0x0.0p+0,0x1.0000000000000p+0,0x0.0p+0,0x0.0p+0,true,true,0,0}, // positive_zero_k
  {-0x1.6b1d55f03650bp+177,0x0.0p+0,0x0.0p+0,-0x1.6b1d55f03650bp+177,true,true,0,0}, // raw_0
  {-0x1.2e3bffb6b2af4p+511,0x1.91f5e64da7e4ap+511,0x1.5ff401d2f1213p+1023,std::numeric_limits<double>::quiet_NaN(),false,false,0,1}, // raw_1
  {-0x1.3bee8e859b823p+512,0x1.75cd5402e0b78p+1,0x1.dc7f8f4961bb7p+1,-0x1.3bee8e859b824p+512,true,false,61,64}, // raw_2
  {0x1.9e1a76411a3f7p+1,0x1.d3effe1c60311p+0,0x1.dc908fb3839bdp+512,-0x1.4227dad9a3cb0p+513,true,false,64,67}, // raw_3
  {-0x1.f53a32e5bb8a6p+512,0x1.e1848116e4c24p+1022,0x1.d59b0ba370156p-1022,-0x1.f53a32e5bb8a7p+512,true,false,61,64}, // raw_4
  {0x1.c436c15e4ed1bp-1,0x1.d741105bcf672p+177,0x1.04ccb9effb994p-511,0x1.c436c15e4ed1ap-1,true,false,64,67}, // raw_5
  {-0x1.e29a9f8d6dd6cp-1014,0x1.a1f8e6745df2fp-511,0x1.50ef2092d0ef6p+511,-0x1.306d68a8550c8p+256,true,false,63,66}, // raw_6
  {-0x1.86a51912d20b0p-511,0x1.545162ee12219p+1023,0x1.55e56396f454dp+777,std::numeric_limits<double>::quiet_NaN(),false,false,0,1}, // raw_7
  {0x1.dbbe0fa24bd2cp+1,0x1.ed38885c1829bp-1014,0x1.59482bf0c7d17p-512,0x1.dbbe0fa24bd2bp+1,true,false,64,67}, // raw_8
  {-0x1.efaa7d9163346p+777,0x1.709c2db4d940dp-1,0x1.6be073d7d80a7p-1021,-0x1.efaa7d9163347p+777,true,false,60,63}, // raw_9
  {-0x1.f185507165a93p+1,0x1.dba43cc8c43b2p-256,0x1.6a948d1d22246p+777,-0x1.ee396b4be7861p+649,true,false,62,65}, // raw_10
  {0x1.85e03d5e02962p-512,0x1.a74403a9bbc3fp+1022,0x1.90db209990bd6p-1014,-0x1.01565c997b655p-502,true,false,63,66}, // raw_11
  {0x1.14cd66b95f50dp-1,0x1.d172ddec109bbp+0,0x1.b3280127350d9p+1023,std::numeric_limits<double>::quiet_NaN(),false,false,0,1}, // raw_12
  {0x1.1ebaad64dc6adp+511,0x1.26559087dcb5ep+177,0x1.ef8c64c394b82p+1023,std::numeric_limits<double>::quiet_NaN(),false,false,0,1}, // raw_13
  {0x1.dd09668f6a6f5p-256,0x0.f6e35c8516e5dp-1022,0x1.ae052394beca9p+1022,-0x1.a64c3ec5075c2p+511,true,false,64,67}, // raw_14
  {-0x1.298df92ddb5d4p+511,0x0.147566bcc8309p-1022,0x1.18b92858bcc1dp+1022,-0x1.78e9e2e5f8175p+511,true,false,61,64}, // raw_15
  {-0x0.06e6d116b459fp-1022,0x1.1092d8bf0b1c5p+177,0x1.c32647ae14f28p-512,-0x1.492cea6efa49cp-423,true,false,63,66}, // raw_16
  {-0x1.4e02e3b584913p-512,0x1.9ddb347153c2ep-256,0x1.b45ca6aee336bp+1023,-0x1.1568e1b2f3638p+896,true,false,63,66}, // raw_17
  {0x1.0d11b48b02b65p+777,0x0.ee95cd1bdec12p-1022,0x1.a09e28f7fb346p-256,0x1.0d11b48b02b64p+777,true,false,64,67}, // raw_18
  {0x1.3232fbfc5a197p-511,0x1.d1b8b08c5f27dp+1023,0x1.f0986de89f610p-512,-0x1.d99ef2e757f0ep+0,true,false,63,66}, // raw_19
  {0x1.77d0b306aa021p-512,0x1.70b88fc4346d3p-511,0x1.68bbf76082bb4p+0,-0x1.32207344bce29p-255,true,false,64,67}, // raw_20
  {-0x1.3d7dcfc07244bp-1014,0x1.8baf42682ad3dp+0,0x1.e5edba2369160p+777,-0x1.2e100c2c166a7p+778,true,false,63,66}, // raw_21
  {-0x1.7c64c550a9f75p-1014,0x1.4742087e00374p+1023,0x1.4d5d481dd009ep-256,-0x1.0a850af0afad3p+256,true,false,63,66}, // raw_22
  {0x1.663611463c23bp-1021,0x1.fab8ec06b211dp+1022,0x1.b523624f562aap+512,std::numeric_limits<double>::quiet_NaN(),false,false,0,1}, // raw_23
  {-0x1.ffae5d5076231p-511,0x1.b8d5090f3e2a1p-511,0x1.b10de1b67ee8cp-256,-0x1.c8c19c11a5c07p-510,true,false,63,66}, // raw_24
  {0x1.4c6c8442a7bb4p+512,0x1.6ed75c412b67cp+177,0x1.b33af35b4687cp-1014,0x1.4c6c8442a7bb3p+512,true,false,64,67}, // raw_25
  {-0x1.7b97c73337d35p+1023,0x1.9e19560592830p+1,0x1.481b2d89ee377p-1,-0x1.7b97c73337d36p+1023,true,false,52,55}, // raw_26
  {0x1.4817da9eeaf53p+1022,0x1.414f8d5158813p+1023,0x1.4b01f1f0101e1p+511,-0x1.88b17253157e4p+1021,true,false,64,67}, // raw_27
  {-0x1.e4c715d6b06dcp+0,0x1.cfb2623b48698p-1022,0x1.1f0303855c177p-1014,-0x1.e4c715d6b06ddp+0,true,false,62,65}, // raw_28
  {-0x1.45eb596f64f86p-1,0x1.599ed21b353ccp-512,0x1.13586e22934dcp+1022,-0x1.3fee923f5d6e5p+766,true,false,62,65}, // raw_29
  {-0x1.1c6ee07e38e46p+1022,0x1.d706ba276c0b0p-1,0x1.fffca038f9709p+177,-0x1.1c6ee07e38e47p+1022,true,false,53,56}, // raw_30
  {0x1.fc023a988a23bp-511,0x0.0p+0,0x1.8524149a08073p-1022,0x1.fc023a988a23bp-511,true,true,0,0}, // raw_31
  {-0x1.a022fc138d777p+512,0x1.dc68b0d9bdbd9p+1,0x1.13c463020e7eap-1014,-0x1.a022fc138d778p+512,true,false,61,64}, // raw_32
  {0x1.799eb57c45839p-1021,0x1.7c5722dbef136p-1,0x1.c9449569df8c1p+777,-0x1.8a1d34997a319p+777,true,false,63,66}, // raw_33
  {0x1.4cd0c20845d0bp-1014,0x1.ed35988361a73p-1014,0x1.f9dd586e5e703p+511,-0x1.5f1337c99b751p+5,true,false,63,66}, // raw_34
  {0x1.7e9d4cd05869bp-1,0x1.05b650664a026p+0,0x1.624dbaa2cee6cp-1021,0x1.7e9d4cd05869ap-1,true,false,64,67}, // raw_35
  {0x1.2cf886c5ac0aap+1022,0x1.d17cc37e9c822p+1022,0x1.50460c4ce65b9p-1,0x1.2cf886c5ac0a9p+1022,true,false,64,67}, // raw_36
  {-0x1.bb261024e2ed4p+1023,0x1.380c6baafc97ap-512,0x0.0p+0,-0x1.bb261024e2ed4p+1023,true,true,0,0}, // raw_37
  {0x1.ffd09e031a0dep+177,0x1.97dac93879a65p+1022,0x1.7dac736648fb7p-1,-0x1.e1c0e56f19ac2p+510,true,false,64,67}, // raw_38
  {-0x1.f211f6e60f49cp-1,0x1.9ebbc4af78555p-512,0x1.b989f2cc02846p+777,-0x1.18ff8850ba805p+522,true,false,62,65}, // raw_39
  {-0x1.3186a79c27213p-1014,0x1.0bed80240a889p-1022,0x1.81bc0ed56eedcp-1021,-0x1.3186a79c27214p-1014,true,false,63,66}, // raw_40
  {-0x1.6f9f02fb4fc5ep-511,0x0.6b0ad7cc4d01fp-1022,0x1.9c35e0ed50a03p-1,-0x1.f4e544955ed04p-511,true,false,63,66}, // raw_41
  {0x1.613797334168dp+1023,0x1.dd501dc169b30p+512,0x1.3545e96a77d47p-1,0x1.613797334168cp+1023,true,false,64,67}, // raw_42
  {0x1.8d4c793034923p+511,0x1.04c87d383b4c2p+1,0x1.ade67e5c5e0ecp+511,-0x1.b0a6bb8f44c58p+510,true,false,64,67}, // raw_43
  {-0x1.438786b66f393p+777,0x1.702e864722515p-512,0x1.40320af1d4729p-512,-0x1.438786b66f394p+777,true,false,60,63}, // raw_44
  {0x1.fb7c9304f877dp+511,0x1.aa031202a3f71p-1014,0x1.4c13b47957414p-1,0x1.fb7c9304f877cp+511,true,false,64,67}, // raw_45
  {0x1.6fe8f356bf068p-1022,0x0.ff905eadbf0f7p-1022,0x1.3da4112c467f6p-1,-0x1.3d5ec8770f94cp-512,true,false,63,66}, // raw_46
  {0x1.299c227836c4fp+511,0x1.221215a1c0226p+1,0x1.66d15ed42151cp-1021,0x1.299c227836c4ep+511,true,false,64,67}, // raw_47
  {0x1.a55f3845f08dfp+777,0x1.616274551b3ddp+777,0x0.7a9f899f408dfp-1022,0x1.a55f3845f08dep+777,true,false,64,67}, // raw_48
  {0x0.7cf329c85bf4fp-1022,0x1.a91ecf4cfa887p-511,0x1.c48777591428bp-256,-0x1.9c59f9929a7e9p-511,true,false,63,66}, // raw_49
  {-0x0.9d0b1ef5ea184p-1022,0x1.932a730704bf3p+777,0x1.c05de1c34ff2fp-1014,-0x1.8dde7f7473b16p-625,true,false,63,66}, // raw_50
  {0x1.241229ecbfb29p-1022,0x1.e618abdecaa06p-256,0x1.67237f0d40761p-1,-0x1.eee24a08cca3cp-129,true,false,63,66}, // raw_51
  {-0x1.4f1e9b53045c7p-1021,0x1.adbb1127b0e12p+777,0x1.131b18f716fd4p-1021,-0x1.f812927ea6cffp-633,true,false,63,66}, // raw_52
  {-0x1.9dd90882565f3p-1,0x1.ece19c5a21a69p-511,0x1.bf0fa5dd584bap+777,-0x1.b6a282d1d806bp+522,true,false,62,65}, // raw_53
  {-0x0.c41814c4d76ddp-1022,0x1.90dfb7b1530a2p+1023,0x1.0ec233120102ap-256,-0x1.df2920bd0f8c1p+255,true,false,63,66}, // raw_54
  {0x0.4bf0e883078f4p-1022,0x1.39579703a2150p+1022,0x1.fac23d10eb697p-1014,-0x1.1853029140327p-502,true,false,63,66}, // raw_55
  {-0x1.606c5787f7f54p+1,0x1.04c2f919b27e4p-1021,0x1.6a9d936db7bc8p-511,-0x1.606c5787f7f55p+1,true,false,62,65}, // raw_56
  {0x1.b0c2b44525d58p-256,0x1.a7fee6be47026p-511,0x1.60e351d35a8a1p-1,0x1.be8464d20993bp-258,true,false,63,66}, // raw_57
  {0x1.fd3c0959cd3a3p+177,0x1.5822dce68a191p+777,0x1.3ce8954c6119dp+177,-0x1.03d09fae60586p+566,true,false,64,67}, // raw_58
  {0x1.3c213c580dc3bp+1,0x1.4f3d0c2839e12p-1021,0x1.0ff44c33535d6p+177,0x1.3c213c580dc3ap+1,true,false,64,67}, // raw_59
  {-0x1.7d288a95f07b0p-1021,0x1.ef90ee259b74cp-1,0x1.c454ac245c6f7p+512,-0x1.bd03214e40847p+512,true,false,63,66}, // raw_60
  {0x1.10c6d69a52be2p-256,0x1.0a845182327b7p-1022,0x1.fd26cbc1b5a66p-256,0x1.10c6d69a52be1p-256,true,false,64,67}, // raw_61
  {-0x1.70eae44e57c4bp-256,0x0.0p+0,0x1.c41d552854ce3p+512,-0x1.70eae44e57c4bp-256,true,true,0,0}, // raw_62
  {-0x1.b1c45c976b886p+177,0x1.a8dee7cc342cep+1022,0x1.54f446d103726p-256,-0x1.b73e1c4c6519bp+255,true,false,61,64}, // raw_63
  {-0x1.cc95c0525664cp+0,0x1.0c234c57b3b30p-512,0x1.bd54a89d19924p+777,-0x1.c7c40be14fb9ep+521,true,false,62,65}, // raw_64
  {0x1.cf691f5d5dc54p-1,0x0.0fb1561d380eap-1022,0x1.f84b968ff07c7p-256,0x1.cf691f5d5dc53p-1,true,false,64,67}, // raw_65
  {0x1.168caae8e02a2p+0,0x1.dec0f5241c5ddp+0,0x1.973fde5339802p+177,-0x1.167663d574864p+178,true,false,64,67}, // raw_66
  {0x1.7a2e027b65bf8p+1,0x1.363c9a97e439ap+177,0x1.c5efb51ee4f18p+1,-0x1.6159e9b0f8ddbp+90,true,false,64,67}, // raw_67
  {0x1.995459a3efc38p+1022,0x1.15836fba443fbp+0,0x1.d261af9afe719p+177,0x1.995459a3efc37p+1022,true,false,64,67}, // raw_68
  {-0x1.8434688c77c7fp+512,0x1.bee83ad058272p-256,0x1.9e6d0fa859d3dp+777,-0x1.11c852035803ep+650,true,false,61,64}, // raw_69
  {-0x1.a836725898964p+177,0x1.461702930d927p-512,0x1.7a1f758a4f045p-1,-0x1.a836725898965p+177,true,false,62,65}, // raw_70
  {0x1.586373d7d5ed0p-256,0x1.a6478b2c1f00ap+1023,0x1.25598c23de724p+0,-0x1.0a690088cab35p+512,true,false,64,67}, // raw_71
  {0x1.45310ab58f4bbp+511,0x1.3ebb4090ab2fdp-256,0x0.0d185b95835e2p-1022,0x1.45310ab58f4bap+511,true,false,64,67}, // raw_72
  {0x1.2e16062d93e86p-256,0x1.05e920a5d5439p+0,0x0.f8efd9778b909p-1022,0x1.2e16062d93e85p-256,true,false,64,67}, // raw_73
  {-0x1.37f59c1915770p+177,0x1.63753584f3279p+512,0x0.0p+0,-0x1.37f59c1915770p+177,true,true,0,0}, // raw_74
  {0x1.0080047d743f6p+1023,0x1.68591714c000fp+1023,0x1.f9d193b976244p-1021,0x1.0080047d743f5p+1023,true,false,64,67}, // raw_75
  {-0x1.8058d582e6cd9p+777,0x1.317f91dd94d58p+177,0x1.fa926e33ffc94p-511,-0x1.8058d582e6cdap+777,true,false,60,63}, // raw_76
  {-0x1.92c5ccbaec421p-1,0x1.7ebf354c60debp-1014,0x1.27365a5971b7bp+511,-0x1.758e56190c03dp+4,true,false,62,65}, // raw_77
  {0x1.5ec0edf6c0768p-256,0x1.f2cc2133d1c59p+777,0x1.e561895831d00p+1023,std::numeric_limits<double>::quiet_NaN(),false,false,0,1}, // raw_78
  {-0x1.790b53099b324p+0,0x1.ddd8adc25ce96p+511,0x1.da1d90bc7fc81p-1021,-0x1.790b53099b325p+0,true,false,62,65}, // raw_79
  {-0x1.05481598c28b8p-1,0x0.b90516509cd82p-1022,0x1.3bfa5d678ebb0p-256,-0x1.05481598c28b9p-1,true,false,63,66}, // raw_80
  {-0x1.f1cee089d2a04p-1021,0x0.ee9be178c8050p-1022,0x1.55112c1503e4dp+1022,-0x1.49474071e6217p+511,true,false,63,66}, // raw_81
  {0x1.64b3a73321e49p+511,0x1.843f49e3bfce8p-256,0x0.8929ff678587fp-1022,0x1.64b3a73321e48p+511,true,false,64,67}, // raw_82
  {0x1.ee8760ebaa2b4p-512,0x0.02b85c44d60f2p-1022,0x1.a178f11feee00p-1,0x1.c37ed91eb6d06p-512,true,false,63,66}, // raw_83
  {0x1.05a7bd53c609ep+777,0x1.a770e4b992ffdp+1,0x1.e23c5771e0043p+177,0x1.05a7bd53c609dp+777,true,false,64,67}, // raw_84
  {0x1.94b636bb52629p+512,0x1.120e45f41f765p+512,0x1.99b6bd36a5085p+1023,std::numeric_limits<double>::quiet_NaN(),false,false,0,1}, // raw_85
  {0x1.85e296cbed401p-1,0x1.5e0f5d91d7397p+777,0x1.ef98eb889f6dcp-1,-0x1.99cb2e0ed82b2p+388,true,false,64,67}, // raw_86
  {-0x1.ecc1b635332aep+177,0x1.7f46843c7e7fep-1014,0x1.8ccbfa9f0e71ap+512,-0x1.ecc1b635332afp+177,true,false,62,65}, // raw_87
  {0x1.fb1315d4ad68cp+511,0x1.8288d30fc7a50p-1022,0x1.de985a0109374p-511,0x1.fb1315d4ad68bp+511,true,false,64,67}, // raw_88
  {0x1.8ec67921c8c18p-1022,0x1.c01617b5cfc06p-1,0x1.c83a57114b8d9p+1,-0x1.aacd9f9d0fd3bp+1,true,false,63,66}, // raw_89
  {-0x1.aecdd728535ccp-1021,0x1.6f51a3ff27137p+177,0x1.787f0dd2f2a4ep+511,-0x1.3ee50ed93ccf2p+600,true,false,63,66}, // raw_90
  {-0x1.0986d609a44e5p-1022,0x1.dd2c307f0ac50p+177,0x1.3ee37fd176cedp-1014,-0x1.33da17468b691p-925,true,false,63,66}, // raw_91
  {-0x1.0a9d80004ef8fp+1023,0x1.3123a9373b879p+177,0x1.43085ba177ac2p+512,-0x1.0a9d80004ef90p+1023,true,false,52,55}, // raw_92
  {-0x1.be3a8965f6de4p+0,0x0.0p+0,0x1.a761ad7a9a945p+177,-0x1.be3a8965f6de4p+0,true,true,0,0}, // raw_93
  {-0x1.f890170142d1dp-511,0x1.43e646e3cca2cp-1022,0x1.3ed57b9d8f6a8p+1,-0x1.3174fc9ca8cb0p-509,true,false,62,65}, // raw_94
  {0x1.987637a9a8ed7p+1023,0x1.95f03b178a707p+511,0x1.5a7ae3a7681dfp-512,0x1.987637a9a8ed6p+1023,true,false,64,67}, // raw_95
  {-0x1.87bfc0a7a3ba7p-256,0x1.dbb983662a41ap+512,0x0.1b7af46cd1b9fp-1022,-0x1.87bfc0a7a3ba8p-256,true,false,63,66}, // raw_96
  {-0x1.8ba8653a9076ap-256,0x1.6f6a872efa036p-256,0x0.0e9666762ae50p-1022,-0x1.8ba8653a9076bp-256,true,false,63,66}, // raw_97
  {-0x0.709123c1f04fbp-1022,0x1.029b6ca00c27dp+512,0x0.30fc787060bc2p-1022,-0x1.89e1529724b96p-769,true,false,63,66}, // raw_98
  {-0x1.22c6283e36309p+1,0x1.663d94422110ap+1,0x1.ca04e9405ef1bp+777,-0x1.7f1eff89967edp+778,true,false,62,65}, // raw_99
  {0x1.b4f4ab838a80ap+511,0x1.cc7276aff25c3p-512,0x1.9dbb99b1448c8p-1022,0x1.b4f4ab838a809p+511,true,false,64,67}, // raw_100
  {-0x1.cf09186d8b8a0p+0,0x1.df95852a7ce27p+177,0x1.e74583f920f9bp+177,-0x1.d7981c88bbb55p+266,true,false,62,65}, // raw_101
  {0x1.0c8e549110118p-1021,0x1.f734d2c3a2915p-1,0x1.0334e69030fdcp+511,-0x1.00f896c2a55d6p+511,true,false,63,66}, // raw_102
  {0x1.a7a7f6b8ff3f7p-511,0x1.9117fdf0976b0p+777,0x1.992eb9d586295p+177,-0x1.6a29ee1c86297p+566,true,false,63,66}, // raw_103
  {0x1.9dc89ac430bc0p+512,0x1.f3fd12cdd0acep+1,0x0.a3db81a365d26p-1022,0x1.9dc89ac430bbfp+512,true,false,64,67}, // raw_104
  {-0x1.4416fc778fb2ap+177,0x1.3b4cc8027ed1dp+0,0x1.bd8826dd71199p-256,-0x1.4416fc778fb2bp+177,true,false,62,65}, // raw_105
  {-0x1.ed5b018604122p+1,0x0.e883f2527c79ep-1022,0x1.8a194b52bd8f1p+1,-0x1.ed5b018604123p+1,true,false,62,65}, // raw_106
  {-0x1.26b66e7eb855dp+0,0x1.d8789f942625cp+1,0x1.64a896882373bp+777,-0x1.569d3a259fc8ap+778,true,false,62,65}, // raw_107
  {-0x1.05eb75711e7bfp+0,0x1.ff7a69c1d271ep+777,0x1.91f20fbeac525p+1,-0x1.91bd9ca8b7fbbp+390,true,false,62,65}, // raw_108
  {0x0.e1dc3563bab62p-1022,0x1.b48804203b734p+0,0x1.581557f5b11ddp-1022,-0x0.df748f8d3430fp-1022,true,false,63,66}, // raw_109
  {-0x1.5fc158371d5bcp-1,0x1.40c0139042baap+512,0x1.348dc00e8d12cp+1022,std::numeric_limits<double>::quiet_NaN(),false,false,0,1}, // raw_110
  {0x1.8904bf5d90ec8p+1022,0x1.ba59e7c304693p-256,0x0.0p+0,0x1.8904bf5d90ec8p+1022,true,true,0,0}, // raw_111
 };for(const auto& r:rows)test(r);
 struct Predicate{double mean,b,v,k;bool feasible;};const Predicate p[]={
  {-0x1.3130849d2479fp+511,-0x1.3130849d2479ep+511,0x0.0p+0,0x0.0p+0,true},
  {0x1.eb92123e653bbp+1,-0x1.cfb5790d0fc10p+777,0x1.1f154547b98e2p+177,0x1.c6fcd7948763fp-1,false},
  {0x0.f688a7744c84ap-1022,0x0.40980bef99217p-1022,0x0.b63367d25ac60p-1022,0x1.8d5698a1a686dp-1014,false},
  {-0x1.14c0523decb04p+1022,0x0.ed0f8e309043dp-1022,0x1.c55a955b880c5p-512,0x1.f415a359b014bp-1022,true},
  {-0x1.87dc3e625a2b6p+512,-0x0.9b607070f1c83p-1022,0x1.eb4463b4a7a10p-512,0x1.fce71bd03cfefp-512,true},
  {0x1.d7d724ce176f2p+512,0x1.95125f8ad8bb2p+512,0x1.df82924a89a66p-1022,0x1.669b10cc9dbeap+1,false},
  {0x1.092842c07861bp+1022,-0x1.e675b3433ad66p+512,0x1.0f52127b6a8eap+1023,0x1.4433a1ed94e3cp+1,false},
  {0x1.96241b2343390p+511,0x1.96241b2343390p+511,0x1.c10c4e60a11ccp-512,0x1.bef5840191df8p-1014,false},
  {0x1.cbc009516478cp-1022,-0x1.06fd60783fa29p-512,0x1.0541b814d1c1dp-1021,0x0.e2aa10539c6e3p-1022,false},
  {0x1.22ecda4111cb2p+511,-0x1.d6b6db11e907ap+1,0x0.0p+0,0x1.b891446cf233dp+0,false},
  {-0x1.e6bd1f3765941p-1,-0x1.fc00de49544b9p+777,0x1.bc7cea36af2d5p+1022,0x1.73a222fd11754p+177,false},
  {-0x1.e9896558bcb59p-1022,-0x1.2e048338069bap+177,0x1.4af4699db6537p+511,0x0.0p+0,false},
  {-0x1.3b60ddc3a00d6p-1021,-0x1.4b68b436cb4d7p-511,0x1.303462613540cp-256,0x1.13906188e69d6p+1023,false},
  {0x1.027ba1eaf2e49p-1022,0x1.027ba1eaf2e48p-1022,0x1.ff82e30e0332bp-512,0x1.fb14e76123b4ap+1023,false},
  {-0x1.ac1767ecebceap+1023,-0x1.ac1767ecebceap+1023,0x1.add3c461b2e18p-512,0x1.f5e739d621753p+512,false},
  {-0x1.a2940a8f9213bp-512,-0x1.f28794e304cc1p+777,0x1.9241d99c80e9cp+512,0x1.5a9317d89d04ap+0,false},
  {-0x1.e4066b8c0f034p-1,0x1.fdb59b33bdcafp-1021,0x0.ea0d6f3b57818p-1022,0x1.f848b2a9badc8p+511,false},
  {0x1.ac6c33d58c80cp+1023,0x1.ac6c33d58c80dp+1023,0x1.42d98ac6768bcp+177,0x1.53518e78fb887p-256,true},
  {0x1.c04fdbfc451aap+177,0x1.5d5b55153c36dp-1,0x0.0p+0,0x1.60538127e0a23p-1022,false},
  {-0x1.1da5b1cceaadfp-511,-0x1.2a82f532ccad5p+511,0x1.655c27e588abep+512,0x1.334554007eaecp-512,false},
  {-0x1.486743604333ep-1014,-0x1.b25842ba31579p-256,0x1.67dca4a19d82fp-256,0x1.245a42c442138p+512,false},
  {-0x1.884fb992f731dp+177,-0x1.884fb992f731dp+177,0x1.8685143de49c3p+1022,0x1.cd1af42ecc863p+777,false},
  {-0x1.f3becb40da4d3p-1,0x1.ca6eccee1e95cp-1014,0x1.dea7ebfab2a0ap+1023,0x0.0p+0,true},
  {0x1.0c276e41a8980p+512,0x1.acafa8ead776ap-512,0x1.76da2f3408322p-1022,0x1.ddaa53193b9f1p-1022,false},
  {-0x1.5a62bba4066e0p+777,-0x1.a11f8c3ac45a0p+512,0x1.d76e98f507127p+777,0x1.0f2011ceb7a75p+177,true},
  {-0x1.19d6263023c7ap-512,0x1.0bef55dfbf97ap-256,0x1.0f60e5f7a2bf8p+777,0x1.5def52af82965p+511,false},
  {-0x1.dc6beb9dfa4e9p-512,-0x1.dc6beb9dfa4eap-512,0x1.872ec7e6c7ddap-1022,0x1.bfe621a1f0ae0p+1022,false},
  {-0x1.65985a620b5f5p-512,-0x1.2b0b28233610ep+1023,0x0.0p+0,0x1.57ece4003ddcdp+1022,false},
  {0x1.d4eeb407a2be2p+1022,0x1.d4eeb407a2be2p+1022,0x1.037f84e217f5bp+1023,0x1.4a25eb8f11326p-511,false},
  {-0x1.46b271bc9e631p+1022,0x1.beb6f5636741ap-1022,0x1.1194e6c93c3bdp+1023,0x1.fd4b17ddfea9fp-1,true},
  {-0x1.8177cd4d007c7p+511,-0x1.1d342fcfae520p-256,0x1.9fb9adcfa323bp+511,0x1.16755f5de9207p+777,false},
  {-0x1.cdd86f73ec5e5p-511,0x1.e93902b78d8d3p+777,0x1.16e10348c182ap-1,0x0.5015eb2b4ec0ap-1022,true},
  {0x1.076aed58fac98p-1022,0x1.1863421775eadp+1023,0x1.9146e4d991c19p+1023,0x1.e066f342f7f56p+1022,false},
  {0x1.56cab9dae38d5p-511,-0x1.f88de35032749p-1,0x0.4771ea5173716p-1022,0x0.0p+0,false},
  {0x1.465c8771392dfp+177,0x1.465c8771392e0p+177,0x1.56d8c00231e6bp-512,0x1.9f41d3ed5d3bcp-1021,true},
  {-0x1.27aa28ce47509p-1014,-0x1.27aa28ce47509p-1014,0x1.6fad664a50666p-1,0x1.115ba6add5f1bp-1,false},
  {0x1.fdb317e907e10p+511,0x1.65b11d705370ap+1022,0x0.0p+0,0x1.9c6573d60a039p-511,true},
  {-0x1.e150853ee470bp-512,0x0.c633b0ff0a70bp-1022,0x1.869ab207eaa11p+777,0x1.b7c493a958d21p+512,false},
  {0x1.46d4b3b6ecfb5p-512,0x1.1c34dd3d36625p-1021,0x1.543e348de7a12p+0,0x1.08420208f7892p-512,false},
  {0x1.557fb0384c699p-1,0x1.557fb0384c698p-1,0x1.19f1cf0b080aap+1,0x1.dc9e9eddaf1e1p+0,false},
  {-0x1.7f9dc30136d93p+177,0x1.7f9d4c6d464d5p+1,0x1.ccb1a97e79d70p+777,0x1.80ddb3c202a85p-511,true},
  {-0x1.e8efb6d54bdefp+177,0x1.81d27fa916d8bp-1014,0x1.8c2f09558c2ffp+1022,0x1.7854b04f9f9b1p-1022,true},
  {-0x1.cdb82ccc23b44p-1,-0x1.cdb82ccc23b44p-1,0x1.90887df68a635p-1021,0x1.a699f095e394bp-1,false},
  {0x1.2c632098efbefp-1,0x1.5984ae2a23e70p+777,0x0.4ac4591fdcc7bp-1022,0x1.6595b898d2f07p-511,true},
  {0x1.ad945fb22814ap-1,0x1.a7ea92fbd8e39p+512,0x1.d44e78b95cf45p-511,0x0.0p+0,true},
  {0x1.d9d20035df24fp+1,-0x1.bd44fd1977e95p+177,0x0.0p+0,0x1.73e6b1110b08fp-1022,false},
  {0x1.7240444cacd39p+1023,-0x1.a22a5706e3e18p+512,0x0.caf8868d3ec29p-1022,0x1.8c40dcc0e5a14p-1022,false},
  {-0x1.ba5fab705ee40p-1014,-0x1.7c7ac067634fdp-1021,0x1.e47253003ab8fp+512,0x1.f8aa39a1ee704p+1022,false},
  {-0x1.26951a188963dp+777,-0x1.2875295d3881dp+1022,0x1.d9a26a8b7452fp-512,0x1.76cd198e5e86ep+1022,false},
  {0x1.08b37a75fff1bp+1023,0x1.08b37a75fff1bp+1023,0x1.a378922c74bd1p-1022,0x1.e4f710b52f23fp+511,false},
  {-0x1.43df15e01c456p-512,-0x1.1a13e84af9003p+177,0x1.9b329bdb6d7d7p+1023,0x1.5535a4615d90bp-1014,false},
  {0x1.1dcb65f490a97p-511,0x1.1dcb65f490a98p-511,0x1.4c9e2335e6fa9p-1021,0x1.581b86efeb9e3p-511,true},
  {0x0.98edc2346d107p-1022,0x0.98edc2346d106p-1022,0x1.c4d6d4e11bc21p+777,0x1.3d619cbaecbc8p+1023,false},
  {-0x1.33caa2d87788ap-1022,0x0.249492486f6dap-1022,0x1.40395cb293906p+1,0x1.af705f8f4e077p-1022,false},
  {-0x1.0a3aa6fffa233p+1023,-0x1.4463303c3722cp+1022,0x0.0p+0,0x1.9b92b321bda7ap+511,true},
  {-0x1.094cef24be04bp+512,0x1.59d95267f3273p-1021,0x1.860431d84e621p+1023,0x0.0p+0,true},
  {-0x1.4a0ed196d04bfp+1022,-0x1.4a0ed196d04bfp+1022,0x1.8addc7cf09ce0p+177,0x1.0ef3ce7198cf9p+0,false},
  {0x1.0b2d0f150cd34p+777,-0x1.783ddd6a067e9p+177,0x1.96081a9885789p+0,0x1.689a89b107629p-256,false},
  {0x1.35853ef3d3c8fp-1022,-0x1.e10cb7687c28fp-1,0x1.515db3cd900a4p+777,0x1.bedd464495ba4p-1022,false},
  {-0x1.b2da4892a3178p-1014,0x1.bfdf52237d76fp-511,0x1.7fd53b8d497d5p+177,0x1.75d2559e95ac8p-512,false},
  {-0x1.8bb4a3eda363dp+1022,0x1.0689dd3ff2ca4p+511,0x1.234df5e9b3b00p+511,0x1.1b4e6d0c31738p-512,true},
  {0x1.90fb472ea1d7dp-1014,0x1.bd3c96c188168p-512,0x1.dc1cc5be2bd95p+1022,0x1.8f47baa4105a5p+0,false},
  {-0x1.39c819f44e724p+777,-0x1.2c3985beed4c6p-512,0x0.465289a31e547p-1022,0x1.d4765d9bc8556p+777,true},
  {-0x1.b5d42461754d1p+177,-0x1.b5d42461754d1p+177,0x0.0p+0,0x1.cf64f9d4de533p-1021,true},
  {0x1.63293906a8843p+777,-0x1.2a72ee60d9962p-1,0x1.57bf6a1784f4cp+0,0x1.736d21d24163dp-511,false},
  {-0x1.991ee6573bfeap+1,-0x1.991ee6573bfebp+1,0x1.b9169874c34cbp+1022,0x1.acd7edfb7914dp+1,false},
  {-0x1.4216274cf6902p+1023,0x1.1983a493a50d7p+1023,0x1.ec8c50c32c286p+1,0x0.0p+0,true},
  {0x1.85a4d1330630cp+177,0x1.4f1bfade59f37p+0,0x1.98bd8d16500f7p+512,0x1.cee3de7f871dcp+1022,false},
  {0x1.54697f96d8272p+0,0x1.54697f96d8273p+0,0x1.5378c80d608bap-1014,0x1.f1f86478be464p-511,true},
  {0x1.99400ce00bde8p+1,0x1.0acbcb9fefbbcp-1,0x1.4467d4a12ff03p+511,0x1.ce4de65a1ae5dp-1,false},
  {-0x1.ecd9c5ab2368ep-1021,-0x1.ecd9c5ab2368ep-1021,0x1.c9aca8ef98a9cp-1014,0x1.0487d87c8cd59p-511,false},
  {-0x1.69660cafe7d10p-1022,-0x1.efcd067a1843ap+512,0x0.ed4c81e5ef461p-1022,0x1.a811a86111837p-512,false},
  {0x1.a4a92bf673001p-1,0x1.af155f3134698p+511,0x0.0p+0,0x1.d72f6f8fff885p-256,true},
  {-0x0.90c19118189b0p-1022,-0x1.11681727a4833p-1021,0x1.3cee94feeaa39p-256,0x1.39200bd334ff5p-511,false},
  {-0x1.8d7630e0353f1p-1021,-0x1.a72935848df91p-1014,0x1.c6d1a03d1c1a7p-1021,0x1.4c435d46ad1a6p-1022,false},
  {-0x1.0f74a9ca02f06p+1023,-0x1.c7be7b89c2479p-1,0x1.21768b88c619ap+0,0x1.737d0921a7994p+177,true},
  {0x1.bd80c6a00a415p-1021,0x1.19a7b86926ef6p-1,0x1.ae5dafd8a8aa0p-1021,0x1.d0e69ce1b7b1dp+1022,false},
  {0x1.ddac2bebc80cbp+777,0x1.ddac2bebc80cbp+777,0x1.682f9d521f214p-1,0x0.0p+0,true},
  {-0x1.2fdfd518416b1p-511,-0x1.2fdfd518416b2p-511,0x1.78c6480797698p-1021,0x0.f0b088cbec7acp-1022,false},
  {0x1.c405bb2e946cbp-511,0x1.48e8f9b383aaap+511,0x1.efc392edab642p+511,0x1.dbd139da53ef8p-256,true},
  {0x1.66211eec655d3p+1022,0x1.9245b1ba50c3bp-256,0x1.e1a2b1997512cp+1023,0x1.739f5183a7303p+512,false},
  {0x1.548681f6e283bp-1021,-0x0.9019594b677bbp-1022,0x0.0p+0,0x1.10cfe8a250193p+1,false},
  {0x1.25627c01c63b3p+1022,-0x0.90ec541049de8p-1022,0x1.5586acffdfd1cp+777,0x1.1042120cfd974p-1,false},
  {-0x1.790e97c959d4cp+511,0x1.f0653190eadd0p-256,0x1.2255484c62af0p+511,0x1.95c03f7fde6abp+511,false},
  {0x1.0d98399432127p+777,0x1.0d98399432127p+777,0x1.ca7480c13c9f7p+1023,0x1.dbb9dc532e331p-1014,false},
  {0x1.e4cd01212d9f5p-1021,0x1.e4cd01212d9f6p-1021,0x1.21597dcf568eep+512,0x1.0aae86cc97121p+1023,false},
  {0x1.4d0bbbae614a6p+511,0x1.3094d38fda6fap+777,0x1.a88c499f28e56p-1021,0x1.c995822fd1e17p+1,true},
  {0x1.bb070b4c193abp-1022,0x0.923350092535dp-1022,0x1.b7455d54d2c13p-511,0x1.fcfc1dd782f5bp-1,false},
  {-0x1.c04053806d3fep+1023,-0x1.0fde3366845cap+177,0x1.e428550b571a4p-1,0x0.0p+0,true},
  {-0x1.2eb63ba2b2c85p-1014,0x1.375b91eaa99efp+1023,0x1.f62b0812c3c1cp+177,0x0.deab70c005694p-1022,true},
  {-0x1.25ca352ac8ee6p+511,0x0.8c064607f27d2p-1022,0x0.0p+0,0x1.9a20d85b00a33p-1014,true},
  {-0x1.6d0847c8929e5p+177,-0x1.6d0847c8929e6p+177,0x1.0182afeae1b77p-1021,0x1.d10b00cec40fdp-256,false},
  {0x1.78b1734dd14ecp+777,0x1.bfe921d1d1b61p+512,0x1.4e2da12f315f7p+1022,0x1.181eff0f69738p+0,false},
  {-0x1.5d9051a240fb9p+0,0x1.7fff1d7257fa9p-511,0x1.516cf63699d18p-256,0x1.046aec0161b11p-1021,true},
  {-0x1.210929c278dbep+777,0x1.3abd82409d40ep-1022,0x1.a82f40442e142p-1022,0x0.d08570fccc698p-1022,true},
  {-0x0.e6346ba8bbbddp-1022,0x1.50d5673cfb162p-1021,0x1.bd4d7dab766d7p-1021,0x1.413373be9c867p+1022,false},
 };for(const auto& r:p)check(gaussian_upper_chance_feasible(r.mean,r.b,r.v,r.k)==r.feasible,"independent direct predicate");
}
struct Restore{std::fenv_t initial{};Restore(){if(std::fegetenv(&initial)!=0)std::abort();}~Restore(){std::fesetenv(&initial);}};
void validation(){
 const double max=std::numeric_limits<double>::max(),eta=std::numeric_limits<double>::denorm_min();
 const double inf=std::numeric_limits<double>::infinity(),nan=std::numeric_limits<double>::quiet_NaN();
 check(!gaussian_upper_chance_feasible(2.,1.,0.,1.),"deterministic sign before squaring");
 check(!gaussian_upper_chance_feasible(max,-max,1.,1.),"super-MAX signed difference cannot be squared into feasibility");
 check(!gaussian_upper_chance_feasible(0.,0.,eta,eta)&&gaussian_upper_chance_feasible(-eta,0.,eta,eta),"tiny positive margin not lost");
 check(gaussian_upper_chance_feasible(-max,max,4.,max),"opposite extreme finite equality and triple factor");
 check(!gaussian_upper_chance_feasible(-max,max,std::nextafter(4.,inf),max),"strict excess below lower finite endpoint");
 check(gaussian_upper_chance_feasible(0.,-0.,-0.,-0.),"signed-zero nonnegative degeneracy");
 for(double invalid:{inf,-inf,nan}){
  rejects<std::invalid_argument>([&]{(void)gaussian_upper_chance_feasible(invalid,1.,1.,1.);},"nonfinite mean");
  rejects<std::invalid_argument>([&]{(void)gaussian_upper_chance_mean_bound(invalid,1.,1.);},"nonfinite upper");
  rejects<std::invalid_argument>([&]{(void)gaussian_upper_chance_mean_bound(1.,invalid,1.);},"nonfinite variance");
  rejects<std::invalid_argument>([&]{(void)gaussian_upper_chance_mean_bound(1.,1.,invalid);},"nonfinite quantile");
 }
 rejects<std::invalid_argument>([&]{(void)gaussian_upper_chance_mean_bound(1.,-eta,1.);},"negative tiny variance");
 rejects<std::invalid_argument>([&]{(void)gaussian_upper_chance_mean_bound(1.,1.,-eta);},"negative tiny quantile");
 rejects<std::invalid_argument>([&]{(void)gaussian_upper_chance_feasible(0.,1.,-1.,1.);},"predicate negative variance");
 rejects<std::invalid_argument>([&]{(void)gaussian_upper_chance_feasible(0.,1.,1.,-1.);},"predicate negative quantile");
 Restore restore;
 for(int mode:{FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}){
  check(std::fesetround(mode)==0,"directed test capability");
  rejects<std::runtime_error>([]{(void)gaussian_upper_chance_feasible(0.,1.,1.,1.);},"predicate directed refusal");
  rejects<std::runtime_error>([]{(void)gaussian_upper_chance_mean_bound(1.,1.,1.);},"bound directed refusal");
  check(std::fegetround()==mode,"arithmetic mode retained");
 }
 check(std::fesetround(FE_TONEAREST)==0,"nearest restored");
 check(std::feclearexcept(FE_ALL_EXCEPT)==0&&std::feraiseexcept(FE_DIVBYZERO)==0,"seed sticky flag");
 const int sticky=std::fetestexcept(FE_ALL_EXCEPT);check(sticky==FE_DIVBYZERO,"DIVBYZERO-only capability");
 rejects<std::invalid_argument>([&]{(void)gaussian_upper_chance_mean_bound(inf,1.,1.);},"invalid preflight after guard");
 check(std::fetestexcept(FE_ALL_EXCEPT)==sticky,"successful probe preserves exact sticky flag before work");
}
}
int main(){seeded();validation();std::printf("GAUSSIAN_CHANCE_UPPER_BOUND_PASS controls=%u\n",controls);}
