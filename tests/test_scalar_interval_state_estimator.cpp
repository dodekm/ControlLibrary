#include <control_library/scalar_interval_state_estimator.hpp>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>
using namespace control_library;
namespace {
using I=ScalarStateInterval;using S=ScalarIntervalStatus;
std::size_t controls=0;
void check(bool pass,const char* msg) {++controls;if(!pass)throw std::runtime_error(msg);}
std::uint64_t bits(double x){std::uint64_t b{};std::memcpy(&b,&x,sizeof b);return b;}
bool same(const std::optional<I>& a,const std::optional<I>& b){return bool(a)==bool(b)&&(!a||(bits(a->lower)==bits(b->lower)&&bits(a->upper)==bits(b->upper)));}
I canon(I x){return{x.lower==0.?0.:x.lower,x.upper==0.?0.:x.upper};}
bool model_same(const ScalarIntervalModel& a,const ScalarIntervalModel& b){return bits(a.a)==bits(b.a)&&bits(a.b)==bits(b.b)&&bits(a.c)==bits(b.c)&&same(a.process_error,b.process_error)&&same(a.measurement_error,b.measurement_error);}
struct Row {
    double input;std::optional<double> measurement;std::size_t index;S status;
    bool advanced,previous,used,tl,tu;std::optional<I> out,inner;
    std::size_t midlo,midhi;std::optional<I> stored;std::size_t index_after;
    std::optional<std::size_t> first_conflict;
};
struct Scenario {const char* label;I prior;ScalarIntervalModel model;std::vector<Row> rows;};
const std::vector<Scenario> cases{
    {"tiny_tail_exact_conflict",I{0x1.0000000000000p+0,0x1.0000000000000p+0},ScalarIntervalModel{0x1.0000000000000p+0,0x1.0000000000000p+0,0x1.0000000000000p+0,I{0x0.0p+0,0x0.0p+0},I{0x0.0p+0,0x0.0p+0}},{
        {0x0.0000000000001p-1022,0x1.0000000000000p+0,0U,S::inconsistent,true,false,true,false,true,std::nullopt,std::nullopt,0U,0U,std::nullopt,1U,std::size_t{0U}},
        {0x0.0p+0,std::nullopt,1U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,2U,std::size_t{0U}},
    }},
    {"outward_relaxation_nonproof",I{0x1.0000000000000p+0,0x1.0000000000000p+0},ScalarIntervalModel{0x1.0000000000000p+0,0x1.0000000000000p+0,0x1.0000000000000p+0,I{0x0.0p+0,0x0.0p+0},I{0x0.0p+0,0x0.0p+0}},{
        {0x0.0000000000001p-1022,std::nullopt,0U,S::enclosed,true,false,false,false,false,I{0x1.0000000000000p+0,0x1.0000000000001p+0},std::nullopt,64U,64U,I{0x1.0000000000000p+0,0x1.0000000000001p+0},1U,std::nullopt},
        {0x0.0p+0,0x1.0000000000000p+0,1U,S::enclosed,true,false,true,false,true,I{0x1.0000000000000p+0,0x1.0000000000000p+0},I{0x1.0000000000000p+0,0x1.0000000000000p+0},64U,64U,I{0x1.0000000000000p+0,0x1.0000000000000p+0},2U,std::nullopt},
        {0x0.0p+0,std::nullopt,2U,S::enclosed,true,false,false,false,false,I{0x1.0000000000000p+0,0x1.0000000000000p+0},I{0x1.0000000000000p+0,0x1.0000000000000p+0},64U,64U,I{0x1.0000000000000p+0,0x1.0000000000000p+0},3U,std::nullopt},
    }},
    {"measurement_rescues_range_then_refusal",I{0x0.0p+0,0x1.0000000000000p+1},ScalarIntervalModel{0x1.fffffffffffffp+1023,0x0.0p+0,0x1.0000000000000p+0,I{0x0.0p+0,0x0.0p+0},I{0x0.0p+0,0x0.0p+0}},{
        {0x0.0p+0,0x1.fffffffffffffp+1023,0U,S::enclosed,true,false,true,true,true,I{0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023},I{0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023},0U,0U,I{0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023},1U,std::nullopt},
        {0x0.0p+0,std::nullopt,1U,S::no_finite_enclosure,false,false,false,false,false,std::nullopt,std::nullopt,0U,0U,I{0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023},1U,std::nullopt},
        {0x0.0p+0,0x0.0p+0,1U,S::inconsistent,true,false,true,false,true,std::nullopt,std::nullopt,0U,0U,std::nullopt,2U,std::size_t{1U}},
    }},
    {"range_refusal_even_rounded_MAX",I{0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023},ScalarIntervalModel{0x1.0000000000000p+0,0x1.0000000000000p+0,0x1.0000000000000p+0,I{0x0.0p+0,0x0.0p+0},I{0x0.0p+0,0x0.0p+0}},{
        {0x0.0000000000001p-1022,std::nullopt,0U,S::no_finite_enclosure,false,false,false,false,false,std::nullopt,std::nullopt,0U,0U,I{0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023},0U,std::nullopt},
        {0x0.0p+0,std::nullopt,0U,S::enclosed,true,false,false,false,false,I{0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023},I{0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023},0U,0U,I{0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023},1U,std::nullopt},
        {-0x1.fffffffffffffp+1023,std::nullopt,1U,S::enclosed,true,false,false,false,false,I{0x0.0p+0,0x0.0p+0},I{0x0.0p+0,0x0.0p+0},1U,1U,I{0x0.0p+0,0x0.0p+0},2U,std::nullopt},
    }},
    {"cancelling_products_beyond_MAX",I{0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023},ScalarIntervalModel{0x1.fffffffffffffp+1023,-0x1.fffffffffffffp+1023,0x1.0000000000000p+0,I{0x0.0000000000001p-1022,0x0.0000000000001p-1022},I{0x0.0p+0,0x0.0p+0}},{
        {0x1.fffffffffffffp+1023,0x0.0000000000001p-1022,0U,S::enclosed,true,false,true,false,false,I{0x0.0000000000001p-1022,0x0.0000000000001p-1022},I{0x0.0000000000001p-1022,0x0.0000000000001p-1022},63U,63U,I{0x0.0000000000001p-1022,0x0.0000000000001p-1022},1U,std::nullopt},
    }},
    {"negative_a_c_asymmetric",I{0x1.0000000000000p+0,0x1.0000000000000p+1},ScalarIntervalModel{-0x1.0000000000000p+1,0x1.0000000000000p+0,-0x1.0000000000000p+1,I{-0x1.0000000000000p+0,0x1.0000000000000p+0},I{0x0.0p+0,0x1.0000000000000p+0}},{
        {0x1.8000000000000p+1,0x1.0000000000000p+0,0U,S::enclosed,true,false,true,true,true,I{-0x1.0000000000000p-1,0x0.0p+0},I{-0x1.0000000000000p-1,0x0.0p+0},64U,1U,I{-0x1.0000000000000p-1,0x0.0p+0},1U,std::nullopt},
        {0x0.0p+0,0x0.0p+0,1U,S::enclosed,true,false,true,true,true,I{0x0.0p+0,0x1.0000000000000p-1},I{0x0.0p+0,0x1.0000000000000p-1},1U,64U,I{0x0.0p+0,0x1.0000000000000p-1},2U,std::nullopt},
        {0x1.0000000000000p+0,std::nullopt,2U,S::enclosed,true,false,false,false,false,I{-0x1.0000000000000p+0,0x1.0000000000000p+1},I{-0x1.0000000000000p+0,0x1.0000000000000p+1},64U,63U,I{-0x1.0000000000000p+0,0x1.0000000000000p+1},3U,std::nullopt},
    }},
    {"measurement_numerator_overflow",I{0x0.0p+0,0x1.0000000000000p+2},ScalarIntervalModel{0x1.0000000000000p+0,0x0.0p+0,0x1.fffffffffffffp+1023,I{0x0.0p+0,0x0.0p+0},I{-0x1.fffffffffffffp+1023,-0x1.fffffffffffffp+1023}},{
        {0x0.0p+0,0x1.fffffffffffffp+1023,0U,S::enclosed,true,false,true,true,true,I{0x1.0000000000000p+1,0x1.0000000000000p+1},I{0x1.0000000000000p+1,0x1.0000000000000p+1},63U,63U,I{0x1.0000000000000p+1,0x1.0000000000000p+1},1U,std::nullopt},
        {0x0.0p+0,0x1.fffffffffffffp+1023,1U,S::enclosed,true,false,true,false,false,I{0x1.0000000000000p+1,0x1.0000000000000p+1},I{0x1.0000000000000p+1,0x1.0000000000000p+1},63U,63U,I{0x1.0000000000000p+1,0x1.0000000000000p+1},2U,std::nullopt},
    }},
    {"tiny_measurement_quotient",I{-0x1.0000000000000p+0,0x1.0000000000000p+0},ScalarIntervalModel{0x1.0000000000000p+0,0x0.0p+0,0x1.fffffffffffffp+1023,I{0x0.0p+0,0x0.0p+0},I{0x0.0p+0,0x0.0p+0}},{
        {0x0.0p+0,0x0.0000000000001p-1022,0U,S::enclosed,true,false,true,true,true,I{0x0.0p+0,0x0.0000000000001p-1022},std::nullopt,63U,63U,I{0x0.0p+0,0x0.0000000000001p-1022},1U,std::nullopt},
        {0x0.0p+0,-0x0.0000000000001p-1022,1U,S::inconsistent,true,false,true,false,true,std::nullopt,std::nullopt,0U,0U,std::nullopt,2U,std::size_t{1U}},
    }},
    {"negative_tiny_measurement_quotient",I{-0x1.0000000000000p+0,0x1.0000000000000p+0},ScalarIntervalModel{0x1.0000000000000p+0,0x0.0p+0,0x1.fffffffffffffp+1023,I{0x0.0p+0,0x0.0p+0},I{0x0.0p+0,0x0.0p+0}},{
        {0x0.0p+0,-0x0.0000000000001p-1022,0U,S::enclosed,true,false,true,true,true,I{-0x0.0000000000001p-1022,0x0.0p+0},std::nullopt,64U,64U,I{-0x0.0000000000001p-1022,0x0.0p+0},1U,std::nullopt},
        {0x0.0p+0,std::nullopt,1U,S::enclosed,true,false,false,false,false,I{-0x0.0000000000001p-1022,0x0.0p+0},I{-0x0.0000000000001p-1022,0x0.0p+0},64U,1U,I{-0x0.0000000000001p-1022,0x0.0p+0},2U,std::nullopt},
    }},
    {"zero_output_conflict_before_range",I{0x0.0p+0,0x1.0000000000000p+0},ScalarIntervalModel{0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023,-0x0.0p+0,I{-0x1.0000000000000p+0,0x1.0000000000000p+0},I{-0x1.0000000000000p+0,0x1.0000000000000p+1}},{
        {0x1.fffffffffffffp+1023,0x1.8000000000000p+1,0U,S::inconsistent,true,false,true,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,1U,std::size_t{0U}},
        {0x0.0p+0,std::nullopt,1U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,2U,std::size_t{0U}},
    }},
    {"measurement_strip_far_beyond_range",I{-0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023},ScalarIntervalModel{0x1.0000000000000p+0,0x0.0p+0,0x0.0000000000001p-1022,I{0x0.0p+0,0x0.0p+0},I{0x0.0p+0,0x0.0p+0}},{
        {0x0.0p+0,0x1.fffffffffffffp+1023,0U,S::inconsistent,true,false,true,true,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,1U,std::size_t{0U}},
    }},
    {"canonical_zero",I{-0x0.0p+0,0x0.0p+0},ScalarIntervalModel{-0x0.0p+0,-0x0.0p+0,-0x0.0p+0,I{-0x0.0p+0,0x0.0p+0},I{0x0.0p+0,0x0.0p+0}},{
        {-0x0.0p+0,-0x0.0p+0,0U,S::enclosed,true,false,true,false,false,I{0x0.0p+0,0x0.0p+0},I{0x0.0p+0,0x0.0p+0},1U,1U,I{0x0.0p+0,0x0.0p+0},1U,std::nullopt},
        {0x0.0p+0,std::nullopt,1U,S::enclosed,true,false,false,false,false,I{0x0.0p+0,0x0.0p+0},I{0x0.0p+0,0x0.0p+0},1U,1U,I{0x0.0p+0,0x0.0p+0},2U,std::nullopt},
    }},
    {"zero_output_closed_boundaries",I{0x0.0p+0,0x0.0p+0},ScalarIntervalModel{0x0.0p+0,0x1.0000000000000p+0,0x0.0p+0,I{0x0.0p+0,0x0.0p+0},I{-0x1.0000000000000p+0,0x1.0000000000000p+0}},{
        {0x1.8000000000000p+1,-0x1.0000000000000p+0,0U,S::enclosed,true,false,true,false,false,I{0x1.8000000000000p+1,0x1.8000000000000p+1},I{0x1.8000000000000p+1,0x1.8000000000000p+1},63U,63U,I{0x1.8000000000000p+1,0x1.8000000000000p+1},1U,std::nullopt},
        {0x1.0000000000000p+1,0x1.0000000000000p+0,1U,S::enclosed,true,false,true,false,false,I{0x1.0000000000000p+1,0x1.0000000000000p+1},I{0x1.0000000000000p+1,0x1.0000000000000p+1},63U,63U,I{0x1.0000000000000p+1,0x1.0000000000000p+1},2U,std::nullopt},
        {0x0.0p+0,0x0.0p+0,2U,S::enclosed,true,false,true,false,false,I{0x0.0p+0,0x0.0p+0},I{0x0.0p+0,0x0.0p+0},1U,1U,I{0x0.0p+0,0x0.0p+0},3U,std::nullopt},
        {-0x1.8000000000000p+1,0x1.0000000000001p+0,3U,S::inconsistent,true,false,true,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,4U,std::size_t{3U}},
    }},
    {"negative_underflow_floor",I{0x0.0p+0,0x0.0p+0},ScalarIntervalModel{0x0.0p+0,0x1.0000000000000p-1,0x1.0000000000000p+0,I{0x0.0p+0,0x0.0p+0},I{0x0.0p+0,0x0.0p+0}},{
        {-0x0.0000000000001p-1022,std::nullopt,0U,S::enclosed,true,false,false,false,false,I{-0x0.0000000000001p-1022,0x0.0p+0},std::nullopt,64U,64U,I{-0x0.0000000000001p-1022,0x0.0p+0},1U,std::nullopt},
        {0x0.0000000000001p-1022,std::nullopt,1U,S::enclosed,true,false,false,false,false,I{0x0.0p+0,0x0.0000000000001p-1022},std::nullopt,63U,63U,I{0x0.0p+0,0x0.0000000000001p-1022},2U,std::nullopt},
        {0x0.0p+0,0x0.0p+0,2U,S::enclosed,true,false,true,false,false,I{0x0.0p+0,0x0.0p+0},I{0x0.0p+0,0x0.0p+0},1U,1U,I{0x0.0p+0,0x0.0p+0},3U,std::nullopt},
    }},
    {"asymmetric_range_clip",I{0x0.0p+0,0x0.0p+0},ScalarIntervalModel{0x0.0p+0,0x1.0000000000000p+0,0x1.0000000000000p+0,I{-0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023},I{0x0.0p+0,0x0.0p+0}},{
        {0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023,0U,S::enclosed,true,false,true,true,true,I{0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023},I{0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023},0U,0U,I{0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023},1U,std::nullopt},
        {0x1.fffffffffffffp+1023,0x0.0p+0,1U,S::enclosed,true,false,true,false,true,I{0x0.0p+0,0x0.0p+0},I{0x0.0p+0,0x0.0p+0},1U,1U,I{0x0.0p+0,0x0.0p+0},2U,std::nullopt},
        {-0x1.fffffffffffffp+1023,std::nullopt,2U,S::no_finite_enclosure,false,false,false,false,false,std::nullopt,std::nullopt,0U,0U,I{0x0.0p+0,0x0.0p+0},2U,std::nullopt},
    }},
    {"thermal_process_small_bounds",I{-0x1.0000000000000p+1,0x1.0000000000000p+1},ScalarIntervalModel{0x1.0000000000000p+0,0x1.0000000000000p+0,0x1.0000000000000p+0,I{-0x1.0000000000000p-2,0x1.0000000000000p-2},I{-0x1.0000000000000p-3,0x1.0000000000000p-3}},{
        {0x0.0p+0,0x0.0p+0,0U,S::enclosed,true,false,true,true,true,I{-0x1.0000000000000p-3,0x1.0000000000000p-3},I{-0x1.0000000000000p-3,0x1.0000000000000p-3},64U,64U,I{-0x1.0000000000000p-3,0x1.0000000000000p-3},1U,std::nullopt},
        {0x1.0000000000000p-2,0x1.0000000000000p-3,1U,S::enclosed,true,false,true,true,true,I{0x0.0p+0,0x1.0000000000000p-2},I{0x0.0p+0,0x1.0000000000000p-2},1U,64U,I{0x0.0p+0,0x1.0000000000000p-2},2U,std::nullopt},
        {-0x1.0000000000000p-2,std::nullopt,2U,S::enclosed,true,false,false,false,false,I{-0x1.0000000000000p-1,0x1.0000000000000p-2},I{-0x1.0000000000000p-1,0x1.0000000000000p-2},64U,64U,I{-0x1.0000000000000p-1,0x1.0000000000000p-2},3U,std::nullopt},
        {0x0.0p+0,0x0.0p+0,3U,S::enclosed,true,false,true,true,true,I{-0x1.0000000000000p-3,0x1.0000000000000p-3},I{-0x1.0000000000000p-3,0x1.0000000000000p-3},64U,64U,I{-0x1.0000000000000p-3,0x1.0000000000000p-3},4U,std::nullopt},
    }},
    {"focused_random_0",I{-0x1.0000000000000p-2,0x1.0000000000000p-1},ScalarIntervalModel{-0x1.0000000000000p+0,-0x0.0p+0,0x0.0000000000001p-1022,I{-0x1.0000000000000p+1,0x0.0p+0},I{0x1.0000000000000p-2,0x1.0000000000000p+0}},{
        {-0x1.0000000000000p+0,std::nullopt,0U,S::enclosed,true,false,false,false,false,I{-0x1.4000000000000p+1,0x1.0000000000000p-2},I{-0x1.4000000000000p+1,0x1.0000000000000p-2},58U,64U,I{-0x1.4000000000000p+1,0x1.0000000000000p-2},1U,std::nullopt},
        {0x1.0000000000000p-2,0x1.0000000000000p+1,1U,S::inconsistent,true,false,true,true,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,2U,std::size_t{1U}},
        {0x1.0000000000000p+2,0x1.0000000000000p-2,2U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,3U,std::size_t{1U}},
        {0x0.0p+0,std::nullopt,3U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,4U,std::size_t{1U}},
        {0x1.0000000000000p+0,-0x1.0000000000000p-1,4U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,5U,std::size_t{1U}},
        {0x1.0000000000000p-2,-0x1.0000000000000p+1,5U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,6U,std::size_t{1U}},
        {0x1.0000000000000p+0,std::nullopt,6U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,7U,std::size_t{1U}},
    }},
    {"focused_random_1",I{0x1.0000000000000p+1000,0x1.fffffffffffffp+1023},ScalarIntervalModel{-0x1.0000000000000p-500,-0x1.0000000000000p+1000,-0x1.0000000000000p+1,I{-0x1.0000000000000p+500,0x1.0000000000000p+500},I{-0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023}},{
        {-0x0.0000000000001p-1022,std::nullopt,0U,S::enclosed,true,false,false,false,false,I{-0x1.0000010000000p+524,0x1.0000000000000p-74},I{-0x1.000000fffffffp+524,0x1.0000000000000p-74},64U,61U,I{-0x1.0000010000000p+524,0x1.0000000000000p-74},1U,std::nullopt},
        {-0x1.0000000000001p+0,0x1.0000000000000p+500,1U,S::enclosed,true,false,true,false,false,I{0x1.0000000000000p+1000,0x1.0000000000002p+1000},I{0x1.0000000000001p+1000,0x1.0000000000001p+1000},64U,64U,I{0x1.0000000000000p+1000,0x1.0000000000002p+1000},2U,std::nullopt},
        {-0x0.0p+0,0x0.0000000000001p-1022,2U,S::enclosed,true,false,true,false,false,I{-0x1.0000000000001p+501,0x0.0p+0},I{-0x1.0000000000001p+501,0x0.0p+0},64U,1U,I{-0x1.0000000000001p+501,0x0.0p+0},3U,std::nullopt},
        {-0x1.0000000000000p+500,std::nullopt,3U,S::no_finite_enclosure,false,false,false,false,false,std::nullopt,std::nullopt,0U,0U,I{-0x1.0000000000001p+501,0x0.0p+0},3U,std::nullopt},
        {-0x1.0000000000000p+1000,-0x1.0000000000000p+1000,3U,S::inconsistent,true,false,true,false,true,std::nullopt,std::nullopt,0U,0U,std::nullopt,4U,std::size_t{3U}},
    }},
    {"focused_random_2",I{-0x1.0000000000000p+0,0x0.0000000000001p-1022},ScalarIntervalModel{-0x1.0000000000000p-2,0x0.0000000000001p-1022,0x0.0p+0,I{-0x1.0000000000000p+2,0x1.0000000000000p-1},I{-0x1.0000000000000p-1,0x1.0000000000000p+2}},{
        {0x1.0000000000000p-2,std::nullopt,0U,S::enclosed,true,false,false,false,false,I{-0x1.0000000000000p+2,0x1.8000000000001p-1},I{-0x1.0000000000000p+2,0x1.8000000000000p-1},57U,64U,I{-0x1.0000000000000p+2,0x1.8000000000001p-1},1U,std::nullopt},
        {-0x1.0000000000000p+0,0x0.0p+0,1U,S::enclosed,true,false,true,false,false,I{-0x1.0c00000000001p+2,0x1.8000000000000p+0},I{-0x1.0c00000000000p+2,0x1.7ffffffffffffp+0},64U,63U,I{-0x1.0c00000000001p+2,0x1.8000000000000p+0},2U,std::nullopt},
        {0x1.0000000000000p+1,-0x1.0000000000000p+1,2U,S::inconsistent,true,false,true,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,3U,std::size_t{2U}},
        {-0x1.0000000000000p-2,std::nullopt,3U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,4U,std::size_t{2U}},
    }},
    {"focused_random_3",I{-0x1.0000000000000p+500,-0x1.0000000000000p+0},ScalarIntervalModel{-0x1.fffffffffffffp+1023,-0x1.fffffffffffffp+1023,-0x1.fffffffffffffp+1023,I{-0x1.0000000000001p+0,-0x1.0000000000000p+0},I{0x0.0000000000001p-1022,0x1.0000000000000p-500}},{
        {-0x1.0000000000000p+500,std::nullopt,0U,S::no_finite_enclosure,false,false,false,false,false,std::nullopt,std::nullopt,0U,0U,I{-0x1.0000000000000p+500,-0x1.0000000000000p+0},0U,std::nullopt},
        {-0x1.0000000000001p+0,0x1.0000000000001p+0,0U,S::inconsistent,true,false,true,false,true,std::nullopt,std::nullopt,0U,0U,std::nullopt,1U,std::size_t{0U}},
        {0x0.0p+0,-0x1.fffffffffffffp+1023,1U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,2U,std::size_t{0U}},
        {-0x1.fffffffffffffp+1023,std::nullopt,2U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,3U,std::size_t{0U}},
        {0x0.0p+0,-0x1.fffffffffffffp+1023,3U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,4U,std::size_t{0U}},
        {-0x0.0000000000001p-1022,-0x1.0000000000000p+1,4U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,5U,std::size_t{0U}},
    }},
    {"focused_random_4",I{-0x1.0000000000000p+1,0x1.0000000000000p+2},ScalarIntervalModel{0x1.0000000000000p+2,0x1.0000000000000p+1,0x1.0000000000000p-2,I{-0x1.0000000000000p+2,-0x1.0000000000000p-1},I{-0x1.0000000000000p+1,0x1.0000000000000p+2}},{
        {0x1.0000000000001p+0,std::nullopt,0U,S::enclosed,true,false,false,false,false,I{-0x1.4000000000000p+3,0x1.1800000000001p+4},I{-0x1.3ffffffffffffp+3,0x1.1800000000000p+4},64U,64U,I{-0x1.4000000000000p+3,0x1.1800000000001p+4},1U,std::nullopt},
        {0x1.0000000000000p-2,0x0.0000000000001p-1022,1U,S::enclosed,true,false,true,true,true,I{-0x1.0000000000000p+4,0x1.0000000000001p+3},I{-0x1.fffffffffffffp+3,0x1.0000000000000p+3},64U,64U,I{-0x1.0000000000000p+4,0x1.0000000000001p+3},2U,std::nullopt},
        {0x1.0000000000000p+0,-0x1.0000000000000p-1,2U,S::enclosed,true,false,true,true,true,I{-0x1.2000000000000p+4,0x1.8000000000000p+2},I{-0x1.2000000000000p+4,0x1.8000000000000p+2},59U,63U,I{-0x1.2000000000000p+4,0x1.8000000000000p+2},3U,std::nullopt},
        {0x1.0000000000000p+0,std::nullopt,3U,S::enclosed,true,false,false,false,false,I{-0x1.2800000000000p+6,0x1.9800000000000p+4},I{-0x1.2800000000000p+6,0x1.9800000000000p+4},61U,63U,I{-0x1.2800000000000p+6,0x1.9800000000000p+4},4U,std::nullopt},
        {0x1.0000000000000p+0,0x1.0000000000000p+0,4U,S::enclosed,true,false,true,true,true,I{-0x1.8000000000000p+3,0x1.8000000000000p+3},I{-0x1.8000000000000p+3,0x1.8000000000000p+3},56U,63U,I{-0x1.8000000000000p+3,0x1.8000000000000p+3},5U,std::nullopt},
    }},
    {"focused_random_5",I{-0x1.0000000000000p+1000,-0x1.0000000000000p-500},ScalarIntervalModel{0x1.fffffffffffffp+1023,-0x0.0p+0,-0x1.0000000000000p+1,I{-0x0.0000000000001p-1022,0x0.0p+0},I{0x1.0000000000001p+0,0x1.0000000000000p+1000}},{
        {-0x0.0p+0,std::nullopt,0U,S::no_finite_enclosure,false,false,false,false,false,std::nullopt,std::nullopt,0U,0U,I{-0x1.0000000000000p+1000,-0x1.0000000000000p-500},0U,std::nullopt},
        {-0x1.0000000000001p+0,0x0.0p+0,0U,S::inconsistent,true,false,true,true,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,1U,std::size_t{0U}},
        {0x1.0000000000000p+1,0x1.0000000000000p+1000,1U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,2U,std::size_t{0U}},
        {0x0.0p+0,std::nullopt,2U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,3U,std::size_t{0U}},
        {-0x1.0000000000001p+0,0x0.0p+0,3U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,4U,std::size_t{0U}},
        {-0x1.0000000000000p+1,-0x1.0000000000000p+500,4U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,5U,std::size_t{0U}},
    }},
    {"focused_random_6",I{-0x0.0p+0,0x1.0000000000000p-2},ScalarIntervalModel{-0x0.0p+0,0x1.0000000000000p-2,0x1.0000000000000p-2,I{0x1.0000000000001p+0,0x1.0000000000000p+2},I{-0x1.0000000000000p-1,0x0.0p+0}},{
        {0x1.0000000000000p-1,std::nullopt,0U,S::enclosed,true,false,false,false,false,I{0x1.2000000000001p+0,0x1.0800000000000p+2},I{0x1.2000000000001p+0,0x1.0800000000000p+2},63U,63U,I{0x1.2000000000001p+0,0x1.0800000000000p+2},1U,std::nullopt},
        {-0x1.0000000000000p-2,-0x1.0000000000000p-1,1U,S::inconsistent,true,false,true,false,true,std::nullopt,std::nullopt,0U,0U,std::nullopt,2U,std::size_t{1U}},
        {-0x1.0000000000000p-1,-0x1.0000000000000p-1,2U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,3U,std::size_t{1U}},
        {0x1.0000000000001p+0,std::nullopt,3U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,4U,std::size_t{1U}},
        {-0x1.0000000000000p-1,0x1.0000000000000p+2,4U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,5U,std::size_t{1U}},
    }},
    {"focused_random_7",I{-0x1.0000000000000p-500,0x1.0000000000000p+1},ScalarIntervalModel{-0x1.fffffffffffffp+1023,-0x1.0000000000000p+1000,0x1.fffffffffffffp+1023,I{0x0.0p+0,-0x0.0p+0},I{-0x1.fffffffffffffp+1023,-0x1.0000000000000p+0}},{
        {-0x1.fffffffffffffp+1023,std::nullopt,0U,S::no_finite_enclosure,false,false,false,false,false,std::nullopt,std::nullopt,0U,0U,I{-0x1.0000000000000p-500,0x1.0000000000000p+1},0U,std::nullopt},
        {0x1.fffffffffffffp+1023,0x1.0000000000000p+1,0U,S::inconsistent,true,false,true,true,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,1U,std::size_t{0U}},
        {-0x1.fffffffffffffp+1023,-0x1.0000000000000p+1000,1U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,2U,std::size_t{0U}},
        {0x1.0000000000000p+1,std::nullopt,2U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,3U,std::size_t{0U}},
        {-0x1.0000000000000p+1,-0x1.0000000000000p+1000,3U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,4U,std::size_t{0U}},
        {-0x1.0000000000000p-500,0x0.0000000000001p-1022,4U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,5U,std::size_t{0U}},
    }},
    {"focused_random_8",I{-0x1.0000000000000p-2,0x0.0000000000001p-1022},ScalarIntervalModel{0x1.0000000000000p-2,0x1.0000000000000p+2,0x1.0000000000000p+2,I{0x0.0000000000001p-1022,0x1.0000000000001p+0},I{-0x1.0000000000000p-1,0x0.0000000000001p-1022}},{
        {0x1.0000000000000p+0,std::nullopt,0U,S::enclosed,true,false,false,false,false,I{0x1.f800000000000p+1,0x1.4000000000001p+2},I{0x1.f800000000001p+1,0x1.4000000000000p+2},64U,64U,I{0x1.f800000000000p+1,0x1.4000000000001p+2},1U,std::nullopt},
        {0x1.0000000000001p+0,-0x1.0000000000000p-2,1U,S::inconsistent,true,false,true,false,true,std::nullopt,std::nullopt,0U,0U,std::nullopt,2U,std::size_t{1U}},
        {-0x1.0000000000000p+0,0x1.0000000000000p+1,2U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,3U,std::size_t{1U}},
        {-0x1.0000000000000p+2,std::nullopt,3U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,4U,std::size_t{1U}},
        {-0x0.0p+0,-0x0.0p+0,4U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,5U,std::size_t{1U}},
    }},
    {"focused_random_9",I{-0x1.fffffffffffffp+1023,-0x1.0000000000000p-500},ScalarIntervalModel{-0x1.0000000000001p+0,0x1.0000000000000p+500,0x1.0000000000000p+0,I{0x1.0000000000000p+0,0x1.0000000000001p+0},I{0x0.0000000000001p-1022,0x1.0000000000000p+500}},{
        {0x1.0000000000000p-500,std::nullopt,0U,S::no_finite_enclosure,false,false,false,false,false,std::nullopt,std::nullopt,0U,0U,I{-0x1.fffffffffffffp+1023,-0x1.0000000000000p-500},0U,std::nullopt},
        {0x0.0000000000001p-1022,-0x1.0000000000000p+0,0U,S::inconsistent,true,false,true,false,true,std::nullopt,std::nullopt,0U,0U,std::nullopt,1U,std::size_t{0U}},
        {-0x1.fffffffffffffp+1023,0x1.0000000000000p+1000,1U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,2U,std::size_t{0U}},
        {-0x0.0000000000001p-1022,std::nullopt,2U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,3U,std::size_t{0U}},
        {-0x1.0000000000000p+1000,-0x1.0000000000001p+0,3U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,4U,std::size_t{0U}},
    }},
    {"focused_random_10",I{-0x1.0000000000000p+2,-0x1.0000000000000p-2},ScalarIntervalModel{-0x1.0000000000000p+1,-0x1.0000000000000p-2,-0x1.0000000000000p+2,I{-0x1.0000000000000p+2,-0x1.0000000000000p-1},I{0x1.0000000000000p-1,0x1.0000000000000p+0}},{
        {0x1.0000000000000p+0,std::nullopt,0U,S::enclosed,true,false,false,false,false,I{-0x1.e000000000000p+1,0x1.d000000000000p+2},I{-0x1.e000000000000p+1,0x1.d000000000000p+2},59U,63U,I{-0x1.e000000000000p+1,0x1.d000000000000p+2},1U,std::nullopt},
        {0x1.0000000000000p-2,0x1.0000000000000p+0,1U,S::enclosed,true,false,true,true,true,I{-0x1.0000000000000p-3,0x0.0p+0},I{-0x1.0000000000000p-3,0x0.0p+0},64U,1U,I{-0x1.0000000000000p-3,0x0.0p+0},2U,std::nullopt},
        {0x1.0000000000000p+1,0x0.0000000000001p-1022,2U,S::inconsistent,true,false,true,true,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,3U,std::size_t{2U}},
        {-0x1.0000000000000p+0,std::nullopt,3U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,4U,std::size_t{2U}},
        {0x1.0000000000000p+1,-0x1.0000000000000p+1,4U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,5U,std::size_t{2U}},
        {-0x1.0000000000000p-1,0x1.0000000000000p+0,5U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,6U,std::size_t{2U}},
    }},
    {"focused_random_11",I{-0x0.0000000000001p-1022,0x0.0p+0},ScalarIntervalModel{0x1.0000000000000p-500,0x1.fffffffffffffp+1023,-0x0.0000000000001p-1022,I{-0x1.0000000000000p+1,0x1.0000000000000p-500},I{0x0.0000000000001p-1022,0x1.fffffffffffffp+1023}},{
        {-0x1.0000000000000p+0,std::nullopt,0U,S::no_finite_enclosure,false,false,false,false,false,std::nullopt,std::nullopt,0U,0U,I{-0x0.0000000000001p-1022,0x0.0p+0},0U,std::nullopt},
        {-0x1.0000000000000p+1,0x1.0000000000000p-500,0U,S::inconsistent,true,false,true,true,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,1U,std::size_t{0U}},
        {-0x0.0000000000001p-1022,-0x1.0000000000000p+1,1U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,2U,std::size_t{0U}},
        {0x1.0000000000000p+0,std::nullopt,2U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,3U,std::size_t{0U}},
        {-0x1.0000000000000p+0,-0x1.0000000000000p-500,3U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,4U,std::size_t{0U}},
        {0x0.0p+0,-0x0.0p+0,4U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,5U,std::size_t{0U}},
    }},
    {"focused_random_12",I{0x1.0000000000000p+0,0x1.0000000000000p+1},ScalarIntervalModel{0x1.0000000000000p-1,0x1.0000000000000p+1,0x1.0000000000000p+2,I{-0x1.0000000000000p+2,-0x1.0000000000000p+1},I{-0x1.0000000000000p-1,0x0.0000000000001p-1022}},{
        {-0x1.0000000000000p-1,std::nullopt,0U,S::enclosed,true,false,false,false,false,I{-0x1.2000000000000p+2,-0x1.0000000000000p+1},I{-0x1.2000000000000p+2,-0x1.0000000000000p+1},59U,57U,I{-0x1.2000000000000p+2,-0x1.0000000000000p+1},1U,std::nullopt},
        {-0x1.0000000000000p-2,-0x1.0000000000000p-1,1U,S::inconsistent,true,false,true,true,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,2U,std::size_t{1U}},
        {0x1.0000000000000p+0,0x1.0000000000000p+0,2U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,3U,std::size_t{1U}},
        {0x0.0p+0,std::nullopt,3U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,4U,std::size_t{1U}},
        {-0x1.0000000000000p-2,0x1.0000000000000p-2,4U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,5U,std::size_t{1U}},
        {0x1.0000000000000p+1,-0x1.0000000000000p-1,5U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,6U,std::size_t{1U}},
        {0x1.0000000000000p+0,std::nullopt,6U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,7U,std::size_t{1U}},
    }},
    {"focused_random_13",I{-0x1.0000000000000p-500,0x1.0000000000001p+0},ScalarIntervalModel{0x1.fffffffffffffp+1023,-0x1.0000000000000p+1,-0x1.0000000000000p+1000,I{0x1.0000000000000p+0,0x1.0000000000000p+1},I{-0x1.fffffffffffffp+1023,0x1.0000000000000p+500}},{
        {0x1.0000000000000p+1000,std::nullopt,0U,S::enclosed,true,false,false,false,false,I{-0x1.0000000000001p+1001,0x1.fffffc0000001p+1023},I{-0x1.0000000000000p+1001,0x1.fffffc0000000p+1023},64U,64U,I{-0x1.0000000000001p+1001,0x1.fffffc0000001p+1023},1U,std::nullopt},
        {0x0.0p+0,-0x1.0000000000000p+1000,1U,S::enclosed,true,false,true,true,true,I{-0x1.fffffdfffffffp+23,0x1.0000000000001p+0},I{-0x1.fffffdfffffffp+23,0x1.0000000000000p+0},64U,64U,I{-0x1.fffffdfffffffp+23,0x1.0000000000001p+0},2U,std::nullopt},
        {0x0.0p+0,0x1.0000000000000p-500,2U,S::enclosed,true,false,true,true,true,I{-0x1.0000000000000p+24,0x1.0000000000000p-500},I{-0x1.fffffffffffffp+23,0x1.fffffffffffffp-501},64U,64U,I{-0x1.0000000000000p+24,0x1.0000000000000p-500},3U,std::nullopt},
        {-0x0.0p+0,std::nullopt,3U,S::no_finite_enclosure,false,false,false,false,false,std::nullopt,std::nullopt,0U,0U,I{-0x1.0000000000000p+24,0x1.0000000000000p-500},3U,std::nullopt},
        {0x0.0p+0,0x1.fffffffffffffp+1023,3U,S::enclosed,true,false,true,true,true,I{-0x1.fffffffffffffp+24,-0x1.ffffffffffffep+23},I{-0x1.fffffffffffffp+24,-0x1.fffffffffffffp+23},63U,64U,I{-0x1.fffffffffffffp+24,-0x1.ffffffffffffep+23},4U,std::nullopt},
        {-0x1.0000000000001p+0,-0x1.0000000000000p+0,4U,S::inconsistent,true,false,true,true,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,5U,std::size_t{4U}},
        {0x1.0000000000000p+0,std::nullopt,5U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,6U,std::size_t{4U}},
    }},
    {"focused_random_14",I{-0x1.0000000000000p+1,0x1.0000000000001p+0},ScalarIntervalModel{0x1.0000000000000p+2,-0x1.0000000000000p-1,0x0.0000000000001p-1022,I{-0x1.0000000000000p-1,0x1.0000000000000p-2},I{0x1.0000000000000p+0,0x1.0000000000000p+2}},{
        {0x1.0000000000001p+0,std::nullopt,0U,S::enclosed,true,false,false,false,false,I{-0x1.2000000000001p+3,0x1.e000000000002p+1},I{-0x1.2000000000000p+3,0x1.e000000000001p+1},64U,64U,I{-0x1.2000000000001p+3,0x1.e000000000002p+1},1U,std::nullopt},
        {0x0.0000000000001p-1022,0x0.0000000000001p-1022,1U,S::inconsistent,true,false,true,false,true,std::nullopt,std::nullopt,0U,0U,std::nullopt,2U,std::size_t{1U}},
        {-0x1.0000000000000p-2,-0x1.0000000000000p-1,2U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,3U,std::size_t{1U}},
        {0x1.0000000000000p+2,std::nullopt,3U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,4U,std::size_t{1U}},
    }},
    {"focused_random_15",I{-0x1.0000000000000p+1000,0x0.0p+0},ScalarIntervalModel{-0x1.fffffffffffffp+1023,0x1.0000000000000p+1,0x1.0000000000000p-500,I{-0x0.0000000000001p-1022,-0x0.0p+0},I{-0x1.0000000000000p+500,-0x1.0000000000000p-500}},{
        {0x1.0000000000000p-500,std::nullopt,0U,S::no_finite_enclosure,false,false,false,false,false,std::nullopt,std::nullopt,0U,0U,I{-0x1.0000000000000p+1000,0x0.0p+0},0U,std::nullopt},
        {0x0.0000000000001p-1022,0x1.0000000000000p+0,0U,S::enclosed,true,false,true,true,true,I{0x1.0000000000000p+500,0x1.0000000000001p+1000},I{0x1.0000000000001p+500,0x1.0000000000000p+1000},64U,64U,I{0x1.0000000000000p+500,0x1.0000000000001p+1000},1U,std::nullopt},
        {-0x1.0000000000000p-500,0x1.0000000000000p+1000,1U,S::inconsistent,true,false,true,true,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,2U,std::size_t{1U}},
        {0x1.0000000000000p+1000,std::nullopt,2U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,3U,std::size_t{1U}},
        {-0x1.0000000000000p+1000,-0x1.0000000000000p-500,3U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,4U,std::size_t{1U}},
    }},
    {"focused_random_16",I{-0x1.0000000000000p-1,0x1.0000000000000p-2},ScalarIntervalModel{0x1.0000000000000p-2,0x1.0000000000000p-1,0x1.0000000000000p+0,I{-0x1.0000000000000p+2,0x0.0p+0},I{-0x1.0000000000000p+1,0x1.0000000000000p+2}},{
        {0x1.0000000000001p+0,std::nullopt,0U,S::enclosed,true,false,false,false,false,I{-0x1.d000000000000p+1,0x1.2000000000001p-1},I{-0x1.cffffffffffffp+1,0x1.2000000000001p-1},64U,63U,I{-0x1.d000000000000p+1,0x1.2000000000001p-1},1U,std::nullopt},
        {0x1.0000000000000p-2,-0x1.0000000000000p-1,1U,S::enclosed,true,false,true,true,false,I{-0x1.2000000000000p+2,0x1.1000000000001p-2},I{-0x1.2000000000000p+2,0x1.1000000000000p-2},59U,64U,I{-0x1.2000000000000p+2,0x1.1000000000001p-2},2U,std::nullopt},
        {-0x1.0000000000000p+2,0x0.0000000000001p-1022,2U,S::enclosed,true,false,true,true,false,I{-0x1.0000000000000p+2,-0x1.eefffffffffffp+0},I{-0x1.fffffffffffffp+1,-0x1.ef00000000000p+0},64U,64U,I{-0x1.0000000000000p+2,-0x1.eefffffffffffp+0},3U,std::nullopt},
        {-0x1.0000000000000p+2,std::nullopt,3U,S::enclosed,true,false,false,false,false,I{-0x1.c000000000000p+2,-0x1.3ddffffffffffp+1},I{-0x1.c000000000000p+2,-0x1.3de0000000000p+1},58U,64U,I{-0x1.c000000000000p+2,-0x1.3ddffffffffffp+1},4U,std::nullopt},
        {-0x1.0000000000000p+0,-0x1.0000000000000p-2,4U,S::enclosed,true,false,true,true,false,I{-0x1.1000000000000p+2,-0x1.1eeffffffffffp+0},I{-0x1.1000000000000p+2,-0x1.1ef0000000000p+0},60U,64U,I{-0x1.1000000000000p+2,-0x1.1eeffffffffffp+0},5U,std::nullopt},
    }},
    {"focused_random_17",I{-0x1.0000000000000p-500,0x1.fffffffffffffp+1023},ScalarIntervalModel{-0x1.0000000000000p+1000,0x1.0000000000000p+1000,-0x1.0000000000000p+1,I{-0x1.0000000000000p+1000,0x1.0000000000000p+1000},I{0x0.0000000000001p-1022,0x1.0000000000000p+1000}},{
        {-0x0.0000000000001p-1022,std::nullopt,0U,S::no_finite_enclosure,false,false,false,false,false,std::nullopt,std::nullopt,0U,0U,I{-0x1.0000000000000p-500,0x1.fffffffffffffp+1023},0U,std::nullopt},
        {0x1.0000000000000p+500,0x0.0p+0,0U,S::enclosed,true,false,true,true,true,I{0x0.0p+0,0x1.0000000000000p+999},I{0x0.0000000000001p-1022,0x1.0000000000000p+999},63U,63U,I{0x0.0p+0,0x1.0000000000000p+999},1U,std::nullopt},
        {-0x1.0000000000000p+0,0x1.0000000000000p+1000,1U,S::enclosed,true,false,true,true,false,I{-0x1.0000000000000p+999,0x0.0p+0},I{-0x1.fffffffffffffp+998,0x0.0p+0},64U,1U,I{-0x1.0000000000000p+999,0x0.0p+0},2U,std::nullopt},
        {0x1.0000000000000p-500,std::nullopt,2U,S::no_finite_enclosure,false,false,false,false,false,std::nullopt,std::nullopt,0U,0U,I{-0x1.0000000000000p+999,0x0.0p+0},2U,std::nullopt},
    }},
    {"focused_random_18",I{0x1.0000000000000p-1,0x1.0000000000001p+0},ScalarIntervalModel{-0x1.0000000000000p+0,-0x1.0000000000000p+0,-0x0.0p+0,I{-0x1.0000000000000p-1,0x0.0000000000001p-1022},I{0x0.0p+0,0x1.0000000000000p-2}},{
        {0x1.0000000000000p-2,std::nullopt,0U,S::enclosed,true,false,false,false,false,I{-0x1.c000000000001p+0,-0x1.7ffffffffffffp-1},I{-0x1.c000000000001p+0,-0x1.8000000000000p-1},64U,64U,I{-0x1.c000000000001p+0,-0x1.7ffffffffffffp-1},1U,std::nullopt},
        {0x1.0000000000001p+0,-0x0.0p+0,1U,S::enclosed,true,false,true,false,false,I{-0x1.8000000000003p-1,0x1.8000000000001p-1},I{-0x1.8000000000003p-1,0x1.8000000000000p-1},63U,64U,I{-0x1.8000000000003p-1,0x1.8000000000001p-1},2U,std::nullopt},
        {0x1.0000000000000p+1,-0x1.0000000000000p+2,2U,S::inconsistent,true,false,true,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,3U,std::size_t{2U}},
        {0x1.0000000000001p+0,std::nullopt,3U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,4U,std::size_t{2U}},
        {0x1.0000000000000p+2,0x1.0000000000000p-1,4U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,5U,std::size_t{2U}},
        {-0x1.0000000000000p+1,-0x1.0000000000000p-2,5U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,6U,std::size_t{2U}},
        {0x0.0p+0,std::nullopt,6U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,7U,std::size_t{2U}},
    }},
    {"focused_random_19",I{-0x1.0000000000000p+0,0x1.fffffffffffffp+1023},ScalarIntervalModel{-0x0.0000000000001p-1022,0x0.0000000000001p-1022,-0x1.0000000000000p+0,I{-0x1.0000000000001p+0,0x1.0000000000000p+1000},I{0x0.0000000000001p-1022,0x1.0000000000000p+1000}},{
        {-0x0.0p+0,std::nullopt,0U,S::enclosed,true,false,false,false,false,I{-0x1.0000000000005p+0,0x1.0000000000001p+1000},I{-0x1.0000000000004p+0,0x1.0000000000000p+1000},64U,64U,I{-0x1.0000000000005p+0,0x1.0000000000001p+1000},1U,std::nullopt},
        {0x1.fffffffffffffp+1023,-0x0.0p+0,1U,S::enclosed,true,false,true,true,true,I{0x0.0000000000001p-1022,0x1.0000000000000p+1000},I{0x0.0000000000001p-1022,0x1.0000000000000p+1000},63U,63U,I{0x0.0000000000001p-1022,0x1.0000000000000p+1000},2U,std::nullopt},
        {-0x1.0000000000000p+1,-0x1.0000000000000p+1000,2U,S::inconsistent,true,false,true,true,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,3U,std::size_t{2U}},
        {-0x1.0000000000001p+0,std::nullopt,3U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,4U,std::size_t{2U}},
        {-0x1.0000000000000p+0,-0x1.0000000000000p-500,4U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,5U,std::size_t{2U}},
        {-0x0.0000000000001p-1022,0x1.0000000000000p+0,5U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,6U,std::size_t{2U}},
        {0x1.0000000000000p+500,std::nullopt,6U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,7U,std::size_t{2U}},
    }},
    {"focused_random_20",I{-0x1.0000000000000p+2,-0x0.0p+0},ScalarIntervalModel{-0x1.0000000000000p+1,0x1.0000000000000p-1,0x0.0p+0,I{-0x1.0000000000000p+2,-0x1.0000000000000p-1},I{-0x1.0000000000000p+2,0x1.0000000000000p-2}},{
        {0x1.0000000000000p+0,std::nullopt,0U,S::enclosed,true,false,false,false,false,I{-0x1.c000000000000p+1,0x1.0000000000000p+3},I{-0x1.c000000000000p+1,0x1.0000000000000p+3},58U,63U,I{-0x1.c000000000000p+1,0x1.0000000000000p+3},1U,std::nullopt},
        {-0x1.0000000000000p+1,-0x1.0000000000000p+2,1U,S::enclosed,true,false,true,false,false,I{-0x1.5000000000000p+4,0x1.6000000000000p+2},I{-0x1.5000000000000p+4,0x1.6000000000000p+2},60U,63U,I{-0x1.5000000000000p+4,0x1.6000000000000p+2},2U,std::nullopt},
        {0x1.0000000000000p-2,0x1.0000000000001p+0,2U,S::inconsistent,true,false,true,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,3U,std::size_t{2U}},
        {-0x1.0000000000000p-2,std::nullopt,3U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,4U,std::size_t{2U}},
        {0x1.0000000000000p-2,-0x1.0000000000000p-1,4U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,5U,std::size_t{2U}},
        {-0x1.0000000000000p+1,-0x0.0p+0,5U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,6U,std::size_t{2U}},
    }},
    {"focused_random_21",I{-0x1.0000000000001p+0,-0x0.0000000000001p-1022},ScalarIntervalModel{-0x1.0000000000000p+1,0x0.0000000000001p-1022,-0x1.0000000000001p+0,I{0x0.0p+0,0x0.0p+0},I{-0x1.fffffffffffffp+1023,-0x1.0000000000001p+0}},{
        {0x1.0000000000000p+500,std::nullopt,0U,S::enclosed,true,false,false,false,false,I{0x1.0000000000000p-574,0x1.0000000000002p+1},I{0x1.0000000000001p-574,0x1.0000000000001p+1},64U,64U,I{0x1.0000000000000p-574,0x1.0000000000002p+1},1U,std::nullopt},
        {0x1.0000000000000p+0,0x1.0000000000000p+0,1U,S::enclosed,true,false,true,false,true,I{-0x1.0000000000002p+2,-0x1.fffffffffffffp+0},I{-0x1.0000000000001p+2,-0x1.0000000000000p+1},64U,64U,I{-0x1.0000000000002p+2,-0x1.fffffffffffffp+0},2U,std::nullopt},
        {0x1.0000000000000p+1000,-0x1.0000000000001p+0,2U,S::inconsistent,true,false,true,false,true,std::nullopt,std::nullopt,0U,0U,std::nullopt,3U,std::size_t{2U}},
        {-0x1.0000000000000p+500,std::nullopt,3U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,4U,std::size_t{2U}},
    }},
    {"focused_random_22",I{0x1.0000000000000p-2,0x1.0000000000000p-1},ScalarIntervalModel{0x0.0p+0,-0x1.0000000000000p+1,-0x1.0000000000000p-2,I{0x1.0000000000000p+0,0x1.0000000000000p+0},I{-0x1.0000000000000p+2,0x1.0000000000001p+0}},{
        {0x1.0000000000000p+1,std::nullopt,0U,S::enclosed,true,false,false,false,false,I{-0x1.8000000000000p+1,-0x1.8000000000000p+1},I{-0x1.8000000000000p+1,-0x1.8000000000000p+1},56U,56U,I{-0x1.8000000000000p+1,-0x1.8000000000000p+1},1U,std::nullopt},
        {-0x1.0000000000000p+0,0x0.0p+0,1U,S::enclosed,true,false,true,false,false,I{0x1.8000000000000p+1,0x1.8000000000000p+1},I{0x1.8000000000000p+1,0x1.8000000000000p+1},63U,63U,I{0x1.8000000000000p+1,0x1.8000000000000p+1},2U,std::nullopt},
        {0x1.0000000000000p-1,-0x1.0000000000000p-1,2U,S::enclosed,true,false,true,false,false,I{0x0.0p+0,0x0.0p+0},I{0x0.0p+0,0x0.0p+0},1U,1U,I{0x0.0p+0,0x0.0p+0},3U,std::nullopt},
        {0x0.0p+0,std::nullopt,3U,S::enclosed,true,false,false,false,false,I{0x1.0000000000000p+0,0x1.0000000000000p+0},I{0x1.0000000000000p+0,0x1.0000000000000p+0},64U,64U,I{0x1.0000000000000p+0,0x1.0000000000000p+0},4U,std::nullopt},
        {-0x1.0000000000000p-1,0x0.0000000000001p-1022,4U,S::enclosed,true,false,true,false,false,I{0x1.0000000000000p+1,0x1.0000000000000p+1},I{0x1.0000000000000p+1,0x1.0000000000000p+1},63U,63U,I{0x1.0000000000000p+1,0x1.0000000000000p+1},5U,std::nullopt},
        {-0x1.0000000000000p-1,0x0.0p+0,5U,S::enclosed,true,false,true,false,false,I{0x1.0000000000000p+1,0x1.0000000000000p+1},I{0x1.0000000000000p+1,0x1.0000000000000p+1},63U,63U,I{0x1.0000000000000p+1,0x1.0000000000000p+1},6U,std::nullopt},
    }},
    {"focused_random_23",I{-0x1.0000000000000p+1,-0x1.0000000000001p+0},ScalarIntervalModel{-0x1.fffffffffffffp+1023,0x0.0p+0,-0x1.0000000000000p-500,I{-0x0.0000000000001p-1022,0x1.0000000000000p+1000},I{-0x1.0000000000000p+0,0x1.0000000000000p+500}},{
        {0x1.0000000000000p-500,std::nullopt,0U,S::no_finite_enclosure,false,false,false,false,false,std::nullopt,std::nullopt,0U,0U,I{-0x1.0000000000000p+1,-0x1.0000000000001p+0},0U,std::nullopt},
        {-0x1.fffffffffffffp+1023,0x1.0000000000000p-500,0U,S::inconsistent,true,false,true,false,true,std::nullopt,std::nullopt,0U,0U,std::nullopt,1U,std::size_t{0U}},
        {0x1.0000000000000p+1000,0x1.fffffffffffffp+1023,1U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,2U,std::size_t{0U}},
        {-0x1.0000000000000p+500,std::nullopt,2U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,3U,std::size_t{0U}},
    }},
    {"focused_random_24",I{-0x1.0000000000000p+2,0x1.0000000000001p+0},ScalarIntervalModel{0x1.0000000000000p+2,0x1.0000000000000p+1,0x1.0000000000000p+2,I{-0x1.0000000000000p+0,0x1.0000000000000p+2},I{0x1.0000000000000p-1,0x1.0000000000000p+2}},{
        {0x0.0000000000001p-1022,std::nullopt,0U,S::enclosed,true,false,false,false,false,I{-0x1.1000000000000p+4,0x1.0000000000001p+3},I{-0x1.0ffffffffffffp+4,0x1.0000000000000p+3},64U,64U,I{-0x1.1000000000000p+4,0x1.0000000000001p+3},1U,std::nullopt},
        {0x1.0000000000000p+0,-0x0.0p+0,1U,S::enclosed,true,false,true,true,true,I{-0x1.0000000000000p+0,-0x1.0000000000000p-3},I{-0x1.0000000000000p+0,-0x1.0000000000000p-3},64U,64U,I{-0x1.0000000000000p+0,-0x1.0000000000000p-3},2U,std::nullopt},
        {0x1.0000000000000p-2,-0x1.0000000000000p-2,2U,S::enclosed,true,false,true,true,true,I{-0x1.1000000000000p+0,-0x1.8000000000000p-3},I{-0x1.1000000000000p+0,-0x1.8000000000000p-3},64U,64U,I{-0x1.1000000000000p+0,-0x1.8000000000000p-3},3U,std::nullopt},
        {-0x1.0000000000000p+0,std::nullopt,3U,S::enclosed,true,false,false,false,false,I{-0x1.d000000000000p+2,0x1.4000000000000p+0},I{-0x1.d000000000000p+2,0x1.4000000000000p+0},60U,64U,I{-0x1.d000000000000p+2,0x1.4000000000000p+0},4U,std::nullopt},
        {0x1.0000000000000p+0,0x0.0000000000001p-1022,4U,S::enclosed,true,false,true,true,true,I{-0x1.0000000000000p+0,-0x1.fffffffffffffp-4},I{-0x1.fffffffffffffp-1,-0x1.0000000000000p-3},64U,64U,I{-0x1.0000000000000p+0,-0x1.fffffffffffffp-4},5U,std::nullopt},
        {-0x1.0000000000000p-1,0x1.0000000000000p-1,5U,S::enclosed,true,false,true,true,true,I{-0x1.c000000000000p-1,0x0.0p+0},I{-0x1.c000000000000p-1,0x0.0p+0},64U,1U,I{-0x1.c000000000000p-1,0x0.0p+0},6U,std::nullopt},
        {0x1.0000000000000p+2,std::nullopt,6U,S::enclosed,true,false,false,false,false,I{0x1.c000000000000p+1,0x1.8000000000000p+3},I{0x1.c000000000000p+1,0x1.8000000000000p+3},63U,63U,I{0x1.c000000000000p+1,0x1.8000000000000p+3},7U,std::nullopt},
    }},
    {"focused_random_25",I{0x1.0000000000000p+1000,0x1.fffffffffffffp+1023},ScalarIntervalModel{0x0.0000000000001p-1022,-0x1.fffffffffffffp+1023,-0x0.0p+0,I{0x1.0000000000001p+0,0x1.0000000000000p+500},I{-0x1.0000000000000p+500,0x1.0000000000000p+0}},{
        {-0x0.0p+0,std::nullopt,0U,S::enclosed,true,false,false,false,false,I{0x1.0000000000001p+0,0x1.0000000000001p+500},I{0x1.0000000000002p+0,0x1.0000000000000p+500},64U,64U,I{0x1.0000000000001p+0,0x1.0000000000001p+500},1U,std::nullopt},
        {0x1.0000000000000p+1,0x0.0p+0,1U,S::no_finite_enclosure,false,false,true,false,false,std::nullopt,std::nullopt,0U,0U,I{0x1.0000000000001p+0,0x1.0000000000001p+500},1U,std::nullopt},
        {-0x1.0000000000000p+500,-0x1.0000000000000p+1000,1U,S::inconsistent,true,false,true,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,2U,std::size_t{1U}},
        {-0x0.0000000000001p-1022,std::nullopt,2U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,3U,std::size_t{1U}},
        {0x1.0000000000000p+0,0x1.0000000000000p+0,3U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,4U,std::size_t{1U}},
    }},
    {"focused_random_26",I{-0x1.0000000000000p+1,0x1.0000000000000p+0},ScalarIntervalModel{-0x1.0000000000000p+0,0x1.0000000000000p-1,0x1.0000000000000p+0,I{-0x1.0000000000000p+0,-0x1.0000000000000p-1},I{0x0.0000000000001p-1022,0x1.0000000000000p-2}},{
        {0x1.0000000000000p+0,std::nullopt,0U,S::enclosed,true,false,false,false,false,I{-0x1.8000000000000p+0,0x1.0000000000000p+1},I{-0x1.8000000000000p+0,0x1.0000000000000p+1},2U,63U,I{-0x1.8000000000000p+0,0x1.0000000000000p+1},1U,std::nullopt},
        {0x0.0000000000001p-1022,0x1.0000000000000p-1,1U,S::enclosed,true,false,true,true,true,I{0x1.0000000000000p-2,0x1.0000000000000p-1},I{0x1.0000000000000p-2,0x1.fffffffffffffp-2},64U,64U,I{0x1.0000000000000p-2,0x1.0000000000000p-1},2U,std::nullopt},
        {0x1.0000000000000p+2,-0x1.0000000000000p+2,2U,S::inconsistent,true,false,true,false,true,std::nullopt,std::nullopt,0U,0U,std::nullopt,3U,std::size_t{2U}},
        {0x1.0000000000001p+0,std::nullopt,3U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,4U,std::size_t{2U}},
        {-0x1.0000000000000p-2,-0x1.0000000000000p+1,4U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,5U,std::size_t{2U}},
        {-0x1.0000000000000p+0,-0x1.0000000000000p-2,5U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,6U,std::size_t{2U}},
    }},
    {"focused_random_27",I{-0x1.0000000000000p-500,0x1.fffffffffffffp+1023},ScalarIntervalModel{0x0.0000000000001p-1022,0x1.0000000000000p+1,0x1.0000000000000p+1,I{-0x1.0000000000000p+500,0x0.0000000000001p-1022},I{-0x1.0000000000000p+1,-0x0.0000000000001p-1022}},{
        {-0x1.0000000000000p+1,std::nullopt,0U,S::enclosed,true,false,false,false,false,I{-0x1.0000000000001p+500,-0x1.ffffffffffffep+1},I{-0x1.0000000000000p+500,-0x1.fffffffffffffp+1},64U,64U,I{-0x1.0000000000001p+500,-0x1.ffffffffffffep+1},1U,std::nullopt},
        {-0x1.0000000000000p-500,-0x0.0p+0,1U,S::inconsistent,true,false,true,true,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,2U,std::size_t{1U}},
        {-0x1.0000000000001p+0,0x1.0000000000000p+1,2U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,3U,std::size_t{1U}},
        {-0x1.fffffffffffffp+1023,std::nullopt,3U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,4U,std::size_t{1U}},
        {0x1.0000000000000p+0,0x1.0000000000000p+1000,4U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,5U,std::size_t{1U}},
    }},
    {"focused_random_28",I{0x1.0000000000000p-1,0x1.0000000000001p+0},ScalarIntervalModel{0x1.0000000000000p+2,0x1.0000000000001p+0,-0x1.0000000000000p+0,I{0x1.0000000000000p-2,0x1.0000000000000p+0},I{-0x0.0p+0,0x1.0000000000000p+1}},{
        {0x1.0000000000000p+2,std::nullopt,0U,S::enclosed,true,false,false,false,false,I{0x1.9000000000001p+2,0x1.2000000000001p+3},I{0x1.9000000000001p+2,0x1.2000000000001p+3},64U,64U,I{0x1.9000000000001p+2,0x1.2000000000001p+3},1U,std::nullopt},
        {0x1.0000000000000p-1,0x1.0000000000000p-2,1U,S::inconsistent,true,false,true,false,true,std::nullopt,std::nullopt,0U,0U,std::nullopt,2U,std::size_t{1U}},
        {0x1.0000000000000p+1,-0x1.0000000000000p-2,2U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,3U,std::size_t{1U}},
        {0x1.0000000000000p-1,std::nullopt,3U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,4U,std::size_t{1U}},
        {-0x1.0000000000000p+2,0x1.0000000000001p+0,4U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,5U,std::size_t{1U}},
        {0x1.0000000000000p-2,0x1.0000000000000p-2,5U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,6U,std::size_t{1U}},
    }},
    {"focused_random_29",I{-0x1.0000000000001p+0,0x1.fffffffffffffp+1023},ScalarIntervalModel{0x1.0000000000000p-500,0x1.0000000000001p+0,-0x0.0000000000001p-1022,I{-0x1.0000000000001p+0,0x1.0000000000000p+1000},I{-0x1.0000000000000p+1,0x1.0000000000000p-500}},{
        {-0x1.0000000000001p+0,std::nullopt,0U,S::enclosed,true,false,false,false,false,I{-0x1.0000000000002p+1,0x1.0000000000001p+1000},I{-0x1.0000000000001p+1,0x1.0000000000000p+1000},64U,64U,I{-0x1.0000000000002p+1,0x1.0000000000001p+1000},1U,std::nullopt},
        {-0x1.fffffffffffffp+1023,-0x0.0000000000001p-1022,1U,S::no_finite_enclosure,false,false,true,false,false,std::nullopt,std::nullopt,0U,0U,I{-0x1.0000000000002p+1,0x1.0000000000001p+1000},1U,std::nullopt},
        {0x1.0000000000000p-500,0x1.0000000000000p+0,1U,S::inconsistent,true,false,true,false,true,std::nullopt,std::nullopt,0U,0U,std::nullopt,2U,std::size_t{1U}},
        {0x1.0000000000000p+1,std::nullopt,2U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,3U,std::size_t{1U}},
    }},
    {"focused_random_30",I{0x0.0000000000001p-1022,0x1.0000000000000p+0},ScalarIntervalModel{-0x0.0p+0,-0x1.0000000000000p-1,-0x1.0000000000000p+0,I{-0x1.0000000000000p-2,0x1.0000000000001p+0},I{0x0.0p+0,0x1.0000000000000p+1}},{
        {0x1.0000000000001p+0,std::nullopt,0U,S::enclosed,true,false,false,false,false,I{-0x1.8000000000001p-1,0x1.0000000000001p-1},I{-0x1.8000000000001p-1,0x1.0000000000001p-1},56U,63U,I{-0x1.8000000000001p-1,0x1.0000000000001p-1},1U,std::nullopt},
        {-0x1.0000000000000p+0,0x1.0000000000000p-2,1U,S::enclosed,true,false,true,false,false,I{0x1.0000000000000p-2,0x1.8000000000001p+0},I{0x1.0000000000000p-2,0x1.8000000000001p+0},64U,64U,I{0x1.0000000000000p-2,0x1.8000000000001p+0},2U,std::nullopt},
        {0x1.0000000000000p+0,0x1.0000000000000p+0,2U,S::enclosed,true,false,true,false,false,I{-0x1.8000000000000p-1,0x1.0000000000002p-1},I{-0x1.8000000000000p-1,0x1.0000000000002p-1},64U,64U,I{-0x1.8000000000000p-1,0x1.0000000000002p-1},3U,std::nullopt},
        {-0x1.0000000000000p+1,std::nullopt,3U,S::enclosed,true,false,false,false,false,I{0x1.8000000000000p-1,0x1.0000000000001p+1},I{0x1.8000000000000p-1,0x1.0000000000000p+1},64U,64U,I{0x1.8000000000000p-1,0x1.0000000000001p+1},4U,std::nullopt},
        {-0x1.0000000000000p-1,-0x1.0000000000000p+2,4U,S::inconsistent,true,false,true,true,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,5U,std::size_t{4U}},
        {0x1.0000000000000p+1,-0x1.0000000000000p+1,5U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,6U,std::size_t{4U}},
    }},
    {"focused_random_31",I{-0x0.0000000000001p-1022,0x1.0000000000001p+0},ScalarIntervalModel{0x1.0000000000000p+0,0x1.0000000000000p+1,-0x1.0000000000000p-500,I{-0x1.0000000000001p+0,0x1.0000000000000p+1000},I{-0x1.0000000000000p+1000,-0x1.0000000000001p+0}},{
        {0x1.0000000000000p+500,std::nullopt,0U,S::enclosed,true,false,false,false,false,I{0x1.fffffffffffffp+500,0x1.0000000000001p+1000},I{0x1.0000000000000p+501,0x1.0000000000000p+1000},64U,64U,I{0x1.fffffffffffffp+500,0x1.0000000000001p+1000},1U,std::nullopt},
        {0x1.0000000000001p+0,-0x1.0000000000000p-500,1U,S::inconsistent,true,false,true,false,true,std::nullopt,std::nullopt,0U,0U,std::nullopt,2U,std::size_t{1U}},
        {0x1.0000000000000p+1,0x1.0000000000000p+500,2U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,3U,std::size_t{1U}},
        {0x1.0000000000000p+1,std::nullopt,3U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,4U,std::size_t{1U}},
        {-0x0.0000000000001p-1022,0x1.0000000000001p+0,4U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,5U,std::size_t{1U}},
        {0x0.0p+0,-0x1.fffffffffffffp+1023,5U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,6U,std::size_t{1U}},
        {0x1.0000000000000p-500,std::nullopt,6U,S::inconsistent,true,true,false,false,false,std::nullopt,std::nullopt,0U,0U,std::nullopt,7U,std::size_t{1U}},
    }},
};
void verify_update(const ScalarIntervalUpdate& a,const Row& r,bool step){
    check(a.sample_index==r.index,"update index");check(a.status==r.status,"classification");
    check(a.advanced==(step&&r.advanced),"advanced");check(a.previously_inconsistent==r.previous,"prior latch");
    check(a.measurement_used==r.used,"measurement used");check(a.tightened_lower==r.tl,"lower tightened");check(a.tightened_upper==r.tu,"upper tightened");
    check(same(a.enclosure,r.out),"outward bits");check(same(a.represented_points,r.inner),"inward bits");
    check(a.lower_lattice_midpoints==r.midlo,"lower exact lattice count");check(a.upper_lattice_midpoints==r.midhi,"upper exact lattice count");
    check(a.lower_lattice_midpoints<=64U,"lower bounded work");check(a.upper_lattice_midpoints<=64U,"upper bounded work");
}
void verify_state(const ScalarIntervalStateEstimator& f,const std::optional<I>& prior,std::size_t index,std::optional<std::size_t> conflict){
    check(same(f.interval(),prior),"stored interval bits");check(f.sample_index()==index,"stored index");check(f.first_conflicting_step()==conflict,"stored first contradiction");
}
template<class E,class F> void rejects(F&& f){bool yes=false;try{f();}catch(const E&){yes=true;}check(yes,"expected rejection type");}
} // namespace
int main(){
    try{
        check(std::fegetround()==FE_TONEAREST,"initial nearest mode");
        std::size_t attempts=0;
        for(const auto& c:cases){
            ScalarIntervalStateEstimator f(c.prior,c.model);
            verify_state(f,canon(c.prior),0U,std::nullopt);check(model_same(f.model(),c.model),"fixed model bits");
            for(const auto& row:c.rows){
                ++attempts;const auto before=f.interval();const auto idx=f.sample_index();const auto conflict=f.first_conflicting_step();
                verify_update(f.preview(row.input,row.measurement),row,false);verify_state(f,before,idx,conflict);
                verify_update(f.step(row.input,row.measurement),row,true);verify_state(f,row.stored,row.index_after,row.first_conflict);
            }
            const auto prior=f.interval();const auto idx=f.sample_index();const auto first=f.first_conflicting_step();
            auto copy=f;f.reset(c.prior);verify_state(f,canon(c.prior),0U,std::nullopt);
            verify_state(copy,prior,idx,first);check(model_same(f.model(),c.model)&&model_same(copy.model(),c.model),"copies fixed model");
        }
        const auto inf=std::numeric_limits<double>::infinity(),nan=std::numeric_limits<double>::quiet_NaN();
        ScalarIntervalModel model;ScalarIntervalStateEstimator f({0.,0.},model);
        rejects<std::invalid_argument>([&]{ScalarIntervalStateEstimator bad({1.,0.},model);});
        rejects<std::invalid_argument>([&]{ScalarIntervalStateEstimator bad({0.,inf},model);});
        for(auto bad:{nan,inf,-inf}){
            auto m=model;m.a=bad;rejects<std::invalid_argument>([&]{ScalarIntervalStateEstimator wrong({0.,1.},m);});
            m=model;m.b=bad;rejects<std::invalid_argument>([&]{ScalarIntervalStateEstimator wrong({0.,1.},m);});
            m=model;m.c=bad;rejects<std::invalid_argument>([&]{ScalarIntervalStateEstimator wrong({0.,1.},m);});
            m=model;m.process_error={0.,bad};rejects<std::invalid_argument>([&]{ScalarIntervalStateEstimator wrong({0.,1.},m);});
            m=model;m.measurement_error={bad,0.};rejects<std::invalid_argument>([&]{ScalarIntervalStateEstimator wrong({0.,1.},m);});
        }
        auto m=model;m.process_error={1.,0.};rejects<std::invalid_argument>([&]{ScalarIntervalStateEstimator wrong({0.,1.},m);});
        m=model;m.measurement_error={0.,-1.};rejects<std::invalid_argument>([&]{ScalarIntervalStateEstimator wrong({0.,1.},m);});
        const auto good=f.step(1.,1.);check(good.advanced&&same(good.enclosure,I{1.,1.}),"simple exact fixture");
        for(auto bad:{nan,inf,-inf}){
            rejects<std::invalid_argument>([&]{(void)f.step(bad);});rejects<std::invalid_argument>([&]{(void)f.preview(bad,0.);});
            rejects<std::invalid_argument>([&]{(void)f.step(0.,bad);});rejects<std::invalid_argument>([&]{(void)f.preview(0.,bad);});
            rejects<std::invalid_argument>([&]{f.reset({0.,bad});});verify_state(f,I{1.,1.},1U,std::nullopt);
        }
        rejects<std::invalid_argument>([&]{f.reset({2.,1.});});verify_state(f,I{1.,1.},1U,std::nullopt);
        const auto bad=f.step(0.,2.);check(bad.advanced&&bad.status==S::inconsistent,"exact inconsistent update");verify_state(f,std::nullopt,2U,1U);
        rejects<std::invalid_argument>([&]{(void)f.step(nan);});rejects<std::invalid_argument>([&]{(void)f.step(0.,nan);});verify_state(f,std::nullopt,2U,1U);
        const auto ignored=f.step(1.,1.);check(ignored.advanced&&ignored.previously_inconsistent&&!ignored.measurement_used,"latched valid input ignored");verify_state(f,std::nullopt,3U,1U);
        f.reset({1.,1.});verify_state(f,I{1.,1.},0U,std::nullopt);
        for(int mode:{FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}){
            if(std::fesetround(mode)!=0)continue;
            rejects<std::runtime_error>([&]{ScalarIntervalStateEstimator wrong({0.,1.},model);});
            rejects<std::runtime_error>([&]{(void)f.preview(0.,1.);});rejects<std::runtime_error>([&]{(void)f.step(0.,1.);});
            rejects<std::runtime_error>([&]{f.reset({2.,2.});});
            const bool restored=std::fesetround(FE_TONEAREST)==0;check(restored,"restore focused environment");verify_state(f,I{1.,1.},0U,std::nullopt);
        }
        std::cout<<controls<<" scalar interval state estimation controls passed across "<<cases.size()<<" scenarios / "<<attempts<<" attempts\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<"scalar interval state estimation failure after "<<controls<<": "<<e.what()<<'\n';return 1;}
}
