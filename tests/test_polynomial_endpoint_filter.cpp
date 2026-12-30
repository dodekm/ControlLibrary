#include <control_library/polynomial_endpoint_filter.hpp>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace control_library;
std::size_t controls=0;
std::string location;
void check(bool pass,const char* why){++controls;if(!pass)throw std::runtime_error(location+": "+why);}
bool raw_equal(double a,double b){std::uint64_t x{},y{};std::memcpy(&x,&a,sizeof(x));std::memcpy(&y,&b,sizeof(y));return x==y;}
struct Expected{std::size_t index;double value,slope;bool value_outside,slope_outside,value_interior,slope_interior;};
struct Row{double sample;Expected result;};
struct Case{const char* name;PolynomialEndpointFilterOptions options;std::vector<double> history;std::vector<Row> rows;};
const std::vector<Case> fixtures={
    {"empty stream",{2,EndpointPolynomialDegree::linear,0x1.0000000000000p+0,8},{0x0.0p+0},{
    }},
    {"linear N2 exact value and difference",{2,EndpointPolynomialDegree::linear,0x1.0000000000000p-1,8},{0x1.0000000000000p+0},{
        {0x1.0000000000000p+1,{0,0x1.0000000000000p+1,0x1.0000000000000p+1,false,false,true,true}},
        {0x1.0000000000000p+2,{1,0x1.0000000000000p+2,0x1.0000000000000p+2,false,false,true,true}},
        {0x0.0p+0,{2,0x0.0p+0,-0x1.0000000000000p+3,false,false,false,true}},
        {-0x1.0000000000000p+0,{3,-0x1.0000000000000p+0,-0x1.0000000000000p+1,false,false,true,true}},
    }},
    {"quadratic N3 interpolating endpoint",{3,EndpointPolynomialDegree::quadratic,0x1.0000000000000p+0,8},{0x1.0000000000000p+0,0x1.0000000000000p+2},{
        {0x1.2000000000000p+3,{0,0x1.2000000000000p+3,0x1.8000000000000p+2,false,false,true,true}},
        {0x1.0000000000000p+4,{1,0x1.0000000000000p+4,0x1.0000000000000p+3,false,false,true,true}},
        {0x1.9000000000000p+4,{2,0x1.9000000000000p+4,0x1.4000000000000p+3,false,false,true,true}},
        {0x1.2000000000000p+5,{3,0x1.2000000000000p+5,0x1.8000000000000p+3,false,false,true,true}},
    }},
    {"linear polynomial reproduced through degree1",{5,EndpointPolynomialDegree::linear,0x1.0000000000000p-2,8},{-0x1.0000000000000p+0,-0x1.0000000000000p-1,0x0.0p+0,0x1.0000000000000p-1},{
        {0x1.0000000000000p+0,{0,0x1.0000000000000p+0,0x1.0000000000000p+1,false,false,true,true}},
        {0x1.8000000000000p+0,{1,0x1.8000000000000p+0,0x1.0000000000000p+1,false,false,true,true}},
        {0x1.0000000000000p+1,{2,0x1.0000000000000p+1,0x1.0000000000000p+1,false,false,true,true}},
        {0x1.4000000000000p+1,{3,0x1.4000000000000p+1,0x1.0000000000000p+1,false,false,true,true}},
        {0x1.8000000000000p+1,{4,0x1.8000000000000p+1,0x1.0000000000000p+1,false,false,true,true}},
        {0x1.c000000000000p+1,{5,0x1.c000000000000p+1,0x1.0000000000000p+1,false,false,true,true}},
        {0x1.0000000000000p+2,{6,0x1.0000000000000p+2,0x1.0000000000000p+1,false,false,true,true}},
        {0x1.2000000000000p+2,{7,0x1.2000000000000p+2,0x1.0000000000000p+1,false,false,true,true}},
        {0x1.4000000000000p+2,{8,0x1.4000000000000p+2,0x1.0000000000000p+1,false,false,true,true}},
        {0x1.6000000000000p+2,{9,0x1.6000000000000p+2,0x1.0000000000000p+1,false,false,true,true}},
    }},
    {"quadratic polynomial reproduced through degree2",{7,EndpointPolynomialDegree::quadratic,0x1.0000000000000p-2,8},{0x1.a000000000000p+3,0x1.3800000000000p+3,0x1.c000000000000p+2,0x1.3000000000000p+2,0x1.8000000000000p+1,0x1.c000000000000p+0},{
        {0x1.0000000000000p+0,{0,0x1.0000000000000p+0,-0x1.0000000000000p+1,false,false,true,true}},
        {0x1.8000000000000p-1,{1,0x1.8000000000000p-1,0x0.0p+0,false,false,true,false}},
        {0x1.0000000000000p+0,{2,0x1.0000000000000p+0,0x1.0000000000000p+1,false,false,true,true}},
        {0x1.c000000000000p+0,{3,0x1.c000000000000p+0,0x1.0000000000000p+2,false,false,true,true}},
        {0x1.8000000000000p+1,{4,0x1.8000000000000p+1,0x1.8000000000000p+2,false,false,true,true}},
        {0x1.3000000000000p+2,{5,0x1.3000000000000p+2,0x1.0000000000000p+3,false,false,true,true}},
        {0x1.c000000000000p+2,{6,0x1.c000000000000p+2,0x1.4000000000000p+3,false,false,true,true}},
        {0x1.3800000000000p+3,{7,0x1.3800000000000p+3,0x1.8000000000000p+3,false,false,true,true}},
        {0x1.a000000000000p+3,{8,0x1.a000000000000p+3,0x1.c000000000000p+3,false,false,true,true}},
        {0x1.0c00000000000p+4,{9,0x1.0c00000000000p+4,0x1.0000000000000p+4,false,false,true,true}},
        {0x1.5000000000000p+4,{10,0x1.5000000000000p+4,0x1.2000000000000p+4,false,false,true,true}},
        {0x1.9c00000000000p+4,{11,0x1.9c00000000000p+4,0x1.4000000000000p+4,false,false,true,true}},
    }},
    {"quadratic fit linear signal",{6,EndpointPolynomialDegree::quadratic,0x1.0000000000000p+1,0},{0x1.5000000000000p+2,0x1.4000000000000p+2,0x1.3000000000000p+2,0x1.2000000000000p+2,0x1.1000000000000p+2},{
        {0x1.0000000000000p+2,{0,0x1.0000000000000p+2,-0x1.0000000000000p-3,false,false,true,true}},
        {0x1.e000000000000p+1,{1,0x1.e000000000000p+1,-0x1.0000000000000p-3,false,false,true,true}},
        {0x1.c000000000000p+1,{2,0x1.c000000000000p+1,-0x1.0000000000000p-3,false,false,true,true}},
        {0x1.a000000000000p+1,{3,0x1.a000000000000p+1,-0x1.0000000000000p-3,false,false,true,true}},
        {0x1.8000000000000p+1,{4,0x1.8000000000000p+1,-0x1.0000000000000p-3,false,false,true,true}},
        {0x1.6000000000000p+1,{5,0x1.6000000000000p+1,-0x1.0000000000000p-3,false,false,true,true}},
        {0x1.4000000000000p+1,{6,0x1.4000000000000p+1,-0x1.0000000000000p-3,false,false,true,true}},
        {0x1.2000000000000p+1,{7,0x1.2000000000000p+1,-0x1.0000000000000p-3,false,false,true,true}},
        {0x1.0000000000000p+1,{8,0x1.0000000000000p+1,-0x1.0000000000000p-3,false,false,true,true}},
        {0x1.c000000000000p+0,{9,0x1.c000000000000p+0,-0x1.0000000000000p-3,false,false,true,true}},
    }},
    {"constant maximum finite exact slope zero",{5,EndpointPolynomialDegree::quadratic,0x1.0000000000000p+0,8},{0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023},{
        {0x1.fffffffffffffp+1023,{0,0x1.fffffffffffffp+1023,0x0.0p+0,false,false,false,false}},
        {0x1.fffffffffffffp+1023,{1,0x1.fffffffffffffp+1023,0x0.0p+0,false,false,false,false}},
        {0x1.fffffffffffffp+1023,{2,0x1.fffffffffffffp+1023,0x0.0p+0,false,false,false,false}},
        {0x1.fffffffffffffp+1023,{3,0x1.fffffffffffffp+1023,0x0.0p+0,false,false,false,false}},
        {0x1.fffffffffffffp+1023,{4,0x1.fffffffffffffp+1023,0x0.0p+0,false,false,false,false}},
        {0x1.fffffffffffffp+1023,{5,0x1.fffffffffffffp+1023,0x0.0p+0,false,false,false,false}},
        {0x1.fffffffffffffp+1023,{6,0x1.fffffffffffffp+1023,0x0.0p+0,false,false,false,false}},
        {0x1.fffffffffffffp+1023,{7,0x1.fffffffffffffp+1023,0x0.0p+0,false,false,false,false}},
    }},
    {"constant negative maximum finite",{7,EndpointPolynomialDegree::linear,0x0.0000000000001p-1022,0},{-0x1.fffffffffffffp+1023,-0x1.fffffffffffffp+1023,-0x1.fffffffffffffp+1023,-0x1.fffffffffffffp+1023,-0x1.fffffffffffffp+1023,-0x1.fffffffffffffp+1023},{
        {-0x1.fffffffffffffp+1023,{0,-0x1.fffffffffffffp+1023,0x0.0p+0,false,false,false,false}},
        {-0x1.fffffffffffffp+1023,{1,-0x1.fffffffffffffp+1023,0x0.0p+0,false,false,false,false}},
        {-0x1.fffffffffffffp+1023,{2,-0x1.fffffffffffffp+1023,0x0.0p+0,false,false,false,false}},
    }},
    {"signed zero exact mathematical zero",{5,EndpointPolynomialDegree::quadratic,0x1.0000000000000p+0,8},{-0x0.0p+0,0x0.0p+0,-0x0.0p+0,0x0.0p+0},{
        {-0x0.0p+0,{0,0x0.0p+0,0x0.0p+0,false,false,false,false}},
        {0x0.0p+0,{1,0x0.0p+0,0x0.0p+0,false,false,false,false}},
        {-0x0.0p+0,{2,0x0.0p+0,0x0.0p+0,false,false,false,false}},
    }},
    {"positive half-subnormal slope tie",{2,EndpointPolynomialDegree::linear,0x1.0000000000000p+1,0},{0x0.0p+0},{
        {0x0.0000000000001p-1022,{0,0x0.0000000000001p-1022,0x0.0p+0,false,false,true,true}},
        {0x0.0p+0,{1,0x0.0p+0,-0x0.0p+0,false,false,false,true}},
    }},
    {"negative half-subnormal slope tie",{2,EndpointPolynomialDegree::linear,0x1.0000000000000p+1,8},{0x0.0p+0},{
        {-0x0.0000000000001p-1022,{0,-0x0.0000000000001p-1022,-0x0.0p+0,false,false,true,true}},
        {0x0.0p+0,{1,0x0.0p+0,0x0.0p+0,false,false,false,true}},
    }},
    {"positive slope underflow despite finite endpoint",{2,EndpointPolynomialDegree::linear,0x1.fffffffffffffp+1023,8},{0x0.0p+0},{
        {0x0.0000000000001p-1022,{0,0x0.0000000000001p-1022,0x0.0p+0,false,false,true,true}},
        {0x0.0p+0,{1,0x0.0p+0,-0x0.0p+0,false,false,false,true}},
        {0x0.0000000000004p-1022,{2,0x0.0000000000004p-1022,0x0.0p+0,false,false,true,true}},
    }},
    {"negative slope underflow despite finite endpoint",{2,EndpointPolynomialDegree::linear,0x1.fffffffffffffp+1023,0},{0x0.0p+0},{
        {-0x0.0000000000001p-1022,{0,-0x0.0000000000001p-1022,-0x0.0p+0,false,false,true,true}},
        {0x0.0p+0,{1,0x0.0p+0,0x0.0p+0,false,false,false,true}},
        {-0x0.0000000000004p-1022,{2,-0x0.0000000000004p-1022,-0x0.0p+0,false,false,true,true}},
    }},
    {"physical slope overflow and chronology",{2,EndpointPolynomialDegree::linear,0x0.0000000000001p-1022,8},{0x0.0p+0},{
        {0x1.fffffffffffffp+1023,{0,0x1.fffffffffffffp+1023,std::numeric_limits<double>::infinity(),false,true,false,false}},
        {0x1.fffffffffffffp+1023,{1,0x1.fffffffffffffp+1023,0x0.0p+0,false,false,false,false}},
        {0x0.0p+0,{2,0x0.0p+0,-std::numeric_limits<double>::infinity(),false,true,false,false}},
        {0x0.0p+0,{3,0x0.0p+0,0x0.0p+0,false,false,false,false}},
    }},
    {"positive overflow midpoint ties to infinity",{2,EndpointPolynomialDegree::linear,0x1.0000000000000p+0,0},{-0x1.0000000000000p+970},{
        {0x1.fffffffffffffp+1023,{0,0x1.fffffffffffffp+1023,std::numeric_limits<double>::infinity(),false,true,false,false}},
        {-0x1.fffffffffffffp+1023,{1,-0x1.fffffffffffffp+1023,-std::numeric_limits<double>::infinity(),false,true,false,false}},
    }},
    {"negative overflow midpoint ties to infinity",{2,EndpointPolynomialDegree::linear,0x1.0000000000000p+0,8},{0x1.0000000000000p+970},{
        {-0x1.fffffffffffffp+1023,{0,-0x1.fffffffffffffp+1023,-std::numeric_limits<double>::infinity(),false,true,false,false}},
        {0x1.fffffffffffffp+1023,{1,0x1.fffffffffffffp+1023,std::numeric_limits<double>::infinity(),false,true,false,false}},
    }},
    {"positive beyond finite endpoint rounds finite max",{2,EndpointPolynomialDegree::linear,0x1.0000000000000p+0,8},{-0x1.fffffffffffffp+969},{
        {0x1.fffffffffffffp+1023,{0,0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023,false,true,false,false}},
    }},
    {"negative beyond finite endpoint rounds finite max",{2,EndpointPolynomialDegree::linear,0x1.0000000000000p+0,0},{0x1.fffffffffffffp+969},{
        {-0x1.fffffffffffffp+1023,{0,-0x1.fffffffffffffp+1023,-0x1.fffffffffffffp+1023,false,true,false,false}},
    }},
    {"value and derivative distinct range status",{3,EndpointPolynomialDegree::linear,0x1.0000000000000p+0,8},{-0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023},{
        {0x1.fffffffffffffp+1023,{0,std::numeric_limits<double>::infinity(),0x1.fffffffffffffp+1023,true,false,false,false}},
        {0x0.0p+0,{1,0x1.5555555555555p+1021,-0x1.fffffffffffffp+1022,false,false,true,true}},
        {-0x1.fffffffffffffp+1023,{2,-0x1.fffffffffffffp+1023,-0x1.fffffffffffffp+1023,false,false,false,false}},
        {0x1.fffffffffffffp+1023,{3,0x1.fffffffffffffp+1022,0x1.fffffffffffffp+1022,false,false,true,true}},
    }},
    {"value beyond endpoint rounds finite max",{3,EndpointPolynomialDegree::linear,0x1.0000000000000p+0,0},{0x1.ffffffffffffep+1023,0x1.fffffffffffffp+1023},{
        {0x1.fffffffffffffp+1023,{0,0x1.fffffffffffffp+1023,0x1.0000000000000p+970,true,false,false,true}},
    }},
    {"negative value beyond endpoint rounds finite max",{3,EndpointPolynomialDegree::linear,0x1.0000000000000p+0,8},{-0x1.ffffffffffffep+1023,-0x1.fffffffffffffp+1023},{
        {-0x1.fffffffffffffp+1023,{0,-0x1.fffffffffffffp+1023,-0x1.0000000000000p+970,true,false,false,true}},
    }},
    {"signed weights extreme endpoint overshoot",{5,EndpointPolynomialDegree::quadratic,0x1.0000000000000p+0,8},{0x1.fffffffffffffp+1023,-0x1.fffffffffffffp+1023,-0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023},{
        {0x1.fffffffffffffp+1023,{0,std::numeric_limits<double>::infinity(),std::numeric_limits<double>::infinity(),true,true,false,false}},
        {-0x1.fffffffffffffp+1023,{1,-0x1.5075075075074p+1023,-std::numeric_limits<double>::infinity(),false,true,true,false}},
        {0x1.fffffffffffffp+1023,{2,0x1.41d41d41d41d3p+1022,-0x1.7c57c57c57c57p+1022,false,false,true,true}},
        {0x0.0p+0,{3,0x1.2492492492492p+1022,0x1.7c57c57c57c57p+1022,false,false,true,true}},
    }},
    {"exact value cancellation tiny offset",{3,EndpointPolynomialDegree::linear,0x1.0000000000000p+0,8},{0x1.4000000000000p+502,0x0.0000000000001p-1022},{
        {0x1.0000000000000p+500,{0,0x0.0p+0,-0x1.0000000000000p+501,false,false,true,true}},
        {0x0.0p+0,{1,0x1.5555555555555p+498,-0x0.0p+0,false,false,true,true}},
        {0x0.0000000000001p-1022,{2,-0x1.5555555555555p+497,-0x1.0000000000000p+499,false,false,true,true}},
    }},
    {"severe slope cancellation common offset",{5,EndpointPolynomialDegree::quadratic,0x1.0000000000000p+0,0},{0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023},{
        {0x1.fffffffffffffp+1023,{0,0x1.fffffffffffffp+1023,0x0.0p+0,false,false,false,false}},
        {0x1.ffffffffffffep+1023,{1,0x1.ffffffffffffep+1023,-0x1.8af8af8af8af9p+970,false,false,true,true}},
        {0x1.fffffffffffffp+1023,{2,0x1.fffffffffffffp+1023,0x1.7c57c57c57c58p+968,false,false,true,true}},
        {0x1.ffffffffffffep+1023,{3,0x1.ffffffffffffep+1023,-0x1.999999999999ap+968,false,false,true,true}},
        {0x1.fffffffffffffp+1023,{4,0x1.fffffffffffffp+1023,0x1.2492492492492p+970,false,false,true,true}},
    }},
    {"extreme sampling period with finite derivative",{2,EndpointPolynomialDegree::linear,0x1.fffffffffffffp+1023,0},{-0x1.fffffffffffffp+1023},{
        {0x1.fffffffffffffp+1023,{0,0x1.fffffffffffffp+1023,0x1.0000000000000p+1,false,false,false,true}},
        {0x0.0p+0,{1,0x0.0p+0,-0x1.0000000000000p+0,false,false,false,true}},
        {-0x1.fffffffffffffp+1023,{2,-0x1.fffffffffffffp+1023,-0x1.0000000000000p+0,false,false,false,true}},
    }},
    {"subnormal denominator factor after weighting",{3,EndpointPolynomialDegree::quadratic,0x0.0000000000001p-1022,0},{0x0.0000000000001p-1022,0x0.0000000000002p-1022},{
        {0x0.0000000000003p-1022,{0,0x0.0000000000003p-1022,0x1.0000000000000p+0,false,false,true,true}},
        {0x0.0000000000004p-1022,{1,0x0.0000000000004p-1022,0x1.0000000000000p+0,false,false,true,true}},
        {0x0.0000000000005p-1022,{2,0x0.0000000000005p-1022,0x1.0000000000000p+0,false,false,true,true}},
    }},
    {"integer-coordinate nonzero derivative near zero",{5,EndpointPolynomialDegree::linear,0x1.fffffffffffffp+1023,8},{0x0.0p+0,0x0.0000000000001p-1022,0x0.0000000000002p-1022,0x0.0000000000003p-1022},{
        {0x0.0000000000004p-1022,{0,0x0.0000000000004p-1022,0x0.0p+0,false,false,true,true}},
        {0x0.0000000000005p-1022,{1,0x0.0000000000005p-1022,0x0.0p+0,false,false,true,true}},
        {0x0.0000000000006p-1022,{2,0x0.0000000000006p-1022,0x0.0p+0,false,false,true,true}},
    }},
    {"phase ring chronology with signed weight overshoot",{4,EndpointPolynomialDegree::linear,0x1.0000000000000p+0,8},{0x1.0000000000000p+2,0x1.8000000000000p+1,0x1.0000000000000p+1},{
        {0x1.2000000000000p+3,{0,0x1.a666666666666p+2,0x1.6666666666666p+0,false,false,true,true}},
        {0x1.0000000000000p+0,{1,0x1.f333333333333p+1,0x1.999999999999ap-4,false,false,true,true}},
        {-0x1.0000000000000p+0,{2,0x1.999999999999ap-3,-0x1.b333333333333p+0,false,false,true,true}},
        {0x0.0p+0,{3,-0x1.0cccccccccccdp+1,-0x1.7333333333333p+1,false,false,true,true}},
        {0x1.4000000000000p+3,{4,0x1.acccccccccccdp+2,0x1.6666666666666p+1,false,false,true,true}},
        {0x1.4000000000000p+2,{5,0x1.ecccccccccccdp+2,0x1.6666666666666p+1,false,false,true,true}},
        {0x1.0000000000000p+0,{6,0x1.d99999999999ap+1,-0x1.999999999999ap-3,false,false,true,true}},
        {-0x1.0000000000000p+1,{7,-0x1.4000000000000p+1,-0x1.0000000000000p+2,false,false,true,true}},
        {0x1.8000000000000p+1,{8,0x1.999999999999ap-2,-0x1.ccccccccccccdp-1,false,false,true,true}},
        {0x1.0000000000000p+3,{9,0x1.999999999999ap+2,0x1.4cccccccccccdp+1,false,false,true,true}},
    }},
    {"nonuniform raw data quadratic local fit",{6,EndpointPolynomialDegree::quadratic,0x1.0000000000000p-3,0},{0x1.0000000000000p+0,0x1.2000000000000p+3,0x1.8000000000000p+1,-0x1.0000000000000p+2,0x1.0000000000000p+3},{
        {0x0.0p+0,{0,0x1.4924924924925p+0,-0x1.2492492492492p+3,false,false,true,true}},
        {-0x1.8000000000000p+1,{1,-0x1.4000000000000p+0,-0x1.4af8af8af8af9p+2,false,false,true,true}},
        {0x1.8000000000000p+2,{2,0x1.c924924924925p+1,0x1.0924924924925p+4,false,false,true,true}},
        {0x1.2000000000000p+3,{3,0x1.0124924924925p+3,0x1.d3a83a83a83a8p+4,false,false,true,true}},
        {0x1.0000000000000p+0,{4,0x1.4000000000000p+2,0x1.15f15f15f15f1p+4,false,false,true,true}},
        {0x0.0p+0,{5,-0x1.b6db6db6db6dbp-3,-0x1.3000000000000p+5,false,false,true,true}},
        {-0x1.0000000000000p+3,{6,-0x1.1a49249249249p+3,-0x1.4f33333333333p+6,false,false,true,true}},
    }},
    {"one endpoint weighted term underflows before sum",{7,EndpointPolynomialDegree::quadratic,0x1.0000000000000p+0,8},{0x0.0000000000001p-1022,-0x0.0000000000001p-1022,0x0.0000000000001p-1022,-0x0.0000000000001p-1022,0x0.0000000000001p-1022,-0x0.0000000000001p-1022},{
        {0x0.0000000000001p-1022,{0,0x0.0000000000001p-1022,0x0.0000000000001p-1022,false,false,true,true}},
        {0x0.0p+0,{1,0x0.0p+0,-0x0.0p+0,false,false,true,true}},
        {-0x0.0000000000001p-1022,{2,-0x0.0000000000001p-1022,-0x0.0p+0,false,false,true,true}},
    }},
    {"ordinary-0",{4,EndpointPolynomialDegree::quadratic,0x1.0000000000000p-3,0},{-0x1.8800000000000p+2,-0x1.d400000000000p+3,0x1.2800000000000p+2},{
        {-0x1.f000000000000p+2,{0,-0x1.3200000000000p+2,-0x1.7800000000000p+3,false,false,true,true}},
        {0x1.ec00000000000p+3,{1,0x1.809999999999ap+3,0x1.5566666666666p+6,false,false,true,true}},
        {0x1.f800000000000p+2,{2,0x1.65ccccccccccdp+3,0x1.bc66666666666p+5,false,false,true,true}},
    }},
    {"ordinary-1",{10,EndpointPolynomialDegree::linear,0x1.0000000000000p+2,8},{0x1.9800000000000p+3,-0x1.1800000000000p+3,0x1.4400000000000p+3,-0x1.2c00000000000p+3,-0x1.c000000000000p+1,0x1.ac00000000000p+3,0x1.c000000000000p+3,-0x1.6c00000000000p+3,0x1.5000000000000p+2},{
        {0x1.3800000000000p+2,{0,0x1.7586fb586fb58p+1,0x1.48ebd48ebd48fp-7,false,false,true,true}},
        {-0x1.5800000000000p+3,{1,0x1.0ba2e8ba2e8bap-2,-0x1.cb3f9cb3f9cb4p-8,false,false,true,true}},
        {-0x1.9800000000000p+3,{2,-0x1.86b0df6b0df6bp+2,-0x1.5a91d7a91d7a9p-2,false,false,true,true}},
        {-0x1.d000000000000p+1,{3,-0x1.54ccccccccccdp+2,-0x1.c000000000000p-3,false,false,true,true}},
    }},
    {"ordinary-2",{9,EndpointPolynomialDegree::linear,0x1.0000000000000p+0,8},{-0x1.8000000000000p-2,0x1.e400000000000p+3,0x1.e000000000000p+0,0x1.8800000000000p+2,0x1.2c00000000000p+3,-0x1.1000000000000p+2,-0x1.4800000000000p+2,0x1.b800000000000p+3},{
        {0x1.9400000000000p+3,{0,0x1.c19999999999ap+2,0x1.9111111111111p-2,false,false,true,true}},
        {0x1.d000000000000p+1,{1,0x1.424fa4fa4fa50p+2,-0x1.bbbbbbbbbbbbcp-3,false,false,true,true}},
        {0x1.c800000000000p+3,{2,0x1.47a4fa4fa4fa5p+3,0x1.1bbbbbbbbbbbcp+0,false,false,true,true}},
        {-0x1.1800000000000p+3,{3,0x1.eeeeeeeeeeeefp+1,-0x1.8444444444444p-3,false,false,true,true}},
    }},
    {"ordinary-3",{2,EndpointPolynomialDegree::linear,0x1.0000000000000p-2,8},{0x1.0400000000000p+3},{
        {0x1.d000000000000p+2,{0,0x1.d000000000000p+2,-0x1.c000000000000p+1,false,false,true,true}},
        {0x1.a000000000000p+3,{1,0x1.a000000000000p+3,0x1.7000000000000p+4,false,false,true,true}},
    }},
    {"ordinary-4",{5,EndpointPolynomialDegree::linear,0x1.0000000000000p+0,0},{-0x1.9000000000000p+1,0x1.9000000000000p+1,-0x1.2000000000000p+1,0x1.6000000000000p+3},{
        {-0x1.f000000000000p+3,{0,-0x1.2e66666666666p+2,-0x1.b000000000000p+0,false,false,true,true}},
        {0x1.5400000000000p+3,{1,0x1.c000000000000p+0,0x1.6666666666666p-3,false,false,true,true}},
        {0x1.6000000000000p+1,{2,0x1.a000000000000p+1,0x1.ecccccccccccdp-1,false,false,true,true}},
        {-0x1.4800000000000p+2,{3,-0x1.0666666666666p+1,-0x1.6666666666666p+0,false,false,true,true}},
    }},
    {"ordinary-5",{3,EndpointPolynomialDegree::linear,0x1.0000000000000p+0,8},{0x1.3000000000000p+2,-0x1.8c00000000000p+3},{
        {-0x1.0800000000000p+3,{0,-0x1.7955555555555p+3,-0x1.a000000000000p+2,false,false,true,true}},
    }},
    {"ordinary-6",{10,EndpointPolynomialDegree::linear,0x1.0000000000000p+0,8},{-0x1.0000000000000p-1,-0x1.3400000000000p+3,0x1.3000000000000p+2,-0x1.0000000000000p+2,0x1.7c00000000000p+3,-0x1.4800000000000p+2,0x1.c800000000000p+2,0x1.5000000000000p+2,-0x1.6000000000000p+3},{
        {0x1.f000000000000p+1,{0,0x1.96b0df6b0df6bp+0,0x1.2dc50adc50adcp-2,false,false,true,true}},
        {0x0.0p+0,{1,0x1.586fb586fb587p+0,0x1.d61bed61bed62p-3,false,false,true,true}},
    }},
    {"ordinary-7",{15,EndpointPolynomialDegree::linear,0x1.0000000000000p+0,8},{0x1.8000000000000p+0,-0x1.9800000000000p+2,0x1.3c00000000000p+3,-0x1.fc00000000000p+3,-0x1.7000000000000p+2,0x1.a000000000000p+2,-0x1.8000000000000p-1,-0x1.5000000000000p+3,0x1.2800000000000p+2,-0x1.1800000000000p+3,0x1.3400000000000p+3,0x1.e000000000000p+1,-0x1.d800000000000p+2,0x1.1c00000000000p+3},{
        {0x1.c000000000000p+1,{0,0x1.3f33333333333p+1,0x1.b249249249249p-2,false,false,true,true}},
        {0x1.a800000000000p+3,{1,0x1.84bbbbbbbbbbcp+2,0x1.a5b6db6db6db7p-1,false,false,true,true}},
        {0x1.3c00000000000p+3,{2,0x1.dfaaaaaaaaaabp+2,0x1.be66666666666p-1,false,false,true,true}},
        {-0x1.1000000000000p+2,{3,0x1.d0ccccccccccdp+2,0x1.f249249249249p-1,false,false,true,true}},
        {0x1.3000000000000p+1,{4,0x1.6344444444444p+2,0x1.1c1d41d41d41dp-1,false,false,true,true}},
        {-0x1.5800000000000p+3,{5,0x1.8fbbbbbbbbbbcp+0,0x1.0af8af8af8af9p-5,false,false,true,true}},
        {-0x1.8000000000000p+1,{6,0x1.3400000000000p+0,0x1.2666666666666p-4,false,false,true,true}},
        {0x1.e400000000000p+3,{7,0x1.1fbbbbbbbbbbcp+2,0x1.9075075075075p-2,false,false,true,true}},
    }},
    {"ordinary-8",{16,EndpointPolynomialDegree::quadratic,0x1.0000000000000p+0,0},{-0x1.5800000000000p+3,0x1.0000000000000p-1,-0x1.ec00000000000p+3,0x1.fc00000000000p+3,-0x1.2000000000000p+0,-0x1.d000000000000p+2,0x1.fc00000000000p+3,0x1.2400000000000p+3,-0x1.0000000000000p+0,0x1.6800000000000p+2,0x1.8000000000000p+1,0x1.4400000000000p+3,0x1.0800000000000p+3,0x1.7c00000000000p+3,0x1.0000000000000p+1},{
        {-0x1.f400000000000p+3,{0,-0x1.1c66e6e6e6e6ep+2,-0x1.cd9e55309e553p+1,false,false,true,true}},
        {0x1.8000000000000p+0,{1,-0x1.f273737373737p+1,-0x1.7cba4c95ba4c9p+1,false,false,true,true}},
        {0x1.3000000000000p+3,{2,-0x1.7e32323232323p-1,-0x1.09b1438cb1439p+1,false,false,true,true}},
        {0x1.a800000000000p+3,{3,0x1.9ffafafafafb0p+2,0x1.9dba4c95ba4c9p-1,false,false,true,true}},
        {-0x1.a400000000000p+3,{4,-0x1.9b2d2d2d2d2d3p+1,-0x1.24d11a3ed11a4p+1,false,false,true,true}},
        {0x1.1000000000000p+2,{5,-0x1.0af0f0f0f0f0fp+0,-0x1.4ef61aacf61abp+0,false,false,true,true}},
        {0x1.7800000000000p+2,{6,0x1.a2dcdcdcdcdcep+1,0x1.5acf61aacf61bp-1,false,false,true,true}},
        {0x1.2000000000000p+2,{7,0x1.ad1e1e1e1e1e2p+1,0x1.81f9f9f9f9fa0p-2,false,false,true,true}},
        {0x1.8000000000000p+2,{8,0x1.15bebebebebecp+2,0x1.e1e8c431e8c43p-2,false,false,true,true}},
        {-0x1.a400000000000p+3,{9,-0x1.f68c8c8c8c8c9p+0,-0x1.b07a310c7a311p-1,false,false,true,true}},
    }},
    {"ordinary-9",{16,EndpointPolynomialDegree::linear,0x1.0000000000000p-2,8},{-0x1.3800000000000p+2,-0x1.6000000000000p+2,-0x1.3400000000000p+3,-0x1.2000000000000p+2,-0x1.7000000000000p+3,-0x1.3000000000000p+2,-0x1.2000000000000p+1,-0x1.d800000000000p+3,0x1.5000000000000p+3,0x1.b000000000000p+3,0x1.a000000000000p+3,-0x1.a000000000000p+3,-0x1.5800000000000p+3,-0x1.2800000000000p+3,-0x1.5000000000000p+3},{
        {0x1.3000000000000p+1,{0,-0x1.2600000000000p+1,0x1.acccccccccccdp-1,false,false,true,true}},
        {0x1.2000000000000p+1,{1,-0x1.074b4b4b4b4b5p+0,0x1.46c6c6c6c6c6cp+0,false,false,true,true}},
        {0x1.a000000000000p+3,{2,0x1.3a3c3c3c3c3c4p+1,0x1.4242424242424p+1,false,false,true,true}},
    }},
    {"ordinary-10",{14,EndpointPolynomialDegree::quadratic,0x1.0000000000000p+2,8},{-0x1.1800000000000p+2,-0x1.3000000000000p+2,0x1.6800000000000p+3,-0x1.0400000000000p+3,0x1.0000000000000p-3,-0x1.d000000000000p+3,-0x1.6000000000000p+1,-0x1.6000000000000p+0,0x1.2000000000000p+1,0x1.0000000000000p+2,0x1.e000000000000p+1,-0x1.1c00000000000p+3,0x1.9c00000000000p+3},{
        {-0x1.8000000000000p+0,{0,0x1.da57c57c57c58p+1,0x1.457d77d77d77dp-2,false,false,true,true}},
        {-0x1.f800000000000p+2,{1,-0x1.9875075075075p-1,-0x1.2561561561561p-5,false,false,true,true}},
        {-0x1.4400000000000p+3,{2,-0x1.3dea0ea0ea0eap+2,-0x1.2fa95a95a95a9p-2,false,false,true,true}},
        {0x1.f000000000000p+3,{3,0x1.9cccccccccccdp+0,-0x1.5daddaddaddaep-6,false,false,true,true}},
        {-0x1.6000000000000p+0,{4,0x1.4d41d41d41d42p-2,-0x1.c5f5df5df5df6p-4,false,false,true,true}},
    }},
    {"ordinary-11",{4,EndpointPolynomialDegree::linear,0x1.0000000000000p+1,8},{-0x1.a800000000000p+2,0x1.2000000000000p+0,0x1.4000000000000p+2},{
        {0x1.8000000000000p-1,{0,0x1.fb33333333333p+1,0x1.4cccccccccccdp+0,false,false,true,true}},
        {0x1.6800000000000p+2,{1,0x1.20ccccccccccdp+2,0x1.d99999999999ap-2,false,false,true,true}},
    }},
    {"ordinary-12",{3,EndpointPolynomialDegree::quadratic,0x1.0000000000000p-2,0},{-0x1.5c00000000000p+3,0x1.2c00000000000p+3},{
        {0x1.f000000000000p+3,{0,0x1.f000000000000p+3,-0x1.e000000000000p+1,false,false,true,true}},
        {0x1.3000000000000p+2,{1,0x1.3000000000000p+2,-0x1.3300000000000p+6,false,false,true,true}},
        {-0x1.cc00000000000p+3,{2,-0x1.cc00000000000p+3,-0x1.7500000000000p+6,false,false,true,true}},
        {-0x1.3400000000000p+3,{3,-0x1.3400000000000p+3,0x1.0b00000000000p+6,false,false,true,true}},
        {-0x1.4000000000000p+1,{4,-0x1.4000000000000p+1,0x1.0a00000000000p+5,false,false,true,true}},
        {0x1.f000000000000p+1,{5,0x1.f000000000000p+1,0x1.8000000000000p+4,false,false,true,true}},
        {0x1.8000000000000p+0,{6,0x1.8000000000000p+0,-0x1.b000000000000p+4,false,false,true,true}},
        {0x1.bc00000000000p+3,{7,0x1.bc00000000000p+3,0x1.3c00000000000p+6,false,false,true,true}},
        {0x1.d800000000000p+3,{8,0x1.d800000000000p+3,-0x1.3800000000000p+4,false,false,true,true}},
        {-0x1.c000000000000p+3,{9,-0x1.c000000000000p+3,-0x1.5c80000000000p+7,false,false,true,true}},
    }},
    {"ordinary-13",{4,EndpointPolynomialDegree::quadratic,0x1.0000000000000p+2,8},{-0x1.8800000000000p+3,0x1.2c00000000000p+3,0x1.9000000000000p+1},{
        {-0x1.5c00000000000p+3,{0,-0x1.7c33333333333p+3,-0x1.aee6666666666p+2,false,false,true,true}},
        {-0x1.a000000000000p+2,{1,-0x1.f39999999999ap+2,0x1.ce66666666666p-2,false,false,true,true}},
        {0x1.8800000000000p+3,{2,0x1.8e66666666666p+3,0x1.bbccccccccccdp+2,false,false,true,true}},
        {-0x1.c000000000000p+3,{3,-0x1.6100000000000p+3,-0x1.6080000000000p+2,false,false,true,true}},
        {-0x1.e000000000000p+3,{4,-0x1.2833333333333p+4,-0x1.3fccccccccccdp+2,false,false,true,true}},
        {-0x1.4000000000000p+3,{5,-0x1.2133333333333p+3,0x1.0a9999999999ap+2,false,false,true,true}},
    }},
    {"ordinary-14",{9,EndpointPolynomialDegree::quadratic,0x1.0000000000000p+2,8},{0x1.d000000000000p+3,-0x1.9800000000000p+3,-0x1.5000000000000p+1,-0x1.8000000000000p-2,-0x1.0000000000000p-2,-0x1.2800000000000p+3,0x1.8000000000000p+3,-0x1.cc00000000000p+3},{
        {-0x1.4000000000000p-1,{0,-0x1.9364d9364d936p+0,0x1.c7c1f07c1f07cp-2,false,false,true,true}},
        {-0x1.d800000000000p+3,{1,-0x1.9d9fce59fce5ap+3,-0x1.90fe72cfe72d0p+0,false,false,true,true}},
        {0x1.1800000000000p+2,{2,-0x1.92b7142b7142bp+1,0x1.3c2d37308a4e7p-3,false,false,true,true}},
        {-0x1.f400000000000p+3,{3,-0x1.4c253c8253c82p+3,-0x1.2a53c8253c825p-1,false,false,true,true}},
        {-0x1.f800000000000p+2,{4,-0x1.382b7142b7143p+3,-0x1.4dcfae6f440b8p-2,false,false,true,true}},
        {0x1.4000000000000p+2,{5,-0x1.74c0634c0634cp-1,0x1.a61b0a6ad538fp-1,false,false,true,true}},
    }},
    {"ordinary-15",{6,EndpointPolynomialDegree::quadratic,0x1.0000000000000p-2,8},{0x1.0000000000000p-3,0x1.8400000000000p+3,-0x1.4000000000000p+3,-0x1.7c00000000000p+3,-0x1.9000000000000p+2},{
        {-0x1.0000000000000p+3,{0,-0x1.0e00000000000p+3,0x1.f750750750750p+1,false,false,true,true}},
    }},
    {"ordinary-16",{14,EndpointPolynomialDegree::linear,0x1.0000000000000p+1,0},{0x1.f800000000000p+2,-0x1.3000000000000p+1,-0x1.c400000000000p+3,-0x1.c000000000000p+1,-0x1.5c00000000000p+3,0x1.9800000000000p+2,0x1.a000000000000p+1,0x1.0c00000000000p+3,0x1.3800000000000p+2,-0x1.0400000000000p+3,-0x1.fc00000000000p+3,0x1.f800000000000p+3,0x1.4000000000000p+3},{
        {0x1.c000000000000p+0,{0,0x1.edb6db6db6db7p+1,0x1.1cd5cd5cd5cd6p-2,false,false,true,true}},
        {-0x1.3800000000000p+2,{1,0x1.d0ea0ea0ea0eap+1,0x1.52d92d92d92d9p-2,false,false,true,true}},
        {0x1.8000000000000p+3,{2,0x1.a95f15f15f15fp+2,0x1.ef66f66f66f67p-2,false,false,true,true}},
        {0x1.8000000000000p+1,{3,0x1.5075075075075p+2,0x1.219e19e19e19ep-2,false,false,true,true}},
        {-0x1.f000000000000p+1,{4,0x1.9075075075075p+1,0x1.f03f03f03f03fp-4,false,false,true,true}},
        {-0x1.f400000000000p+3,{5,-0x1.883a83a83a83bp+1,-0x1.5105105105105p-2,false,false,true,true}},
        {-0x1.2c00000000000p+3,{6,-0x1.4333333333333p+2,-0x1.94d14d14d14d1p-2,false,false,true,true}},
        {-0x1.1000000000000p+2,{7,-0x1.6db6db6db6db7p+2,-0x1.9ef1ef1ef1ef2p-2,false,false,true,true}},
        {0x1.a000000000000p+2,{8,-0x1.557c57c57c57cp+1,-0x1.48dc8dc8dc8ddp-3,false,false,true,true}},
    }},
    {"ordinary-17",{4,EndpointPolynomialDegree::quadratic,0x1.0000000000000p-2,8},{-0x1.8000000000000p-1,-0x1.f800000000000p+3,0x1.0000000000000p+3},{
        {0x1.6800000000000p+2,{0,0x1.1bccccccccccdp+3,0x1.b833333333333p+5,false,false,true,true}},
    }},
    {"ordinary-18",{9,EndpointPolynomialDegree::quadratic,0x1.0000000000000p-2,8},{-0x1.a800000000000p+2,-0x1.0000000000000p+0,-0x1.3800000000000p+2,-0x1.9000000000000p+1,-0x1.e000000000000p+1,0x1.cc00000000000p+3,-0x1.6000000000000p+2,0x1.0c00000000000p+3},{
        {-0x1.9400000000000p+3,{0,-0x1.62856e2856e28p+2,-0x1.0ac0634c0634cp+4,false,false,true,true}},
        {-0x1.8000000000000p+1,{1,-0x1.80ba2e8ba2e8cp+2,-0x1.d81a98ef606a6p+3,false,false,true,true}},
        {0x1.3000000000000p+2,{2,-0x1.87904a7904a79p+0,-0x1.694d5aa71ecf0p+2,false,false,true,true}},
        {0x1.d000000000000p+1,{3,0x1.c4d9364d9364ep+0,0x1.93bd81a98ef60p+1,false,false,true,true}},
        {-0x1.e800000000000p+2,{4,-0x1.7df6b0df6b0dfp+1,-0x1.ba15b8a15b8a1p+1,false,false,true,true}},
        {-0x1.ac00000000000p+3,{5,-0x1.05b8a15b8a15cp+3,-0x1.87d737a205c34p+2,false,false,true,true}},
        {-0x1.0800000000000p+2,{6,-0x1.151745d1745d1p+3,-0x1.6efa7578cbe9dp+3,false,false,true,true}},
        {0x1.b800000000000p+3,{7,0x1.7c6980c6980c7p+2,0x1.6099d2575400ep+4,false,false,true,true}},
        {0x1.6800000000000p+2,{8,0x1.999999999999ap+2,0x1.9222222222222p+3,false,false,true,true}},
        {0x1.0000000000000p+4,{9,0x1.04980c6980c6ap+4,0x1.0a836f7cc940fp+5,false,false,true,true}},
    }},
    {"ordinary-19",{8,EndpointPolynomialDegree::quadratic,0x1.0000000000000p+2,8},{-0x1.cc00000000000p+3,-0x1.2400000000000p+3,-0x1.9800000000000p+2,0x1.2000000000000p+3,0x1.5400000000000p+3,-0x1.dc00000000000p+3,0x1.5800000000000p+2},{
        {0x1.7000000000000p+1,{0,0x1.5555555555555p-8,-0x1.7692492492492p-1,false,false,true,true}},
        {0x1.4800000000000p+3,{1,0x1.9355555555555p+2,0x1.00c30c30c30c3p-2,false,false,true,true}},
        {-0x1.2800000000000p+3,{2,-0x1.9b55555555555p+1,-0x1.d50c30c30c30cp-1,false,false,true,true}},
        {0x1.8800000000000p+3,{3,0x1.07aaaaaaaaaabp+3,0x1.4479e79e79e7ap+0,false,false,true,true}},
        {-0x1.2000000000000p+0,{4,0x1.90aaaaaaaaaabp+1,0x1.3986186186186p-3,false,false,true,true}},
        {0x1.d000000000000p+2,{5,0x1.7400000000000p+1,-0x1.4b0c30c30c30cp-1,false,false,true,true}},
        {0x1.6000000000000p+3,{6,0x1.492aaaaaaaaabp+3,0x1.00b6db6db6db7p+0,false,false,true,true}},
        {-0x1.0000000000000p+0,{7,0x1.f6aaaaaaaaaabp+1,-0x1.ef3cf3cf3cf3dp-4,false,false,true,true}},
        {-0x1.3c00000000000p+3,{8,-0x1.8155555555555p+2,-0x1.6861861861862p+0,false,false,true,true}},
    }},
    {"wide-0",{9,EndpointPolynomialDegree::linear,0x1.0000000000001p+0,0},{0x1.0000000000000p-1022,0x1.8000000000000p+1,0x1.0000000000000p+500,-0x1.8000000000000p+1,0x1.fffffffffffffp-1,-0x1.fffffffffffffp+1023,0x1.8000000000000p+1,0x1.0000000000000p-1022},{
        {0x1.8000000000000p+1,{0,-0x1.6c16c16c16c16p+1021,-0x1.111111111110fp+1018,false,false,true,true}},
        {0x0.0p+0,{1,-0x1.c71c71c71c71cp+1020,-0x1.9999999999998p+495,false,false,true,true}},
        {0x1.0000000000000p+500,{2,-0x1.6c16c16c16c16p+1019,0x1.111111111110fp+1018,false,false,true,true}},
    }},
    {"wide-1",{6,EndpointPolynomialDegree::quadratic,0x1.fffffffffffffp-1,2},{-0x0.0000000000001p-1022,-0x1.0000000000000p+500,0x1.fffffffffffffp-1,0x0.0p+0,-0x1.fffffffffffffp+1023},{
        {0x1.0000000000000p+1,{0,-0x1.4924924924924p+1022,0x1.d41d41d41d41dp+1015,false,false,true,true}},
        {-0x0.0000000000001p-1022,{1,-0x1.b6db6db6db6dbp+496,0x1.5075075075075p+1022,false,false,true,true}},
        {0x1.fffffffffffffp-1,{2,0x1.2492492492492p+1021,0x1.8af8af8af8af9p+1022,false,false,true,true}},
        {0x1.0000000000001p+0,{3,0x1.b6db6db6db6dbp+1020,0x1.6666666666666p+1021,false,false,true,true}},
        {-0x0.0p+0,{4,-0x1.b6db6db6db6dbp+1020,-0x1.36db6db6db6dbp+1022,false,false,true,true}},
    }},
    {"wide-2",{4,EndpointPolynomialDegree::linear,0x1.0000000000001p+0,1},{0x1.0000000000000p+0,0x1.0000000000000p+500,-0x1.0000000000000p+0},{
        {-0x0.0p+0,{0,0x1.999999999999ap+496,-0x1.9999999999998p+496,false,false,true,true}},
        {0x1.0000000000000p+1,{1,-0x1.999999999999ap+497,-0x1.3333333333332p+498,false,false,true,true}},
        {-0x1.fffffffffffffp+1023,{2,-0x1.6666666666666p+1023,-0x1.3333333333331p+1022,false,false,true,true}},
        {-0x1.0000000000000p+0,{3,-0x1.9999999999999p+1022,-0x1.9999999999997p+1020,false,false,true,true}},
        {0x1.0000000000000p+500,{4,-0x1.9999999999999p+1020,0x1.9999999999997p+1020,false,false,true,true}},
        {0x1.fffffffffffffp-1,{5,0x1.9999999999999p+1021,0x1.3333333333331p+1022,false,false,true,true}},
    }},
    {"wide-3",{8,EndpointPolynomialDegree::linear,0x1.8000000000000p+1,2},{-0x1.0000000000000p+0,-0x1.0000000000000p-1022,-0x1.8000000000000p+1,0x1.0000000000000p-500,0x1.0000000000000p-500,0x1.0000000000000p+500,0x1.0000000000000p+1},{
        {-0x1.0000000000000p-1022,{0,0x1.0000000000000p+498,0x1.8618618618618p+493,false,false,true,true}},
        {0x1.8000000000000p+1,{1,0x1.5555555555555p+497,0x1.0410410410410p+492,false,false,true,true}},
        {0x1.0000000000000p+1,{2,0x1.5555555555555p+496,-0x1.0410410410410p+492,false,false,true,true}},
        {0x1.0000000000000p+1,{3,0x1.3555555555555p+1,-0x1.8618618618618p+493,false,false,true,true}},
        {0x1.8000000000000p+1,{4,-0x1.5555555555555p+496,-0x1.4514514514514p+494,false,false,true,true}},
        {-0x1.fffffffffffffp+1023,{5,-0x1.aaaaaaaaaaaaap+1022,-0x1.c71c71c71c71cp+1018,false,false,true,true}},
    }},
    {"wide-4",{13,EndpointPolynomialDegree::linear,0x0.0000000000001p-1022,1},{-0x1.0000000000000p+500,-0x1.0000000000000p+500,0x1.0000000000000p+500,-0x1.fffffffffffffp+1023,0x1.0000000000000p+500,0x1.0000000000000p+0,0x1.8000000000000p+1,-0x1.0000000000000p+500,0x1.fffffffffffffp-1,-0x1.0000000000000p+1,-0x1.0000000000000p+0,0x1.fffffffffffffp-1},{
        {-0x1.8000000000000p+1,{0,0x1.6816816816816p+1018,std::numeric_limits<double>::infinity(),false,true,true,false}},
        {0x1.0000000000000p+500,{1,0x1.c21c21c21c21bp+1019,std::numeric_limits<double>::infinity(),false,true,true,false}},
        {-0x1.0000000000000p-1022,{2,0x1.6816816816816p+1020,std::numeric_limits<double>::infinity(),false,true,true,false}},
        {0x0.0000000000001p-1022,{3,0x1.ef1ef1ef1ef1ep+1020,std::numeric_limits<double>::infinity(),false,true,true,false}},
    }},
    {"wide-5",{6,EndpointPolynomialDegree::quadratic,0x1.0000000000000p+500,8},{-0x1.0000000000000p+0,-0x0.0p+0,0x1.fffffffffffffp+1023,-0x1.8000000000000p+1,0x0.0p+0},{
        {0x0.0p+0,{0,-0x1.2492492492492p+1021,-0x1.8af8af8af8af8p+522,false,false,true,true}},
        {-0x1.0000000000000p-1022,{1,-0x1.b6db6db6db6dbp+1020,-0x1.6666666666666p+521,false,false,true,true}},
        {0x1.0000000000000p-500,{2,0x1.b6db6db6db6dbp+1020,0x1.36db6db6db6dbp+522,false,false,true,true}},
        {0x1.0000000000000p-1022,{3,-0x1.4924924924925p-2,-0x1.d249249249249p-501,false,false,true,true}},
        {-0x1.0000000000000p+1,{4,-0x1.a492492492492p+0,-0x1.2db6db6db6db7p-500,false,false,true,true}},
        {0x1.fffffffffffffp+1023,{5,0x1.a492492492491p+1023,0x1.2db6db6db6db6p+523,false,false,true,true}},
    }},
    {"wide-6",{14,EndpointPolynomialDegree::linear,0x1.0000000000000p+0,8},{0x1.0000000000000p+1,-0x1.0000000000000p+0,0x1.8000000000000p+1,-0x1.0000000000000p-500,0x1.0000000000000p+500,0x0.0p+0,-0x1.0000000000000p-500,-0x1.0000000000000p+1,0x0.0p+0,-0x1.0000000000000p+0,0x1.0000000000001p+0,-0x0.0p+0,0x1.8000000000000p+1},{
        {0x0.0p+0,{0,0x1.d41d41d41d41fp-3,-0x1.6816816816817p+493,false,false,true,true}},
        {0x1.fffffffffffffp+1023,{1,0x1.0750750750750p+1022,0x1.d41d41d41d41cp+1018,false,false,true,true}},
        {0x1.0000000000000p-1022,{2,0x1.d41d41d41d41cp+1021,0x1.8c18c18c18c18p+1018,false,false,true,true}},
        {-0x0.0p+0,{3,0x1.9999999999999p+1021,0x1.4414414414414p+1018,false,false,true,true}},
    }},
    {"wide-7",{13,EndpointPolynomialDegree::linear,0x1.0000000000000p+1,8},{0x1.0000000000000p+1,-0x0.0000000000001p-1022,0x0.0p+0,0x0.0000000000001p-1022,0x0.0000000000001p-1022,0x1.fffffffffffffp-1,-0x1.0000000000000p-1022,-0x0.0000000000001p-1022,0x1.0000000000000p-1022,-0x1.8000000000000p+1,-0x1.0000000000000p-1022,0x1.fffffffffffffp+1023},{
        {-0x1.0000000000000p-500,{0,0x1.ef1ef1ef1ef1ep+1021,0x1.c21c21c21c21bp+1017,false,false,true,true}},
        {0x1.fffffffffffffp-1,{1,0x1.ab9ab9ab9ab9ap+1021,0x1.6816816816816p+1017,false,false,true,true}},
        {-0x0.0000000000001p-1022,{2,0x1.6816816816816p+1021,0x1.0e10e10e10e10p+1017,false,false,true,true}},
    }},
    {"wide-8",{12,EndpointPolynomialDegree::quadratic,0x0.0000000000001p-1022,0},{-0x0.0p+0,0x1.0000000000000p+0,-0x1.0000000000000p+500,-0x1.0000000000000p+0,-0x0.0p+0,-0x1.0000000000000p-500,0x1.0000000000001p+0,-0x0.0p+0,-0x1.0000000000000p+500,0x1.fffffffffffffp-1,-0x0.0000000000001p-1022},{
        {0x1.0000000000000p+1,{0,-0x1.c21c21c21c21cp+495,std::numeric_limits<double>::infinity(),false,true,true,false}},
        {0x1.fffffffffffffp-1,{1,-0x1.0e10e10e10e11p+495,std::numeric_limits<double>::infinity(),false,true,true,false}},
        {0x1.0000000000000p+1,{2,-0x1.0e10e10e10e11p+496,-std::numeric_limits<double>::infinity(),false,true,true,false}},
        {-0x1.0000000000000p-1022,{3,0x1.89d89d89d89d9p+496,std::numeric_limits<double>::infinity(),false,true,true,false}},
    }},
    {"wide-9",{6,EndpointPolynomialDegree::linear,0x1.fffffffffffffp+1023,0},{0x1.fffffffffffffp+1023,0x1.0000000000000p+0,0x1.0000000000000p-1022,0x0.0000000000001p-1022,-0x1.fffffffffffffp+1023},{
        {-0x1.0000000000000p+1,{0,-0x1.2492492492492p+1023,-0x1.d41d41d41d41dp-3,false,false,true,true}},
        {0x0.0000000000001p-1022,{1,-0x1.e79e79e79e79ep+1021,-0x1.d41d41d41d41dp-6,false,false,true,true}},
        {-0x1.fffffffffffffp+1023,{2,-0x1.3cf3cf3cf3cf3p+1023,-0x1.d41d41d41d41dp-4,false,false,true,true}},
        {-0x1.fffffffffffffp+1023,{3,-0x1.b6db6db6db6dbp+1023,-0x1.2492492492492p-3,false,false,true,true}},
        {0x0.0000000000001p-1022,{4,-0x1.b6db6db6db6dbp+1022,0x1.d41d41d41d41dp-6,false,false,true,true}},
        {0x1.0000000000000p-500,{5,-0x1.5555555555555p+1022,0x0.1249249249249p-1022,false,false,true,true}},
        {0x0.0000000000001p-1022,{6,-0x1.8618618618618p+1019,0x1.d41d41d41d41dp-4,false,false,true,true}},
    }},
    {"wide-10",{15,EndpointPolynomialDegree::linear,0x1.0000000000000p+1,2},{0x0.0000000000001p-1022,-0x0.0p+0,0x1.fffffffffffffp-1,-0x1.0000000000000p+0,0x1.0000000000000p-1022,-0x0.0p+0,0x0.0p+0,-0x0.0000000000001p-1022,-0x1.fffffffffffffp+1023,0x0.0000000000001p-1022,-0x1.0000000000000p-500,-0x1.0000000000000p+1,0x0.0p+0,-0x1.0000000000000p-500},{
        {-0x1.0000000000000p+1,{0,-0x1.7777777777777p+1020,-0x1.d41d41d41d41cp+1014,false,false,true,true}},
        {-0x1.0000000000000p-1022,{1,-0x1.1111111111111p+1020,-0x1.15f15f15f15f1p-5,false,false,true,true}},
        {0x1.fffffffffffffp-1,{2,-0x1.5555555555555p+1019,0x1.d41d41d41d41cp+1014,false,false,true,true}},
        {0x1.0000000000000p-1022,{3,-0x1.1111111111111p+1018,0x1.d41d41d41d41cp+1015,false,false,true,true}},
    }},
    {"wide-11",{8,EndpointPolynomialDegree::quadratic,0x1.fffffffffffffp-1,1},{0x1.0000000000000p+500,0x1.0000000000001p+0,0x1.0000000000000p+1,0x1.0000000000000p+0,-0x1.8000000000000p+1,0x1.fffffffffffffp+1023,-0x1.0000000000000p+1},{
        {-0x1.0000000000000p+1,{0,0x1.fffffffffffffp+1020,-0x1.6db6db6db6db7p+1020,false,false,true,true}},
        {-0x0.0000000000001p-1022,{1,-0x1.5555555555555p+1019,-0x1.9249249249249p+1021,false,false,true,true}},
        {0x1.0000000000000p-1022,{2,-0x1.fffffffffffffp+1020,-0x1.c30c30c30c30cp+1021,false,false,true,true}},
    }},
    {"wide-12",{2,EndpointPolynomialDegree::linear,0x1.0000000000000p+1,2},{0x1.8000000000000p+1},{
        {-0x1.fffffffffffffp+1023,{0,-0x1.fffffffffffffp+1023,-0x1.fffffffffffffp+1022,false,false,false,true}},
    }},
    {"wide-13",{8,EndpointPolynomialDegree::linear,0x1.0000000000000p+1,8},{0x1.0000000000000p-1022,0x1.0000000000000p+500,0x0.0000000000001p-1022,-0x1.8000000000000p+1,0x1.fffffffffffffp+1023,-0x1.0000000000000p+1,-0x1.0000000000000p+0},{
        {-0x1.0000000000000p+0,{0,0x1.5555555555555p+1021,0x1.8618618618618p+1016,false,false,true,true}},
        {0x1.8000000000000p+1,{1,0x1.5555555555555p+1020,-0x1.8618618618618p+1016,false,false,true,true}},
    }},
    {"wide-14",{13,EndpointPolynomialDegree::linear,0x1.0000000000001p+0,2},{-0x1.0000000000000p-1022,0x1.0000000000001p+0,-0x1.0000000000000p-500,-0x0.0000000000001p-1022,-0x1.0000000000000p+0,0x1.0000000000000p+0,0x1.fffffffffffffp+1023,-0x0.0000000000001p-1022,-0x1.0000000000000p+1,-0x0.0000000000001p-1022,-0x1.0000000000000p-500,0x1.fffffffffffffp+1023},{
        {0x1.0000000000000p-500,{0,0x1.4654654654654p+1022,0x1.c21c21c21c219p+1018,false,false,true,true}},
        {-0x1.0000000000000p-500,{1,0x1.02d02d02d02d0p+1022,0x1.0e10e10e10e0fp+1018,false,false,true,true}},
        {-0x0.0000000000001p-1022,{2,0x1.7e97e97e97e97p+1021,0x1.6816816816814p+1016,false,false,true,true}},
        {-0x0.0000000000001p-1022,{3,0x1.ef1ef1ef1ef1ep+1020,-0x1.6816816816814p+1016,false,false,true,true}},
        {0x1.0000000000000p-500,{4,0x1.c21c21c21c21bp+1019,-0x1.0e10e10e10e0fp+1018,false,false,true,true}},
        {0x0.0000000000001p-1022,{5,-0x1.6816816816816p+1017,-0x1.c21c21c21c219p+1018,false,false,true,true}},
    }},
    {"wide-15",{11,EndpointPolynomialDegree::linear,0x1.8000000000000p+1,1},{0x1.fffffffffffffp+1023,0x1.fffffffffffffp-1,0x0.0000000000001p-1022,0x1.0000000000000p+500,-0x0.0p+0,0x1.0000000000000p-500,-0x1.8000000000000p+1,-0x1.0000000000000p-500,0x1.0000000000001p+0,0x1.0000000000000p+1},{
        {0x1.fffffffffffffp+1023,{0,0x1.745d1745d1745p+1021,-0x1.8d3018d3018d3p+492,false,false,true,true}},
        {-0x0.0000000000001p-1022,{1,0x1.1745d1745d174p+1022,0x1.8d3018d3018d2p+1017,false,false,true,true}},
        {-0x1.0000000000000p+1,{2,0x1.d1745d1745d16p+1021,0x1.29e4129e4129ep+1017,false,false,true,true}},
        {-0x0.0000000000001p-1022,{3,0x1.745d1745d1745p+1021,0x1.8d3018d3018d2p+1016,false,false,true,true}},
    }},
    {"wide-16",{10,EndpointPolynomialDegree::linear,0x1.0000000000000p+1,0},{0x1.0000000000000p-1022,-0x1.0000000000000p-500,0x1.8000000000000p+1,-0x1.8000000000000p+1,0x1.0000000000000p+1,0x1.0000000000000p+500,-0x0.0p+0,0x1.8000000000000p+1,-0x1.fffffffffffffp+1023},{
        {-0x0.0p+0,{0,-0x1.29e4129e4129ep+1022,-0x1.5b8a15b8a15b8p+1018,false,false,true,true}},
        {-0x1.8000000000000p+1,{1,-0x1.e4129e4129e40p+1021,-0x1.f07c1f07c1f07p+1017,false,false,true,true}},
        {0x1.fffffffffffffp-1,{2,-0x1.745d1745d1745p+1021,-0x1.29e4129e4129ep+1017,false,false,true,true}},
        {-0x1.fffffffffffffp+1023,{3,-0x1.e4129e4129e40p+1022,-0x1.f07c1f07c1f07p+1018,false,false,true,true}},
        {-0x1.fffffffffffffp+1023,{4,-0x1.6b0df6b0df6b0p+1023,-0x1.745d1745d1745p+1019,false,false,true,true}},
        {-0x0.0000000000001p-1022,{5,-0x1.1745d1745d174p+1023,-0x1.bed61bed61bedp+1018,false,false,true,true}},
        {0x1.fffffffffffffp-1,{6,-0x1.86fb586fb586fp+1022,-0x1.29e4129e4129ep+1017,false,false,true,true}},
        {-0x1.0000000000000p+500,{7,-0x1.bed61bed61bedp+1021,0x1.29e4129e4129ep+1017,false,false,true,true}},
    }},
    {"wide-17",{5,EndpointPolynomialDegree::quadratic,0x1.0000000000001p+0,8},{0x1.0000000000000p-500,-0x1.fffffffffffffp+1023,0x1.fffffffffffffp+1023,0x1.0000000000000p+0},{
        {0x1.0000000000000p+1,{0,0x1.d41d41d41d41cp+1019,-0x1.7c57c57c57c56p+1021,false,false,true,true}},
        {-0x1.0000000000000p+500,{1,-0x1.d41d41d41d41cp+1021,-0x1.83a83a83a83a6p+1023,false,false,true,true}},
        {0x1.0000000000000p-500,{2,0x1.5f15f15f15f15p+1020,0x1.7c57c57c57c56p+1022,false,false,true,true}},
        {0x0.0p+0,{3,0x1.5f15f15f15f16p+496,0x1.2492492492491p+499,false,false,true,true}},
        {0x1.8000000000000p+1,{4,0x1.2492492492492p+497,0x1.8af8af8af8af7p+498,false,false,true,true}},
        {-0x1.8000000000000p+1,{5,-0x1.5f15f15f15f16p+496,-0x1.7c57c57c57c56p+498,false,false,true,true}},
        {0x1.0000000000000p-1022,{6,-0x1.0750750750750p+0,-0x1.283a83a83a839p+0,false,false,true,true}},
        {0x0.0p+0,{7,-0x1.5f15f15f15f16p-3,0x1.1d41d41d41d41p-1,false,false,true,true}},
    }},
    {"wide-18",{5,EndpointPolynomialDegree::quadratic,0x1.0000000000000p+1,2},{-0x1.0000000000000p+500,-0x1.fffffffffffffp+1023,-0x1.0000000000000p-1022,0x1.fffffffffffffp+1023},{
        {0x1.0000000000001p+0,{0,0x1.9999999999999p+1022,0x1.9999999999999p+1020,false,false,true,true}},
        {-0x1.0000000000000p+1,{1,-0x1.5f15f15f15f15p+1021,-0x1.e2be2be2be2bdp+1022,false,false,true,true}},
        {-0x1.0000000000000p-500,{2,-0x1.2492492492492p+1021,-0x1.8af8af8af8af8p+1021,false,false,true,true}},
        {-0x0.0p+0,{3,0x1.5f15f15f15f15p+1020,0x1.7c57c57c57c57p+1021,false,false,true,true}},
        {0x1.0000000000000p+500,{4,0x1.c57c57c57c57cp+499,0x1.8af8af8af8af9p+498,false,false,true,true}},
        {-0x1.0000000000000p+500,{5,-0x1.41d41d41d41d4p+499,-0x1.ea0ea0ea0ea0fp+498,false,false,true,true}},
    }},
    {"wide-19",{8,EndpointPolynomialDegree::quadratic,0x1.0000000000001p+0,1},{0x1.fffffffffffffp+1023,-0x0.0p+0,-0x0.0p+0,-0x1.fffffffffffffp+1023,-0x1.0000000000000p-500,-0x0.0p+0,0x1.0000000000000p-500},{
        {0x1.0000000000000p-500,{0,0x1.fffffffffffffp+1021,0x1.b6db6db6db6d9p+1022,false,false,true,true}},
        {-0x1.0000000000000p+1,{1,0x1.fffffffffffffp+1020,0x1.4924924924923p+1021,false,false,true,true}},
        {0x1.0000000000001p+0,{2,0x1.5555555555555p+1019,0x1.2492492492491p+1018,false,false,true,true}},
        {0x1.0000000000000p+1,{3,-0x1.fffffffffffffp+1020,-0x1.aaaaaaaaaaaa8p+1021,false,false,true,true}},
        {0x1.0000000000000p+0,{4,0x1.aaaaaaaaaaaabp+0,0x1.c30c30c30c30ap-1,false,false,true,true}},
        {-0x1.8000000000000p+1,{5,-0x1.4aaaaaaaaaaabp+0,-0x1.eaaaaaaaaaaa9p-1,false,false,true,true}},
        {0x1.fffffffffffffp-1,{6,-0x1.0000000000002p-2,-0x1.3cf3cf3cf3cf4p-2,false,false,true,true}},
        {-0x1.0000000000000p-1022,{7,-0x1.5555555555557p-2,-0x1.9249249249248p-2,false,false,true,true}},
    }},
    {"dyadic-slope-0",{2,EndpointPolynomialDegree::linear,0x1.8000000000000p+1,8},{-0x1.0000000000000p-189},{
        {-0x1.fffffffffffffp-190,{0,-0x1.fffffffffffffp-190,0x1.5555555555555p-244,false,false,true,true}},
        {-0x1.0000000000000p-189,{1,-0x1.0000000000000p-189,-0x1.5555555555555p-244,false,false,true,true}},
        {0x1.0000000000000p-189,{2,0x1.0000000000000p-189,0x1.5555555555555p-190,false,false,true,true}},
    }},
    {"dyadic-slope-1",{2,EndpointPolynomialDegree::linear,0x1.0000000000000p-1022,1},{-0x1.0000000000000p-283},{
        {-0x1.fffffffffffffp-284,{0,-0x1.fffffffffffffp-284,0x1.0000000000000p+686,false,false,true,true}},
        {-0x1.0000000000000p-283,{1,-0x1.0000000000000p-283,-0x1.0000000000000p+686,false,false,true,true}},
        {0x1.0000000000000p-283,{2,0x1.0000000000000p-283,0x1.0000000000000p+740,false,false,true,true}},
    }},
    {"dyadic-slope-2",{2,EndpointPolynomialDegree::linear,0x1.fffffffffffffp+1023,8},{-0x1.0000000000000p-994},{
        {-0x1.fffffffffffffp-995,{0,-0x1.fffffffffffffp-995,0x0.0p+0,false,false,true,true}},
        {-0x1.0000000000000p-994,{1,-0x1.0000000000000p-994,-0x0.0p+0,false,false,true,true}},
        {0x1.0000000000000p-994,{2,0x1.0000000000000p-994,0x0.0p+0,false,false,true,true}},
    }},
    {"dyadic-slope-3",{2,EndpointPolynomialDegree::linear,0x1.0000000000000p-1022,0},{0x1.0000000000000p+266},{
        {0x1.0000000000001p+266,{0,0x1.0000000000001p+266,std::numeric_limits<double>::infinity(),false,true,true,false}},
        {0x1.0000000000000p+266,{1,0x1.0000000000000p+266,-std::numeric_limits<double>::infinity(),false,true,true,false}},
        {-0x1.0000000000000p+266,{2,-0x1.0000000000000p+266,-std::numeric_limits<double>::infinity(),false,true,true,false}},
    }},
    {"dyadic-slope-4",{2,EndpointPolynomialDegree::linear,0x0.0000000000001p-1022,1},{0x1.0000000000000p-474},{
        {0x1.0000000000001p-474,{0,0x1.0000000000001p-474,0x1.0000000000000p+548,false,false,true,true}},
        {0x1.0000000000000p-474,{1,0x1.0000000000000p-474,-0x1.0000000000000p+548,false,false,true,true}},
        {-0x1.0000000000000p-474,{2,-0x1.0000000000000p-474,-0x1.0000000000000p+601,false,false,true,true}},
    }},
    {"dyadic-slope-5",{2,EndpointPolynomialDegree::linear,0x1.0000000000000p+1,0},{-0x1.0000000000000p-709},{
        {-0x1.fffffffffffffp-710,{0,-0x1.fffffffffffffp-710,0x1.0000000000000p-763,false,false,true,true}},
        {-0x1.0000000000000p-709,{1,-0x1.0000000000000p-709,-0x1.0000000000000p-763,false,false,true,true}},
        {0x1.0000000000000p-709,{2,0x1.0000000000000p-709,0x1.0000000000000p-709,false,false,true,true}},
    }},
    {"dyadic-slope-6",{2,EndpointPolynomialDegree::linear,0x1.0000000000000p+0,1},{-0x1.0000000000000p+875},{
        {-0x1.fffffffffffffp+874,{0,-0x1.fffffffffffffp+874,0x1.0000000000000p+822,false,false,true,true}},
        {-0x1.0000000000000p+875,{1,-0x1.0000000000000p+875,-0x1.0000000000000p+822,false,false,true,true}},
        {0x1.0000000000000p+875,{2,0x1.0000000000000p+875,0x1.0000000000000p+876,false,false,true,true}},
    }},
    {"dyadic-slope-7",{2,EndpointPolynomialDegree::linear,0x1.fffffffffffffp+1023,0},{-0x1.0000000000000p+771},{
        {-0x1.fffffffffffffp+770,{0,-0x1.fffffffffffffp+770,0x1.0000000000001p-306,false,false,true,true}},
        {-0x1.0000000000000p+771,{1,-0x1.0000000000000p+771,-0x1.0000000000001p-306,false,false,true,true}},
        {0x1.0000000000000p+771,{2,0x1.0000000000000p+771,0x1.0000000000001p-252,false,false,true,true}},
    }},
    {"dyadic-slope-8",{2,EndpointPolynomialDegree::linear,0x1.fffffffffffffp-1,1},{0x1.0000000000000p+1012},{
        {0x1.0000000000001p+1012,{0,0x1.0000000000001p+1012,0x1.0000000000001p+960,false,false,true,true}},
        {0x1.0000000000000p+1012,{1,0x1.0000000000000p+1012,-0x1.0000000000001p+960,false,false,true,true}},
        {-0x1.0000000000000p+1012,{2,-0x1.0000000000000p+1012,-0x1.0000000000001p+1013,false,false,true,true}},
    }},
    {"dyadic-slope-9",{2,EndpointPolynomialDegree::linear,0x1.0000000000001p+0,0},{0x1.0000000000000p-600},{
        {0x1.0000000000001p-600,{0,0x1.0000000000001p-600,0x1.ffffffffffffep-653,false,false,true,true}},
        {0x1.0000000000000p-600,{1,0x1.0000000000000p-600,-0x1.ffffffffffffep-653,false,false,true,true}},
        {-0x1.0000000000000p-600,{2,-0x1.0000000000000p-600,-0x1.ffffffffffffep-600,false,false,true,true}},
    }},
    {"dyadic-slope-10",{2,EndpointPolynomialDegree::linear,0x1.0000000000000p+1,8},{0x1.0000000000000p+667},{
        {0x1.0000000000001p+667,{0,0x1.0000000000001p+667,0x1.0000000000000p+614,false,false,true,true}},
        {0x1.0000000000000p+667,{1,0x1.0000000000000p+667,-0x1.0000000000000p+614,false,false,true,true}},
        {-0x1.0000000000000p+667,{2,-0x1.0000000000000p+667,-0x1.0000000000000p+667,false,false,true,true}},
    }},
    {"dyadic-slope-11",{2,EndpointPolynomialDegree::linear,0x1.fffffffffffffp-1,8},{0x1.0000000000000p+248},{
        {0x1.0000000000001p+248,{0,0x1.0000000000001p+248,0x1.0000000000001p+196,false,false,true,true}},
        {0x1.0000000000000p+248,{1,0x1.0000000000000p+248,-0x1.0000000000001p+196,false,false,true,true}},
        {-0x1.0000000000000p+248,{2,-0x1.0000000000000p+248,-0x1.0000000000001p+249,false,false,true,true}},
    }},
    {"dyadic-slope-12",{2,EndpointPolynomialDegree::linear,0x1.0000000000000p+1,0},{0x1.0000000000000p-674},{
        {0x1.0000000000001p-674,{0,0x1.0000000000001p-674,0x1.0000000000000p-727,false,false,true,true}},
        {0x1.0000000000000p-674,{1,0x1.0000000000000p-674,-0x1.0000000000000p-727,false,false,true,true}},
        {-0x1.0000000000000p-674,{2,-0x1.0000000000000p-674,-0x1.0000000000000p-674,false,false,true,true}},
    }},
    {"dyadic-slope-13",{2,EndpointPolynomialDegree::linear,0x1.0000000000001p+0,8},{0x1.0000000000000p-134},{
        {0x1.0000000000001p-134,{0,0x1.0000000000001p-134,0x1.ffffffffffffep-187,false,false,true,true}},
        {0x1.0000000000000p-134,{1,0x1.0000000000000p-134,-0x1.ffffffffffffep-187,false,false,true,true}},
        {-0x1.0000000000000p-134,{2,-0x1.0000000000000p-134,-0x1.ffffffffffffep-134,false,false,true,true}},
    }},
    {"dyadic-slope-14",{2,EndpointPolynomialDegree::linear,0x1.0000000000001p+0,0},{0x1.0000000000000p-101},{
        {0x1.0000000000001p-101,{0,0x1.0000000000001p-101,0x1.ffffffffffffep-154,false,false,true,true}},
        {0x1.0000000000000p-101,{1,0x1.0000000000000p-101,-0x1.ffffffffffffep-154,false,false,true,true}},
        {-0x1.0000000000000p-101,{2,-0x1.0000000000000p-101,-0x1.ffffffffffffep-101,false,false,true,true}},
    }},
    {"dyadic-slope-15",{2,EndpointPolynomialDegree::linear,0x1.0000000000000p-500,8},{0x1.0000000000000p-478},{
        {0x1.0000000000001p-478,{0,0x1.0000000000001p-478,0x1.0000000000000p-30,false,false,true,true}},
        {0x1.0000000000000p-478,{1,0x1.0000000000000p-478,-0x1.0000000000000p-30,false,false,true,true}},
        {-0x1.0000000000000p-478,{2,-0x1.0000000000000p-478,-0x1.0000000000000p+23,false,false,true,true}},
    }},
    {"dyadic-slope-16",{2,EndpointPolynomialDegree::linear,0x1.0000000000000p+0,0},{0x1.0000000000000p+543},{
        {0x1.0000000000001p+543,{0,0x1.0000000000001p+543,0x1.0000000000000p+491,false,false,true,true}},
        {0x1.0000000000000p+543,{1,0x1.0000000000000p+543,-0x1.0000000000000p+491,false,false,true,true}},
        {-0x1.0000000000000p+543,{2,-0x1.0000000000000p+543,-0x1.0000000000000p+544,false,false,true,true}},
    }},
    {"dyadic-slope-17",{2,EndpointPolynomialDegree::linear,0x1.0000000000000p-500,8},{-0x1.0000000000000p-268},{
        {-0x1.fffffffffffffp-269,{0,-0x1.fffffffffffffp-269,0x1.0000000000000p+179,false,false,true,true}},
        {-0x1.0000000000000p-268,{1,-0x1.0000000000000p-268,-0x1.0000000000000p+179,false,false,true,true}},
        {0x1.0000000000000p-268,{2,0x1.0000000000000p-268,0x1.0000000000000p+233,false,false,true,true}},
    }},
    {"dyadic-slope-18",{2,EndpointPolynomialDegree::linear,0x1.8000000000000p+1,8},{0x1.0000000000000p-39},{
        {0x1.0000000000001p-39,{0,0x1.0000000000001p-39,0x1.5555555555555p-93,false,false,true,true}},
        {0x1.0000000000000p-39,{1,0x1.0000000000000p-39,-0x1.5555555555555p-93,false,false,true,true}},
        {-0x1.0000000000000p-39,{2,-0x1.0000000000000p-39,-0x1.5555555555555p-40,false,false,true,true}},
    }},
    {"dyadic-slope-19",{2,EndpointPolynomialDegree::linear,0x1.0000000000000p+500,0},{-0x1.0000000000000p+622},{
        {-0x1.fffffffffffffp+621,{0,-0x1.fffffffffffffp+621,0x1.0000000000000p+69,false,false,true,true}},
        {-0x1.0000000000000p+622,{1,-0x1.0000000000000p+622,-0x1.0000000000000p+69,false,false,true,true}},
        {0x1.0000000000000p+622,{2,0x1.0000000000000p+622,0x1.0000000000000p+123,false,false,true,true}},
    }},
};
void verify_rounding(const PolynomialEndpointRounding& r,bool outside,bool interior,std::size_t budget){
    check(r.local_cells<=budget,"bounded local rounding cells");check(r.lattice_midpoints<=64,"bounded independent lattice search");
    check(r.used_lattice==(r.lattice_midpoints!=0),"lattice fallback diagnostics");check(r.overflow_midpoint_checked==outside,"exact outside finite endpoint classification");
    if(budget==0)check(r.local_cells==0&&r.used_lattice==interior,"forced interior lattice or direct boundary branch");
    else check(interior?r.local_cells>0:(r.local_cells==0&&!r.used_lattice),"local work or direct boundary branch");
}
void verify(const PolynomialEndpointEstimate& r,const Expected& x,std::size_t budget){
    check(r.sample_index==x.index,"pre-update sample index");
    check(raw_equal(r.value,x.value),"raw correctly rounded value bits");
    check(raw_equal(r.derivative,x.slope),"raw correctly rounded derivative bits");
    check(r.finite_value==std::isfinite(x.value),"finite value display diagnostic");
    check(r.finite_derivative==std::isfinite(x.slope),"finite derivative display diagnostic");
    verify_rounding(r.value_rounding,x.value_outside,x.value_interior,budget);
    verify_rounding(r.derivative_rounding,x.slope_outside,x.slope_interior,budget);
}
void fixtures_test(){
    for(const auto& item:fixtures){
        location=item.name;SampledPolynomialEndpointFilter d(item.history,item.options);const auto budget=item.options.maximum_local_rounding_cell_checks;
        check(d.window_samples()==item.options.window_samples&&d.sample_index()==0,"initial window and index");
        for(const auto& row:item.rows){
            location=std::string(item.name)+" step "+std::to_string(row.result.index);
            verify(d.preview(row.sample),row.result,budget);verify(d.preview(row.sample),row.result,budget);
            check(d.sample_index()==row.result.index,"preview does not consume raw sample");
            verify(d.step(row.sample),row.result,budget);check(d.sample_index()==row.result.index+1,"step consumes exactly one raw sample, including overflow display");
        }
        d.reset(item.history);check(d.sample_index()==0,"fixture history reset index");
    }
}
void max_window_test(){
    location="maximum orthogonal polynomial window";
    const double M=std::numeric_limits<double>::max(),m=std::numeric_limits<double>::denorm_min();
    auto constant=SampledPolynomialEndpointFilter::constant_prehistory(M,{1024,EndpointPolynomialDegree::quadratic,m,0});
    verify(constant.step(M),{0,M,0.,false,false,false,false},0);
    verify(constant.step(M),{1,M,0.,false,false,false,false},0);
    std::vector<double> h;auto p=[](double i){return 3.+i/8.+i*i/1024.;};
    for(int i=-1023;i<0;++i)h.push_back(p(static_cast<double>(i)));
    SampledPolynomialEndpointFilter q(h,{1024,EndpointPolynomialDegree::quadratic,1.,8});
    verify(q.step(3.),{0,3.,.125,false,false,true,true},8);
    verify(q.step(p(1.)),{1,p(1.),.125+2./1024.,false,false,true,true},8);
}
template<class E,class F> void raises(F f,const char* why){bool caught=false;try{f();}catch(const E&){caught=true;}check(caught,why);}
void transaction_test(){
    location="construction/reset/preview rollback and independent copies";
    const auto linear=EndpointPolynomialDegree::linear,quad=EndpointPolynomialDegree::quadratic;
    const double inf=std::numeric_limits<double>::infinity(),nan=std::numeric_limits<double>::quiet_NaN(),m=std::numeric_limits<double>::denorm_min(),M=std::numeric_limits<double>::max();
    for(const auto& o:std::vector<PolynomialEndpointFilterOptions>{{1,linear,1.,8},{2,quad,1.,8},{1025,quad,1.,8},{3,static_cast<EndpointPolynomialDegree>(7),1.,8},{2,linear,0.,8},{2,linear,-1.,8},{2,linear,inf,8},{2,linear,1.,9}})
        raises<std::invalid_argument>([&]{(void)SampledPolynomialEndpointFilter::constant_prehistory(0.,o);},"invalid options rejected");
    const PolynomialEndpointFilterOptions o{3,quad,1.,8};
    raises<std::invalid_argument>([&]{SampledPolynomialEndpointFilter bad({0.},o);(void)bad;},"wrong history size rejected");
    raises<std::invalid_argument>([&]{SampledPolynomialEndpointFilter bad({0.,nan},o);(void)bad;},"nonfinite history rejected");
    raises<std::invalid_argument>([&]{(void)SampledPolynomialEndpointFilter::constant_prehistory(inf,o);},"nonfinite constant history rejected");
    SampledPolynomialEndpointFilter d({1.,4.},o);
    const Expected first{0,9.,6.,false,false,true,true};verify(d.step(9.),first,8);
    const Expected next{1,16.,8.,false,false,true,true};verify(d.preview(16.),next,8);
    for(const double x:{nan,inf,-inf}){
        raises<std::invalid_argument>([&]{(void)d.preview(x);},"invalid preview rejected");verify(d.preview(16.),next,8);
        raises<std::invalid_argument>([&]{(void)d.step(x);},"invalid sample rejected");verify(d.preview(16.),next,8);
    }
    for(const auto& h:std::vector<std::vector<double>>{{1.},{1.,nan},{1.,inf}}){
        raises<std::invalid_argument>([&]{d.reset(h);},"invalid history reset rejected");verify(d.preview(16.),next,8);
    }
    raises<std::invalid_argument>([&]{d.reset_constant(inf);},"invalid constant reset rejected");verify(d.preview(16.),next,8);
    auto copy=d;verify(copy.step(20.),{1,20.,14.,false,false,true,true},8);verify(d.preview(16.),next,8);
    verify(d.step(16.),next,8);verify(d.step(25.),{2,25.,10.,false,false,true,true},8);
    d.reset({1.,4.});verify(d.step(9.),first,8);
    d.reset_constant(-0.);verify(d.step(0.),{0,0.,0.,false,false,false,false},8);
    check(d.options().degree==quad&&d.options().sample_period==1.&&d.window_samples()==3,"reset options unchanged");
    auto overflow=SampledPolynomialEndpointFilter::constant_prehistory(0.,{2,linear,m,8});
    verify(overflow.step(M),{0,M,inf,false,true,false,false},8);
    // Raw M sample was consumed even though its derivative display overflowed.
    verify(overflow.step(M),{1,M,0.,false,false,false,false},8);check(overflow.sample_index()==2,"overflow display preserves raw chronology");
}
void fenv_test(){
    location="caller directed rounding rejection";
    check(std::fegetround()==FE_TONEAREST,"test starts nearest");const PolynomialEndpointFilterOptions o{2,EndpointPolynomialDegree::linear,1.,8};
    SampledPolynomialEndpointFilter d({1.},o);const Expected x{0,2.,1.,false,false,true,true};verify(d.preview(2.),x,8);
    for(const int mode:{FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}){
        if(std::fesetround(mode)!=0)continue;
        raises<std::runtime_error>([&]{(void)d.preview(2.);},"directed preview rejected");
        raises<std::runtime_error>([&]{(void)d.step(2.);},"directed step rejected");
        raises<std::runtime_error>([&]{d.reset({0.});},"directed history reset rejected");
        raises<std::runtime_error>([&]{d.reset_constant(0.);},"directed constant reset rejected");
        raises<std::runtime_error>([&]{SampledPolynomialEndpointFilter bad({0.},o);(void)bad;},"directed constructor rejected");
        raises<std::runtime_error>([&]{(void)SampledPolynomialEndpointFilter::constant_prehistory(0.,o);},"directed constant constructor rejected");
        check(d.sample_index()==0&&d.window_samples()==2,"read-only chronology under unsupported mode");
        check(std::fegetround()==mode,"caller mode unchanged");check(std::fesetround(FE_TONEAREST)==0,"restore test rounding");
        verify(d.preview(2.),x,8);
    }
    verify(d.step(2.),x,8);
}
} // namespace
int main(){
    try{fixtures_test();max_window_test();transaction_test();fenv_test();}
    catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
    std::cout<<"Polynomial endpoint filter exact fixtures passed: "<<controls<<" controls, "<<fixtures.size()<<" scenarios\n";return 0;
}
