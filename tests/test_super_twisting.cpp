#include <control_library/super_twisting.hpp>
#include <cfenv>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

using namespace control_library;
namespace {
void require(bool ok,const std::string& msg){if(!ok)throw std::runtime_error(msg);}
template<class E,class F> void rejected(F f,const char* msg){bool ok=false;try{f();}catch(const E&){ok=true;}require(ok,msg);}
void check(SampledSuperTwisting& c,double s,double raw,double u,double v,double next,bool lo,bool hi,bool freeze){
    const auto r=c.step(s);
    require(r.surface==s&&r.unclamped_control&&*r.unclamped_control==raw&&r.control==u&&
        r.integral_before==v&&r.integral_after==next&&c.integral_state()==next&&
        r.saturated_low==lo&&r.saturated_high==hi&&r.integration_frozen==freeze&&
        !r.update_rounded_away,"exact sampled step");
}
void exact_sequences(){
    { SampledSuperTwisting c({(5.0/2.0),(11.0/4.0),(1.0/2.0),(-5.0/2.0),(1.0/2.0),false},(3.0/2.0));
      check(c,-9.0,9.0,(1.0/2.0),(3.0/2.0),(23.0/8.0),false,true,false);
      check(c,1.0,(3.0/8.0),(3.0/8.0),(23.0/8.0),(3.0/2.0),false,false,false);
      check(c,-1.0,4.0,(1.0/2.0),(3.0/2.0),(23.0/8.0),false,true,false);
      check(c,(-81.0/16.0),(17.0/2.0),(1.0/2.0),(23.0/8.0),(17.0/4.0),false,true,false);
      check(c,(-1.0/16.0),(39.0/8.0),(1.0/2.0),(17.0/4.0),(45.0/8.0),false,true,false);
      check(c,0.0,(45.0/8.0),(1.0/2.0),(45.0/8.0),(45.0/8.0),false,true,false);
      check(c,(-9.0/16.0),(15.0/2.0),(1.0/2.0),(45.0/8.0),7.0,false,true,false);
      check(c,4.0,2.0,(1.0/2.0),7.0,(45.0/8.0),false,true,false);
      check(c,(-25.0/16.0),(35.0/4.0),(1.0/2.0),(45.0/8.0),7.0,false,true,false);
      check(c,(49.0/16.0),(21.0/8.0),(1.0/2.0),7.0,(45.0/8.0),false,true,false);
      check(c,(-1.0/4.0),(55.0/8.0),(1.0/2.0),(45.0/8.0),7.0,false,true,false);
      check(c,(-25.0/4.0),(53.0/4.0),(1.0/2.0),7.0,(67.0/8.0),false,true,false);
    }
    { SampledSuperTwisting c({(5.0/2.0),(7.0/4.0),(1.0/2.0),(-15.0/4.0),4.0,true},-4.0);
      check(c,(9.0/4.0),(-31.0/4.0),(-15.0/4.0),-4.0,-4.0,true,false,true);
      check(c,(-81.0/16.0),(13.0/8.0),(13.0/8.0),-4.0,(-25.0/8.0),false,false,false);
      check(c,(-9.0/4.0),(5.0/8.0),(5.0/8.0),(-25.0/8.0),(-9.0/4.0),false,false,false);
      check(c,(1.0/16.0),(-23.0/8.0),(-23.0/8.0),(-9.0/4.0),(-25.0/8.0),false,false,false);
      check(c,(-81.0/16.0),(5.0/2.0),(5.0/2.0),(-25.0/8.0),(-9.0/4.0),false,false,false);
      check(c,(1.0/4.0),(-7.0/2.0),(-7.0/2.0),(-9.0/4.0),(-9.0/4.0),false,false,true);
      check(c,(9.0/4.0),-6.0,(-15.0/4.0),(-9.0/4.0),(-9.0/4.0),true,false,true);
      check(c,(9.0/4.0),-6.0,(-15.0/4.0),(-9.0/4.0),(-9.0/4.0),true,false,true);
      check(c,(25.0/16.0),(-43.0/8.0),(-15.0/4.0),(-9.0/4.0),(-9.0/4.0),true,false,true);
      check(c,(-121.0/16.0),(37.0/8.0),4.0,(-9.0/4.0),(-9.0/4.0),false,true,true);
      check(c,(-25.0/16.0),(7.0/8.0),(7.0/8.0),(-9.0/4.0),(-11.0/8.0),false,false,false);
      check(c,(-25.0/16.0),(7.0/4.0),(7.0/4.0),(-11.0/8.0),(-1.0/2.0),false,false,false);
    }
    { SampledSuperTwisting c({(5.0/2.0),(1.0/2.0),(1.0/8.0),(-5.0/4.0),3.0,false},(15.0/4.0));
      check(c,0.0,(15.0/4.0),3.0,(15.0/4.0),(15.0/4.0),false,true,false);
      check(c,9.0,(-15.0/4.0),(-5.0/4.0),(15.0/4.0),(59.0/16.0),true,false,false);
      check(c,(25.0/4.0),(-41.0/16.0),(-5.0/4.0),(59.0/16.0),(29.0/8.0),true,false,false);
      check(c,(9.0/4.0),(-1.0/8.0),(-1.0/8.0),(29.0/8.0),(57.0/16.0),false,false,false);
      check(c,4.0,(-23.0/16.0),(-5.0/4.0),(57.0/16.0),(7.0/2.0),true,false,false);
      check(c,(1.0/4.0),(9.0/4.0),(9.0/4.0),(7.0/2.0),(55.0/16.0),false,false,false);
      check(c,(-1.0/4.0),(75.0/16.0),3.0,(55.0/16.0),(7.0/2.0),false,true,false);
      check(c,1.0,1.0,1.0,(7.0/2.0),(55.0/16.0),false,false,false);
      check(c,(-9.0/16.0),(85.0/16.0),3.0,(55.0/16.0),(7.0/2.0),false,true,false);
      check(c,(9.0/4.0),(-1.0/4.0),(-1.0/4.0),(7.0/2.0),(55.0/16.0),false,false,false);
      check(c,(-9.0/16.0),(85.0/16.0),3.0,(55.0/16.0),(7.0/2.0),false,true,false);
      check(c,(-1.0/4.0),(19.0/4.0),3.0,(7.0/2.0),(57.0/16.0),false,true,false);
    }
    { SampledSuperTwisting c({(11.0/4.0),(1.0/2.0),(1.0/4.0),(-5.0/2.0),(13.0/4.0),true},(5.0/2.0));
      check(c,(-121.0/16.0),(161.0/16.0),(13.0/4.0),(5.0/2.0),(5.0/2.0),false,true,true);
      check(c,-1.0,(21.0/4.0),(13.0/4.0),(5.0/2.0),(5.0/2.0),false,true,true);
      check(c,-4.0,8.0,(13.0/4.0),(5.0/2.0),(5.0/2.0),false,true,true);
      check(c,(121.0/16.0),(-81.0/16.0),(-5.0/2.0),(5.0/2.0),(5.0/2.0),true,false,true);
      check(c,(-1.0/4.0),(31.0/8.0),(13.0/4.0),(5.0/2.0),(5.0/2.0),false,true,true);
      check(c,-9.0,(43.0/4.0),(13.0/4.0),(5.0/2.0),(5.0/2.0),false,true,true);
      check(c,(-25.0/16.0),(95.0/16.0),(13.0/4.0),(5.0/2.0),(5.0/2.0),false,true,true);
      check(c,(-25.0/16.0),(95.0/16.0),(13.0/4.0),(5.0/2.0),(5.0/2.0),false,true,true);
      check(c,(121.0/16.0),(-81.0/16.0),(-5.0/2.0),(5.0/2.0),(5.0/2.0),true,false,true);
      check(c,(25.0/4.0),(-35.0/8.0),(-5.0/2.0),(5.0/2.0),(5.0/2.0),true,false,true);
      check(c,(-121.0/16.0),(161.0/16.0),(13.0/4.0),(5.0/2.0),(5.0/2.0),false,true,true);
      check(c,(81.0/16.0),(-59.0/16.0),(-5.0/2.0),(5.0/2.0),(5.0/2.0),true,false,true);
    }
    { SampledSuperTwisting c({(3.0/4.0),(5.0/2.0),(1.0/4.0),(-13.0/4.0),(3.0/4.0),false},(5.0/4.0));
      check(c,1.0,(1.0/2.0),(1.0/2.0),(5.0/4.0),(5.0/8.0),false,false,false);
      check(c,(25.0/4.0),(-5.0/4.0),(-5.0/4.0),(5.0/8.0),0.0,false,false,false);
      check(c,(-1.0/16.0),(3.0/16.0),(3.0/16.0),0.0,(5.0/8.0),false,false,false);
      check(c,0.0,(5.0/8.0),(5.0/8.0),(5.0/8.0),(5.0/8.0),false,false,false);
      check(c,(-25.0/16.0),(25.0/16.0),(3.0/4.0),(5.0/8.0),(5.0/4.0),false,true,false);
      check(c,(-1.0/16.0),(23.0/16.0),(3.0/4.0),(5.0/4.0),(15.0/8.0),false,true,false);
      check(c,1.0,(9.0/8.0),(3.0/4.0),(15.0/8.0),(5.0/4.0),false,true,false);
      check(c,(121.0/16.0),(-13.0/16.0),(-13.0/16.0),(5.0/4.0),(5.0/8.0),false,false,false);
      check(c,(-121.0/16.0),(43.0/16.0),(3.0/4.0),(5.0/8.0),(5.0/4.0),false,true,false);
      check(c,(49.0/16.0),(-1.0/16.0),(-1.0/16.0),(5.0/4.0),(5.0/8.0),false,false,false);
      check(c,(-25.0/16.0),(25.0/16.0),(3.0/4.0),(5.0/8.0),(5.0/4.0),false,true,false);
      check(c,(-1.0/16.0),(23.0/16.0),(3.0/4.0),(5.0/4.0),(15.0/8.0),false,true,false);
    }
    { SampledSuperTwisting c({(1.0/4.0),(3.0/2.0),(1.0/2.0),-3.0,(15.0/4.0),true},(13.0/4.0));
      check(c,-4.0,(15.0/4.0),(15.0/4.0),(13.0/4.0),(13.0/4.0),false,false,true);
      check(c,(-1.0/4.0),(27.0/8.0),(27.0/8.0),(13.0/4.0),(13.0/4.0),false,false,true);
      check(c,(-121.0/16.0),(63.0/16.0),(15.0/4.0),(13.0/4.0),(13.0/4.0),false,true,true);
      check(c,(9.0/4.0),(23.0/8.0),(23.0/8.0),(13.0/4.0),(5.0/2.0),false,false,false);
      check(c,(25.0/16.0),(35.0/16.0),(35.0/16.0),(5.0/2.0),(7.0/4.0),false,false,false);
      check(c,(-25.0/4.0),(19.0/8.0),(19.0/8.0),(7.0/4.0),(5.0/2.0),false,false,false);
      check(c,(-121.0/16.0),(51.0/16.0),(51.0/16.0),(5.0/2.0),(5.0/2.0),false,false,true);
      check(c,(121.0/16.0),(29.0/16.0),(29.0/16.0),(5.0/2.0),(7.0/4.0),false,false,false);
      check(c,-9.0,(5.0/2.0),(5.0/2.0),(7.0/4.0),(5.0/2.0),false,false,false);
      check(c,(49.0/16.0),(33.0/16.0),(33.0/16.0),(5.0/2.0),(7.0/4.0),false,false,false);
      check(c,-4.0,(9.0/4.0),(9.0/4.0),(7.0/4.0),(5.0/2.0),false,false,false);
      check(c,(1.0/16.0),(39.0/16.0),(39.0/16.0),(5.0/2.0),(7.0/4.0),false,false,false);
    }
    { SampledSuperTwisting c({3.0,2.0,(1.0/8.0),-3.0,(5.0/4.0),false},(3.0/2.0));
      check(c,0.0,(3.0/2.0),(5.0/4.0),(3.0/2.0),(3.0/2.0),false,true,false);
      check(c,0.0,(3.0/2.0),(5.0/4.0),(3.0/2.0),(3.0/2.0),false,true,false);
      check(c,(-25.0/4.0),9.0,(5.0/4.0),(3.0/2.0),(7.0/4.0),false,true,false);
      check(c,(-9.0/4.0),(25.0/4.0),(5.0/4.0),(7.0/4.0),2.0,false,true,false);
      check(c,9.0,-7.0,-3.0,2.0,(7.0/4.0),true,false,false);
      check(c,(1.0/16.0),1.0,1.0,(7.0/4.0),(3.0/2.0),false,false,false);
      check(c,(1.0/16.0),(3.0/4.0),(3.0/4.0),(3.0/2.0),(5.0/4.0),false,false,false);
      check(c,4.0,(-19.0/4.0),-3.0,(5.0/4.0),1.0,true,false,false);
      check(c,-4.0,7.0,(5.0/4.0),1.0,(5.0/4.0),false,true,false);
      check(c,(9.0/4.0),(-13.0/4.0),-3.0,(5.0/4.0),1.0,true,false,false);
      check(c,-1.0,4.0,(5.0/4.0),1.0,(5.0/4.0),false,true,false);
      check(c,(-1.0/4.0),(11.0/4.0),(5.0/4.0),(5.0/4.0),(3.0/2.0),false,true,false);
    }
    { SampledSuperTwisting c({(5.0/4.0),(1.0/2.0),(1.0/8.0),-3.0,(5.0/2.0),true},-4.0);
      check(c,(25.0/4.0),(-57.0/8.0),-3.0,-4.0,-4.0,true,false,true);
      check(c,(-9.0/4.0),(-17.0/8.0),(-17.0/8.0),-4.0,(-63.0/16.0),false,false,false);
      check(c,(1.0/4.0),(-73.0/16.0),-3.0,(-63.0/16.0),(-63.0/16.0),true,false,true);
      check(c,(-9.0/4.0),(-33.0/16.0),(-33.0/16.0),(-63.0/16.0),(-31.0/8.0),false,false,false);
      check(c,(1.0/4.0),(-9.0/2.0),-3.0,(-31.0/8.0),(-31.0/8.0),true,false,true);
      check(c,(1.0/16.0),(-67.0/16.0),-3.0,(-31.0/8.0),(-31.0/8.0),true,false,true);
      check(c,-1.0,(-21.0/8.0),(-21.0/8.0),(-31.0/8.0),(-61.0/16.0),false,false,false);
      check(c,(25.0/16.0),(-43.0/8.0),-3.0,(-61.0/16.0),(-61.0/16.0),true,false,true);
      check(c,1.0,(-81.0/16.0),-3.0,(-61.0/16.0),(-61.0/16.0),true,false,true);
      check(c,(-121.0/16.0),(-3.0/8.0),(-3.0/8.0),(-61.0/16.0),(-15.0/4.0),false,false,false);
      check(c,4.0,(-25.0/4.0),-3.0,(-15.0/4.0),(-15.0/4.0),true,false,true);
      check(c,(9.0/16.0),(-75.0/16.0),-3.0,(-15.0/4.0),(-15.0/4.0),true,false,true);
    }
    { SampledSuperTwisting c({(5.0/2.0),(5.0/4.0),(1.0/8.0),(-1.0/2.0),2.0,false},(7.0/4.0));
      check(c,9.0,(-23.0/4.0),(-1.0/2.0),(7.0/4.0),(51.0/32.0),true,false,false);
      check(c,(1.0/16.0),(31.0/32.0),(31.0/32.0),(51.0/32.0),(23.0/16.0),false,false,false);
      check(c,(-121.0/16.0),(133.0/16.0),2.0,(23.0/16.0),(51.0/32.0),false,true,false);
      check(c,(-81.0/16.0),(231.0/32.0),2.0,(51.0/32.0),(7.0/4.0),false,true,false);
      check(c,(9.0/16.0),(-1.0/8.0),(-1.0/8.0),(7.0/4.0),(51.0/32.0),false,false,false);
      check(c,(-81.0/16.0),(231.0/32.0),2.0,(51.0/32.0),(7.0/4.0),false,true,false);
      check(c,(-9.0/4.0),(11.0/2.0),2.0,(7.0/4.0),(61.0/32.0),false,true,false);
      check(c,-9.0,(301.0/32.0),2.0,(61.0/32.0),(33.0/16.0),false,true,false);
      check(c,(1.0/16.0),(23.0/16.0),(23.0/16.0),(33.0/16.0),(61.0/32.0),false,false,false);
      check(c,(-9.0/16.0),(121.0/32.0),2.0,(61.0/32.0),(33.0/16.0),false,true,false);
      check(c,(121.0/16.0),(-77.0/16.0),(-1.0/2.0),(33.0/16.0),(61.0/32.0),true,false,false);
      check(c,(-9.0/16.0),(121.0/32.0),2.0,(61.0/32.0),(33.0/16.0),false,true,false);
    }
    { SampledSuperTwisting c({(11.0/4.0),1.0,(1.0/4.0),-4.0,(3.0/4.0),true},4.0);
      check(c,0.0,4.0,(3.0/4.0),4.0,4.0,false,true,false);
      check(c,(9.0/4.0),(-1.0/8.0),(-1.0/8.0),4.0,(15.0/4.0),false,false,false);
      check(c,9.0,(-9.0/2.0),-4.0,(15.0/4.0),(15.0/4.0),true,false,true);
      check(c,9.0,(-9.0/2.0),-4.0,(15.0/4.0),(15.0/4.0),true,false,true);
      check(c,(25.0/16.0),(5.0/16.0),(5.0/16.0),(15.0/4.0),(7.0/2.0),false,false,false);
      check(c,(9.0/16.0),(23.0/16.0),(3.0/4.0),(7.0/2.0),(13.0/4.0),false,true,false);
      check(c,(9.0/4.0),(-7.0/8.0),(-7.0/8.0),(13.0/4.0),3.0,false,false,false);
      check(c,4.0,(-5.0/2.0),(-5.0/2.0),3.0,(11.0/4.0),false,false,false);
      check(c,-4.0,(33.0/4.0),(3.0/4.0),(11.0/4.0),(11.0/4.0),false,true,true);
      check(c,(-49.0/16.0),(121.0/16.0),(3.0/4.0),(11.0/4.0),(11.0/4.0),false,true,true);
      check(c,(49.0/16.0),(-33.0/16.0),(-33.0/16.0),(11.0/4.0),(5.0/2.0),false,false,false);
      check(c,(-1.0/16.0),(51.0/16.0),(3.0/4.0),(5.0/2.0),(5.0/2.0),false,true,true);
    }
    { SampledSuperTwisting c({(1.0/4.0),(5.0/2.0),(1.0/4.0),(-3.0/4.0),(11.0/4.0),false},(-3.0/2.0));
      check(c,(81.0/16.0),(-33.0/16.0),(-3.0/4.0),(-3.0/2.0),(-17.0/8.0),true,false,false);
      check(c,-4.0,(-13.0/8.0),(-3.0/4.0),(-17.0/8.0),(-3.0/2.0),true,false,false);
      check(c,0.0,(-3.0/2.0),(-3.0/4.0),(-3.0/2.0),(-3.0/2.0),true,false,false);
      check(c,(1.0/4.0),(-13.0/8.0),(-3.0/4.0),(-3.0/2.0),(-17.0/8.0),true,false,false);
      check(c,(-81.0/16.0),(-25.0/16.0),(-3.0/4.0),(-17.0/8.0),(-3.0/2.0),true,false,false);
      check(c,1.0,(-7.0/4.0),(-3.0/4.0),(-3.0/2.0),(-17.0/8.0),true,false,false);
      check(c,(-25.0/16.0),(-29.0/16.0),(-3.0/4.0),(-17.0/8.0),(-3.0/2.0),true,false,false);
      check(c,(49.0/16.0),(-31.0/16.0),(-3.0/4.0),(-3.0/2.0),(-17.0/8.0),true,false,false);
      check(c,(81.0/16.0),(-43.0/16.0),(-3.0/4.0),(-17.0/8.0),(-11.0/4.0),true,false,false);
      check(c,(49.0/16.0),(-51.0/16.0),(-3.0/4.0),(-11.0/4.0),(-27.0/8.0),true,false,false);
      check(c,0.0,(-27.0/8.0),(-3.0/4.0),(-27.0/8.0),(-27.0/8.0),true,false,false);
      check(c,(-1.0/16.0),(-53.0/16.0),(-3.0/4.0),(-27.0/8.0),(-11.0/4.0),true,false,false);
    }
    { SampledSuperTwisting c({(5.0/4.0),2.0,(1.0/8.0),(-5.0/4.0),2.0,true},-1.0);
      check(c,4.0,(-7.0/2.0),(-5.0/4.0),-1.0,-1.0,true,false,true);
      check(c,(9.0/4.0),(-23.0/8.0),(-5.0/4.0),-1.0,-1.0,true,false,true);
      check(c,(-9.0/16.0),(-1.0/16.0),(-1.0/16.0),-1.0,(-3.0/4.0),false,false,false);
      check(c,(-1.0/16.0),(-7.0/16.0),(-7.0/16.0),(-3.0/4.0),(-1.0/2.0),false,false,false);
      check(c,-1.0,(3.0/4.0),(3.0/4.0),(-1.0/2.0),(-1.0/4.0),false,false,false);
      check(c,0.0,(-1.0/4.0),(-1.0/4.0),(-1.0/4.0),(-1.0/4.0),false,false,false);
      check(c,(121.0/16.0),(-59.0/16.0),(-5.0/4.0),(-1.0/4.0),(-1.0/4.0),true,false,true);
      check(c,(-81.0/16.0),(41.0/16.0),2.0,(-1.0/4.0),(-1.0/4.0),false,true,true);
      check(c,(81.0/16.0),(-49.0/16.0),(-5.0/4.0),(-1.0/4.0),(-1.0/4.0),true,false,true);
      check(c,(-25.0/16.0),(21.0/16.0),(21.0/16.0),(-1.0/4.0),0.0,false,false,false);
      check(c,9.0,(-15.0/4.0),(-5.0/4.0),0.0,0.0,true,false,true);
      check(c,1.0,(-5.0/4.0),(-5.0/4.0),0.0,0.0,false,false,true);
    }
    std::cout<<"144 independent exact sampled-law steps PASS\n";
}
void causal_and_antiwindup(){
    constexpr double inf=std::numeric_limits<double>::infinity();
    SampledSuperTwisting c({3.,2.,.25,-inf,inf,true});
    check(c,4.,-6.,-6.,0.,-.5,false,false,false);
    check(c,-4.,5.5,5.5,-.5,0.,false,false,false);
    check(c,0.,0.,0.,0.,0.,false,false,false);
    // Current command uses v[k], not v_next. Strictly zero surface does not integrate.
    SampledSuperTwisting ia({1.,1.,.5,-2.,2.,true},-5.);
    check(ia,-1.,-4.,-2.,-5.,-4.5,true,false,false); // inward, still below lower
    SampledSuperTwisting f({1.,1.,.5,-1.25,2.,true});
    check(f,1.,-1.,-1.,0.,0.,false,false,true); // prospective overshoot from inside
    SampledSuperTwisting nw({1.,1.,.5,-1.25,2.,false});
    check(nw,1.,-1.,-1.,0.,-.5,false,false,false);
    check(nw,1.,-1.5,-1.25,-.5,-1.,true,false,false); // disabled AW permits windup
    const auto h=nw.step(0.);
    require(h.control==-1.&&nw.integral_state()==-1.,"zero surface keeps integral");
    SampledSuperTwisting reversed({1.,20.,1.,-2.,2.,true},-5.);
    check(reversed,-1.,-4.,-2.,-5.,-5.,true,false,true); // one huge inward update would cross opposite bound
    SampledSuperTwisting ir({1.5,1.,.125,-inf,inf,false},.25);
    const auto r=ir.step(2.);
    require(std::abs(r.control-(-1.8713203435596426))<1e-14,"100-digit irrational mathematical reference");
}
void range_controls(){
    const double inf=std::numeric_limits<double>::infinity(),M=std::numeric_limits<double>::max(),eta=std::numeric_limits<double>::denorm_min();
    SampledSuperTwisting cancel({M,1.,.5,-inf,inf,false},M);
    const auto a=cancel.step(4.);
    require(a.control==-M&&a.unclamped_control&&*a.unclamped_control==-M&&a.update_rounded_away&&
        a.integral_after==M&&!a.integration_frozen,"unrepresentable switching term cancels exact represented integral");
    SampledSuperTwisting clip({M,1.,1.,-1.,1.,true});
    const auto b=clip.step(4.);
    require(b.control==-1.&&!b.unclamped_control&&b.saturated_low&&b.integration_frozen&&b.integral_after==0.,"genuine raw overflow clamped with diagnostics");
    SampledSuperTwisting delta({1.,M,M,-1.,1.,true});
    const auto e=delta.step(1.);
    require(e.control==-1.&&!e.saturated_low&&e.integration_frozen&&e.integral_after==0.,"unrepresentable outward increment rejected before state conversion");
    SampledSuperTwisting state_over({1.,M,M,-inf,inf,false},.25);
    rejected<std::overflow_error>([&]{(void)state_over.step(1.);},"required integral state overflow");
    require(state_over.integral_state()==.25,"integral update overflow atomic");
    SampledSuperTwisting command_over({M,1.,1.,-inf,inf,false},0.);
    rejected<std::overflow_error>([&]{(void)command_over.step(4.);},"required unclipped command overflow");
    require(command_over.integral_state()==0.,"command overflow atomic");
    SampledSuperTwisting tiny({1.,.5,eta,-inf,inf,false},eta);
    const auto t=tiny.step(1.);
    require(t.integral_after==0.&&!t.update_rounded_away,"half-subnormal exact update before final rounding");
    SampledSuperTwisting near_max({M,eta,1.,-inf,inf,false},-eta);
    const auto old=near_max.step(1.);
    require(old.control==-M&&old.unclamped_control&&*old.unclamped_control==-M&&old.integral_after==-2.*eta,
        "true raw below -MAX but rounded finite, accepted under stated contract");

    // Exact raw/prospective comparisons must distinguish values that round
    // to the actuator bound from values strictly beyond it.
    SampledSuperTwisting alias({1.,1.,eta,-1.,1.,true},-eta);
    auto n=alias.step(-1.);
    require(n.control==1.&&!n.saturated_high&&!n.integration_frozen&&n.integral_after==0.,"exact prospective equality accepted");
    n=alias.step(-1.);
    require(n.control==1.&&!n.saturated_high&&n.integration_frozen&&n.integral_after==0.,"exact outward tiny step frozen");
    alias.reset(eta);n=alias.step(1.);
    require(n.control==-1.&&!n.saturated_low&&!n.integration_frozen&&n.integral_after==0.,"negative prospective equality");
    n=alias.step(1.);
    require(n.integration_frozen&&n.control==-1.&&!n.saturated_low,"negative tiny outward increment");
    // g=2^-54, v=1-2^-53, delta=2^-54. Exact prospective command=1,
    // but v_next rounds to 1, so retained next raw would be >1: freeze.
    const double previous=std::nextafter(1.,0.);
    SampledSuperTwisting round_guard({0x1p-54,1.,0x1p-54,-1.,1.,true},previous);
    const auto guard=round_guard.step(-1.);
    require(guard.control==1.&&!guard.saturated_high&&guard.integration_frozen&&guard.integral_after==previous,
        "second antiwindup guard prevents rounded-state crossing");
    std::cout<<"Exact represented cancellation, extreme saturation/update, subnormal and rounding guards PASS\n";
}
void model_counterexamples(){
    const double inf=std::numeric_limits<double>::infinity();
    SampledSuperTwisting periodic({3.,2.,1.,-inf,inf,false},1.);
    double s=1.;
    for(int k=0;k<20;++k){
        // Plant ds/dt=u, exact zero-order hold with h=1 and d=0.
        const auto r=periodic.step(s);s+=r.control;
        const double want=k%2==0?-1.:1.;
        require(s==want&&periodic.integral_state()==want,"sampled nonzero period-two counterexample");
    }
    SampledSuperTwisting explicit_step({3.,1.,.25,-inf,inf,false},1.);
    const auto r=explicit_step.step(1.);
    require(1.+.25*r.control==.5&&.5!=.5625,"explicit held sample differs from ideal continuous trajectory");
    SampledSuperTwisting wrong_sign({3.,1.,1.,-inf,inf,false});
    const auto w=wrong_sign.step(1.);
    require(1.-w.control==4.,"wrong input sign does not reach");
    SampledSuperTwisting unreachable({3.,1.,1.,-1.,1.,true});
    double state=1.;
    for(int i=0;i<4;++i){
        const auto a=unreachable.step(state);
        const double next=state+a.control+2.; // d=2, |u|<=1, derivative positive
        require(next>state&&a.control==-1.&&a.integration_frozen,"unreachable saturation cannot reject disturbance");
        state=next;
    }
    std::cout<<"Explicit sample, nonzero limit cycle, wrong-sign and inaccessible disturbance controls PASS\n";
}
void invalid_domains(){
    const double inf=std::numeric_limits<double>::infinity(),nan=std::numeric_limits<double>::quiet_NaN();
    rejected<std::invalid_argument>([]{SampledSuperTwisting c({0.,1.,1.});},"zero k1");
    rejected<std::invalid_argument>([]{SampledSuperTwisting c({1.,-1.,1.});},"negative k2");
    rejected<std::invalid_argument>([&]{SampledSuperTwisting c({1.,1.,inf});},"infinite sample period");
    rejected<std::invalid_argument>([&]{SampledSuperTwisting c({1.,1.,1.,nan,1.,true});},"NaN limit");
    rejected<std::invalid_argument>([]{SampledSuperTwisting c({1.,1.,1.,1.,1.,true});},"equal limits");
    rejected<std::invalid_argument>([&]{SampledSuperTwisting c({},nan);},"NaN initialization");
    SampledSuperTwisting c({},.75);
    rejected<std::invalid_argument>([&]{(void)c.step(inf);},"infinite surface");require(c.integral_state()==.75,"invalid step atomic");
    rejected<std::invalid_argument>([&]{c.reset(nan);},"NaN reset");require(c.integral_state()==.75,"invalid reset atomic");
    c.reset(-.5);require(c.integral_state()==-.5,"reset");
    const int mode=std::fegetround();
    if(std::fesetround(FE_DOWNWARD)==0){
        bool failed=false;try{(void)c.step(1.);}catch(const std::runtime_error&){failed=true;}
        const int current=std::fegetround();const int restored=std::fesetround(mode);
        require(failed&&current==FE_DOWNWARD&&restored==0&&c.integral_state()==-.5,"nonnearest rejected transactionally");
    }
    std::fenv_t saved{};
    if(std::feholdexcept(&saved)==0){
        struct Restore{const std::fenv_t& s;~Restore(){std::fesetenv(&s);}} restore{saved};
        require(std::fesetround(FE_TONEAREST)==0&&std::feclearexcept(FE_ALL_EXCEPT)==0&&std::feraiseexcept(FE_DIVBYZERO)==0,"seed flags");
        const int flags=std::fetestexcept(FE_ALL_EXCEPT);
        rejected<std::invalid_argument>([&]{(void)c.step(nan);},"invalid surface after guard");
        require((flags&FE_DIVBYZERO)!=0&&std::fetestexcept(FE_ALL_EXCEPT)==flags,"guard restores standard flags");
    }
}
}
int main(){exact_sequences();causal_and_antiwindup();range_controls();model_counterexamples();invalid_domains();return 0;}
