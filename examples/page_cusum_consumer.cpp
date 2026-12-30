#include <control_library/page_cusum.hpp>
#include <iostream>

int main(){
    using namespace control_library;
    PageCusumDetector d({0.,.25,.25,1.,1.});
    const auto a=d.step(.75),b=d.step(.75),c=d.step(-10.);
    if(a.alarm!=PageCusumAlarm::none||a.upward.value!=.5||!a.consumed||
       b.alarm!=PageCusumAlarm::upward||!b.upward.reaches_threshold||b.observations!=2||
       !b.first_alarm_observation||*b.first_alarm_observation!=1||c.consumed||c.observations!=2)return 1;
    d.reset();if(d.snapshot().alarm!=PageCusumAlarm::none||d.snapshot().observations!=0)return 2;
    PageCusumDetector exact({0.,0.,0.,1.,1.});
    (void)exact.step(0x1.fffffffffffffp-1);
    const auto alias=exact.step(0x1p-54);
    if(alias.upward.value!=1.||alias.upward.reaches_threshold||alias.alarm!=PageCusumAlarm::none)return 3;
    const auto threshold=exact.step(0x1p-54);
    if(threshold.alarm!=PageCusumAlarm::upward||!threshold.upward.reaches_threshold)return 4;
    std::cout<<"Page CUSUM consumer passed\n";return 0;
}
