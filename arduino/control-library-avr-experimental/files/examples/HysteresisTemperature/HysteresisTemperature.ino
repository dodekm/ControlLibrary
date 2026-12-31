// Simulated temperature hysteresis demonstration; not hardware safety logic.
#include <ControlLibrary.h>
using namespace control_library::embedded;
Relay relay;
float temperature=21.0f;
uint32_t last_sample=0;
void setup(){
  if (!control_library::arduino_pristine_external::profile_consistent()) return;
    Serial.begin(115200);
    RelaySettings option;
    option.half_width=.25f;option.low_output=0.0f;option.high_output=1.0f;
    option.direction=RelayDirection::high_when_below;
    option.initial_high=false;
    if(!succeeded(relay.configure(option)))Serial.println("Relay configuration rejected");
    last_sample=millis();
}
void loop(){
    const uint32_t now=millis();
    if(static_cast<uint32_t>(now-last_sample)<100u)return;
    last_sample=now;
    float output=0.0f;
    if(!succeeded(relay.step(23.0f,temperature,output))){output=0.0f;Serial.println("Relay update rejected");}
    temperature += .1f*(1.0f*output-.1f*(temperature-20.0f));
    Serial.print(temperature,3);Serial.print(',');Serial.println(output,1);
}