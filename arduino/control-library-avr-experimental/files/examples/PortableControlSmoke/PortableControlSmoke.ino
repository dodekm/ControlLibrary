// Generic in-memory sampled control smoke; no peripheral or actuator I/O.
#include <ControlLibrary.h>
using namespace control_library::embedded;

volatile float measured_value=.25f;
volatile float target_value=1.0f;
volatile float portable_output=0.0f;
volatile uint8_t portable_status=0xff;

void setup() {
  if (!control_library::arduino_pristine_external::profile_consistent()) return;
  Pid pid;
  PidSettings p;
  p.kp=.25f;p.ki=.125f;p.kd=.0625f;p.sample_time=.125f;
  p.derivative_filter_time_constant=.25f;p.minimum_output=-1.0f;p.maximum_output=1.0f;
  Relay relay;
  RelaySettings r;
  r.half_width=.25f;r.low_output=0.0f;r.high_output=1.0f;
  r.direction=RelayDirection::high_when_below;r.initial_high=false;
  Status s=pid.configure(p),t=relay.configure(r);
  float command=0.0f,relay_command=0.0f;
  if(succeeded(s)&&succeeded(t)) {
    for(unsigned i=0;i<4;++i) {
      const float y=measured_value,reference=target_value;
      s=pid.step(reference,y,command);
      t=relay.step(reference,y,relay_command);
      if(!succeeded(s)||!succeeded(t))break;
      measured_value=y+.125f*command;
    }
  }
  portable_output=command+relay_command;
  portable_status=static_cast<uint8_t>(s)|static_cast<uint8_t>(t);
}
void loop() {}
