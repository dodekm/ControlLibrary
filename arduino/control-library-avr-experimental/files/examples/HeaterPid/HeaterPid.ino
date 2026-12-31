// Simulated low-temperature heater process; no physical actuator is connected.
#include <ControlLibrary.h>
using namespace control_library::embedded;
Pid regulator;
float simulated_temperature=20.0f;
uint32_t last_sample=0;
const uint32_t period_ms=100;
void setup(){
  if (!control_library::arduino_pristine_external::profile_consistent()) return;
    Serial.begin(115200);
    PidSettings options;
    options.kp=.12f;options.ki=.04f;options.kd=0.0f;
    options.sample_time=.1f;options.derivative_filter_time_constant=0.0f;
    options.minimum_output=0.0f;options.maximum_output=1.0f;
    const Status status=regulator.configure(options);
    if(!succeeded(status))Serial.println("PID configuration rejected");
    last_sample=millis();
}
void loop(){
    const uint32_t now=millis();
    if(static_cast<uint32_t>(now-last_sample)<period_ms)return;
    // One nominal sample; no catch-up burst, unsigned wrap-safe comparison.
    // Real applications must establish their own sampling/jitter policy.
    last_sample=now;
    float command=0.0f;
    const Status status=regulator.step(25.0f,simulated_temperature,command);
    if(!succeeded(status)) { command=0.0f; Serial.println("PID update rejected"); }
    simulated_temperature += .1f*(2.0f*command-.2f*(simulated_temperature-20.0f));
    Serial.print(simulated_temperature,3);Serial.print(',');Serial.println(command,3);
}