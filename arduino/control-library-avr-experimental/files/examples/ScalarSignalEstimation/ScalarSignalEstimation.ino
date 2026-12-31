// Simulated low-rate scalar sensor; deliberately no physical actuation or GPIO.
#include <ControlLibrary.h>
using namespace control_library::embedded;
static FirstOrderLowPass<float> smooth;
static FixedMovingAverage<float,8> average;
static RunningMoments<float> statistics;
static ScalarKalmanFilter<float> estimator;
static uint32_t previous_us;
static uint8_t sample_index;
static bool ready;
void setup() {
  if (!control_library::arduino_pristine_external::profile_consistent()) return;
  ScalarKalmanOptions<float> model;
  model.a=1.0f; model.b=0.0f; model.h=1.0f; model.q=0.01f; model.r=0.25f;
  ready=succeeded(smooth.configure(0.1f,0.2f,20.0f)) && succeeded(average.configure(20.0f)) &&
        succeeded(estimator.configure(model,20.0f,1.0f));
  previous_us=static_cast<uint32_t>(micros());
}
void loop() {
  if (!ready) return;
  const uint32_t now=static_cast<uint32_t>(micros());
  // Subtract in the unsigned timer domain first; only then convert to float.
  // Wrap-safe when the elapsed interval is less than one complete timer cycle.
  const uint32_t elapsed=static_cast<uint32_t>(now-previous_us);
  if (elapsed < UINT32_C(100000)) return;
  const float elapsed_seconds=static_cast<float>(elapsed)*1.0e-6f;
  previous_us=now;
  // Model uses nominal 0.1 s sampling; do not silently treat variable time as
  // exact nominal time. Reset/skips or resample in an actual scheduling system.
  if (elapsed_seconds>0.15f) return;
  const float simulated=20.0f+static_cast<float>(sample_index%5u)*0.25f;
  ++sample_index;
  float filtered,mean;
  ScalarKalmanUpdate<float> update;
  if (!succeeded(smooth.step(simulated,filtered)) || !succeeded(average.step(simulated,mean)) ||
      !succeeded(estimator.step(0.0f,simulated,update)) || !succeeded(statistics.update(simulated))) {
    ready=false; return;
  }
  // Debugger-visible data sink avoids Serial/USB requirements on minimal cores.
  static volatile float sink=0.0f;
  sink=filtered+mean+update.estimate;
}
