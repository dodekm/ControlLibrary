// Arduino-ESP32 link-only fixture. Does not access peripherals.
#include <control_library/modeling.hpp>

namespace {
volatile double observed = 0.0;
}

void setup() {
    using namespace control_library;
    DiscreteStateSpace system{
        Matrix::Constant(1, 1, 0.5), Matrix::Ones(1, 1),
        Matrix::Ones(1, 1), Matrix::Zero(1, 1), 0.01};
    const Vector initial = Vector::Constant(1, 2.0);
    const Vector input = Vector::Constant(1, 3.0);
    observed = step(system, initial, input)(0); // Expected value: 4.0.
}

void loop() {}
