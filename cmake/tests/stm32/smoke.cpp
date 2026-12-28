// Public-package smoke test. Use one matrix-based model and one stateful controller.
// A bare-metal build links this fixture; only the native test must be run.
#include <control_library/control_library.hpp>

#if defined(CONTROLLIBRARY_CHECK_M4F)
#if !defined(__ARM_ARCH_7EM__) || !defined(__thumb__) || !defined(__ARM_PCS_VFP) || \
    !defined(__ARM_FP) || ((__ARM_FP & 4) == 0)
#error "Expected Thumb ARMv7E-M with a hardware floating-point calling convention"
#endif
#endif

int main() {
    namespace cl = control_library;
    const cl::DiscreteStateSpace plant{cl::Matrix::Constant(1, 1, 0.75),
                                       cl::Matrix::Constant(1, 1, 0.25), cl::Matrix::Ones(1, 1),
                                       cl::Matrix::Zero(1, 1), 0.125};
    cl::validate(plant);

    cl::PidOptions settings;
    settings.kp = 1.0;
    settings.sample_time = plant.sample_time;
    cl::SampledPid controller(settings);
    double temperature = 0.0;
    for (int k = 0; k < 8; ++k) {
        const double heater = controller.step(1.0, temperature);
        temperature = plant.A(0, 0) * temperature + plant.B(0, 0) * heater;
    }
    // x[k+1] = x[k]/2 + 1/4; all intermediate values are exactly binary.
    return temperature == 255.0 / 512.0 ? 0 : 1;
}
