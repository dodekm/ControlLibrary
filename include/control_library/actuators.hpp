/// @file
/// @brief Electrical and mechanical equations for an ideal geared DC motor.
/// @ingroup cl_robotics

#pragma once

#include <cmath>
#include <stdexcept>

namespace control_library {

/// @brief Positive finite motor constants in SI units.
struct DcMotorParameters {
    /// @brief Winding resistance in ohms.
    double resistance;
    /// @brief Winding inductance in henries.
    double inductance;
    /// @brief Motor shaft torque per ampere in N·m/A.
    double torque_constant;
    /// @brief Induced voltage per motor shaft angular velocity in V·s/rad.
    double back_emf_constant;
    /// @brief Positive ratio of motor speed to joint speed.
    double gear_ratio{1};
};

/// @brief Ideal geared DC motor with a single winding current state.
///
/// The ideal gear multiplies joint speed to obtain motor speed and multiplies motor torque to
/// obtain joint torque.
class DcMotor {
  public:
    /// @brief Construct a motor and copy its parameter values.
    /// @param parameters Physical constants of the motor and gear.
    /// @throws std::invalid_argument If any parameter is nonfinite or nonpositive.
    explicit DcMotor(DcMotorParameters parameters) : parameters_(parameters) {
        const auto positive = [](double v) { return std::isfinite(v) && v > 0; };
        if (!positive(parameters.resistance) || !positive(parameters.inductance) ||
            !positive(parameters.torque_constant) || !positive(parameters.back_emf_constant) ||
            !positive(parameters.gear_ratio)) {
            throw std::invalid_argument("DC motor parameters must be finite and positive");
        }
    }

    /// @brief Compute the derivative of winding current.
    /// @tparam Scalar Arithmetic or automatic differentiation scalar.
    /// @param voltage Applied terminal voltage in V.
    /// @param current Winding current in A.
    /// @param joint_velocity Joint angular velocity in rad/s.
    /// @return Current derivative in A/s after winding voltage drop and reflected back EMF.
    template <typename Scalar>
    Scalar current_derivative(const Scalar& voltage, const Scalar& current,
                              const Scalar& joint_velocity) const {
        return (voltage - parameters_.resistance * current -
                (parameters_.back_emf_constant * parameters_.gear_ratio) * joint_velocity) /
               parameters_.inductance;
    }

    /// @brief Map winding current to joint torque.
    /// @tparam Scalar Arithmetic or automatic differentiation scalar.
    /// @param current Winding current in A.
    /// @return Joint torque in N·m under the ideal gear model.
    template <typename Scalar> Scalar joint_torque(const Scalar& current) const {
        return (parameters_.torque_constant * parameters_.gear_ratio) * current;
    }

    /// @brief Access the motor constants.
    /// @return Stored parameters by reference, valid during this object’s lifetime.
    const DcMotorParameters& parameters() const noexcept {
        return parameters_;
    }

  private:
    DcMotorParameters parameters_;
};

}
