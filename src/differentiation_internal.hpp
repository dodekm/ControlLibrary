#pragma once

#include <control_library/differentiation.hpp>

namespace control_library::detail {

// Differentiate a deterministic map whose value has already been evaluated
// at exactly point. The caller retains the nominal value and its ownership;
// only the two probes per coordinate are evaluated here.
Matrix central_jacobian_at_known_value(const VectorMap& function, const Vector& point,
                                       const Vector& value, const DifferentiationOptions& options);

} // namespace control_library::detail
