#pragma once

#include <control_library/ode.hpp>

namespace control_library::detail {

// Keep the endpoint and termination diagnostics without storing the trajectory.
TimedOdeResult integrate_dormand_prince_endpoint(const TimedRhs& rhs, const Vector& initial_state,
                                                double initial_time, double final_time,
                                                const TimedOdeOptions& options);

} // namespace control_library::detail
