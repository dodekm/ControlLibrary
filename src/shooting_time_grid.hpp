#pragma once

#include <control_library/types.hpp>

#include <cmath>
#include <stdexcept>
#include <vector>

namespace control_library::detail {

// The legacy valid affine clock has two binary64 roundings: first the
// elapsed product, then the addition to the initial time. Materialize
// the product in a volatile double to forbid contraction into an FMA
// even when the ordinary compiler contraction mode is enabled. The
// whole-grid fallback intentionally uses explicit std::fma instead.
inline double separately_rounded_affine_time_node(double initial_time,
                                                 double sample_time, Eigen::Index k) {
    volatile double elapsed = static_cast<double>(k) * sample_time;
    return initial_time + elapsed;
}

// Transcription and intersample verification must select the same entire
// grid, not independently prefer one rounding expression at each node.
// Callers have already validated the horizon and sample period.
inline void fill_shooting_time_grid(std::vector<double>& time, double initial_time,
                                    double sample_time, Eigen::Index horizon) {
    time.resize(static_cast<std::size_t>(horizon + 1));
    bool valid_grid = true;
    for (Eigen::Index k = 0; k <= horizon; ++k) {
        time[k] = separately_rounded_affine_time_node(initial_time, sample_time, k);
        if (!std::isfinite(time[k]) || (k != 0 && !(time[k] > time[k - 1]))) {
            valid_grid = false;
            break;
        }
    }
    if (!valid_grid) {
        // Preserve the usual valid clock. If the separately rounded
        // elapsed time overflows or collapses a node, retry the whole
        // affine grid with one rounding per node before any callback.
        for (Eigen::Index k = 0; k <= horizon; ++k) {
            time[k] = std::fma(static_cast<double>(k), sample_time,
                               initial_time);
            if (!std::isfinite(time[k]) || (k != 0 && !(time[k] > time[k - 1]))) {
                throw std::invalid_argument("Multiple-shooting grid must advance in representable time");
            }
        }
    }
}
} // namespace control_library::detail
