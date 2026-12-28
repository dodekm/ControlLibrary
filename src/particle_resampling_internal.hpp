#pragma once

#include <control_library/types.hpp>

namespace control_library::detail {

// Monotone inverse-CDF scan for a nonempty probability vector.
class ParticleResamplingCdf {
  public:
    explicit ParticleResamplingCdf(const Vector& weights)
        : weights_(weights), last_supported_(weights.size() - 1) {
        while (index_ < last_supported_ && weights(index_) == 0.0)
            ++index_;
        while (last_supported_ > index_ && weights(last_supported_) == 0.0)
            --last_supported_;
        cumulative_ = weights(index_);
    }

    Eigen::Index select(double position) {
        // Only a position beyond the current cumulative mass advances.
        // Interior zero masses cannot stop that advance.
        while (index_ < last_supported_ && position > cumulative_)
            cumulative_ += weights_(++index_);
        return index_;
    }

  private:
    const Vector& weights_;
    Eigen::Index index_{0};
    Eigen::Index last_supported_;
    double cumulative_;
};

} // namespace control_library::detail
