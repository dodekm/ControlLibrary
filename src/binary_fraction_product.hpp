#pragma once

#include <array>
#include <cstdint>

namespace control_library::detail {

// The inputs are binary64 fractions from frexp. The two high parts use at
// most 26 bits, and the low parts use at most 27. Subdividing one low part
// keeps every product at or below 53 bits of precision without hardware FMA.
inline std::array<double, 5> binary_fraction_products(double a, double b) {
    const auto leading = [](double fraction) {
        return static_cast<double>(static_cast<std::int32_t>(fraction * 0x1p26)) * 0x1p-26;
    };
    const double a_high = leading(a), b_high = leading(b);
    const double a_low = a - a_high, b_low = b - b_high;
    const double b_middle = static_cast<double>(static_cast<std::int32_t>(b_low * 0x1p40)) * 0x1p-40;
    const double b_tail = b_low - b_middle;
    return {a_high * b_high, a_high * b_low, a_low * b_high, a_low * b_middle, a_low * b_tail};
}

} // namespace control_library::detail
