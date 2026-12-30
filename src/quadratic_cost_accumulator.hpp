#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace control_library::detail {

// For quadratic costs and loss differences outside the ordinary reduction's
// accuracy or range. Signed binary sums preserve small tails after cancellation.
class QuadraticCostAccumulator {
    using Word = std::uint32_t;
    using Wide = std::uint64_t;
    static constexpr int word_bits = std::numeric_limits<Word>::digits;
    static constexpr int precision = std::numeric_limits<double>::digits;
    static_assert(std::numeric_limits<double>::radix == 2 && precision == 53,
                  "The cost accumulator requires binary64 precision");
    static constexpr int subnormal_exponent = std::numeric_limits<double>::min_exponent - precision;
    // frexp returns an exponent of subnormal_exponent + 1 for the smallest
    // subnormal. The integer significand then moves the radix point by precision.
    static constexpr int base_exponent = 3 * (subnormal_exponent + 1 - precision) - 1;
    // A trajectory has at most three index factors (two coordinates and time).
    // The additional bits cover the state, input and terminal contributions.
    static constexpr int limit_exponent = 3 * std::numeric_limits<double>::max_exponent +
                                          3 * std::numeric_limits<std::size_t>::digits + 2;
    static constexpr std::size_t word_count =
        (limit_exponent - base_exponent + word_bits - 1) / word_bits;
    using Words = std::array<Word, word_count>;
    struct Magnitude {
        const Words* words;
        int highest;
        bool negative;
    };

  public:
    struct Factor {
        std::array<Word, 2> digits{};
        int exponent{};
        bool negative{};
    };

    struct Scaled {
        double fraction{};
        int exponent{};
    };

    static Factor split(double value) {
        int exponent = 0;
        const double fraction = std::frexp(std::abs(value), &exponent);
        const Wide mantissa = static_cast<Wide>(std::scalbn(fraction, precision));
        return {{static_cast<Word>(mantissa), static_cast<Word>(mantissa >> word_bits)},
                exponent - precision, std::signbit(value)};
    }

    void add(const Factor& a, const Factor& b, double weight, bool half) {
        const Factor w = split(weight);
        const auto product = multiply(multiply(a.digits, b.digits), w.digits);
        const int offset =
            a.exponent + b.exponent + w.exponent - static_cast<int>(half) - base_exponent;
        Words& sum = (a.negative != b.negative) != w.negative ? negative_ : positive_;
        std::size_t i = static_cast<std::size_t>(offset / word_bits);
        const int shift = offset % word_bits;
        Wide carry = 0;
        for (Word digit : product) {
            const Wide total = (static_cast<Wide>(digit) << shift) + sum[i] + carry;
            sum[i++] = static_cast<Word>(total);
            carry = total >> word_bits;
        }
        while (carry != 0) {
            const Wide total = static_cast<Wide>(sum[i]) + carry;
            sum[i++] = static_cast<Word>(total);
            carry = total >> word_bits;
        }
    }

    // Merge two unfinished exact sums without rounding or changing existing
    // storage. Return false, preserving both operands, if either magnitude
    // would exceed the fixed accumulator range (including self-merge).
    bool merge(const QuadraticCostAccumulator& other) {
        Words p{}, n{};
        if (!sum_words(p, positive_, other.positive_) ||
            !sum_words(n, negative_, other.negative_)) return false;
        positive_ = p;
        negative_ = n;
        return true;
    }

    double finish() {
        const Magnitude magnitude = subtract_magnitudes();
        if (!magnitude.words) {
            return 0.0;
        }
        const int lowest = std::max(magnitude.highest - precision + 1,
                                    subnormal_exponent - base_exponent);
        const double rounded = std::scalbn(rounded_significand(magnitude, lowest),
                                          base_exponent + lowest);
        return magnitude.negative ? -rounded : rounded;
    }

    // Round the exact signed sum divided by six, without first rounding the
    // (possibly unrepresentable) dividend. Integer long division produces
    // an exact quotient and remainder. Bit zero is far below the lowest
    // possible binary64 guard bit, so a nonzero remainder may be folded into
    // that bit as sticky information without changing a retained/guard bit.
    double finish_divided_by_six() {
        static_assert(subnormal_exponent - base_exponent > 1,
                      "Remainder sticky bit must lie below every binary64 guard bit");
        const Magnitude magnitude = subtract_magnitudes();
        if (!magnitude.words) return 0.;
        Words quotient{};
        std::size_t count = static_cast<std::size_t>(magnitude.highest / word_bits) + 1;
        Wide remainder = 0;
        for (std::size_t i = count; i-- != 0;) {
            const Wide dividend = (remainder << word_bits) | (*magnitude.words)[i];
            quotient[i] = static_cast<Word>(dividend / 6U);
            remainder = dividend % 6U;
        }
        if (remainder != 0) quotient[0] |= Word{1};
        while (count != 0 && quotient[count - 1] == 0) --count;
        if (count == 0) return magnitude.negative ? -0. : 0.;
        const int highest = static_cast<int>((count - 1) * word_bits) +
                            std::ilogb(static_cast<double>(quotient[count - 1]));
        const Magnitude divided{&quotient, highest, magnitude.negative};
        const int lowest = std::max(highest - precision + 1, subnormal_exponent - base_exponent);
        const double rounded = std::scalbn(rounded_significand(divided, lowest),
                                          base_exponent + lowest);
        return magnitude.negative ? -rounded : rounded;
    }

    Scaled finish_scaled() {
        const Magnitude magnitude = subtract_magnitudes();
        if (!magnitude.words) {
            return {};
        }
        const int lowest = std::max(magnitude.highest - precision + 1, 0);
        int exponent = 0;
        const double fraction = std::frexp(rounded_significand(magnitude, lowest), &exponent);
        return {magnitude.negative ? -fraction : fraction, exponent + base_exponent + lowest};
    }

  private:
    static bool sum_words(Words& result, const Words& a, const Words& b) {
        Wide carry = 0;
        for (std::size_t i = 0; i < word_count; ++i) {
            const Wide total = static_cast<Wide>(a[i]) + b[i] + carry;
            result[i] = static_cast<Word>(total);
            carry = total >> word_bits;
        }
        return carry == 0;
    }

    Magnitude subtract_magnitudes() {
        // std::array comparisons are lexicographic in storage order, so compare
        // explicitly from the most significant digit before subtracting.
        std::size_t count = word_count;
        while (count != 0 && positive_[count - 1] == negative_[count - 1]) {
            --count;
        }
        if (count == 0) {
            return {nullptr, 0, false};
        }
        const bool negative = negative_[count - 1] > positive_[count - 1];
        Words& magnitude = negative ? negative_ : positive_;
        const Words& smaller = negative ? positive_ : negative_;
        Wide borrow = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const Wide minuend = magnitude[i];
            const Wide subtrahend = static_cast<Wide>(smaller[i]) + borrow;
            magnitude[i] = static_cast<Word>(minuend - subtrahend);
            borrow = minuend < subtrahend;
        }
        while (magnitude[count - 1] == 0) {
            --count;
        }
        const int highest = static_cast<int>((count - 1) * word_bits) +
                            std::ilogb(static_cast<double>(magnitude[count - 1]));
        return {&magnitude, highest, negative};
    }

    static double rounded_significand(const Magnitude& magnitude, int lowest) {
        const Words& words = *magnitude.words;
        const auto bit = [&](int position) {
            return (words[static_cast<std::size_t>(position / word_bits)] >>
                    (position % word_bits)) & 1U;
        };
        Wide retained = 0;
        for (int position = magnitude.highest; position >= lowest; --position) {
            retained = (retained << 1) | bit(position);
        }
        // Round once, to nearest with ties to even. Bits above count belong to
        // the common part of the positive and negative sums and are excluded.
        const int guard = lowest - 1;
        if (guard >= 0 && guard <= magnitude.highest && bit(guard) != 0 &&
            ((retained & 1U) != 0 || any_below(words, guard))) {
            ++retained;
        }
        return static_cast<double>(retained);
    }

    template <std::size_t Size>
    static std::array<Word, Size + 2> multiply(const std::array<Word, Size>& a,
                                               const std::array<Word, 2>& b) {
        std::array<Word, Size + 2> result{};
        for (std::size_t j = 0; j < b.size(); ++j) {
            Wide carry = 0;
            for (std::size_t i = 0; i < a.size(); ++i) {
                const Wide total = static_cast<Wide>(a[i]) * b[j] + result[i + j] + carry;
                result[i + j] = static_cast<Word>(total);
                carry = total >> word_bits;
            }
            result[a.size() + j] = static_cast<Word>(carry);
        }
        return result;
    }

    static bool any_below(const Words& magnitude, int position) {
        const std::size_t word = static_cast<std::size_t>(position / word_bits);
        for (std::size_t i = 0; i < word; ++i) {
            if (magnitude[i] != 0) {
                return true;
            }
        }
        const Word mask = (Word{1} << (position % word_bits)) - 1;
        return (magnitude[word] & mask) != 0;
    }

    Words positive_{};
    Words negative_{};
};

} // namespace control_library::detail
