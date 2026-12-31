// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_cxx.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <vector>

namespace mlir::speir::spekernel {
namespace test {
namespace {

template <typename T> uint32_t UnaryBits(T value) {
    if constexpr (sizeof(T) == 2) {
        uint16_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
    } else {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
    }
}

template <typename T> uint64_t UnaryOrderedBits(T value) {
    const uint64_t sign = uint64_t{ 1 } << (sizeof(T) * 8 - 1);
    const uint64_t bits = UnaryBits(value);
    return (bits & sign) ? sign - (bits & (sign - 1)) : sign + bits;
}

template <typename T> uint64_t UnarySteps(T a, T b) {
    const auto ka = UnaryOrderedBits(a), kb = UnaryOrderedBits(b);
    return ka > kb ? ka - kb : kb - ka;
}

// Explicit neighbor selection avoids a long-double -> float -> half double
// rounding at half midpoints. The native cast only supplies a nearby candidate.
_spe_fp16_ NearestUnaryHalf(long double value) {
    _spe_fp16_     best     = static_cast<_spe_fp16_>(value);
    const uint16_t initial  = static_cast<uint16_t>(UnaryBits(best));
    long double    distance = std::fabs(value - static_cast<long double>(best));
    for (int delta : { -1, 1 }) {
        const uint16_t bits = static_cast<uint16_t>(initial + delta);
        _spe_fp16_     candidate;
        std::memcpy(&candidate, &bits, sizeof(bits));
        if (!std::isfinite(static_cast<float>(candidate))) {
            continue;
        }
        const auto next_distance = std::fabs(value - static_cast<long double>(candidate));
        if (next_distance < distance || (next_distance == distance && (bits & 1) == 0)) {
            best     = candidate;
            distance = next_distance;
        }
    }
    return best;
}

template <typename T> T IndependentUnaryReference(T input, bool swish, float alpha, bool staged_alpha) {
    const long double x = static_cast<long double>(input);
    long double       z = x;
    if (swish) {
        if (staged_alpha) {
            const volatile float product = static_cast<float>(input) * alpha;
            z                            = static_cast<long double>(product);
        } else {
            z = x * static_cast<long double>(alpha);
        }
    }
    const long double e       = std::exp(-std::fabs(z));
    const long double sigmoid = z >= 0 ? 1.0L / (1.0L + e) : e / (1.0L + e);
    long double       value   = swish ? x * sigmoid : sigmoid;
    if constexpr (sizeof(T) == 2) {
        if (swish) {
            value = std::max(-65504.0L, std::min(65504.0L, value));
        }
        return NearestUnaryHalf(value);
    } else {
        return static_cast<T>(value);
    }
}

template <typename T, spe_unary_op op>
void CheckUnaryPrecision(const std::vector<T> & values,
                         bool                   inplace      = false,
                         float                  alpha        = 1.0f,
                         bool                   staged_alpha = false) {
    unsigned long frm;
    asm volatile("csrr %0, frm" : "=r"(frm));
    ASSERT_EQ(frm, 0UL) << "This numerical contract is qualified under observed RNE";
    auto             function = &rvv::spe_unary_2d<T, T, op>;
    constexpr size_t guard = 16, input_offset = guard + 3, output_offset = guard + 5;
    const T          sentinel = static_cast<T>(-13.25f);
    std::vector<T>   input(values.size() + input_offset + guard, sentinel);
    std::vector<T>   output(values.size() + output_offset + guard, sentinel);
    std::copy(values.begin(), values.end(), input.begin() + input_offset);
    spe_unary_config config{};
    config.op                       = op;
    config.parameters.Swish.alpha   = alpha;
    config.precision_mode           = 1;
    auto &       destination        = inplace ? input : output;
    const size_t destination_offset = inplace ? input_offset : output_offset;
    function(input.data(), input_offset * sizeof(T), values.size() * sizeof(T), destination.data(),
             destination_offset * sizeof(T), values.size() * sizeof(T), 1, values.size(), &config);
    for (size_t i = 0; i < input.size(); ++i) {
        if (i < input_offset || i >= input_offset + values.size()) {
            EXPECT_EQ(UnaryBits(input[i]), UnaryBits(sentinel));
        } else if (!inplace) {
            EXPECT_EQ(UnaryBits(input[i]), UnaryBits(values[i - input_offset]));
        }
    }
    for (size_t i = 0; i < output.size(); ++i) {
        if (inplace || i < output_offset || i >= output_offset + values.size()) {
            EXPECT_EQ(UnaryBits(output[i]), UnaryBits(sentinel));
        }
    }
    constexpr bool swish       = op != spe_unary_op::Sigmoid;
    const uint64_t limit       = sizeof(T) == 2 ? 1 : (swish ? 5 : 4);
    uint64_t       worst       = 0;
    size_t         worst_index = 0;
    for (size_t i = 0; i < values.size(); ++i) {
        const T actual = destination[destination_offset + i];
        ASSERT_TRUE(std::isfinite(static_cast<float>(actual)));
        const T    reference = IndependentUnaryReference(values[i], swish, alpha, staged_alpha);
        const auto steps     = UnarySteps(actual, reference);
        if (steps > worst) {
            worst       = steps;
            worst_index = i;
        }
    }
    EXPECT_LE(worst, limit) << "size=" << values.size() << " inplace=" << inplace
                            << " input=" << (values.empty() ? 0.0f : static_cast<float>(values[worst_index]))
                            << " staged_alpha=" << staged_alpha;
}

std::vector<float> OrdinaryUnaryInputs() {
    std::vector<float> values;
    for (int i = -1024; i <= 1024; ++i) {
        values.push_back(i * (18.0f / 1024.0f));
    }
    for (int k = -24; k <= 24; ++k) {
        const float boundary = static_cast<float>(k * std::log(2.0L));
        values.push_back(std::nextafter(boundary, -std::numeric_limits<float>::infinity()));
        values.push_back(boundary);
        values.push_back(std::nextafter(boundary, std::numeric_limits<float>::infinity()));
    }
    values.insert(values.end(), { -2.47265625f, -1.73828125f, -4.09375f, -2.716796875f, -3.697265625f, -2.419921875f,
                                  -2.37890625f, -3.529296875f, -.13330078125f, -.51611328125f, -.356201171875f,
                                  -1.8046875f, .9921875f, 2.478515625f, -1.5205078125f });
    return values;
}

template <typename T> void CheckUnaryTails() {
    const auto source = OrdinaryUnaryInputs();
    for (int64_t size : { 0, 1, 7, 8, 31, 32, 127, 128, 129, 255, 256, 257, 513 }) {
        std::vector<T> values;
        for (int64_t i = 0; i < size; ++i) {
            values.push_back(static_cast<T>(source[(i * 37 + 713) % source.size()]));
        }
        for (bool inplace : { false, true }) {
            CheckUnaryPrecision<T, spe_unary_op::Sigmoid>(values, inplace);
            CheckUnaryPrecision<T, spe_unary_op::Swish>(values, inplace);
        }
    }
}

template <typename T, spe_unary_op op> void CheckCurrentUnaryExceptionalPolicy() {
    auto             function = &rvv::spe_unary_2d<T, T, op>;
    const T          inf      = static_cast<T>(std::numeric_limits<float>::infinity());
    std::vector<T>   input{ static_cast<T>(std::numeric_limits<float>::quiet_NaN()), inf, static_cast<T>(-inf),
                          static_cast<T>(-90) };
    std::vector<T>   output(input.size());
    spe_unary_config config{};
    config.op                     = op;
    config.parameters.Swish.alpha = 1.0f;
    function(input.data(), 0, input.size() * sizeof(T), output.data(), 0, output.size() * sizeof(T), 1, input.size(),
             &config);
    // These assertions document existing policy, not IEEE/math conformance.
    if constexpr (op == spe_unary_op::Sigmoid) {
        EXPECT_EQ(static_cast<float>(output[0]), 0.0f);  // Existing NaN suppression.
        EXPECT_EQ(static_cast<float>(output[1]), 1.0f);
        EXPECT_EQ(static_cast<float>(output[2]), 0.0f);
    } else if constexpr (sizeof(T) == 2) {
        EXPECT_EQ(static_cast<float>(output[0]), -65504.0f);
        EXPECT_EQ(static_cast<float>(output[1]), 65504.0f);
        EXPECT_EQ(static_cast<float>(output[2]), -65504.0f);
    } else {
        EXPECT_TRUE(std::isnan(output[0]));
        EXPECT_TRUE(std::isinf(output[1]) && output[1] > 0);
        EXPECT_TRUE(std::isnan(output[2]));
    }
    EXPECT_EQ(static_cast<float>(output[3]), 0.0f);  // Existing tiny-tail flush.
    if constexpr (op == spe_unary_op::Swish) {
        EXPECT_TRUE(std::signbit(static_cast<float>(output[3])));
    }
}

}  // namespace

TEST(RvvUnaryPrecisionTest, FiniteHalfUsesIndependentNearestHalfReference) {
    EXPECT_EQ(UnaryBits(NearestUnaryHalf(0.5007324213511315014187277847048547L)), 0x3801U);
    std::vector<_spe_fp16_> values;
    for (uint32_t bits = 0; bits < 65536; ++bits) {
        const uint16_t encoded = static_cast<uint16_t>(bits);
        if ((encoded & 0x7c00) == 0x7c00) {
            continue;
        }
        _spe_fp16_ value;
        std::memcpy(&value, &encoded, sizeof(value));
        values.push_back(value);
    }
    ASSERT_EQ(values.size(), 63488U);
    CheckUnaryPrecision<_spe_fp16_, spe_unary_op::Sigmoid>(values);
    CheckUnaryPrecision<_spe_fp16_, spe_unary_op::Swish>(values);
}

TEST(RvvUnaryPrecisionTest, OrdinaryFloatRangeReductionAndReciprocal) {
    const auto values = OrdinaryUnaryInputs();
    CheckUnaryPrecision<float, spe_unary_op::Sigmoid>(values);
    CheckUnaryPrecision<float, spe_unary_op::Swish>(values);
}

TEST(RvvUnaryPrecisionTest, ContiguousOffsetsInPlaceAndVectorTails) {
    CheckUnaryTails<_spe_fp16_>();
    CheckUnaryTails<float>();
}

TEST(RvvUnaryPrecisionTest, QuickGeluKeepsF32ProductStaging) {
    std::vector<float> values;
    for (int i = -512; i <= 512; ++i) {
        values.push_back(i * (10.5f / 512));
    }
    values.push_back(-10.356689453125f);
    CheckUnaryPrecision<float, spe_unary_op::GeluErf>(values, false, 1.702f, true);
    std::vector<_spe_fp16_> half;
    half.reserve(values.size());
    for (const float value : values) {
        half.push_back(static_cast<_spe_fp16_>(value));
    }
    CheckUnaryPrecision<_spe_fp16_, spe_unary_op::GeluErf>(half, false, 1.702f, true);
    // A staged-product pass is not the general-alpha mathematical accuracy goal.
    const float x            = -10.356689453125f;
    const auto  mathematical = IndependentUnaryReference(x, true, 1.702f, false);
    const auto  staged       = IndependentUnaryReference(x, true, 1.702f, true);
    EXPECT_GT(UnarySteps(mathematical, staged), 5U);
}

TEST(RvvUnaryPrecisionTest, CurrentExceptionalAndTinyTailPolicyIsUnchanged) {
    CheckCurrentUnaryExceptionalPolicy<_spe_fp16_, spe_unary_op::Sigmoid>();
    CheckCurrentUnaryExceptionalPolicy<_spe_fp16_, spe_unary_op::Swish>();
    CheckCurrentUnaryExceptionalPolicy<float, spe_unary_op::Sigmoid>();
    CheckCurrentUnaryExceptionalPolicy<float, spe_unary_op::Swish>();
}

}  // namespace test
}  // namespace mlir::speir::spekernel
