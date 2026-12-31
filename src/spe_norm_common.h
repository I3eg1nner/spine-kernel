// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "spe_kernel_cxx.h"

namespace mlir::speir::spekernel::norm_detail {

// Compile-time normalization policies and row views.
enum class NormKind { kLayer, kRms, kSimplified, kSkipSimplified };

struct NormView {
    void *  data;
    int64_t offset;
    int64_t row_stride;
    int64_t channel_stride;

    int8_t * Row(int64_t row) const { return static_cast<int8_t *>(data) + offset + row * row_stride; }
};

struct NormArgs {
    NormView     input;
    NormView     output;
    const void * gamma;
    int64_t      n;
    int64_t      c;
    float        epsilon;
    const void * beta     = nullptr;
    const void * skip     = nullptr;
    const void * pre_bias = nullptr;
    void *       residual = nullptr;
    float *      mean     = nullptr;
    float *      inverse  = nullptr;
};

struct NormStatistics {
    float mean;
    // Reciprocal standard deviation.
    float normalizer;
};

template <NormKind kind, typename T> struct NormPolicy;

template <typename T> struct NormPolicy<NormKind::kRms, T> {
    static constexpr bool center_value     = false;
    static constexpr bool round_normalized = true;
    static constexpr bool skip_input       = false;

    static float Mean(float, int64_t) { return 0.f; }

    static NormStatistics Statistics(float mean, float square, int64_t c, float epsilon) {
        return { mean, 1.f / std::sqrt(square / float(c) + epsilon) };
    }
};

template <typename T> struct NormPolicy<NormKind::kSimplified, T> : NormPolicy<NormKind::kRms, T> {
    static constexpr bool round_normalized = false;
};

template <typename T> struct NormPolicy<NormKind::kSkipSimplified, T> : NormPolicy<NormKind::kSimplified, T> {
    static constexpr bool skip_input = true;
};

template <typename T> struct NormPolicy<NormKind::kLayer, T> : NormPolicy<NormKind::kSimplified, T> {
    static constexpr bool center_value = true;

    static float Mean(float sum, int64_t c) { return sum * (1.f / float(c)); }

    static NormStatistics Statistics(float mean, float square, int64_t c, float epsilon) {
        const float square_mean = square * (1.f / float(c));
        if (c == 1) {
            // Retain upstream's scalar FP32 subtraction, including epsilon=0.
            volatile float mean_square = mean * mean;
            const float    variance    = square_mean - mean_square;
            return { mean, 1.f / std::sqrt(variance + epsilon) };
        }
        return { mean, float(1.0 / std::sqrt(double(square_mean) - double(mean) * mean + epsilon)) };
    }
};

// Address traversal is independent of the exact tensor narrowing sequence.
template <NormKind kind, typename InT>
inline float NormalizeValue(float value, const NormStatistics & statistics, float gamma, float beta, bool has_beta) {
    using Policy = NormPolicy<kind, InT>;
    if constexpr (Policy::center_value) {
        value -= statistics.mean;
    }
    value *= statistics.normalizer;
    if constexpr (Policy::round_normalized) {
        value = float(InT(value));
    }
    value *= gamma;
    if (has_beta) {
        value += beta;
    }
    return value;
}

}  // namespace mlir::speir::spekernel::norm_detail
