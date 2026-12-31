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

namespace mlir::speir::spekernel::pointwise_detail {

// For byte codes, every nonzero centered value already saturates at 256.
// Bound the ratio before folding the zero points so that real zero survives
// cancellation and even a finite scale pair whose quotient overflows FP32.
inline float RequantizeByteRatio(float in_scale, float out_scale) {
    return std::min(in_scale / out_scale, 256.f);
}

// Pointwise view geometry.
inline bool Empty(int64_t rows, int64_t cols) {
    if (rows < 0 || cols < 0) {
        throw std::invalid_argument("negative pointwise extent");
    }
    return rows == 0 || cols == 0;
}

inline int64_t BroadcastExtent(int64_t a, int64_t b) {
    if (a < 0 || b < 0) {
        throw std::invalid_argument("negative pointwise extent");
    }
    if (a == b) {
        return a;
    }
    if (a == 1) {
        return b;
    }
    if (b == 1) {
        return a;
    }
    throw std::invalid_argument("incompatible pointwise broadcast");
}

template <typename T> T * Row(void * base, int64_t offset, int64_t stride, int64_t row) {
    return reinterpret_cast<T *>(static_cast<uint8_t *>(base) + offset + row * stride);
}

template <typename T> const T * ConstRow(const void * base, int64_t offset, int64_t stride, int64_t row) {
    return reinterpret_cast<const T *>(static_cast<const uint8_t *>(base) + offset + row * stride);
}

}  // namespace mlir::speir::spekernel::pointwise_detail

namespace mlir::speir::spekernel {
inline constexpr int64_t kUnaryQuantizeArithmetic  = 0;
inline constexpr int64_t kUnaryQuantizeAutoLookup  = 1;
inline constexpr int64_t kUnaryQuantizeForceLookup = 2;

inline bool UnaryQuantizeUsesLookup(spekernel::spe_unary_op op,
                                    int64_t                 precision_mode,
                                    int64_t                 rows,
                                    int64_t                 columns,
                                    int64_t                 vector_bytes) {
    if (vector_bytes != 128) {
        return false;
    }
    if (precision_mode == kUnaryQuantizeForceLookup) {
        return true;
    }
    if (precision_mode != kUnaryQuantizeAutoLookup) {
        return false;
    }
    if (columns >= 512) {
        return true;
    }
    // Swish amortizes a single table over the whole rectangle. Ordinary
    // Swish processes one e8,m1 vector of elements per arithmetic iteration.
    constexpr int64_t min_vector_work = 8;
    const int64_t     vectors_per_row = 1 + (columns - 1) / vector_bytes;
    return op == spekernel::spe_unary_op::Swish && rows >= 1 + (min_vector_work - 1) / vectors_per_row;
}

}  // namespace mlir::speir::spekernel
