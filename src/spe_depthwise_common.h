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

#include "spe_window_utils.h"

namespace mlir::speir::spekernel {
// Smallest kwi with `w + kwi*dw >= bound` (dw > 0), clamped into [0, kw].
inline int64_t DepthwiseTapLower(int64_t bound, int64_t w, int64_t dw, int64_t kw) {
    const int64_t num = bound - w;
    const int64_t k   = num >= 0 ? (num + dw - 1) / dw : -((-num) / dw);
    return k < 0 ? 0 : (k > kw ? kw : k);
}

// First output column strictly after `owi` where DepthwiseTapLower(bound, col*sw, dw, kw)
// can decrease below `k`, clamped to `ow`. When k == 0, it never decreases further.
inline int64_t DepthwiseNextTapChange(int64_t bound, int64_t k, int64_t owi, int64_t sw, int64_t dw, int64_t ow) {
    if (k <= 0) {
        return ow;
    }
    const int64_t max_w = bound - 1 - (k - 1) * dw;
    if (max_w < owi * sw) {
        return owi + 1 < ow ? owi + 1 : ow;
    }
    const int64_t next = max_w / sw + 1;
    return next < ow ? next : ow;
}

}  // namespace mlir::speir::spekernel

// Row-table DWConv exports only square, symmetric geometries.
#define SPE_DEPTHWISE_GEOMETRIES(VISIT, ...) \
    VISIT(__VA_ARGS__, 3, 1, 1)              \
    VISIT(__VA_ARGS__, 3, 2, 1)              \
    VISIT(__VA_ARGS__, 5, 1, 1)              \
    VISIT(__VA_ARGS__, 5, 2, 1)              \
    VISIT(__VA_ARGS__, 3, 1, 2)              \
    VISIT(__VA_ARGS__, 7, 1, 1)

#define SPE_DEPTHWISE_INSTANCES(VISIT, TYPE, EPILOGUE)  \
    SPE_DEPTHWISE_GEOMETRIES(VISIT, TYPE, EPILOGUE, 16) \
    SPE_DEPTHWISE_GEOMETRIES(VISIT, TYPE, EPILOGUE, 32) \
    SPE_DEPTHWISE_GEOMETRIES(VISIT, TYPE, EPILOGUE, 64) \
    SPE_DEPTHWISE_GEOMETRIES(VISIT, TYPE, EPILOGUE, 128)

#define SPE_DEPTHWISE_COMMON_INSTANCES(VISIT, TYPE, EPILOGUE) \
    VISIT(TYPE, EPILOGUE, 16)                                 \
    VISIT(TYPE, EPILOGUE, 32)                                 \
    VISIT(TYPE, EPILOGUE, 64)                                 \
    VISIT(TYPE, EPILOGUE, 128)

// Grouped depthwise (multiplier in {2, 4}) exports a single runtime-geometry
// ABI across FP32 (NB 16/32), FP16 (NB 16/32/64), and INT8 (NB 16/32/64).
#define SPE_GDW_FP32_INSTANCES(VISIT)                      \
    VISIT(float, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP, 16, 2) \
    VISIT(float, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP, 16, 4) \
    VISIT(float, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP, 32, 2) \
    VISIT(float, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP, 32, 4)

#define SPE_GDW_FP16_INSTANCES(VISIT)                           \
    VISIT(_spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP, 16, 2) \
    VISIT(_spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP, 16, 4) \
    VISIT(_spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP, 32, 2) \
    VISIT(_spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP, 32, 4) \
    VISIT(_spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP, 64, 2) \
    VISIT(_spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP, 64, 4)

#define SPE_GDW_INT8_INSTANCES(VISIT)                               \
    VISIT(int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT, 16, 2) \
    VISIT(int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT, 16, 4) \
    VISIT(int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT, 32, 2) \
    VISIT(int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT, 32, 4) \
    VISIT(int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT, 64, 2) \
    VISIT(int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT, 64, 4)
