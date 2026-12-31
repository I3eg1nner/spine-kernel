// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

namespace mlir::speir::spekernel::rvv {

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

}  // namespace mlir::speir::spekernel::rvv
