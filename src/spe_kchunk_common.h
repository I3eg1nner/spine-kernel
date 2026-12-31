// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "spe_kernel_cxx.h"

namespace mlir::speir::spekernel::detail {
// Convert only at the kernel boundary. Avoid overflowing k + kb - 1.
template <typename View> constexpr int64_t KChunkBlocks(int64_t k) {
    constexpr int64_t kb = View::logical_tile_c;
    return k > 0 ? 1 + (k - 1) / kb : 0;
}
}  // namespace mlir::speir::spekernel::detail
