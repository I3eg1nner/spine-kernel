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

// Full-width IME microkernels load every input tile used by an MB-wide
// output. When the final tile contributes only to discarded lanes, repeat
// the preceding tile instead. For KW=11, MB=8 this controls the third tile.
template <int64_t MB, int64_t KW> constexpr int64_t LastInputTileStep(int64_t remaining, int64_t stride) {
    constexpr int64_t last = (MB + KW - 2) / MB;
    return remaining > last * MB - (KW - 1) ? stride : 0;
}
}  // namespace mlir::speir::spekernel::detail
