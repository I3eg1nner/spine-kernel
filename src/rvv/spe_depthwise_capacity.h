// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

namespace mlir::speir::spekernel::rvv {
constexpr int64_t DepthwiseLmul2Capacity(int64_t vlen_bits, int element_bits) {
    const int64_t lanes = 2 * vlen_bits / element_bits;
    return lanes < 128 ? lanes : 128;
}

constexpr int64_t GdwChannelCapacity(int64_t vlen_bits, int element_bits) {
    const int64_t limit = element_bits == 32 ? 32 : 64;
    const int64_t lanes = vlen_bits / 16;
    return lanes < limit ? lanes : limit;
}
}  // namespace mlir::speir::spekernel::rvv
