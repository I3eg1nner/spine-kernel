// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_col2im_common.h"
#include "spe_kernel_cxx.h"
#include <algorithm>
#include <cassert>

namespace mlir::speir::spekernel::scalar {
template <typename T>
void spe_conv2d_transpose_finalize(const float *          acc,
                                   const float *          bias,
                                   T *                    output,
                                   std::array<int64_t, 2> output_size,
                                   std::array<int64_t, 2> acc_stride,
                                   std::array<int64_t, 2> output_stride,
                                   int64_t                channels,
                                   float                  clip_min,
                                   float                  clip_max) {
    for (int64_t h = 0; h < output_size[0]; ++h) {
        for (int64_t w = 0; w < output_size[1]; ++w) {
            for (int64_t c = 0; c < channels; ++c) {
                float v = acc[h * acc_stride[0] + w * acc_stride[1] + c];
                if (bias) {
                    v += bias[c];
                }
                output[h * output_stride[0] + w * output_stride[1] + c] =
                    static_cast<T>(std::min(std::max(v, clip_min), clip_max));
            }
        }
    }
}

SPE_CONVTRANSPOSE_INSTANTIATE_FINALIZE(float)
SPE_CONVTRANSPOSE_INSTANTIATE_FINALIZE(_spe_fp16_)
}  // namespace mlir::speir::spekernel::scalar
