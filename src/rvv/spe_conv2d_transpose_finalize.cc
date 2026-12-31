// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "floating_tile.h"
#include "spe_col2im_common.h"
#include "spe_kernel_cxx.h"
#include <algorithm>
#include <cassert>
#include <cstring>

namespace mlir::speir::spekernel::rvv {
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
            for (int64_t c = 0; c < channels;) {
                const size_t vl = __riscv_vsetvl_e32m2(channels - c);
                auto         v  = __riscv_vle32_v_f32m2(acc + h * acc_stride[0] + w * acc_stride[1] + c, vl);
                if (bias) {
                    v = __riscv_vfadd_vv_f32m2(v, __riscv_vle32_v_f32m2(bias + c, vl), vl);
                }
                // Compare/merge preserves NaNs and matches the scalar clamp.
                v = __riscv_vfmerge_vfm_f32m2(v, clip_min, __riscv_vmflt_vf_f32m2_b16(v, clip_min, vl), vl);
                v = __riscv_vfmerge_vfm_f32m2(v, clip_max, __riscv_vmfgt_vf_f32m2_b16(v, clip_max, vl), vl);
                detail::StoreFloat(output + h * output_stride[0] + w * output_stride[1] + c, v, vl);
                c += vl;
            }
        }
    }
}

SPE_CONVTRANSPOSE_INSTANTIATE_FINALIZE(float)
SPE_CONVTRANSPOSE_INSTANTIATE_FINALIZE(_spe_fp16_)
}  // namespace mlir::speir::spekernel::rvv
