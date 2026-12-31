// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_pool2d_max_nc_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw, size_t epilogue_type>
void spe_pool2d_max_nc(const T * const * input_rows,
                       void *            out,
                       int64_t           input_row_count,
                       int64_t           valid_w_begin,
                       int64_t           valid_w_end,
                       int64_t           iw_stride,
                       int64_t           cin,
                       int64_t           oh,
                       int64_t           ow,
                       int64_t           oh_stride,
                       int64_t           ow_stride) {
    (void) nb;
    (void) epilogue_type;  // max pooling carries no epilogue
    auto * out_t = static_cast<T *>(out);

    for (int64_t ohi = 0; ohi < oh; ++ohi) {
        const T * rows[kh];
        for (size_t khi = 0; khi < kh; ++khi) {
            const int64_t row_index = ohi * sh + khi * dh;
            rows[khi]               = row_index < input_row_count ? input_rows[row_index] : nullptr;
        }
        auto * row_output = out_t + ohi * oh_stride;
        if constexpr (std::is_same<T, int8_t>::value) {
            PoolMaxRow<I8M1Ops, kh, kw, sh, sw, dh, dw>(rows, row_output, valid_w_begin, valid_w_end, ow, iw_stride,
                                                        cin, oh_stride, ow_stride);
        } else if constexpr (std::is_same<T, float>::value) {
            if (__riscv_vsetvlmax_e32m1() >= 32) {
                PoolMaxRow<F32M1Ops, kh, kw, sh, sw, dh, dw>(rows, row_output, valid_w_begin, valid_w_end, ow,
                                                             iw_stride, cin, oh_stride, ow_stride);
            } else {
                PoolMaxRow<F32M2Ops, kh, kw, sh, sw, dh, dw>(rows, row_output, valid_w_begin, valid_w_end, ow,
                                                             iw_stride, cin, oh_stride, ow_stride);
            }
        } else {
            if (__riscv_vsetvlmax_e16m1() >= 32) {
                PoolMaxRow<F16M1Ops, kh, kw, sh, sw, dh, dw>(rows, row_output, valid_w_begin, valid_w_end, ow,
                                                             iw_stride, cin, oh_stride, ow_stride);
            } else {
                PoolMaxRow<F16M2Ops, kh, kw, sh, sw, dh, dw>(rows, row_output, valid_w_begin, valid_w_end, ow,
                                                             iw_stride, cin, oh_stride, ow_stride);
            }
        }
    }
}

// Float/half retain their existing geometry surface; i8 matches all scalar
// exports for NB32 and NB128, including the dilated 3x3/d2 shape.
#define INSTANTIATE_MAX_V2(T, NB, KH, KW, SH, SW, DH, DW)                                                            \
    template void mlir::speir::spekernel::rvv::spe_pool2d_max_nc<T, NB, KH, KW, SH, SW, DH, DW, EPILOGUE_TYPE_NONE>( \
        const T * const *, void *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t)

INSTANTIATE_MAX_V2(float, 32, 3, 3, 1, 1, 1, 1);
INSTANTIATE_MAX_V2(_spe_fp16_, 32, 3, 3, 1, 1, 1, 1);
INSTANTIATE_MAX_V2(float, 32, 3, 3, 2, 2, 1, 1);
INSTANTIATE_MAX_V2(_spe_fp16_, 32, 3, 3, 2, 2, 1, 1);
INSTANTIATE_MAX_V2(float, 32, 5, 5, 1, 1, 1, 1);
INSTANTIATE_MAX_V2(_spe_fp16_, 32, 5, 5, 1, 1, 1, 1);
INSTANTIATE_MAX_V2(float, 32, 3, 3, 1, 1, 2, 2);
INSTANTIATE_MAX_V2(_spe_fp16_, 32, 3, 3, 1, 1, 2, 2);

INSTANTIATE_MAX_V2(int8_t, 32, 2, 2, 2, 2, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 32, 3, 3, 1, 1, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 32, 3, 3, 2, 2, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 32, 5, 5, 1, 1, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 32, 5, 5, 2, 2, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 32, 7, 7, 2, 2, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 32, 3, 3, 1, 1, 2, 2);
INSTANTIATE_MAX_V2(int8_t, 128, 2, 2, 2, 2, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 128, 3, 3, 1, 1, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 128, 3, 3, 2, 2, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 128, 5, 5, 1, 1, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 128, 5, 5, 2, 2, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 128, 7, 7, 2, 2, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 128, 3, 3, 1, 1, 2, 2);

#undef INSTANTIATE_MAX_V2

}  // namespace mlir::speir::spekernel::rvv
