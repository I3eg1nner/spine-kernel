// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_pool2d_avg_nc_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw, size_t epilogue_type>
void spe_pool2d_avg_nc(const T * const * input_rows,
                       void *            out,
                       int64_t           input_row_count,
                       int64_t           valid_w_begin,
                       int64_t           valid_w_end,
                       int64_t           iw_stride,
                       int64_t           cin,
                       int64_t           oh,
                       int64_t           ow,
                       int64_t           oh_stride,
                       int64_t           ow_stride,
                       int64_t           count_include_pad) {
    (void) nb;
    constexpr bool kRelu = AveragePoolRelu<epilogue_type>();
    auto *         out_t = static_cast<T *>(out);

    const bool interior =
        WindowFullyValid<T, kh, kw, sh, sw, dh, dw>(input_rows, input_row_count, valid_w_begin, valid_w_end, oh, ow);

    for (int64_t ohi = 0; ohi < oh; ++ohi) {
        const T * rows[kh];
        for (size_t khi = 0; khi < kh; ++khi) {
            const int64_t row_index = ohi * sh + khi * dh;
            rows[khi]               = row_index < input_row_count ? input_rows[row_index] : nullptr;
        }
        auto * row_output = out_t + ohi * oh_stride;
        if (interior) {
            if constexpr (std::is_same<T, float>::value) {
                if (__riscv_vsetvlmax_e32m1() >= 32) {
                    PoolAvgInterior<F32M1Ops, kRelu, kh, kw, sh, sw, dh, dw>(rows, row_output, ow, iw_stride, cin,
                                                                             oh_stride, ow_stride);
                } else {
                    PoolAvgInterior<F32M2Ops, kRelu, kh, kw, sh, sw, dh, dw>(rows, row_output, ow, iw_stride, cin,
                                                                             oh_stride, ow_stride);
                }
            } else {
                PoolAvgInterior<F16M1Ops, kRelu, kh, kw, sh, sw, dh, dw>(rows, row_output, ow, iw_stride, cin,
                                                                         oh_stride, ow_stride);
            }
        } else {
            if constexpr (std::is_same<T, float>::value) {
                if (__riscv_vsetvlmax_e32m1() >= 32) {
                    PoolAvgEdge<F32M1Ops, kRelu, kh, kw, sh, sw, dh, dw>(
                        rows, row_output, valid_w_begin, valid_w_end, ow, iw_stride, cin, ow_stride, count_include_pad);
                } else {
                    PoolAvgEdge<F32M2Ops, kRelu, kh, kw, sh, sw, dh, dw>(
                        rows, row_output, valid_w_begin, valid_w_end, ow, iw_stride, cin, ow_stride, count_include_pad);
                }
            } else {
                PoolAvgEdge<F16M1Ops, kRelu, kh, kw, sh, sw, dh, dw>(rows, row_output, valid_w_begin, valid_w_end, ow,
                                                                     iw_stride, cin, ow_stride, count_include_pad);
            }
        }
    }
}

// Same instantiation surface as the scalar reference (nb rides the op attr —
// the f16 7x7 pool carries nb=64).
#define INSTANTIATE_AVG_V2_EPILOGUE(T, NB, KH, KW, SH, SW, DH, DW, EPILOGUE)                                        \
    template void mlir::speir::spekernel::rvv::spe_pool2d_avg_nc<T, NB, KH, KW, SH, SW, DH, DW, EPILOGUE>(          \
        const T * const *, void *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, \
        int64_t)

// Plain ONNX AveragePool and legacy ReLU callers have distinct epilogues.
#define INSTANTIATE_AVG_V2(T, NB, KH, KW, SH, SW, DH, DW)                           \
    INSTANTIATE_AVG_V2_EPILOGUE(T, NB, KH, KW, SH, SW, DH, DW, EPILOGUE_TYPE_NONE); \
    INSTANTIATE_AVG_V2_EPILOGUE(T, NB, KH, KW, SH, SW, DH, DW, EPILOGUE_TYPE_MINMAXCLIP)

INSTANTIATE_AVG_V2(float, 32, 2, 2, 2, 2, 1, 1);
INSTANTIATE_AVG_V2(float, 32, 3, 3, 1, 1, 1, 1);
INSTANTIATE_AVG_V2(_spe_fp16_, 32, 3, 3, 1, 1, 1, 1);
INSTANTIATE_AVG_V2(float, 32, 7, 7, 2, 2, 1, 1);
INSTANTIATE_AVG_V2(_spe_fp16_, 64, 7, 7, 2, 2, 1, 1);
INSTANTIATE_AVG_V2(float, 32, 3, 3, 1, 1, 2, 2);
INSTANTIATE_AVG_V2(_spe_fp16_, 32, 3, 3, 1, 1, 2, 2);

#undef INSTANTIATE_AVG_V2
#undef INSTANTIATE_AVG_V2_EPILOGUE

}  // namespace mlir::speir::spekernel::rvv
