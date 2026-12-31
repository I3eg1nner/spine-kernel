// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_conv2d_dw_quantize_nc_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

#define INSTANTIATE_QUANTIZED_DW(T, EPILOGUE, NB, K, S, D)                                                             \
    template <>                                                                                                        \
    void spe_conv2d_dw_nc<T, NB, K, K, S, S, D, D, EPILOGUE>(                                                          \
        const int8_t * const * rows, void * weight, void * out, int64_t row_count, int64_t w_begin, int64_t w_end,     \
        int64_t iw_stride, int64_t cin, int64_t oh, int64_t ow, int64_t oh_stride, int64_t ow_stride, void * epilogue, \
        void * pad) {                                                                                                  \
        QuantizedDepthwise<NB, K, K, S, S, D, D>(rows, weight, out, row_count, w_begin, w_end, iw_stride, cin, oh, ow, \
                                                 oh_stride, ow_stride, epilogue, pad);                                 \
    }
SPE_DEPTHWISE_INSTANCES(INSTANTIATE_QUANTIZED_DW, int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)
#undef INSTANTIATE_QUANTIZED_DW

#define INSTANTIATE_QUANTIZED_DW_COMMON(T, EPILOGUE, NB)                                                              \
    template <>                                                                                                       \
    void spe_conv2d_dw_nc_common<T, NB, EPILOGUE>(                                                                    \
        const int8_t * const * rows, void * weight, void * out, int64_t row_count, int64_t w_begin, int64_t w_end,    \
        int64_t iw_stride, int64_t cin, int64_t oh, int64_t ow, int64_t oh_stride, int64_t ow_stride, int64_t kh,     \
        int64_t kw, int64_t sh, int64_t sw, int64_t dh, int64_t dw, void * epilogue, void * pad) {                    \
        QuantizedDepthwiseCommon<NB>(rows, weight, out, row_count, w_begin, w_end, iw_stride, cin, oh, ow, oh_stride, \
                                     ow_stride, kh, kw, sh, sw, dh, dw, epilogue, pad);                               \
    }
SPE_DEPTHWISE_COMMON_INSTANCES(INSTANTIATE_QUANTIZED_DW_COMMON, int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)
#undef INSTANTIATE_QUANTIZED_DW_COMMON
}  // namespace mlir::speir::spekernel::rvv
