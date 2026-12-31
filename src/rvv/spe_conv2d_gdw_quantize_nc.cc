// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_conv2d_gdw_quantize_nc_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

#define INSTANTIATE_GDW_RVV_INT8(T, EPILOGUE, NB, MULT)                                                              \
    template <>                                                                                                      \
    void spe_conv2d_gdw_nc<T, NB, MULT, EPILOGUE>(                                                                   \
        const int8_t * const * rows, void * weight, void * out, int64_t row_count, int64_t w_begin, int64_t w_end,   \
        int64_t iw_stride, int64_t cin, int64_t oh, int64_t ow, int64_t oh_stride, int64_t ow_stride, int64_t kh,    \
        int64_t kw, int64_t sh, int64_t sw, int64_t dh, int64_t dw, void * epilogue, void * pad) {                   \
        QuantizedGdwEntry<NB, MULT>(rows, weight, out, row_count, w_begin, w_end, iw_stride, cin, oh, ow, oh_stride, \
                                    ow_stride, kh, kw, sh, sw, dh, dw, epilogue, pad);                               \
    }

SPE_GDW_INT8_INSTANCES(INSTANTIATE_GDW_RVV_INT8)

#undef INSTANTIATE_GDW_RVV_INT8
}  // namespace mlir::speir::spekernel::rvv
