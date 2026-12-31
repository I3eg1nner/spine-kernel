// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_conv2d_dw_nc_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

// The trailing `void*`s are the spe_mmt4d-style epilogue (AddBias.bias (f32,
// already offset to this ci block, may be null) + MinMaxClip.f_* clip bounds;
// nullptr -> no bias / unbounded clip) and the per-input-channel window pad
// fill value (nullptr -> literal zero).
template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw, size_t epilogue_type>
void spe_conv2d_dw_nc(const T * const * input_rows,
                      void *            weight,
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
                      void *            epilogue,
                      void *            pad) {
    if (nb > DepthwiseLmul2Capacity(__riscv_vlenb() * 8, sizeof(T) * 8)) {
        throw std::invalid_argument("depthwise NB exceeds the device LMUL=2 capacity");
    }
    if (cin <= 0 || cin > static_cast<int64_t>(nb)) {
        throw std::invalid_argument("depthwise live channels must be within the packed NB");
    }
    if (oh <= 0 || ow <= 0) {
        return;
    }
    static_assert(epilogue_type == DepthwiseEpilogue(false));
    const auto *  epi   = static_cast<const mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const float * bias  = (epi != nullptr) ? epi->parameters.AddBias.bias : nullptr;
    const float   min_v = (epi != nullptr) ? epi->parameters.MinMaxClip.f_min_value : numeric_limits_min<T>();
    const float   max_v = (epi != nullptr) ? epi->parameters.MinMaxClip.f_max_value : numeric_limits_max<T>();
    const T *     pad_t = static_cast<const T *>(pad);
    if constexpr (std::is_same<T, float>::value) {
        if (__riscv_vsetvlmax_e32m1() >= static_cast<size_t>(cin)) {
            Dispatch<F32M1Ops, 8, nb, kh, kw, sh, sw, dh, dw>(
                input_rows, static_cast<const float *>(weight), bias, static_cast<float *>(out), min_v, max_v,
                input_row_count, valid_w_begin, valid_w_end, iw_stride, cin, oh, ow, oh_stride, ow_stride, pad_t);
        } else {
            Dispatch<F32M2Ops, 4, nb, kh, kw, sh, sw, dh, dw>(
                input_rows, static_cast<const float *>(weight), bias, static_cast<float *>(out), min_v, max_v,
                input_row_count, valid_w_begin, valid_w_end, iw_stride, cin, oh, ow, oh_stride, ow_stride, pad_t);
        }
    } else {
        if (__riscv_vsetvlmax_e16mf2() >= static_cast<size_t>(cin)) {
            Dispatch<F16Mf2M1Ops, 8, nb, kh, kw, sh, sw, dh, dw>(
                input_rows, static_cast<const _spe_fp16_ *>(weight), bias, static_cast<_spe_fp16_ *>(out), min_v, max_v,
                input_row_count, valid_w_begin, valid_w_end, iw_stride, cin, oh, ow, oh_stride, ow_stride, pad_t);
        } else if (__riscv_vsetvlmax_e16m1() >= static_cast<size_t>(cin)) {
            Dispatch<F16M1M2Ops, 4, nb, kh, kw, sh, sw, dh, dw>(
                input_rows, static_cast<const _spe_fp16_ *>(weight), bias, static_cast<_spe_fp16_ *>(out), min_v, max_v,
                input_row_count, valid_w_begin, valid_w_end, iw_stride, cin, oh, ow, oh_stride, ow_stride, pad_t);
        } else {
            Dispatch<F16M2M4Ops, 2, nb, kh, kw, sh, sw, dh, dw>(
                input_rows, static_cast<const _spe_fp16_ *>(weight), bias, static_cast<_spe_fp16_ *>(out), min_v, max_v,
                input_row_count, valid_w_begin, valid_w_end, iw_stride, cin, oh, ow, oh_stride, ow_stride, pad_t);
        }
    }
}

#define INSTANTIATE_DW(T, EPILOGUE, NB, K, S, D)                                                                   \
    template void mlir::speir::spekernel::rvv::spe_conv2d_dw_nc<T, NB, K, K, S, S, D, D, EPILOGUE>(                \
        const T * const *, void *, void *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, \
        int64_t, void *, void *);

SPE_DEPTHWISE_INSTANCES(INSTANTIATE_DW, float, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP)
SPE_DEPTHWISE_INSTANCES(INSTANTIATE_DW, _spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP)

#undef INSTANTIATE_DW

template <typename T, size_t nb, size_t epilogue_type>
void spe_conv2d_dw_nc_common(const T * const * input_rows,
                             void *            weight,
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
                             int64_t           kh,
                             int64_t           kw,
                             int64_t           sh,
                             int64_t           sw,
                             int64_t           dh,
                             int64_t           dw,
                             void *            epilogue,
                             void *            pad) {
    if (nb > DepthwiseLmul2Capacity(__riscv_vlenb() * 8, sizeof(T) * 8)) {
        throw std::invalid_argument("depthwise NB exceeds the device LMUL=2 capacity");
    }
    if (cin <= 0 || cin > static_cast<int64_t>(nb)) {
        throw std::invalid_argument("depthwise live channels must be within the packed NB");
    }
    if (kh <= 0 || kw <= 0 || sh <= 0 || sw <= 0 || dh <= 0 || dw <= 0) {
        throw std::invalid_argument("depthwise geometry parameters must be positive");
    }
    if (oh <= 0 || ow <= 0) {
        return;
    }
    static_assert(epilogue_type == DepthwiseEpilogue(false));
    const auto *  epi   = static_cast<const mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const float * bias  = (epi != nullptr) ? epi->parameters.AddBias.bias : nullptr;
    const float   min_v = (epi != nullptr) ? epi->parameters.MinMaxClip.f_min_value : numeric_limits_min<T>();
    const float   max_v = (epi != nullptr) ? epi->parameters.MinMaxClip.f_max_value : numeric_limits_max<T>();
    const T *     pad_t = static_cast<const T *>(pad);
    if constexpr (std::is_same<T, float>::value) {
        if (__riscv_vsetvlmax_e32m1() >= static_cast<size_t>(cin)) {
            DispatchCommon<F32M1Ops, 8, nb>(input_rows, static_cast<const float *>(weight), bias,
                                            static_cast<float *>(out), min_v, max_v, input_row_count, valid_w_begin,
                                            valid_w_end, iw_stride, cin, oh, ow, oh_stride, ow_stride, kh, kw, sh, sw,
                                            dh, dw, pad_t);
        } else {
            DispatchCommon<F32M2Ops, 4, nb>(input_rows, static_cast<const float *>(weight), bias,
                                            static_cast<float *>(out), min_v, max_v, input_row_count, valid_w_begin,
                                            valid_w_end, iw_stride, cin, oh, ow, oh_stride, ow_stride, kh, kw, sh, sw,
                                            dh, dw, pad_t);
        }
    } else {
        if (__riscv_vsetvlmax_e16mf2() >= static_cast<size_t>(cin)) {
            DispatchCommon<F16Mf2M1Ops, 8, nb>(input_rows, static_cast<const _spe_fp16_ *>(weight), bias,
                                               static_cast<_spe_fp16_ *>(out), min_v, max_v, input_row_count,
                                               valid_w_begin, valid_w_end, iw_stride, cin, oh, ow, oh_stride, ow_stride,
                                               kh, kw, sh, sw, dh, dw, pad_t);
        } else if (__riscv_vsetvlmax_e16m1() >= static_cast<size_t>(cin)) {
            DispatchCommon<F16M1M2Ops, 4, nb>(input_rows, static_cast<const _spe_fp16_ *>(weight), bias,
                                              static_cast<_spe_fp16_ *>(out), min_v, max_v, input_row_count,
                                              valid_w_begin, valid_w_end, iw_stride, cin, oh, ow, oh_stride, ow_stride,
                                              kh, kw, sh, sw, dh, dw, pad_t);
        } else {
            DispatchCommon<F16M2M4Ops, 2, nb>(input_rows, static_cast<const _spe_fp16_ *>(weight), bias,
                                              static_cast<_spe_fp16_ *>(out), min_v, max_v, input_row_count,
                                              valid_w_begin, valid_w_end, iw_stride, cin, oh, ow, oh_stride, ow_stride,
                                              kh, kw, sh, sw, dh, dw, pad_t);
        }
    }
}

#define INSTANTIATE_DW_COMMON(T, EPILOGUE, NB)                                                                     \
    template void mlir::speir::spekernel::rvv::spe_conv2d_dw_nc_common<T, NB, EPILOGUE>(                           \
        const T * const *, void *, void *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, \
        int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, void *, void *);

SPE_DEPTHWISE_COMMON_INSTANCES(INSTANTIATE_DW_COMMON, float, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP)
SPE_DEPTHWISE_COMMON_INSTANCES(INSTANTIATE_DW_COMMON, _spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP)

#undef INSTANTIATE_DW_COMMON

}  // namespace mlir::speir::spekernel::rvv
