// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_direct_conv2d_quantize_channel_x8x8_inner_kernel.h"

#include <algorithm>

namespace mlir::speir::spekernel::ime2 {

namespace {

template <typename OutType>
void run_conv3x3_stride1(MEMREF_ARGDEF_STRIDEN_CXX(int8_t, feature, 4),
                         MEMREF_ARGDEF_STRIDEN_CXX(int8_t, weight, 4),
                         MEMREF_ARGDEF_STRIDEN_CXX(OutType, out, 3),
                         int64_t b,
                         int64_t h,
                         int64_t m,
                         int64_t n,
                         int64_t k,
                         int64_t m_start,
                         int64_t n_start,
                         void *  epilogue) {
    (void) m_start;
    constexpr int64_t mr = 16, nr = 32, kr = 16;

    const int64_t kc  = (k + kr - 1) / kr;
    const size_t  nci = n_start / nr;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<float> *>(epilogue);

    const int32_t min_value  = epilogue_params->parameters.MinMaxClip.min_value;
    const int32_t max_value  = epilogue_params->parameters.MinMaxClip.max_value;
    const int32_t zero_point = epilogue_params->parameters.ReQuantAndDeQuant.zero_point;
    const float   min_f      = epilogue_params->parameters.MinMaxClip.f_min_value;
    const float   max_f      = epilogue_params->parameters.MinMaxClip.f_max_value;

    float *   bias = reinterpret_cast<float *>(epilogue_params->parameters.AddBias.bias);
    int32_t * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);
    float * scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);

    if (bias) {
        bias = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(bias) +
                                         nci * epilogue_params->parameters.AddBias.bias_stride_0);
    }

    auto * feature_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;
    auto * weight_ptr  = reinterpret_cast<int8_t *>(weight) + weight_offset;
    auto * out_ptr     = reinterpret_cast<int8_t *>(out) + out_offset;

    const int64_t feature_stride_2 = feature_stride[2];
    const int64_t feature_stride_1 = feature_stride[1];
    const int64_t feature_stride_0 = feature_stride[0];

    const int64_t weight_stride_0 = weight_stride[0];

    const int64_t out_stride_2 = out_stride[2];
    const int64_t out_stride_1 = out_stride[1];
    const int64_t out_stride_0 = out_stride[0];

    for (int64_t batch_index = 0; batch_index < b; ++batch_index) {
        for (int64_t h_index = 0; h_index < h; ++h_index) {
            for (int64_t m_index = 0; m_index < m; m_index += mr) {
                const size_t   m_remain = static_cast<size_t>(std::min<int64_t>(m - m_index, mr));
                const int8_t * a_ptr    = feature_ptr + batch_index * feature_stride_0 + h_index * feature_stride_1 +
                                       (m_index / mr) * feature_stride_2;
                for (int64_t n_index = 0; n_index < n; n_index += nr) {
                    const size_t   n_remain = static_cast<size_t>(std::min<int64_t>(n - n_index, nr));
                    const int8_t * w_ptr    = weight_ptr + (n_index / nr) * weight_stride_0;
                    auto *         c_ptr    = reinterpret_cast<OutType *>(out_ptr + batch_index * out_stride_0 +
                                                                          h_index * out_stride_1 + m_index * out_stride_2) +
                                   n_index;

                    float *   bias_ptr     = bias;
                    int32_t * cols_sum_ptr = reinterpret_cast<int32_t *>(
                        reinterpret_cast<int8_t *>(cols_sum) +
                        (n_index / nr) * epilogue_params->parameters.MMT4D.cols_sum_stride_0);
                    float * scale_ptr = reinterpret_cast<float *>(
                        reinterpret_cast<int8_t *>(scale) +
                        (n_index / nr) * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);
                    if (bias_ptr) {
                        bias_ptr = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(bias_ptr) +
                                                             (n_index / nr) *
                                                                 epilogue_params->parameters.AddBias.bias_stride_0);
                    }

                    _spe_sliding_gemm_impl_16x32c16s3_conv3x3_stride1<OutType>(
                        m_remain, n_remain, kc, a_ptr, w_ptr, bias_ptr, cols_sum_ptr, scale_ptr, c_ptr,
                        feature_stride_1, feature_stride_2, out_stride_2, min_value, max_value, zero_point, min_f,
                        max_f);
                }
            }
        }
    }
}

template <typename OutType>
void run_conv3x3_stride2(MEMREF_ARGDEF_STRIDEN_CXX(int8_t, feature, 4),
                         MEMREF_ARGDEF_STRIDEN_CXX(int8_t, weight, 4),
                         MEMREF_ARGDEF_STRIDEN_CXX(OutType, out, 3),
                         int64_t b,
                         int64_t h,
                         int64_t m,
                         int64_t n,
                         int64_t k,
                         int64_t m_start,
                         int64_t n_start,
                         void *  epilogue) {
    (void) m_start;
    constexpr int64_t mr = 16 / 2, nr = 32, kr = 16;

    const int64_t kc  = (k + kr - 1) / kr;
    const size_t  nci = n_start / nr;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<float> *>(epilogue);

    const int32_t min_value  = epilogue_params->parameters.MinMaxClip.min_value;
    const int32_t max_value  = epilogue_params->parameters.MinMaxClip.max_value;
    const int32_t zero_point = epilogue_params->parameters.ReQuantAndDeQuant.zero_point;
    const float   min_f      = epilogue_params->parameters.MinMaxClip.f_min_value;
    const float   max_f      = epilogue_params->parameters.MinMaxClip.f_max_value;

    float *   bias = reinterpret_cast<float *>(epilogue_params->parameters.AddBias.bias);
    int32_t * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);
    float * scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);

    if (bias) {
        bias = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(bias) +
                                         nci * epilogue_params->parameters.AddBias.bias_stride_0);
    }

    auto * feature_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;
    auto * weight_ptr  = reinterpret_cast<int8_t *>(weight) + weight_offset;
    auto * out_ptr     = reinterpret_cast<int8_t *>(out) + out_offset;

    const int64_t feature_stride_2 = feature_stride[2];
    const int64_t feature_stride_1 = feature_stride[1];
    const int64_t feature_stride_0 = feature_stride[0];

    const int64_t weight_stride_0 = weight_stride[0];

    const int64_t out_stride_2 = out_stride[2];
    const int64_t out_stride_1 = out_stride[1];
    const int64_t out_stride_0 = out_stride[0];

    for (int64_t batch_index = 0; batch_index < b; ++batch_index) {
        for (int64_t h_index = 0; h_index < h; ++h_index) {
            for (int64_t m_index = 0; m_index < m; m_index += mr) {
                const size_t   m_remain = static_cast<size_t>(std::min<int64_t>(m - m_index, mr));
                const int8_t * a_ptr = feature_ptr + batch_index * feature_stride_0 + 2 * h_index * feature_stride_1 +
                                       (m_index / mr) * feature_stride_2;
                for (int64_t n_index = 0; n_index < n; n_index += nr) {
                    const size_t   n_remain = static_cast<size_t>(std::min<int64_t>(n - n_index, nr));
                    const int8_t * w_ptr    = weight_ptr + (n_index / nr) * weight_stride_0;
                    auto *         c_ptr    = reinterpret_cast<OutType *>(out_ptr + batch_index * out_stride_0 +
                                                                          h_index * out_stride_1 + m_index * out_stride_2) +
                                   n_index;

                    float *   bias_ptr     = bias;
                    int32_t * cols_sum_ptr = reinterpret_cast<int32_t *>(
                        reinterpret_cast<int8_t *>(cols_sum) +
                        (n_index / nr) * epilogue_params->parameters.MMT4D.cols_sum_stride_0);
                    float * scale_ptr = reinterpret_cast<float *>(
                        reinterpret_cast<int8_t *>(scale) +
                        (n_index / nr) * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);
                    if (bias_ptr) {
                        bias_ptr = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(bias_ptr) +
                                                             (n_index / nr) *
                                                                 epilogue_params->parameters.AddBias.bias_stride_0);
                    }

                    _spe_sliding_gemm_impl_16x32c16s3_conv3x3_stride2<OutType>(
                        m_remain, n_remain, kc, a_ptr, w_ptr, bias_ptr, cols_sum_ptr, scale_ptr, c_ptr,
                        feature_stride_1, feature_stride_2, out_stride_2, min_value, max_value, zero_point, min_f,
                        max_f);
                }
            }
        }
    }
}

template <typename OutType>
void run_conv3x3_slide_h2(MEMREF_ARGDEF_STRIDEN_CXX(int8_t, feature, 4),
                          MEMREF_ARGDEF_STRIDEN_CXX(int8_t, weight, 4),
                          MEMREF_ARGDEF_STRIDEN_CXX(OutType, out, 3),
                          int64_t b,
                          int64_t h,
                          int64_t m,
                          int64_t n,
                          int64_t k,
                          int64_t m_start,
                          int64_t n_start,
                          void *  epilogue) {
    (void) m_start;
    constexpr int64_t mr = 8, nr = 32, kr = 16;

    const int64_t kc  = (k + kr - 1) / kr;
    const size_t  nci = n_start / nr;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<float> *>(epilogue);

    const int32_t min_value  = epilogue_params->parameters.MinMaxClip.min_value;
    const int32_t max_value  = epilogue_params->parameters.MinMaxClip.max_value;
    int32_t       zero_point = epilogue_params->parameters.ReQuantAndDeQuant.zero_point;
    zero_point               = (zero_point << 16) | ((max_value & 0xFF) << 8) | (min_value & 0xFF);
    const float min_f        = epilogue_params->parameters.MinMaxClip.f_min_value;
    const float max_f        = epilogue_params->parameters.MinMaxClip.f_max_value;

    float *   bias = reinterpret_cast<float *>(epilogue_params->parameters.AddBias.bias);
    int32_t * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);
    float * scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);
    if (bias) {
        bias = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(bias) +
                                         nci * epilogue_params->parameters.AddBias.bias_stride_0);
    }

    auto * feature_ptr = reinterpret_cast<int8_t *>(feature) + feature_offset;
    auto * weight_ptr  = reinterpret_cast<int8_t *>(weight) + weight_offset;
    auto * out_ptr     = reinterpret_cast<int8_t *>(out) + out_offset;

    const int64_t a_tile_stride  = feature_stride[2];
    const int64_t a_row_stride   = feature_stride[1];
    const int64_t a_batch_stride = feature_stride[0];

    const int64_t w_tile_stride = weight_stride[0];

    const int64_t c_channel_stride = out_stride[2];
    const int64_t c_row_stride     = out_stride[1];
    const int64_t c_batch_stride   = out_stride[0];

    for (int64_t batch_index = 0; batch_index < b; ++batch_index) {
        for (int64_t h_index = 0; h_index < h; h_index += 2) {
            const size_t h_remain = (h - h_index) > 1 ? 2 : 1;
            for (int64_t m_index = 0; m_index < m; m_index += mr) {
                const size_t   m_remain = static_cast<size_t>(std::min<int64_t>(m - m_index, mr));
                const int8_t * a_ptr    = feature_ptr + batch_index * a_batch_stride + h_index * a_row_stride +
                                       (m_index / mr) * a_tile_stride;
                for (int64_t n_index = 0; n_index < n; n_index += nr) {
                    const size_t   n_remain = static_cast<size_t>(std::min<int64_t>(n - n_index, nr));
                    const int8_t * w_ptr    = weight_ptr + (n_index / nr) * w_tile_stride;
                    auto *         c_ptr    = reinterpret_cast<OutType *>(out_ptr + batch_index * c_batch_stride +
                                                                          h_index * c_row_stride + m_index * c_channel_stride) +
                                   n_index;

                    float *   bias_ptr     = bias;
                    int32_t * cols_sum_ptr = reinterpret_cast<int32_t *>(
                        reinterpret_cast<int8_t *>(cols_sum) +
                        (n_index / nr) * epilogue_params->parameters.MMT4D.cols_sum_stride_0);
                    float * scale_ptr = reinterpret_cast<float *>(
                        reinterpret_cast<int8_t *>(scale) +
                        (n_index / nr) * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);
                    if (bias_ptr) {
                        bias_ptr = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(bias_ptr) +
                                                             (n_index / nr) *
                                                                 epilogue_params->parameters.AddBias.bias_stride_0);
                    }
                    if (h_remain == 2) {
                        _spe_sliding_gemm_impl_h2m8n32k16_conv3x3_s1<OutType>(
                            m_remain, n_remain, kc, a_ptr, w_ptr, bias_ptr, cols_sum_ptr, scale_ptr, c_ptr,
                            a_row_stride, a_tile_stride, c_row_stride, c_channel_stride, zero_point, min_f, max_f);
                    } else {
                        _spe_sliding_gemm_impl_h1m8n32k16_conv3x3_s1<OutType>(
                            m_remain, n_remain, kc, a_ptr, w_ptr, bias_ptr, cols_sum_ptr, scale_ptr, c_ptr,
                            a_row_stride, a_tile_stride, c_row_stride, c_channel_stride, zero_point, min_f, max_f);
                    }
                }
            }
        }
    }
}

template <typename OutType>
void run_conv7x7_stride2(MEMREF_ARGDEF_STRIDEN_CXX(int8_t, feature, 4),
                         MEMREF_ARGDEF_STRIDEN_CXX(int8_t, weight, 4),
                         MEMREF_ARGDEF_STRIDEN_CXX(OutType, out, 3),
                         int64_t b,
                         int64_t h,
                         int64_t m,
                         int64_t n,
                         int64_t k,
                         int64_t m_start,
                         int64_t n_start,
                         void *  epilogue) {
    (void) m_start;
    constexpr int64_t mr = 16 / 2, nr = 32, kr = 16;

    SPE_ASSERT(k <= kr);
    const int64_t kc  = (k + kr - 1) / kr;
    const size_t  nci = n_start / nr;

    auto * epilogue_params = static_cast<spe_epilogue_params_t<float> *>(epilogue);

    const int32_t min_value  = epilogue_params->parameters.MinMaxClip.min_value;
    const int32_t max_value  = epilogue_params->parameters.MinMaxClip.max_value;
    const int32_t zero_point = epilogue_params->parameters.ReQuantAndDeQuant.zero_point;
    const float   min_f      = epilogue_params->parameters.MinMaxClip.f_min_value;
    const float   max_f      = epilogue_params->parameters.MinMaxClip.f_max_value;

    float *   bias = reinterpret_cast<float *>(epilogue_params->parameters.AddBias.bias);
    int32_t * cols_sum =
        reinterpret_cast<int32_t *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                                    nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0);
    float * scale =
        reinterpret_cast<float *>(reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                                  nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);

    if (bias) {
        bias = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(bias) +
                                         nci * epilogue_params->parameters.AddBias.bias_stride_0);
    }

    auto * feature_ptr = static_cast<int8_t *>(feature) + feature_offset;
    auto * weight_ptr  = static_cast<int8_t *>(weight) + weight_offset;
    auto * out_ptr     = reinterpret_cast<int8_t *>(out) + out_offset;

    const int64_t a_tile_stride  = feature_stride[2];
    const int64_t a_row_stride   = feature_stride[1];
    const int64_t a_batch_stride = feature_stride[0];

    const int64_t w_tile_stride = weight_stride[0];

    const int64_t c_channel_stride = out_stride[2];
    const int64_t c_row_stride     = out_stride[1];
    const int64_t c_batch_stride   = out_stride[0];

    for (int64_t batch_index = 0; batch_index < b; ++batch_index) {
        for (int64_t h_index = 0; h_index < h; ++h_index) {
            for (int64_t m_index = 0; m_index < m; m_index += mr) {
                const size_t   m_remain = static_cast<size_t>(std::min<int64_t>(m - m_index, mr));
                const int8_t * a_ptr    = feature_ptr + batch_index * a_batch_stride + 2 * h_index * a_row_stride +
                                       (m_index / mr) * a_tile_stride;
                for (int64_t n_index = 0; n_index < n; n_index += nr) {
                    const size_t   n_remain = static_cast<size_t>(std::min<int64_t>(n - n_index, nr));
                    const int8_t * w_ptr    = weight_ptr + (n_index / nr) * w_tile_stride;
                    auto *         c_ptr    = reinterpret_cast<OutType *>(out_ptr + batch_index * c_batch_stride +
                                                                          h_index * c_row_stride + m_index * c_channel_stride) +
                                   n_index;

                    float *   bias_ptr     = bias;
                    int32_t * cols_sum_ptr = reinterpret_cast<int32_t *>(
                        reinterpret_cast<int8_t *>(cols_sum) +
                        (n_index / nr) * epilogue_params->parameters.MMT4D.cols_sum_stride_0);
                    float * scale_ptr = reinterpret_cast<float *>(
                        reinterpret_cast<int8_t *>(scale) +
                        (n_index / nr) * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0);

                    if (bias_ptr) {
                        bias_ptr = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(bias_ptr) +
                                                             (n_index / nr) *
                                                                 epilogue_params->parameters.AddBias.bias_stride_0);
                    }
                    _spe_sliding_gemm_impl_16x32c16_conv7x7_stride2<OutType>(
                        m_remain, n_remain, kc, a_ptr, w_ptr, bias_ptr, cols_sum_ptr, scale_ptr, c_ptr, a_row_stride,
                        a_tile_stride, c_channel_stride, min_value, max_value, zero_point, min_f, max_f);
                }
            }
        }
    }
}

}  // namespace

#define DEFINE_IME2_DIRECT_CONV_SPEC(OUT_T, BLOCK, SLIDE_H, KH, KW, SH, SW, EPI, RUNNER)                       \
    template <>                                                                                                \
    void spe_direct_conv2d_quantize_channel<int8_t, int8_t, OUT_T, BLOCK, SLIDE_H, KH, KW, SH, SW, 1, 1, EPI>( \
        MEMREF_ARGDEF_STRIDEN_CXX(int8_t, feature, 4), MEMREF_ARGDEF_STRIDEN_CXX(int8_t, weight, 4),           \
        MEMREF_ARGDEF_STRIDEN_CXX(OUT_T, out, 3), int64_t b, int64_t h, int64_t m, int64_t n, int64_t k,       \
        int64_t m_start, int64_t n_start, void * epilogue) {                                                   \
        RUNNER(feature, feature_offset, feature_stride, weight, weight_offset, weight_stride, out, out_offset, \
               out_stride, b, h, m, n, k, m_start, n_start, epilogue);                                         \
    }

DEFINE_IME2_DIRECT_CONV_SPEC(int8_t,
                             spe_kernel_block_m16n32k16,
                             1,
                             3,
                             3,
                             1,
                             1,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             run_conv3x3_stride1<int8_t>)
DEFINE_IME2_DIRECT_CONV_SPEC(float,
                             spe_kernel_block_m16n32k16,
                             1,
                             3,
                             3,
                             1,
                             1,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                             run_conv3x3_stride1<float>)
DEFINE_IME2_DIRECT_CONV_SPEC(_spe_fp16_,
                             spe_kernel_block_m16n32k16,
                             1,
                             3,
                             3,
                             1,
                             1,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                             run_conv3x3_stride1<_spe_fp16_>)

DEFINE_IME2_DIRECT_CONV_SPEC(int8_t,
                             spe_kernel_block_m16n32k16,
                             1,
                             3,
                             3,
                             2,
                             2,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             run_conv3x3_stride2<int8_t>)
DEFINE_IME2_DIRECT_CONV_SPEC(float,
                             spe_kernel_block_m16n32k16,
                             1,
                             3,
                             3,
                             2,
                             2,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                             run_conv3x3_stride2<float>)
DEFINE_IME2_DIRECT_CONV_SPEC(_spe_fp16_,
                             spe_kernel_block_m16n32k16,
                             1,
                             3,
                             3,
                             2,
                             2,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                             run_conv3x3_stride2<_spe_fp16_>)

DEFINE_IME2_DIRECT_CONV_SPEC(int8_t,
                             spe_kernel_block_m8n32k16,
                             2,
                             3,
                             3,
                             1,
                             1,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             run_conv3x3_slide_h2<int8_t>)
DEFINE_IME2_DIRECT_CONV_SPEC(float,
                             spe_kernel_block_m8n32k16,
                             2,
                             3,
                             3,
                             1,
                             1,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                             run_conv3x3_slide_h2<float>)
DEFINE_IME2_DIRECT_CONV_SPEC(_spe_fp16_,
                             spe_kernel_block_m8n32k16,
                             2,
                             3,
                             3,
                             1,
                             1,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                             run_conv3x3_slide_h2<_spe_fp16_>)

DEFINE_IME2_DIRECT_CONV_SPEC(int8_t,
                             spe_kernel_block_m16n32k16,
                             1,
                             7,
                             7,
                             2,
                             2,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             run_conv7x7_stride2<int8_t>)
DEFINE_IME2_DIRECT_CONV_SPEC(float,
                             spe_kernel_block_m16n32k16,
                             1,
                             7,
                             7,
                             2,
                             2,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                             run_conv7x7_stride2<float>)
DEFINE_IME2_DIRECT_CONV_SPEC(_spe_fp16_,
                             spe_kernel_block_m16n32k16,
                             1,
                             7,
                             7,
                             2,
                             2,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                             run_conv7x7_stride2<_spe_fp16_>)

#undef DEFINE_IME2_DIRECT_CONV_SPEC

}  // namespace mlir::speir::spekernel::ime2
