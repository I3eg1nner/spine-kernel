// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once
#include "spe_kernel_decl.h"

#include <functional>

namespace mlir::speir::spekernel {

// reduce
using spe_reduce_function_def = std::function<void(void *  in,
                                                   int64_t in_offset,
                                                   int64_t in_stride_0,
                                                   void *  out,
                                                   int64_t out_offset,
                                                   int64_t out_stride_0,
                                                   int64_t in_size)>;

#define GET_OP_DECL_REDUCE                                                                                \
    spe_reduce_function_def get_spe_reduce_function(const uint64_t march, const std::type_info & in_type, \
                                                    const std::type_info & out_type, const spe_reduce_op op);

// reduce_max_nc
using spe_reduce_max_nc_function_def = std::function<void(void *                         in,
                                                          int64_t                        in_offset,
                                                          const std::array<int64_t, 2> & in_stride,
                                                          void *                         out,
                                                          int64_t                        out_offset,
                                                          const std::array<int64_t, 2> & out_stride,
                                                          int64_t                        c,
                                                          int64_t                        n,
                                                          int64_t                        n_start,
                                                          void *                         epilogue)>;

#define GET_OP_DECL_REDUCE_MAX_NC                                                              \
    spe_reduce_max_nc_function_def get_spe_reduce_max_nc_function(                             \
        const uint64_t march, const std::type_info & in_type, const std::type_info & out_type, \
        const size_t epilogue_type);

// reduce_max_cn
using spe_reduce_max_cn_function_def = std::function<void(void *                         in,
                                                          int64_t                        in_offset,
                                                          const std::array<int64_t, 2> & in_stride,
                                                          void *                         out,
                                                          int64_t                        out_offset,
                                                          const std::array<int64_t, 2> & out_stride,
                                                          int64_t                        c,
                                                          int64_t                        n,
                                                          int64_t                        n_start,
                                                          void *                         epilogue)>;

#define GET_OP_DECL_REDUCE_MAX_CN                                                              \
    spe_reduce_max_cn_function_def get_spe_reduce_max_cn_function(                             \
        const uint64_t march, const std::type_info & in_type, const std::type_info & out_type, \
        const size_t epilogue_type);

// reduce_avg_cn
using spe_reduce_avg_cn_function_def = spe_reduce_max_cn_function_def;

#define GET_OP_DECL_REDUCE_AVG_CN                                                              \
    spe_reduce_avg_cn_function_def get_spe_reduce_avg_cn_function(                             \
        const uint64_t march, const std::type_info & in_type, const std::type_info & out_type, \
        const size_t epilogue_type);

// reduce_sum_cn
using spe_reduce_sum_cn_function_def = spe_reduce_max_cn_function_def;

#define GET_OP_DECL_REDUCE_SUM_CN                                                              \
    spe_reduce_sum_cn_function_def get_spe_reduce_sum_cn_function(                             \
        const uint64_t march, const std::type_info & in_type, const std::type_info & out_type, \
        const size_t epilogue_type);

// reduce_avg_nc
using spe_reduce_avg_nc_function_def = std::function<void(void *                         in,
                                                          int64_t                        in_offset,
                                                          const std::array<int64_t, 2> & in_stride,
                                                          void *                         out,
                                                          int64_t                        out_offset,
                                                          const std::array<int64_t, 2> & out_stride,
                                                          int64_t                        c,
                                                          int64_t                        n,
                                                          int64_t                        n_start,
                                                          void *                         epilogue)>;

#define GET_OP_DECL_REDUCE_AVG_NC                                                              \
    spe_reduce_avg_nc_function_def get_spe_reduce_avg_nc_function(                             \
        const uint64_t march, const std::type_info & in_type, const std::type_info & out_type, \
        const size_t epilogue_type);

// reduce_sum_nc
using spe_reduce_sum_nc_function_def = spe_reduce_avg_nc_function_def;

#define GET_OP_DECL_REDUCE_SUM_NC                                                              \
    spe_reduce_sum_nc_function_def get_spe_reduce_sum_nc_function(                             \
        const uint64_t march, const std::type_info & in_type, const std::type_info & out_type, \
        const size_t epilogue_type);

// reduce_L2_nc
using spe_reduce_L2_nc_function_def = spe_reduce_avg_nc_function_def;

#define GET_OP_DECL_REDUCE_L2_NC                                                                                      \
    spe_reduce_L2_nc_function_def get_spe_reduce_L2_nc_function(const uint64_t march, const std::type_info & in_type, \
                                                                const std::type_info & out_type,                      \
                                                                const size_t           epilogue_type);

// reduce_L2_cn
using spe_reduce_L2_cn_function_def = std::function<void(void *  input,
                                                         int64_t input_offset,
                                                         int64_t input_stride,
                                                         void *  output,
                                                         int64_t output_offset,
                                                         int64_t output_stride,
                                                         int64_t n,
                                                         int64_t c,
                                                         void *  buffer)>;

#define GET_OP_DECL_REDUCE_L2_CN \
    spe_reduce_L2_cn_function_def get_spe_reduce_L2_cn_function(const uint64_t march, const std::type_info & datatype);

// reduce_avg_nc_quantize_single
using spe_reduce_avg_nc_quantize_single_function_def = spe_reduce_avg_nc_function_def;

#define GET_OP_DECL_REDUCE_AVG_NC_QUANTIZE_SINGLE                                                  \
    spe_reduce_avg_nc_quantize_single_function_def get_spe_reduce_avg_nc_quantize_single_function( \
        const uint64_t march, const std::type_info & in_type, const std::type_info & out_type,     \
        const size_t epilogue_type);

// reduce_sum_nc_quantize_single
using spe_reduce_sum_nc_quantize_single_function_def = spe_reduce_sum_nc_function_def;

#define GET_OP_DECL_REDUCE_SUM_NC_QUANTIZE_SINGLE                                                  \
    spe_reduce_sum_nc_quantize_single_function_def get_spe_reduce_sum_nc_quantize_single_function( \
        const uint64_t march, const std::type_info & in_type, const std::type_info & out_type,     \
        const size_t epilogue_type);

// reduce_avg_cn_quantize_single
using spe_reduce_avg_cn_quantize_single_function_def = spe_reduce_max_cn_function_def;

#define GET_OP_DECL_REDUCE_AVG_CN_QUANTIZE_SINGLE                                                  \
    spe_reduce_avg_cn_quantize_single_function_def get_spe_reduce_avg_cn_quantize_single_function( \
        const uint64_t march, const std::type_info & in_type, const std::type_info & out_type,     \
        const size_t epilogue_type);

// reduce_sum_cn_quantize_single
using spe_reduce_sum_cn_quantize_single_function_def = spe_reduce_max_cn_function_def;

#define GET_OP_DECL_REDUCE_SUM_CN_QUANTIZE_SINGLE                                                  \
    spe_reduce_sum_cn_quantize_single_function_def get_spe_reduce_sum_cn_quantize_single_function( \
        const uint64_t march, const std::type_info & in_type, const std::type_info & out_type,     \
        const size_t epilogue_type);

// reduce_avg_nc_quantize_channel
using spe_reduce_avg_nc_quantize_channel_function_def = spe_reduce_avg_nc_function_def;

#define GET_OP_DECL_REDUCE_AVG_NC_QUANTIZE_CHANNEL                                                   \
    spe_reduce_avg_nc_quantize_channel_function_def get_spe_reduce_avg_nc_quantize_channel_function( \
        const uint64_t march, const std::type_info & in_type, const std::type_info & out_type,       \
        const size_t epilogue_type);

// maxpool_nc
using spe_maxpool_nc_function_def = std::function<void(const void **   in,
                                                       int64_t         in_offset,
                                                       int64_t         in_stride_0,
                                                       const int64_t * in_mask,
                                                       int64_t         mask_max,
                                                       void *          pad_val,
                                                       void *          out,
                                                       int64_t         out_offset,
                                                       int64_t         out_stride_0,
                                                       int64_t         output_pixels,
                                                       int64_t         channels,
                                                       int64_t         kernel_elements,
                                                       int64_t         input_increment,
                                                       int64_t         output_increment,
                                                       int64_t         channel_start,
                                                       void *          epilogue)>;

#define GET_OP_DECL_MAXPOOL_NC                                                                                    \
    spe_maxpool_nc_function_def get_spe_maxpool_nc_function(const uint64_t march, const std::type_info & in_type, \
                                                            const std::type_info & out_type, const size_t kb,     \
                                                            const size_t epilogue_type);

// avgpool_nc
using spe_avgpool_nc_function_def = std::function<void(const void **   in,
                                                       int64_t         in_offset,
                                                       int64_t         in_stride_0,
                                                       const int64_t * in_mask,
                                                       int64_t         mask_max,
                                                       void *          pad_val,
                                                       void *          out,
                                                       int64_t         out_offset,
                                                       int64_t         out_stride_0,
                                                       int64_t         output_pixels,
                                                       int64_t         channels,
                                                       int64_t         kernel_elements,
                                                       int64_t         input_increment,
                                                       int64_t         output_increment,
                                                       int64_t         channel_start,
                                                       void *          epilogue)>;

#define GET_OP_DECL_AVGPOOL_NC                                                                                    \
    spe_avgpool_nc_function_def get_spe_avgpool_nc_function(const uint64_t march, const std::type_info & in_type, \
                                                            const std::type_info & out_type, const size_t kb,     \
                                                            const size_t epilogue_type);

// avgpool_nc_quantize_single
using spe_avgpool_nc_quantize_single_function_def = std::function<void(const void **   in,
                                                                       int64_t         in_offset,
                                                                       int64_t         in_stride_0,
                                                                       const int64_t * in_mask,
                                                                       int64_t         mask_max,
                                                                       void *          pad_val,
                                                                       void *          out,
                                                                       int64_t         out_offset,
                                                                       int64_t         out_stride_0,
                                                                       int64_t         output_pixels,
                                                                       int64_t         channels,
                                                                       int64_t         kernel_elements,
                                                                       int64_t         input_increment,
                                                                       int64_t         output_increment,
                                                                       int64_t         channel_start,
                                                                       void *          epilogue)>;

#define GET_OP_DECL_AVGPOOL_NC_QUANTIZE_SINGLE                                                                  \
    spe_avgpool_nc_quantize_single_function_def get_spe_avgpool_nc_quantize_single_function(                    \
        const uint64_t march, const std::type_info & in_type, const std::type_info & out_type, const size_t kb, \
        const size_t epilogue_type);

// memcpy
using spe_memcpy_function_def = std::function<void(void * dst, const void * src, int64_t size)>;

#define GET_OP_DECL_MEMCPY spe_memcpy_function_def get_spe_memcpy_function(const uint64_t march);

// fill_n
using spe_fill_n_function_def = std::function<void *(void * dst, const int64_t size, void *)>;

#define GET_OP_DECL_FILL_N \
    spe_fill_n_function_def get_spe_fill_n_function(const uint64_t march, const size_t element_bytes);

// memcpy2d
using spe_memcpy2d_function_def = std::function<void(void *  in,
                                                     int64_t in_offset,
                                                     int64_t in_stride_0,
                                                     void *  out,
                                                     int64_t out_offset,
                                                     int64_t out_stride_0,
                                                     int64_t n,
                                                     int64_t c)>;

#define GET_OP_DECL_MEMCPY2D \
    spe_memcpy2d_function_def get_spe_memcpy2d_function(const uint64_t march, const size_t element_bytes);

// pad
using spe_pad_function_def = std::function<void(void *          in,
                                                int64_t         in_offset,
                                                int64_t         in_stride_0,
                                                int64_t         in_stride_1,
                                                void *          out,
                                                int64_t         out_offset,
                                                int64_t         out_stride_0,
                                                int64_t         out_stride_1,
                                                const int64_t * in_shape,
                                                const int64_t * out_shape,
                                                const void *    pad)>;

#define GET_OP_DECL_PAD                                                                         \
    spe_pad_function_def get_spe_pad_function(const uint64_t march, const size_t element_bytes, \
                                              const mlir::speir::spekernel::SpinePadMode mode);

// permute
using spe_permute_function_def = std::function<void(void *                           in,
                                                    int64_t                          in_offset,
                                                    const std::array<int64_t, 2UL> & in_stride,
                                                    void *                           out,
                                                    int64_t                          out_offset,
                                                    const std::array<int64_t, 2UL> & out_stride,
                                                    const std::array<int64_t, 2UL> & in_size,
                                                    void *                           cache_buffer)>;

#define GET_OP_DECL_PERMUTE \
    spe_permute_function_def get_spe_permute_function(const uint64_t march, const size_t element_bytes);

// permute_3d
using spe_permute_3d_function_def = std::function<void(void *                           in,
                                                       int64_t                          in_offset,
                                                       const std::array<int64_t, 3UL> & in_stride,
                                                       void *                           out,
                                                       int64_t                          out_offset,
                                                       const std::array<int64_t, 3UL> & out_stride,
                                                       const std::array<int64_t, 3UL> & in_size,
                                                       const std::array<int64_t, 3UL> & out_size,
                                                       const std::array<int, 3UL> &     permute_order)>;

#define GET_OP_DECL_PERMUTE_3D \
    spe_permute_3d_function_def get_spe_permute_3d_function(const uint64_t march, const size_t element_bytes);

// resize_nearest_nc
using spe_resize_nearest_nc_function_def = std::function<void(void *          input,
                                                              int64_t         input_offset,
                                                              int64_t         input_stride_0,
                                                              void *          output,
                                                              int64_t         output_offset,
                                                              int64_t         output_stride_0,
                                                              void *          resize_mask,
                                                              int64_t         channels,
                                                              const int64_t * input_shape,
                                                              const int64_t * output_shape,
                                                              int64_t         output_start,
                                                              int64_t         output_count)>;

#define GET_OP_DECL_RESIZE_NEAREST_NC                                                                               \
    spe_resize_nearest_nc_function_def get_spe_resize_nearest_nc_function(                                          \
        const uint64_t march, const std::type_info & datatype, const spe_resize_op_coordinate_mode coordinate_mode, \
        const size_t rank);

// resize_linear_nc
using spe_resize_linear_nc_function_def = std::function<void(void *          input,
                                                             int64_t         input_offset,
                                                             int64_t         input_stride_0,
                                                             void *          output,
                                                             int64_t         output_offset,
                                                             int64_t         output_stride_0,
                                                             void *          resize_mask,
                                                             int64_t         channels,
                                                             const int64_t * input_shape,
                                                             const int64_t * output_shape,
                                                             int64_t         output_start,
                                                             int64_t         output_count)>;

#define GET_OP_DECL_RESIZE_LINEAR_NC                                                                                \
    spe_resize_linear_nc_function_def get_spe_resize_linear_nc_function(                                            \
        const uint64_t march, const std::type_info & datatype, const spe_resize_op_coordinate_mode coordinate_mode, \
        const size_t rank);

// rotary_embedding_hd
using spe_rotary_embedding_hd_function_def = std::function<void(  //
    void *                         input,
    int64_t                        input_offset,
    const std::array<int64_t, 4> & input_stride,
    void *                         cos_cache,
    int64_t                        cos_cache_offset,
    const std::array<int64_t, 2> & cos_cache_stride,
    void *                         sin_cache,
    int64_t                        sin_cache_offset,
    const std::array<int64_t, 2> & sin_cache_stride,
    void *                         output,
    int64_t                        output_offset,
    const std::array<int64_t, 4> & output_stride,
    int64_t                        batch_size,
    int64_t                        sequence_length,
    int64_t                        num_heads,
    int64_t                        head_dim,
    int64_t                        rotary_embedding_dim)>;

#define GET_OP_DECL_ROTARY_EMBEDDING_HD                                                            \
    spe_rotary_embedding_hd_function_def get_spe_rotary_embedding_hd_function(                     \
        const uint64_t march, const std::type_info & data_type, const std::type_info & cache_type, \
        const bool interleaved);

/*
dwconv2d_nc
in: hi,wi,cin
weight: ratio,kh,kw,cin
out: ho,wo,cin,ratio
*/
using spe_dwconv2d_nc_function_def = std::function<void(void *                 in,
                                                        int64_t                in_offset,
                                                        std::array<int64_t, 2> in_stride,
                                                        void *                 weight,
                                                        int64_t                weight_offset,
                                                        std::array<int64_t, 2> weight_stride,
                                                        void *                 out,
                                                        int64_t                out_offset,
                                                        std::array<int64_t, 2> out_stride,
                                                        int64_t                ih,
                                                        int64_t                iw,
                                                        int64_t                cin,
                                                        int64_t                cout,
                                                        int64_t                group,
                                                        int64_t                channel_start,
                                                        void *                 epilogue)>;

#define GET_OP_DECL_DWCONV2D_NC                                                                   \
    spe_dwconv2d_nc_function_def get_spe_dwconv2d_nc_function(                                    \
        const uint64_t march, const std::type_info & in_type, const std::type_info & weight_type, \
        const std::type_info & out_type, const size_t kh, const size_t kw, const size_t stride_h, \
        const size_t stride_w, const size_t epilogue_type);

// dwconv_nc
using spe_dwconv_nc_function_def = std::function<void(const void **   in,
                                                      int64_t         in_offset,
                                                      int64_t         in_stride_0,
                                                      const int64_t * in_mask,
                                                      int64_t         mask_max,
                                                      void *          pad_val,
                                                      const void **   kernel,
                                                      int64_t         kernel_offset,
                                                      int64_t         kernel_stride_0,
                                                      void *          out,
                                                      int64_t         out_offset,
                                                      int64_t         out_stride_0,
                                                      int64_t         output_pixels,
                                                      int64_t         channels,
                                                      int64_t         kernel_elements,
                                                      int64_t         input_increment,
                                                      int64_t         output_increment,
                                                      int64_t         channel_start,
                                                      void *          epilogue)>;

#define GET_OP_DECL_DWCONV_NC                                                                                   \
    spe_dwconv_nc_function_def get_spe_dwconv_nc_function(const uint64_t march, const std::type_info & in_type, \
                                                          const std::type_info & out_type, const size_t kb,     \
                                                          const size_t epilogue_type);

// dwconv_nc_quantize_channel
using spe_dwconv_nc_quantize_channel_function_def = std::function<void(const void **   in,
                                                                       int64_t         in_offset,
                                                                       int64_t         in_stride_0,
                                                                       const int64_t * in_mask,
                                                                       int64_t         mask_max,
                                                                       void *          pad_val,
                                                                       const void **   kernel,
                                                                       int64_t         kernel_offset,
                                                                       int64_t         kernel_stride_0,
                                                                       void *          out,
                                                                       int64_t         out_offset,
                                                                       int64_t         out_stride_0,
                                                                       int64_t         output_pixels,
                                                                       int64_t         channels,
                                                                       int64_t         kernel_elements,
                                                                       int64_t         input_increment,
                                                                       int64_t         output_increment,
                                                                       int64_t         channel_start,
                                                                       void *          epilogue)>;

#define GET_OP_DECL_DWCONV_NC_QUANTIZE_CHANNEL                                                                  \
    spe_dwconv_nc_quantize_channel_function_def get_spe_dwconv_nc_quantize_channel_function(                    \
        const uint64_t march, const std::type_info & in_type, const std::type_info & out_type, const size_t kb, \
        const size_t epilogue_type);

// im2col
using spe_im2col_function_def = std::function<void(const void *    data_im_raw,
                                                   int64_t         group_channels,
                                                   int64_t         input_channels,
                                                   const int64_t * input_shape,
                                                   const int64_t * output_shape,
                                                   const int64_t * kernel_shape,
                                                   const int64_t * stride,
                                                   const int64_t * dilation,
                                                   const int64_t * pad,
                                                   int64_t         rank_cur,
                                                   int64_t         output_start,
                                                   int64_t         output_count,
                                                   void *          data_col_raw,
                                                   const void *    padding_value_raw)>;

#define GET_OP_DECL_IM2COL                                                                            \
    spe_im2col_function_def get_spe_im2col_function(const uint64_t march, const size_t element_bytes, \
                                                    const size_t rank);

// im2col_pack_2d
using spe_im2col_pack_2d_function_def = std::function<void(void *                         in,
                                                           int64_t                        in_offset,
                                                           const std::array<int64_t, 2> & in_stride,
                                                           void *                         out,
                                                           int64_t                        out_offset,
                                                           const std::array<int64_t, 2> & out_stride,
                                                           const int64_t *                input_shape,
                                                           const int64_t *                output_shape,
                                                           int64_t                        pad_left,
                                                           int64_t                        pad_right,
                                                           int64_t                        pad_top,
                                                           int64_t                        pad_bottom,
                                                           int64_t                        output_start,
                                                           int64_t                        output_count,
                                                           void *                         pad_raw)>;

// patch_embedding_pack_3d_v2
// token_offsets contains uint32 byte offsets relative to in + in_offset. The
// token order in this MemRef is also the output token order.
using spe_patch_embedding_pack_3d_v2_function_def =
    std::function<void(void *                         in,
                       int64_t                        in_offset,
                       const std::array<int64_t, 3> & in_stride,
                       void *                         token_offsets,
                       int64_t                        token_offsets_offset,
                       const std::array<int64_t, 1> & token_offsets_stride,
                       void *                         out,
                       int64_t                        out_offset,
                       const std::array<int64_t, 4> & out_stride,
                       int64_t                        token_count,
                       void *                         pad_raw)>;

#define GET_OP_DECL_PATCH_EMBEDDING_PACK_3D_V2                                                                \
    spe_patch_embedding_pack_3d_v2_function_def get_spe_patch_embedding_pack_3d_v2_function(                  \
        const uint64_t march, const size_t in_element_bytes, const size_t out_element_bytes, const size_t mb, \
        const size_t kb, const size_t channels, const std::array<int, 2> kernel_shape,                        \
        const std::array<int, 2> dilations);

// im2col_transpose

using spe_col2im_nwc_function_def = std::function<void(  //
    const void *    data_col_raw,
    int64_t         group_channels,
    int64_t         output_channels,
    const int64_t * output_shape,
    const int64_t * kernel_shape,
    const int64_t * stride,
    const int64_t * dilation,
    const int64_t * pad,
    int64_t         rank_cur,
    int64_t         output_start,
    int64_t         output_count,
    void *          data_im_raw,
    const void *    padding_value_raw,
    void *          epilogue_raw)>;

#define GET_OP_DECL_COL2IM_NWC                                                                                    \
    spe_col2im_nwc_function_def get_spe_col2im_nwc_function(const uint64_t march, const std::type_info & in_type, \
                                                            const std::type_info & out_type, const size_t rank,   \
                                                            size_t epilogue_type)

// pack
using spe_pack_function_def = std::function<void(void *                         in,
                                                 int64_t                        in_offset,
                                                 const std::array<int64_t, 2> & in_stride,
                                                 void *                         out,
                                                 int64_t                        out_offset,
                                                 const std::array<int64_t, 2> & out_stride,
                                                 const std::array<int64_t, 2> & in_size,
                                                 const std::array<int64_t, 4> & out_size,
                                                 void *                         pad_raw)>;

// pack for dnn 32x8 only
using spe_pack_dnn_32x8_function_def = std::function<void(void *                         in,
                                                          int64_t                        in_offset,
                                                          const std::array<int64_t, 2> & in_stride,
                                                          void *                         out,
                                                          int64_t                        out_offset,
                                                          const std::array<int64_t, 2> & out_stride,
                                                          const std::array<int64_t, 2> & in_size,
                                                          const std::array<int64_t, 4> & out_size,
                                                          void *                         pad_raw)>;

#define GET_OP_DECL_PACK_DNN                                                                                  \
    spe_pack_dnn_32x8_function_def get_spe_pack_dnn_32x8_function(                                            \
        const uint64_t march, const size_t in_element_bytes, const size_t out_element_bytes, const size_t mb, \
        const size_t nb, const bool perm_inner, const bool perm_outer);

// unpack
using spe_unpack_function_def = std::function<void(void *                         in,
                                                   int64_t                        in_offset,
                                                   const std::array<int64_t, 2> & in_stride,
                                                   void *                         out,
                                                   int64_t                        out_offset,
                                                   const std::array<int64_t, 2> & out_stride,
                                                   const std::array<int64_t, 4> & in_size,
                                                   const std::array<int64_t, 2> & out_size)>;

#define GET_OP_DECL_UNPACK                                                                                            \
    spe_unpack_function_def get_spe_unpack_function(const uint64_t march, const size_t in_element_bytes,              \
                                                    const size_t out_element_bytes, const size_t mb, const size_t nb, \
                                                    const bool perm_inner, const bool perm_outer);

// repack
using spe_repack_function_def = std::function<void(void *                         in,
                                                   int64_t                        in_offset,
                                                   const std::array<int64_t, 2> & in_stride,
                                                   void *                         out,
                                                   int64_t                        out_offset,
                                                   const std::array<int64_t, 2> & out_stride,
                                                   const std::array<int64_t, 2> & in_size,
                                                   const std::array<int64_t, 4> & out_size,
                                                   void *                         pad_raw)>;

#define GET_OP_DECL_REPACK                                                                                 \
    spe_pack_function_def get_spe_repack_function(const uint64_t march, const size_t in_out_element_bytes, \
                                                  const size_t mb, const size_t nb);

// pack_slide
using spe_pack_slide_function_def = std::function<void(void *                         in,
                                                       int64_t                        in_offset,
                                                       const std::array<int64_t, 2> & in_stride,
                                                       void *                         out,
                                                       int64_t                        out_offset,
                                                       const std::array<int64_t, 2> & out_stride,
                                                       const std::array<int64_t, 2> & in_size,
                                                       const std::array<int64_t, 4> & out_size,
                                                       const std::array<int64_t, 2> & in_slide,
                                                       void *                         pad_raw)>;

// shuffle_pack_x4: logical [N,K] x i4 -> [nc,kc,nb/2,kb,shuffle_2] x i4.
// Input bytes pack adjacent K values; output bytes pack adjacent N values. The
// physical out_size is [nc,kc,nb/2,kb], with shuffle_2 represented by the
// low/high nibble of each output byte.
using spe_shuffle_pack_x4_function_def = std::function<void(void *                         in,
                                                            int64_t                        in_offset,
                                                            const std::array<int64_t, 2> & in_stride,
                                                            void *                         out,
                                                            int64_t                        out_offset,
                                                            const std::array<int64_t, 2> & out_stride,
                                                            const std::array<int64_t, 2> & in_size,
                                                            const std::array<int64_t, 4> & out_size)>;

#define GET_OP_DECL_SHUFFLE_PACK_X4                                                                          \
    spe_shuffle_pack_x4_function_def get_spe_shuffle_pack_x4_function(const uint64_t march, const size_t nb, \
                                                                      const size_t kb);

// direct_conv2d
using spe_direct_conv2d_function_def = std::function<void(void *                         feature,
                                                          int64_t                        feature_offset,
                                                          const std::array<int64_t, 4> & feature_stride,
                                                          void *                         weight,
                                                          int64_t                        weight_offset,
                                                          const std::array<int64_t, 4> & weight_stride,
                                                          void *                         out,
                                                          int64_t                        out_offset,
                                                          const std::array<int64_t, 3> & out_stride,
                                                          int64_t                        b,
                                                          int64_t                        h,
                                                          int64_t                        m,
                                                          int64_t                        n,
                                                          int64_t                        k,
                                                          int64_t                        m_start,
                                                          int64_t                        n_start,
                                                          void *                         epilogue)>;

//mmt4d
using spe_mmt4d_function_def          = std::function<void(void *                         lhs,
                                                  int64_t                        lhs_offset,
                                                  const std::array<int64_t, 2> & lhs_stride,
                                                  void *                         rhs,
                                                  int64_t                        rhs_offset,
                                                  const std::array<int64_t, 2> & rhs_stride,
                                                  void *                         out,
                                                  int64_t                        out_offset,
                                                  const std::array<int64_t, 2> & out_stride,
                                                  int64_t                        m,
                                                  int64_t                        n,
                                                  int64_t                        k,
                                                  int64_t                        m_start,
                                                  int64_t                        n_start,
                                                  void *                         epilogue)>;
//mmt4d_quantize
using spe_mmt4d_quantize_function_def = spe_mmt4d_function_def;

//mmt4d_repack_quantize
using spe_mmt4d_repack_quantize_function_def = spe_mmt4d_function_def;

#define GET_OP_DECL_MMT4D_REPACK_QUANTIZE                                                       \
    spe_mmt4d_repack_quantize_function_def get_spe_mmt4d_repack_quantize_function(              \
        const uint64_t march, const std::type_info & lhs_type, const std::type_info & rhs_type, \
        const std::type_info & out_type, std::array<int, 3> kernel_block, size_t epilogue_type);

//mmt4d_repack
using spe_mmt4d_repack_function_def = spe_mmt4d_function_def;

#define GET_OP_DECL_MMT4D_REPACK                                                                \
    spe_mmt4d_repack_function_def get_spe_mmt4d_repack_function(                                \
        const uint64_t march, const std::type_info & lhs_type, const std::type_info & rhs_type, \
        const std::type_info & out_type, std::array<int, 3> kernel_block, size_t epilogue_type);

// concat - concatenates multiple input tensors along axis=1 (2D version)
// All inputs and output have the same element type (no quantization)
using spe_concat_function_def = std::function<void(void **                        inputs,
                                                   const int64_t *                input_offsets,
                                                   const std::array<int64_t, 2> * input_strides,
                                                   void *                         output,
                                                   int64_t                        output_offset,
                                                   const std::array<int64_t, 2> & output_stride,
                                                   int64_t                        num_inputs,
                                                   const int64_t *                concat_sizes,
                                                   const std::array<int64_t, 2> & output_shape)>;

#define GET_OP_DECL_CONCAT \
    spe_concat_function_def get_spe_concat_function(const uint64_t march, const size_t element_bytes);

// concat_quantize - concatenates multiple quantized input tensors along axis=1 with requantization
// Each input has its own scale/zero_point; output uses shared quantization parameters
using spe_concat_quantize_function_def = std::function<void(void **                        inputs,
                                                            const int64_t *                input_offsets,
                                                            const std::array<int64_t, 2> * input_strides,
                                                            void *                         output,
                                                            int64_t                        output_offset,
                                                            const std::array<int64_t, 2> & output_stride,
                                                            const float *                  input_scales,
                                                            const int32_t *                input_zero_points,
                                                            float                          output_scale,
                                                            int32_t                        output_zero_point,
                                                            int64_t                        num_inputs,
                                                            const int64_t *                concat_sizes,
                                                            const std::array<int64_t, 2> & output_shape)>;

#define GET_OP_DECL_CONCAT_QUANTIZE \
    spe_concat_quantize_function_def get_spe_concat_quantize_function(const uint64_t march, const size_t element_bytes);

// split - splits input tensor into multiple outputs along specified axis (2D version)
// If split_sizes is nullptr, performs equal split (input_dim[axis] must be divisible by num_outputs)
// If split_sizes is not nullptr, performs variable split according to split_sizes array
using spe_split_function_def = std::function<void(void *                         input,
                                                  int64_t                        input_offset,
                                                  const std::array<int64_t, 2> & input_stride,
                                                  void **                        outputs,
                                                  const std::array<int64_t, 2> & output_stride_common,
                                                  const int64_t *                split_sizes,
                                                  int64_t                        axis,
                                                  int64_t                        num_outputs,
                                                  const std::array<int64_t, 2> & input_shape)>;

#define GET_OP_DECL_SPLIT \
    spe_split_function_def get_spe_split_function(const uint64_t march, const size_t element_bytes);

}  // namespace mlir::speir::spekernel
