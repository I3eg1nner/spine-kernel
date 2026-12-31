// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "packed_ptr.hpp"
#include "spe_kernel_data_types.h"
#include "spe_kernel_op_types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>

// for function args define
#define MEMREF_ARGDEF_STRIDE0(type, name) void *name, int64_t name##_offset

#define MEMREF_ARGDEF_STRIDE1(type, name) MEMREF_ARGDEF_STRIDE0(type, name), int64_t name##_stride_0

#define MEMREF_ARGDEF_STRIDE2(type, name) MEMREF_ARGDEF_STRIDE1(type, name), int64_t name##_stride_1

#define MEMREF_ARGDEF_STRIDE3(type, name) MEMREF_ARGDEF_STRIDE2(type, name), int64_t name##_stride_2

#define MEMREF_ARGDEF_STRIDE4(type, name) MEMREF_ARGDEF_STRIDE3(type, name), int64_t name##_stride_3

#define MEMREF_ARGDEF_STRIDEN(type, name, N) MEMREF_ARGDEF_STRIDE##N(type, name)
//

// for quantize args define
#define QUANTIZE_ARGDEF(type, name) float name##_scale, int32_t name##_zero_point

// for quantize args
#define QUANTIZE_ARG(name) name##_scale, name##_zero_point

// for quantize args define
#define QUANTIZE_PTR_ARGDEF(type, name) float *name##_scale, type *name##_zero_point

// for quantize args
#define QUANTIZE_PTR_ARG(name) name##_scale, name##_zero_point

// for function args
#define MEMREF_ARG_STRIDE0(name) name, name##_offset

#define MEMREF_ARG_STRIDE1(name) MEMREF_ARG_STRIDE0(name), name##_stride_0

#define MEMREF_ARG_STRIDE2(name) MEMREF_ARG_STRIDE1(name), name##_stride_1

#define MEMREF_ARG_STRIDE3(name) MEMREF_ARG_STRIDE2(name), name##_stride_2

#define MEMREF_ARG_STRIDE4(name) MEMREF_ARG_STRIDE3(name), name##_stride_3

#define MEMREF_ARG_STRIDEN(name, N) MEMREF_ARG_STRIDE##N(name)

#define STATIC_RANGE_ARGS(name, N) const std::array<int64_t, N> & name

#define MEMREF_ARGDEF_STRIDEN_CXX(type, name, N) \
    void *name, int64_t name##_offset, const std::array<int64_t, N> &name##_stride

#define MEMREF_ARG_STRIDE1_CXX2C(name) \
    name, name##_offset, {             \
        name##_stride_0                \
    }

#define MEMREF_ARG_STRIDE2_CXX2C(name)   \
    name, name##_offset, {               \
        name##_stride_0, name##_stride_1 \
    }

#define MEMREF_ARG_STRIDE3_CXX2C(name)                    \
    name, name##_offset, {                                \
        name##_stride_0, name##_stride_1, name##_stride_2 \
    }

#define MEMREF_ARG_STRIDE4_CXX2C(name)                                     \
    name, name##_offset, {                                                 \
        name##_stride_0, name##_stride_1, name##_stride_2, name##_stride_3 \
    }

#define MEMREF_ARG_STRIDEN_CXX2C(name, N) MEMREF_ARG_STRIDE##N##_CXX2C(name)

namespace mlir::speir::spekernel {

struct MemRef2D {
    void *                 ptr;
    int64_t                offset;
    std::array<int64_t, 2> stride;
};

// M4
struct spe_kernel_block_m4n16k8 {
    static constexpr size_t mb = 4;
    static constexpr size_t nb = 16;
    static constexpr size_t kb = 8;
};

// M8
struct spe_kernel_block_m8n16k8 {
    static constexpr size_t mb = 8;
    static constexpr size_t nb = 16;
    static constexpr size_t kb = 8;
};

struct spe_kernel_block_m8n32k8 {
    static constexpr size_t mb = 8;
    static constexpr size_t nb = 32;
    static constexpr size_t kb = 8;
};

struct spe_kernel_block_m8n8k8 {
    static constexpr size_t mb = 8;
    static constexpr size_t nb = 8;
    static constexpr size_t kb = 8;
};

// M16
struct spe_kernel_block_m16n8k8 {
    static constexpr size_t mb = 16;
    static constexpr size_t nb = 8;
    static constexpr size_t kb = 8;
};

struct spe_kernel_block_m16n4k8 {
    static constexpr size_t mb = 16;
    static constexpr size_t nb = 4;
    static constexpr size_t kb = 8;
};

// vlen1024
struct spe_kernel_block_m8n32k16 {
    static constexpr size_t mb = 8;
    static constexpr size_t nb = 32;
    static constexpr size_t kb = 16;
};

struct spe_kernel_block_m16n32k8 {
    static constexpr size_t mb = 16;
    static constexpr size_t nb = 32;
    static constexpr size_t kb = 8;
};

struct spe_kernel_block_m16n32k16 {
    static constexpr size_t mb = 16;
    static constexpr size_t nb = 32;
    static constexpr size_t kb = 16;
};

struct spe_kernel_block_m16n16k32 {
    static constexpr size_t mb = 16;
    static constexpr size_t nb = 16;
    static constexpr size_t kb = 32;
};

struct spe_kernel_block_m32n32k16 {
    static constexpr size_t mb = 32;
    static constexpr size_t nb = 32;
    static constexpr size_t kb = 16;
};

struct spe_kernel_block_m32n32k32 {
    static constexpr size_t mb = 32;
    static constexpr size_t nb = 32;
    static constexpr size_t kb = 32;
};

struct spe_kernel_block_m16n16k16 {
    static constexpr size_t mb = 16;
    static constexpr size_t nb = 16;
    static constexpr size_t kb = 16;
};

// Softmax reduces N for each of C independent distributions.
// NC reduces rows of [N,C] and reserves C floats before its staged [N,C] tile.
// CN reduces columns of [C,N] and reuses one N-element row. RVV FP16 Softmax
// keeps one batch of row maxima after this row.
inline constexpr int64_t kSoftmaxCnRowBatch = 8;

inline int64_t SoftmaxWorkspaceElements(bool nc, int64_t c, int64_t n) {
    if (c <= 0 || n <= 0) {
        return 0;
    }
    constexpr int64_t limit = std::numeric_limits<int64_t>::max();
    const int64_t     extra = nc ? 1 : kSoftmaxCnRowBatch;
    if (n > limit - extra || (nc && c > limit / (n + extra))) {
        throw std::overflow_error("Softmax workspace element count overflows int64_t");
    }
    return nc ? c * (n + extra) : n + extra;
}

// Offsets and both strides are bytes. Input and output have independent
// row pitches and contiguous inner axes. NC reduces rows, CN reduces columns.
// Non-null workspace holds SoftmaxWorkspaceElements(nc, c, n) float-aligned
// floats, disjoint from input/output. Empty geometry touches no buffer.
#define OP_DECL_SOFTMAX_NC                                                                                          \
    template <typename T>                                                                                           \
    void spe_softmax_nc(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2), MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2), int64_t c, \
                        int64_t n, void * workspace);

#define OP_DECL_SOFTMAX_CN                                                                                          \
    template <typename T>                                                                                           \
    void spe_softmax_cn(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2), MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2), int64_t c, \
                        int64_t n, void * workspace);

// Pointwise offsets and row pitches are in bytes. Columns are contiguous.
// Binary shapes (x0,x1) and (x2,x3) broadcast independently on each axis.
#define OP_DECL_UNARY_2D                                                                               \
    template <typename in_type, typename out_type, spe_unary_op op>                                    \
    void spe_unary_2d(void * in, int64_t in_offset, int64_t in_stride, void * out, int64_t out_offset, \
                      int64_t out_stride, int64_t x0, int64_t x1, void * config);

#define OP_DECL_UNARY_2D_QUANTIZE                                                                               \
    template <typename in_type, typename out_type, spe_unary_op op>                                             \
    void spe_unary_2d_quantize(void * in, int64_t in_offset, int64_t in_stride, void * out, int64_t out_offset, \
                               int64_t out_stride, int64_t x0, int64_t x1, void * config, float in_scale,       \
                               int32_t in_zero_point, float out_scale, int32_t out_zero_point);

#define OP_DECL_BINARY_2D                                                                                              \
    template <typename lhs_type, typename rhs_type, typename out_type, spe_binary_op op>                               \
    void spe_binary_2d(void * lhs, int64_t lhs_offset, int64_t lhs_stride, void * rhs, int64_t rhs_offset,             \
                       int64_t rhs_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1, \
                       int64_t x2, int64_t x3);

#define OP_DECL_BINARY_2D_QUANTIZE                                                                                  \
    template <typename lhs_type, typename rhs_type, typename out_type, spe_binary_op op>                            \
    void spe_binary_2d_quantize(void * lhs, int64_t lhs_offset, int64_t lhs_stride, void * rhs, int64_t rhs_offset, \
                                int64_t rhs_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, \
                                int64_t x1, int64_t x2, int64_t x3, float lhs_scale, int32_t lhs_zero_point,        \
                                float rhs_scale, int32_t rhs_zero_point, float out_scale, int32_t out_zero_point);

#define OP_DECL_CAST_2D                                                                               \
    template <typename in_type, typename out_type>                                                    \
    void spe_cast_2d(void * in, int64_t in_offset, int64_t in_stride, void * out, int64_t out_offset, \
                     int64_t out_stride, int64_t x0, int64_t x1);

#define OP_DECL_CLIP_2D                                                                               \
    template <typename T>                                                                             \
    void spe_clip_2d(void * in, int64_t in_offset, int64_t in_stride, void * out, int64_t out_offset, \
                     int64_t out_stride, int64_t x0, int64_t x1, T minimum, T maximum);

#define OP_DECL_QUANTIZE_2D                                                                               \
    template <typename in_type, typename out_type>                                                        \
    void spe_quantize_2d(void * in, int64_t in_offset, int64_t in_stride, void * out, int64_t out_offset, \
                         int64_t out_stride, int64_t x0, int64_t x1, float out_scale, int32_t out_zero_point);

#define OP_DECL_QUANTIZE_2D_DIVISION                                                                      \
    template <typename in_type, typename out_type, typename division_type>                                \
    void spe_quantize_2d(void * in, int64_t in_offset, int64_t in_stride, void * out, int64_t out_offset, \
                         int64_t out_stride, int64_t x0, int64_t x1, float out_scale, int32_t out_zero_point);

#define OP_DECL_DEQUANTIZE_2D                                                                               \
    template <typename in_type, typename out_type>                                                          \
    void spe_dequantize_2d(void * in, int64_t in_offset, int64_t in_stride, void * out, int64_t out_offset, \
                           int64_t out_stride, int64_t x0, int64_t x1, float in_scale, int32_t in_zero_point);

#define OP_DECL_REQUANTIZE_2D                                                                                 \
    template <typename in_type, typename out_type>                                                            \
    void spe_requantize_2d(void * in, int64_t in_offset, int64_t in_stride, void * out, int64_t out_offset,   \
                           int64_t out_stride, int64_t x0, int64_t x1, float in_scale, int32_t in_zero_point, \
                           float out_scale, int32_t out_zero_point);

// Norm input/output row and channel strides are independent byte distances.
// Gamma uses the output dtype. Optional statistics are float[n].
// Skip and residual are dense InT[n,c], pre_bias is InT[c].
#define OP_DECL_RMS_NORM_NC                                                                                          \
    template <typename InT, typename OutT>                                                                           \
    void spe_rms_norm_nc(void * in, int64_t in_offset, int64_t in_row_stride, int64_t in_chan_stride, void * gamma,  \
                         void * out, int64_t out_offset, int64_t out_row_stride, int64_t out_chan_stride, int64_t n, \
                         int64_t c, float epsilon);

#define OP_DECL_SIMPLIFIED_LAYER_NORM_NC                                                                           \
    template <typename InT, typename OutT>                                                                         \
    void spe_simplified_layer_norm_nc(void * in, int64_t in_offset, int64_t in_row_stride, int64_t in_chan_stride, \
                                      void * gamma, void * out, int64_t out_offset, int64_t out_row_stride,        \
                                      int64_t out_chan_stride, float * inverse, int64_t n, int64_t c, float epsilon);

#define OP_DECL_SKIP_SIMPLIFIED_LAYER_NORM_NC                                                                   \
    template <typename InT, typename OutT>                                                                      \
    void spe_skip_simplified_layer_norm_nc(                                                                     \
        void * in, int64_t in_offset, int64_t in_row_stride, int64_t in_chan_stride, void * gamma, void * skip, \
        void * pre_bias, void * out, int64_t out_offset, int64_t out_row_stride, int64_t out_chan_stride,       \
        void * residual, float * mean, float * inverse, int64_t n, int64_t c, float epsilon);

#define OP_DECL_LAYERNORM_NC                                                                                         \
    template <typename in_type>                                                                                      \
    void spe_layernorm_nc(void * in, int64_t in_offset, int64_t in_row_stride, int64_t in_chan_stride, void * gamma, \
                          int64_t gamma_offset, void * beta, int64_t beta_offset, void * out, int64_t out_offset,    \
                          int64_t out_row_stride, int64_t out_chan_stride, int64_t n, int64_t c, float epsilon,      \
                          void * workspace);

enum class spe_resize2d_nearest_mode : size_t {
    NEAREST_MODE_FLOOR              = 0,
    NEAREST_MODE_ROUND_PREFER_FLOOR = 1,
};

// NC reduces [n,c] down columns, CN reduces [c,n] across rows. Both take (c,n).
// Offsets and strides are bytes. Both extents are positive. The input inner
// dimension and output are contiguous and input and output must be disjoint.
// ArgMax/ArgMin write c int64_t first indices. ReduceMinMax writes c adjacent
// {minimum, maximum} pairs with output strides {2*sizeof(T), sizeof(T)}.
#define OP_DECL_REDUCE_NC                                                                                      \
    template <typename in_type, typename out_type, spe_reduce_op op>                                           \
    void spe_reduce_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2), MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), \
                       int64_t c, int64_t n);

#define OP_DECL_REDUCE_CN                                                                                      \
    template <typename in_type, typename out_type, spe_reduce_op op>                                           \
    void spe_reduce_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2), MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), \
                       int64_t c, int64_t n);

#define OP_DECL_REDUCE_QUANTIZE_NC                                                                                 \
    template <typename in_type, typename out_type, spe_reduce_op op>                                               \
    void spe_reduce_quantize_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),                                         \
                                MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), int64_t c, int64_t n, float in_scale, \
                                int32_t in_zero_point, float out_scale, int32_t out_zero_point);

#define OP_DECL_REDUCE_QUANTIZE_CN                                                                                 \
    template <typename in_type, typename out_type, spe_reduce_op op>                                               \
    void spe_reduce_quantize_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),                                         \
                                MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), int64_t c, int64_t n, float in_scale, \
                                int32_t in_zero_point, float out_scale, int32_t out_zero_point);

// --- v2 row-table compute ABI (design: pool2d-dwconv-row-table-abi) -----------
//
// The three window compute kernels share one INPUT CONTRACT (v2):
//
//   input_rows[i]  the LOGICAL input window row i of this call — a pointer to
//                  the row's element at logical column `valid_w_begin` of the
//                  current channel block, or nullptr when the whole row is
//                  image padding. `input_row_count` is the runtime table
//                  length (>= the rows this call's geometry touches; the
//                  kernel only reads rows [0, (oh-1)*sh+(kh-1)*dh+1)).
//   valid_w_begin/end  the SEMANTICALLY valid column range of the logical
//                  input window, [begin, end). Physical readability of staged
//                  data is irrelevant here: an AvgPool exclude-pad divisor and
//                  a MaxPool accumulator must not count padding taps even when
//                  the padding rows/columns are physically materialized as
//                  zeros.
//   iw_stride      the row's element stride between adjacent logical W columns
//                  (a staged frame's c_count, a view's physical W stride).
//
// A tap (ohi, khi, kwi) reads row `ohi*sh + khi*dh`, column `owi*sw + kwi*dw`,
// and is VALID iff that row pointer is non-null AND the column is inside
// [valid_w_begin, valid_w_end). Invalid taps never touch memory:
//   - dwconv contributes `pad == nullptr ? 0 : pad[c]` (the per-input-channel
//     window fill value; nullptr is the literal-zero fast path) times the tap
//     weight;
//   - avg contributes real zero to the sum and enters the divisor only when
//     count_include_pad == 1. NONE preserves the signed mean. The historical
//     MINMAXCLIP template denotes only ReLU, with no runtime bound slots;
//   - max is ignored entirely. Floating max starts at -infinity, ignores NaN
//     against a numeric accumulator and prefers +0 over -0; integer max starts
//     at its dtype minimum. An all-padding/all-NaN floating window yields -inf.
//
// The kernel receives NO residency/staging/global-vs-local information: the
// caller (lowering) normalizes staged frames, circular line buffers and
// direct TCM tiles into the same row table. All strides are in elements.
#define OP_DECL_CONV2D_DW_NC                                                                                      \
    template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw,            \
              size_t epilogue_type>                                                                               \
    void spe_conv2d_dw_nc(const T * const * input_rows, void * weight, void * out, int64_t input_row_count,       \
                          int64_t valid_w_begin, int64_t valid_w_end, int64_t iw_stride, int64_t cin, int64_t oh, \
                          int64_t ow, int64_t oh_stride, int64_t ow_stride, void * epilogue, void * pad);

#define OP_DECL_CONV2D_DW_NC_COMMON                                                                                    \
    template <typename T, size_t nb, size_t epilogue_type>                                                             \
    void spe_conv2d_dw_nc_common(const T * const * input_rows, void * weight, void * out, int64_t input_row_count,     \
                                 int64_t valid_w_begin, int64_t valid_w_end, int64_t iw_stride, int64_t cin,           \
                                 int64_t oh, int64_t ow, int64_t oh_stride, int64_t ow_stride, int64_t kh, int64_t kw, \
                                 int64_t sh, int64_t sw, int64_t dh, int64_t dw, void * epilogue, void * pad);

#define OP_DECL_CONV2D_GDW_NC                                                                                      \
    template <typename T, size_t nb, size_t mult, size_t epilogue_type>                                            \
    void spe_conv2d_gdw_nc(const T * const * input_rows, void * weight, void * out, int64_t input_row_count,       \
                           int64_t valid_w_begin, int64_t valid_w_end, int64_t iw_stride, int64_t cin, int64_t oh, \
                           int64_t ow, int64_t oh_stride, int64_t ow_stride, int64_t kh, int64_t kw, int64_t sh,   \
                           int64_t sw, int64_t dh, int64_t dw, void * epilogue, void * pad);

#define OP_DECL_CONV2D_DW_PACK_WEIGHT \
    template <typename T>             \
    void spe_conv2d_dw_pack_weight(void * weight, void * packed, int64_t ic, int64_t kh, int64_t kw, int64_t nb);

#define OP_DECL_CONV2D_GDW_PACK_WEIGHT                                                                            \
    template <typename T>                                                                                         \
    void spe_conv2d_gdw_pack_weight(void * weight, void * packed, int64_t ic, int64_t kh, int64_t kw, int64_t nb, \
                                    int64_t multiplier);

#define OP_DECL_POOL2D_AVG_NC                                                                                        \
    template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw,               \
              size_t epilogue_type>                                                                                  \
    void spe_pool2d_avg_nc(const T * const * input_rows, void * out, int64_t input_row_count, int64_t valid_w_begin, \
                           int64_t valid_w_end, int64_t iw_stride, int64_t cin, int64_t oh, int64_t ow,              \
                           int64_t oh_stride, int64_t ow_stride, int64_t count_include_pad);

#define OP_DECL_POOL2D_MAX_NC                                                                                        \
    template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw,               \
              size_t epilogue_type>                                                                                  \
    void spe_pool2d_max_nc(const T * const * input_rows, void * out, int64_t input_row_count, int64_t valid_w_begin, \
                           int64_t valid_w_end, int64_t iw_stride, int64_t cin, int64_t oh, int64_t ow,              \
                           int64_t oh_stride, int64_t ow_stride);

#define OP_DECL_POOL2D_AVG_QUANTIZE_NC                                                                                 \
    template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw,                 \
              size_t epilogue_type>                                                                                    \
    void spe_pool2d_avg_quantize_nc(                                                                                   \
        const T * const * input_rows, void * out, int64_t input_row_count, int64_t valid_w_begin, int64_t valid_w_end, \
        int64_t iw_stride, int64_t cin, int64_t oh, int64_t ow, int64_t oh_stride, int64_t ow_stride,                  \
        int64_t count_include_pad, float in_scale, int32_t in_zero_point, float out_scale, int32_t out_zero_point);

#define OP_DECL_POOLND_MAX_NC \
    template <typename T>     \
    void spe_poolnd_max_nc(const T * const * input_taps, T * output, int64_t valid_taps, int64_t channels);

#define OP_DECL_POOLND_AVG_NC                                                                              \
    template <typename T>                                                                                  \
    void spe_poolnd_avg_nc(const T * const * input_taps, T * output, int64_t valid_taps, int64_t channels, \
                           int64_t divisor);

#define OP_DECL_POOLND_AVG_QUANTIZE_NC                                                                                \
    template <typename T>                                                                                             \
    void spe_poolnd_avg_quantize_nc(const T * const * input_taps, T * output, int64_t valid_taps, int64_t channels,   \
                                    int64_t divisor, float input_scale, int32_t input_zero_point, float output_scale, \
                                    int32_t output_zero_point);

// Resize geometry uses element strides and global source/destination coordinates.
#define OP_DECL_RESIZE1D_LINEAR_NC                                                                        \
    template <typename T, size_t nb, spe_resize_op_coordinate_mode coordinate_mode>                       \
    void spe_resize1d_linear_nc(                                                                          \
        void * in, void * out, int64_t cin, std::array<int64_t, 1> i_full, std::array<int64_t, 1> o_full, \
        std::array<int64_t, 1> i_view, std::array<int64_t, 1> i_origin, std::array<int64_t, 1> o_start,   \
        std::array<int64_t, 1> o_size, std::array<int64_t, 1> i_stride, std::array<int64_t, 1> o_stride);

#define OP_DECL_RESIZE1D_NEAREST_NC                                                                       \
    template <typename T, size_t nb, spe_resize_op_coordinate_mode coordinate_mode,                       \
              spe_resize2d_nearest_mode nearest_mode>                                                     \
    void spe_resize1d_nearest_nc(                                                                         \
        void * in, void * out, int64_t cin, std::array<int64_t, 1> i_full, std::array<int64_t, 1> o_full, \
        std::array<int64_t, 1> i_view, std::array<int64_t, 1> i_origin, std::array<int64_t, 1> o_start,   \
        std::array<int64_t, 1> o_size, std::array<int64_t, 1> i_stride, std::array<int64_t, 1> o_stride);

#define OP_DECL_RESIZE2D_LINEAR_NC                                                                        \
    template <typename T, size_t nb, spe_resize_op_coordinate_mode coordinate_mode>                       \
    void spe_resize2d_linear_nc(                                                                          \
        void * in, void * out, int64_t cin, std::array<int64_t, 2> i_full, std::array<int64_t, 2> o_full, \
        std::array<int64_t, 2> i_view, std::array<int64_t, 2> i_origin, std::array<int64_t, 2> o_start,   \
        std::array<int64_t, 2> o_size, std::array<int64_t, 2> i_stride, std::array<int64_t, 2> o_stride);

#define OP_DECL_RESIZE2D_NEAREST_NC                                                                       \
    template <typename T, size_t nb, spe_resize_op_coordinate_mode coordinate_mode,                       \
              spe_resize2d_nearest_mode nearest_mode>                                                     \
    void spe_resize2d_nearest_nc(                                                                         \
        void * in, void * out, int64_t cin, std::array<int64_t, 2> i_full, std::array<int64_t, 2> o_full, \
        std::array<int64_t, 2> i_view, std::array<int64_t, 2> i_origin, std::array<int64_t, 2> o_start,   \
        std::array<int64_t, 2> o_size, std::array<int64_t, 2> i_stride, std::array<int64_t, 2> o_stride);

#define OP_DECL_RESIZE3D_LINEAR_NC                                                                        \
    template <typename T, size_t nb, spe_resize_op_coordinate_mode coordinate_mode>                       \
    void spe_resize3d_linear_nc(                                                                          \
        void * in, void * out, int64_t cin, std::array<int64_t, 3> i_full, std::array<int64_t, 3> o_full, \
        std::array<int64_t, 3> i_view, std::array<int64_t, 3> i_origin, std::array<int64_t, 3> o_start,   \
        std::array<int64_t, 3> o_size, std::array<int64_t, 3> i_stride, std::array<int64_t, 3> o_stride);

#define OP_DECL_RESIZE3D_NEAREST_NC                                                                       \
    template <typename T, size_t nb, spe_resize_op_coordinate_mode coordinate_mode,                       \
              spe_resize2d_nearest_mode nearest_mode>                                                     \
    void spe_resize3d_nearest_nc(                                                                         \
        void * in, void * out, int64_t cin, std::array<int64_t, 3> i_full, std::array<int64_t, 3> o_full, \
        std::array<int64_t, 3> i_view, std::array<int64_t, 3> i_origin, std::array<int64_t, 3> o_start,   \
        std::array<int64_t, 3> o_size, std::array<int64_t, 3> i_stride, std::array<int64_t, 3> o_stride);

#define OP_DECL_IM2COL_2D_NC                                                                                   \
    template <typename T, size_t kh, size_t kw, size_t sh, size_t sw>                                          \
    void spe_im2col_2d_nc(void * data_im, void * data_col, std::array<int64_t, 2> i_size,                      \
                          std::array<int64_t, 2> i_stride, std::array<int64_t, 2> o_start,                     \
                          std::array<int64_t, 2> o_size, int64_t pad_t, int64_t pad_l, int64_t group_channels, \
                          int64_t input_channels, void * pad);

#define OP_DECL_IM2COL_2D_NC_COMMON                                                                             \
    template <typename T>                                                                                       \
    void spe_im2col_2d_nc_common(void * data_im, void * data_col, std::array<int64_t, 2> i_size,                \
                                 std::array<int64_t, 2> i_stride, std::array<int64_t, 2> o_start,               \
                                 std::array<int64_t, 2> o_size, int64_t kh, int64_t kw, int64_t sh, int64_t sw, \
                                 int64_t dh, int64_t dw, int64_t pad_t, int64_t pad_l, int64_t group_channels,  \
                                 int64_t input_channels, void * pad);

// Partial col contributions accumulated in out_type. Supported pairs: F16/F16,
// F16/F32, F32/F32 and I32/I32. F16 rounds each add; I32 partial sums must fit.
// All pitches are element
// counts; pointers already address the declared spatial/tap/channel origins.
// C is contiguous. Neither initialization nor an epilogue is performed here.
#define OP_DECL_COL2IM_2D_NC                                                                                \
    template <typename in_type, typename out_type, size_t kh, size_t kw, size_t sh, size_t sw>              \
    void spe_col2im_2d_nc(const in_type * data_col, out_type * data_acc, std::array<int64_t, 2> input_size, \
                          std::array<int64_t, 2> col_start, std::array<int64_t, 2> col_size,                \
                          std::array<int64_t, 3> col_stride, int64_t tap_start, int64_t tap_count,          \
                          std::array<int64_t, 2> output_start, std::array<int64_t, 2> output_size,          \
                          std::array<int64_t, 2> acc_stride, int64_t channels, int64_t pad_t, int64_t pad_l);

#define OP_DECL_COL2IM_2D_NC_COMMON                                                                                \
    template <typename in_type, typename out_type>                                                                 \
    void spe_col2im_2d_nc_common(const in_type * data_col, out_type * data_acc, std::array<int64_t, 2> input_size, \
                                 std::array<int64_t, 2> col_start, std::array<int64_t, 2> col_size,                \
                                 std::array<int64_t, 3> col_stride, int64_t tap_start, int64_t tap_count,          \
                                 std::array<int64_t, 2> output_start, std::array<int64_t, 2> output_size,          \
                                 std::array<int64_t, 2> acc_stride, int64_t channels, int64_t kh, int64_t kw,      \
                                 int64_t sh, int64_t sw, int64_t dh, int64_t dw, int64_t pad_t, int64_t pad_l);

#define OP_DECL_CONV2D_TRANSPOSE_FINALIZE                                                                      \
    template <typename T>                                                                                      \
    void spe_conv2d_transpose_finalize(const float * acc, const float * bias, T * output,                      \
                                       std::array<int64_t, 2> output_size, std::array<int64_t, 2> acc_stride,  \
                                       std::array<int64_t, 2> output_stride, int64_t channels, float clip_min, \
                                       float clip_max);

#define OP_DECL_CONV2D_TRANSPOSE_FINALIZE_QUANTIZE                                                                   \
    void spe_conv2d_transpose_finalize_quantize(                                                                     \
        const int32_t * acc, const float * bias, const float * scale, int8_t * output,                               \
        std::array<int64_t, 2> output_size, std::array<int64_t, 2> acc_stride, std::array<int64_t, 2> output_stride, \
        int64_t channels, int8_t output_zero_point);

// Rotate two contiguous halves per row. Row pitches are in bytes.
#define OP_DECL_ROTARY_NON_INTERLEAVED                                                                        \
    template <typename T>                                                                                     \
    void spe_rotary_non_interleaved(const void * src, const void * cos_ptr, const void * sin_ptr, void * dst, \
                                    int64_t rows, int64_t src_row_stride_bytes, int64_t dst_row_stride_bytes, \
                                    int64_t cos_row_stride_bytes, int64_t sin_row_stride_bytes, int64_t half, \
                                    int64_t tail_bytes);

#define OP_DECL_MEMCPY void spe_memcpy(void * dst, const void * src, int64_t size);

#define OP_DECL_FILL_N template <size_t element_bytes> void * spe_fill_n(void * dst, const int64_t size, const void *);

#define OP_DECL_MEMCPY2D                                                                                 \
    template <size_t element_bytes>                                                                      \
    void spe_memcpy2d(void * in, int64_t in_offset, int64_t in_stride_0, void * out, int64_t out_offset, \
                      int64_t out_stride_0, int64_t n, int64_t c);

#define OP_DECL_PAD                                                                             \
    template <size_t element_bytes, mlir::speir::spekernel::SpinePadMode mode>                  \
    void spe_pad(MEMREF_ARGDEF_STRIDEN(uint8_t, in, 2), MEMREF_ARGDEF_STRIDEN(uint8_t, out, 2), \
                 const int64_t * in_shape, const int64_t * out_shape, const void * pad);

#define OP_DECL_PERMUTE                                                                                    \
    template <size_t element_bytes>                                                                        \
    void spe_permute(void * in, int64_t in_offset, const std::array<int64_t, 2UL> & in_stride, void * out, \
                     int64_t out_offset, const std::array<int64_t, 2UL> & out_stride,                      \
                     const std::array<int64_t, 2UL> & in_size, void * cache_buffer);

#define OP_DECL_PERMUTE_3D                                                                                     \
    template <size_t element_bytes>                                                                            \
    void spe_permute_3d(MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, in, 3), MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 3), \
                        const std::array<int64_t, 3UL> & in_size, const std::array<int64_t, 3UL> & out_size,   \
                        const std::array<int, 3UL> & permute_order);

#define OP_DECL_IM2COL                                                                                       \
    template <size_t element_bytes, size_t RANK>                                                             \
    void spe_im2col(const void * data_im_raw, int64_t group_channels, int64_t input_channels,                \
                    const int64_t * input_shape, const int64_t * output_shape, const int64_t * kernel_shape, \
                    const int64_t * stride, const int64_t * dilation, const int64_t * pad, int64_t rank_cur, \
                    int64_t output_start, int64_t output_count, void * data_col_raw, const void * padding_value_raw);

#define OP_DECL_PATCH_EMBEDDING_PACK_3D_V2                                                                \
    template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t kb, size_t channels,   \
              size_t kernel_h, size_t kernel_w, size_t dilation_h, size_t dilation_w>                     \
    void spe_patch_embedding_pack_3d_v2(                                                                  \
        MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, in, 3), MEMREF_ARGDEF_STRIDEN_CXX(uint32_t, token_offsets, 1), \
        MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 4), int64_t token_count, void * pad_raw);

#define OP_DECL_PACK_DNN                                                                                       \
    template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t nb, bool perm_inner,        \
              bool perm_outer>                                                                                 \
    void spe_pack_dnn_32x8(void * in, int64_t in_offset, const std::array<int64_t, 2> & in_stride, void * out, \
                           int64_t out_offset, const std::array<int64_t, 2> & out_stride,                      \
                           const std::array<int64_t, 2> & in_size, const std::array<int64_t, 4> & out_size,    \
                           void * pad_raw);

#define OP_DECL_UNPACK                                                                                  \
    template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t nb, bool perm_inner, \
              bool perm_outer>                                                                          \
    void spe_unpack(void * in, int64_t in_offset, const std::array<int64_t, 2> & in_stride, void * out, \
                    int64_t out_offset, const std::array<int64_t, 2> & out_stride,                      \
                    const std::array<int64_t, 4> & in_size, const std::array<int64_t, 2> & out_size);

#define OP_DECL_REPACK                                                                                  \
    template <size_t in_out_element_bytes, size_t mb, size_t nb>                                        \
    void spe_repack(void * in, int64_t in_offset, const std::array<int64_t, 2> & in_stride, void * out, \
                    int64_t out_offset, const std::array<int64_t, 2> & out_stride,                      \
                    const std::array<int64_t, 2> & in_size, const std::array<int64_t, 4> & out_size, void * pad_raw);

#define OP_DECL_SHUFFLE_PACK_X4                                                                                  \
    template <size_t nb, size_t kb>                                                                              \
    void spe_shuffle_pack_x4(void * in, int64_t in_offset, const std::array<int64_t, 2> & in_stride, void * out, \
                             int64_t out_offset, const std::array<int64_t, 2> & out_stride,                      \
                             const std::array<int64_t, 2> & in_size, const std::array<int64_t, 4> & out_size);

#define OP_DECL_MMT4D_REPACK_QUANTIZE                                                                               \
    template <typename lhs_type, typename rhs_type, typename out_type, typename kernel_block, size_t epilogue_type> \
    void spe_mmt4d_repack_quantize(void * lhs, int64_t lhs_offset, const std::array<int64_t, 2> & lhs_stride,       \
                                   void * rhs, int64_t rhs_offset, const std::array<int64_t, 2> & rhs_stride,       \
                                   void * out, int64_t out_offset, const std::array<int64_t, 2> & out_stride,       \
                                   int64_t m, int64_t n, int64_t k, int64_t m_start, int64_t n_start,               \
                                   void * epilogue);

#define OP_DECL_MMT4D_REPACK                                                                                        \
    template <typename lhs_type, typename rhs_type, typename out_type, typename kernel_block, size_t epilogue_type> \
    void spe_mmt4d_repack(void * lhs, int64_t lhs_offset, const std::array<int64_t, 2> & lhs_stride, void * rhs,    \
                          int64_t rhs_offset, const std::array<int64_t, 2> & rhs_stride, void * out,                \
                          int64_t out_offset, const std::array<int64_t, 2> & out_stride, int64_t m, int64_t n,      \
                          int64_t k, int64_t m_start, int64_t n_start, void * epilogue);

#define OP_DECL_CONCAT                                                                                           \
    template <size_t element_bytes>                                                                              \
    void spe_concat(void ** inputs, const int64_t * input_offsets, const std::array<int64_t, 2> * input_strides, \
                    void * output, int64_t output_offset, const std::array<int64_t, 2> & output_stride,          \
                    int64_t num_inputs, const int64_t * concat_sizes, const std::array<int64_t, 2> & output_shape);

#define OP_DECL_CONCAT_QUANTIZE                                                                                     \
    template <size_t element_bytes>                                                                                 \
    void spe_concat_quantize(                                                                                       \
        void ** inputs, const int64_t * input_offsets, const std::array<int64_t, 2> * input_strides, void * output, \
        int64_t output_offset, const std::array<int64_t, 2> & output_stride, const float * input_scales,            \
        const int32_t * input_zero_points, float output_scale, int32_t output_zero_point, int64_t num_inputs,       \
        const int64_t * concat_sizes, const std::array<int64_t, 2> & output_shape);

#define OP_DECL_SPLIT                                                                                                \
    template <size_t element_bytes>                                                                                  \
    void spe_split(void * input, int64_t input_offset, const std::array<int64_t, 2> & input_stride, void ** outputs, \
                   const std::array<int64_t, 2> & output_stride_common, const int64_t * split_sizes, int64_t axis,   \
                   int64_t num_outputs, const std::array<int64_t, 2> & input_shape);

template <typename view_type>
inline constexpr bool is_dense_tile = view_type::storage_tile_r == 1 && view_type::storage_tile_c == 1;

template <typename view_type, typename element_type>
using spe_mmt4d_view_t =
    PackedPtr<element_type,
              std::conditional_t<is_dense_tile<view_type>, Tile2D<1, 1>, typename view_type::inner_tile::canonical_t>,
              typename view_type::outer_layout,
              alignof(element_type),
              view_type::pack_factor == 1 ? Axis::C : view_type::pack_axis>;

template <typename view_type>
using spe_mmt4d_input_t = spe_mmt4d_view_t<view_type, const typename view_type::raw_elem_t>;
template <typename view_type> using spe_mmt4d_output_t = spe_mmt4d_view_t<view_type, typename view_type::elem_t>;
template <typename lhs_type, typename rhs_type, typename out_type>
using spe_mmt4d_operands_t =
    std::tuple<spe_mmt4d_input_t<lhs_type>, spe_mmt4d_input_t<rhs_type>, spe_mmt4d_output_t<out_type>>;

template <typename view_type>
inline constexpr bool is_col_major_tile =
    is_layout_equivalent_v<typename view_type::inner_tile,
                           Tile2D_T<view_type::storage_tile_r, view_type::storage_tile_c>>;
template <typename view_type>
inline constexpr bool is_row_major_tile =
    is_layout_equivalent_v<typename view_type::inner_tile,
                           Tile2D<view_type::storage_tile_r, view_type::storage_tile_c>>;

// A named signature keeps the type checks out of the exported C++ symbol names.
template <typename lhs_type, typename rhs_type, typename out_type, size_t epilogue_type> struct spe_mmt4d_signature {
  private:
    static constexpr bool canonical =
        std::is_same_v<std::tuple<lhs_type, rhs_type, out_type>, spe_mmt4d_operands_t<lhs_type, rhs_type, out_type>>;
    static constexpr bool valid =
        !std::is_const_v<typename out_type::elem_t> && std::is_same_v<typename lhs_type::outer_layout, RowMajor> &&
        std::is_same_v<typename rhs_type::outer_layout, RowMajor> &&
        std::is_same_v<typename out_type::outer_layout, RowMajor> && is_row_major_tile<lhs_type> &&
        (is_row_major_tile<rhs_type> || is_col_major_tile<rhs_type>) && is_row_major_tile<out_type> &&
        lhs_type::logical_tile_c == rhs_type::logical_tile_c &&
        (is_dense_tile<out_type> || (out_type::logical_tile_r == lhs_type::logical_tile_r &&
                                     out_type::logical_tile_c == rhs_type::logical_tile_r)) &&
        (lhs_type::pack_factor == 1 || lhs_type::pack_axis == Axis::C) &&
        (rhs_type::pack_factor == 1 || rhs_type::pack_axis == (lhs_type::pack_factor == 1 ? Axis::R : Axis::C)) &&
        (out_type::pack_factor == 1 || out_type::pack_axis == Axis::C);
    static constexpr bool is_floating =
        (std::is_same_v<typename out_type::raw_elem_t, float> ||
         std::is_same_v<typename out_type::raw_elem_t, _spe_fp16_>) &&
        std::is_same_v<typename lhs_type::raw_elem_t, typename out_type::raw_elem_t> &&
        std::is_same_v<typename rhs_type::raw_elem_t, typename out_type::raw_elem_t> &&
        (epilogue_type & ((1u << spe_epilogue_type::DEQUANT) | (1u << spe_epilogue_type::REQUANT) |
                          (1u << spe_epilogue_type::HP_DEQUANT) | (1u << spe_epilogue_type::HP_REQUANT))) == 0;

    template <bool supported> struct match {
        using direct     = std::enable_if<valid && supported && canonical>;
        using equivalent = std::enable_if<valid && supported && !canonical>;
    };

  public:
    using floating   = match<is_floating>;
    using normal     = match<is_floating && is_row_major_tile<rhs_type>>;
    using transposed = match<is_floating && is_col_major_tile<rhs_type>>;
    using quantized  = match<is_row_major_tile<rhs_type>>;
};

template <typename lhs_type, typename rhs_type, typename out_type, size_t epilogue_type>
struct spe_mmt4d_add_signature {
  private:
    static constexpr bool canonical =
        std::is_same_v<std::tuple<lhs_type, rhs_type, out_type>, spe_mmt4d_operands_t<lhs_type, rhs_type, out_type>>;
    static constexpr bool valid =
        !std::is_const_v<typename out_type::elem_t> && std::is_same_v<typename lhs_type::outer_layout, RowMajor> &&
        std::is_same_v<typename rhs_type::outer_layout, RowMajor> &&
        std::is_same_v<typename out_type::outer_layout, RowMajor> && is_row_major_tile<lhs_type> &&
        (is_row_major_tile<rhs_type> || is_col_major_tile<rhs_type>) && is_dense_tile<out_type> &&
        lhs_type::logical_tile_c == rhs_type::logical_tile_c && lhs_type::pack_factor == 1 &&
        rhs_type::pack_factor == 1 && out_type::pack_factor == 1;
    static constexpr bool is_floating =
        (std::is_same_v<typename out_type::raw_elem_t, float> ||
         std::is_same_v<typename out_type::raw_elem_t, _spe_fp16_>) &&
        std::is_same_v<typename lhs_type::raw_elem_t, typename out_type::raw_elem_t> &&
        std::is_same_v<typename rhs_type::raw_elem_t, typename out_type::raw_elem_t> &&
        (epilogue_type & ((1u << spe_epilogue_type::DEQUANT) | (1u << spe_epilogue_type::REQUANT) |
                          (1u << spe_epilogue_type::HP_DEQUANT) | (1u << spe_epilogue_type::HP_REQUANT))) == 0;

    template <bool supported> struct match {
        using direct     = std::enable_if<valid && supported && canonical>;
        using equivalent = std::enable_if<valid && supported && !canonical>;
    };

  public:
    using floating   = match<is_floating>;
    using normal     = match<is_floating && is_row_major_tile<rhs_type>>;
    using transposed = match<is_floating && is_col_major_tile<rhs_type>>;
    using quantized  = match<is_row_major_tile<rhs_type>>;
};

template <typename view_type>
inline constexpr bool has_col_major_outer = std::is_same_v<typename view_type::outer_layout, ColMajor>;
template <typename in_type, typename out_type>
inline constexpr bool is_dense_pack_input =
    std::is_same_v<typename in_type::outer_layout, RowMajor> && is_dense_tile<in_type> && in_type::pack_factor == 1 &&
    out_type::pack_factor == 1 && !std::is_const_v<typename out_type::elem_t> &&
    sizeof(typename in_type::elem_t) == sizeof(typename out_type::elem_t);

// Pack copies bits of equal-width storage elements. The table uses their actual
// coalesced tile order and byte alignment, accepting stronger alignment.
template <typename out_type>
using spe_pack_storage_t = PackedPtr<std::array<std::byte, sizeof(typename out_type::elem_t)>,
                                     typename out_type::inner_tile::canonical_t,
                                     typename out_type::outer_layout>;

template <typename in_type>
using spe_pack_input_t = ConstPackedPtr<std::array<std::byte, sizeof(typename in_type::elem_t)>, Tile2D<1, 1>>;
template <typename in_type, typename out_type>
inline constexpr bool is_pack_storage =
    std::is_same_v<in_type, spe_pack_input_t<in_type>> && std::is_same_v<out_type, spe_pack_storage_t<out_type>>;

// The memref factory also accepts the element type of a dense NHWC input.
template <typename element_type, typename = void> struct spe_im2col_input {
    using type = ConstPackedPtr<element_type, Tile2D<1, 1>>;
};

template <typename view_type> struct spe_im2col_input<view_type, std::void_t<typename view_type::inner_tile>> {
    using type = view_type;
};

template <typename in_type, typename out_type> auto pack_storage_views(in_type in, out_type out) {
    static_assert(is_dense_pack_input<in_type, out_type> &&
                  (is_row_major_tile<out_type> || is_col_major_tile<out_type>) );
    return std::make_pair(spe_pack_input_t<in_type>::from_raw(static_cast<const void *>(in.data())),
                          spe_pack_storage_t<out_type>::from_raw(static_cast<void *>(out.data())));
}

template <typename view_type> inline view_type memref_view(void * base, int64_t offset) {
    return view_type::from_raw(offset == 0 ? base : static_cast<std::byte *>(base) + offset);
}

template <typename view_type> inline view_type memref_view(const void * base, int64_t offset) {
    return view_type::from_raw(offset == 0 ? base : static_cast<const std::byte *>(base) + offset);
}

// Direct preserves each spatial tap in B. Only the IC dimension is blocked.
template <class A, class B, class C>
inline constexpr bool is_direct_layout =
    std::is_same_v<typename A::outer_layout, RowMajor> && std::is_same_v<typename B::outer_layout, RowMajor> &&
    std::is_same_v<typename C::outer_layout, RowMajor> && is_row_major_tile<A> && is_row_major_tile<B> &&
    is_dense_tile<C> && !std::is_const_v<typename C::elem_t> && A::pack_factor == 1 && B::pack_factor == 1 &&
    C::pack_factor == 1 && A::logical_tile_c == B::logical_tile_c &&
    std::is_same_v<typename A::raw_elem_t, typename B::raw_elem_t>;

// Keep dependent constraints out of the exported C++ symbol, as for MMT4D.
template <class A, class B, class C> struct spe_direct_signature {
    static constexpr bool canonical = std::is_same_v<std::tuple<A, B, C>, spe_mmt4d_operands_t<A, B, C>>;
    using direct                    = std::enable_if<is_direct_layout<A, B, C> && canonical>;
    using equivalent                = std::enable_if<is_direct_layout<A, B, C> && !canonical>;
};

#define SPE_DIRECT_V2_ARGS                                                                                        \
    A feature, STATIC_RANGE_ARGS(feature_stride, 4), B weight, STATIC_RANGE_ARGS(weight_stride, 4), C out,        \
        STATIC_RANGE_ARGS(out_stride, 3), int64_t b, int64_t h, int64_t m, int64_t n, int64_t k, int64_t m_start, \
        int64_t n_start, void *epilogue
#define SPE_DIRECT_V2_TEMPLATE                                                                              \
    template <class A, class B, class C, size_t slide_h, size_t kernel_h, size_t kernel_w, size_t stride_h, \
              size_t stride_w, size_t dilation_h, size_t dilation_w, size_t epilogue_type>
#define SPE_DECLARE_DIRECT_V2(NAME)                                                                                    \
    SPE_DIRECT_V2_TEMPLATE                                                                                             \
    [[gnu::used]] typename spe_direct_signature<A, B, C>::direct::type NAME(SPE_DIRECT_V2_ARGS);                       \
    SPE_DIRECT_V2_TEMPLATE                                                                                             \
    inline typename spe_direct_signature<A, B, C>::equivalent::type NAME(SPE_DIRECT_V2_ARGS) {                         \
        NAME<spe_mmt4d_input_t<A>, spe_mmt4d_input_t<B>, spe_mmt4d_output_t<C>, slide_h, kernel_h, kernel_w, stride_h, \
             stride_w, dilation_h, dilation_w, epilogue_type>(                                                         \
            spe_mmt4d_input_t<A>(feature.data()), feature_stride, spe_mmt4d_input_t<B>(weight.data()), weight_stride,  \
            spe_mmt4d_output_t<C>(out.data()), out_stride, b, h, m, n, k, m_start, n_start, epilogue);                 \
    }

// Equivalent views forward their addresses and byte pitches to the compiled four-parameter kernel.
#define SPE_MMT4D_V2_ARGS                                                                                         \
    lhs_type lhs, STATIC_RANGE_ARGS(lhs_stride, 2), rhs_type rhs, STATIC_RANGE_ARGS(rhs_stride, 2), out_type out, \
        STATIC_RANGE_ARGS(out_stride, 2), int64_t m, int64_t n, int64_t k, int64_t epilogue_m_offset,             \
        int64_t epilogue_n_offset, void *epilogue

#define SPE_DECLARE_MMT4D_V2(NAME, KIND)                                                                              \
    template <typename lhs_type, typename rhs_type, typename out_type, size_t epilogue_type>                          \
    [[gnu::used]] typename spe_mmt4d_signature<lhs_type, rhs_type, out_type, epilogue_type>::KIND::direct::type NAME( \
        SPE_MMT4D_V2_ARGS);                                                                                           \
    template <typename lhs_type, typename rhs_type, typename out_type, size_t epilogue_type>                          \
    inline typename spe_mmt4d_signature<lhs_type, rhs_type, out_type, epilogue_type>::KIND::equivalent::type NAME(    \
        SPE_MMT4D_V2_ARGS) {                                                                                          \
        NAME<spe_mmt4d_input_t<lhs_type>, spe_mmt4d_input_t<rhs_type>, spe_mmt4d_output_t<out_type>, epilogue_type>(  \
            spe_mmt4d_input_t<lhs_type>(lhs.data()), lhs_stride, spe_mmt4d_input_t<rhs_type>(rhs.data()), rhs_stride, \
            spe_mmt4d_output_t<out_type>(out.data()), out_stride, m, n, k, epilogue_m_offset, epilogue_n_offset,      \
            epilogue);                                                                                                \
    }

#define OP_DECL_MMT4D_V2(KIND)    SPE_DECLARE_MMT4D_V2(spe_mmt4d_v2, KIND)
#define OP_DECL_MMT4D_QUANTIZE_V2 SPE_DECLARE_MMT4D_V2(spe_mmt4d_quantize_v2, quantized)

#define SPE_MMT4D_ADD_V2_ARGS                                                                         \
    lhs_type lhs, STATIC_RANGE_ARGS(lhs_stride, 2), rhs_type rhs, STATIC_RANGE_ARGS(rhs_stride, 2),   \
        spe_mmt4d_input_t<out_type> out_rhs, STATIC_RANGE_ARGS(out_rhs_stride, 2), out_type out,      \
        STATIC_RANGE_ARGS(out_stride, 2), int64_t m, int64_t n, int64_t k, int64_t epilogue_m_offset, \
        int64_t epilogue_n_offset, void *epilogue

#define SPE_DECLARE_MMT4D_ADD_V2(NAME, KIND)                                                                           \
    template <typename lhs_type, typename rhs_type, typename out_type, size_t epilogue_type>                           \
    [[gnu::used]]                                                                                                      \
    typename spe_mmt4d_add_signature<lhs_type, rhs_type, out_type, epilogue_type>::KIND::direct::type NAME(            \
        SPE_MMT4D_ADD_V2_ARGS);                                                                                        \
    template <typename lhs_type, typename rhs_type, typename out_type, size_t epilogue_type>                           \
    inline typename spe_mmt4d_add_signature<lhs_type, rhs_type, out_type, epilogue_type>::KIND::equivalent::type NAME( \
        SPE_MMT4D_ADD_V2_ARGS) {                                                                                       \
        NAME<spe_mmt4d_input_t<lhs_type>, spe_mmt4d_input_t<rhs_type>, spe_mmt4d_output_t<out_type>, epilogue_type>(   \
            spe_mmt4d_input_t<lhs_type>(lhs.data()), lhs_stride, spe_mmt4d_input_t<rhs_type>(rhs.data()), rhs_stride,  \
            spe_mmt4d_input_t<out_type>(out_rhs.data()), out_rhs_stride, spe_mmt4d_output_t<out_type>(out.data()),     \
            out_stride, m, n, k, epilogue_m_offset, epilogue_n_offset, epilogue);                                      \
    }

#define OP_DECL_MMT4D_ADD_V2(KIND)    SPE_DECLARE_MMT4D_ADD_V2(spe_mmt4d_add_v2, KIND)
#define OP_DECL_MMT4D_ADD_QUANTIZE_V2 SPE_DECLARE_MMT4D_ADD_V2(spe_mmt4d_add_quantize_v2, quantized)

#define SPE_PACK_V2_ARGS(in_type, out_type)                                                      \
    in_type in, STATIC_RANGE_ARGS(in_stride, 2), out_type out, STATIC_RANGE_ARGS(out_stride, 2), \
        STATIC_RANGE_ARGS(in_size, 2), STATIC_RANGE_ARGS(out_size, 2)

#define OP_DECL_PACK_V2                                                                                           \
    template <typename in_type, typename out_type>                                                                \
    [[gnu::used]] std::enable_if_t<is_pack_storage<in_type, out_type>> spe_pack_v2(                               \
        SPE_PACK_V2_ARGS(in_type, out_type), void * pad);                                                         \
    template <typename in_type, typename out_type>                                                                \
    inline std::enable_if_t<!is_pack_storage<in_type, out_type>> spe_pack_v2(SPE_PACK_V2_ARGS(in_type, out_type), \
                                                                             void * pad) {                        \
        auto [src, dst] = pack_storage_views(in, out);                                                            \
        spe_pack_v2(src, in_stride, dst, out_stride, in_size, out_size, pad);                                     \
    }

#define OP_DECL_PACK_SLIDE_V2                                                              \
    template <typename in_type, typename out_type>                                         \
    [[gnu::used]] std::enable_if_t<is_pack_storage<in_type, out_type>> spe_pack_slide_v2(  \
        SPE_PACK_V2_ARGS(in_type, out_type), STATIC_RANGE_ARGS(slide, 2), void * pad);     \
    template <typename in_type, typename out_type>                                         \
    inline std::enable_if_t<!is_pack_storage<in_type, out_type>> spe_pack_slide_v2(        \
        SPE_PACK_V2_ARGS(in_type, out_type), STATIC_RANGE_ARGS(slide, 2), void * pad) {    \
        auto [src, dst] = pack_storage_views(in, out);                                     \
        spe_pack_slide_v2(src, in_stride, dst, out_stride, in_size, out_size, slide, pad); \
    }

#define OP_DECL_IM2COL_PACK_2D_V2                                                                                      \
    template <typename in_type, typename out_type, int kernel_h, int kernel_w, int stride_h, int stride_w,             \
              int dilation_h, int dilation_w>                                                                          \
    [[gnu::used]] std::enable_if_t<is_pack_storage<in_type, out_type>> spe_im2col_pack_2d_v2(                          \
        SPE_PACK_V2_ARGS(in_type, out_type), int64_t pad_left, int64_t pad_right, int64_t pad_top, int64_t pad_bottom, \
        int64_t start, int64_t count, void * pad);                                                                     \
    template <typename in_type, typename out_type, int kernel_h, int kernel_w, int stride_h, int stride_w,             \
              int dilation_h, int dilation_w>                                                                          \
    inline std::enable_if_t<!is_pack_storage<in_type, out_type>> spe_im2col_pack_2d_v2(                                \
        SPE_PACK_V2_ARGS(in_type, out_type), int64_t pad_left, int64_t pad_right, int64_t pad_top, int64_t pad_bottom, \
        int64_t start, int64_t count, void * pad) {                                                                    \
        static_assert(is_row_major_tile<out_type> && !has_col_major_outer<out_type>);                                  \
        auto [src, dst] = pack_storage_views(in, out);                                                                 \
        spe_im2col_pack_2d_v2<spe_pack_input_t<in_type>, spe_pack_storage_t<out_type>, kernel_h, kernel_w, stride_h,   \
                              stride_w, dilation_h, dilation_w>(src, in_stride, dst, out_stride, in_size, out_size,    \
                                                                pad_left, pad_right, pad_top, pad_bottom, start,       \
                                                                count, pad);                                           \
    }

// Both accumulators take the logical length k of this slice (input channels
// per group for direct convolution). The caller supplies whole padded K tiles.
// init_zero starts a partial sum, false adds to an existing accumulator.
// Packed and accumulator strides, including split_stride, are in bytes.
#define OP_DECL_MMT4D_KCHUNK_ACC                                                                                       \
    template <typename lhs_type, typename rhs_type, typename acc_type>                                                 \
    void spe_mmt4d_kchunk_acc(lhs_type lhs, std::array<int64_t, 2> lhs_stride, rhs_type rhs,                           \
                              std::array<int64_t, 2> rhs_stride, acc_type acc, std::array<int64_t, 2> acc_tile_stride, \
                              int64_t m, int64_t n, int64_t k, bool init_zero);

#define OP_DECL_DIRECT_CONV2D_KCHUNK_ACC                                                                               \
    template <typename feature_type, typename weight_type, typename acc_type, size_t kh, size_t kw, size_t sh,         \
              size_t sw>                                                                                               \
    void spe_direct_conv2d_kchunk_acc(feature_type feature, std::array<int64_t, 3> feature_stride, weight_type weight, \
                                      std::array<int64_t, 4> weight_stride, acc_type acc,                              \
                                      std::array<int64_t, 3> acc_tile_stride, int64_t h, int64_t w, int64_t n,         \
                                      int64_t k, bool init_zero);

#define OP_DECL_DENSE_EPILOGUE_FINALIZE                                                                               \
    template <typename acc_type, typename out_type, size_t epilogue_type>                                             \
    void spe_dense_epilogue_finalize(acc_type acc_base, std::array<int64_t, 2> acc_tile_stride, int64_t split_stride, \
                                     int64_t split_count, spe_mmt4d_input_t<out_type> out_rhs,                        \
                                     std::array<int64_t, 2> out_rhs_stride, out_type out,                             \
                                     std::array<int64_t, 2> out_stride, int64_t m, int64_t n, int64_t m_start,        \
                                     int64_t n_start, const void * epilogue);

#define SPE_KSLICE_2D_ARGS                                                                                             \
    in_type data_im, std::array<int64_t, 2> i_stride_bytes, out_type packed_a, std::array<int64_t, 2> packed_a_stride, \
        std::array<int64_t, 2> i_size, std::array<int64_t, 2> o_size, int64_t m_start, int64_t m_count, int64_t kh,    \
        int64_t kw, int64_t sh, int64_t sw, int64_t dh, int64_t dw, int64_t pad_t, int64_t pad_l, int64_t icg,         \
        int64_t k_begin, int64_t k_count, const void *pad
#define OP_DECL_IM2COL_PACK_KSLICE_2D                                                                                  \
    template <typename in_type, typename out_type>                                                                     \
    [[gnu::used]] std::enable_if_t<is_pack_storage<in_type, out_type>> spe_im2col_pack_kslice_2d(SPE_KSLICE_2D_ARGS);  \
    template <typename in_type, typename out_type>                                                                     \
    inline std::enable_if_t<!is_pack_storage<in_type, out_type>> spe_im2col_pack_kslice_2d(SPE_KSLICE_2D_ARGS) {       \
        static_assert(is_row_major_tile<out_type> && !has_col_major_outer<out_type>);                                  \
        auto [src, dst] = pack_storage_views(data_im, packed_a);                                                       \
        spe_im2col_pack_kslice_2d(src, i_stride_bytes, dst, packed_a_stride, i_size, o_size, m_start, m_count, kh, kw, \
                                  sh, sw, dh, dw, pad_t, pad_l, icg, k_begin, k_count, pad);                           \
    }

#define SPE_KSLICE_3D_ARGS                                                                                             \
    in_type data_im, std::array<int64_t, 3> i_stride_bytes, out_type packed_a, std::array<int64_t, 2> packed_a_stride, \
        std::array<int64_t, 3> i_size, std::array<int64_t, 3> o_size, int64_t m_start, int64_t m_count,                \
        std::array<int64_t, 3> kernel, std::array<int64_t, 3> strides, std::array<int64_t, 3> dilations,               \
        std::array<int64_t, 3> pads, int64_t icg, int64_t k_begin, int64_t k_count, const void *pad
#define OP_DECL_IM2COL_PACK_KSLICE_3D                                                                                  \
    template <typename in_type, typename out_type>                                                                     \
    [[gnu::used]] std::enable_if_t<is_pack_storage<in_type, out_type>> spe_im2col_pack_kslice_3d(SPE_KSLICE_3D_ARGS);  \
    template <typename in_type, typename out_type>                                                                     \
    inline std::enable_if_t<!is_pack_storage<in_type, out_type>> spe_im2col_pack_kslice_3d(SPE_KSLICE_3D_ARGS) {       \
        static_assert(is_row_major_tile<out_type> && !has_col_major_outer<out_type>);                                  \
        auto [src, dst] = pack_storage_views(data_im, packed_a);                                                       \
        spe_im2col_pack_kslice_3d(src, i_stride_bytes, dst, packed_a_stride, i_size, o_size, m_start, m_count, kernel, \
                                  strides, dilations, pads, icg, k_begin, k_count, pad);                               \
    }

// H/W input strides in elements. Output extent is {rows, M blocks, K blocks}.
#define OP_DECL_DIRECT_CONV2D_PACK                                                                                   \
    template <class Dst>                                                                                             \
    void spe_direct_conv2d_pack(const typename Dst::raw_elem_t * data_im, Dst dst, std::array<int64_t, 2> i_size,    \
                                std::array<int64_t, 2> i_stride, std::array<int64_t, 2> o_start,                     \
                                std::array<int64_t, 3> o_size, int64_t pad_t, int64_t pad_l, int64_t input_channels, \
                                const typename Dst::raw_elem_t * pad);

// Copy a spatial tile into dense storage. Input strides are in elements.
// The input already points at the first of out_channel contiguous channels.
#define OP_DECL_TILE_CPY_NC                                                                          \
    template <typename T, size_t rank>                                                               \
    void spe_tile_cpy_nc(void * in, void * out, void * pad, int64_t in_channel, int64_t out_channel, \
                         std::array<int64_t, rank> in_size, std::array<int64_t, rank> in_stride,     \
                         std::array<int64_t, rank> tile_start, std::array<int64_t, rank> tile_size);

namespace scalar {
OP_DECL_MMT4D_KCHUNK_ACC;
OP_DECL_DIRECT_CONV2D_KCHUNK_ACC;
OP_DECL_DENSE_EPILOGUE_FINALIZE;
OP_DECL_IM2COL_PACK_KSLICE_2D;
OP_DECL_IM2COL_PACK_KSLICE_3D;
OP_DECL_DIRECT_CONV2D_PACK;
OP_DECL_TILE_CPY_NC;

OP_DECL_REDUCE_NC;
OP_DECL_REDUCE_CN;
OP_DECL_REDUCE_QUANTIZE_NC;
OP_DECL_REDUCE_QUANTIZE_CN;
OP_DECL_CONV2D_DW_NC;
OP_DECL_CONV2D_DW_NC_COMMON;
OP_DECL_CONV2D_GDW_NC;
OP_DECL_CONV2D_DW_PACK_WEIGHT;
OP_DECL_CONV2D_GDW_PACK_WEIGHT;
OP_DECL_POOL2D_AVG_NC;
OP_DECL_POOL2D_MAX_NC;
OP_DECL_POOL2D_AVG_QUANTIZE_NC;
OP_DECL_POOLND_MAX_NC;
OP_DECL_POOLND_AVG_NC;
OP_DECL_POOLND_AVG_QUANTIZE_NC;
OP_DECL_RESIZE1D_LINEAR_NC;
OP_DECL_RESIZE1D_NEAREST_NC;
OP_DECL_RESIZE2D_LINEAR_NC;
OP_DECL_RESIZE2D_NEAREST_NC;
OP_DECL_RESIZE3D_LINEAR_NC;
OP_DECL_RESIZE3D_NEAREST_NC;
OP_DECL_IM2COL_2D_NC;
OP_DECL_IM2COL_2D_NC_COMMON;
OP_DECL_COL2IM_2D_NC;
OP_DECL_COL2IM_2D_NC_COMMON;
OP_DECL_CONV2D_TRANSPOSE_FINALIZE;
OP_DECL_CONV2D_TRANSPOSE_FINALIZE_QUANTIZE;
OP_DECL_ROTARY_NON_INTERLEAVED;

OP_DECL_SOFTMAX_NC;
OP_DECL_SOFTMAX_CN;
OP_DECL_UNARY_2D;
OP_DECL_UNARY_2D_QUANTIZE;
OP_DECL_BINARY_2D;
OP_DECL_BINARY_2D_QUANTIZE;
OP_DECL_CAST_2D;
OP_DECL_CLIP_2D;
OP_DECL_QUANTIZE_2D;
OP_DECL_QUANTIZE_2D_DIVISION;
OP_DECL_DEQUANTIZE_2D;
OP_DECL_REQUANTIZE_2D;
OP_DECL_RMS_NORM_NC;
OP_DECL_SIMPLIFIED_LAYER_NORM_NC;
OP_DECL_SKIP_SIMPLIFIED_LAYER_NORM_NC;
OP_DECL_LAYERNORM_NC;

OP_DECL_MEMCPY;
OP_DECL_FILL_N;
OP_DECL_MEMCPY2D;
OP_DECL_PAD;
OP_DECL_PERMUTE;
OP_DECL_PERMUTE_3D;
OP_DECL_IM2COL;
OP_DECL_PATCH_EMBEDDING_PACK_3D_V2;
OP_DECL_UNPACK;
OP_DECL_SHUFFLE_PACK_X4;
SPE_DECLARE_DIRECT_V2(spe_direct_conv2d_v2);
SPE_DECLARE_DIRECT_V2(spe_direct_conv2d_quantize_v2);
OP_DECL_MMT4D_REPACK_QUANTIZE;
OP_DECL_MMT4D_REPACK;
OP_DECL_CONCAT_QUANTIZE;
OP_DECL_CONCAT;

OP_DECL_MMT4D_V2(floating);
OP_DECL_MMT4D_QUANTIZE_V2;
OP_DECL_MMT4D_ADD_V2(floating);
OP_DECL_MMT4D_ADD_QUANTIZE_V2;
OP_DECL_PACK_V2;
OP_DECL_PACK_SLIDE_V2;
OP_DECL_IM2COL_PACK_2D_V2;
}  // namespace scalar

namespace rvv {
OP_DECL_MMT4D_KCHUNK_ACC;
OP_DECL_DENSE_EPILOGUE_FINALIZE;
OP_DECL_IM2COL_PACK_KSLICE_2D;
OP_DECL_IM2COL_PACK_KSLICE_3D;
OP_DECL_DIRECT_CONV2D_PACK;
OP_DECL_TILE_CPY_NC;

OP_DECL_REDUCE_NC;
OP_DECL_REDUCE_CN;
OP_DECL_REDUCE_QUANTIZE_NC;
OP_DECL_REDUCE_QUANTIZE_CN;
OP_DECL_CONV2D_DW_NC;
OP_DECL_CONV2D_DW_NC_COMMON;
OP_DECL_CONV2D_GDW_NC;
OP_DECL_POOL2D_AVG_NC;
OP_DECL_POOL2D_MAX_NC;
OP_DECL_POOL2D_AVG_QUANTIZE_NC;
OP_DECL_POOLND_MAX_NC;
OP_DECL_POOLND_AVG_NC;
OP_DECL_POOLND_AVG_QUANTIZE_NC;
OP_DECL_RESIZE1D_LINEAR_NC;
OP_DECL_RESIZE1D_NEAREST_NC;
OP_DECL_RESIZE2D_LINEAR_NC;
OP_DECL_RESIZE2D_NEAREST_NC;
OP_DECL_RESIZE3D_LINEAR_NC;
OP_DECL_RESIZE3D_NEAREST_NC;
OP_DECL_IM2COL_2D_NC;
OP_DECL_IM2COL_2D_NC_COMMON;
OP_DECL_COL2IM_2D_NC;
OP_DECL_COL2IM_2D_NC_COMMON;
OP_DECL_CONV2D_TRANSPOSE_FINALIZE;
OP_DECL_CONV2D_TRANSPOSE_FINALIZE_QUANTIZE;
OP_DECL_ROTARY_NON_INTERLEAVED;

OP_DECL_SOFTMAX_NC;
OP_DECL_SOFTMAX_CN;
OP_DECL_UNARY_2D;
OP_DECL_UNARY_2D_QUANTIZE;
OP_DECL_BINARY_2D;
OP_DECL_BINARY_2D_QUANTIZE;
OP_DECL_CAST_2D;
OP_DECL_CLIP_2D;
OP_DECL_QUANTIZE_2D;
OP_DECL_QUANTIZE_2D_DIVISION;
OP_DECL_DEQUANTIZE_2D;
OP_DECL_REQUANTIZE_2D;
OP_DECL_RMS_NORM_NC;
OP_DECL_SIMPLIFIED_LAYER_NORM_NC;
OP_DECL_SKIP_SIMPLIFIED_LAYER_NORM_NC;
OP_DECL_LAYERNORM_NC;
OP_DECL_MEMCPY;
OP_DECL_FILL_N;
OP_DECL_MEMCPY2D;
OP_DECL_PAD;
OP_DECL_PERMUTE;
OP_DECL_IM2COL;
OP_DECL_REPACK;

OP_DECL_MMT4D_V2(transposed);
OP_DECL_MMT4D_ADD_V2(transposed);
OP_DECL_PACK_V2;
OP_DECL_PACK_SLIDE_V2;
OP_DECL_IM2COL_PACK_2D_V2;
}  // namespace rvv

namespace ime1 {
OP_DECL_MMT4D_KCHUNK_ACC;
OP_DECL_DIRECT_CONV2D_KCHUNK_ACC;
OP_DECL_DENSE_EPILOGUE_FINALIZE;

SPE_DECLARE_DIRECT_V2(spe_direct_conv2d_quantize_v2);

OP_DECL_MMT4D_QUANTIZE_V2;
OP_DECL_MMT4D_ADD_QUANTIZE_V2;
}  // namespace ime1

namespace ime2 {
OP_DECL_MMT4D_KCHUNK_ACC;
OP_DECL_DIRECT_CONV2D_KCHUNK_ACC;
OP_DECL_DENSE_EPILOGUE_FINALIZE;
OP_DECL_DIRECT_CONV2D_PACK;

OP_DECL_PATCH_EMBEDDING_PACK_3D_V2;
OP_DECL_PACK_DNN;
OP_DECL_UNPACK;
OP_DECL_SHUFFLE_PACK_X4;
SPE_DECLARE_DIRECT_V2(spe_direct_conv2d_v2);
SPE_DECLARE_DIRECT_V2(spe_direct_conv2d_quantize_v2);
OP_DECL_MMT4D_REPACK_QUANTIZE;
OP_DECL_MMT4D_REPACK;
OP_DECL_SPLIT;
OP_DECL_CONCAT_QUANTIZE;
OP_DECL_CONCAT;
OP_DECL_PERMUTE;
OP_DECL_PERMUTE_3D;

OP_DECL_MMT4D_V2(normal);
OP_DECL_MMT4D_QUANTIZE_V2;
OP_DECL_MMT4D_ADD_V2(normal);
OP_DECL_MMT4D_ADD_QUANTIZE_V2;
OP_DECL_PACK_V2;
OP_DECL_PACK_SLIDE_V2;
OP_DECL_IM2COL_PACK_2D_V2;
}  // namespace ime2

using scalar::spe_direct_conv2d_quantize_v2;
using scalar::spe_direct_conv2d_v2;
using scalar::spe_im2col_pack_2d_v2;
using scalar::spe_mmt4d_add_quantize_v2;
using scalar::spe_mmt4d_add_v2;
using scalar::spe_mmt4d_quantize_v2;
using scalar::spe_mmt4d_v2;
using scalar::spe_pack_slide_v2;
using scalar::spe_pack_v2;

}  // namespace mlir::speir::spekernel
