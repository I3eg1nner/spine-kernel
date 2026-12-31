// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "spe_kernel_cxx.h"

#include "common/spe_window_utils.h"
// Reductions. N is always the reduced axis. C indexes the result vector.
// NC reads input[ni][ci], CN reads input[ci][ni]. Kernels accept (c, n).
// The implementation and symbol-retention lists share these instantiations.
#define SPE_REDUCE_NUMERIC_TYPES(M, NS) \
    M(NS, _spe_fp16_)                   \
    M(NS, float)                        \
    M(NS, double)                       \
    M(NS, int8_t)                       \
    M(NS, uint8_t)                      \
    M(NS, int16_t)                      \
    M(NS, uint16_t)                     \
    M(NS, int32_t)                      \
    M(NS, uint32_t)                     \
    M(NS, int64_t)                      \
    M(NS, uint64_t)

#define SPE_REDUCE_QUANTIZE_INSTANCES(M, NS)                             \
    M(NS, mlir::speir::spekernel::spe_reduce_op::ReduceMean, int8_t)     \
    M(NS, mlir::speir::spekernel::spe_reduce_op::ReduceMean, float)      \
    M(NS, mlir::speir::spekernel::spe_reduce_op::ReduceMean, _spe_fp16_) \
    M(NS, mlir::speir::spekernel::spe_reduce_op::ReduceSum, int8_t)

namespace mlir::speir::spekernel::reduce_detail {

using Op = spekernel::spe_reduce_op;
enum class Layout { NC, CN };

template <Op op> inline constexpr bool kIndex    = op == Op::ArgMax || op == Op::ArgMin;
template <Op op> inline constexpr bool kAdditive = op == Op::ReduceSum || op == Op::ReduceMean;

// Bound each FP32 sum of squares. Merge blocks in FP64 so a large first
// square cannot repeatedly round away an entire block of small values.
constexpr int64_t kL2Block = 256;

// Both layouts have contiguous inner elements. Only the row pitch is dynamic.
template <typename T> struct Input {
    const uint8_t * data;
    int64_t         pitch;

    const T * Row(int64_t row) const { return reinterpret_cast<const T *>(data + row * pitch); }

    template <Layout layout> T At(int64_t ci, int64_t ni) const {
        return layout == Layout::NC ? Row(ni)[ci] : Row(ci)[ni];
    }
};

// A signed 128-bit accumulator covers even INT64_MAX copies of UINT64_MAX.
// RVV shares this reference when the exact sum cannot fit in one vector lane.
template <Layout layout, typename T> void IntegerAverage(Input<T> input, T * output, int64_t c, int64_t n) {
    static_assert(std::is_integral_v<T>);
    for (int64_t ci = 0; ci < c; ++ci) {
        __int128 sum = 0;
        for (int64_t ni = 0; ni < n; ++ni) {
            sum += input.template At<layout>(ci, ni);
        }
        output[ci] = static_cast<T>(sum / n);
    }
}

}  // namespace mlir::speir::spekernel::reduce_detail

#define SPE_REDUCE_PAIR(NS, T, O, OP)                                                                         \
    template void mlir::speir::spekernel::NS::spe_reduce_nc<T, O, mlir::speir::spekernel::spe_reduce_op::OP>( \
        MEMREF_ARGDEF_STRIDEN_CXX(T, in, 2), MEMREF_ARGDEF_STRIDEN_CXX(O, out, 2), int64_t, int64_t);         \
    template void mlir::speir::spekernel::NS::spe_reduce_cn<T, O, mlir::speir::spekernel::spe_reduce_op::OP>( \
        MEMREF_ARGDEF_STRIDEN_CXX(T, in, 2), MEMREF_ARGDEF_STRIDEN_CXX(O, out, 2), int64_t, int64_t);

#define SPE_INSTANTIATE_REDUCE_OP(NS, T, OP) SPE_REDUCE_PAIR(NS, T, T, OP)
#define SPE_INSTANTIATE_EXTREMA(NS)                    \
    SPE_REDUCE_PAIR(NS, float, int64_t, ArgMax)        \
    SPE_REDUCE_PAIR(NS, float, int64_t, ArgMin)        \
    SPE_REDUCE_PAIR(NS, _spe_fp16_, int64_t, ArgMax)   \
    SPE_REDUCE_PAIR(NS, _spe_fp16_, int64_t, ArgMin)   \
    SPE_REDUCE_PAIR(NS, int8_t, int64_t, ArgMax)       \
    SPE_REDUCE_PAIR(NS, int8_t, int64_t, ArgMin)       \
    SPE_INSTANTIATE_REDUCE_OP(NS, float, ReduceMinMax) \
    SPE_INSTANTIATE_REDUCE_OP(NS, _spe_fp16_, ReduceMinMax)

#define SPE_INSTANTIATE_REDUCE(NS, T)            \
    SPE_INSTANTIATE_REDUCE_OP(NS, T, ReduceSum)  \
    SPE_INSTANTIATE_REDUCE_OP(NS, T, ReduceMean) \
    SPE_INSTANTIATE_REDUCE_OP(NS, T, ReduceMin)  \
    SPE_INSTANTIATE_REDUCE_OP(NS, T, ReduceMax)

namespace mlir::speir::spekernel::reduce_detail {

template <typename O>
inline QuantizedAverageParams PrepareQuantizedReduction(int64_t n,
                                                        int64_t divisor,
                                                        float   in_scale,
                                                        int32_t in_zero_point,
                                                        float   out_scale) {
    static_assert(std::is_same_v<O, int8_t> || std::is_same_v<O, float> || std::is_same_v<O, _spe_fp16_>);
    assert(n > 0 && n <= std::numeric_limits<int64_t>::max() / 255);
    return PrepareQuantizedAverage(n, divisor, in_scale, in_zero_point, std::is_same_v<O, int8_t> ? out_scale : 1.0f);
}

template <typename O> inline O ConvertQuantizedReduction(int64_t centered_sum, float scale, int32_t out_zero_point) {
    const float normalized = static_cast<float>(centered_sum) * scale;
    if constexpr (std::is_same_v<O, int8_t>) {
        return QuantizeInt8Rne(normalized, out_zero_point);
    } else {
        return static_cast<O>(normalized);
    }
}
}  // namespace mlir::speir::spekernel::reduce_detail

#define SPE_INSTANTIATE_QUANTIZED_REDUCE(NS, OP, O)                                                              \
    template void mlir::speir::spekernel::NS::spe_reduce_quantize_nc<int8_t, O, OP>(                             \
        MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2), MEMREF_ARGDEF_STRIDEN_CXX(O, out, 2), int64_t, int64_t, float, \
        int32_t, float, int32_t);                                                                                \
    template void mlir::speir::spekernel::NS::spe_reduce_quantize_cn<int8_t, O, OP>(                             \
        MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2), MEMREF_ARGDEF_STRIDEN_CXX(O, out, 2), int64_t, int64_t, float, \
        int32_t, float, int32_t);
