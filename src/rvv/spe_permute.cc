// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_permute_inner_kernel.h"
#include "spe_permute_narrow_inner_kernel.h"

#include <type_traits>

namespace mlir::speir::spekernel::rvv {

template <size_t element_bytes, bool long_vlen>
SPINE_FORCE_INLINE void _spe_permute_impl(       //
    MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, in, 2),   //
    MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 2),  //
    STATIC_RANGE_ARGS(in_size, 2),
    void * cache_buffer) {
    size_t in_size_0 = in_size[0];
    size_t in_size_1 = in_size[1];

    size_t in_stride_0 = in_stride[0];
    size_t in_stride_1 = in_stride[1];

    size_t out_stride_0 = out_stride[0];
    size_t out_stride_1 = out_stride[1];

    auto * in_ptr  = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<uint8_t *>(out) + out_offset;
    if (in_size_1 <= 16) {
        using elem_t =
            std::conditional_t<element_bytes == 1, uint8_t,
                               std::conditional_t<element_bytes == 2, uint16_t,
                                                  std::conditional_t<element_bytes == 4, uint32_t, uint64_t>>>;
        if (auto kernel = _spe_permute_select<elem_t, long_vlen>(in_size_0, in_size_1, in_stride_0)) {
            return kernel(in_ptr, in_size_0, in_size_1, in_stride_0, out_ptr, out_stride_0);
        }
    }

    if constexpr (sizeof(int8_t) == element_bytes) {
        _spe_permute_x8(in_ptr, in_size_0, in_size_1, in_stride_0, out_ptr, out_stride_0);

    } else if constexpr (sizeof(int16_t) == element_bytes) {
        _spe_permute_x16(in_ptr, in_size_0, in_size_1, in_stride_0, out_ptr, out_stride_0);

    } else if constexpr (sizeof(int32_t) == element_bytes) {
        _spe_permute_x32(in_ptr, in_size_0, in_size_1, in_stride_0, out_ptr, out_stride_0);

    } else if constexpr (sizeof(int64_t) == element_bytes) {
        _spe_permute_x64(in_ptr, in_size_0, in_size_1, in_stride_0, out_ptr, out_stride_0);
    }
}

template <size_t element_bytes>
void spe_permute(MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, in, 2),
                 MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 2),
                 STATIC_RANGE_ARGS(in_size, 2),
                 void * cache_buffer) {
    _spe_permute_impl<element_bytes, false>(in, in_offset, in_stride, out, out_offset, out_stride, in_size,
                                            cache_buffer);
}

// For VLEN >= 1024. Also the fallback of the IME2 kernels.
template <size_t element_bytes>
void spe_permute_long_vlen(MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, in, 2),
                           MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 2),
                           STATIC_RANGE_ARGS(in_size, 2),
                           void * cache_buffer) {
    _spe_permute_impl<element_bytes, true>(in, in_offset, in_stride, out, out_offset, out_stride, in_size,
                                           cache_buffer);
}

spe_permute_function_def get_spe_permute_function(const uint64_t march, const size_t element_bytes) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<std::tuple<size_t, spe_permute_function_def>> short_vlen_table = {
            { { 1UL, spe_permute<1UL> },
             { 2UL, spe_permute<2UL> },
             { 4UL, spe_permute<4UL> },
             { 8UL, spe_permute<8UL> } }
        };
        static const std::vector<std::tuple<size_t, spe_permute_function_def>> long_vlen_table = {
            { { 1UL, spe_permute_long_vlen<1UL> },
             { 2UL, spe_permute_long_vlen<2UL> },
             { 4UL, spe_permute_long_vlen<4UL> },
             { 8UL, spe_permute_long_vlen<8UL> } }
        };
        const auto & func_table = arch_info.fields.vector_info >= 128 ? long_vlen_table : short_vlen_table;
        for (const auto & [data_type_bytes, func] : func_table) {
            if (element_bytes == data_type_bytes) {
                return func;
            }
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::rvv
