// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "spe_kernel_data_types.h"
#include <cstddef>
#include <cstdint>
#include <riscv_vector.h>
#include <type_traits>

namespace mlir::speir::spekernel::rvv::normalization_detail {
template <typename T, bool contiguous>
inline vfloat32m4_t LoadChannels(const int8_t * base, int64_t index, int64_t stride, size_t vl) {
    const auto * source = base + index * stride;
    if constexpr (std::is_same_v<T, float>) {
        if constexpr (contiguous) {
            return __riscv_vle32_v_f32m4(reinterpret_cast<const float *>(source), vl);
        } else {
            return __riscv_vlse32_v_f32m4(reinterpret_cast<const float *>(source), stride, vl);
        }
    } else {
        vfloat16m2_t values;
        if constexpr (contiguous) {
            values = __riscv_vle16_v_f16m2(reinterpret_cast<const _spe_fp16_ *>(source), vl);
        } else {
            values = __riscv_vlse16_v_f16m2(reinterpret_cast<const _spe_fp16_ *>(source), stride, vl);
        }
        return __riscv_vfwcvt_f_f_v_f32m4(values, vl);
    }
}

template <typename T, bool contiguous>
inline void StoreChannels(int8_t * base, int64_t index, int64_t stride, vfloat32m4_t values, size_t vl) {
    auto * destination = base + index * stride;
    if constexpr (std::is_same_v<T, float>) {
        if constexpr (contiguous) {
            __riscv_vse32_v_f32m4(reinterpret_cast<float *>(destination), values, vl);
        } else {
            __riscv_vsse32_v_f32m4(reinterpret_cast<float *>(destination), stride, values, vl);
        }
    } else {
        const auto narrowed = __riscv_vfncvt_f_f_w_f16m2(values, vl);
        if constexpr (contiguous) {
            __riscv_vse16_v_f16m2(reinterpret_cast<_spe_fp16_ *>(destination), narrowed, vl);
        } else {
            __riscv_vsse16_v_f16m2(reinterpret_cast<_spe_fp16_ *>(destination), stride, narrowed, vl);
        }
    }
}

inline float ReduceSum(vfloat32m4_t accumulator) {
    const auto zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m4_f32m1(accumulator, zero, __riscv_vsetvlmax_e32m4()));
}

template <typename T> inline vfloat32m4_t RoundChannels(vfloat32m4_t values, size_t vl) {
    if constexpr (sizeof(T) == 2) {
        return __riscv_vfwcvt_f_f_v_f32m4(__riscv_vfncvt_f_f_w_f16m2(values, vl), vl);
    } else {
        return values;
    }
}

}  // namespace mlir::speir::spekernel::rvv::normalization_detail
