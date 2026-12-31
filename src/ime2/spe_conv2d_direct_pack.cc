// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_common_inner_v2.h"
#include <riscv_vector.h>

namespace mlir::speir::spekernel::ime2 {

template <class Dst>
void spe_direct_conv2d_pack(const typename Dst::raw_elem_t * data_im,
                            Dst                              dst,
                            std::array<int64_t, 2>           i_size,
                            std::array<int64_t, 2>           i_stride,
                            std::array<int64_t, 2>           o_start,
                            std::array<int64_t, 3>           o_size,
                            int64_t                          pad_t,
                            int64_t                          pad_l,
                            int64_t                          input_channels,
                            const typename Dst::raw_elem_t * pad) {
    // The underlying INT8 pack kernels use fixed-width register groups.
    // Direct calls bypass the V2 factory's vector_info check.
    if (__riscv_vlenb() != 128) {
        return scalar::spe_direct_conv2d_pack(data_im, dst, i_size, i_stride, o_start, o_size, pad_t, pad_l,
                                              input_channels, pad);
    }
    using T = typename Dst::raw_elem_t;
    detail::PackDirectConvRows<ConstPackedPtr<T, Tile2D<1, 1>>, Dst, spekernel::ime2::spe_pack_v2,
                               spekernel::ime2::spe_pack_slide_v2, spekernel::rvv::spe_fill_n<sizeof(T)>>(
        data_im, dst.data(), i_size, i_stride, o_start, o_size, pad_t, pad_l, input_channels, pad);
}

template decltype(spe_direct_conv2d_pack<PackedPtr<_spe_fp16_, Tile2D<16, 8>>>)
    spe_direct_conv2d_pack<PackedPtr<_spe_fp16_, Tile2D<16, 8>>>;
template decltype(spe_direct_conv2d_pack<PackedPtr<int8_t, Tile2D<16, 16>>>)
    spe_direct_conv2d_pack<PackedPtr<int8_t, Tile2D<16, 16>>>;

}  // namespace mlir::speir::spekernel::ime2
