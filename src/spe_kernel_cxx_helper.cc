// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "ime1/spe_kernel_helper.h"
#include "ime2/spe_kernel_helper.h"
#include "rvv/spe_kernel_helper.h"
#include "scalar/spe_kernel_helper.h"
#include "spe_kernel_common_inner.h"

namespace mlir::speir::spekernel {
spe_memcpy_function_def get_spe_memcpy_function(const uint64_t march) {
    spe_memcpy_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_memcpy_function(march), memcpy_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_memcpy_function(march), memcpy_scalar);
    return nullptr;
}

spe_fill_n_function_def get_spe_fill_n_function(const uint64_t march, const size_t element_bytes) {
    spe_fill_n_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_fill_n_function(march, element_bytes), fill_n_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_fill_n_function(march, element_bytes), fill_n_scalar);
    return nullptr;
}

spe_memcpy2d_function_def get_spe_memcpy2d_function(const uint64_t march, const size_t element_bytes) {
    spe_memcpy2d_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_memcpy2d_function(march, element_bytes), memcpy2d_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_memcpy2d_function(march, element_bytes), memcpy2d_scalar);
    return nullptr;
}

spe_permute_function_def get_spe_permute_function(const uint64_t march, const size_t element_bytes) {
    spe_permute_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func, ime2::get_spe_permute_function(march, element_bytes), permute_ime2);
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_permute_function(march, element_bytes), permute_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_permute_function(march, element_bytes), permute_scalar);
    return nullptr;
}

spe_permute_3d_function_def get_spe_permute_3d_function(const uint64_t march, const size_t element_bytes) {
    spe_permute_3d_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func, ime2::get_spe_permute_3d_function(march, element_bytes), permute_3d_ime2);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_permute_3d_function(march, element_bytes), permute_3d_scalar);
    return nullptr;
}

spe_im2col_function_def get_spe_im2col_function(const uint64_t march, const size_t element_bytes, const size_t rank) {
    spe_im2col_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_im2col_function(march, element_bytes, rank), im2col_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_im2col_function(march, element_bytes, rank), im2col_scalar);
    return nullptr;
}

spe_patch_embedding_pack_3d_v2_function_def get_spe_patch_embedding_pack_3d_v2_function(
    const uint64_t           march,
    const size_t             in_element_bytes,
    const size_t             out_element_bytes,
    const size_t             mb,
    const size_t             kb,
    const size_t             channels,
    const std::array<int, 2> kernel_shape,
    const std::array<int, 2> dilations) {
    spe_patch_embedding_pack_3d_v2_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func,
                             ime2::get_spe_patch_embedding_pack_3d_v2_function(
                                 march, in_element_bytes, out_element_bytes, mb, kb, channels, kernel_shape, dilations),
                             patch_embedding_pack_3d_v2_ime2);
    GENERIC_FUNC_INSTANCE(func,
                          scalar::get_spe_patch_embedding_pack_3d_v2_function(
                              march, in_element_bytes, out_element_bytes, mb, kb, channels, kernel_shape, dilations),
                          patch_embedding_pack_3d_v2_scalar);
    return nullptr;
}

spe_pack_dnn_32x8_function_def get_spe_pack_dnn_32x8_function(const uint64_t march,
                                                              const size_t   in_element_bytes,
                                                              const size_t   out_element_bytes,
                                                              const size_t   mb,
                                                              const size_t   nb,
                                                              const bool     perm_inner,
                                                              const bool     perm_outer) {
    spe_pack_dnn_32x8_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func,
                             ime2::get_spe_pack_dnn_32x8_function(march, in_element_bytes, out_element_bytes, mb, nb,
                                                                  perm_inner, perm_outer),
                             pack_dnn_32x8);
    return nullptr;
}

spe_unpack_function_def get_spe_unpack_function(const uint64_t march,
                                                const size_t   in_element_bytes,
                                                const size_t   out_element_bytes,
                                                const size_t   mb,
                                                const size_t   nb,
                                                const bool     perm_inner,
                                                const bool     perm_outer) {
    spe_unpack_function_def func;
    RISCV_IME2_FUNC_INSTANCE(
        func, ime2::get_spe_unpack_function(march, in_element_bytes, out_element_bytes, mb, nb, perm_inner, perm_outer),
        unpack_ime2);
    GENERIC_FUNC_INSTANCE(
        func,
        scalar::get_spe_unpack_function(march, in_element_bytes, out_element_bytes, mb, nb, perm_inner, perm_outer),
        unpack_scalar);
    return nullptr;
}

spe_repack_function_def get_spe_repack_function(const uint64_t march,
                                                const size_t   in_out_element_bytes,
                                                const size_t   mb,
                                                const size_t   nb) {
    spe_pack_function_def func;
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_repack_function(march, in_out_element_bytes, mb, nb), repack_rvv);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_repack_function(march, in_out_element_bytes, mb, nb), repack_scalar);
    return nullptr;
}

spe_shuffle_pack_x4_function_def get_spe_shuffle_pack_x4_function(const uint64_t march,
                                                                  const size_t   nb,
                                                                  const size_t   kb) {
    spe_shuffle_pack_x4_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func, ime2::get_spe_shuffle_pack_x4_function(march, nb, kb), shuffle_pack_x4_ime2);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_shuffle_pack_x4_function(march, nb, kb), shuffle_pack_x4_scalar);
    return nullptr;
}

spe_direct_conv2d_function_def get_spe_direct_conv2d_function_v2(uint64_t                   march,
                                                                 std::type_index            operands,
                                                                 int                        slide_h,
                                                                 const std::array<int, 2> & kernel_shape,
                                                                 const std::array<int, 2> & strides,
                                                                 const std::array<int, 2> & dilations,
                                                                 size_t                     epilogue) {
    spe_direct_conv2d_function_def func;
    RISCV_IME2_FUNC_INSTANCE(
        func,
        ime2::get_spe_direct_conv2d_function_v2(march, operands, slide_h, kernel_shape, strides, dilations, epilogue),
        spe_direct_conv2d_function_v2_ime2);
    GENERIC_FUNC_INSTANCE(
        func,
        scalar::get_spe_direct_conv2d_function_v2(march, operands, slide_h, kernel_shape, strides, dilations, epilogue),
        spe_direct_conv2d_function_v2_scalar);
    return nullptr;
}

spe_direct_conv2d_function_def get_spe_direct_conv2d_quantize_function_v2(uint64_t                   march,
                                                                          std::type_index            operands,
                                                                          int                        slide_h,
                                                                          const std::array<int, 2> & kernel_shape,
                                                                          const std::array<int, 2> & strides,
                                                                          const std::array<int, 2> & dilations,
                                                                          size_t                     epilogue) {
    spe_direct_conv2d_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func,
                             ime2::get_spe_direct_conv2d_quantize_function_v2(march, operands, slide_h, kernel_shape,
                                                                              strides, dilations, epilogue),
                             spe_direct_conv2d_quantize_function_v2_ime2);
    RISCV_IME1_FUNC_INSTANCE(func,
                             ime1::get_spe_direct_conv2d_quantize_function_v2(march, operands, slide_h, kernel_shape,
                                                                              strides, dilations, epilogue),
                             spe_direct_conv2d_quantize_function_v2_ime1);
    GENERIC_FUNC_INSTANCE(func,
                          scalar::get_spe_direct_conv2d_quantize_function_v2(march, operands, slide_h, kernel_shape,
                                                                             strides, dilations, epilogue),
                          spe_direct_conv2d_quantize_function_v2_scalar);
    return nullptr;
}

spe_mmt4d_repack_quantize_function_def get_spe_mmt4d_repack_quantize_function(const uint64_t         march,
                                                                              const std::type_info & lhs_type,
                                                                              const std::type_info & rhs_type,
                                                                              const std::type_info & out_type,
                                                                              std::array<int, 3>     kernel_block,
                                                                              size_t                 epilogue_type) {
    spe_mmt4d_repack_quantize_function_def func;
    RISCV_IME2_FUNC_INSTANCE(
        func,
        ime2::get_spe_mmt4d_repack_quantize_function(march, lhs_type, rhs_type, out_type, kernel_block, epilogue_type),
        mmt4d_repack_quantize_ime2);
    GENERIC_FUNC_INSTANCE(func,
                          scalar::get_spe_mmt4d_repack_quantize_function(march, lhs_type, rhs_type, out_type,
                                                                         kernel_block, epilogue_type),
                          mmt4d_repack_quantize_scalar);
    return nullptr;
}

spe_mmt4d_repack_function_def get_spe_mmt4d_repack_function(const uint64_t         march,
                                                            const std::type_info & lhs_type,
                                                            const std::type_info & rhs_type,
                                                            const std::type_info & out_type,
                                                            std::array<int, 3>     kernel_block,
                                                            size_t                 epilogue_type) {
    spe_mmt4d_repack_function_def func;
    RISCV_IME2_FUNC_INSTANCE(
        func, ime2::get_spe_mmt4d_repack_function(march, lhs_type, rhs_type, out_type, kernel_block, epilogue_type),
        mmt4d_repack_ime2);
    GENERIC_FUNC_INSTANCE(
        func, scalar::get_spe_mmt4d_repack_function(march, lhs_type, rhs_type, out_type, kernel_block, epilogue_type),
        mmt4d_repack_scalar);
    return nullptr;
}

spe_split_function_def get_spe_split_function(const uint64_t march, const size_t element_bytes) {
    spe_split_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func, ime2::get_spe_split_function(march, element_bytes), split_ime2);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_split_function(march, element_bytes), split_scalar);
    return nullptr;
}

spe_concat_quantize_function_def get_spe_concat_quantize_function(const uint64_t march, const size_t element_bytes) {
    spe_concat_quantize_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func, ime2::get_spe_concat_quantize_function(march, element_bytes), concat_quantize_ime2);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_concat_quantize_function(march, element_bytes), concat_quantize_scalar);
    return nullptr;
}

spe_concat_function_def get_spe_concat_function(const uint64_t march, const size_t element_bytes) {
    spe_concat_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func, ime2::get_spe_concat_function(march, element_bytes), concat_ime2);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_concat_function(march, element_bytes), concat_scalar);
    return nullptr;
}

spe_pad_function_def get_spe_pad_function(const uint64_t march, const size_t element_bytes, const SpinePadMode mode) {
    spe_pad_function_def func;
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_pad_function(march, element_bytes, mode), pad_scalar);
    return nullptr;
}

// V2 kernel factories.
spe_mmt4d_function_def get_spe_mmt4d_function_v2(uint64_t march, std::type_index operands, size_t epilogue) {
    spe_mmt4d_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func, ime2::get_spe_mmt4d_function_v2(march, operands, epilogue), spe_mmt4d_ime2_v2);
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_mmt4d_function_v2(march, operands, epilogue), spe_mmt4d_rvv_v2);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_mmt4d_function_v2(march, operands, epilogue), spe_mmt4d_scalar_v2);
    return nullptr;
}

spe_mmt4d_quantize_function_def get_spe_mmt4d_quantize_function_v2(uint64_t        march,
                                                                   std::type_index operands,
                                                                   size_t          epilogue) {
    spe_mmt4d_quantize_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func, ime2::get_spe_mmt4d_quantize_function_v2(march, operands, epilogue),
                             spe_mmt4d_quantize_ime2_v2);
    RISCV_IME1_FUNC_INSTANCE(func, ime1::get_spe_mmt4d_quantize_function_v2(march, operands, epilogue),
                             spe_mmt4d_quantize_ime1_v2);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_mmt4d_quantize_function_v2(march, operands, epilogue),
                          spe_mmt4d_quantize_scalar_v2);
    return nullptr;
}

spe_mmt4d_add_function_def get_spe_mmt4d_add_function_v2(uint64_t march, std::type_index operands, size_t epilogue) {
    spe_mmt4d_add_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func, ime2::get_spe_mmt4d_add_function_v2(march, operands, epilogue),
                             spe_mmt4d_add_ime2_v2);
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_mmt4d_add_function_v2(march, operands, epilogue), spe_mmt4d_add_rvv_v2);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_mmt4d_add_function_v2(march, operands, epilogue),
                          spe_mmt4d_add_scalar_v2);
    return nullptr;
}

spe_mmt4d_add_quantize_function_def get_spe_mmt4d_add_quantize_function_v2(uint64_t        march,
                                                                           std::type_index operands,
                                                                           size_t          epilogue) {
    spe_mmt4d_add_quantize_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func, ime2::get_spe_mmt4d_add_quantize_function_v2(march, operands, epilogue),
                             spe_mmt4d_add_quantize_ime2_v2);
    RISCV_IME1_FUNC_INSTANCE(func, ime1::get_spe_mmt4d_add_quantize_function_v2(march, operands, epilogue),
                             spe_mmt4d_add_quantize_ime1_v2);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_mmt4d_add_quantize_function_v2(march, operands, epilogue),
                          spe_mmt4d_add_quantize_scalar_v2);
    return nullptr;
}

spe_pack_function_def get_spe_pack_function_v2(uint64_t march, std::type_index layout) {
    spe_pack_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func, ime2::get_spe_pack_function_v2(march, layout), pack_ime2_v2);
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_pack_function_v2(march, layout), pack_rvv_v2);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_pack_function_v2(march, layout), pack_scalar_v2);
    return nullptr;
}

spe_pack_slide_function_def get_spe_pack_slide_function_v2(uint64_t march, std::type_index layout) {
    spe_pack_slide_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func, ime2::get_spe_pack_slide_function_v2(march, layout), slide_ime2_v2);
    RISCV_RVV_FUNC_INSTANCE(func, rvv::get_spe_pack_slide_function_v2(march, layout), slide_rvv_v2);
    GENERIC_FUNC_INSTANCE(func, scalar::get_spe_pack_slide_function_v2(march, layout), slide_scalar_v2);
    return nullptr;
}

spe_im2col_pack_2d_function_def get_spe_im2col_pack_2d_function_v2(uint64_t                   march,
                                                                   std::type_index            layout,
                                                                   const std::array<int, 2> & kernel_shape,
                                                                   const std::array<int, 2> & strides,
                                                                   const std::array<int, 2> & dilations) {
    spe_im2col_pack_2d_function_def func;
    RISCV_IME2_FUNC_INSTANCE(func,
                             ime2::get_spe_im2col_pack_2d_function_v2(march, layout, kernel_shape, strides, dilations),
                             im2col_ime2_v2);
    RISCV_RVV_FUNC_INSTANCE(
        func, rvv::get_spe_im2col_pack_2d_function_v2(march, layout, kernel_shape, strides, dilations), im2col_rvv_v2);
    GENERIC_FUNC_INSTANCE(func,
                          scalar::get_spe_im2col_pack_2d_function_v2(march, layout, kernel_shape, strides, dilations),
                          im2col_scalar_v2);
    return nullptr;
}

}  // namespace mlir::speir::spekernel
