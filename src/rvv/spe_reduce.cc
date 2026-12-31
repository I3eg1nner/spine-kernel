// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_reduce_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

template <typename in_type, typename out_type, spekernel::spe_reduce_op op>
void spe_reduce_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                   MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                   int64_t c,
                   int64_t n) {
    static_assert(std::is_same_v<out_type, std::conditional_t<kIndex<op>, int64_t, in_type>>);
    assert(c > 0 && n > 0);
    assert(in_stride[1] == sizeof(in_type));
    assert(out_stride[0] == (op == Op::ReduceMinMax ? 2 : 1) * sizeof(out_type));
    assert(op != Op::ReduceMinMax || out_stride[1] == sizeof(out_type));
    const reduce_detail::Input<in_type> input{ static_cast<const uint8_t *>(in) + in_offset, in_stride[0] };
    auto *                              output = reinterpret_cast<out_type *>(static_cast<uint8_t *>(out) + out_offset);
    if (c == 1 && in_stride[0] == sizeof(in_type)) {
        return Reduce<op, reduce_detail::Layout::CN>(input, output, c, n);
    }
    Reduce<op, reduce_detail::Layout::NC>(input, output, c, n);
}

template <typename in_type, typename out_type, spekernel::spe_reduce_op op>
void spe_reduce_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                   MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                   int64_t c,
                   int64_t n) {
    static_assert(std::is_same_v<out_type, std::conditional_t<kIndex<op>, int64_t, in_type>>);
    assert(c > 0 && n > 0);
    assert(in_stride[1] == sizeof(in_type));
    assert(out_stride[0] == (op == Op::ReduceMinMax ? 2 : 1) * sizeof(out_type));
    assert(op != Op::ReduceMinMax || out_stride[1] == sizeof(out_type));
    const reduce_detail::Input<in_type> input{ static_cast<const uint8_t *>(in) + in_offset, in_stride[0] };
    auto *                              output = reinterpret_cast<out_type *>(static_cast<uint8_t *>(out) + out_offset);
    Reduce<op, reduce_detail::Layout::CN>(input, output, c, n);
}

}  // namespace mlir::speir::spekernel::rvv

SPE_REDUCE_NUMERIC_TYPES(SPE_INSTANTIATE_REDUCE, rvv)
SPE_INSTANTIATE_REDUCE_OP(rvv, float, ReduceL2)
SPE_INSTANTIATE_REDUCE_OP(rvv, _spe_fp16_, ReduceL2)

SPE_INSTANTIATE_EXTREMA(rvv)
