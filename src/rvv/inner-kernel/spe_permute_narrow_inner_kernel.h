// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_helper.h"

#include <riscv_vector.h>

#include <algorithm>
#include <array>

namespace mlir::speir::spekernel::rvv {

// Narrow inputs (few columns, many rows, e.g. HWC -> CHW with C = 3).
//
// _spe_permute_x* vectorizes along the columns, so its vector length is capped by in_size_1 and a
// 3-column input runs with vl = 3. The helpers below vectorize along the rows instead: a segment load
// splits up to four columns into registers, and each one is written to its output row by a unit-stride store.
#define SPE_PERMUTE_STORE(BITS, NF, I)                                                            \
    __riscv_vse##BITS##_v_u##BITS##m1(reinterpret_cast<uint##BITS##_t *>(dst + (I) * out_stride), \
                                      __riscv_vget_v_u##BITS##m1x##NF##_u##BITS##m1(v, I), vl)

#define SPE_PERMUTE_LOAD(BITS, NF)                                                                         \
    const vuint##BITS##m1x##NF##_t v = packed ? __riscv_vlseg##NF##e##BITS##_v_u##BITS##m1x##NF(src, vl) : \
                                                __riscv_vlsseg##NF##e##BITS##_v_u##BITS##m1x##NF(src, in_stride, vl)

#define SPE_PERMUTE_NARROW(BITS)                                                                                   \
    SPINE_FORCE_INLINE void _spe_permute_narrow(uint##BITS##_t, const uint8_t * in, int64_t rows, int64_t cols,    \
                                                int64_t in_stride, uint8_t * out, int64_t out_stride) {            \
        constexpr int64_t elem_bytes = sizeof(uint##BITS##_t);                                                     \
        for (int64_t n = 0; n < cols; n += 4) {                                                                    \
            const int64_t nf     = std::min<int64_t>(cols - n, 4);                                                 \
            const bool    packed = in_stride == nf * elem_bytes;                                                   \
            size_t        vl     = 0;                                                                              \
            for (int64_t m = 0; m < rows; m += vl) {                                                               \
                const auto * src = reinterpret_cast<const uint##BITS##_t *>(in + m * in_stride + n * elem_bytes);  \
                uint8_t *    dst = out + n * out_stride + m * elem_bytes;                                          \
                vl               = __riscv_vsetvl_e##BITS##m1(rows - m);                                           \
                if (nf == 4) {                                                                                     \
                    SPE_PERMUTE_LOAD(BITS, 4);                                                                     \
                    SPE_PERMUTE_STORE(BITS, 4, 0);                                                                 \
                    SPE_PERMUTE_STORE(BITS, 4, 1);                                                                 \
                    SPE_PERMUTE_STORE(BITS, 4, 2);                                                                 \
                    SPE_PERMUTE_STORE(BITS, 4, 3);                                                                 \
                } else if (nf == 3) {                                                                              \
                    SPE_PERMUTE_LOAD(BITS, 3);                                                                     \
                    SPE_PERMUTE_STORE(BITS, 3, 0);                                                                 \
                    SPE_PERMUTE_STORE(BITS, 3, 1);                                                                 \
                    SPE_PERMUTE_STORE(BITS, 3, 2);                                                                 \
                } else if (nf == 2) {                                                                              \
                    SPE_PERMUTE_LOAD(BITS, 2);                                                                     \
                    SPE_PERMUTE_STORE(BITS, 2, 0);                                                                 \
                    SPE_PERMUTE_STORE(BITS, 2, 1);                                                                 \
                } else {                                                                                           \
                    __riscv_vse##BITS##_v_u##BITS##m1(reinterpret_cast<uint##BITS##_t *>(dst),                     \
                                                      __riscv_vlse##BITS##_v_u##BITS##m1(src, in_stride, vl), vl); \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
    }

SPE_PERMUTE_NARROW(8)
SPE_PERMUTE_NARROW(16)
SPE_PERMUTE_NARROW(32)
SPE_PERMUTE_NARROW(64)

#undef SPE_PERMUTE_NARROW
#undef SPE_PERMUTE_LOAD
#undef SPE_PERMUTE_STORE

// Packed inputs (in_stride == cols * element size). Segment loads are slow on A100, so these load the
// interleaved columns with plain unit-stride loads and separate them inside registers.

// 1 column: the transpose is a copy.
SPINE_FORCE_INLINE void _spe_permute_packed_1(const uint8_t * in, int64_t bytes, uint8_t * out) {
    for (int64_t i = 0; i < bytes;) {
        const size_t vl = __riscv_vsetvl_e8m8(bytes - i);
        __riscv_vse8_v_u8m8(out + i, __riscv_vle8_v_u8m8(in + i, vl), vl);
        i += vl;
    }
}

// 2 and 4 columns: read pairs of elements as one element of twice the width, narrow out each half.
#define SPE_PERMUTE_PACKED_2_4(BITS, WIDE)                                                                             \
    SPINE_FORCE_INLINE void _spe_permute_packed_2(const uint##BITS##_t * in, int64_t rows, uint8_t * out,              \
                                                  int64_t out_stride) {                                                \
        auto * out0 = reinterpret_cast<uint##BITS##_t *>(out);                                                         \
        auto * out1 = reinterpret_cast<uint##BITS##_t *>(out + out_stride);                                            \
        for (int64_t m = 0; m < rows;) {                                                                               \
            const size_t vl = __riscv_vsetvl_e##BITS##m1(rows - m);                                                    \
            const auto   v =                                                                                           \
                __riscv_vreinterpret_v_u##BITS##m2_u##WIDE##m2(__riscv_vle##BITS##_v_u##BITS##m2(in + 2 * m, 2 * vl)); \
            __riscv_vse##BITS##_v_u##BITS##m1(out0 + m, __riscv_vnsrl_wx_u##BITS##m1(v, 0, vl), vl);                   \
            __riscv_vse##BITS##_v_u##BITS##m1(out1 + m, __riscv_vnsrl_wx_u##BITS##m1(v, BITS, vl), vl);                \
            m += vl;                                                                                                   \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    SPINE_FORCE_INLINE void _spe_permute_packed_4(const uint##BITS##_t * in, int64_t rows, uint8_t * out,              \
                                                  int64_t out_stride) {                                                \
        auto * out0 = reinterpret_cast<uint##BITS##_t *>(out);                                                         \
        auto * out1 = reinterpret_cast<uint##BITS##_t *>(out + out_stride);                                            \
        auto * out2 = reinterpret_cast<uint##BITS##_t *>(out + 2 * out_stride);                                        \
        auto * out3 = reinterpret_cast<uint##BITS##_t *>(out + 3 * out_stride);                                        \
        for (int64_t m = 0; m < rows;) {                                                                               \
            const size_t vl = __riscv_vsetvl_e##BITS##m1(rows - m);                                                    \
            const auto   v =                                                                                           \
                __riscv_vreinterpret_v_u##BITS##m4_u##WIDE##m4(__riscv_vle##BITS##_v_u##BITS##m4(in + 4 * m, 4 * vl)); \
            const auto v02 =                                                                                           \
                __riscv_vreinterpret_v_u##BITS##m2_u##WIDE##m2(__riscv_vnsrl_wx_u##BITS##m2(v, 0, 2 * vl));            \
            const auto v13 =                                                                                           \
                __riscv_vreinterpret_v_u##BITS##m2_u##WIDE##m2(__riscv_vnsrl_wx_u##BITS##m2(v, BITS, 2 * vl));         \
            __riscv_vse##BITS##_v_u##BITS##m1(out0 + m, __riscv_vnsrl_wx_u##BITS##m1(v02, 0, vl), vl);                 \
            __riscv_vse##BITS##_v_u##BITS##m1(out1 + m, __riscv_vnsrl_wx_u##BITS##m1(v13, 0, vl), vl);                 \
            __riscv_vse##BITS##_v_u##BITS##m1(out2 + m, __riscv_vnsrl_wx_u##BITS##m1(v02, BITS, vl), vl);              \
            __riscv_vse##BITS##_v_u##BITS##m1(out3 + m, __riscv_vnsrl_wx_u##BITS##m1(v13, BITS, vl), vl);              \
            m += vl;                                                                                                   \
        }                                                                                                              \
    }

SPE_PERMUTE_PACKED_2_4(8, 16)
SPE_PERMUTE_PACKED_2_4(16, 32)
SPE_PERMUTE_PACKED_2_4(32, 64)

#undef SPE_PERMUTE_PACKED_2_4

// Bit q is set when q % 3 == 0, 1 or 2, reading from byte offset 0, 1 or 2.
inline constexpr int64_t kSpePermuteMod3MaxVl = 512;
inline constexpr auto    kSpePermuteMod3Mask  = [] {
    std::array<uint8_t, kSpePermuteMod3MaxVl / 8 + 2> mask{};
    for (size_t i = 0; i < mask.size(); ++i) {
        mask[i] = i % 3 == 0 ? 0x49 : (i % 3 == 1 ? 0x92 : 0x24);
    }
    return mask;
}();

// 3 columns: three registers hold vl rows. As vl is a power of two, 3 * i + j (mod vl) visits every lane
// once, so column j can be merged from the three registers first and then put in order by a single gather.
// Rows that do not fill a register are copied by scalar code.
#define SPE_PERMUTE_PACKED_3(BITS)                                                                                 \
    SPINE_FORCE_INLINE void _spe_permute_packed_3(const uint##BITS##_t * in, int64_t rows, uint8_t * out,          \
                                                  int64_t out_stride) {                                            \
        auto *        out0 = reinterpret_cast<uint##BITS##_t *>(out);                                              \
        auto *        out1 = reinterpret_cast<uint##BITS##_t *>(out + out_stride);                                 \
        auto *        out2 = reinterpret_cast<uint##BITS##_t *>(out + 2 * out_stride);                             \
        const int64_t vl   = std::min<int64_t>(__riscv_vsetvlmax_e##BITS##m1(), kSpePermuteMod3MaxVl);             \
        int64_t       m    = 0;                                                                                    \
        if (rows >= vl) {                                                                                          \
            const auto    id   = __riscv_vid_v_u##BITS##m1(vl);                                                    \
            const auto    id3  = __riscv_vmul_vx_u##BITS##m1(id, 3, vl);                                           \
            const auto    idx0 = __riscv_vand_vx_u##BITS##m1(id3, vl - 1, vl);                                     \
            const auto    idx1 = __riscv_vand_vx_u##BITS##m1(__riscv_vadd_vx_u##BITS##m1(id3, 1, vl), vl - 1, vl); \
            const auto    idx2 = __riscv_vand_vx_u##BITS##m1(__riscv_vadd_vx_u##BITS##m1(id3, 2, vl), vl - 1, vl); \
            /* Column j is in register k at lanes q with (q + k * vl) % 3 == j. */                                 \
            const int64_t r    = vl % 3;                                                                           \
            const auto    b0   = __riscv_vlm_v_b##BITS(kSpePermuteMod3Mask.data() + (3 - r) % 3, vl);              \
            const auto    b1   = __riscv_vlm_v_b##BITS(kSpePermuteMod3Mask.data() + (4 - r) % 3, vl);              \
            const auto    b2   = __riscv_vlm_v_b##BITS(kSpePermuteMod3Mask.data() + (5 - r) % 3, vl);              \
            const auto &  c0   = r == 1 ? b2 : b1;                                                                 \
            const auto &  c1   = r == 1 ? b0 : b2;                                                                 \
            const auto &  c2   = r == 1 ? b1 : b0;                                                                 \
            for (; m + vl <= rows; m += vl) {                                                                      \
                const auto a = __riscv_vle##BITS##_v_u##BITS##m1(in + 3 * m, vl);                                  \
                const auto b = __riscv_vle##BITS##_v_u##BITS##m1(in + 3 * m + vl, vl);                             \
                const auto c = __riscv_vle##BITS##_v_u##BITS##m1(in + 3 * m + 2 * vl, vl);                         \
                const auto v0 =                                                                                    \
                    __riscv_vmerge_vvm_u##BITS##m1(__riscv_vmerge_vvm_u##BITS##m1(a, b, b0, vl), c, c0, vl);       \
                const auto v1 =                                                                                    \
                    __riscv_vmerge_vvm_u##BITS##m1(__riscv_vmerge_vvm_u##BITS##m1(a, b, b1, vl), c, c1, vl);       \
                const auto v2 =                                                                                    \
                    __riscv_vmerge_vvm_u##BITS##m1(__riscv_vmerge_vvm_u##BITS##m1(a, b, b2, vl), c, c2, vl);       \
                __riscv_vse##BITS##_v_u##BITS##m1(out0 + m, __riscv_vrgather_vv_u##BITS##m1(v0, idx0, vl), vl);    \
                __riscv_vse##BITS##_v_u##BITS##m1(out1 + m, __riscv_vrgather_vv_u##BITS##m1(v1, idx1, vl), vl);    \
                __riscv_vse##BITS##_v_u##BITS##m1(out2 + m, __riscv_vrgather_vv_u##BITS##m1(v2, idx2, vl), vl);    \
            }                                                                                                      \
        }                                                                                                          \
        for (; m < rows; ++m) {                                                                                    \
            out0[m] = in[3 * m];                                                                                   \
            out1[m] = in[3 * m + 1];                                                                               \
            out2[m] = in[3 * m + 2];                                                                               \
        }                                                                                                          \
    }

SPE_PERMUTE_PACKED_3(16)
SPE_PERMUTE_PACKED_3(32)
SPE_PERMUTE_PACKED_3(64)

#undef SPE_PERMUTE_PACKED_3

// Fewer than 8 rows: too little work to pay for vector start-up. Inlined, because a call costs as much as the copy.
template <typename T>
SPINE_FORCE_INLINE void _spe_permute_scalar(const uint8_t * in,
                                            int64_t         rows,
                                            int64_t         cols,
                                            int64_t         in_stride,
                                            uint8_t *       out,
                                            int64_t         out_stride) {
    for (int64_t m = 0; m < rows; ++m) {
        const auto * src = reinterpret_cast<const T *>(in + m * in_stride);
        for (int64_t n = 0; n < cols; ++n) {
            reinterpret_cast<T *>(out + n * out_stride)[m] = src[n];
        }
    }
}

// The kernels below are kept out of line so that their stack frames do not slow down the other shapes.
#define SPE_PERMUTE_NOINLINE __attribute__((noinline))

template <typename T>
SPE_PERMUTE_NOINLINE void _spe_permute_segment(const uint8_t * in,
                                               int64_t         rows,
                                               int64_t         cols,
                                               int64_t         in_stride,
                                               uint8_t *       out,
                                               int64_t         out_stride) {
    _spe_permute_narrow(T{}, in, rows, cols, in_stride, out, out_stride);
}

template <typename T>
SPE_PERMUTE_NOINLINE void _spe_permute_packed(const uint8_t * in,
                                              int64_t         rows,
                                              int64_t         cols,
                                              int64_t,
                                              uint8_t * out,
                                              int64_t   out_stride) {
    const auto * src = reinterpret_cast<const T *>(in);
    if (cols == 1) {
        _spe_permute_packed_1(in, rows * int64_t(sizeof(T)), out);
        return;
    }
    if constexpr (sizeof(T) > 1) {
        if (cols == 3) {
            _spe_permute_packed_3(src, rows, out, out_stride);
            return;
        }
    }
    if constexpr (sizeof(T) < 8) {
        if (cols == 2) {
            _spe_permute_packed_2(src, rows, out, out_stride);
        } else {
            _spe_permute_packed_4(src, rows, out, out_stride);
        }
    }
}

// Transposes inputs with up to 16 columns, or returns false to use _spe_permute_x*. The limits were measured on
// K3 X100 (VLEN 256) and A100 (long_vlen, VLEN 1024), with data in and out of cache.
template <typename T, bool long_vlen>
SPINE_FORCE_INLINE bool _spe_permute_few_cols(const uint8_t * in,
                                              int64_t         rows,
                                              int64_t         cols,
                                              int64_t         in_stride,
                                              uint8_t *       out,
                                              int64_t         out_stride) {
    constexpr int64_t bytes        = sizeof(T);
    constexpr int64_t scalar_cols  = long_vlen ? (bytes == 8 ? 4 : 16) : (bytes <= 2 ? 8 : (bytes == 4 ? 3 : 1));
    constexpr int64_t segment_cols = bytes == 1 ? 16 : (bytes == 8 ? 3 : 4);
    if (rows < 8) {
        if (cols > scalar_cols) {
            return false;
        }
        _spe_permute_scalar<T>(in, rows, cols, in_stride, out, out_stride);
        return true;
    }
    if constexpr (long_vlen) {
        if (cols <= 4 && in_stride == cols * bytes) {
            const bool supported = cols == 1 || (cols == 3 ? bytes > 1 : (cols > 0 && bytes < 8));
            if (supported) {
                _spe_permute_packed<T>(in, rows, cols, in_stride, out, out_stride);
                return true;
            }
        }
        if ((bytes == 2 || bytes == 4) && cols > 4 && cols <= 8 && rows <= 256) {
            _spe_permute_scalar<T>(in, rows, cols, in_stride, out, out_stride);
            return true;
        }
    } else if (cols == 1 && rows >= 64 && in_stride == bytes) {
        _spe_permute_packed<T>(in, rows, cols, in_stride, out, out_stride);
        return true;
    }
    if (cols > segment_cols || rows < cols) {
        return false;
    }
    _spe_permute_segment<T>(in, rows, cols, in_stride, out, out_stride);
    return true;
}

#undef SPE_PERMUTE_NOINLINE

}  // namespace mlir::speir::spekernel::rvv
