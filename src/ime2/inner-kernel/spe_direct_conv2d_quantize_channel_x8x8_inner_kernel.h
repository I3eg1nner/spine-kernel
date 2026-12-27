// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_direct_conv2d_quantize_channel_x8x8_asm.h"
#include "spe_kernel_helper.h"

#include <type_traits>

namespace mlir::speir::spekernel::ime2 {

// clang-format off

// Shared IME2 DEQUANT (FP32 / FP16) repack, clamp, narrow, and store helpers.
#define IME2_CONV2D_REPACK_M16N32_F32                                \
    "vsetvli              t0, zero, e32, m1, tu, mu        \n\t"     \
    "smt.vpack.vv         v0, v16, v18, 2                  \n\t"     \
    "smt.vpack.vv         v2, v20, v22, 2                  \n\t"     \
    "smt.vpack.vv         v4, v17, v19, 2                  \n\t"     \
    "smt.vpack.vv         v6, v21, v23, 2                  \n\t"     \
    "smt.vpack.vv         v8, v24, v26, 2                  \n\t"     \
    "smt.vpack.vv         v10, v28, v30, 2                 \n\t"     \
    "smt.vpack.vv         v12, v25, v27, 2                 \n\t"     \
    "smt.vpack.vv         v14, v29, v31, 2                 \n\t"     \
    "smt.vpack.vv         v16, v0, v2, 3                   \n\t"     \
    "smt.vpack.vv         v18, v1, v3, 3                   \n\t"     \
    "smt.vpack.vv         v20, v4, v6, 3                   \n\t"     \
    "smt.vpack.vv         v22, v5, v7, 3                   \n\t"     \
    "smt.vpack.vv         v24, v8, v10, 3                  \n\t"     \
    "smt.vpack.vv         v26, v9, v11, 3                  \n\t"     \
    "smt.vpack.vv         v28, v12, v14, 3                 \n\t"     \
    "smt.vpack.vv         v30, v13, v15, 3                 \n\t"

#define IME2_CONV2D_REPACK_M8N32_HI_F32                              \
    "vsetvli              t0, zero, e32, m1, tu, mu        \n\t"     \
    "smt.vpack.vv         v8, v24, v26, 2                  \n\t"     \
    "smt.vpack.vv         v10, v28, v30, 2                 \n\t"     \
    "smt.vpack.vv         v12, v25, v27, 2                 \n\t"     \
    "smt.vpack.vv         v14, v29, v31, 2                 \n\t"     \
    "smt.vpack.vv         v24, v8, v10, 3                  \n\t"     \
    "smt.vpack.vv         v26, v9, v11, 3                  \n\t"     \
    "smt.vpack.vv         v28, v12, v14, 3                 \n\t"     \
    "smt.vpack.vv         v30, v13, v15, 3                 \n\t"

#define IME2_CONV2D_CLAMP_M16N32_F32                                 \
    "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"     \
    "vfmax.vf             v16, v16, %[MIN_F]               \n\t"     \
    "vfmax.vf             v24, v24, %[MIN_F]               \n\t"     \
    "vfmin.vf             v16, v16, %[MAX_F]               \n\t"     \
    "vfmin.vf             v24, v24, %[MAX_F]               \n\t"

#define IME2_CONV2D_CLAMP_M8N32_HI_F32                               \
    "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"     \
    "vfmax.vf             v24, v24, %[MIN_F]               \n\t"     \
    "vfmin.vf             v24, v24, %[MAX_F]               \n\t"

#define IME2_CONV2D_F32_TO_F16_M16N32                                \
    "vsetvli              t0, zero, e16, mf2, tu, mu       \n\t"     \
    "vfncvt.f.f.w         v16, v16                         \n\t"     \
    "vfncvt.f.f.w         v17, v17                         \n\t"     \
    "vfncvt.f.f.w         v18, v18                         \n\t"     \
    "vfncvt.f.f.w         v19, v19                         \n\t"     \
    "vfncvt.f.f.w         v20, v20                         \n\t"     \
    "vfncvt.f.f.w         v21, v21                         \n\t"     \
    "vfncvt.f.f.w         v22, v22                         \n\t"     \
    "vfncvt.f.f.w         v23, v23                         \n\t"     \
    "vfncvt.f.f.w         v24, v24                         \n\t"     \
    "vfncvt.f.f.w         v25, v25                         \n\t"     \
    "vfncvt.f.f.w         v26, v26                         \n\t"     \
    "vfncvt.f.f.w         v27, v27                         \n\t"     \
    "vfncvt.f.f.w         v28, v28                         \n\t"     \
    "vfncvt.f.f.w         v29, v29                         \n\t"     \
    "vfncvt.f.f.w         v30, v30                         \n\t"     \
    "vfncvt.f.f.w         v31, v31                         \n\t"

#define IME2_CONV2D_F32_TO_F16_M8N32_EVEN                            \
    "vsetvli              t0, zero, e16, mf2, tu, mu       \n\t"     \
    "vfncvt.f.f.w         v16, v16                         \n\t"     \
    "vfncvt.f.f.w         v18, v18                         \n\t"     \
    "vfncvt.f.f.w         v20, v20                         \n\t"     \
    "vfncvt.f.f.w         v22, v22                         \n\t"     \
    "vfncvt.f.f.w         v24, v24                         \n\t"     \
    "vfncvt.f.f.w         v26, v26                         \n\t"     \
    "vfncvt.f.f.w         v28, v28                         \n\t"     \
    "vfncvt.f.f.w         v30, v30                         \n\t"

#define IME2_CONV2D_F32_TO_F16_M8N32_HI                              \
    "vsetvli              t0, zero, e16, mf2, tu, mu       \n\t"     \
    "vfncvt.f.f.w         v24, v24                         \n\t"     \
    "vfncvt.f.f.w         v25, v25                         \n\t"     \
    "vfncvt.f.f.w         v26, v26                         \n\t"     \
    "vfncvt.f.f.w         v27, v27                         \n\t"     \
    "vfncvt.f.f.w         v28, v28                         \n\t"     \
    "vfncvt.f.f.w         v29, v29                         \n\t"     \
    "vfncvt.f.f.w         v30, v30                         \n\t"     \
    "vfncvt.f.f.w         v31, v31                         \n\t"

#define IME2_CONV2D_STORE_M16(VSE_OP, SEW_LMUL)                      \
    "vsetvli              t0, %[N], " SEW_LMUL ", tu, mu   \n\t"     \
    "li                   t2, 16                           \n\t"     \
    "blt                  %[M], t2, _ST_M_LT16_BR1%=       \n\t"     \
    VSE_OP "              v16, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v17, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v18, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v19, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v20, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v21, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v22, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v23, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v24, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v25, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v26, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v27, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v28, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v29, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v30, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v31, (%[C])                      \n\t"     \
    "j                    _FUNC_END%=                      \n\t"     \
    "_ST_M_LT16_BR1%=:                                     \n\t"     \
    "blez                 %[M], _FUNC_END%=                \n\t"     \
    VSE_OP "              v16, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], _FUNC_END%=                \n\t"     \
    VSE_OP "              v17, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], _FUNC_END%=                \n\t"     \
    VSE_OP "              v18, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], _FUNC_END%=                \n\t"     \
    VSE_OP "              v19, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], _FUNC_END%=                \n\t"     \
    VSE_OP "              v20, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], _FUNC_END%=                \n\t"     \
    VSE_OP "              v21, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], _FUNC_END%=                \n\t"     \
    VSE_OP "              v22, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], _FUNC_END%=                \n\t"     \
    VSE_OP "              v23, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], _FUNC_END%=                \n\t"     \
    VSE_OP "              v24, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], _FUNC_END%=                \n\t"     \
    VSE_OP "              v25, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], _FUNC_END%=                \n\t"     \
    VSE_OP "              v26, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], _FUNC_END%=                \n\t"     \
    VSE_OP "              v27, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], _FUNC_END%=                \n\t"     \
    VSE_OP "              v28, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], _FUNC_END%=                \n\t"     \
    VSE_OP "              v29, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], _FUNC_END%=                \n\t"     \
    VSE_OP "              v30, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], _FUNC_END%=                \n\t"     \
    VSE_OP "              v31, (%[C])                      \n\t"     \
    "_FUNC_END%=:                                          \n\t"

#define IME2_CONV2D_STORE_M8_EVEN(VSE_OP, SEW_LMUL)                  \
    "vsetvli              t0, %[N], " SEW_LMUL ", tu, mu   \n\t"     \
    "li                   t2, 8                            \n\t"     \
    "blt                  %[M], t2, _ST_M_LT8_BR1%=        \n\t"     \
    VSE_OP "              v16, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v18, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v20, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v22, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v24, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v26, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v28, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v30, (%[C])                      \n\t"     \
    "j                    _FUNC_END%=                      \n\t"     \
    "_ST_M_LT8_BR1%=:                                      \n\t"     \
    "blez                 %[M], _FUNC_END%=                \n\t"     \
    VSE_OP "              v16, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], _FUNC_END%=                \n\t"     \
    VSE_OP "              v18, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], _FUNC_END%=                \n\t"     \
    VSE_OP "              v20, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], _FUNC_END%=                \n\t"     \
    VSE_OP "              v22, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], _FUNC_END%=                \n\t"     \
    VSE_OP "              v24, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], _FUNC_END%=                \n\t"     \
    VSE_OP "              v26, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], _FUNC_END%=                \n\t"     \
    VSE_OP "              v28, (%[C])                      \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], _FUNC_END%=                \n\t"     \
    VSE_OP "              v30, (%[C])                      \n\t"     \
    "_FUNC_END%=:                                          \n\t"

#define IME2_CONV2D_STORE_M8_EVEN_MBLOCK(VSE_OP, SEW_LMUL)           \
    "mv                   t6, %[mblock]                    \n\t"     \
    "blez                 t6, QUIT%=                       \n\t"     \
    "vsetvli              t0, %[N], " SEW_LMUL ", tu, mu   \n\t"     \
    VSE_OP "              v16, (%[C])                      \n\t"     \
    "addi                 t6, t6, -1                       \n\t"     \
    "blez                 t6, QUIT%=                       \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v18, (%[C])                      \n\t"     \
    "addi                 t6, t6, -1                       \n\t"     \
    "blez                 t6, QUIT%=                       \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v20, (%[C])                      \n\t"     \
    "addi                 t6, t6, -1                       \n\t"     \
    "blez                 t6, QUIT%=                       \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v22, (%[C])                      \n\t"     \
    "addi                 t6, t6, -1                       \n\t"     \
    "blez                 t6, QUIT%=                       \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v24, (%[C])                      \n\t"     \
    "addi                 t6, t6, -1                       \n\t"     \
    "blez                 t6, QUIT%=                       \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v26, (%[C])                      \n\t"     \
    "addi                 t6, t6, -1                       \n\t"     \
    "blez                 t6, QUIT%=                       \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v28, (%[C])                      \n\t"     \
    "addi                 t6, t6, -1                       \n\t"     \
    "blez                 t6, QUIT%=                       \n\t"     \
    "add                  %[C], %[C], %[CS]                \n\t"     \
    VSE_OP "              v30, (%[C])                      \n\t"     \
    "QUIT%=:                                               \n\t"

#define IME2_CONV2D_STORE_H1M8(VSE_OP, SEW_LMUL)                     \
    "li                   t2, 7                            \n\t"     \
    "vsetvli              t0, %[N], " SEW_LMUL ", tu, mu   \n\t"     \
    "bge                  %[M], t2, SAVE_M7%=              \n\t"     \
    "blez                 %[M], QUIT%=                     \n\t"     \
    "addi                 a2, %[C], 0                      \n\t"     \
    VSE_OP "              v24, (a2)                        \n\t"     \
    "add                  a2, a2, %[CS]                    \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], QUIT%=                     \n\t"     \
    VSE_OP "              v25, (a2)                        \n\t"     \
    "add                  a2, a2, %[CS]                    \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], QUIT%=                     \n\t"     \
    VSE_OP "              v26, (a2)                        \n\t"     \
    "add                  a2, a2, %[CS]                    \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], QUIT%=                     \n\t"     \
    VSE_OP "              v27, (a2)                        \n\t"     \
    "add                  a2, a2, %[CS]                    \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], QUIT%=                     \n\t"     \
    VSE_OP "              v28, (a2)                        \n\t"     \
    "add                  a2, a2, %[CS]                    \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], QUIT%=                     \n\t"     \
    VSE_OP "              v29, (a2)                        \n\t"     \
    "add                  a2, a2, %[CS]                    \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], QUIT%=                     \n\t"     \
    VSE_OP "              v30, (a2)                        \n\t"     \
    "add                  a2, a2, %[CS]                    \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], QUIT%=                     \n\t"     \
    VSE_OP "              v31, (a2)                        \n\t"     \
    "jal                  x0, QUIT%=                       \n\t"     \
    "SAVE_M7%=:                                            \n\t"     \
    "addi                 a1, %[C], 0                      \n\t"     \
    "add                  a2, %[C], %[CS]                  \n\t"     \
    "add                  t3, a2, %[CS]                    \n\t"     \
    "add                  t5, t3, %[CS]                    \n\t"     \
    "add                  s1, t5, %[CS]                    \n\t"     \
    "add                  s2, s1, %[CS]                    \n\t"     \
    "add                  s3, s2, %[CS]                    \n\t"     \
    "add                  s4, s3, %[CS]                    \n\t"     \
    VSE_OP "              v24, (a1)                        \n\t"     \
    VSE_OP "              v25, (a2)                        \n\t"     \
    VSE_OP "              v26, (t3)                        \n\t"     \
    VSE_OP "              v27, (t5)                        \n\t"     \
    VSE_OP "              v28, (s1)                        \n\t"     \
    VSE_OP "              v29, (s2)                        \n\t"     \
    VSE_OP "              v30, (s3)                        \n\t"     \
    "ble                  %[M], t2, QUIT%=                 \n\t"     \
    VSE_OP "              v31, (s4)                        \n\t"     \
    "QUIT%=:                                               \n\t"

#define IME2_CONV2D_STORE_H2M8(VSE_OP, SEW_LMUL)                     \
    "li                   t2, 7                            \n\t"     \
    "vsetvli              t3, %[N], " SEW_LMUL ", tu, mu   \n\t"     \
    "bge                  %[M], t2, SAVE_M7%=              \n\t"     \
    "blez                 %[M], QUIT%=                     \n\t"     \
    "addi                 a1, %[C], 0                      \n\t"     \
    "add                  a2, %[C], %[CRS]                 \n\t"     \
    VSE_OP "              v16, (a1)                        \n\t"     \
    "add                  a1, a1, %[CS]                    \n\t"     \
    VSE_OP "              v24, (a2)                        \n\t"     \
    "add                  a2, a2, %[CS]                    \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], QUIT%=                     \n\t"     \
    VSE_OP "              v17, (a1)                        \n\t"     \
    "add                  a1, a1, %[CS]                    \n\t"     \
    VSE_OP "              v25, (a2)                        \n\t"     \
    "add                  a2, a2, %[CS]                    \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], QUIT%=                     \n\t"     \
    VSE_OP "              v18, (a1)                        \n\t"     \
    "add                  a1, a1, %[CS]                    \n\t"     \
    VSE_OP "              v26, (a2)                        \n\t"     \
    "add                  a2, a2, %[CS]                    \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], QUIT%=                     \n\t"     \
    VSE_OP "              v19, (a1)                        \n\t"     \
    "add                  a1, a1, %[CS]                    \n\t"     \
    VSE_OP "              v27, (a2)                        \n\t"     \
    "add                  a2, a2, %[CS]                    \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], QUIT%=                     \n\t"     \
    VSE_OP "              v20, (a1)                        \n\t"     \
    "add                  a1, a1, %[CS]                    \n\t"     \
    VSE_OP "              v28, (a2)                        \n\t"     \
    "add                  a2, a2, %[CS]                    \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], QUIT%=                     \n\t"     \
    VSE_OP "              v21, (a1)                        \n\t"     \
    "add                  a1, a1, %[CS]                    \n\t"     \
    VSE_OP "              v29, (a2)                        \n\t"     \
    "add                  a2, a2, %[CS]                    \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], QUIT%=                     \n\t"     \
    VSE_OP "              v22, (a1)                        \n\t"     \
    "add                  a1, a1, %[CS]                    \n\t"     \
    VSE_OP "              v30, (a2)                        \n\t"     \
    "add                  a2, a2, %[CS]                    \n\t"     \
    "addi                 %[M], %[M], -1                   \n\t"     \
    "blez                 %[M], QUIT%=                     \n\t"     \
    VSE_OP "              v23, (a1)                        \n\t"     \
    VSE_OP "              v31, (a2)                        \n\t"     \
    "jal                  x0, QUIT%=                       \n\t"     \
    "SAVE_M7%=:                                            \n\t"     \
    "addi                 a1, %[C], 0                      \n\t"     \
    "add                  a2, %[C], %[CS]                  \n\t"     \
    "add                  a3, a2, %[CS]                    \n\t"     \
    "add                  a4, a3, %[CS]                    \n\t"     \
    "add                  s1, a4, %[CS]                    \n\t"     \
    "add                  s2, s1, %[CS]                    \n\t"     \
    "add                  s3, s2, %[CS]                    \n\t"     \
    "add                  s4, s3, %[CS]                    \n\t"     \
    VSE_OP "              v16, (a1)                        \n\t"     \
    VSE_OP "              v17, (a2)                        \n\t"     \
    VSE_OP "              v18, (a3)                        \n\t"     \
    VSE_OP "              v19, (a4)                        \n\t"     \
    VSE_OP "              v20, (s1)                        \n\t"     \
    VSE_OP "              v21, (s2)                        \n\t"     \
    VSE_OP "              v22, (s3)                        \n\t"     \
    "add                  a1, a1, %[CRS]                   \n\t"     \
    "add                  a2, a2, %[CRS]                   \n\t"     \
    "add                  a3, a3, %[CRS]                   \n\t"     \
    "add                  a4, a4, %[CRS]                   \n\t"     \
    "add                  s1, s1, %[CRS]                   \n\t"     \
    "add                  s2, s2, %[CRS]                   \n\t"     \
    "add                  s3, s3, %[CRS]                   \n\t"     \
    "add                  t5, s4, %[CRS]                   \n\t"     \
    VSE_OP "              v24, (a1)                        \n\t"     \
    VSE_OP "              v25, (a2)                        \n\t"     \
    VSE_OP "              v26, (a3)                        \n\t"     \
    VSE_OP "              v27, (a4)                        \n\t"     \
    VSE_OP "              v28, (s1)                        \n\t"     \
    VSE_OP "              v29, (s2)                        \n\t"     \
    VSE_OP "              v30, (s3)                        \n\t"     \
    "ble                  %[M], t2, QUIT%=                 \n\t"     \
    VSE_OP "              v23, (s4)                        \n\t"     \
    VSE_OP "              v31, (t5)                        \n\t"     \
    "QUIT%=:                                               \n\t"

// clang-format on

// clang-format off
#define IME2_CONV3X3_S1_BODY \
        "li                   t4, 14                          \n\t" \
        "bgt                  %[M], t4, _M_GT14_S%=           \n\t" \
        "li                   t2, 4                           \n\t" \
        "beq                  %[KC], t2, _K2_EQ64_BR_S1%=     \n\t" \
        "li                   t2, 8                           \n\t" \
        "beq                  %[KC], t2, _K2_EQ128_BR_S3%=    \n\t" \
        "j                    _NORMAL_CASE_START%=            \n\t" \
        "_M_GT14_S%=:                                         \n\t" \
        "li                   t2, 4                           \n\t" \
        "beq                  %[KC], t2, _K2_EQ64_BR_S0%=     \n\t" \
        "li                   t2, 8                           \n\t" \
        "beq                  %[KC], t2, _K2_EQ128_BR_S2%=    \n\t" \
        "j                    _NORMAL_CASE_START%=            \n\t" \
        "_K2_EQ64_BR_S0%=:                                    \n\t" \
        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t" \
        "li                   s1, 4608-128*9                  \n\t" \
        "mv                   s2, %[W]                        \n\t" \
        "addi                 s3, %[W], 128*1                 \n\t" \
        "addi                 s4, %[W], 128*2                 \n\t" \
        "mv                   a1, %[A]                        \n\t" \
        "addi                 a2, %[A], 8*16                  \n\t" \
        "add                  a3, %[A], %[FS2]                \n\t" \
        "add                  %[A], %[A], %[FS1]              \n\t" \
        "srli                 t2, %[KC], 1                    \n\t" \
        CONV2D3X3H1_PRELOAD \
            CONV2D3X3H1_PACK_COLSUM \
        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t" \
        CONV2D3X3H1_M2N4K2EXP_P1 \
            CONV2D3X3H1_M2N4K2EXP_P2 \
                CONV2D3X3H1_M2N4K2EXP_P1 \
        "addi                 %[W], %[W], 3*32*16             \n\t" \
        "mv                   s2, %[W]                        \n\t" \
        "addi                 s3, %[W], 128*1                 \n\t" \
        "addi                 s4, %[W], 128*2                 \n\t" \
        "mv                   a1, %[A]                        \n\t" \
        "addi                 a2, %[A], 8*16                  \n\t" \
        "add                  a3, %[A], %[FS2]                \n\t" \
        "add                  %[A], %[A], %[FS1]              \n\t" \
        "srli                 t2, %[KC], 1                    \n\t" \
        CONV2D3X3H1_M2N4K2EXP_P2 \
            CONV2D3X3H1_M2N4K2EXP_P1 \
                CONV2D3X3H1_M2N4K2EXP_P2 \
                    CONV2D3X3H1_M2N4K2EXP_P1 \
        "addi                 %[W], %[W], 3*32*16             \n\t" \
        "mv                   s2, %[W]                        \n\t" \
        "addi                 s3, %[W], 128*1                 \n\t" \
        "addi                 s4, %[W], 128*2                 \n\t" \
        "mv                   a1, %[A]                        \n\t" \
        "addi                 a2, %[A], 8*16                  \n\t" \
        "add                  a3, %[A], %[FS2]                \n\t" \
        "add                  %[A], %[A], %[FS1]              \n\t" \
        "srli                 t2, %[KC], 1                    \n\t" \
        CONV2D3X3H1_M2N4K2EXP_P2 \
            CONV2D3X3H1_M2N4K2EXP_P1 \
                CONV2D3X3H1_M2N4K2EXP_P2 \
                    CONV2D3X3H1_M2N4K2EXP_P1 \
                        CONV2D3X3H1_M2N4K2EXP_TAIL \
        "_K2_EQ64_BR_S0_BRND%=:                               \n\t" \
        "j                    _POST_PROC%=                    \n\t" \
        "_K2_EQ64_BR_S1%=:                                    \n\t" \
        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t" \
        "li                   s1, 4608-128*9                  \n\t" \
        "mv                   s2, %[W]                        \n\t" \
        "addi                 s3, %[W], 128*1                 \n\t" \
        "addi                 s4, %[W], 128*2                 \n\t" \
        "mv                   a1, %[A]                        \n\t" \
        "addi                 a2, %[A], 8*16                  \n\t" \
        "add                  a3, %[A], %[FS2]                \n\t" \
        "add                  %[A], %[A], %[FS1]              \n\t" \
        "srli                 t2, %[KC], 1                    \n\t" \
        CONV2D3X3H1_PRELOAD_MT_LE14 \
            CONV2D3X3H1_PACK_COLSUM \
        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t" \
        CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 \
            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2 \
                CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 \
        "addi                 %[W], %[W], 3*32*16             \n\t" \
        "mv                   s2, %[W]                        \n\t" \
        "addi                 s3, %[W], 128*1                 \n\t" \
        "addi                 s4, %[W], 128*2                 \n\t" \
        "mv                   a1, %[A]                        \n\t" \
        "addi                 a2, %[A], 8*16                  \n\t" \
        "add                  a3, %[A], %[FS2]                \n\t" \
        "add                  %[A], %[A], %[FS1]              \n\t" \
        "srli                 t2, %[KC], 1                    \n\t" \
        CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2 \
            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 \
                CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2 \
                    CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 \
        "addi                 %[W], %[W], 3*32*16             \n\t" \
        "mv                   s2, %[W]                        \n\t" \
        "addi                 s3, %[W], 128*1                 \n\t" \
        "addi                 s4, %[W], 128*2                 \n\t" \
        "mv                   a1, %[A]                        \n\t" \
        "addi                 a2, %[A], 8*16                  \n\t" \
        "add                  a3, %[A], %[FS2]                \n\t" \
        "add                  %[A], %[A], %[FS1]              \n\t" \
        "srli                 t2, %[KC], 1                    \n\t" \
        CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2 \
            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 \
                CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2 \
                    CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 \
                        CONV2D3X3H1_M2N4K2EXP_TAIL \
        "_K2_EQ64_BR_S1_BRND%=:                               \n\t" \
        "j                    _POST_PROC%=                    \n\t" \
        "_K2_EQ128_BR_S2%=:                                   \n\t" \
        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t" \
        "li                   s1, 4608-128*9                  \n\t" \
        "mv                   s2, %[W]                        \n\t" \
        "addi                 s3, %[W], 128*1                 \n\t" \
        "addi                 s4, %[W], 128*2                 \n\t" \
        "mv                   a1, %[A]                        \n\t" \
        "addi                 a2, %[A], 8*16                  \n\t" \
        "add                  a3, %[A], %[FS2]                \n\t" \
        "add                  %[A], %[A], %[FS1]              \n\t" \
        "srli                 t2, %[KC], 1                    \n\t" \
        CONV2D3X3H1_PRELOAD \
            CONV2D3X3H1_PACK_COLSUM \
        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t" \
        CONV2D3X3H1_M2N4K2EXP_P1 CONV2D3X3H1_M2N4K2EXP_P2 \
            CONV2D3X3H1_M2N4K2EXP_P1 CONV2D3X3H1_M2N4K2EXP_P2 \
                CONV2D3X3H1_M2N4K2EXP_P1 CONV2D3X3H1_M2N4K2EXP_P2 \
                    CONV2D3X3H1_M2N4K2EXP_P1 \
        "addi                 %[W], %[W], 3*32*16             \n\t" \
        "mv                   s2, %[W]                        \n\t" \
        "addi                 s3, %[W], 128*1                 \n\t" \
        "addi                 s4, %[W], 128*2                 \n\t" \
        "mv                   a1, %[A]                        \n\t" \
        "addi                 a2, %[A], 8*16                  \n\t" \
        "add                  a3, %[A], %[FS2]                \n\t" \
        "add                  %[A], %[A], %[FS1]              \n\t" \
        "srli                 t2, %[KC], 1                    \n\t" \
        CONV2D3X3H1_M2N4K2EXP_P2 \
            CONV2D3X3H1_M2N4K2EXP_P1 CONV2D3X3H1_M2N4K2EXP_P2 \
                CONV2D3X3H1_M2N4K2EXP_P1 CONV2D3X3H1_M2N4K2EXP_P2 \
                    CONV2D3X3H1_M2N4K2EXP_P1 CONV2D3X3H1_M2N4K2EXP_P2 \
                        CONV2D3X3H1_M2N4K2EXP_P1 \
        "addi                 %[W], %[W], 3*32*16             \n\t" \
        "mv                   s2, %[W]                        \n\t" \
        "addi                 s3, %[W], 128*1                 \n\t" \
        "addi                 s4, %[W], 128*2                 \n\t" \
        "mv                   a1, %[A]                        \n\t" \
        "addi                 a2, %[A], 8*16                  \n\t" \
        "add                  a3, %[A], %[FS2]                \n\t" \
        "add                  %[A], %[A], %[FS1]              \n\t" \
        "srli                 t2, %[KC], 1                    \n\t" \
        CONV2D3X3H1_M2N4K2EXP_P2 \
            CONV2D3X3H1_M2N4K2EXP_P1 CONV2D3X3H1_M2N4K2EXP_P2 \
                CONV2D3X3H1_M2N4K2EXP_P1 CONV2D3X3H1_M2N4K2EXP_P2 \
                    CONV2D3X3H1_M2N4K2EXP_P1 CONV2D3X3H1_M2N4K2EXP_P2 \
                        CONV2D3X3H1_M2N4K2EXP_P1 \
                            CONV2D3X3H1_M2N4K2EXP_TAIL \
        "_K2_EQ128_BR_S2_BRND%=:                              \n\t" \
        "j                    _POST_PROC%=                    \n\t" \
        "_K2_EQ128_BR_S3%=:                                   \n\t" \
        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t" \
        "li                   s1, 4608-128*9                  \n\t" \
        "mv                   s2, %[W]                        \n\t" \
        "addi                 s3, %[W], 128*1                 \n\t" \
        "addi                 s4, %[W], 128*2                 \n\t" \
        "mv                   a1, %[A]                        \n\t" \
        "addi                 a2, %[A], 8*16                  \n\t" \
        "add                  a3, %[A], %[FS2]                \n\t" \
        "add                  %[A], %[A], %[FS1]              \n\t" \
        "srli                 t2, %[KC], 1                    \n\t" \
        CONV2D3X3H1_PRELOAD_MT_LE14 \
            CONV2D3X3H1_PACK_COLSUM \
        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t" \
        CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2 \
            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2 \
                CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2 \
                    CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 \
        "addi                 %[W], %[W], 3*32*16             \n\t" \
        "mv                   s2, %[W]                        \n\t" \
        "addi                 s3, %[W], 128*1                 \n\t" \
        "addi                 s4, %[W], 128*2                 \n\t" \
        "mv                   a1, %[A]                        \n\t" \
        "addi                 a2, %[A], 8*16                  \n\t" \
        "add                  a3, %[A], %[FS2]                \n\t" \
        "add                  %[A], %[A], %[FS1]              \n\t" \
        "srli                 t2, %[KC], 1                    \n\t" \
        CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2 \
            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2 \
                CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2 \
                    CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2 \
                        CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 \
        "addi                 %[W], %[W], 3*32*16             \n\t" \
        "mv                   s2, %[W]                        \n\t" \
        "addi                 s3, %[W], 128*1                 \n\t" \
        "addi                 s4, %[W], 128*2                 \n\t" \
        "mv                   a1, %[A]                        \n\t" \
        "addi                 a2, %[A], 8*16                  \n\t" \
        "add                  a3, %[A], %[FS2]                \n\t" \
        "add                  %[A], %[A], %[FS1]              \n\t" \
        "srli                 t2, %[KC], 1                    \n\t" \
        CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2 \
            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2 \
                CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2 \
                    CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2 \
                        CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 \
                            CONV2D3X3H1_M2N4K2EXP_TAIL \
        "_K2_EQ128_BR_S3_BRND%=:                              \n\t" \
        "j                    _POST_PROC%=                    \n\t" \
        "_NORMAL_CASE_START%=:                                \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t" \
        "vle32.v              v0, (%[COLS_SUM])               \n\t" \
        "li                   t3, 3                           \n\t" \
        "smt.vpack.vv         v4, v0, v0, 2                   \n\t" \
        "smt.vpack.vv         v6, v4, v4, 3                   \n\t" \
        "smt.vpack.vv         v8, v5, v5, 3                   \n\t" \
        "smt.vpack.vv         v16, v6, v6, 3                  \n\t" \
        "smt.vpack.vv         v24, v6, v6, 3                  \n\t" \
        "smt.vpack.vv         v18, v7, v7, 3                  \n\t" \
        "smt.vpack.vv         v26, v7, v7, 3                  \n\t" \
        "smt.vpack.vv         v20, v8, v8, 3                  \n\t" \
        "smt.vpack.vv         v28, v8, v8, 3                  \n\t" \
        "smt.vpack.vv         v22, v9, v9, 3                  \n\t" \
        "smt.vpack.vv         v30, v9, v9, 3                  \n\t" \
        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t" \
        "li                   s1, 4608-128*9                  \n\t" \
        "andi                 t5, %[KC], 1                    \n\t" \
        "li                   t4, 14                          \n\t" \
        "bgt                  %[M], t4, _M_GT14%=             \n\t" \
        "li                   t2, 2                           \n\t" \
        "beq                  %[KC], t2, _K2_EQ32_BR4%=       \n\t" \
        "li                   t2, 1                           \n\t" \
        "beq                  %[KC], t2, _K1_EQ16_BR5%=       \n\t" \
        "j                    _K2_GT32_BR3%=                  \n\t" \
        "_M_GT14%=:                                           \n\t" \
        "li                   t2, 2                           \n\t" \
        "beq                  %[KC], t2, _K2_EQ32_BR1%=       \n\t" \
        "li                   t2, 1                           \n\t" \
        "beq                  %[KC], t2, _K1_EQ16_BR2%=       \n\t" \
        "_K2_GT32_BR0%=:                                      \n\t" \
        "_KH3_BR0_LPST%=:                                     \n\t" \
        "mv                   s2, %[W]                        \n\t" \
        "addi                 s3, %[W], 128*1                 \n\t" \
        "addi                 s4, %[W], 128*2                 \n\t" \
        "mv                   a1, %[A]                        \n\t" \
        "addi                 a2, %[A], 8*16                  \n\t" \
        "add                  a3, %[A], %[FS2]                \n\t" \
        "add                  %[A], %[A], %[FS1]              \n\t" \
        "srli                 t2, %[KC], 1                    \n\t" \
        CONV2D3X3H1_PRELOAD \
        "addi                 t2, t2, -1                      \n\t" \
        "beqz                 t2, _KC2_BR0_LPND%=             \n\t" \
        "_KC2_BR0_LPST%=:                                     \n\t" \
        CONV2D3X3H1_M2N4K2EXP_P1 \
            CONV2D3X3H1_M2N4K2EXP_P2 \
        "addi                 t2, t2, -1                      \n\t" \
        "bgtz                 t2, _KC2_BR0_LPST%=             \n\t" \
        "_KC2_BR0_LPND%=:                                     \n\t" \
        CONV2D3X3H1_M2N4K2EXP_P1 \
            CONV2D3X3H1_M2N4K2EXP_TAIL \
        "beqz                 t5, _KC2_BR0_EVEN_KC%=          \n\t" \
        CONV2D3X3H1_PRELOAD \
            CONV2D3X3H1_M2N4K1EXP \
        "_KC2_BR0_EVEN_KC%=:                                  \n\t" \
        "addi                 %[W], %[W], 3*32*16             \n\t" \
        "addi                 t3, t3, -1                      \n\t" \
        "bgtz                 t3, _KH3_BR0_LPST%=             \n\t" \
        "_KH3_BR0_LPND%=:                                     \n\t" \
        "j                    _POST_PROC%=                    \n\t" \
        "_K2_EQ32_BR1%=:                                      \n\t" \
        "_KH3_BR1_LPST%=:                                     \n\t" \
        "mv                   s2, %[W]                        \n\t" \
        "addi                 s3, %[W], 128*1                 \n\t" \
        "addi                 s4, %[W], 128*2                 \n\t" \
        "mv                   a1, %[A]                        \n\t" \
        "addi                 a2, %[A], 8*16                  \n\t" \
        "add                  a3, %[A], %[FS2]                \n\t" \
        "add                  %[A], %[A], %[FS1]              \n\t" \
        CONV2D3X3H1_PRELOAD \
            CONV2D3X3H1_M2N4K2EXP_P1 \
                CONV2D3X3H1_M2N4K2EXP_TAIL \
        "addi                 %[W], %[W], 3*32*16             \n\t" \
        "addi                 t3, t3, -1                      \n\t" \
        "bgtz                 t3, _KH3_BR1_LPST%=             \n\t" \
        "_KH3_BR1_LPND%=:                                     \n\t" \
        "andi                 t2, %[KC], 1                    \n\t" \
        "beqz                 t2, _POST_PROC%=                \n\t" \
        "_K1_EQ16_BR2%=:                                      \n\t" \
        "_KH3_BR2_LPST%=:                                     \n\t" \
        "mv                   s2, %[W]                        \n\t" \
        "addi                 s3, %[W], 128*1                 \n\t" \
        "addi                 s4, %[W], 128*2                 \n\t" \
        "mv                   a1, %[A]                        \n\t" \
        "addi                 a2, %[A], 8*16                  \n\t" \
        "add                  a3, %[A], %[FS2]                \n\t" \
        "add                  %[A], %[A], %[FS1]              \n\t" \
        CONV2D3X3H1_PRELOAD \
            CONV2D3X3H1_M2N4K1EXP \
        "addi                 %[W], %[W], 3*32*16             \n\t" \
        "addi                 t3, t3, -1                      \n\t" \
        "bgtz                 t3, _KH3_BR2_LPST%=             \n\t" \
        "_KH3_BR2_LPND%=:                                     \n\t" \
        "j                    _POST_PROC%=                    \n\t" \
        "_K2_GT32_BR3%=:                                      \n\t" \
        "_KH3_BR3_LPST%=:                                     \n\t" \
        "mv                   s2, %[W]                        \n\t" \
        "addi                 s3, %[W], 128*1                 \n\t" \
        "addi                 s4, %[W], 128*2                 \n\t" \
        "mv                   a1, %[A]                        \n\t" \
        "addi                 a2, %[A], 8*16                  \n\t" \
        "add                  a3, %[A], %[FS2]                \n\t" \
        "add                  %[A], %[A], %[FS1]              \n\t" \
        "srli                 t2, %[KC], 1                    \n\t" \
        CONV2D3X3H1_PRELOAD_MT_LE14 \
        "addi                 t2, t2, -1                      \n\t" \
        "beqz                 t2, _KC2_BR3_LPND%=             \n\t" \
        "_KC2_BR3_LPST%=:                                     \n\t" \
        CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 \
            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2 \
        "addi                 t2, t2, -1                      \n\t" \
        "bgtz                 t2, _KC2_BR3_LPST%=             \n\t" \
        "_KC2_BR3_LPND%=:                                     \n\t" \
        CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 \
            CONV2D3X3H1_M2N4K2EXP_TAIL \
        "beqz                 t5, _KC2_BR3_EVEN_KC%=          \n\t" \
        CONV2D3X3H1_PRELOAD_MT_LE14 \
            CONV2D3X3H1_M2N4K1EXP \
        "_KC2_BR3_EVEN_KC%=:                                  \n\t" \
        "addi                 %[W], %[W], 3*32*16             \n\t" \
        "addi                 t3, t3, -1                      \n\t" \
        "bgtz                 t3, _KH3_BR3_LPST%=             \n\t" \
        "_KH3_BR3_LPND%=:                                     \n\t" \
        "j                    _POST_PROC%=                    \n\t" \
        "_K2_EQ32_BR4%=:                                      \n\t" \
        "_KH3_BR4_LPST%=:                                     \n\t" \
        "mv                   s2, %[W]                        \n\t" \
        "addi                 s3, %[W], 128*1                 \n\t" \
        "addi                 s4, %[W], 128*2                 \n\t" \
        "mv                   a1, %[A]                        \n\t" \
        "addi                 a2, %[A], 8*16                  \n\t" \
        "add                  a3, %[A], %[FS2]                \n\t" \
        "add                  %[A], %[A], %[FS1]              \n\t" \
        CONV2D3X3H1_PRELOAD_MT_LE14 \
            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 \
                CONV2D3X3H1_M2N4K2EXP_TAIL \
        "addi                 %[W], %[W], 3*32*16             \n\t" \
        "addi                 t3, t3, -1                      \n\t" \
        "bgtz                 t3, _KH3_BR4_LPST%=             \n\t" \
        "_KH3_BR4_LPND%=:                                     \n\t" \
        "andi                 t2, %[KC], 1                    \n\t" \
        "beqz                 t2, _POST_PROC%=                \n\t" \
        "_K1_EQ16_BR5%=:                                      \n\t" \
        "_KH3_BR5_LPST%=:                                     \n\t" \
        "mv                   s2, %[W]                        \n\t" \
        "addi                 s3, %[W], 128*1                 \n\t" \
        "addi                 s4, %[W], 128*2                 \n\t" \
        "mv                   a1, %[A]                        \n\t" \
        "addi                 a2, %[A], 8*16                  \n\t" \
        "add                  a3, %[A], %[FS2]                \n\t" \
        "add                  %[A], %[A], %[FS1]              \n\t" \
        CONV2D3X3H1_PRELOAD_MT_LE14 \
            CONV2D3X3H1_M2N4K1EXP \
        "addi                 %[W], %[W], 3*32*16             \n\t" \
        "addi                 t3, t3, -1                      \n\t" \
        "bgtz                 t3, _KH3_BR5_LPST%=             \n\t" \
        "_KH3_BR5_LPND%=:                                     \n\t" \
        "_POST_PROC%=:                                        \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t" \
        "vle32.v              v0, (%[SCALE])                  \n\t" \
        "smt.vpack.vv         v4, v0, v0, 2                   \n\t" \
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t" \
        "vfcvt.f.x.v          v16, v16                        \n\t" \
        "vfcvt.f.x.v          v24, v24                        \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t" \
        "smt.vpack.vv         v6, v4, v4, 3                   \n\t" \
        "smt.vpack.vv         v0, v5, v5, 3                   \n\t" \
        "smt.vpack.vv         v8, v6, v6, 3                   \n\t" \
        "smt.vpack.vv         v10, v7, v7, 3                  \n\t" \
        "smt.vpack.vv         v12, v0, v0, 3                  \n\t" \
        "smt.vpack.vv         v14, v1, v1, 3                  \n\t" \
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t" \
        "vfmul.vv             v16, v16, v8                    \n\t" \
        "vfmul.vv             v24, v24, v8                    \n\t" \
        "blez                 %[BIAS], CLIP%=                 \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t" \
        "vle32.v              v0, (%[BIAS])                   \n\t" \
        "smt.vpack.vv         v4, v0, v0, 2                   \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t" \
        "smt.vpack.vv         v6, v4, v4, 3                   \n\t" \
        "smt.vpack.vv         v0, v5, v5, 3                   \n\t" \
        "smt.vpack.vv         v8, v6, v6, 3                   \n\t" \
        "smt.vpack.vv         v10, v7, v7, 3                  \n\t" \
        "smt.vpack.vv         v12, v0, v0, 3                  \n\t" \
        "smt.vpack.vv         v14, v1, v1, 3                  \n\t" \
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t" \
        "vfadd.vv             v16, v16, v8                    \n\t" \
        "vfadd.vv             v24, v24, v8                    \n\t" \
        "CLIP%=:                                              \n\t"
#define IME2_CONV3X3_S1_RQ_TAIL \
        "vfcvt.x.f.v          v16, v16                        \n\t" \
        "vfcvt.x.f.v          v24, v24                        \n\t" \
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t" \
        "vadd.vx              v16, v16, %[ZP]                 \n\t" \
        "vadd.vx              v24, v24, %[ZP]                 \n\t" \
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t" \
        "vmax.vx              v16, v16, %[MIN]                \n\t" \
        "vmax.vx              v24, v24, %[MIN]                \n\t" \
        "vmin.vx              v16, v16, %[MAX]                \n\t" \
        "vmin.vx              v24, v24, %[MAX]                \n\t" \
        "vsetvli              t0, zero, e16, m1, tu, mu       \n\t" \
        "smt.vnspack.vv       v0, v16, v18, 2                 \n\t" \
        "smt.vnspack.vv       v1, v20, v22, 2                 \n\t" \
        "smt.vnspack.vv       v2, v17, v19, 2                 \n\t" \
        "smt.vnspack.vv       v3, v21, v23, 2                 \n\t" \
        "smt.vnspack.vv       v4, v24, v26, 2                 \n\t" \
        "smt.vnspack.vv       v5, v28, v30, 2                 \n\t" \
        "smt.vnspack.vv       v6, v25, v27, 2                 \n\t" \
        "smt.vnspack.vv       v7, v29, v31, 2                 \n\t" \
        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t" \
        "smt.vnspack.vv       v8, v0, v1, 2                   \n\t" \
        "smt.vnspack.vv       v9, v2, v3, 2                   \n\t" \
        "smt.vnspack.vv       v10, v4, v5, 2                  \n\t" \
        "smt.vnspack.vv       v11, v6, v7, 2                  \n\t" \
        "vsetvli              t0, zero, e32, mf4, tu, mu      \n\t" \
        "vmv.v.v              v16, v8                         \n\t" \
        "vmv.v.v              v20, v9                         \n\t" \
        "vmv.v.v              v24, v10                        \n\t" \
        "vmv.v.v              v28, v11                        \n\t" \
        "vsetvli              t0, zero, e32, mf2, tu, mu      \n\t" \
        "vslidedown.vi        v17, v8, 8                      \n\t" \
        "vslidedown.vi        v21, v9, 8                      \n\t" \
        "vslidedown.vi        v25, v10, 8                     \n\t" \
        "vslidedown.vi        v29, v11, 8                     \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t" \
        "vslidedown.vi        v18, v8, 16                     \n\t" \
        "vslidedown.vi        v19, v8, 24                     \n\t" \
        "vslidedown.vi        v22, v9, 16                     \n\t" \
        "vslidedown.vi        v23, v9, 24                     \n\t" \
        "vslidedown.vi        v26, v10, 16                    \n\t" \
        "vslidedown.vi        v27, v10, 24                    \n\t" \
        "vslidedown.vi        v30, v11, 16                    \n\t" \
        "vslidedown.vi        v31, v11, 24                    \n\t" \
        "li                   t2, 16                          \n\t" \
        "blt                  %[M], t2, _ST_M_LT16_BR1%=      \n\t" \
        "_ST_M_EQ16_BR0%=:                                    \n\t" \
        "vsetvli              t0, %[N], e8, mf4, tu, mu       \n\t" \
        "vse8.v               v16, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v17, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v18, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v19, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v20, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v21, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v22, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v23, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v24, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v25, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v26, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v27, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v28, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v29, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v30, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v31, (%[C])                     \n\t" \
        "j                    _FUNC_END%=                     \n\t" \
        "_ST_M_LT16_BR1%=:                                    \n\t" \
        "vsetvli              t0, %[N], e8, mf4, tu, mu       \n\t" \
        "vse8.v               v16, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "addi                 %[M], %[M], -1                  \n\t" \
        "blez                 %[M], _FUNC_END%=               \n\t" \
        "vse8.v               v17, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "addi                 %[M], %[M], -1                  \n\t" \
        "blez                 %[M], _FUNC_END%=               \n\t" \
        "vse8.v               v18, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "addi                 %[M], %[M], -1                  \n\t" \
        "blez                 %[M], _FUNC_END%=               \n\t" \
        "vse8.v               v19, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "addi                 %[M], %[M], -1                  \n\t" \
        "blez                 %[M], _FUNC_END%=               \n\t" \
        "vse8.v               v20, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "addi                 %[M], %[M], -1                  \n\t" \
        "blez                 %[M], _FUNC_END%=               \n\t" \
        "vse8.v               v21, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "addi                 %[M], %[M], -1                  \n\t" \
        "blez                 %[M], _FUNC_END%=               \n\t" \
        "vse8.v               v22, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "addi                 %[M], %[M], -1                  \n\t" \
        "blez                 %[M], _FUNC_END%=               \n\t" \
        "vse8.v               v23, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "addi                 %[M], %[M], -1                  \n\t" \
        "blez                 %[M], _FUNC_END%=               \n\t" \
        "vse8.v               v24, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "addi                 %[M], %[M], -1                  \n\t" \
        "blez                 %[M], _FUNC_END%=               \n\t" \
        "vse8.v               v25, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "addi                 %[M], %[M], -1                  \n\t" \
        "blez                 %[M], _FUNC_END%=               \n\t" \
        "vse8.v               v26, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "addi                 %[M], %[M], -1                  \n\t" \
        "blez                 %[M], _FUNC_END%=               \n\t" \
        "vse8.v               v27, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "addi                 %[M], %[M], -1                  \n\t" \
        "blez                 %[M], _FUNC_END%=               \n\t" \
        "vse8.v               v28, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "addi                 %[M], %[M], -1                  \n\t" \
        "blez                 %[M], _FUNC_END%=               \n\t" \
        "vse8.v               v29, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "addi                 %[M], %[M], -1                  \n\t" \
        "blez                 %[M], _FUNC_END%=               \n\t" \
        "vse8.v               v30, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "addi                 %[M], %[M], -1                  \n\t" \
        "blez                 %[M], _FUNC_END%=               \n\t" \
        "vse8.v               v31, (%[C])                     \n\t" \
        "_FUNC_END%=:                                         \n\t"
// clang-format on

template <typename OutType>
SPINE_FORCE_INLINE void _spe_sliding_gemm_impl_16x32c16s3_conv3x3_stride1(size_t          m,
                                                                          size_t          n,
                                                                          size_t          kc,
                                                                          const int8_t *  a,
                                                                          const void *    w,
                                                                          const void *    bias,
                                                                          const int32_t * cols_sum,
                                                                          const float *   scale,
                                                                          OutType *       c,
                                                                          size_t          feature_stride_1,
                                                                          size_t          feature_stride_2,
                                                                          size_t          c_stride,
                                                                          int32_t         min_value,
                                                                          int32_t         max_value,
                                                                          int32_t         zero_point,
                                                                          float           min_f,
                                                                          float           max_f) {
    SPE_ASSERT(m <= 16);
    SPE_ASSERT(n <= 32);
    SPE_ASSERT(kc != 0);

    if constexpr (std::is_same_v<OutType, int8_t>) {
        (void) min_f;
        (void) max_f;
        __asm__ volatile(IME2_CONV3X3_S1_BODY IME2_CONV3X3_S1_RQ_TAIL
                         : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w), [COLS_SUM] "+r"(cols_sum),
                           [SCALE] "+r"(scale), [BIAS] "+r"(bias)
                         : [MIN] "r"(min_value), [MAX] "r"(max_value), [ZP] "r"(zero_point), [KC] "r"(kc),
                           [FS2] "r"(feature_stride_2), [FS1] "r"(feature_stride_1), [CS] "r"(c_stride)
                         : "memory", "cc", "t0", "t2", "t3", "t4", "t5", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "v0",
                           "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
                           "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
                           "v28", "v29", "v30", "v31");
    } else if constexpr (std::is_same_v<OutType, float>) {
        (void) min_value;
        (void) max_value;
        (void) zero_point;
        __asm__ volatile(
            IME2_CONV3X3_S1_BODY IME2_CONV2D_REPACK_M16N32_F32 IME2_CONV2D_CLAMP_M16N32_F32 IME2_CONV2D_STORE_M16(
                "vse32.v", "e32, m1")
            : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w), [COLS_SUM] "+r"(cols_sum),
              [SCALE] "+r"(scale), [BIAS] "+r"(bias)
            : [MIN_F] "f"(min_f), [MAX_F] "f"(max_f), [KC] "r"(kc), [FS2] "r"(feature_stride_2),
              [FS1] "r"(feature_stride_1), [CS] "r"(c_stride)
            : "memory", "cc", "t0", "t2", "t3", "t4", "t5", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "v0", "v1", "v2",
              "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18",
              "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
    } else {
        (void) min_value;
        (void) max_value;
        (void) zero_point;
        __asm__ volatile(IME2_CONV3X3_S1_BODY IME2_CONV2D_REPACK_M16N32_F32 IME2_CONV2D_CLAMP_M16N32_F32
                             IME2_CONV2D_F32_TO_F16_M16N32 IME2_CONV2D_STORE_M16("vse16.v", "e16, mf2")
                         : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w), [COLS_SUM] "+r"(cols_sum),
                           [SCALE] "+r"(scale), [BIAS] "+r"(bias)
                         : [MIN_F] "f"(min_f), [MAX_F] "f"(max_f), [KC] "r"(kc), [FS2] "r"(feature_stride_2),
                           [FS1] "r"(feature_stride_1), [CS] "r"(c_stride)
                         : "memory", "cc", "t0", "t2", "t3", "t4", "t5", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "v0",
                           "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
                           "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
                           "v28", "v29", "v30", "v31");
    }
}

#undef IME2_CONV3X3_S1_BODY
#undef IME2_CONV3X3_S1_RQ_TAIL

// clang-format off
#define IME2_CONV3X3_S2_BODY \
        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t" \
        "vle32.v              v0, (%[COLS_SUM])               \n\t" \
        "li                   t3, 3                           \n\t" \
        "smt.vpack.vv         v4, v0, v0, 2                   \n\t" \
        "smt.vpack.vv         v6, v4, v4, 3                   \n\t" \
        "smt.vpack.vv         v8, v5, v5, 3                   \n\t" \
        "smt.vpack.vv         v16, v6, v6, 3                  \n\t" \
        "smt.vpack.vv         v24, v6, v6, 3                  \n\t" \
        "smt.vpack.vv         v18, v7, v7, 3                  \n\t" \
        "smt.vpack.vv         v26, v7, v7, 3                  \n\t" \
        "smt.vpack.vv         v20, v8, v8, 3                  \n\t" \
        "smt.vpack.vv         v28, v8, v8, 3                  \n\t" \
        "smt.vpack.vv         v22, v9, v9, 3                  \n\t" \
        "smt.vpack.vv         v30, v9, v9, 3                  \n\t" \
        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t" \
        "li                   s1, 4608-128*9                  \n\t" \
        "andi                 t5, %[KC], 1                    \n\t" \
        "li                   t4, 6                           \n\t" \
        "bgt                  %[M], t4, _M_GT6%=              \n\t" \
        "li                   t2, 2                           \n\t" \
        "beq                  %[KC], t2, _K2_EQ32_BR4%=       \n\t" \
        "li                   t2, 1                           \n\t" \
        "beq                  %[KC], t2, _K1_EQ16_BR5%=       \n\t" \
        "j                    _K2_GT32_BR3%=                  \n\t" \
        "_M_GT6%=:                                            \n\t" \
        "li                   t2, 2                           \n\t" \
        "beq                  %[KC], t2, _K2_EQ32_BR1%=       \n\t" \
        "li                   t2, 1                           \n\t" \
        "beq                  %[KC], t2, _K1_EQ16_BR2%=       \n\t" \
        "_K2_GT32_BR0%=:                                      \n\t" \
        "_KH3_BR0_LPST%=:                                     \n\t" \
        "mv                   s2, %[W]                        \n\t" \
        "addi                 s3, %[W], 128*1                 \n\t" \
        "addi                 s4, %[W], 128*2                 \n\t" \
        "mv                   a1, %[A]                        \n\t" \
        "addi                 a2, %[A], 8*16                  \n\t" \
        "add                  a3, %[A], %[FS2]                \n\t" \
        "add                  %[A], %[A], %[FS1]              \n\t" \
        "srli                 t2, %[KC], 1                    \n\t" \
        CONV2D3X3H1_PRELOAD \
        "addi                 t2, t2, -1                      \n\t" \
        "beqz                 t2, _KC2_BR0_LPND%=             \n\t" \
        "_KC2_BR0_LPST%=:                                     \n\t" \
        CONV2D3X3H1_M2N4K2EXP_P1 \
            CONV2D3X3H1_M2N4K2EXP_P2 \
        "addi                 t2, t2, -1                      \n\t" \
        "bgtz                 t2, _KC2_BR0_LPST%=             \n\t" \
        "_KC2_BR0_LPND%=:                                     \n\t" \
        CONV2D3X3H1_M2N4K2EXP_P1 \
            CONV2D3X3H1_M2N4K2EXP_TAIL \
        "beqz                 t5, _KC2_BR0_EVEN_KC%=          \n\t" \
        CONV2D3X3H1_PRELOAD CONV2D3X3H1_M2N4K1EXP \
        "_KC2_BR0_EVEN_KC%=:                                  \n\t" \
        "addi                 %[W], %[W], 3*32*16             \n\t" \
        "addi                 t3, t3, -1                      \n\t" \
        "bgtz                 t3, _KH3_BR0_LPST%=             \n\t" \
        "_KH3_BR0_LPND%=:                                     \n\t" \
        "j                    _POST_PROC%=                    \n\t" \
        "_K2_EQ32_BR1%=:                                      \n\t" \
        "_KH3_BR1_LPST%=:                                     \n\t" \
        "mv                   s2, %[W]                        \n\t" \
        "addi                 s3, %[W], 128*1                 \n\t" \
        "addi                 s4, %[W], 128*2                 \n\t" \
        "mv                   a1, %[A]                        \n\t" \
        "addi                 a2, %[A], 8*16                  \n\t" \
        "add                  a3, %[A], %[FS2]                \n\t" \
        "add                  %[A], %[A], %[FS1]              \n\t" \
        CONV2D3X3H1_PRELOAD \
            CONV2D3X3H1_M2N4K2EXP_P1 \
                CONV2D3X3H1_M2N4K2EXP_TAIL \
        "addi                 %[W], %[W], 3*32*16             \n\t" \
        "addi                 t3, t3, -1                      \n\t" \
        "bgtz                 t3, _KH3_BR1_LPST%=             \n\t" \
        "_KH3_BR1_LPND%=:                                     \n\t" \
        "andi                 t2, %[KC], 1                    \n\t" \
        "beqz                 t2, _POST_PROC%=                \n\t" \
        "_K1_EQ16_BR2%=:                                      \n\t" \
        "_KH3_BR2_LPST%=:                                     \n\t" \
        "mv                   s2, %[W]                        \n\t" \
        "addi                 s3, %[W], 128*1                 \n\t" \
        "addi                 s4, %[W], 128*2                 \n\t" \
        "mv                   a1, %[A]                        \n\t" \
        "addi                 a2, %[A], 8*16                  \n\t" \
        "add                  a3, %[A], %[FS2]                \n\t" \
        "add                  %[A], %[A], %[FS1]              \n\t" \
        CONV2D3X3H1_PRELOAD CONV2D3X3H1_M2N4K1EXP \
        "addi                 %[W], %[W], 3*32*16             \n\t" \
        "addi                 t3, t3, -1                      \n\t" \
        "bgtz                 t3, _KH3_BR2_LPST%=             \n\t" \
        "_KH3_BR2_LPND%=:                                     \n\t" \
        "j                    _POST_PROC%=                    \n\t" \
        "_K2_GT32_BR3%=:                                      \n\t" \
        "_KH3_BR3_LPST%=:                                     \n\t" \
        "mv                   s2, %[W]                        \n\t" \
        "addi                 s3, %[W], 128*1                 \n\t" \
        "addi                 s4, %[W], 128*2                 \n\t" \
        "mv                   a1, %[A]                        \n\t" \
        "addi                 a2, %[A], 8*16                  \n\t" \
        "add                  a3, %[A], %[FS2]                \n\t" \
        "add                  %[A], %[A], %[FS1]              \n\t" \
        "srli                 t2, %[KC], 1                    \n\t" \
        CONV2D3X3H1_PRELOAD_MT_LE14 \
        "addi                 t2, t2, -1                      \n\t" \
        "beqz                 t2, _KC2_BR3_LPND%=             \n\t" \
        "_KC2_BR3_LPST%=:                                     \n\t" \
        CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 \
            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2 \
        "addi                 t2, t2, -1                      \n\t" \
        "bgtz                 t2, _KC2_BR3_LPST%=             \n\t" \
        "_KC2_BR3_LPND%=:                                     \n\t" \
        CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 \
            CONV2D3X3H1_M2N4K2EXP_TAIL \
        "beqz                 t5, _KC2_BR3_EVEN_KC%=          \n\t" \
        CONV2D3X3H1_PRELOAD \
            CONV2D3X3H1_M2N4K1EXP \
        "_KC2_BR3_EVEN_KC%=:                                  \n\t" \
        "addi                 %[W], %[W], 3*32*16             \n\t" \
        "addi                 t3, t3, -1                      \n\t" \
        "bgtz                 t3, _KH3_BR3_LPST%=             \n\t" \
        "_KH3_BR3_LPND%=:                                     \n\t" \
        "j                    _POST_PROC%=                    \n\t" \
        "_K2_EQ32_BR4%=:                                      \n\t" \
        "_KH3_BR4_LPST%=:                                     \n\t" \
        "mv                   s2, %[W]                        \n\t" \
        "addi                 s3, %[W], 128*1                 \n\t" \
        "addi                 s4, %[W], 128*2                 \n\t" \
        "mv                   a1, %[A]                        \n\t" \
        "addi                 a2, %[A], 8*16                  \n\t" \
        "add                  a3, %[A], %[FS2]                \n\t" \
        "add                  %[A], %[A], %[FS1]              \n\t" \
        CONV2D3X3H1_PRELOAD_MT_LE14 \
            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1 \
                CONV2D3X3H1_M2N4K2EXP_TAIL \
        "addi                 %[W], %[W], 3*32*16             \n\t" \
        "addi                 t3, t3, -1                      \n\t" \
        "bgtz                 t3, _KH3_BR4_LPST%=             \n\t" \
        "_KH3_BR4_LPND%=:                                     \n\t" \
        "andi                 t2, %[KC], 1                    \n\t" \
        "beqz                 t2, _POST_PROC%=                \n\t" \
        "_K1_EQ16_BR5%=:                                      \n\t" \
        "_KH3_BR5_LPST%=:                                     \n\t" \
        "mv                   s2, %[W]                        \n\t" \
        "addi                 s3, %[W], 128*1                 \n\t" \
        "addi                 s4, %[W], 128*2                 \n\t" \
        "mv                   a1, %[A]                        \n\t" \
        "addi                 a2, %[A], 8*16                  \n\t" \
        "add                  a3, %[A], %[FS2]                \n\t" \
        "add                  %[A], %[A], %[FS1]              \n\t" \
        CONV2D3X3H1_PRELOAD_MT_LE14 \
            CONV2D3X3H1_M2N4K1EXP \
        "addi                 %[W], %[W], 3*32*16             \n\t" \
        "addi                 t3, t3, -1                      \n\t" \
        "bgtz                 t3, _KH3_BR5_LPST%=             \n\t" \
        "_KH3_BR5_LPND%=:                                     \n\t" \
        "_POST_PROC%=:                                        \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t" \
        "vle32.v              v0, (%[SCALE])                  \n\t" \
        "smt.vpack.vv         v4, v0, v0, 2                   \n\t" \
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t" \
        "vfcvt.f.x.v          v16, v16                        \n\t" \
        "vfcvt.f.x.v          v24, v24                        \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t" \
        "smt.vpack.vv         v6, v4, v4, 3                   \n\t" \
        "smt.vpack.vv         v0, v5, v5, 3                   \n\t" \
        "smt.vpack.vv         v8, v6, v6, 3                   \n\t" \
        "smt.vpack.vv         v10, v7, v7, 3                  \n\t" \
        "smt.vpack.vv         v12, v0, v0, 3                  \n\t" \
        "smt.vpack.vv         v14, v1, v1, 3                  \n\t" \
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t" \
        "vfmul.vv             v16, v16, v8                    \n\t" \
        "vfmul.vv             v24, v24, v8                    \n\t" \
        "blez                 %[BIAS], CLIP%=                 \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t" \
        "vle32.v              v0, (%[BIAS])                   \n\t" \
        "smt.vpack.vv         v4, v0, v0, 2                   \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t" \
        "smt.vpack.vv         v6, v4, v4, 3                   \n\t" \
        "smt.vpack.vv         v0, v5, v5, 3                   \n\t" \
        "smt.vpack.vv         v8, v6, v6, 3                   \n\t" \
        "smt.vpack.vv         v10, v7, v7, 3                  \n\t" \
        "smt.vpack.vv         v12, v0, v0, 3                  \n\t" \
        "smt.vpack.vv         v14, v1, v1, 3                  \n\t" \
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t" \
        "vfadd.vv             v16, v16, v8                    \n\t" \
        "vfadd.vv             v24, v24, v8                    \n\t" \
        "CLIP%=:                                              \n\t"
#define IME2_CONV3X3_S2_RQ_TAIL \
        "vfcvt.x.f.v          v16, v16                        \n\t" \
        "vfcvt.x.f.v          v24, v24                        \n\t" \
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t" \
        "vadd.vx              v16, v16, %[ZP]                 \n\t" \
        "vadd.vx              v24, v24, %[ZP]                 \n\t" \
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t" \
        "vmax.vx              v16, v16, %[MIN]                \n\t" \
        "vmax.vx              v24, v24, %[MIN]                \n\t" \
        "vmin.vx              v16, v16, %[MAX]                \n\t" \
        "vmin.vx              v24, v24, %[MAX]                \n\t" \
        "vsetvli              t0, zero, e16, m1, tu, mu       \n\t" \
        "smt.vnspack.vv       v0, v16, v18, 2                 \n\t" \
        "smt.vnspack.vv       v1, v20, v22, 2                 \n\t" \
        "smt.vnspack.vv       v2, v17, v19, 2                 \n\t" \
        "smt.vnspack.vv       v3, v21, v23, 2                 \n\t" \
        "smt.vnspack.vv       v4, v24, v26, 2                 \n\t" \
        "smt.vnspack.vv       v5, v28, v30, 2                 \n\t" \
        "smt.vnspack.vv       v6, v25, v27, 2                 \n\t" \
        "smt.vnspack.vv       v7, v29, v31, 2                 \n\t" \
        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t" \
        "smt.vnspack.vv       v8, v0, v1, 2                   \n\t" \
        "smt.vnspack.vv       v9, v2, v3, 2                   \n\t" \
        "smt.vnspack.vv       v10, v4, v5, 2                  \n\t" \
        "smt.vnspack.vv       v11, v6, v7, 2                  \n\t" \
        "vsetvli              t0, zero, e32, mf4, tu, mu      \n\t" \
        "vmv.v.v              v16, v8                         \n\t" \
        "vmv.v.v              v20, v9                         \n\t" \
        "vmv.v.v              v24, v10                        \n\t" \
        "vmv.v.v              v28, v11                        \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t" \
        "vslidedown.vi        v18, v8, 16                     \n\t" \
        "vslidedown.vi        v22, v9, 16                     \n\t" \
        "vslidedown.vi        v26, v10, 16                    \n\t" \
        "vslidedown.vi        v30, v11, 16                    \n\t" \
        "li                   t2, 8                           \n\t" \
        "blt                  %[M], t2, _ST_M_LT8_BR1%=       \n\t" \
        "_ST_M_EQ8_BR0%=:                                     \n\t" \
        "vsetvli              t0, %[N], e8, mf4, tu, mu       \n\t" \
        "vse8.v               v16, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v18, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v20, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v22, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v24, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v26, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v28, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v30, (%[C])                     \n\t" \
        "j                    _FUNC_END%=                     \n\t" \
        "_ST_M_LT8_BR1%=:                                     \n\t" \
        "vsetvli              t0, %[N], e8, mf4, tu, mu       \n\t" \
        "vse8.v               v16, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "addi                 %[M], %[M], -1                  \n\t" \
        "blez                 %[M], _FUNC_END%=               \n\t" \
        "vse8.v               v18, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "addi                 %[M], %[M], -1                  \n\t" \
        "blez                 %[M], _FUNC_END%=               \n\t" \
        "vse8.v               v20, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "addi                 %[M], %[M], -1                  \n\t" \
        "blez                 %[M], _FUNC_END%=               \n\t" \
        "vse8.v               v22, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "addi                 %[M], %[M], -1                  \n\t" \
        "blez                 %[M], _FUNC_END%=               \n\t" \
        "vse8.v               v24, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "addi                 %[M], %[M], -1                  \n\t" \
        "blez                 %[M], _FUNC_END%=               \n\t" \
        "vse8.v               v26, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "addi                 %[M], %[M], -1                  \n\t" \
        "blez                 %[M], _FUNC_END%=               \n\t" \
        "vse8.v               v28, (%[C])                     \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "addi                 %[M], %[M], -1                  \n\t" \
        "blez                 %[M], _FUNC_END%=               \n\t" \
        "vse8.v               v30, (%[C])                     \n\t" \
        "_FUNC_END%=:                                         \n\t"
// clang-format on

template <typename OutType>
SPINE_FORCE_INLINE void _spe_sliding_gemm_impl_16x32c16s3_conv3x3_stride2(size_t          m,
                                                                          size_t          n,
                                                                          size_t          kc,
                                                                          const int8_t *  a,
                                                                          const void *    w,
                                                                          const void *    bias,
                                                                          const int32_t * cols_sum,
                                                                          const float *   scale,
                                                                          OutType *       c,
                                                                          size_t          feature_stride_1,
                                                                          size_t          feature_stride_2,
                                                                          size_t          c_stride,
                                                                          int32_t         min_value,
                                                                          int32_t         max_value,
                                                                          int32_t         zero_point,
                                                                          float           min_f,
                                                                          float           max_f) {
    SPE_ASSERT(m <= 8);
    SPE_ASSERT(n <= 32);
    SPE_ASSERT(kc != 0);

    if constexpr (std::is_same_v<OutType, int8_t>) {
        (void) min_f;
        (void) max_f;
        __asm__ volatile(IME2_CONV3X3_S2_BODY IME2_CONV3X3_S2_RQ_TAIL
                         : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w), [COLS_SUM] "+r"(cols_sum),
                           [SCALE] "+r"(scale), [BIAS] "+r"(bias)
                         : [MIN] "r"(min_value), [MAX] "r"(max_value), [ZP] "r"(zero_point), [KC] "r"(kc),
                           [FS2] "r"(feature_stride_2), [FS1] "r"(feature_stride_1), [CS] "r"(c_stride)
                         : "memory", "cc", "t0", "t2", "t3", "t4", "t5", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "v0",
                           "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
                           "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
                           "v28", "v29", "v30", "v31");
    } else if constexpr (std::is_same_v<OutType, float>) {
        (void) min_value;
        (void) max_value;
        (void) zero_point;
        __asm__ volatile(
            IME2_CONV3X3_S2_BODY IME2_CONV2D_REPACK_M16N32_F32 IME2_CONV2D_CLAMP_M16N32_F32 IME2_CONV2D_STORE_M8_EVEN(
                "vse32.v", "e32, m1")
            : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w), [COLS_SUM] "+r"(cols_sum),
              [SCALE] "+r"(scale), [BIAS] "+r"(bias)
            : [MIN_F] "f"(min_f), [MAX_F] "f"(max_f), [KC] "r"(kc), [FS2] "r"(feature_stride_2),
              [FS1] "r"(feature_stride_1), [CS] "r"(c_stride)
            : "memory", "cc", "t0", "t2", "t3", "t4", "t5", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "v0", "v1", "v2",
              "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18",
              "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
    } else {
        (void) min_value;
        (void) max_value;
        (void) zero_point;
        __asm__ volatile(IME2_CONV3X3_S2_BODY IME2_CONV2D_REPACK_M16N32_F32 IME2_CONV2D_CLAMP_M16N32_F32
                             IME2_CONV2D_F32_TO_F16_M8N32_EVEN IME2_CONV2D_STORE_M8_EVEN("vse16.v", "e16, mf2")
                         : [M] "+r"(m), [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w), [COLS_SUM] "+r"(cols_sum),
                           [SCALE] "+r"(scale), [BIAS] "+r"(bias)
                         : [MIN_F] "f"(min_f), [MAX_F] "f"(max_f), [KC] "r"(kc), [FS2] "r"(feature_stride_2),
                           [FS1] "r"(feature_stride_1), [CS] "r"(c_stride)
                         : "memory", "cc", "t0", "t2", "t3", "t4", "t5", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "v0",
                           "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
                           "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
                           "v28", "v29", "v30", "v31");
    }
}

#undef IME2_CONV3X3_S2_BODY
#undef IME2_CONV3X3_S2_RQ_TAIL

// clang-format off
#define IME2_CONV3X3_H1M8_BODY \
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t" \
        "vle32.v              v0, (%[COLS_SUM])                \n\t" \
        "li                   t3, 3                            \n\t" \
        "li                   t5, 8*16*4*7                     \n\t" \
        "smt.vpack.vv         v4, v0, v0, 2                    \n\t" \
        "smt.vpack.vv         v6, v4, v4, 3                    \n\t" \
        "smt.vpack.vv         v8, v5, v5, 3                    \n\t" \
        "smt.vpack.vv         v24, v6, v6, 3                   \n\t" \
        "smt.vpack.vv         v26, v7, v7, 3                   \n\t" \
        "smt.vpack.vv         v28, v8, v8, 3                   \n\t" \
        "smt.vpack.vv         v30, v9, v9, 3                   \n\t" \
        "vsetvli              t0, zero, e8, m1, tu, mu         \n\t" \
        ".align               4                                \n\t" \
        "START%=:                                              \n\t" \
        "addi                 s1, %[W], 0                      \n\t" \
        "addi                 s2, %[W], 8*16                   \n\t" \
        "addi                 s3, %[W], 8*16*2                 \n\t" \
        "addi                 s4, %[W], 8*16*3                 \n\t" \
        "addi                 a1, %[A], 0                      \n\t" \
        "add                  a2, a1, %[ATS]                   \n\t" \
        "srli                 t2, %[KC], 2                     \n\t" \
        "blez                 t2, TAIL_8x8x2c8s3_KC1%=         \n\t" \
        PRELOAD_H1M8N32K16_P1 PRELOAD_H1M8N32K16_P2 \
        "addi                 t2, t2, -1                       \n\t" \
        "blez                 t2, TAIL_8x8x2c8s3_KC4%=         \n\t" \
        "MAINLOOP_8x8x2c8s3_KC4%=:                             \n\t" \
        CONV2D3X3H2_H1M8N32K16_M1 CONV2D3X3H2_H1M8N32K16_M2 \
            CONV2D3X3H2_H1M8N32K16_M3 CONV2D3X3H2_H1M8N32K16_M4 \
        "addi                 t2, t2, -1                       \n\t" \
        "bgtz                 t2, MAINLOOP_8x8x2c8s3_KC4%=     \n\t" \
        "TAIL_8x8x2c8s3_KC4%=:                                 \n\t" \
        CONV2D3X3H2_H1M8N32K16_M1 CONV2D3X3H2_H1M8N32K16_M2 \
            CONV2D3X3H2_H1M8N32K16_E3 CONV2D3X3H2_H1M8N32K16_E4 \
        "TAIL_8x8x2c8s3_KC1%=:                                 \n\t" \
        "andi                 t2, %[KC], 3                     \n\t" \
        "blez                 t2, SLIDEDOWN%=                  \n\t" \
        "TAILLOOP_8x8x2c8s3_KC1%=:                             \n\t" \
        PRELOAD_H1M8N32K16_P1 \
            CONV2D3X3H2_H1M8N32K16_T \
        "addi                 t2, t2, -1                       \n\t" \
        "bgtz                 t2, TAILLOOP_8x8x2c8s3_KC1%=     \n\t" \
        "SLIDEDOWN%=:                                          \n\t" \
        "addi                 t3, t3, -1                       \n\t" \
        "addi                 %[W], %[W], 3*16*32              \n\t" \
        "add                  %[A], %[A], %[ARS]               \n\t" \
        "bgtz                 t3, START%=                      \n\t" \
        "POST_PROCESS%=:                                       \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t" \
        "vle32.v              v0, (%[SCALE])                   \n\t" \
        "smt.vpack.vv         v4, v0, v0, 2                    \n\t" \
        "smt.vpack.vv         v6, v4, v4, 3                    \n\t" \
        "smt.vpack.vv         v0, v5, v5, 3                    \n\t" \
        "smt.vpack.vv         v8, v6, v6, 3                    \n\t" \
        "smt.vpack.vv         v10, v7, v7, 3                   \n\t" \
        "smt.vpack.vv         v12, v0, v0, 3                   \n\t" \
        "smt.vpack.vv         v14, v1, v1, 3                   \n\t" \
        "vsetvli              t0, zero, e32, m8, tu, mu        \n\t" \
        "vfcvt.f.x.v          v24, v24                         \n\t" \
        "vfmul.vv             v24, v24, v8                     \n\t" \
        "blez                 %[BIAS], CLIP%=                  \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t" \
        "vle32.v              v0, (%[BIAS])                    \n\t" \
        "smt.vpack.vv         v4, v0, v0, 2                    \n\t" \
        "smt.vpack.vv         v6, v4, v4, 3                    \n\t" \
        "smt.vpack.vv         v0, v5, v5, 3                    \n\t" \
        "smt.vpack.vv         v8, v6, v6, 3                    \n\t" \
        "smt.vpack.vv         v10, v7, v7, 3                   \n\t" \
        "smt.vpack.vv         v12, v0, v0, 3                   \n\t" \
        "smt.vpack.vv         v14, v1, v1, 3                   \n\t" \
        "vsetvli              t0, zero, e32, m8, tu, mu        \n\t" \
        "vfadd.vv             v24, v24, v8                     \n\t" \
        "CLIP%=:                                               \n\t"
#define IME2_CONV3X3_H1M8_RQ_TAIL \
        "vfcvt.x.f.v          v24, v24                         \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu        \n\t" \
        "srai                 s1, %[ZP], 16                    \n\t" \
        "srai                 s2, %[ZP], 8                     \n\t" \
        "andi                 s3, %[ZP], 0xff                  \n\t" \
        "andi                 s2, s2, 0xff                     \n\t" \
        "smt.vpack.vv         v8, v24, v26, 2                  \n\t" \
        "smt.vpack.vv         v10, v28, v30, 2                 \n\t" \
        "smt.vpack.vv         v12, v25, v27, 2                 \n\t" \
        "smt.vpack.vv         v14, v29, v31, 2                 \n\t" \
        "smt.vpack.vv         v24, v8, v10, 3                  \n\t" \
        "smt.vpack.vv         v26, v9, v11, 3                  \n\t" \
        "smt.vpack.vv         v28, v12, v14, 3                 \n\t" \
        "smt.vpack.vv         v30, v13, v15, 3                 \n\t" \
        "vsetvli              t0, zero, e16, mf2, tu, mu       \n\t" \
        "vnclip.wx            v24, v24, zero                   \n\t" \
        "vnclip.wx            v25, v25, zero                   \n\t" \
        "vnclip.wx            v26, v26, zero                   \n\t" \
        "vnclip.wx            v27, v27, zero                   \n\t" \
        "vnclip.wx            v28, v28, zero                   \n\t" \
        "vnclip.wx            v29, v29, zero                   \n\t" \
        "vnclip.wx            v30, v30, zero                   \n\t" \
        "vnclip.wx            v31, v31, zero                   \n\t" \
        "vsadd.vx             v24, v24, s1                     \n\t" \
        "vsadd.vx             v25, v25, s1                     \n\t" \
        "vsadd.vx             v26, v26, s1                     \n\t" \
        "vsadd.vx             v27, v27, s1                     \n\t" \
        "vsadd.vx             v28, v28, s1                     \n\t" \
        "vsadd.vx             v29, v29, s1                     \n\t" \
        "vsadd.vx             v30, v30, s1                     \n\t" \
        "vsadd.vx             v31, v31, s1                     \n\t" \
        "vsetvli              t0, zero, e8, mf4, tu, mu        \n\t" \
        "vnclip.wx            v24, v24, zero                   \n\t" \
        "vnclip.wx            v25, v25, zero                   \n\t" \
        "vnclip.wx            v26, v26, zero                   \n\t" \
        "vnclip.wx            v27, v27, zero                   \n\t" \
        "vnclip.wx            v28, v28, zero                   \n\t" \
        "vnclip.wx            v29, v29, zero                   \n\t" \
        "vnclip.wx            v30, v30, zero                   \n\t" \
        "vnclip.wx            v31, v31, zero                   \n\t" \
        "vmax.vx              v24, v24, s3                     \n\t" \
        "vmax.vx              v25, v25, s3                     \n\t" \
        "vmax.vx              v26, v26, s3                     \n\t" \
        "vmax.vx              v27, v27, s3                     \n\t" \
        "vmax.vx              v28, v28, s3                     \n\t" \
        "vmax.vx              v29, v29, s3                     \n\t" \
        "vmax.vx              v30, v30, s3                     \n\t" \
        "vmax.vx              v31, v31, s3                     \n\t" \
        "vmin.vx              v24, v24, s2                     \n\t" \
        "vmin.vx              v25, v25, s2                     \n\t" \
        "vmin.vx              v26, v26, s2                     \n\t" \
        "vmin.vx              v27, v27, s2                     \n\t" \
        "vmin.vx              v28, v28, s2                     \n\t" \
        "vmin.vx              v29, v29, s2                     \n\t" \
        "vmin.vx              v30, v30, s2                     \n\t" \
        "vmin.vx              v31, v31, s2                     \n\t" \
        "li                   t2, 7                            \n\t" \
        "vsetvli              t0, %[N], e8, mf4, tu, mu        \n\t" \
        "bge                  %[M], t2, SAVE_M7%=              \n\t" \
        "addi                 a2, %[C], 0                      \n\t" \
        "vse8.v               v24, (a2)                        \n\t" \
        "add                  a2, a2, %[CS]                    \n\t" \
        "addi                 %[M], %[M], -1                   \n\t" \
        "blez                 %[M], QUIT%=                     \n\t" \
        "vse8.v               v25, (a2)                        \n\t" \
        "add                  a2, a2, %[CS]                    \n\t" \
        "addi                 %[M], %[M], -1                   \n\t" \
        "blez                 %[M], QUIT%=                     \n\t" \
        "vse8.v               v26, (a2)                        \n\t" \
        "add                  a2, a2, %[CS]                    \n\t" \
        "addi                 %[M], %[M], -1                   \n\t" \
        "blez                 %[M], QUIT%=                     \n\t" \
        "vse8.v               v27, (a2)                        \n\t" \
        "add                  a2, a2, %[CS]                    \n\t" \
        "addi                 %[M], %[M], -1                   \n\t" \
        "blez                 %[M], QUIT%=                     \n\t" \
        "vse8.v               v28, (a2)                        \n\t" \
        "add                  a2, a2, %[CS]                    \n\t" \
        "addi                 %[M], %[M], -1                   \n\t" \
        "blez                 %[M], QUIT%=                     \n\t" \
        "vse8.v               v29, (a2)                        \n\t" \
        "add                  a2, a2, %[CS]                    \n\t" \
        "addi                 %[M], %[M], -1                   \n\t" \
        "blez                 %[M], QUIT%=                     \n\t" \
        "vse8.v               v30, (a2)                        \n\t" \
        "add                  a2, a2, %[CS]                    \n\t" \
        "addi                 %[M], %[M], -1                   \n\t" \
        "blez                 %[M], QUIT%=                     \n\t" \
        "vse8.v               v31, (a2)                        \n\t" \
        "jal                  x0, QUIT%=                       \n\t" \
        "SAVE_M7%=:                                            \n\t" \
        "addi                 a1, %[C], 0                      \n\t" \
        "add                  a2, %[C], %[CS]                  \n\t" \
        "add                  t3, a2, %[CS]                    \n\t" \
        "add                  t5, t3, %[CS]                    \n\t" \
        "add                  s1, t5, %[CS]                    \n\t" \
        "add                  s2, s1, %[CS]                    \n\t" \
        "add                  s3, s2, %[CS]                    \n\t" \
        "add                  s4, s3, %[CS]                    \n\t" \
        "vse8.v               v24, (a1)                        \n\t" \
        "vse8.v               v25, (a2)                        \n\t" \
        "vse8.v               v26, (t3)                        \n\t" \
        "vse8.v               v27, (t5)                        \n\t" \
        "vse8.v               v28, (s1)                        \n\t" \
        "vse8.v               v29, (s2)                        \n\t" \
        "vse8.v               v30, (s3)                        \n\t" \
        "ble                  %[M], t2, QUIT%=                 \n\t" \
        "SAVE_M8%=:                                            \n\t" \
        "vse8.v               v31, (s4)                        \n\t" \
        "jal                  x0, QUIT%=                       \n\t" \
        "QUIT%=:                                               \n\t"
// clang-format on

template <typename OutType>
SPINE_FORCE_INLINE void _spe_sliding_gemm_impl_h1m8n32k16_conv3x3_s1(size_t          m,
                                                                     size_t          n,
                                                                     size_t          kc,
                                                                     const int8_t *  a,
                                                                     const void *    w,
                                                                     const void *    bias,
                                                                     const int32_t * cols_sum,
                                                                     const float *   scale,
                                                                     OutType *       c,
                                                                     size_t          a_row_stride,
                                                                     size_t          a_tile_stride,
                                                                     size_t          c_row_stride,
                                                                     size_t          c_channel_stride,
                                                                     int32_t         zero_point,
                                                                     float           min_f,
                                                                     float           max_f) {
    (void) c_row_stride;
    if constexpr (std::is_same_v<OutType, int8_t>) {
        (void) min_f;
        (void) max_f;
        __asm__ volatile(IME2_CONV3X3_H1M8_BODY IME2_CONV3X3_H1M8_RQ_TAIL
                         : [M] "+r"(m), [A] "+r"(a), [W] "+r"(w)
                         : [ZP] "r"(zero_point), [KC] "r"(kc), [ATS] "r"(a_tile_stride), [ARS] "r"(a_row_stride),
                           [CS] "r"(c_channel_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias), [SCALE] "r"(scale),
                           [N] "r"(n), [C] "r"(c)
                         : "memory", "cc", "t0", "t2", "t3", "t5", "a1", "a2", "s1", "s2", "s3", "s4", "v0", "v1", "v2",
                           "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
                           "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29",
                           "v30", "v31");
    } else if constexpr (std::is_same_v<OutType, float>) {
        (void) zero_point;
        __asm__ volatile(IME2_CONV3X3_H1M8_BODY IME2_CONV2D_REPACK_M8N32_HI_F32 IME2_CONV2D_CLAMP_M8N32_HI_F32
                             IME2_CONV2D_STORE_H1M8("vse32.v", "e32, m1")
                         : [M] "+r"(m), [A] "+r"(a), [W] "+r"(w)
                         : [MIN_F] "f"(min_f), [MAX_F] "f"(max_f), [KC] "r"(kc), [ATS] "r"(a_tile_stride),
                           [ARS] "r"(a_row_stride), [CS] "r"(c_channel_stride), [COLS_SUM] "r"(cols_sum),
                           [BIAS] "r"(bias), [SCALE] "r"(scale), [N] "r"(n), [C] "r"(c)
                         : "memory", "cc", "t0", "t2", "t3", "t5", "a1", "a2", "s1", "s2", "s3", "s4", "v0", "v1", "v2",
                           "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
                           "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29",
                           "v30", "v31");
    } else {
        (void) zero_point;
        __asm__ volatile(IME2_CONV3X3_H1M8_BODY IME2_CONV2D_REPACK_M8N32_HI_F32 IME2_CONV2D_CLAMP_M8N32_HI_F32
                             IME2_CONV2D_F32_TO_F16_M8N32_HI IME2_CONV2D_STORE_H1M8("vse16.v", "e16, mf2")
                         : [M] "+r"(m), [A] "+r"(a), [W] "+r"(w)
                         : [MIN_F] "f"(min_f), [MAX_F] "f"(max_f), [KC] "r"(kc), [ATS] "r"(a_tile_stride),
                           [ARS] "r"(a_row_stride), [CS] "r"(c_channel_stride), [COLS_SUM] "r"(cols_sum),
                           [BIAS] "r"(bias), [SCALE] "r"(scale), [N] "r"(n), [C] "r"(c)
                         : "memory", "cc", "t0", "t2", "t3", "t5", "a1", "a2", "s1", "s2", "s3", "s4", "v0", "v1", "v2",
                           "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
                           "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29",
                           "v30", "v31");
    }
}

#undef IME2_CONV3X3_H1M8_BODY
#undef IME2_CONV3X3_H1M8_RQ_TAIL

// clang-format off
#define IME2_CONV3X3_H2M8_BODY \
        "vsetvli              t2, zero, e32, m1, tu, mu        \n\t" \
        "vle32.v              v0, (%[COLS_SUM])                \n\t" \
        "li                   t3, 3                            \n\t" \
        "li                   t5, 8*16*4*7                     \n\t" \
        "smt.vpack.vv         v4, v0, v0, 2                    \n\t" \
        "smt.vpack.vv         v6, v4, v4, 3                    \n\t" \
        "smt.vpack.vv         v8, v5, v5, 3                    \n\t" \
        "smt.vpack.vv         v16, v6, v6, 3                   \n\t" \
        "smt.vpack.vv         v18, v7, v7, 3                   \n\t" \
        "smt.vpack.vv         v20, v8, v8, 3                   \n\t" \
        "smt.vpack.vv         v22, v9, v9, 3                   \n\t" \
        "smt.vpack.vv         v24, v6, v6, 3                   \n\t" \
        "smt.vpack.vv         v26, v7, v7, 3                   \n\t" \
        "smt.vpack.vv         v28, v8, v8, 3                   \n\t" \
        "smt.vpack.vv         v30, v9, v9, 3                   \n\t" \
        "vsetvli              t2, zero, e8, m1, tu, mu         \n\t" \
        ".align               4                                \n\t" \
        "START%=:                                              \n\t" \
        "addi                 s1, %[W], 0                      \n\t" \
        "addi                 s2, %[W], 8*16                   \n\t" \
        "addi                 s3, %[W], 8*16*2                 \n\t" \
        "addi                 s4, %[W], 8*16*3                 \n\t" \
        "addi                 a1, %[A], 0                      \n\t" \
        "add                  a3, %[A], %[ARS]                 \n\t" \
        "add                  a2, a1, %[ATS]                   \n\t" \
        "add                  a4, a3, %[ATS]                   \n\t" \
        "srli                 t2, %[KC], 2                     \n\t" \
        "blez                 t2, TAIL_8x8x2c8s3_KC1%=         \n\t" \
        CONV2D3X3H2_PRELOAD_H2M8N32K16 \
        "addi                 t2, t2, -1                       \n\t" \
        "blez                 t2, TAIL_8x8x2c8s3_KC4%=         \n\t" \
        "MAINLOOP_8x8x2c8s3_KC4%=:                             \n\t" \
        CONV2D3X3H2_H2M8N32K16_M1 CONV2D3X3H2_H2M8N32K16_M2 \
            CONV2D3X3H2_H2M8N32K16_M3 CONV2D3X3H2_H2M8N32K16_M4 \
        "addi                 t2, t2, -1                       \n\t" \
        "bgtz                 t2, MAINLOOP_8x8x2c8s3_KC4%=     \n\t" \
        "TAIL_8x8x2c8s3_KC4%=:                                 \n\t" \
        CONV2D3X3H2_H2M8N32K16_M1 CONV2D3X3H2_H2M8N32K16_M2 \
            CONV2D3X3H2_H2M8N32K16_M3 CONV2D3X3H2_H2M8N32K16_E4 \
        "TAIL_8x8x2c8s3_KC1%=:                                 \n\t" \
        "andi                 t2, %[KC], 3                     \n\t" \
        "blez                 t2, SLIDEDOWN%=                  \n\t" \
        "TAILLOOP_8x8x2c8s3_KC1%=:                             \n\t" \
        CONV2D3X3H2_PRELOAD_H2M8N32K16 \
            CONV2D3X3H2_H2M8N32K16_T \
        "addi                 t2, t2, -1                       \n\t" \
        "bgtz                 t2, TAILLOOP_8x8x2c8s3_KC1%=     \n\t" \
        "SLIDEDOWN%=:                                          \n\t" \
        "addi                 t3, t3, -1                       \n\t" \
        "addi                 %[W], %[W], 3*16*32              \n\t" \
        "add                  %[A], %[A], %[ARS]               \n\t" \
        "bgtz                 t3, START%=                      \n\t" \
        "POST_PROCESS%=:                                       \n\t" \
        "vsetvli              t2, zero, e32, m1, tu, mu        \n\t" \
        "vle32.v              v0, (%[SCALE])                   \n\t" \
        "smt.vpack.vv         v4, v0, v0, 2                    \n\t" \
        "smt.vpack.vv         v6, v4, v4, 3                    \n\t" \
        "smt.vpack.vv         v0, v5, v5, 3                    \n\t" \
        "smt.vpack.vv         v8, v6, v6, 3                    \n\t" \
        "smt.vpack.vv         v10, v7, v7, 3                   \n\t" \
        "smt.vpack.vv         v12, v0, v0, 3                   \n\t" \
        "smt.vpack.vv         v14, v1, v1, 3                   \n\t" \
        "vsetvli              t2, zero, e32, m8, tu, mu        \n\t" \
        "vfcvt.f.x.v          v16, v16                         \n\t" \
        "vfcvt.f.x.v          v24, v24                         \n\t" \
        "vfmul.vv             v16, v16, v8                     \n\t" \
        "vfmul.vv             v24, v24, v8                     \n\t" \
        "blez                 %[BIAS], CLIP%=                  \n\t" \
        "vsetvli              t2, zero, e32, m1, tu, mu        \n\t" \
        "vle32.v              v0, (%[BIAS])                    \n\t" \
        "smt.vpack.vv         v4, v0, v0, 2                    \n\t" \
        "smt.vpack.vv         v6, v4, v4, 3                    \n\t" \
        "smt.vpack.vv         v0, v5, v5, 3                    \n\t" \
        "smt.vpack.vv         v8, v6, v6, 3                    \n\t" \
        "smt.vpack.vv         v10, v7, v7, 3                   \n\t" \
        "smt.vpack.vv         v12, v0, v0, 3                   \n\t" \
        "smt.vpack.vv         v14, v1, v1, 3                   \n\t" \
        "vsetvli              t2, zero, e32, m8, tu, mu        \n\t" \
        "vfadd.vv             v16, v16, v8                     \n\t" \
        "vfadd.vv             v24, v24, v8                     \n\t" \
        "CLIP%=:                                               \n\t"
#define IME2_CONV3X3_H2M8_RQ_TAIL \
        "vfcvt.x.f.v          v16, v16                         \n\t" \
        "vfcvt.x.f.v          v24, v24                         \n\t" \
        "srai                 a1, %[ZP], 16                    \n\t" \
        "srai                 a2, %[ZP], 8                     \n\t" \
        "andi                 a3, %[ZP], 0xff                  \n\t" \
        "andi                 a2, a2, 0xff                     \n\t" \
        "vsetvli              t2, zero, e32, m1, tu, mu        \n\t" \
        "smt.vpack.vv         v0, v16, v18, 2                  \n\t" \
        "smt.vpack.vv         v2, v20, v22, 2                  \n\t" \
        "smt.vpack.vv         v4, v17, v19, 2                  \n\t" \
        "smt.vpack.vv         v6, v21, v23, 2                  \n\t" \
        "smt.vpack.vv         v8, v24, v26, 2                  \n\t" \
        "smt.vpack.vv         v10, v28, v30, 2                 \n\t" \
        "smt.vpack.vv         v12, v25, v27, 2                 \n\t" \
        "smt.vpack.vv         v14, v29, v31, 2                 \n\t" \
        "smt.vpack.vv         v16, v0, v2, 3                   \n\t" \
        "smt.vpack.vv         v18, v1, v3, 3                   \n\t" \
        "smt.vpack.vv         v20, v4, v6, 3                   \n\t" \
        "smt.vpack.vv         v22, v5, v7, 3                   \n\t" \
        "smt.vpack.vv         v24, v8, v10, 3                  \n\t" \
        "smt.vpack.vv         v26, v9, v11, 3                  \n\t" \
        "smt.vpack.vv         v28, v12, v14, 3                 \n\t" \
        "smt.vpack.vv         v30, v13, v15, 3                 \n\t" \
        "vsetvli              t2, zero, e16, mf2, tu, mu       \n\t" \
        "vnclip.wx            v16, v16, zero                   \n\t" \
        "vnclip.wx            v17, v17, zero                   \n\t" \
        "vnclip.wx            v18, v18, zero                   \n\t" \
        "vnclip.wx            v19, v19, zero                   \n\t" \
        "vnclip.wx            v20, v20, zero                   \n\t" \
        "vnclip.wx            v21, v21, zero                   \n\t" \
        "vnclip.wx            v22, v22, zero                   \n\t" \
        "vnclip.wx            v23, v23, zero                   \n\t" \
        "vnclip.wx            v24, v24, zero                   \n\t" \
        "vnclip.wx            v25, v25, zero                   \n\t" \
        "vnclip.wx            v26, v26, zero                   \n\t" \
        "vnclip.wx            v27, v27, zero                   \n\t" \
        "vnclip.wx            v28, v28, zero                   \n\t" \
        "vnclip.wx            v29, v29, zero                   \n\t" \
        "vnclip.wx            v30, v30, zero                   \n\t" \
        "vnclip.wx            v31, v31, zero                   \n\t" \
        "vsadd.vx             v16, v16, a1                     \n\t" \
        "vsadd.vx             v17, v17, a1                     \n\t" \
        "vsadd.vx             v18, v18, a1                     \n\t" \
        "vsadd.vx             v19, v19, a1                     \n\t" \
        "vsadd.vx             v20, v20, a1                     \n\t" \
        "vsadd.vx             v21, v21, a1                     \n\t" \
        "vsadd.vx             v22, v22, a1                     \n\t" \
        "vsadd.vx             v23, v23, a1                     \n\t" \
        "vsadd.vx             v24, v24, a1                     \n\t" \
        "vsadd.vx             v25, v25, a1                     \n\t" \
        "vsadd.vx             v26, v26, a1                     \n\t" \
        "vsadd.vx             v27, v27, a1                     \n\t" \
        "vsadd.vx             v28, v28, a1                     \n\t" \
        "vsadd.vx             v29, v29, a1                     \n\t" \
        "vsadd.vx             v30, v30, a1                     \n\t" \
        "vsadd.vx             v31, v31, a1                     \n\t" \
        "vsetvli              t2, zero, e8, mf4, tu, mu        \n\t" \
        "vnclip.wx            v16, v16, zero                   \n\t" \
        "vnclip.wx            v17, v17, zero                   \n\t" \
        "vnclip.wx            v18, v18, zero                   \n\t" \
        "vnclip.wx            v19, v19, zero                   \n\t" \
        "vnclip.wx            v20, v20, zero                   \n\t" \
        "vnclip.wx            v21, v21, zero                   \n\t" \
        "vnclip.wx            v22, v22, zero                   \n\t" \
        "vnclip.wx            v23, v23, zero                   \n\t" \
        "vnclip.wx            v24, v24, zero                   \n\t" \
        "vnclip.wx            v25, v25, zero                   \n\t" \
        "vnclip.wx            v26, v26, zero                   \n\t" \
        "vnclip.wx            v27, v27, zero                   \n\t" \
        "vnclip.wx            v28, v28, zero                   \n\t" \
        "vnclip.wx            v29, v29, zero                   \n\t" \
        "vnclip.wx            v30, v30, zero                   \n\t" \
        "vnclip.wx            v31, v31, zero                   \n\t" \
        "vmax.vx              v16, v16, a3                     \n\t" \
        "vmax.vx              v17, v17, a3                     \n\t" \
        "vmax.vx              v18, v18, a3                     \n\t" \
        "vmax.vx              v19, v19, a3                     \n\t" \
        "vmax.vx              v20, v20, a3                     \n\t" \
        "vmax.vx              v21, v21, a3                     \n\t" \
        "vmax.vx              v22, v22, a3                     \n\t" \
        "vmax.vx              v23, v23, a3                     \n\t" \
        "vmax.vx              v24, v24, a3                     \n\t" \
        "vmax.vx              v25, v25, a3                     \n\t" \
        "vmax.vx              v26, v26, a3                     \n\t" \
        "vmax.vx              v27, v27, a3                     \n\t" \
        "vmax.vx              v28, v28, a3                     \n\t" \
        "vmax.vx              v29, v29, a3                     \n\t" \
        "vmax.vx              v30, v30, a3                     \n\t" \
        "vmax.vx              v31, v31, a3                     \n\t" \
        "vmin.vx              v16, v16, a2                     \n\t" \
        "vmin.vx              v17, v17, a2                     \n\t" \
        "vmin.vx              v18, v18, a2                     \n\t" \
        "vmin.vx              v19, v19, a2                     \n\t" \
        "vmin.vx              v20, v20, a2                     \n\t" \
        "vmin.vx              v21, v21, a2                     \n\t" \
        "vmin.vx              v22, v22, a2                     \n\t" \
        "vmin.vx              v23, v23, a2                     \n\t" \
        "vmin.vx              v24, v24, a2                     \n\t" \
        "vmin.vx              v25, v25, a2                     \n\t" \
        "vmin.vx              v26, v26, a2                     \n\t" \
        "vmin.vx              v27, v27, a2                     \n\t" \
        "vmin.vx              v28, v28, a2                     \n\t" \
        "vmin.vx              v29, v29, a2                     \n\t" \
        "vmin.vx              v30, v30, a2                     \n\t" \
        "vmin.vx              v31, v31, a2                     \n\t" \
        "li                   t2, 7                            \n\t" \
        "vsetvli              t3, %[N], e8, mf4, tu, mu        \n\t" \
        "bge                  %[M], t2, SAVE_M7%=              \n\t" \
        "addi                 a1, %[C], 0                      \n\t" \
        "add                  a2, %[C], %[CRS]                 \n\t" \
        "vse8.v               v16, (a1)                        \n\t" \
        "add                  a1, a1, %[CS]                    \n\t" \
        "vse8.v               v24, (a2)                        \n\t" \
        "add                  a2, a2, %[CS]                    \n\t" \
        "addi                 %[M], %[M], -1                   \n\t" \
        "blez                 %[M], QUIT%=                     \n\t" \
        "vse8.v               v17, (a1)                        \n\t" \
        "add                  a1, a1, %[CS]                    \n\t" \
        "vse8.v               v25, (a2)                        \n\t" \
        "add                  a2, a2, %[CS]                    \n\t" \
        "addi                 %[M], %[M], -1                   \n\t" \
        "blez                 %[M], QUIT%=                     \n\t" \
        "vse8.v               v18, (a1)                        \n\t" \
        "add                  a1, a1, %[CS]                    \n\t" \
        "vse8.v               v26, (a2)                        \n\t" \
        "add                  a2, a2, %[CS]                    \n\t" \
        "addi                 %[M], %[M], -1                   \n\t" \
        "blez                 %[M], QUIT%=                     \n\t" \
        "vse8.v               v19, (a1)                        \n\t" \
        "add                  a1, a1, %[CS]                    \n\t" \
        "vse8.v               v27, (a2)                        \n\t" \
        "add                  a2, a2, %[CS]                    \n\t" \
        "addi                 %[M], %[M], -1                   \n\t" \
        "blez                 %[M], QUIT%=                     \n\t" \
        "vse8.v               v20, (a1)                        \n\t" \
        "add                  a1, a1, %[CS]                    \n\t" \
        "vse8.v               v28, (a2)                        \n\t" \
        "add                  a2, a2, %[CS]                    \n\t" \
        "addi                 %[M], %[M], -1                   \n\t" \
        "blez                 %[M], QUIT%=                     \n\t" \
        "vse8.v               v21, (a1)                        \n\t" \
        "add                  a1, a1, %[CS]                    \n\t" \
        "vse8.v               v29, (a2)                        \n\t" \
        "add                  a2, a2, %[CS]                    \n\t" \
        "addi                 %[M], %[M], -1                   \n\t" \
        "blez                 %[M], QUIT%=                     \n\t" \
        "vse8.v               v22, (a1)                        \n\t" \
        "add                  a1, a1, %[CS]                    \n\t" \
        "vse8.v               v30, (a2)                        \n\t" \
        "add                  a2, a2, %[CS]                    \n\t" \
        "addi                 %[M], %[M], -1                   \n\t" \
        "blez                 %[M], QUIT%=                     \n\t" \
        "vse8.v               v23, (a1)                        \n\t" \
        "vse8.v               v31, (a2)                        \n\t" \
        "jal                  x0, QUIT%=                       \n\t" \
        "SAVE_M7%=:                                            \n\t" \
        "addi                 a1, %[C], 0                      \n\t" \
        "add                  a2, %[C], %[CS]                  \n\t" \
        "add                  a3, a2, %[CS]                    \n\t" \
        "add                  a4, a3, %[CS]                    \n\t" \
        "add                  s1, a4, %[CS]                    \n\t" \
        "add                  s2, s1, %[CS]                    \n\t" \
        "add                  s3, s2, %[CS]                    \n\t" \
        "add                  s4, s3, %[CS]                    \n\t" \
        "vse8.v               v16, (a1)                        \n\t" \
        "vse8.v               v17, (a2)                        \n\t" \
        "vse8.v               v18, (a3)                        \n\t" \
        "vse8.v               v19, (a4)                        \n\t" \
        "vse8.v               v20, (s1)                        \n\t" \
        "vse8.v               v21, (s2)                        \n\t" \
        "vse8.v               v22, (s3)                        \n\t" \
        "add                  a1, a1, %[CRS]                   \n\t" \
        "add                  a2, a2, %[CRS]                   \n\t" \
        "add                  a3, a3, %[CRS]                   \n\t" \
        "add                  a4, a4, %[CRS]                   \n\t" \
        "add                  s1, s1, %[CRS]                   \n\t" \
        "add                  s2, s2, %[CRS]                   \n\t" \
        "add                  s3, s3, %[CRS]                   \n\t" \
        "add                  t5, s4, %[CRS]                   \n\t" \
        "vse8.v               v24, (a1)                        \n\t" \
        "vse8.v               v25, (a2)                        \n\t" \
        "vse8.v               v26, (a3)                        \n\t" \
        "vse8.v               v27, (a4)                        \n\t" \
        "vse8.v               v28, (s1)                        \n\t" \
        "vse8.v               v29, (s2)                        \n\t" \
        "vse8.v               v30, (s3)                        \n\t" \
        "ble                  %[M], t2, QUIT%=                 \n\t" \
        "SAVE_M8%=:                                            \n\t" \
        "vse8.v               v23, (s4)                        \n\t" \
        "vse8.v               v31, (t5)                        \n\t" \
        "jal                  x0, QUIT%=                       \n\t" \
        "QUIT%=:                                               \n\t"
// clang-format on

template <typename OutType>
SPINE_FORCE_INLINE void _spe_sliding_gemm_impl_h2m8n32k16_conv3x3_s1(size_t          m,
                                                                     size_t          n,
                                                                     size_t          kc,
                                                                     const int8_t *  a,
                                                                     const void *    w,
                                                                     const void *    bias,
                                                                     const int32_t * cols_sum,
                                                                     const float *   scale,
                                                                     OutType *       c,
                                                                     size_t          a_row_stride,
                                                                     size_t          a_tile_stride,
                                                                     size_t          c_row_stride,
                                                                     size_t          c_channel_stride,
                                                                     int32_t         zero_point,
                                                                     float           min_f,
                                                                     float           max_f) {
    if constexpr (std::is_same_v<OutType, int8_t>) {
        (void) min_f;
        (void) max_f;
        __asm__ volatile(IME2_CONV3X3_H2M8_BODY IME2_CONV3X3_H2M8_RQ_TAIL
                         : [M] "+r"(m), [A] "+r"(a), [W] "+r"(w)
                         : [ZP] "r"(zero_point), [KC] "r"(kc), [ATS] "r"(a_tile_stride), [ARS] "r"(a_row_stride),
                           [CS] "r"(c_channel_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias), [SCALE] "r"(scale),
                           [CRS] "r"(c_row_stride), [N] "r"(n), [C] "r"(c)
                         : "memory", "cc", "t0", "t2", "t3", "t5", "a1", "a2", "a3", "a4", "s1", "s2", "s3", "s4", "v0",
                           "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
                           "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
                           "v28", "v29", "v30", "v31");
    } else if constexpr (std::is_same_v<OutType, float>) {
        (void) zero_point;
        __asm__ volatile(
            IME2_CONV3X3_H2M8_BODY IME2_CONV2D_REPACK_M16N32_F32 IME2_CONV2D_CLAMP_M16N32_F32 IME2_CONV2D_STORE_H2M8(
                "vse32.v", "e32, m1")
            : [M] "+r"(m), [A] "+r"(a), [W] "+r"(w)
            : [MIN_F] "f"(min_f), [MAX_F] "f"(max_f), [KC] "r"(kc), [ATS] "r"(a_tile_stride), [ARS] "r"(a_row_stride),
              [CS] "r"(c_channel_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias), [SCALE] "r"(scale),
              [CRS] "r"(c_row_stride), [N] "r"(n), [C] "r"(c)
            : "memory", "cc", "t0", "t2", "t3", "t5", "a1", "a2", "a3", "a4", "s1", "s2", "s3", "s4", "v0", "v1", "v2",
              "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18",
              "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
    } else {
        (void) zero_point;
        __asm__ volatile(IME2_CONV3X3_H2M8_BODY IME2_CONV2D_REPACK_M16N32_F32 IME2_CONV2D_CLAMP_M16N32_F32
                             IME2_CONV2D_F32_TO_F16_M16N32 IME2_CONV2D_STORE_H2M8("vse16.v", "e16, mf2")
                         : [M] "+r"(m), [A] "+r"(a), [W] "+r"(w)
                         : [MIN_F] "f"(min_f), [MAX_F] "f"(max_f), [KC] "r"(kc), [ATS] "r"(a_tile_stride),
                           [ARS] "r"(a_row_stride), [CS] "r"(c_channel_stride), [COLS_SUM] "r"(cols_sum),
                           [BIAS] "r"(bias), [SCALE] "r"(scale), [CRS] "r"(c_row_stride), [N] "r"(n), [C] "r"(c)
                         : "memory", "cc", "t0", "t2", "t3", "t5", "a1", "a2", "a3", "a4", "s1", "s2", "s3", "s4", "v0",
                           "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
                           "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
                           "v28", "v29", "v30", "v31");
    }
}

#undef IME2_CONV3X3_H2M8_BODY
#undef IME2_CONV3X3_H2M8_RQ_TAIL

// clang-format off
#define IME2_CONV7X7_S2_BODY \
        "li                   t5, 4*16                        \n\t" \
        "mv                   t4, %[KC]                       \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t" \
        "vle32.v              v0, (%[COLS_SUM])               \n\t" \
        "addi                 t3, %[ARS], -64                 \n\t" \
        "smt.vpack.vv         v4, v0, v0, 2                   \n\t" \
        "smt.vpack.vv         v6, v4, v4, 3                   \n\t" \
        "smt.vpack.vv         v8, v5, v5, 3                   \n\t" \
        "smt.vpack.vv         v16, v6, v6, 3                  \n\t" \
        "smt.vpack.vv         v18, v7, v7, 3                  \n\t" \
        "smt.vpack.vv         v20, v8, v8, 3                  \n\t" \
        "smt.vpack.vv         v22, v9, v9, 3                  \n\t" \
        "smt.vpack.vv         v24, v6, v6, 3                  \n\t" \
        "smt.vpack.vv         v26, v7, v7, 3                  \n\t" \
        "smt.vpack.vv         v28, v8, v8, 3                  \n\t" \
        "smt.vpack.vv         v30, v9, v9, 3                  \n\t" \
        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t" \
        "addi                 s1, %[W], 0                     \n\t" \
        "addi                 s2, %[W], 8*16                  \n\t" \
        "addi                 s3, %[W], 8*16*2                \n\t" \
        "addi                 s4, %[W], 8*16*3                \n\t" \
        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t" \
        "LOOP_KC%=:                                           \n\t" \
        "addi                 a1, %[A], 0                     \n\t" \
        "addi                 a2, %[A], 16*8                  \n\t" \
        "add                  a3, %[A], %[ATS]                \n\t" \
        CONV2D7X7H1_16x32c16_PRELOAD \
            CONV2D7X7H1_16x32c16_H1 \
                CONV2D7X7H1_16x32c16_H2 \
                    CONV2D7X7H1_16x32c16_H3 \
                        CONV2D7X7H1_16x32c16_H1 \
                            CONV2D7X7H1_16x32c16_H2 \
                                CONV2D7X7H1_16x32c16_H3 \
                                    CONV2D7X7H1_16x32c16_T1 \
        "addi                 %[A], %[A], 256                 \n\t" \
        "addi                 t4, t4, -1                      \n\t" \
        "bgtz                 t4, LOOP_KC%=                   \n\t" \
        "POST_PROCESS%=:                                      \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t" \
        "vle32.v              v0, (%[SCALE])                  \n\t" \
        "smt.vpack.vv         v4, v0, v0, 2                   \n\t" \
        "smt.vpack.vv         v6, v4, v4, 3                   \n\t" \
        "smt.vpack.vv         v0, v5, v5, 3                   \n\t" \
        "smt.vpack.vv         v8, v6, v6, 3                   \n\t" \
        "smt.vpack.vv         v10, v7, v7, 3                  \n\t" \
        "smt.vpack.vv         v12, v0, v0, 3                  \n\t" \
        "smt.vpack.vv         v14, v1, v1, 3                  \n\t" \
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t" \
        "vfcvt.f.x.v          v16, v16                        \n\t" \
        "vfcvt.f.x.v          v24, v24                        \n\t" \
        "vfmul.vv             v16, v16, v8                    \n\t" \
        "vfmul.vv             v24, v24, v8                    \n\t" \
        "blez                 %[BIAS], CLIP%=                 \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t" \
        "vmv.v.i              v0, 0                           \n\t" \
        "vsetvli              t0, %[N], e32, m1, tu, mu       \n\t" \
        "vle32.v              v0, (%[BIAS])                   \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t" \
        "smt.vpack.vv         v4, v0, v0, 2                   \n\t" \
        "smt.vpack.vv         v6, v4, v4, 3                   \n\t" \
        "smt.vpack.vv         v0, v5, v5, 3                   \n\t" \
        "smt.vpack.vv         v8, v6, v6, 3                   \n\t" \
        "smt.vpack.vv         v10, v7, v7, 3                  \n\t" \
        "smt.vpack.vv         v12, v0, v0, 3                  \n\t" \
        "smt.vpack.vv         v14, v1, v1, 3                  \n\t" \
        "vsetvli              t0, zero, e32, m8, tu, mu       \n\t" \
        "vfadd.vv             v16, v16, v8                    \n\t" \
        "vfadd.vv             v24, v24, v8                    \n\t" \
        "CLIP%=:                                              \n\t"
#define IME2_CONV7X7_S2_RQ_TAIL \
        "vfcvt.x.f.v          v16, v16                        \n\t" \
        "vfcvt.x.f.v          v24, v24                        \n\t" \
        "vsetvli              t0, zero, e16, m1, tu, mu       \n\t" \
        "smt.vnspack.vv       v0, v16, v18, 2                 \n\t" \
        "smt.vnspack.vv       v1, v20, v22, 2                 \n\t" \
        "smt.vnspack.vv       v2, v17, v19, 2                 \n\t" \
        "smt.vnspack.vv       v3, v21, v23, 2                 \n\t" \
        "smt.vnspack.vv       v4, v24, v26, 2                 \n\t" \
        "smt.vnspack.vv       v5, v28, v30, 2                 \n\t" \
        "smt.vnspack.vv       v6, v25, v27, 2                 \n\t" \
        "smt.vnspack.vv       v7, v29, v31, 2                 \n\t" \
        "vsadd.vx             v0, v0, %[ZP]                   \n\t" \
        "vsadd.vx             v1, v1, %[ZP]                   \n\t" \
        "vsadd.vx             v2, v2, %[ZP]                   \n\t" \
        "vsadd.vx             v3, v3, %[ZP]                   \n\t" \
        "vsadd.vx             v4, v4, %[ZP]                   \n\t" \
        "vsadd.vx             v5, v5, %[ZP]                   \n\t" \
        "vsadd.vx             v6, v6, %[ZP]                   \n\t" \
        "vsadd.vx             v7, v7, %[ZP]                   \n\t" \
        "vsetvli              t0, zero, e8, m1, tu, mu        \n\t" \
        "smt.vnspack.vv       v8, v0, v1, 2                   \n\t" \
        "smt.vnspack.vv       v9, v2, v3, 2                   \n\t" \
        "smt.vnspack.vv       v10, v4, v5, 2                  \n\t" \
        "smt.vnspack.vv       v11, v6, v7, 2                  \n\t" \
        "vmax.vx              v8, v8, %[MIN]                  \n\t" \
        "vmax.vx              v9, v9, %[MIN]                  \n\t" \
        "vmax.vx              v10, v10, %[MIN]                \n\t" \
        "vmax.vx              v11, v11, %[MIN]                \n\t" \
        "vmin.vx              v8, v8, %[MAX]                  \n\t" \
        "vmin.vx              v9, v9, %[MAX]                  \n\t" \
        "vmin.vx              v10, v10, %[MAX]                \n\t" \
        "vmin.vx              v11, v11, %[MAX]                \n\t" \
        "vsetvli              t0, zero, e32, m1, tu, mu       \n\t" \
        "vslidedown.vi        v12, v8, 16                     \n\t" \
        "vslidedown.vi        v13, v9, 16                     \n\t" \
        "vslidedown.vi        v14, v10, 16                    \n\t" \
        "vslidedown.vi        v15, v11, 16                    \n\t" \
        "mv                   t6, %[mblock]                   \n\t" \
        "vsetvli              t0, %[N], e8, mf4, tu, mu       \n\t" \
        "vse8.v               v8, (%[C])                      \n\t" \
        "addi                 t6, t6, -1                      \n\t" \
        "blez                 t6, QUIT%=                      \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v12, (%[C])                     \n\t" \
        "addi                 t6, t6, -1                      \n\t" \
        "blez                 t6, QUIT%=                      \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v9, (%[C])                      \n\t" \
        "addi                 t6, t6, -1                      \n\t" \
        "blez                 t6, QUIT%=                      \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v13, (%[C])                     \n\t" \
        "addi                 t6, t6, -1                      \n\t" \
        "blez                 t6, QUIT%=                      \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v10, (%[C])                     \n\t" \
        "addi                 t6, t6, -1                      \n\t" \
        "blez                 t6, QUIT%=                      \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v14, (%[C])                     \n\t" \
        "addi                 t6, t6, -1                      \n\t" \
        "blez                 t6, QUIT%=                      \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v11, (%[C])                     \n\t" \
        "addi                 t6, t6, -1                      \n\t" \
        "blez                 t6, QUIT%=                      \n\t" \
        "add                  %[C], %[C], %[CS]               \n\t" \
        "vse8.v               v15, (%[C])                     \n\t" \
        "QUIT%=:                                              \n\t"
// clang-format on

template <typename OutType>
SPINE_FORCE_INLINE void _spe_sliding_gemm_impl_16x32c16_conv7x7_stride2(size_t          m,
                                                                        size_t          n,
                                                                        size_t          kc,
                                                                        const int8_t *  a,
                                                                        const void *    w,
                                                                        const void *    bias,
                                                                        const int32_t * cols_sum,
                                                                        const float *   scale,
                                                                        OutType *       c,
                                                                        size_t          a_row_stride,
                                                                        size_t          a_tile_stride,
                                                                        size_t          c_stride,
                                                                        int32_t         min_value,
                                                                        int32_t         max_value,
                                                                        int32_t         zero_point,
                                                                        float           min_f,
                                                                        float           max_f) {
    SPE_ASSERT(m <= 8);
    SPE_ASSERT(n <= 32);
    SPE_ASSERT(kc > 0);

    if constexpr (std::is_same_v<OutType, int8_t>) {
        (void) min_f;
        (void) max_f;
        __asm__ volatile(IME2_CONV7X7_S2_BODY IME2_CONV7X7_S2_RQ_TAIL
                         : [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
                         : [MIN] "r"(min_value), [MAX] "r"(max_value), [ZP] "r"(zero_point), [KC] "r"(kc),
                           [ATS] "r"(a_tile_stride), [ARS] "r"(a_row_stride), [CS] "r"(c_stride),
                           [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias), [SCALE] "r"(scale), [mblock] "r"(m)
                         : "memory", "cc", "t0", "t3", "t4", "t5", "t6", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "v0",
                           "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
                           "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
                           "v28", "v29", "v30", "v31");
    } else if constexpr (std::is_same_v<OutType, float>) {
        (void) min_value;
        (void) max_value;
        (void) zero_point;
        __asm__ volatile(
            IME2_CONV7X7_S2_BODY IME2_CONV2D_REPACK_M16N32_F32 IME2_CONV2D_CLAMP_M16N32_F32
                IME2_CONV2D_STORE_M8_EVEN_MBLOCK("vse32.v", "e32, m1")
            : [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
            : [MIN_F] "f"(min_f), [MAX_F] "f"(max_f), [KC] "r"(kc), [ATS] "r"(a_tile_stride), [ARS] "r"(a_row_stride),
              [CS] "r"(c_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias), [SCALE] "r"(scale), [mblock] "r"(m)
            : "memory", "cc", "t0", "t3", "t4", "t5", "t6", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "v0", "v1", "v2",
              "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18",
              "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
    } else {
        (void) min_value;
        (void) max_value;
        (void) zero_point;
        __asm__ volatile(
            IME2_CONV7X7_S2_BODY IME2_CONV2D_REPACK_M16N32_F32 IME2_CONV2D_CLAMP_M16N32_F32
                IME2_CONV2D_F32_TO_F16_M8N32_EVEN IME2_CONV2D_STORE_M8_EVEN_MBLOCK("vse16.v", "e16, mf2")
            : [N] "+r"(n), [C] "+r"(c), [A] "+r"(a), [W] "+r"(w)
            : [MIN_F] "f"(min_f), [MAX_F] "f"(max_f), [KC] "r"(kc), [ATS] "r"(a_tile_stride), [ARS] "r"(a_row_stride),
              [CS] "r"(c_stride), [COLS_SUM] "r"(cols_sum), [BIAS] "r"(bias), [SCALE] "r"(scale), [mblock] "r"(m)
            : "memory", "cc", "t0", "t3", "t4", "t5", "t6", "a1", "a2", "a3", "s1", "s2", "s3", "s4", "v0", "v1", "v2",
              "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18",
              "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
    }
}

#undef IME2_CONV7X7_S2_BODY
#undef IME2_CONV7X7_S2_RQ_TAIL

#undef IME2_CONV2D_STORE_H2M8
#undef IME2_CONV2D_STORE_H1M8
#undef IME2_CONV2D_STORE_M8_EVEN_MBLOCK
#undef IME2_CONV2D_STORE_M8_EVEN
#undef IME2_CONV2D_STORE_M16
#undef IME2_CONV2D_F32_TO_F16_M8N32_HI
#undef IME2_CONV2D_F32_TO_F16_M8N32_EVEN
#undef IME2_CONV2D_F32_TO_F16_M16N32
#undef IME2_CONV2D_CLAMP_M8N32_HI_F32
#undef IME2_CONV2D_CLAMP_M16N32_F32
#undef IME2_CONV2D_REPACK_M8N32_HI_F32
#undef IME2_CONV2D_REPACK_M16N32_F32

}  // namespace mlir::speir::spekernel::ime2
