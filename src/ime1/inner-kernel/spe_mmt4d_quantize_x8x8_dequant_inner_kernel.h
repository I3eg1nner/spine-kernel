// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"
#include "spe_mmt4d_quantize_x8x8_asm.h"

namespace mlir::speir::spekernel::ime1 {

// HP accumulators are narrowed before bias and clipping. Widen only the
// completed half values for a float destination, including the partial tile.
template <typename Out>
SPINE_FORCE_INLINE void mmt4d_hp_dequant(const void * lhs,
                                         const void * rhs,
                                         const void * bias,
                                         const void * scale,
                                         Out *        out,
                                         int64_t      stride,
                                         int64_t      kc,
                                         int64_t      mr,
                                         int64_t      nr,
                                         _spe_fp16_   lo,
                                         _spe_fp16_   hi) {
    // clang-format off
#define SPE_DQ_COMPUTE \
    MMT4D_QUANTIZE_M8N16K8_PREPROCESS_NOCOLSUM MMT4D_QUANTIZE_M8N16K8_COMPUTE_S8 \
    MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_HP_CLIP \
    "vsetvli t0, %[nb], e16, m1, tu, mu\n\t"
#define SPE_DQ_ARGS \
    : [out] "+&r"(out), [mr] "+&r"(mr) \
    : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [nb] "r"(nr), [scale] "r"(scale), [bias] "r"(bias), \
      [fmax] "f"(hi), [fmin] "f"(lo), [out_stride1] "r"(stride) \
    : "memory","cc","t0","t1","t2","t3","t4","s1","s2","s3","s4","s5","s6","s7","s8", \
      "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15", \
      "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31"
    if constexpr(std::is_same_v<Out,float>) {
        __asm__ volatile(SPE_DQ_COMPUTE
            ".irp reg, v0,v2,v4,v6,v8,v10,v12,v14\n\t"
            "vfwcvt.f.f.v v16, \\reg\n\t"
            "vse32.v v16, (%[out])\n\t"
            "addi %[mr], %[mr], -1\n\t"
            "add %[out], %[out], %[out_stride1]\n\t"
            "beqz %[mr], 9f\n\t"
            ".endr\n\t9:\n\t" SPE_DQ_ARGS);
    } else {
        __asm__ volatile(SPE_DQ_COMPUTE MMT4D_QUANTIZE_M8N16K8_STORE_F16 SPE_DQ_ARGS);
    }
#undef SPE_DQ_ARGS
#undef SPE_DQ_COMPUTE
    // clang-format on
}

// Eight rows remain in v0,v2,...,v14 after clipping. Use v16:v17 for
// the widened HP result and v18:v19 for one residual row. Load before
// storing to support exact aliasing, limiting both accesses to mr and nr.
template <bool HP, typename Out, typename Bound>
SPINE_FORCE_INLINE void mmt4d_dequant_add(const void * lhs,
                                          const void * rhs,
                                          const void * cols,
                                          const void * rows,
                                          const void * scale,
                                          const void * bias,
                                          const Out *  residual,
                                          Out *        out,
                                          int64_t      kc,
                                          int64_t      mr,
                                          int64_t      nr,
                                          int64_t      rs,
                                          int64_t      os,
                                          Bound        lo,
                                          Bound        hi) {
    // clang-format off
#define SPE_IME1_DQ_ADD(COMPUTE, CONVERT, REG, LOAD, STORE) \
    __asm__ volatile( \
        COMPUTE \
        ".irp row, v0,v2,v4,v6,v8,v10,v12,v14\n\t" \
        CONVERT \
        LOAD " v18, (%[res])\n\t" \
        "vfadd.vv v18, " REG ", v18\n\t" \
        STORE " v18, (%[out])\n\t" \
        "addi %[mr], %[mr], -1\n\t" \
        "beqz %[mr], 9f\n\t" \
        "add %[res], %[res], %[rs]\n\t" \
        "add %[out], %[out], %[os]\n\t" \
        ".endr\n\t9:\n\t" \
        : [res] "+&r"(residual), [out] "+&r"(out), [mr] "+&r"(mr) \
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [nb] "r"(nr), [scale] "r"(scale), [bias] "r"(bias), \
          [colsum] "r"(cols), [row_sum] "r"(rows), [fmin] "f"(lo), [fmax] "f"(hi), [rs] "r"(rs), [os] "r"(os) \
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", \
          "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15", \
          "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31")
#define SPE_IME1_DQ \
    MMT4D_QUANTIZE_M8N16K8_PREPROCESS MMT4D_QUANTIZE_M8N16K8_COMPUTE_S8 MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_F32
#define SPE_IME1_HP_DQ \
    MMT4D_QUANTIZE_M8N16K8_PREPROCESS_NOCOLSUM MMT4D_QUANTIZE_M8N16K8_COMPUTE_S8 MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_HP_CLIP
    if constexpr (HP && std::is_same_v<Out, float>) {
        SPE_IME1_DQ_ADD(SPE_IME1_HP_DQ,
                        "vsetvli t0, %[nb], e16, m1, ta, ma\n\t"
                        "vfwcvt.f.f.v v16, \\row\n\t"
                        "vsetvli t0, %[nb], e32, m2, ta, ma\n\t",
                        "v16", "vle32.v", "vse32.v");
    } else if constexpr (HP) {
        SPE_IME1_DQ_ADD(SPE_IME1_HP_DQ "vsetvli t0, %[nb], e16, m1, ta, ma\n\t",
                        "", "\\row", "vle16.v", "vse16.v");
    } else if constexpr (std::is_same_v<Out, float>) {
        SPE_IME1_DQ_ADD(SPE_IME1_DQ, "", "\\row", "vle32.v", "vse32.v");
    } else {
        SPE_IME1_DQ_ADD(SPE_IME1_DQ MMT4D_QUANTIZE_M8N16K8_NARROW_F16, "", "\\row", "vle16.v", "vse16.v");
    }
#undef SPE_IME1_HP_DQ
#undef SPE_IME1_DQ
#undef SPE_IME1_DQ_ADD
    // clang-format on
}

static inline void _spe_mmt4d_quantize_s8s8f32_m8n16k8_exact_dq_colrow_bias_clip(void *  lhs,
                                                                                 void *  rhs,
                                                                                 void *  out,
                                                                                 void *  cols_sum,
                                                                                 void *  rows_sum,
                                                                                 void *  scale,
                                                                                 void *  bias,
                                                                                 int64_t kc,
                                                                                 int64_t k,
                                                                                 int64_t valid_m,
                                                                                 int64_t valid_n,
                                                                                 int64_t acc_stride,
                                                                                 int64_t out_stride,
                                                                                 float   zp_f32,
                                                                                 float   max_f,
                                                                                 float   min_f) {
    __asm__ volatile(
        // IME1 computes four rows per A register. The first four rows need only
        // the first 32 bytes of each 64-byte packed tile. Each pair v16:v17,
        // v18:v19, v20:v21, v22:v23 accumulates four adjacent columns.
        // Keep the single-row path separate to minimize decode latency.
        "li t0, 1\n\t"
        "bne %[mr], t0, L_dq1_multi%=\n\t"
        "mv t1, %[a]\n\t"
        "mv t2, %[b]\n\t"
        "mv t3, %[k]\n\t"
        "vsetvli t0, zero, e32, m8, ta, ma\n\t"
        "vmv.v.i v16, 0\n\t"
        "vsetvli t0, zero, e8, m1, ta, ma\n\t"
        "li t4, 4\n\t"
        "blt t3, t4, L_dq1_rem%=\n\t"
        "L_dq1_loop%=:\n\t"
        "vle8.v v8, (t1)\n\t"
        "vl4re8.v v0, (t2)\n\t"
        "addi t1, t1, 64\n\t"
        "addi t2, t2, 128\n\t"
        "vle8.v v9, (t1)\n\t"
        "vl4re8.v v4, (t2)\n\t"
        "addi t1, t1, 64\n\t"
        "addi t2, t2, 128\n\t"
        "smt.vmadot v16, v8, v0\n\t"
        "smt.vmadot v18, v8, v1\n\t"
        "smt.vmadot v20, v8, v2\n\t"
        "smt.vmadot v22, v8, v3\n\t"
        "vle8.v v8, (t1)\n\t"
        "vl4re8.v v0, (t2)\n\t"
        "addi t1, t1, 64\n\t"
        "addi t2, t2, 128\n\t"
        "smt.vmadot v16, v9, v4\n\t"
        "smt.vmadot v18, v9, v5\n\t"
        "smt.vmadot v20, v9, v6\n\t"
        "smt.vmadot v22, v9, v7\n\t"
        "vle8.v v9, (t1)\n\t"
        "vl4re8.v v4, (t2)\n\t"
        "addi t1, t1, 64\n\t"
        "addi t2, t2, 128\n\t"
        "smt.vmadot v16, v8, v0\n\t"
        "smt.vmadot v18, v8, v1\n\t"
        "smt.vmadot v20, v8, v2\n\t"
        "smt.vmadot v22, v8, v3\n\t"
        "smt.vmadot v16, v9, v4\n\t"
        "smt.vmadot v18, v9, v5\n\t"
        "smt.vmadot v20, v9, v6\n\t"
        "smt.vmadot v22, v9, v7\n\t"
        "sub t3, t3, t4\n\t"
        "bge t3, t4, L_dq1_loop%=\n\t"
        "L_dq1_rem%=:\n\t"
        "beqz t3, L_dq1_extract%=\n\t"
        "L_dq1_tail%=: vle8.v v8, (t1)\n\t"
        "vl4re8.v v0, (t2)\n\t"
        "addi t1, t1, 64\n\t"
        "addi t2, t2, 128\n\t"
        "smt.vmadot v16, v8, v0\n\t"
        "smt.vmadot v18, v8, v1\n\t"
        "smt.vmadot v20, v8, v2\n\t"
        "smt.vmadot v22, v8, v3\n\t"
        "addi t3, t3, -1\n\t"
        "bnez t3, L_dq1_tail%=\n\t"
        "L_dq1_extract%=: vsetvli t0, zero, e32, m1, tu, mu\n\t"
        "vmv.v.v v0, v16\n\t"
        "vmv.v.v v1, v20\n\t"
        "vslideup.vi v0, v18, 4\n\t"
        "vslideup.vi v1, v22, 4\n\t"
        "vsetvli t0, %[nb], e32, m2, tu, mu\n\t"
        "vle32.v v18, (%[colsum])\n\t"
        "vadd.vv v0, v0, v18\n\t"
        "beqz %[row_sum], L_dq1_scaled%=\n\t"
        "lw t0, 0(%[row_sum])\n\t"
        "vadd.vx v0, v0, t0\n\t"
        "L_dq1_scaled%=: vfcvt.f.x.v v0, v0\n\t"
        "vle32.v v18, (%[scale])\n\t"
        "vfmul.vv v0, v0, v18\n\t"
        "beqz %[bias], L_dq1_clip%=\n\t"
        "vle32.v v20, (%[bias])\n\t"
        "vfadd.vv v0, v0, v20\n\t"
        "L_dq1_clip%=: vfmax.vf v0, v0, %[fmin]\n\t"
        "vfmin.vf v0, v0, %[fmax]\n\t"
        "vse32.v v0, (%[out])\n\t"
        "j L_dq1_done%=\n\t"
        "L_dq1_multi%=:\n\t"
        // Two to four rows: keep accumulators live until the last valid store.
        "li t0, 4\n\t"
        "bgt %[mr], t0, L_dq4_m8%=\n\t"
        "mv t1, %[a]\n\t"
        "mv t2, %[b]\n\t"
        "mv t3, %[k]\n\t"
        "vsetvli t0, zero, e32, m8, ta, ma\n\t"
        "vmv.v.i v16, 0\n\t"
        "vsetvli t0, zero, e8, m1, ta, ma\n\t"
        "li t4, 4\n\t"
        "blt t3, t4, L_dq4_rem%=\n\t"
        "L_dq4_loop%=:\n\t"
        "vle8.v v8, (t1)\n\t"
        "vl4re8.v v0, (t2)\n\t"
        "addi t1, t1, 64\n\t"
        "addi t2, t2, 128\n\t"
        "vle8.v v9, (t1)\n\t"
        "vl4re8.v v4, (t2)\n\t"
        "addi t1, t1, 64\n\t"
        "addi t2, t2, 128\n\t"
        "smt.vmadot v16, v8, v0\n\t"
        "smt.vmadot v18, v8, v1\n\t"
        "smt.vmadot v20, v8, v2\n\t"
        "smt.vmadot v22, v8, v3\n\t"
        "vle8.v v8, (t1)\n\t"
        "vl4re8.v v0, (t2)\n\t"
        "addi t1, t1, 64\n\t"
        "addi t2, t2, 128\n\t"
        "smt.vmadot v16, v9, v4\n\t"
        "smt.vmadot v18, v9, v5\n\t"
        "smt.vmadot v20, v9, v6\n\t"
        "smt.vmadot v22, v9, v7\n\t"
        "vle8.v v9, (t1)\n\t"
        "vl4re8.v v4, (t2)\n\t"
        "addi t1, t1, 64\n\t"
        "addi t2, t2, 128\n\t"
        "smt.vmadot v16, v8, v0\n\t"
        "smt.vmadot v18, v8, v1\n\t"
        "smt.vmadot v20, v8, v2\n\t"
        "smt.vmadot v22, v8, v3\n\t"
        "smt.vmadot v16, v9, v4\n\t"
        "smt.vmadot v18, v9, v5\n\t"
        "smt.vmadot v20, v9, v6\n\t"
        "smt.vmadot v22, v9, v7\n\t"
        "sub t3, t3, t4\n\t"
        "bge t3, t4, L_dq4_loop%=\n\t"
        "L_dq4_rem%=:\n\t"
        "beqz t3, L_dq4_extract%=\n\t"
        "L_dq4_tail%=:\n\t"
        "vle8.v v8, (t1)\n\t"
        "vl4re8.v v0, (t2)\n\t"
        "addi t1, t1, 64\n\t"
        "addi t2, t2, 128\n\t"
        "smt.vmadot v16, v8, v0\n\t"
        "smt.vmadot v18, v8, v1\n\t"
        "smt.vmadot v20, v8, v2\n\t"
        "smt.vmadot v22, v8, v3\n\t"
        "addi t3, t3, -1\n\t"
        "bnez t3, L_dq4_tail%=\n\t"
        // Within each register the low and high halves hold consecutive rows.
        "L_dq4_extract%=:\n\t"
        "mv t2, %[out]\n\t"
        "vsetvli t0, zero, e32, m1, tu, mu\n\t"
        "vmv.v.v v0, v16\n\t"
        "vmv.v.v v1, v20\n\t"
        "vslideup.vi v0, v18, 4\n\t"
        "vslideup.vi v1, v22, 4\n\t"
        "vsetvli t0, %[nb], e32, m2, tu, mu\n\t"
        "vle32.v v2, (%[colsum])\n\t"
        "vadd.vv v0, v0, v2\n\t"
        "beqz %[row_sum], L_dq4_norow0%=\n\t"
        "lw t0, 0(%[row_sum])\n\t"
        "vadd.vx v0, v0, t0\n\t"
        "L_dq4_norow0%=:\n\t"
        "vfcvt.f.x.v v0, v0\n\t"
        "vle32.v v2, (%[scale])\n\t"
        "vfmul.vv v0, v0, v2\n\t"
        "beqz %[bias], L_dq4_nobias0%=\n\t"
        "vle32.v v2, (%[bias])\n\t"
        "vfadd.vv v0, v0, v2\n\t"
        "L_dq4_nobias0%=:\n\t"
        "vfmax.vf v0, v0, %[fmin]\n\t"
        "vfmin.vf v0, v0, %[fmax]\n\t"
        "vse32.v v0, (t2)\n\t"
        "add t2, t2, %[out_stride1]\n\t"
        "vsetvli t0, zero, e32, m1, tu, mu\n\t"
        "vslidedown.vi v0, v16, 4\n\t"
        "vslidedown.vi v2, v18, 4\n\t"
        "vslideup.vi v0, v2, 4\n\t"
        "vslidedown.vi v1, v20, 4\n\t"
        "vslidedown.vi v2, v22, 4\n\t"
        "vslideup.vi v1, v2, 4\n\t"
        "vsetvli t0, %[nb], e32, m2, tu, mu\n\t"
        "vle32.v v2, (%[colsum])\n\t"
        "vadd.vv v0, v0, v2\n\t"
        "beqz %[row_sum], L_dq4_norow1%=\n\t"
        "lw t0, 4(%[row_sum])\n\t"
        "vadd.vx v0, v0, t0\n\t"
        "L_dq4_norow1%=:\n\t"
        "vfcvt.f.x.v v0, v0\n\t"
        "vle32.v v2, (%[scale])\n\t"
        "vfmul.vv v0, v0, v2\n\t"
        "beqz %[bias], L_dq4_nobias1%=\n\t"
        "vle32.v v2, (%[bias])\n\t"
        "vfadd.vv v0, v0, v2\n\t"
        "L_dq4_nobias1%=:\n\t"
        "vfmax.vf v0, v0, %[fmin]\n\t"
        "vfmin.vf v0, v0, %[fmax]\n\t"
        "vse32.v v0, (t2)\n\t"
        "li t0, 2\n\t"
        "beq %[mr], t0, L_dq4_done%=\n\t"
        "add t2, t2, %[out_stride1]\n\t"
        "vsetvli t0, zero, e32, m1, tu, mu\n\t"
        "vmv.v.v v0, v17\n\t"
        "vmv.v.v v1, v21\n\t"
        "vslideup.vi v0, v19, 4\n\t"
        "vslideup.vi v1, v23, 4\n\t"
        "vsetvli t0, %[nb], e32, m2, tu, mu\n\t"
        "vle32.v v2, (%[colsum])\n\t"
        "vadd.vv v0, v0, v2\n\t"
        "beqz %[row_sum], L_dq4_norow2%=\n\t"
        "lw t0, 8(%[row_sum])\n\t"
        "vadd.vx v0, v0, t0\n\t"
        "L_dq4_norow2%=:\n\t"
        "vfcvt.f.x.v v0, v0\n\t"
        "vle32.v v2, (%[scale])\n\t"
        "vfmul.vv v0, v0, v2\n\t"
        "beqz %[bias], L_dq4_nobias2%=\n\t"
        "vle32.v v2, (%[bias])\n\t"
        "vfadd.vv v0, v0, v2\n\t"
        "L_dq4_nobias2%=:\n\t"
        "vfmax.vf v0, v0, %[fmin]\n\t"
        "vfmin.vf v0, v0, %[fmax]\n\t"
        "vse32.v v0, (t2)\n\t"
        "li t0, 3\n\t"
        "beq %[mr], t0, L_dq4_done%=\n\t"
        "add t2, t2, %[out_stride1]\n\t"
        "vsetvli t0, zero, e32, m1, tu, mu\n\t"
        "vslidedown.vi v0, v17, 4\n\t"
        "vslidedown.vi v2, v19, 4\n\t"
        "vslideup.vi v0, v2, 4\n\t"
        "vslidedown.vi v1, v21, 4\n\t"
        "vslidedown.vi v2, v23, 4\n\t"
        "vslideup.vi v1, v2, 4\n\t"
        "vsetvli t0, %[nb], e32, m2, tu, mu\n\t"
        "vle32.v v2, (%[colsum])\n\t"
        "vadd.vv v0, v0, v2\n\t"
        "beqz %[row_sum], L_dq4_norow3%=\n\t"
        "lw t0, 12(%[row_sum])\n\t"
        "vadd.vx v0, v0, t0\n\t"
        "L_dq4_norow3%=:\n\t"
        "vfcvt.f.x.v v0, v0\n\t"
        "vle32.v v2, (%[scale])\n\t"
        "vfmul.vv v0, v0, v2\n\t"
        "beqz %[bias], L_dq4_nobias3%=\n\t"
        "vle32.v v2, (%[bias])\n\t"
        "vfadd.vv v0, v0, v2\n\t"
        "L_dq4_nobias3%=:\n\t"
        "vfmax.vf v0, v0, %[fmin]\n\t"
        "vfmin.vf v0, v0, %[fmax]\n\t"
        "vse32.v v0, (t2)\n\t"
        "L_dq4_done%=:\n\t"
        "j L_dq1_done%=\n\t"
        "L_dq4_m8%=:\n\t" MMT4D_QUANTIZE_M8N16K8_PREPROCESS MMT4D_QUANTIZE_M8N16K8_COMPUTE_S8
            MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_F32 MMT4D_QUANTIZE_M8N16K8_STORE_F32 "L_dq1_done%=:\n\t"
        :
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [ldc] "r"(k), [nb] "r"(valid_n), [mr] "r"(valid_m),
          [ld_acc] "r"(acc_stride), [colsum] "r"(cols_sum), [scale] "r"(scale), [bias] "r"(bias), [out_zp] "f"(zp_f32),
          [fmax] "f"(max_f), [fmin] "f"(min_f), [out_stride1] "r"(out_stride), [out] "r"(out), [row_sum] "r"(rows_sum)
        : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "v0", "v1",
          "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18",
          "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

static inline void _spe_mmt4d_quantize_s8s8f16_m8n16k8_exact_dq_colrow_bias_clip(void *  lhs,
                                                                                 void *  rhs,
                                                                                 void *  out,
                                                                                 void *  cols_sum,
                                                                                 void *  rows_sum,
                                                                                 void *  scale,
                                                                                 void *  bias,
                                                                                 int64_t kc,
                                                                                 int64_t k,
                                                                                 int64_t valid_m,
                                                                                 int64_t valid_n,
                                                                                 int64_t acc_stride,
                                                                                 int64_t out_stride,
                                                                                 float   zp_f32,
                                                                                 float   max_f,
                                                                                 float   min_f) {
    __asm__ volatile(
        MMT4D_QUANTIZE_M8N16K8_PREPROCESS

            MMT4D_QUANTIZE_M8N16K8_COMPUTE_S8

                MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_F32

                    MMT4D_QUANTIZE_M8N16K8_NARROW_F16 MMT4D_QUANTIZE_M8N16K8_STORE_F16
        :
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [ldc] "r"(k), [nb] "r"(valid_n), [mr] "r"(valid_m),
          [ld_acc] "r"(acc_stride), [colsum] "r"(cols_sum), [scale] "r"(scale), [bias] "r"(bias), [out_zp] "f"(zp_f32),
          [fmax] "f"(max_f), [fmin] "f"(min_f), [out_stride1] "r"(out_stride), [out] "r"(out), [row_sum] "r"(rows_sum)
        : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "v0", "v1",
          "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18",
          "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

static inline void _spe_mmt4d_quantize_u8u8f32_m8n16k8_exact_dq_colrow_bias_clip(void *  lhs,
                                                                                 void *  rhs,
                                                                                 void *  out,
                                                                                 void *  cols_sum,
                                                                                 void *  rows_sum,
                                                                                 void *  scale,
                                                                                 void *  bias,
                                                                                 int64_t kc,
                                                                                 int64_t k,
                                                                                 int64_t valid_m,
                                                                                 int64_t valid_n,
                                                                                 int64_t acc_stride,
                                                                                 int64_t out_stride,
                                                                                 float   zp_f32,
                                                                                 float   max_f,
                                                                                 float   min_f) {
    __asm__ volatile(

        MMT4D_QUANTIZE_M8N16K8_PREPROCESS

            MMT4D_QUANTIZE_M8N16K8_COMPUTE_U8

                MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_F32

                    MMT4D_QUANTIZE_M8N16K8_STORE_F32
        :
        : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [ldc] "r"(k), [nb] "r"(valid_n), [mr] "r"(valid_m),
          [ld_acc] "r"(acc_stride), [colsum] "r"(cols_sum), [scale] "r"(scale), [bias] "r"(bias), [out_zp] "f"(zp_f32),
          [fmax] "f"(max_f), [fmin] "f"(min_f), [out_stride1] "r"(out_stride), [out] "r"(out), [row_sum] "r"(rows_sum)
        : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

}  // namespace mlir::speir::spekernel::ime1
