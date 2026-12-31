---
name: rvv
description: 开发和调试 spine-kernel 的 RVV 向量内核，检查工厂回退、VLEN 与 LMUL、尾块、寄存器分组和向量化性能。
---

# RVV 后端开发

[使用指南](../../SKILL.md) · [算子索引](../../operators/INDEX.md)

## 从公共接口追到向量循环

1. 区分按目标选择的[工厂](../../../src/spe_kernel_cxx_helper.cc)与后端直调。使用 [CN 逐行规约](../../operators/reduce.md#spe_reduce_cn)时直接选择 `rvv::spe_reduce_cn` 的已实例化组合。
2. [RVV 入口](../../../src/rvv/spe_reduce.cc)核对输入输出约束，向[计算实现](../../../src/rvv/inner-kernel/spe_reduce_inner_kernel.h)传入布局、类型和操作。
3. 核对回退条件。例如 [INT8 规约](../../../src/rvv/spe_reduce_quantize.cc)在行内不连续或 INT32 可能溢出时使用标量实现。

## 检查尾块和寄存器

逐行浮点 Sum 和 Mean 双行交错，剩余的奇数行复用单行逻辑。累加器更新保留未激活的尾部，最终水平归约使用首段 VL。FP16 先扩展到 FP32，Mean 最后除以归约长度。检查向量长度边界前后各一项、非连续行距和多行尾块。

ArgMax、ArgMin 的索引为 INT64。检查跨向量的重复极值、无穷值、NaN 及非零偏移。调整 LMUL 前核对同时存活的寄存器组，使用目标工具链的 `objdump -dC` 确认实际指令。

## 复现与测量

用 [GoogleTest](../../../tests/unit-tests/common/test_reduce_extrema.cc) 分别验证 NC 和 CN。用[规约基准](../../../benchmarks/kernels/bench_reduce.cc)固定后端和形状，记录 VLEN、工具链和运行核簇。

```bash
./spine_test_rvv --gtest_filter='ReduceExtrema.*:SpeReduceAllTest.*:SpeReduceQuantized.*'
./spine_bench_rvv --benchmark_filter='^rvv/spe_reduce_cn/sum/outputs:128/length:64$'
```
