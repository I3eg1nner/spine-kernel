# 规约

[接口索引](INDEX.md) · [公共声明](../../inc/spe_kernel_decl.h) · [用例](../../tests/unit-tests/common)

包含 `<spe_kernel_cxx.h>`，在 `mlir::speir::spekernel` 中选择 `scalar::` 或 `rvv::` 的显式实例。调用方负责检查构建及设备能力。以下接口均由调用方划分输出范围，不在内核内分配线程。

## 规约输出容量

传参顺序为输入基址、偏移和二维步长，输出基址、偏移和二维步长，最后传独立结果组数 `c` 和归约长度 `n`。偏移和步长均以字节计，起点只计算一次。`c,n` 为正，输入输出自然对齐且读写区域分离。普通规约的输入内轴、输出连续。单行规约可用 CN，传 `c=1`。

### spe_reduce_nc

`spe_reduce_nc<In,Out,op>` 将 `[n,c]` 的每一列归约为一组结果。第 i 组访问 `input[j,i]`，j 从 0 到 n−1。单列且行距等于元素宽度时复用 CN。

### spe_reduce_cn

`spe_reduce_cn<In,Out,op>` 将 `[c,n]` 的每一行归约为一组结果。第 i 组访问 `input[i,j]`。旧库逐行的 `*_nc` 对应这里的 CN。两种布局共用下表，op 为 `spe_reduce_op` 的成员。

| 操作 | In | Out 和每组结果 |
|---|---|---|
| ReduceSum、ReduceMean | FP16、FP32、FP64、8/16/32/64 位有符号和无符号整数 | 同型一项。整数和按位宽回绕，整数均值向零截断 |
| ReduceMax、ReduceMin | 同上 | 同型一项。浮点忽略孤立 NaN，全 NaN 返回 NaN |
| ReduceL2 | FP16、FP32 | 同型一项。每 256 项以内用 FP32 累加平方和，块间以 FP64 合并，再以 FP32 开方 |
| ArgMax、ArgMin | FP16、FP32、INT8 | `int64_t` 一项，归约轴内从零开始的首次极值索引。严格比较，首项为 NaN 时返回 0，后续 NaN 不更新 |
| ReduceMinMax | FP16、FP32 | 同型两项，按 `[c,2]` 紧排，每组先最小值、再最大值，NaN 规则同单独取极值 |

普通输出传 `{sizeof(Out),sizeof(Out)}`，MinMax 传 `{2*sizeof(Out),sizeof(Out)}`，容量分别为 c 和 2c 项。调用方若需要最后一次命中的索引，可先反向排列归约轴，再将结果映射为 `n-1-index`。浮点和与均值的 scalar 使用 double 累加，RVV 的 FP16 输入使用 FP32 累加。归约次序可能改变末位。新接口不附带裁剪。

### spe_reduce_quantize_nc

### spe_reduce_quantize_cn

量化规约采用相同的布局，在 `c,n` 后传 `in_scale,in_zero_point,out_scale,out_zero_point`。输入为 INT8，ReduceSum 输出 INT8，ReduceMean 可输出 INT8、FP16 或 FP32。每次调用使用一组编码。累加后扣除 `n*in_zero_point`，均值再计入除数。整型输出按最近偶数舍入后加零点并饱和，实数输出忽略输出编码。

比例须为有限正数，INT8 零点在可表示范围内，`255*n` 不超过 INT64_MAX。RVV 要求内轴和输出连续，且 `255*n` 不超过 INT32_MAX。超长轴或非紧排的正步长视图回退到 scalar。

## 逐行 L2 范数示例

```cpp
#include <spe_kernel_cxx.h>
int main() {
    using namespace mlir::speir::spekernel;
    float x[] = {3,4,99,5,12,99}, y[] = {-1,0,0,-1}, pairs[4]{};
    int64_t indices[2]{};
    scalar::spe_reduce_cn<float,float,spe_reduce_op::ReduceL2>(x,0,{12,4},y,4,{4,4},2,2);
    scalar::spe_reduce_cn<float,float,spe_reduce_op::ReduceMinMax>(x,0,{12,4},pairs,0,{8,4},2,2);
    scalar::spe_reduce_nc<float,int64_t,spe_reduce_op::ArgMax>(x,0,{12,4},indices,0,{8,8},2,2);
    return y[0]!=-1 || y[1]!=5 || y[2]!=13 || y[3]!=-1 ||
           pairs[0]!=3 || pairs[1]!=4 || pairs[2]!=5 || pairs[3]!=12 ||
           indices[0]!=1 || indices[1]!=1;
}
```

[极值和索引测试](../../tests/unit-tests/common/test_reduce_extrema.cc)覆盖两种布局、行尾填充、偏移、跨向量相同极值及全无穷输入。
