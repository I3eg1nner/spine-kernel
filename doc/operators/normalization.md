# 归一化与旋转位置编码

[接口索引](INDEX.md) · [公共声明](../../inc/spe_kernel_decl.h) · [单元测试](../../tests/unit-tests/common)

下列二维计算接口在 `<spe_kernel_cxx.h>` 中声明。使用 `mlir::speir::spekernel` 下的 `scalar::` 或 `rvv::` 显式实例，调用方负责确认构建包含该后端，目标支持所需指令。模板声明不保证所有类型和操作组合均有实例。

## Softmax

`<T>(input,offset,{row_bytes,sizeof(T)},output,offset,{row_bytes,sizeof(T)},c,n,workspace)`。类型为 FP16 或 FP32。两端偏移和行距分别指定，内轴连续。完全原位时两端布局相同，工作区与输入输出分离。`SoftmaxWorkspaceElements(nc,c,n)` 返回每次调用独占的 float 元素数。空形状返回 0，容量溢出抛出异常。工作区为空或数据未对齐时 RVV 调用 scalar。

## 两种归约方向

### spe_softmax_nc

输入为 `[n,c]`，沿行归约，每列得到一组概率。分配 `c*(n+1)` 个 float。

### spe_softmax_cn

输入为 `[c,n]`，沿列归约，每行得到一组概率。分配 `n+8` 个 float，最后 8 个供 FP16 行批处理使用。

### Softmax 调用示例

```cpp
#include <spe_kernel_cxx.h>
#include <cmath>
#include <vector>
int main() {
    using namespace mlir::speir::spekernel;
    float x[] = {1,2,3,99,4,5,6,99}, y[8]{};
    for (bool nc : {true,false}) {
        int c = nc ? 3 : 2, n = nc ? 2 : 3;
        std::vector<float> workspace(SoftmaxWorkspaceElements(nc,c,n));
        auto run = nc ? scalar::spe_softmax_nc<float> : scalar::spe_softmax_cn<float>;
        run(x,0,{16,4},y,0,{16,4},c,n,workspace.data());
        for (int i=0;i<c;++i) {
            float sum = 0;
            for (int j=0;j<n;++j) sum += y[nc ? j*4+i : i*4+j];
            if (std::abs(sum-1.f)>1e-5f) return 1;
        }
        if (y[3] || y[7]) return 2;
    }
}
```

## 归一化

输入输出的行步长和通道步长分别按字节传入，`n` 为行数，`c` 为每行归一化的元素数。gamma 按输出类型连续存储 c 项。仅同型同布局输入与输出可完全原位，辅助输入及其他输出使用独立存储。

### spe_layernorm_nc

`<T>` 支持 FP16 和 FP32。按行计算均值和二阶矩，应用 gamma 和可选 beta。两项参数各自带字节偏移。末尾的 workspace 可传空指针。通道步长可表示转置布局。

```cpp
#include <spe_kernel_cxx.h>
int main() {
    using namespace mlir::speir::spekernel;
    float x[] = {1,3,99,2,4,99}, g[] = {1,1}, y[4]{};
    scalar::spe_layernorm_nc<float>(x,0,12,4,g,0,nullptr,0,y,0,8,4,2,2,0,nullptr);
    return y[0]!=-1 || y[1]!=1 || y[2]!=-1 || y[3]!=1;
}
```

### spe_rms_norm_nc

以下三个接口均支持 FP16 和 FP32 输入输出的四种组合。RMSNorm 在 FP32 计算归一化值，先转回输入类型再乘 gamma。

```cpp
#include <spe_kernel_cxx.h>
#include <cmath>
int main() {
    using namespace mlir::speir::spekernel;
    float x[] = {1,2,3,4}, g[] = {1,1,1,1}, y[4]{};
    scalar::spe_rms_norm_nc<float,float>(x,0,16,4,g,y,0,16,4,1,4,1e-5f);
    for (int i=0;i<4;++i) if (std::abs(y[i]-x[i]/std::sqrt(7.5+1e-5))>1e-6) return 1;
}
```

### spe_simplified_layer_norm_nc

保持 FP32 中间值直到仿射计算结束。可选的 `inverse` 输出每行的均方根倒数，容量为 n 个 float。

### spe_skip_simplified_layer_norm_nc

输入与可选 skip、pre_bias 在 FP32 中求和后做简化归一化。skip 和 residual 是紧排的输入类型 `[n,c]`，pre_bias 长度为 c。可独立省略 residual、mean、inverse。mean 和 inverse 各为 n 个 float，mean 写零。

### spe_rotary_non_interleaved

`<T>(src,cos,sin,dst,rows,src_stride,dst_stride,cos_stride,sin_stride,half,tail_bytes)`，T 为 FP16 或 FP32，数据及缓存同型。每行前 `2*half` 项按前后两半配对，用同一行的 cos 和 sin 做旋转。末尾 `tail_bytes` 原样复制。四个行距都按字节计，缓存行距为零时所有行共享同一份缓存。调用方负责将输入和缓存定位到正确的序列位置。该入口不处理相邻交错配对。
