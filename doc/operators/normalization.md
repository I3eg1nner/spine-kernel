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

### spe_rotary_embedding_hd

**nn**　直调 `scalar`　工厂 `scalar`　`stable`

**语义**　对 `[batch,sequence,head,dim]` 的最后一维旋转。设 `r` 为旋转长度，`interleaved=true` 配对 `(2i,2i+1)`，否则配对 `(i,i+r/2)`。每对以 float 计算 `(x0×cos-x1×sin, x0×sin+x1×cos)`，转回数据类型。剩余维原样复制。

**调用约束**　`strided`。四维数据与二维缓存的偏移及各维步长均按字节。cos 和 sin 至少覆盖 `[sequence_length,r/2]`，同一序列位置由所有 batch 和 head 共用。各维为正，旋转长度非正时取 `head_dim`，最终 r 必须是正偶数且不超过 `head_dim`。

**特化与陷阱**　按数据类型、缓存类型和配对方式查找。没有独立位置索引参数。增量解码时，调用者应将缓存的起始偏移调到所需位置。不要把缓存第 0 维当成 head。

**查找示例**　`get_spe_rotary_embedding_hd_function(0, typeid(float), typeid(float), false)` 返回对应的 scalar 入口。

<details><summary>接口与模板参数 · get_spe_rotary_embedding_hd_function</summary>

```cpp
// scalar
template <typename data_type, typename cache_type, bool interleaved>
void spe_rotary_embedding_hd(void *input, int64_t input_offset,
                             const std::array<int64_t, 4> &input_stride, void *cos_cache,
                             int64_t cos_cache_offset, const std::array<int64_t, 2> &cos_cache_stride,
                             void *sin_cache, int64_t sin_cache_offset,
                             const std::array<int64_t, 2> &sin_cache_stride, void *output,
                             int64_t output_offset, const std::array<int64_t, 4> &output_stride,
                             int64_t batch_size, int64_t sequence_length, int64_t num_heads,
                             int64_t head_dim, int64_t rotary_embedding_dim);

// mlir::speir::spekernel
spe_rotary_embedding_hd_function_def
get_spe_rotary_embedding_hd_function(const uint64_t march, const std::type_info &data_type,
                                     const std::type_info &cache_type, const bool interleaved);

// 工厂返回的可调用类型
using spe_rotary_embedding_hd_function_def = std::function<void(
    void *input, int64_t input_offset, const std::array<int64_t, 4> &input_stride, void *cos_cache,
    int64_t cos_cache_offset, const std::array<int64_t, 2> &cos_cache_stride, void *sin_cache,
    int64_t sin_cache_offset, const std::array<int64_t, 2> &sin_cache_stride, void *output,
    int64_t output_offset, const std::array<int64_t, 4> &output_stride, int64_t batch_size,
    int64_t sequence_length, int64_t num_heads, int64_t head_dim, int64_t rotary_embedding_dim)>;
```

</details>

<details><summary>工厂查找参数与状态（8 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `data_type, cache_type, interleaved`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(float), typeid(float), false` | scalar | `stable` | `#518` |
| `typeid(float), typeid(float), true` | scalar | `stable` | `#519` |
| `typeid(float), typeid(_spe_fp16_), false` | scalar | `stable` | `#520` |
| `typeid(float), typeid(_spe_fp16_), true` | scalar | `stable` | `#521` |
| `typeid(_spe_fp16_), typeid(float), false` | scalar | `stable` | `#522` |
| `typeid(_spe_fp16_), typeid(float), true` | scalar | `stable` | `#523` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), false` | scalar | `stable` | `#524` |
| `typeid(_spe_fp16_), typeid(_spe_fp16_), true` | scalar | `stable` | `#525` |

</details>

### 旋转位置编码的缓存

[`spe_rotary_embedding_hd`](#spe_rotary_embedding_hd) 的 cos、sin 是两张只读表。每张至少覆盖 `[sequence_length,r/2]`，按缓存类型的字节数、偏移和两维步长计。旋转长度参数非正时取 head_dim，有效旋转长度 r 为正偶数且不超过 head_dim，表在 batch 和 head 间复用。
