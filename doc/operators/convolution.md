# 直接卷积与深度卷积

[接口索引](INDEX.md) · [调用约定](INDEX.md#调用约定) · [工厂查找示例](INDEX.md#工厂查找示例) · [验证范围](#验证范围) · [已知问题与复现](#已知问题与复现)

[深度卷积工作区](#深度卷积工作区) · [直接卷积容量](#直接卷积的物理容量) · [IME2 额外预读](#ime2-步幅-2-的额外预读) · [布局与步长](#直卷积的空间与字节步长) · [FP16 示例](#fp16-直接卷积示例)

主库 0.5.0 · `spekernel` · C++17 · `<spe_kernel_cxx_helper.h>`。下文的状态按表中具体组合判定。后端名后的字节数指 `vector_info`，没有字节数表示该行未按向量长度筛选。登记后端列只表示集合，优先级以条目开头的工厂候选顺序为准。查找表列出显式条件，额外回退见正文。性能仅说明实现特征，未测量设备吞吐。

## 接口

[spe_direct_conv2d_v2](#spe_direct_conv2d_v2) · [spe_direct_conv2d_quantize_v2](#spe_direct_conv2d_quantize_v2) · [深度卷积](#深度卷积工作区)

### spe_direct_conv2d_v2

[故障复盘 · 步幅 2 的输入行数](#fp16-conv2d) · [布局与字节步长](#直卷积的空间与字节步长)

**nn**　直调 `scalar、ime2`　工厂 `ime2 → scalar`　`stable`

**语义**　对输出坐标 `(y,x)`，左上采样点为 `(y × stride_h, x × stride_w)`。在 3×3 窗口与输入通道上做点积。scalar 使用 float 累加。普通偏置路径先加 float 偏置再窄化到半精度，HP 偏置路径先窄化点积，再加半精度偏置。两者均按转换后的浮点上下界裁剪。

**调用约束**　`restricted`。`b,h,m,n,k` 表示批次数、输出高度、输出宽度、输出通道和输入通道。`kc=ceil(k/8)`。特征为 `[b,输入高度,宽度块,kc,16,8]`，权重为 `[输出通道块,kc,3,3,32,8]`，输出为 `[b,h,m,n]`。特征前三个字节步长分别跨批次、行、宽度块，权重第一个跨输出通道块。块内按上述顺序连续存储。输出三个步长跨批次、行、像素。输入高度至少为 `(h−1) × stride_h + 3`，输入宽度至少为 `(m−1) × stride_w + 3`。预留完整打包块并补齐 K 尾块。IME2 的 3×3 步幅 2 路径需覆盖[下一宽度块的预读](#ime2-步幅-2-的额外预读)，建议每行至少 `ceil(m/8)+1` 块。输出不得覆盖输入。

**特化与陷阱**　三种元素类型均为 `_spe_fp16_`，块为 `{16,32,8}`，`slide_h=1`，扩张率均为 1。步幅 `{1,1}` 可配普通或 HP 偏置裁剪，`{2,2}` 只注册普通偏置裁剪。传有效后处理结构和浮点界限，偏置可省略，非空时按 `n_start/32` 选块。几何步幅按像素计，内存步长按字节计。

**V2 操作数。** 浮点和量化入口使用相同的调用约定。A 为 `ConstPackedPtr<T, Tile2D<MB,KB>>`，B 为 `ConstPackedPtr<T, Tile2D<NB,KB>>`，C 为 `PackedPtr<O, Tile2D<1,1>>`。内外层行优先。K 只含组内输入通道，权重在 KC 与 NB 之间保留 KH、KW。三种视图分别从当前特征、权重和输出的实际起点构造。

```cpp
template<class A, class B, class C, size_t SlideH, size_t KH, size_t KW,
         size_t SH, size_t SW, size_t DH, size_t DW, size_t Epilogue>
void spe_direct_conv2d_v2(A feature, const std::array<int64_t,4>& feature_stride,
                          B weight, const std::array<int64_t,4>& weight_stride,
                          C out, const std::array<int64_t,3>& out_stride,
                          int64_t batch, int64_t h, int64_t m, int64_t n, int64_t k,
                          int64_t m_start, int64_t n_start, void* epilogue);
```

`get_spe_direct_conv2d_function_v2<A,B,C>(march, slide_h, kernel, strides, dilations, epilogue)` 选择固定实例。运行时类型重载在 march 后传 `typeid(spe_mmt4d_operands_t<A,B,C>)`。工厂保留 `spe_direct_conv2d_function_def` 的 17 个参数，分别在三个基址后传有符号字节偏移。直接调用的 14 个参数只保留视图和外层字节步长，不重复应用偏移。空返回值表示无匹配实例。旧直调和工厂符号已撤下，调用方须重新构建。

### spe_direct_conv2d_quantize_v2

[IME1 输入类型与步幅检查](../backends/ime1/SKILL.md#排查逐通道直卷积) · [IME2 物理宽度与逐列参数容量](#ime2-量化直卷积) · [FP16 输出跨块覆盖](#okf-011)

**nn**　直调 `scalar、ime1、ime2`　工厂 `ime2 → ime1 → scalar`　`stable`、`unverified`

**语义**　特征与权重为 `int8_t`。scalar 的常规路径先用 int32 做卷积点积并加入 `MMT4D.cols_sum`（反量化路径允许为 `nullptr`），再转 float，以输出通道对应的 `scale` 缩放并加可选偏置。反量化路径按浮点上下界裁剪后输出 `float` 或窄化为 `_spe_fp16_`。再量化路径用 `nearbyintf` 取整，加 `ReQuantAndDeQuant.zero_point` 后按整数上下界裁剪。HP 路径按半精度读取缩放及偏置，单独计算，不能假设沿用普通路径的列补偿和零点。

**调用约束**　`restricted`。令 `kc=ceil(k/kb)`，特征按 `[b,输入高度,宽度块,kc,mb,kb]`、权重按 `[输出通道块,kc,kh,kw,nb,kb]`、输出按 `[b,h,m,n]` 存储。特征前三个字节步长跨批次、行、宽度块，权重第一个跨输出通道块。内部 K 块、核位置及块内通道连续。三个输出步长跨批次、行和像素。准备完整输入窗口和 K 尾块。`epilogue` 必填。普通路径的比例和列补偿不可空，按 `n_start/nb` 加块内通道索引读取。`slide_h` 参与选择实现，`strides` 决定采样距离。

**已注册组合**　下表所有键都要求 `dilations={1,1}`，均有 scalar 路径。常规路径中，`int8_t` 输出对应 `EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT`，`float` 和 `_spe_fp16_` 输出对应 `EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT`；IME1 的 `8×16×8、3×3、步幅 1` 另保留历史 `EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT`（`_spe_fp16_`）。

| mb×nb×kb | slide_h | 核高×核宽 | 高、宽步幅 | 输出 | 额外后端 |
| --- | ---: | --- | --- | --- | --- |
| 8×16×8 | 1 | 1×3、1×5、1×7、1×11 | 1、1 | `int8_t`、`float` 或 `_spe_fp16_` | IME1 |
| 8×16×8 | 1 | 3×3 | 1、1 | `int8_t`、`float` 或 `_spe_fp16_`（DEQUANT / HP_REQUANT） | IME1 |
| 8×16×8 | 1 | 3×3 | 2、2 | `int8_t`、`float` 或 `_spe_fp16_` | IME1 |
| 8×16×8 | 1 | 5×5 / 7×7 | 1、1 / 2、2 | `int8_t`、`float` 或 `_spe_fp16_` | IME1 |
| 8×8×8 | 2 | 3×3 | 1、1 | `int8_t`、`float` 或 `_spe_fp16_` | IME1 |
| 16×4×8 或 16×8×8 | 1 | 3×3 | 1、1 | `int8_t`、`float` 或 `_spe_fp16_` | IME1 |
| 16×32×16 | 1 | 1×3、1×5、1×7、1×11 | 1、1 | `int8_t`、`float` 或 `_spe_fp16_` | IME2 |
| 16×32×16 | 1 | 3×3 | 1、1 或 2、2 | `int8_t`、`float` 或 `_spe_fp16_` | IME2 |
| 16×32×16 | 1 | 5×5 | 1、1 | `int8_t`、`float` 或 `_spe_fp16_` | IME2 |
| 16×32×16 | 1 | 7×7 | 2、2 | `int8_t`、`float` 或 `_spe_fp16_` | IME2 |
| 8×32×16 | 2 | 3×3 | 1、1 | `int8_t`、`float` 或 `_spe_fp16_` | IME2 |

**特化与陷阱**　工厂参数没有运行时的 `k` 和 `m`，因此命中后还要校验尺寸。IME2 的 7×7 S2 要求 `k>0`，按 `ceil(k/16)` 个输入通道块累加，最后一块补零。IME1 和 IME2 的 5×5 S1、7×7 S2 均按组内有效列读取偏置，组尾不要求额外偏置填充。IME2 的 5×5 S1 对单通道和多通道共用固定 1×5 汇编，每个 KC 按实际输入行距依次计算五行，再前进到下一个 16 通道块。全部行和 KC 归约结束后只做一次后处理，支持 M、N 和 K 尾块。

直调 `spe_direct_conv2d_quantize_v2` 使用上述浮点入口的参数顺序，保留逐输出通道的比例、列补偿和可选偏置。IME1 和 IME2 的标准 INT8 块共享同一份固定几何清单。1×KW 只注册 3、5、7、11，均为单位步幅。未注册的宽度在 scalar 也返回空。调用方须在打包权重前选择其他算法。原通用宽度实现已移除。

```cpp
using A = ConstPackedPtr<int8_t, Tile2D<16,16>>;
using B = ConstPackedPtr<int8_t, Tile2D<32,16>>;
using C = PackedPtr<float, Tile2D<1,1>>;
auto conv = get_spe_direct_conv2d_quantize_function_v2<A,B,C>(
    march, 1, {1,11}, {1,1}, {1,1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
```

每个 1×KW 输入段至少预留 `ceil(m/MB)+ceil((KW-1)/MB)` 个完整的 MC 块。IME1 的 5×5 S1 和 7×7 S2 每行至少预留 `ceil(m/(MB/SW))+1` 块，包含尾块预读。按真实容量填写行距。


## 深度卷积工作区

调用方按 [Pool2D 行表规则](pool_resize.md#池化与插值工作区)准备行指针表，并按当前输入通道块定位权重、输出和参数。空行或越过有效列的采样点取 pad 对应的通道值，空 pad 指针表示零。`cin` 为当前有效通道数，范围是 1 至 NB，末块只写有效输出。调用间共享的数据只读。

### spe_conv2d_dw_pack_weight

### spe_conv2d_gdw_pack_weight

两个打包入口都由 scalar 提供。DW 将 `[IC,KH,KW]` 转为 `[ceil(IC/NB),KH,KW,NB]`。GDW 将 `[IC*mult,KH,KW]` 转为 `[ceil(IC/NB),KH,KW,mult,NB]`，mult 为 2 或 4。尾块补零。打包和计算必须选择相同的 NB、mult 和数据类型。

### spe_conv2d_dw_nc

### spe_conv2d_dw_nc_common

固定入口的模板参数为 T、NB、KH、KW、SH、SW、DH、DW、后处理。通用入口将六个几何参数放在输出步长之后，支持非对称窗口和膨胀。固定几何、NB 清单见[实例定义](../../src/spe_depthwise_common.h)。RVV 的 NB 不得超过 `min(128,2*VLEN/元素位宽)`。大于硬件容量时改用匹配的较小分块或 scalar。

### spe_conv2d_gdw_nc

模板参数为 T、NB、mult、后处理。运行时传窗口高宽、步幅和膨胀。RVV 通道上限为 `min(VLEN/16,32)`（FP32）或 `min(VLEN/16,64)`（FP16、INT8）。输出交错排列，每个输入通道对应连续 mult 项，输出列距须能容纳 `cin*mult` 项。

浮点 DW 和 GDW 使用 `EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP`。INT8 使用 `EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT`，提供逐输出通道比例、可选偏置和补偿、输出零点及裁剪范围。GDW 的比例和偏置按输出顺序，补偿按 `[mult,NB]`。完整示例见[权重布局到计算验证](../../tests/unit-tests/common/test_spatial_transform.cc)。

## 直接卷积的物理容量

令 `q(x,b)=ceil(x/b)`。输入通道块数 `kc=q(k,kb)`，输出通道块数 `nc=q(n,nb)`。

[`spe_direct_conv2d_v2`](#spe_direct_conv2d_v2) 和 [`spe_direct_conv2d_quantize_v2`](#spe_direct_conv2d_quantize_v2) 按实际窗口预留输入平面。对膨胀 1 的连续布局，输入高宽至少为 `H=(h-1)*stride_h+kh`、`W=(m-1)*stride_w+kw`，令物理宽度块数 G 至少为 `q(W,mb)`，再核对具体实现的预读范围。特征按 `[b,H,G,kc,mb,kb]`、权重按 `[nc,kc,kh,kw,nb,kb]` 预留，分别乘对应元素字节数。另备输出、偏置和所选量化参数，参见[直接卷积程序](#fp16-直接卷积示例)。

### IME2 步幅 2 的额外预读

主库 FP16 3×3 步幅 2、块 `{16,32,8}` 的 [IME2 循环](../../src/ime2/spe_direct_conv2d_f16f16.cc#L219)每次处理 8 个输出列。尾块同样将 [a3 设为当前宽度块地址加一个块步长](../../src/ime2/inner-kernel/spe_direct_conv2d_f16f16_inner_kernel.h#L399)，再[读取下一块](../../src/ime2/micro-kernel/spe_direct_conv2d_f16f16_asm.h#L11)。该路径建议每行至少给 `G=q(m,8)+1` 个完整的 16 列块。补齐多余列和 K 尾部，按物理宽度重算行和批次步长。

以 `h=m=k=7` 为例，逻辑输入为 15×15。此时 G 为 2、kc 为 1，按 32 列分配，每行 `2*1*16*8*2=512` 字节，15 行共 7,680 字节。这个容量是按源码核算的建议量。[故障复测](#fp16-conv2d)实际用了 48 列。对[另一个 7×17 输出示例](#直卷积的空间与字节步长)，若切换到 IME2，建议按 4 块共 64 列预留，原程序的 3 块适用于所测 scalar 路径。

### IME2 量化直卷积

宽度块数还要覆盖内核主动读入的下一块。以下是预留建议，按整块初始化尾部并按实际物理布局填写步长。

- 5×5 S1 每行只需 `q(m+4,16)` 个宽度块。最后一块有效输出列不超过 12 时，额外加载复用当前块，未写出的行不依赖下一块。
- 1×3、1×5、1×7、1×11 使用固定展开，每段为末块预留一个额外的 16 列块。
- 2D 的 [7×7、步幅 2](../../src/ime2/inner-kernel/spe_direct_conv2d_quantize_channel_x8x8_inner_kernel.h#L1969) 和 [8 列块、slide_h=2](../../src/ime2/inner-kernel/spe_direct_conv2d_quantize_channel_x8x8_inner_kernel.h#L1396) 都有跨块读取，分别见[加载 a3](../../src/ime2/micro-kernel/spe_direct_conv2d_quantize_channel_x8x8_asm.h#L1094)和[加载 a2](../../src/ime2/micro-kernel/spe_direct_conv2d_quantize_channel_x8x8_asm.h#L785)。每行建议保留 `max(q(W,mb),q(m,8)+1)` 块，mb 分别为 16 和 8。另核对[注册组合及尺寸限制](#spe_direct_conv2d_quantize_v2)。
- 逐列比例和补偿按完整输出通道块准备，起点为 0 且紧排时每数组 `nc*nb` 项。启用的偏置一般也按整块准备，5×5 S1 和 7×7 S2 的偏置只需覆盖组内有效输出列。例如 7×7 会[加载整向量比例](../../src/ime2/inner-kernel/spe_direct_conv2d_quantize_channel_x8x8_inner_kernel.h#L1992)，不能只按最后一块的有效列数准备。

## 直卷积的空间与字节步长

一个样本，3×3 核，步幅为 2，无填充，扩张率为 1。期望输出高 7、宽 17、通道数 33。最后一个窗口左上角在输入的 `(12,32)`，右下角为 `(14,34)`。因此输入至少要有 `(7−1)×2+3 = 15` 行、`(17−1)×2+3 = 35` 列。输入通道数为 9。这张表只对应程序选择的 scalar 路径。若改用 IME2，先核对[额外预读](#ime2-步幅-2-的额外预读)，调整物理宽度、容量和步长。

| 缓冲区 | 物理形状，省略单批次维 | 传给函数的字节步长 |
| --- | --- | --- |
| FP16 特征 | `[15,3,2,16,8]` | `[23040,1536,512,256]` |
| FP16 权重 | `[2,2,3,3,32,8]` | `[9216,4608,1536,512]` |
| FP16 输出 | `[7,17,33]` | `[7854,1122,66]` |
| float 偏置 | `[2,32]` | `bias_stride_0 = 128` |

用 `sizeof` 从各层数组推导字节步长。特征和权重分块后，未填充的尾部为零。参考路径直接使用逻辑坐标计算整数点积，不读取打包数据。每项绝对值至多为 6，每个点积有 81 项，加偏置后绝对值至多为 490。这些整数可用 FP16 精确表示，因此本例可以逐值精确比较。换成任意浮点输入后需另设误差标准。

### FP16 直接卷积示例

[FP16 直接卷积](#spe_direct_conv2d_v2)的步幅、尾块与裁剪 · [编译方法](INDEX.md#运行示例) · [示例目录](INDEX.md#完整示例)

```cpp
#include <spe_kernel_cxx_helper.h>

#include <algorithm>
#include <array>
#include <cstdint>

int main() {
    using namespace mlir::speir::spekernel;
    using T = _spe_fp16_;

    // One batch. M, N and K all end in a partial tile.
    constexpr int H = 7, M = 17, N = 33, K = 9;
    constexpr int MB = 16, NB = 32, KB = 8;
    constexpr int S = 2, R = 3;
    constexpr int IH = (H - 1) * S + R, IW = (M - 1) * S + R;
    constexpr int KC = (K + KB - 1) / KB, NC = (N + NB - 1) / NB;
    constexpr int WC = (IW + MB - 1) / MB;

    using namespace mlir::speir;
    using AView = ConstPackedPtr<T, Tile2D<MB, KB>>;
    using BView = ConstPackedPtr<T, Tile2D<NB, KB>>;
    using CView = PackedPtr<T, Tile2D<1, 1>>;
    auto conv = get_spe_direct_conv2d_function_v2<AView, BView, CView>(
        0, 1, {R, R}, {S, S}, {1, 1}, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    if (!conv) {
        return 1;
    }

    // Generate logical HWC and OHWI data. Pack the valid entries, leaving all tails zero.
    auto pixel = [](int y, int x, int k) {
        return (5 * y + 2 * x + k) % 7 - 3;
    };
    auto tap = [](int n, int dy, int dx, int k) {
        return (n + 3 * dy + dx + k) % 5 - 2;
    };

    static T feature[IH][WC][KC][MB][KB];
    static T weight[NC][KC][R][R][NB][KB];
    static T out[H][M][N];
    float    bias[NC * NB]{};
    for (int y = 0; y < IH; ++y) {
        for (int x = 0; x < IW; ++x) {
            for (int k = 0; k < K; ++k) {
                feature[y][x / MB][k / KB][x % MB][k % KB] = T(pixel(y, x, k));
            }
        }
    }

    for (int n = 0; n < N; ++n) {
        bias[n] = float(n % 9 - 4);
        for (int dy = 0; dy < R; ++dy) {
            for (int dx = 0; dx < R; ++dx) {
                for (int k = 0; k < K; ++k) {
                    weight[n / NB][k / KB][dy][dx][n % NB][k % KB] = T(tap(n, dy, dx, k));
                }
            }
        }
    }

    // Physical strides are bytes. The factory's S above is measured in pixels.
    const std::array<int64_t, 4> fs{ sizeof(feature), sizeof(feature[0]), sizeof(feature[0][0]),
                                     sizeof(feature[0][0][0]) };
    const std::array<int64_t, 4> ws{ sizeof(weight[0]), sizeof(weight[0][0]), sizeof(weight[0][0][0]),
                                     sizeof(weight[0][0][0][0]) };
    const std::array<int64_t, 3> os{ sizeof(out), sizeof(out[0]), sizeof(out[0][0]) };

    spe_epilogue_params_t<float> ep{};
    ep.parameters.AddBias.bias           = bias;
    ep.parameters.AddBias.bias_stride_0  = NB * sizeof(float);
    ep.parameters.MinMaxClip.f_min_value = -12;
    ep.parameters.MinMaxClip.f_max_value = 12;
    conv(feature, 0, fs, weight, 0, ws, out, 0, os, 1, H, M, N, K, 0, 0, &ep);

    // Independent, unpacked integer convolution. All partial sums fit exactly in FP16.
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < M; ++x) {
            for (int n = 0; n < N; ++n) {
                int sum = 0;
                for (int dy = 0; dy < R; ++dy) {
                    for (int dx = 0; dx < R; ++dx) {
                        for (int k = 0; k < K; ++k) {
                            sum += pixel(y * S + dy, x * S + dx, k) * tap(n, dy, dx, k);
                        }
                    }
                }
                if (float(out[y][x][n]) != std::clamp(sum + bias[n], -12.0f, 12.0f)) {
                    return 2;
                }
            }
        }
    }
    return 0;
}
```

## 验证范围

[FP16 直接卷积示例](#fp16-直接卷积示例)在[七套成功构建](INDEX.md#布局与调用示例)中以 scalar 路径逐项核对了 7×17×33 个输出。切换到 IME2 需重新计算[物理宽度与预读范围](#ime2-步幅-2-的额外预读)。A100 的独立对照和原单测的输入问题见[步幅 2 复测](#fp16-conv2d)。

## 已知问题与复现

### OKF-011

**已修正的 HP 输出偏移。** scalar 和 IME1 3×3 S1 的 HP 半精度输出按元素定位第 N 个通道。测试 `Ime1DirectConv2dHpRequant.WritesAllFp16ChannelsAcrossBlocks` 使用独立逐列偏置和输出保护区验证第二、第三个块。

### OKF-015

已移除没有实现的单比例直卷积声明。量化调用使用逐通道的 `spe_direct_conv2d_quantize_v2`。

### FP16-Conv2D

**步幅 2 的直卷积单测少分配了输入。** K3 A100 的[项目回归](INDEX.md#项目回归)有 13 次失败。对照键 1185（scalar）和 1188（IME2）时，两个函数共用[同一份测试缓冲区](../../tests/unit-tests/ime2/test_direct_conv2d_f16f16.cc#L74)。两者都可能读到未分配的数据，直接比较输出无法判断是哪条计算路径有误。

**定位**　以 `B=1,H=7,M=7,N=32,K=7` 为例，H、M 是输出高宽。3×3 核、步幅 2、扩张率 1、无填充时，[IME2 行起点](../../src/ime2/spe_direct_conv2d_f16f16.cc#L259)为 `2*h_index`。最后一个窗口读取第 12 至 14 行（从 0 起），原测试的 `H+2` 只有 9 行。宽度同理，测试中的 `M=32` 需要 65 列，原计算 `(ceil(M/16)+1)*16` 只有 48 列。

**更正测试与验收**　先算逻辑输入高宽 `(H-1)*2+3`、`(M-1)*2+3`，再按[分块布局](#spe_direct_conv2d_v2)准备完整宽度块和 K 尾块，同时更新行、批次的字节步长。IME2 在步幅 2 的尾部也会读下一宽度块，按[预读范围](#ime2-步幅-2-的额外预读)给每行至少 `ceil(M/8)+1` 块。M=7 时仅按 15 列取整得到一块，无法覆盖这次读取。独立对照用 15 行、物理行宽 48、7 个输入通道，在五套交叉库分别开关偏置，两后端每例 7×7×32 个输出（1,568 个）均与参考一致，末尾 128 个保护元素未变。诊断副本补足容量后每套 32 个对应单测均通过。

另一个带尾块的 [scalar 示例](#fp16-直接卷积示例)核对 7×17×33 个输出。在 A100 上复跑已补足输入的测试副本时，可用以下命令。

```sh

./spine_test_ime2 --gtest_filter='*Ime2DirectConv2d_f16f16f16_m16n32_slide1_k3x3_s2x2*'
```
