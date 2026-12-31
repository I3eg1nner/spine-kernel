# 图像展开与还原

[接口索引](INDEX.md) · [公共声明](../../inc/spe_kernel_decl.h) · [用例](../../tests/unit-tests/common)

包含 `<spe_kernel_cxx.h>`，在 `mlir::speir::spekernel` 中选择 `scalar::` 或 `rvv::` 的显式实例。调用方负责检查构建及设备能力。以下接口均由调用方划分输出范围，不在内核内分配线程。

## 接口

### spe_im2col

保留非二维卷积的 `get_spe_im2col_function(march, element_bytes, rank)`。rank 可取 1、3，元素宽度为 1、2、4 字节，填充指针须指向一个有效元素。rank 0、2 返回空函数。二维调用改用下列接口。融合打包入口独立保留。

### spe_im2col_2d_nc

### spe_im2col_2d_nc_common

对 NHWC 的一个批次平面操作。输入指针已定位到组的第一个通道，`i_stride` 为按元素计的 H、W 步长。`i_size` 为输入空间尺寸，`o_start`、`o_size` 为目标矩形的全局起点和局部尺寸。依次按输出行、输出列、窗口行、窗口列、组内通道写入。固定模板传 T、KH、KW、SH、SW，膨胀为 1。通用入口在目标尺寸后传 KH、KW、SH、SW、DH、DW。越界采用指定填充值，空指针表示零。

### spe_col2im_2d_nc

### spe_col2im_2d_nc_common

调用方先初始化累加区。传入列矩形、窗口切片、输出子区及步长，每个输出区域由一个执行单元独占，按顺序累加各片贡献。步长按元素计，通道连续。支持 FP16 到 FP16、FP16 到 FP32、FP32 到 FP32 及 INT32 到 INT32。写 FP16 时每次累加都舍入。INT32 的部分和须可表示。

### spe_conv2d_transpose_finalize

### spe_conv2d_transpose_finalize_quantize

所有切片完成后只调用一次。浮点版对 FP32 累加值加可选偏置、裁剪、转成 FP32 或 FP16。量化版对 INT32 累加值乘逐通道比例，加可选的输出量化域偏置，再取最近偶数、加零点并饱和到 INT8。两端空间步长按元素计。

## Im2Col 切片示例

```cpp
#include <spe_kernel_cxx.h>
int main() {
    using namespace mlir::speir::spekernel;
    float image[]={1,2,3,99,4,5,6,99,7,8,9,99}, col[4]{};
    scalar::spe_im2col_2d_nc_common<float>(
        image,col,{3,3},{4,1},{1,1},{1,1},2,2,1,1,1,1,0,0,1,1,nullptr);
    return col[0]!=5 || col[1]!=6 || col[2]!=8 || col[3]!=9;
}
```

### spe_im2col_pack_2d

**cv**　直调 `scalar、rvv、ime2`　工厂 `ime2 → rvv → scalar`　`stable`

**语义**　把 HWC 窗口直接写成 `[ceil(output_count/mb),ceil(K/kb),mb,kb]`，无需中间列矩阵。设元素宽度为 `B`，`C=in_stride[1]/B`，`K=kernel_h*kernel_w*C`。第 `m` 个局部位置对应全局输出位置 `output_start+m`，沿宽度优先展开。第 `k` 列按 `(kh,kw,channel)` 解码，读取 `(oh*stride_h+kh*dilation_h-pad_top, ow*stride_w+kw*dilation_w-pad_left, channel)`。空间越界、M 尾行和 K 尾列都写入填充值。

**调用约束**　`restricted`。`input_shape`、`output_shape` 均是空间高宽。输入步长为行距和整像素字节数，像素内部通道连续且像素间无额外间隙。输出步长为相邻 M 块和 K 块的字节距离。跨后端按块紧排，偏移与步长保持元素对齐。输入输出分离，`pad_raw` 指向一个可读输出元素。填充参数的顺序是左、右、上、下，均非负。每轴先求 `D=(kernel-1)*dilation+1`，填充后长度小于 `D` 时输出长度为 0，否则为 `floor((padded-D)/stride)+1`。切片须在输出空间内，输出地址已指向本次起点。

**工厂键**　`get_spe_im2col_pack_2d_function(0, 1, 1, 16, 16, {3, 3}, {2, 2}, {1, 1})` 可查到单字节 3×3 窗口。下列键在 V1、V2 工厂中均按输入输出等宽、膨胀 1×1 匹配。scalar 支持表中各行，额外候选受编译及架构位限制。

| 字节数 | M×K 块 | 窗口 | 步幅 | 额外候选 |
| --- | --- | --- | --- | --- |
| 1 | 8×8 | 3×4、6×6、7×8 | 2×2 | RVV |
| 1 | 16×16 | 3×3、3×4、6×8、7×8 | 2×2 | IME2，`vector_info=128` |
| 1 | 32×16 | 3×4、6×8、7×8 | 2×2 | IME2，`vector_info=128` |
| 2 | 16×8 | 3×3、3×4 | 2×2 | 仅 3×3 有 IME2，`vector_info=128` |
| 2 | 8×8 | 3×4 | 2×2 | 无 |
| 4 | 16×8 | 8×8、16×16 | 等于窗口 | RVV |

**特化与陷阱**　表中几何键不检查运行时通道数和切片。V1 的 IME2 单字节 3×4、6×8、7×8 无填充路径按 4 通道处理，使用完整输出行和整 M 块。RVV 单字节 7×8 在 256 位向量、无填充时按整行计算起始和行数，也应限定为 4 通道和整行区间。任意起点、部分行或尾块优先使用 V2 或已核实的 scalar 路径。V1 的 RVV 四字节工厂指向专用实现，不能据此推定同名模板直调可链接。

<details><summary>接口与模板参数 · get_spe_im2col_pack_2d_function</summary>

```cpp
// scalar, rvv, ime2
template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t kb, size_t kernel_h,
          size_t kernel_w, size_t stride_h, size_t stride_w, size_t dilation_h, size_t dilation_w>
void spe_im2col_pack_2d(void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out,
                        int64_t out_offset, const std::array<int64_t, 2> &out_stride,
                        const int64_t *input_shape, const int64_t *output_shape, int64_t pad_left,
                        int64_t pad_right, int64_t pad_top, int64_t pad_bottom, int64_t output_start,
                        int64_t output_count, void *pad_raw);

// mlir::speir::spekernel
spe_im2col_pack_2d_function_def get_spe_im2col_pack_2d_function(
    const uint64_t march, const size_t in_element_bytes, const size_t out_element_bytes,
    const size_t mb, const size_t kb, const std::array<int, 2> expand_kernel_shape,
    const std::array<int, 2> format_strides, const std::array<int, 2> format_dilations);

// 工厂返回的可调用类型
using spe_im2col_pack_2d_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, const int64_t *input_shape, const int64_t *output_shape,
    int64_t pad_left, int64_t pad_right, int64_t pad_top, int64_t pad_bottom, int64_t output_start,
    int64_t output_count, void *pad_raw)>;
```

</details>

<details><summary>工厂查找参数与状态（28 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_element_bytes, out_element_bytes, mb, kb, expand_kernel_shape, format_strides, format_dilations`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `sizeof(float), sizeof(float), 16, 8, {8, 8}, {8, 8}, {1, 1}` | scalar、rvv (patch) | `stable` | `#850`、`#865` |
| `sizeof(float), sizeof(float), 16, 8, {16, 16}, {16, 16}, {1, 1}` | scalar、rvv (patch) | `stable` | `#851`、`#866` |
| `sizeof(int8_t), sizeof(int8_t), 32, 16, {7, 8}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#852`、`#870` |
| `sizeof(int8_t), sizeof(int8_t), 16, 16, {7, 8}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#853`、`#871` |
| `sizeof(int8_t), sizeof(int8_t), 32, 16, {6, 8}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#854`、`#872` |
| `sizeof(int8_t), sizeof(int8_t), 16, 16, {6, 8}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#855`、`#873` |
| `sizeof(int8_t), sizeof(int8_t), 32, 16, {3, 4}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#856`、`#874` |
| `sizeof(int8_t), sizeof(int8_t), 16, 16, {3, 3}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#857`、`#876` |
| `sizeof(int8_t), sizeof(int8_t), 16, 16, {3, 4}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#858`、`#875` |
| `sizeof(int8_t), sizeof(int8_t), 8, 8, {7, 8}, {2, 2}, {1, 1}` | scalar、rvv | `stable` | `#859`、`#869` |
| `sizeof(int8_t), sizeof(int8_t), 8, 8, {6, 6}, {2, 2}, {1, 1}` | scalar、rvv | `stable` | `#860`、`#868` |
| `sizeof(int8_t), sizeof(int8_t), 8, 8, {3, 4}, {2, 2}, {1, 1}` | scalar、rvv | `stable` | `#861`、`#867` |
| `sizeof(_spe_fp16_), sizeof(_spe_fp16_), 16, 8, {3, 3}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#862`、`#877` |
| `sizeof(_spe_fp16_), sizeof(_spe_fp16_), 16, 8, {3, 4}, {2, 2}, {1, 1}` | scalar | `stable` | `#863` |
| `sizeof(_spe_fp16_), sizeof(_spe_fp16_), 8, 8, {3, 4}, {2, 2}, {1, 1}` | scalar | `stable` | `#864` |

patch 表示公共工厂为这两个键选择了专用的 RVV 补丁提取函数。

</details>

### spe_im2col_pack_2d_v2

**cv**　直调 `scalar、rvv、ime2`　工厂 `ime2 → rvv → scalar`　`stable`

**语义**　沿用 V1 的空间到 M、K 坐标映射与上表几何键，按输出视图的逻辑块内位置写入。`in_size` 与 `out_size` 都是两维空间尺寸，输出的物理网格需要根据 `output_count`、通道数、窗口和块形状单独计算。

**调用约束**　`restricted`。模板工厂的输入可写成元素类型或稠密输入视图，直接入口传入视图对象。输出使用 `PackedPtr<T,Tile2D<mb,kb>>`，要求块内及外层均按行序。输入和输出不重叠、等宽且各自 `pack_factor=1`。物理输入行与像素步长、输出两维块步长、工厂返回函数的基址偏移都以字节计。通道数仍由像素步长推得。提供非空等宽填充值，保证全部尾块可写。

**特化与陷阱**　`get_spe_im2col_pack_2d_function_v2<int8_t, PackedPtr<int8_t, Tile2D<16, 16>>, 3, 3, 2, 2, 1, 1>(0)` 给出与前例对应的 V2 工厂。RVV 遇到非零空间填充转入 scalar，四字节路径还检查对齐及尾块。IME2 的非 3×3 路径在像素步长不等于 4 字节或有填充时使用 scalar，完整行、完整块和剩余切片有不同执行路径。RVV 两字节、16×8 块、3×4 窗口的 V2 直调符号为兼容保留，内部转 scalar，工厂没有登记该 RVV 键。

<details><summary>接口与模板参数 · get_spe_im2col_pack_2d_function_v2</summary>

```cpp
// scalar, rvv, ime2
template <typename in_type, typename out_type, int kernel_h, int kernel_w, int stride_h, int stride_w,
          int dilation_h, int dilation_w>
[[gnu::used]] std::enable_if_t<is_pack_storage<in_type, out_type>>
spe_im2col_pack_2d_v2(in_type in, const std::array<int64_t, 2> &in_stride, out_type out,
                      const std::array<int64_t, 2> &out_stride, const std::array<int64_t, 2> &in_size,
                      const std::array<int64_t, 2> &out_size, int64_t pad_left, int64_t pad_right,
                      int64_t pad_top, int64_t pad_bottom, int64_t start, int64_t count, void *pad);
template <typename in_type, typename out_type, int kernel_h, int kernel_w, int stride_h, int stride_w,
          int dilation_h, int dilation_w>
inline std::enable_if_t<!is_pack_storage<in_type, out_type>>
spe_im2col_pack_2d_v2(in_type in, const std::array<int64_t, 2> &in_stride, out_type out,
                      const std::array<int64_t, 2> &out_stride, const std::array<int64_t, 2> &in_size,
                      const std::array<int64_t, 2> &out_size, int64_t pad_left, int64_t pad_right,
                      int64_t pad_top, int64_t pad_bottom, int64_t start, int64_t count, void *pad);

// mlir::speir::spekernel
spe_im2col_pack_2d_function_def get_spe_im2col_pack_2d_function_v2(
    const uint64_t march, std::type_index layout, const std::array<int, 2> &kernel_shape,
    const std::array<int, 2> &strides, const std::array<int, 2> &dilations);
template <typename in_type, typename out_type, int kernel_h, int kernel_w, int stride_h, int stride_w,
          int dilation_h, int dilation_w>
spe_im2col_pack_2d_function_def get_spe_im2col_pack_2d_function_v2(uint64_t march);

// 工厂返回的可调用类型
using spe_im2col_pack_2d_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 2> &in_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 2> &out_stride, const int64_t *input_shape, const int64_t *output_shape,
    int64_t pad_left, int64_t pad_right, int64_t pad_top, int64_t pad_bottom, int64_t output_start,
    int64_t output_count, void *pad_raw)>;
```

</details>

<details><summary>工厂查找参数与状态（28 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `layout, kernel_shape, strides, dilations`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `typeid(PackedPtr<std::array<std::byte, 4>, Tile2D<16, 8>>), {8, 8}, {8, 8}, {1, 1}` | scalar、rvv | `stable` | `#878`、`#894` |
| `typeid(PackedPtr<std::array<std::byte, 4>, Tile2D<16, 8>>), {16, 16}, {16, 16}, {1, 1}` | scalar、rvv | `stable` | `#879`、`#893` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>), {7, 8}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#880`、`#898` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>), {7, 8}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#881`、`#899` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>), {6, 8}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#882`、`#900` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>), {6, 8}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#883`、`#901` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<32, 16>>), {3, 4}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#884`、`#902` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>), {3, 3}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#885`、`#904` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<16, 16>>), {3, 4}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#886`、`#903` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>), {7, 8}, {2, 2}, {1, 1}` | scalar、rvv | `stable` | `#887`、`#897` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>), {6, 6}, {2, 2}, {1, 1}` | scalar、rvv | `stable` | `#888`、`#896` |
| `typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>), {3, 4}, {2, 2}, {1, 1}` | scalar、rvv | `stable` | `#889`、`#895` |
| `typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<16, 8>>), {3, 3}, {2, 2}, {1, 1}` | scalar、ime2 (128 B) | `stable` | `#890`、`#905` |
| `typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<16, 8>>), {3, 4}, {2, 2}, {1, 1}` | scalar | `stable` | `#891` |
| `typeid(PackedPtr<std::array<std::byte, 2>, Tile2D<8, 8>>), {3, 4}, {2, 2}, {1, 1}` | scalar | `stable` | `#892` |

</details>

### spe_patch_embedding_pack_3d

**cv**　直调 `scalar、ime2`　工厂 `ime2 → scalar`　`stable`

**语义**　对单张 HWC 图按行序枚举不重叠的 16×16 patch。每个 token 内按高、宽、通道展开。设 `K=16*16*C`，输出布局为 `[mc,kc,16,kb]`，`kc=ceil(K/kb)`。`mc_start` 和 `mc_count` 按 **16 个 token 的块数** 计，输入从全局 token `16*mc_start` 开始，输出从当前基址的第 0 个块写起。有效 token 上限还受 `token_total` 和实际网格共同限制，剩余位置填充。

**调用约束**　`restricted`。`input_shape={H,W,C}`，`output_shape` 为全局四维块形状。使用能容纳完整窗口的输入。三个输入步长、四个输出步长、偏移都用字节。输出块内连续，末两维步长为 `{kb*B,B}`。输入、输出独立且满足元素对齐，填充值指针非空。处理分片时，若写回全局缓冲区，须自行把 `out_offset` 推进到目标块。

**特化与陷阱**　`get_spe_patch_embedding_pack_3d_function(0, 2, 2, 16, 8, {16, 16}, {16, 16}, {1, 1}, {0, 0, 0, 0})` 对应两字节输入输出。单字节组合改用 16×16 块。仅注册无空间填充、膨胀 1、步幅 16。IME2 的专用路径面向 640×640×4、1600 个 token、100 个 M 块且通道与像素紧排的合法分片。其他尺寸会进入该后端的通用实现。

<details><summary>接口与模板参数 · get_spe_patch_embedding_pack_3d_function</summary>

```cpp
// scalar, ime2
template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t nb, size_t kernel_h,
          size_t kernel_w, size_t stride_h, size_t stride_w, size_t dilation_h, size_t dilation_w>
void spe_patch_embedding_pack_3d(void *in, int64_t in_offset, const std::array<int64_t, 3> &in_stride,
                                 void *out, int64_t out_offset,
                                 const std::array<int64_t, 4> &out_stride, const int64_t *input_shape,
                                 const int64_t *output_shape, int64_t mc_start, int64_t mc_count,
                                 int64_t token_total, void *pad_raw);

// mlir::speir::spekernel
spe_patch_embedding_pack_3d_function_def get_spe_patch_embedding_pack_3d_function(
    const uint64_t march, const size_t in_element_bytes, const size_t out_element_bytes,
    const size_t mb, const size_t nb, const std::array<int, 2> expand_kernel_shape,
    const std::array<int, 2> format_strides, const std::array<int, 2> format_dilations,
    const std::array<int, 4> expand_pad);

// 工厂返回的可调用类型
using spe_patch_embedding_pack_3d_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 3> &in_stride, void *out, int64_t out_offset,
    const std::array<int64_t, 4> &out_stride, const int64_t *input_shape, const int64_t *output_shape,
    int64_t mc_start, int64_t mc_count, int64_t token_total, void *pad_raw)>;
```

</details>

<details><summary>工厂查找参数与状态（4 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_element_bytes, out_element_bytes, mb, nb, expand_kernel_shape, format_strides, format_dilations, expand_pad`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `sizeof(_spe_fp16_), sizeof(_spe_fp16_), 16, 8, {16, 16}, {16, 16}, {1, 1}, {0, 0, 0, 0}` | scalar、ime2 | `stable` | `#906`、`#908` |
| `sizeof(int8_t), sizeof(int8_t), 16, 16, {16, 16}, {16, 16}, {1, 1}, {0, 0, 0, 0}` | scalar、ime2 | `stable` | `#907`、`#909` |

</details>

### spe_patch_embedding_pack_3d_v2

**cv**　直调 `scalar、ime2`　工厂 `ime2 → scalar`　`stable`

**语义**　由 `token_offsets` 逐个指定 16×16×4 patch 的起点，支持改变 token 顺序。第 `t` 项是相对 `in+in_offset` 的无符号 32 位**字节偏移**。展开时再加窗口行、列、通道的字节位移。`token_count` 以 token 计。输出为 `[ceil(token_count/16),128,16,8]`，最后一个 M 块的无效 token 用填充值补齐。

**调用约束**　`restricted`。本入口没有输入边界形状参数，调用者须保证每个起点起的完整 16×16×4 区域可读。输入、偏移表、输出和非空填充值分离，偏移表首地址按 4 字节对齐且至少有 `token_count` 项。scalar 可以按字节步长读取间隔存储的偏移。IME2 完整块及 4、8 个 token 的专用尾部分支按紧排读取。跨后端使用 `token_offsets_stride={4}`、`in_stride={行距,8,2}` 和 `out_stride={32768,256,16,2}`，数据地址与步长保持两字节对齐。

**特化与陷阱**　`get_spe_patch_embedding_pack_3d_v2_function(0, 2, 2, 16, 8, 4, {16, 16}, {1, 1})` 是当前唯一几何与宽度组合。该入口保留原始指针和偏移表 ABI，在普通头文件中声明。`token_offsets_offset` 是偏移表自身的起始字节偏移，不能与表项中的图像相对偏移混用。

<details><summary>接口与模板参数 · get_spe_patch_embedding_pack_3d_v2_function</summary>

```cpp
// scalar, ime2
template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t kb, size_t channels,
          size_t kernel_h, size_t kernel_w, size_t dilation_h, size_t dilation_w>
void spe_patch_embedding_pack_3d_v2(void *in, int64_t in_offset,
                                    const std::array<int64_t, 3> &in_stride, void *token_offsets,
                                    int64_t token_offsets_offset,
                                    const std::array<int64_t, 1> &token_offsets_stride, void *out,
                                    int64_t out_offset, const std::array<int64_t, 4> &out_stride,
                                    int64_t token_count, void *pad_raw);

// mlir::speir::spekernel
spe_patch_embedding_pack_3d_v2_function_def get_spe_patch_embedding_pack_3d_v2_function(
    const uint64_t march, const size_t in_element_bytes, const size_t out_element_bytes,
    const size_t mb, const size_t kb, const size_t channels, const std::array<int, 2> kernel_shape,
    const std::array<int, 2> dilations);

// 工厂返回的可调用类型
using spe_patch_embedding_pack_3d_v2_function_def = std::function<void(
    void *in, int64_t in_offset, const std::array<int64_t, 3> &in_stride, void *token_offsets,
    int64_t token_offsets_offset, const std::array<int64_t, 1> &token_offsets_stride, void *out,
    int64_t out_offset, const std::array<int64_t, 4> &out_stride, int64_t token_count, void *pad_raw)>;
```

</details>

<details><summary>工厂查找参数与状态（2 组后端条件）</summary>

省略首参 `march`。其余参数依次为 `in_element_bytes, out_element_bytes, mb, kb, channels, kernel_shape, dilations`。

| 查找参数 | 登记后端 | 状态 | 登记编号 |
| --- | --- | --- | --- |
| `sizeof(_spe_fp16_), sizeof(_spe_fp16_), 16, 8, 4, {16, 16}, {1, 1}` | scalar、ime2 | `stable` | `#910`、`#911` |

</details>

## 图像展开容量

`B=sizeof(T)` 表示一个存储元素的字节数，`q(x,b)=ceil(x/b)`。偏移、对齐与并发占用见[工作区容量](INDEX.md#工作区容量)。


- 普通二维展开的输出容量为 `o_size[0]*o_size[1]*KH*KW*group_channels` 个元素。
- 输出子区 `H×W`、通道数 C 且步长为正时，Col2Im 累加区至少需要 `(H-1)*acc_stride[0]+(W-1)*acc_stride[1]+C` 项。
- [`spe_im2col_pack_2d`](#spe_im2col_pack_2d)、[`spe_im2col_pack_2d_v2`](#spe_im2col_pack_2d_v2) [直接写块](../../src/scalar/spe_im2col_pack.cc#L52)。像素紧排，`C=in_stride[1]/B`，`K=kh*kw*C`，输出为 `q(M,mb)*q(K,kb)*mb*kb*B` 字节，另备一个等宽填充值。无需再分配稠密列矩阵。例取单字节 9×9×4 输入、3×3 窗口、步幅 2、膨胀 1、无填充，输出空间 4×4。全图 `M=16,K=36`，普通展开用 576 字节，16×16 块用 768 字节。专用后端的整行和整块条件仍须另外核对。
- [`spe_patch_embedding_pack_3d`](#spe_patch_embedding_pack_3d) 的分片从当前地址写 `mc_count*q(16*16*C,kb)*16*kb*B` 字节，mc_count 计块。[`spe_patch_embedding_pack_3d_v2`](#spe_patch_embedding_pack_3d_v2) 计 token，紧排输出为 `q(token_count,16)*32768` 字节，另备 token_count 个 uint32_t 相对字节偏移。每个起点都要能读完 16×16×4 的双字节数据。两者都备一个等宽填充值。
