# spine-kernel 接口索引

**OpenKernelFormat 0.3**　主库 · C++17 · 71 个内核名

[按需求选算子](#常用需求) · [按名称查接口](#专题导航) · [最小调用](#最小调用) · [13 个完整示例](#完整示例)

[调用约定](#调用约定) · [工作区容量](#工作区容量) · [已知限制](#已知限制) · [构建与 K3 实测](#构建与验证) · [条目模板](TEMPLATE.md) · [使用指南](../SKILL.md)

本页收录 `mlir::speir::spekernel` 的接口。逐元素、量化、Softmax 和行归一化直接使用后端模板，见[二维接口迁移](#二维接口迁移)。

在专题内展开“接口与模板参数”和“工厂查找参数与状态”。表中省略首参 [`march`](#架构与选择)，按顺序核对其余参数。V2 直调视图与工厂返回函数的原始指针参数见 [V2 适配器](#v2-视图和适配器)。

保留原工厂的接口沿用历史登记编号。下方构建记录仅对应各自的基线。

## 专题导航

| 专题 | 接口数 | scalar | RVV | IME1 | IME2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [逐元素与量化](#逐元素与量化) · [专题](pointwise.md) | 9 | 9 | 9 | 0 | 0 |
| [访存与重排](#访存与重排) · [专题](memory.md) | 9 | 9 | 4 | 0 | 5 |
| [规约](#规约) · [专题](reduce.md) | 14 | 14 | 8 | 0 | 0 |
| [归一化与旋转位置编码](#归一化与旋转位置编码) · [专题](normalization.md) | 7 | 7 | 6 | 0 | 0 |
| [池化与插值](#池化与插值) · [专题](pool_resize.md) | 5 | 5 | 5 | 0 | 0 |
| [打包与解包](#打包与解包) · [专题](pack.md) | 8 | 7 | 5 | 0 | 7 |
| [图像展开与还原](#图像展开与还原) · [专题](image_transform.md) | 6 | 6 | 4 | 0 | 4 |
| [矩阵乘与量化](#矩阵乘与量化) · [专题](matrix.md) | 8 | 8 | 2 | 3 | 7 |
| [直接卷积与深度卷积](#直接卷积与深度卷积) · [专题](convolution.md) | 5 | 5 | 3 | 1 | 2 |
| 合计 | 71 | 70 | 46 | 4 | 25 |

后端列按工厂候选或无工厂接口的直调后端计数。同一接口可有多个后端。可用类型和操作以具体实例为准。

### 逐元素与量化

| 内核 | 工厂 | 直调声明 | 工厂候选顺序 | 涉及状态 |
| --- | --- | --- | --- | --- |
| [`spe_unary_2d`](pointwise.md#spe_unary_2d) | — | scalar、rvv | 直调 | 显式实例 |
| [`spe_binary_2d`](pointwise.md#spe_binary_2d) | — | scalar、rvv | 直调 | 显式实例 |
| [`spe_unary_2d_quantize`](pointwise.md#spe_unary_2d_quantize) | — | scalar、rvv | 直调 | 显式实例 |
| [`spe_binary_2d_quantize`](pointwise.md#spe_binary_2d_quantize) | — | scalar、rvv | 直调 | 显式实例 |
| [`spe_cast_2d`](pointwise.md#spe_cast_2d) | — | scalar、rvv | 直调 | 显式实例 |
| [`spe_clip_2d`](pointwise.md#spe_clip_2d) | — | scalar、rvv | 直调 | 显式实例 |
| [`spe_quantize_2d`](pointwise.md#spe_quantize_2d) | — | scalar、rvv | 直调 | 显式实例 |
| [`spe_dequantize_2d`](pointwise.md#spe_dequantize_2d) | — | scalar、rvv | 直调 | 显式实例 |
| [`spe_requantize_2d`](pointwise.md#spe_requantize_2d) | — | scalar、rvv | 直调 | 显式实例 |

### 访存与重排

| 内核 | 工厂 | 直调声明 | 工厂候选顺序 | 涉及状态 |
| --- | --- | --- | --- | --- |
| [`spe_concat`](memory.md#spe_concat) | `get_spe_concat_function` | scalar、ime2 | ime2 → scalar | `stable` |
| [`spe_concat_quantize`](memory.md#spe_concat_quantize) | `get_spe_concat_quantize_function` | scalar、ime2 | ime2 → scalar | `stable` |
| [`spe_fill_n`](memory.md#spe_fill_n) | `get_spe_fill_n_function` | scalar、rvv | rvv → scalar | `stable` |
| [`spe_memcpy`](memory.md#spe_memcpy) | `get_spe_memcpy_function` | scalar、rvv | rvv → scalar | `stable` |
| [`spe_memcpy2d`](memory.md#spe_memcpy2d) | `get_spe_memcpy2d_function` | scalar、rvv | rvv → scalar | `stable` |
| [`spe_pad`](memory.md#spe_pad) | `get_spe_pad_function` | scalar、rvv | scalar | `stable`、`unverified` |
| [`spe_permute`](memory.md#spe_permute) | `get_spe_permute_function` | scalar、rvv、ime2 | ime2 → rvv → scalar | `stable` |
| [`spe_permute_3d`](memory.md#spe_permute_3d) | `get_spe_permute_3d_function` | scalar、ime2 | ime2 → scalar | `stable` |
| [`spe_split`](memory.md#spe_split) | `get_spe_split_function` | ime2 | ime2 → scalar | `stable` |

### 规约

| 内核 | 工厂 | 直调声明 | 工厂候选顺序 | 涉及状态 |
| --- | --- | --- | --- | --- |
| [`spe_reduce`](reduce.md#spe_reduce) | `get_spe_reduce_function` | scalar、rvv | rvv → scalar | `stable` |
| [`spe_reduce_L2_cn`](reduce.md#spe_reduce_l2_cn) | `get_spe_reduce_L2_cn_function` | scalar | scalar | `stable` |
| [`spe_reduce_L2_nc`](reduce.md#spe_reduce_l2_nc) | `get_spe_reduce_L2_nc_function` | scalar、rvv | scalar | `stable`、`experimental` |
| [`spe_reduce_avg_cn`](reduce.md#spe_reduce_avg_cn) | `get_spe_reduce_avg_cn_function` | scalar | scalar | `stable`、`unverified` |
| [`spe_reduce_avg_cn_quantize_single`](reduce.md#spe_reduce_avg_cn_quantize_single) | `get_spe_reduce_avg_cn_quantize_single_function` | scalar | scalar | `stable` |
| [`spe_reduce_avg_nc`](reduce.md#spe_reduce_avg_nc) | `get_spe_reduce_avg_nc_function` | scalar、rvv | rvv → scalar | `stable`、`unverified` |
| [`spe_reduce_avg_nc_quantize_channel`](reduce.md#spe_reduce_avg_nc_quantize_channel) | `get_spe_reduce_avg_nc_quantize_channel_function` | scalar、rvv | rvv → scalar | `unverified` |
| [`spe_reduce_avg_nc_quantize_single`](reduce.md#spe_reduce_avg_nc_quantize_single) | `get_spe_reduce_avg_nc_quantize_single_function` | scalar、rvv | rvv → scalar | `stable` |
| [`spe_reduce_max_cn`](reduce.md#spe_reduce_max_cn) | `get_spe_reduce_max_cn_function` | scalar、rvv | rvv → scalar | `stable` |
| [`spe_reduce_max_nc`](reduce.md#spe_reduce_max_nc) | `get_spe_reduce_max_nc_function` | scalar、rvv | rvv → scalar | `stable` |
| [`spe_reduce_sum_cn`](reduce.md#spe_reduce_sum_cn) | `get_spe_reduce_sum_cn_function` | scalar | scalar | `stable`、`unverified` |
| [`spe_reduce_sum_cn_quantize_single`](reduce.md#spe_reduce_sum_cn_quantize_single) | `get_spe_reduce_sum_cn_quantize_single_function` | scalar | scalar | `stable` |
| [`spe_reduce_sum_nc`](reduce.md#spe_reduce_sum_nc) | `get_spe_reduce_sum_nc_function` | scalar、rvv | rvv → scalar | `stable`、`unverified` |
| [`spe_reduce_sum_nc_quantize_single`](reduce.md#spe_reduce_sum_nc_quantize_single) | `get_spe_reduce_sum_nc_quantize_single_function` | scalar、rvv | rvv → scalar | `stable` |

### 归一化与旋转位置编码

| 内核 | 工厂 | 直调声明 | 工厂候选顺序 | 涉及状态 |
| --- | --- | --- | --- | --- |
| [`spe_softmax_nc`](normalization.md#spe_softmax_nc) | — | scalar、rvv | 直调 | 显式实例 |
| [`spe_softmax_cn`](normalization.md#spe_softmax_cn) | — | scalar、rvv | 直调 | 显式实例 |
| [`spe_layernorm_nc`](normalization.md#spe_layernorm_nc) | — | scalar、rvv | 直调 | 显式实例 |
| [`spe_rms_norm_nc`](normalization.md#spe_rms_norm_nc) | — | scalar、rvv | 直调 | 显式实例 |
| [`spe_simplified_layer_norm_nc`](normalization.md#spe_simplified_layer_norm_nc) | — | scalar、rvv | 直调 | 显式实例 |
| [`spe_skip_simplified_layer_norm_nc`](normalization.md#spe_skip_simplified_layer_norm_nc) | — | scalar、rvv | 直调 | 显式实例 |
| [`spe_rotary_embedding_hd`](normalization.md#spe_rotary_embedding_hd) | `get_spe_rotary_embedding_hd_function` | scalar | scalar | `stable` |

### 池化与插值

| 内核 | 工厂 | 直调声明 | 工厂候选顺序 | 涉及状态 |
| --- | --- | --- | --- | --- |
| [`spe_avgpool_nc`](pool_resize.md#spe_avgpool_nc) | `get_spe_avgpool_nc_function` | scalar、rvv | rvv → scalar | `stable` |
| [`spe_avgpool_nc_quantize_single`](pool_resize.md#spe_avgpool_nc_quantize_single) | `get_spe_avgpool_nc_quantize_single_function` | scalar、rvv | rvv → scalar | `stable` |
| [`spe_maxpool_nc`](pool_resize.md#spe_maxpool_nc) | `get_spe_maxpool_nc_function` | scalar、rvv | rvv → scalar | `stable` |
| [`spe_resize_linear_nc`](pool_resize.md#spe_resize_linear_nc) | `get_spe_resize_linear_nc_function` | scalar、rvv | rvv → scalar | `stable` |
| [`spe_resize_nearest_nc`](pool_resize.md#spe_resize_nearest_nc) | `get_spe_resize_nearest_nc_function` | scalar、rvv | rvv → scalar | `stable` |

### 打包与解包

| 内核 | 工厂 | 直调声明 | 工厂候选顺序 | 涉及状态 |
| --- | --- | --- | --- | --- |
| [`spe_pack`](pack.md#spe_pack) | `get_spe_pack_function` | scalar、rvv、ime2 | ime2 → rvv → scalar | `stable` |
| [`spe_pack_v2`](pack.md#spe_pack_v2) | `get_spe_pack_function_v2` | scalar、rvv、ime2 | ime2 → rvv → scalar | `stable` |
| [`spe_pack_dnn_32x8`](pack.md#spe_pack_dnn_32x8) | `get_spe_pack_dnn_32x8_function` | ime2 | ime2 | `stable` |
| [`spe_pack_slide`](pack.md#spe_pack_slide) | `get_spe_pack_slide_function` | scalar、rvv、ime2 | ime2 → rvv → scalar | `stable`、`unverified` |
| [`spe_pack_slide_v2`](pack.md#spe_pack_slide_v2) | `get_spe_pack_slide_function_v2` | scalar、rvv、ime2 | ime2 → rvv → scalar | `stable` |
| [`spe_repack`](pack.md#spe_repack) | `get_spe_repack_function` | rvv | rvv → scalar | `stable` |
| [`spe_shuffle_pack_x4`](pack.md#spe_shuffle_pack_x4) | `get_spe_shuffle_pack_x4_function` | scalar、ime2 | ime2 → scalar | `stable` |
| [`spe_unpack`](pack.md#spe_unpack) | `get_spe_unpack_function` | scalar、ime2 | ime2 → scalar | `stable`、`unverified` |

### 图像展开与还原

| 内核 | 工厂 | 直调声明 | 工厂候选顺序 | 涉及状态 |
| --- | --- | --- | --- | --- |
| [`spe_col2im_nwc`](image_transform.md#spe_col2im_nwc) | `get_spe_col2im_nwc_function` | scalar、rvv | rvv → scalar | `stable` |
| [`spe_im2col`](image_transform.md#spe_im2col) | `get_spe_im2col_function` | scalar、rvv | rvv → scalar | `stable`、`unverified` |
| [`spe_im2col_pack_2d`](image_transform.md#spe_im2col_pack_2d) | `get_spe_im2col_pack_2d_function` | scalar、rvv、ime2 | ime2 → rvv → scalar | `stable` |
| [`spe_im2col_pack_2d_v2`](image_transform.md#spe_im2col_pack_2d_v2) | `get_spe_im2col_pack_2d_function_v2` | scalar、rvv、ime2 | ime2 → rvv → scalar | `stable` |
| [`spe_patch_embedding_pack_3d`](image_transform.md#spe_patch_embedding_pack_3d) | `get_spe_patch_embedding_pack_3d_function` | scalar、ime2 | ime2 → scalar | `stable` |
| [`spe_patch_embedding_pack_3d_v2`](image_transform.md#spe_patch_embedding_pack_3d_v2) | `get_spe_patch_embedding_pack_3d_v2_function` | scalar、ime2 | ime2 → scalar | `stable` |

### 矩阵乘与量化

| 内核 | 工厂 | 直调声明 | 工厂候选顺序 | 涉及状态 |
| --- | --- | --- | --- | --- |
| [`spe_mmt4d_add_quantize_v2`](matrix.md#spe_mmt4d_add_quantize_v2) | `get_spe_mmt4d_add_quantize_function_v2` | scalar、ime1、ime2 | ime2 → ime1 → scalar | `stable` |
| [`spe_mmt4d_quantize_v2`](matrix.md#spe_mmt4d_quantize_v2) | `get_spe_mmt4d_quantize_function_v2` | scalar、ime1、ime2 | ime2 → ime1 → scalar | `stable`、`unverified` |
| [`spe_mmt4d`](matrix.md#spe_mmt4d) | `get_spe_mmt4d_function` | scalar、ime2 | ime2 → scalar | `stable` |
| [`spe_mmt4d_quantize`](matrix.md#spe_mmt4d_quantize) | `get_spe_mmt4d_quantize_function` | scalar、ime1、ime2 | ime2 → ime1 → scalar | `stable`、`unverified` |
| [`spe_mmt4d_repack`](matrix.md#spe_mmt4d_repack) | `get_spe_mmt4d_repack_function` | scalar、ime2 | ime2 → scalar | `stable` |
| [`spe_mmt4d_repack_quantize`](matrix.md#spe_mmt4d_repack_quantize) | `get_spe_mmt4d_repack_quantize_function` | scalar、ime2 | ime2 → scalar | `stable`、`unverified` |
| [`spe_mmt4d_transb`](matrix.md#spe_mmt4d_transb) | `get_spe_mmt4d_transb_function` | scalar、rvv | rvv → scalar | `stable` |
| [`spe_mmt4d_v2`](matrix.md#spe_mmt4d_v2) | `get_spe_mmt4d_function_v2` | scalar、rvv、ime2 | ime2 → rvv → scalar | `stable` |

### 直接卷积与深度卷积

| 内核 | 工厂 | 直调声明 | 工厂候选顺序 | 涉及状态 |
| --- | --- | --- | --- | --- |
| [`spe_direct_conv2d_v2`](convolution.md#spe_direct_conv2d_v2) | `get_spe_direct_conv2d_function_v2` | scalar、ime2 | ime2 → scalar | `stable` |
| [`spe_direct_conv2d_quantize_v2`](convolution.md#spe_direct_conv2d_quantize_v2) | `get_spe_direct_conv2d_quantize_function_v2` | scalar、ime1、ime2 | ime2 → ime1 → scalar | `stable`、`unverified` |
| [`spe_dwconv2d_nc`](convolution.md#spe_dwconv2d_nc) | `get_spe_dwconv2d_nc_function` | scalar | rvv → scalar | `stable`、`unverified` |
| [`spe_dwconv_nc`](convolution.md#spe_dwconv_nc) | `get_spe_dwconv_nc_function` | scalar、rvv | rvv → scalar | `stable` |
| [`spe_dwconv_nc_quantize_channel`](convolution.md#spe_dwconv_nc_quantize_channel) | `get_spe_dwconv_nc_quantize_channel_function` | scalar、rvv | rvv → scalar | `stable`、`unverified` |

## 常用需求

| 计算需求 | 入口 | 选择条件与容易忽略的限制 |
| --- | --- | --- |
| 逐元素加、乘、广播 | [spe_binary_2d](pointwise.md#spe_binary_2d) | 分别传入两个输入的行列数 |
| ReLU、GELU、Swish | [spe_unary_2d](pointwise.md#spe_unary_2d) | INT8 查 [spe_unary_2d_quantize](pointwise.md#spe_unary_2d_quantize) |
| 量化、反量化、再量化 | [spe_quantize_2d](pointwise.md#spe_quantize_2d)、[spe_dequantize_2d](pointwise.md#spe_dequantize_2d)、[spe_requantize_2d](pointwise.md#spe_requantize_2d) | 每次调用使用一组编码 |
| 二维转置、三维换轴 | [`spe_permute`](memory.md#spe_permute)、[`spe_permute_3d`](memory.md#spe_permute_3d) | 三维的 `permute_order[d]` 指定输出轴 d 来自哪个输入轴 |
| 按列拼接、按轴拆分 | [`spe_concat`](memory.md#spe_concat)、[`spe_split`](memory.md#spe_split) | 拼接矩阵行数相同。拆分的各段长度之和等于被拆轴长度 |
| 求和、极值、ArgMax | [`spe_reduce`](reduce.md#spe_reduce) | 一维输入。ArgMax 输出 int64 索引。二维行、列求和分别查 [NC](reduce.md#spe_reduce_sum_nc)、[CN](reduce.md#spe_reduce_sum_cn) |
| L2 范数、均值 | [`spe_reduce_L2_nc`](reduce.md#spe_reduce_l2_nc)、[`spe_reduce_avg_nc`](reduce.md#spe_reduce_avg_nc) | `[N,C]` 逐行归约到 `[N]`。L2 NC 工厂只选 scalar。[逐通道量化平均](reduce.md#spe_reduce_avg_nc_quantize_channel)实测不写输出 |
| RMSNorm、LayerNorm | [spe_rms_norm_nc](normalization.md#spe_rms_norm_nc)、[spe_layernorm_nc](normalization.md#spe_layernorm_nc) | 按行和通道分别传字节步长 |
| 残差加法后简化归一化 | [spe_skip_simplified_layer_norm_nc](normalization.md#spe_skip_simplified_layer_norm_nc) | 残差和统计量可独立省略 |
| Softmax | [NC](normalization.md#spe_softmax_nc)、[CN](normalization.md#spe_softmax_cn) | 均沿 N 归约。NC 逐列，CN 逐行 |
| RoPE 旋转位置编码 | [`spe_rotary_embedding_hd`](normalization.md#spe_rotary_embedding_hd) | `[batch,sequence,head,dim]`。相邻配对用 `interleaved=true`，前后半段配对用 `false`。增量解码需移动缓存偏移 |
| 平均池化、最大池化 | [`spe_avgpool_nc`](pool_resize.md#spe_avgpool_nc)、[`spe_maxpool_nc`](pool_resize.md#spe_maxpool_nc) | 准备窗口指针、掩码和整组通道的填充值。最大池化遇到全负输入时，填零会改变结果 |
| 线性、双线性、最近邻缩放 | [`spe_resize_linear_nc`](pool_resize.md#spe_resize_linear_nc)、[`spe_resize_nearest_nc`](pool_resize.md#spe_resize_nearest_nc) | 线性插值的 rank 1 对应宽，rank 2 对应高宽。核对坐标模式和切片起点 |
| 分块与还原 | [`spe_pack`](pack.md#spe_pack)、[`spe_pack_v2`](pack.md#spe_pack_v2)、[`spe_unpack`](pack.md#spe_unpack) | 先确定元素宽度、块形状、块内和块间次序。Pack 的注册范围大于可往返的组合 |
| 滑窗展开、重叠累加 | [`spe_im2col`](image_transform.md#spe_im2col)、[`spe_col2im_nwc`](image_transform.md#spe_col2im_nwc) | 二维图像用 rank 2。Col2Im 可能叠加多项，带膨胀时还要核对列布局。特定量化键传 `march=0` 仍可能命中 RVV |
| 展开后直接分块 | [`spe_im2col_pack_2d_v2`](image_transform.md#spe_im2col_pack_2d_v2) | 同时检查窗口几何、块形状、填充及切片。普通 Im2Col 的合法形状未必有对应的融合入口 |
| 浮点 GEMM、MatMul | [`spe_mmt4d_v2`](matrix.md#spe_mmt4d_v2) | 左矩阵为 `M×K`，右矩阵为 `N×K`。按已注册组合为右块选择 `Tile2D` 或 `Tile2D_T` |
| INT8 GEMM、INT4 权重 | [`spe_mmt4d_quantize_v2`](matrix.md#spe_mmt4d_quantize_v2) | 先定输出类型与后处理，再确定块和压缩轴。检查 [IME2 HP 的累加误差](matrix.md#okf-008) |
| FP16 直接卷积 | [`spe_direct_conv2d_v2`](convolution.md#spe_direct_conv2d_v2) | 3×3 核，步幅 1 或 2。输出高 7、步幅 2 需要至少 15 行输入，另须补足宽度和通道块 |
| 逐通道量化直卷积、深度卷积 | [`spe_direct_conv2d_quantize_v2`](convolution.md#spe_direct_conv2d_quantize_v2)、[`spe_dwconv_nc_quantize_channel`](convolution.md#spe_dwconv_nc_quantize_channel) | 量化直卷积只接受固定几何。深度卷积按窗口组装指针数组，核对 RVV 25、49 路的裁剪限制 |

例如，逐行处理 `float[2][8]` 时传 `n=2, c=8`。若每行另有 4 个填充元素，将行距设为 `12*sizeof(float)`，通道步长仍为 `sizeof(float)`。

## 完整示例

九个专题各有可单独运行的 C++17 程序。点击程序名查看代码，点击布局或接口名查看调用约束。见[编译与运行方法](#运行示例)和[验证范围](#布局与调用示例)。

| 程序 | 布局与接口 | 可核对的结果 |
| --- | --- | --- |
| [Binary](pointwise.md#spe_binary_2d) | 单值广播 | 浮点向量乘以 2，半精度输出 `[2,4,6,8]` |
| [Pack V1](pack.md#spe_pack) | [行序分块与还原](pack.md#pack-和-unpack) | 2×9 输入打成两个 8×8 块，核对填充值与两端的保护值 |
| [Pack V2](pack.md#spe_pack_v2) | [列序视图](#v2-视图和适配器) | 9×2 输入按块内列序写入，第二块距第一块 64 字节 |
| [量化 MMT4D V2](matrix.md#spe_mmt4d_quantize_v2) | [点积与列补偿](matrix.md#mmt4d-的点积与补偿) | 两次点积得 32、5，加列补偿 7、−3 后输出 `[39,2]` |
| [Softmax](normalization.md#softmax-调用示例) | [两种归约方向](normalization.md#两种归约方向) | 检查行、列概率和与行尾留白 |
| [PReLU](pointwise.md#prelu-调用示例) | [逐列斜率与量化](pointwise.md#逐列斜率与量化) | 不同列的负半轴斜率独立，行尾留白不变 |
| [LayerNorm NC](normalization.md#spe_layernorm_nc) | 独立行距 | 输入每行保留一项填充，输出紧排 |
| [带偏移的转置](memory.md#二维转置示例) | [二维转置](memory.md#spe_permute) | 跳过 4 字节头，将 2×3 的 int32 矩阵转置成 `[1,4,2,5,3,6]` |
| [L2 与裁剪](reduce.md#逐行-l2-范数示例) | [行 L2 范数](reduce.md#spe_reduce_l2_nc) | 输入行距 12 字节，范数 5 和 13 裁剪为 5 和 10，输出两端的保护值不变 |
| [RMSNorm](normalization.md#spe_rms_norm_nc) | 独立接口 | 核对四个归一化输出 |
| [窗口掩码与裁剪](pool_resize.md#平均池化示例) | [平均池化](pool_resize.md#spe_avgpool_nc) | 3×3 窗口排除一个位置，两个通道的均值为 9 和 18，裁剪后为 9 和 10 |
| [Im2Col](image_transform.md#im2col-切片示例) | [二维窗口展开](image_transform.md#spe_im2col) | 校验三个跨行窗口的 12 个元素及点积 `[18,18,37]` |
| [FP16 Conv2D](convolution.md#fp16-直接卷积示例) | [半精度直接卷积](convolution.md#spe_direct_conv2d_v2) | 检查步幅 2、三个分块维度的尾部、偏置与裁剪，共 3,927 个输出 |

## 调用约定

[最小调用](#最小调用) · [编译运行](#运行示例) · [工厂查找](#工厂查找示例) · [头文件](#入口与头文件) · [二维接口迁移](#二维接口迁移) · [架构与选择](#架构与选择) · [内存与数值](#内存与数值) · [工作区](#工作区容量) · [V2 视图](#v2-视图和适配器) · [后处理](#后处理) · [状态判定](#状态判定)

适用于 `spine-kernel 0.5.0` 的公开 C++17 接口。专题中相同的约定在此统一说明。优先选择工厂，并检查返回的 `std::function`。需要锁定后端时，先核实该特化的公开直调声明、库符号和 CPU 能力。

### 最小调用

以下示例对四个浮点数做逐元素加法。三个偏移均为零，每行 16 字节，两个输入形状都是 `[1,4]`。

```cpp
#include <spe_kernel_cxx_helper.h>

int main() {
    using namespace mlir::speir::spekernel;
    float a[] = {1, 2, 3, 4}, b[] = {4, 3, 2, 1}, y[4]{};
    scalar::spe_binary_2d<float, float, float, spe_binary_op::ADD>(
        a, 0, sizeof(a), b, 0, sizeof(b), y, 0, sizeof(y), 1, 4, 1, 4);
    for (float v : y) if (v != 5) return 2;
    return 0;
}
```

### 运行示例

将上面的最小调用或[示例目录](#完整示例)中的一个完整 `cpp` 代码块保存为 `example.cc`。`PREFIX` 指向与本机架构及编译器 ABI 匹配的[安装目录](TEMPLATE.md#构建与链接)，其中应有 `include/spe_kernel_cxx_helper.h` 和 `lib/libspekernel.a`。

```sh
out=$(mktemp -d) &&
c++ -std=c++17 -O2 -I"$PREFIX/include" example.cc \
    "$PREFIX/lib/libspekernel.a" -latomic -o "$out/example" &&
    "$out/example"
```

示例目录中的程序传入 `march=0`，在所列组合中选择 scalar。返回 0 表示通过，1 表示工厂未命中，2 表示数值或边界检查失败。两个 Pack 示例另用 3 表示输出两端的保护值被改写。

以下用 SpacemiT Clang 交叉编译。`RISCV_ROOT_PATH` 指向工具链根目录，`CXX` 指向其 `bin/clang++`，`PREFIX` 指向目标库安装目录，`QEMU` 指向 `qemu-riscv64`。编译和运行使用同一 sysroot。改用 GCC 时，按[工具链配置](../../cmake/linux_riscv64.toolchain.cmake)选择与目标库一致的 `-march`。

```sh
SYSROOT="$RISCV_ROOT_PATH/sysroot"
if [ ! -d "$SYSROOT" ] && [ -d "$RISCV_ROOT_PATH/sysroots/rva22" ]; then
  SYSROOT="$RISCV_ROOT_PATH/sysroots/rva22"
fi
out=$(mktemp -d) &&
"$CXX" -O2 --sysroot="$SYSROOT" -std=c++17 \
  -march=rv64gcv_zfh_zvfh_zba_zicbop_xsmtvdotii -mabi=lp64d \
  -I"$PREFIX/include" example.cc "$PREFIX/lib/libspekernel.a" -latomic -o "$out/example" &&
    "$QEMU" -cpu max -L "$SYSROOT" "$out/example"
```

在兼容的目标设备上核对加速后端的输出。运行前确认[架构位](#架构与选择)和[工作区容量](#工作区容量)。

### 工厂查找示例

专题中只有一行的 `get_spe_…(...)` 是最小查找表达式，可按下面的程序验证。替换 `auto chosen =` 右侧的表达式即可。示例检查工厂是否命中，不访问张量。需要实际运算时，按条目中的返回类型传参，并检查同一条目的内存限制。

```cpp
#include <spe_kernel_cxx_helper.h>

int main() {
    using namespace mlir::speir;
    using namespace mlir::speir::spekernel;
    const uint64_t march = 0;
    auto chosen = get_spe_memcpy_function(march);
    return chosen ? 0 : 1;
}
```

上例预期非空。对只有 IME2 入口的 `spe_pack_dnn_32x8`，传入 0 时预期为空，应将最后一行改成 `return chosen ? 1 : 0;`。未定义的工厂无法使用这段程序验证回退。

### 入口与头文件

| 入口 | 需要知道的约束 |
| --- | --- |
| `<spe_kernel_cxx_helper.h>` | 通用入口。包含主库的普通和 V2 声明，工厂位于 `mlir::speir::spekernel` |
| `<spe_kernel_cxx.h>`、`<spe_kernel_cxx_v2.h>` | 明确后端的调用使用 `scalar::`、`rvv::`、`ime1::`、`ime2::`。仅使用该头实际声明的入口 |
| `spe_kernel_func_types.h`、`spe_kernel_func_types_v2.h` | 函数类型、参数宏、模板和视图约束。工厂可能共享返回类型，名称相近不保证参数可互换 |
| `spe_kernel_data_types.h`、`spe_kernel_op_types.h` | 数据类型头从 `spine-tensor-types` 引入 `data_types.hpp`。V2 函数类型头另引入 `packed_ptr.hpp`，视图在 `mlir::speir`。操作枚举在 `spekernel`。`EPILOGUE_TYPE_*` 常量在全局命名空间 |
| `spe_kernel.h` | 当前版本未提供可调用的 C 入口 |

签名中无后端前缀的直调声明在条目标出的命名空间中查找。工厂返回函数的实际参数以该条的可调用类型为准。直调模板的声明允许编译许多写法，缺少对应实例时会在链接阶段出现未定义引用。只有在工厂定义存在、链接成功且查找未命中时，才有机会检查空函数。调用空的 `std::function` 会抛出 `std::bad_function_call`。

### 二维接口迁移

逐元素、量化和归一化改用 `spe_kernel_cxx.h` 中的后端模板。旧的一维工厂及函数类型已删除，调用方需更新参数并重新编译。Softmax 的两个数值参数依次为独立分布数 c、归约长度 n，步长传二维字节数组。旧的逐行 Softmax 应使用 CN，逐列使用 NC。归一化的普通、RMS、简化和带残差的简化模式使用各自的入口。


### 架构与选择

`march` 是 `uint64_t` 架构信息值。集成时使用匹配版本的 `spine-runtime` 提供的 `SpineArchInfoDef::value`，例如已获得的 `SpineCoreInfo` 对象的 `arch_info.value`。需要构造该类型的程序另行包含 `<spert_arch_info.h>` 并提供 runtime 的 include 路径。主库安装头不包含该文件。优先取目标设备实际值，不能仅根据编译机或编译选项猜测运行时能力。

| 后端开发指南 | 编入库的条件 | 运行时常用字段 |
| --- | --- | --- |
| [scalar](../backends/scalar/SKILL.md) | 默认编入 | 通常为最后候选，仍受类型和布局限制 |
| [RVV](../backends/rvv/SKILL.md) | `SPINE_KERNEL_ENABLE_RVV` 和 RVV 指令探测通过 | `fields.core_ext_info.fields.rvv` 非零。部分键还匹配 `fields.vector_info`，单位是字节，32 和 128 分别对应 256 和 1024 位 |
| [IME1](../backends/ime1/SKILL.md) | `SPINE_KERNEL_ENABLE_IME1` 和 IME1 探测通过 | `fields.core_ext_info.fields.ime` 的第 0 位 |
| [IME2](../backends/ime2/SKILL.md) | `SPINE_KERNEL_ENABLE_IME2` 和 VMADOT S8、S4 探测通过 | 同一字段第 1 位。部分键还要求特定向量字节数 |

按每个条目的顺序逐个尝试，首个非空目标生效。候选可能因构建、架构字段或注册条件缺失而被跳过。没有候选匹配时通常返回空函数。某些工厂还可能在检查不合法参数时提前退出。核对分派时应同时保留目标地址或等价证据和输入条件。

**已知例外**　编入 RVV 后，`spe_col2im_nwc` 的 `int32_t → int8_t`、rank 2、`EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` 组合即使传入 `march=0` 也命中 RVV。该值不能作为所有算子强制走 scalar 的通用办法。需要标量参考时使用已定义的 scalar 直调特化或仅含标量后端的构建。

### 内存与数值

- 原始指针、视图、参数和工作区由调用方持有，调用结束前保持有效。默认使用相互独立、按实际访问类型对齐的缓冲区。只有条目明确核实的原地或重叠形式才可依赖。仅在允许的参数上传空指针，偏移传零。
- 原始 memref 通常先对字节指针加 `offset`，再按 `stride` 以字节寻址。长度、形状、通道数、卷积几何和块数各按参数语义传入。不要把以元素计的几何步长与字节行距混用。`int64_t` 有符号不保证支持负步长。
- `contiguous` 表示被访问维连续，`strided` 表示按相应维度的实际步长寻址，`restricted` 表示只能按条目列明的维度、紧密排布或特定块步长调用。未明确验证的零长度、越界切片、负维度、非有限值不作可用承诺。
- 全局 `::_spe_fp16_` 对应 `mlir::speir::fp16_t`。本次 x86 构建用包装类，带 Zfh 的 RISC-V 构建用 `_Float16`，调用方需与库的目标配置一致。工厂按 `typeid` 匹配时，字节数相同不能替代类型相同。`int4x2_t`、`uint4x2_t` 每字节含两个逻辑值，分块和补偿要区分存储维与逻辑维。
- 操作枚举和后处理位掩码仅在对应的已登记组合上有效。`EPILOGUE_TYPE_NONE` 有自己的位值。它既不能随意换成 0，也不能单独证明 `epilogue` 可空。

### 工作区容量

按入口和实际后端分别计算**每个并发调用独占的临时区**、**需预填的只读参数**和**要保留的输出**。以下仅计算调用者分配的空间。专题里的推荐量可能大于特定分支的最小用量。实现尚未确认时，不能假定工作区为零。

[逐元素](pointwise.md#逐元素参数容量) · [访存](memory.md#访存与缓存容量) · [规约](reduce.md#规约输出容量) · [Softmax](normalization.md#softmax) · [归一化](normalization.md#归一化) · [池化与插值](pool_resize.md#池化与插值工作区) · [深度卷积](convolution.md#深度卷积工作区) · [直接卷积](convolution.md#直接卷积的物理容量) · [Pack](pack.md#打包容量) · [Im2Col](image_transform.md#图像展开容量) · [MMT4D](matrix.md#矩阵乘容量)

- `B=sizeof(T)` 表示一个存储元素的字节数。float、int32_t 各 4 字节，FP16 为 2 字节，int8_t、uint8_t 各 1 字节。默认尺寸为正，偏移非负，紧排公式从已定位的地址算起。
- 对按步长访问的普通二维矩阵，从分配基址起至少覆盖 `offset + (rows-1)*row_stride + (cols-1)*col_stride + B` 字节。若两维索引的是整块，把最后的 `B` 换成一整块字节数。只适用于实际遵循这些步长的路径。首地址加偏移及各步长须保持访问类型所需对齐。
- `q(x,b)=ceil(x/b)`，正整数可算为 `1+(x-1)/b`（整除）。逐次检查加法、乘法、向上取整和偏移，保证分配长度可用 `size_t` 表示，传入内核的长度和中间地址计算也在有效范围内。若实现先算 `x+b-1`，该中间值也要能表示。
- 并发调用各有独立的可写区域及参数结构。串行调用可在生命周期结束后复用满足类型和对齐要求的空间，取最大容量。多个并存区域分别对齐再相加，不能从还在使用的输出中借空间。

#### 单次调用的容量示例

下表只计算所列临时区或统计输出。输入、主输出、参数、填充值和对齐空间另算。

| 入口 | 条件 | 计算 | 字节数 |
| --- | --- | --- | ---: |
| `spe_softmax_nc` | 2 行 3 列，逐列 | `3×(2+1)×4` | 36 |
| `spe_softmax_cn` | 2 行 3 列，逐行 | `(3+8)×4` | 44 |
| `spe_avgpool_nc` | 13 通道，FP16 | `13×2` | 26 |
| `spe_dwconv_nc` | 13 通道，起点为 3 | `(3+13)×4` | 64 |
| `spe_dwconv2d_nc` | 输出宽 7、输入通道 13 | `7×13×4` | 364 |
| `spe_skip_simplified_layer_norm_nc` | N=2，两项统计都保留 | 每项 `2×4`，两块独立分配 | 16 |

#### 复核容量

1. 按[入口声明](../../inc/spe_kernel_func_types.h)和 [V2 约束](../../inc/spe_kernel_func_types_v2.h)确认单位。追到选定分支最后一次读取和写入，包括尾块、非零起点和逐线程偏移。先算每个缓冲区的字节数，再合计同时存活的区域。可选统计按实际保留的项数计算。
2. 用小形状对照[可运行示例](#完整示例)，再测临界值。例如浮点 Softmax CN 在 C 为 7、8、9 时分别核对尾行、整组及其组合。先给足推荐容量，前后放哨兵，和独立参考逐项比较。保护区保持原样仅说明未观察到改写，越界读需另查取址或用相应内存检查工具。
3. 记录版本、编译器、实际后端、类型、维度、步长、各区字节数以及结果。换分支或后端时重新核对。未给出最小值的路径保留推荐量和证据缺口。

### V2 视图和适配器

`ConstPackedPtr<T, Tile2D<R,C>>` 与 `PackedPtr<T, Tile2D<R,C>>` 分别表示只读和可写视图。`Tile2D_T` 改变块内次序，`ColMajor` 可改变外层块次序。`memref_view<View>(base, offset)` 在字节偏移后调用 `View::from_raw`，不复制数据、不分配内存、不检查容量。地址仍须满足视图所声明的对齐。

- Pack 系列的 `pack_storage_views` 需要行主序外层、稠密 1×1 输入、等宽且 pack factor 为 1 的可复制存储，以及可写且块内行主序或列主序的输出。转发使用规范化的字节存储视图，不能用于改变数值类型。Im2Col 的等价视图转发另要求输出块内行主序且外层非列主序。
- MMT4D 用 `spe_mmt4d_operands_t<L,R,O>` 规范化输入的只读性、块次序和输出类型。三者外层都须为 RowMajor。左块和输出块按行排列，量化右块也按行排列。压缩的左输入和输出沿 Axis::C，压缩的右输入在左侧未压缩时沿 Axis::R，在左侧也压缩时沿 Axis::C。两输入的逻辑 K 块必须一致。输出为稠密或匹配左右逻辑行数的块。浮点路径要求相同的 float 或半精度元素，RVV 的浮点 V2 直调要求右块列主序，IME2 要求右块行主序。模板约束通过后还须匹配实际特化。
- 公共命名空间的 `spe_pack_v2`、`spe_pack_slide_v2`、`spe_im2col_pack_2d_v2`、`spe_mmt4d_v2` 和 `spe_mmt4d_quantize_v2` 是 scalar 别名。对应 `get_spe_*_function_v2` 有模板和运行时重载。`spe_patch_embedding_pack_3d_v2` 单独使用 `get_spe_patch_embedding_pack_3d_v2_function`。

| 适配器 | 从原始指针入口到视图的转换 |
| --- | --- |
| `spe_pack_entry_v2` | 为输入、输出加字节偏移，传递两维步长，四维输出大小仅前两项传给内核，块内形状由视图确定 |
| `spe_pack_slide_entry_v2` | 在 Pack 基础上传入二维滑动量和填充值 |
| `spe_im2col_pack_2d_entry_v2` | 将输入和输出 shape 各取前两项，另传四侧填充、起点和数量 |
| `spe_mmt4d_entry_v2` | 三个视图各自施加偏移，传入字节步长、M/N/K 和后处理起点，目标内核由模板指定 |

### 后处理

将 [`spe_epilogue_params_t<fp_type>`](../../inc/spe_kernel_op_types.h) 清零，再填写具体特化会读的字段。需要临时区时，给每个线程分配独立且对齐的缓冲区，把地址填入 `tls_scratch_buffer`，把从该地址起可用的字节数填入 `tls_scratch_buffer_size`。数组可用 `sizeof(scratch)`，向量用 `scratch.size()*sizeof(scratch[0])`，避免取指针大小。参数结构的生命周期覆盖调用，指针指向实际数据。`Advance(m,n,c)` 会原地调整已设置的部分指针，不要再用内核起点重复偏移。

| 字段组 | 使用要点 |
| --- | --- |
| `MMT4D` | `rows_sum`、`cols_sum`、`cols_zp` 配合各自的步长。非零起点和尾块仍需覆盖被读取的索引 |
| `MMT4DX4` | 分组反量化乘数通常按 N 块、K32 组、块内输出通道存储。`rq_multiplier` 为输出刻度的倒数，不能当作原始 scale |
| `ReQuantAndDeQuant` | `scale`、其字节步长和 `zero_point` 的使用方式依具体算子而定。有的入口按通道读取，有的仅取首元素 |
| `AddBias`、`MinMaxClip` | 根据计算类型使用浮点或整数上下界。零初始化后仍须显式设置所需范围，避免把所有结果裁为零 |

各专题中的性能说明只描述实现结构与选路条件。本版未给出目标设备的实测吞吐或加速比。

### 状态判定

| 状态 | 对具体入口及组合的要求 |
| --- | --- |
| `stable` | 声明、具体实现与适用的注册或调度依据一致。使用时遵循条目限制，另查设备实测范围 |
| `experimental` | 有实现依据，未进入默认可选集合。提示不能直接承诺可用，说明启用条件 |
| `deprecated` | 兼容保留且当前仍可用，给出替代形式及迁移差异 |
| `unverified` | 证据不足或发现缺定义、占位实现等问题。提示不能直接承诺可用，写清缺口或实测失败 |

未收录时写明“当前 OKF 未记录该组合”。不能用相邻类型、同名函数或另一个后端的成功结果补足证据。缺少板端或性能实测时直接说明。只有带设备、编译器、形状、方法和参数的测量才可引用为性能数字。

## 已知限制

以下为保留接口的历史问题和复测入口。原量化 ReLU 的 [OKF-001](pointwise.md#okf-001) 仅适用于旧接口。

| 专题 | 已知问题与复测 |
| --- | --- |
| 访存 | [OKF-016 RVV Pad 直调缺少实例](memory.md#okf-016) |
| 规约 | [OKF-002 L2 NC 工厂只选 scalar](reduce.md#okf-002) · [OKF-003 int64 裁剪](reduce.md#okf-003) · [OKF-004 逐通道量化平均不写回](reduce.md#okf-004) |
| 打包 | [OKF-005 Slide 和 Unpack 排列限制](pack.md#okf-005) · [OKF-006 IME2 Unpack 跨块行误读](pack.md#okf-006) |
| 图像展开 | [OKF-007 Im2Col 的 rank 0 不写回](image_transform.md#okf-007) |
| 矩阵乘 | [OKF-008 HP int8 累加误差](matrix.md#okf-008) · [OKF-009 HP 半精度重打包](matrix.md#okf-009) · [OKF-010 原位加只测整块](matrix.md#okf-010) |
| 直接卷积 | [OKF-011 半精度输出跨块覆盖](convolution.md#okf-011) · [OKF-015 单比例工厂缺定义](convolution.md#okf-015) · [步幅 2 测试输入不足](convolution.md#fp16-conv2d) |
| 深度卷积 | [OKF-012 局部变量自初始化](convolution.md#okf-012) · [OKF-013 RVV 25 路裁剪](convolution.md#okf-013) · [OKF-014 RVV 49 路通道起点](convolution.md#okf-014) |

另有一处选路例外。[Col2Im](image_transform.md#spe_col2im_nwc) 的特定量化键即使传 `march=0` 也可能命中 RVV。

## 构建与验证

以下记录保留历史基线的接口数量和结果，不覆盖本次二维接口迁移。

2026-12-17 在主库 0.5.0 上对比了 !117 合入前后的两版源码，八套构建中七套成功。**13 个完整示例运行 221 次全部通过，数值专项有 110 次失败，项目回归有 363 次失败。** 三项分别统计，结论限于所测平台和样本。

[构建代号](#构建代号) · [按构建查看结果](#按构建查看结果) · [示例验证](#布局与调用示例) · [项目回归](#项目回归) · [复核方法](TEMPLATE.md#复核方法)

### 构建代号

使用 CMake 3.28.3、Ninja、Release、C++17 和静态库，依赖 `spine-runtime@9de19b5`、`spine-tensor-types@9984de2`。后缀为 `117` 的两套构建在 `4f59011` 上应用了 !117 的补丁，源码树与合入后的 `384b00c` 完全一致。其余六套使用 `4f59011`。

| 平台与工具链 | GCC 代号及版本 | Clang 代号及版本 |
| --- | --- | --- |
| x86_64 本机 | `xgcc` 13.3.0 | `xclang` 18.1.3 |
| SpacemiT 1.2.4 | `rvgcc` 15.2.0 | `rvclang` 21.1.8，汇编失败 |
| SpacemiT 1.2.6 | `rvgcc126` 15.2.1 | `rvclang126` 21.1.8 |
| SpacemiT 1.2.4 加 !117 | `rvgcc117` 15.2.0 | `rvclang117` 21.1.8 |

`rvclang` 在 `4f59011` 上有多项 IME 探测失败，汇编器无法识别 `vpack.vv`。!117 将 [RVV 重打包](../../src/rvv/inner-kernel/spe_repack_inner_kernel.h#L42)改为 `smt.vpack.vv`，同版 Clang 的 `rvclang117` 构建通过。

七套成功构建各有 78/79 个非模板工厂可链接，均缺单比例量化直卷积工厂定义。五套交叉库另缺 RVV 单字节常量 Pad 直调实例。两项[链接限制](#已知限制)单列，不计入登记键。

### 按构建查看结果

9 个专题共核对 79 个内核名、173 条直调声明、84 条工厂声明和 162 组后端与内核名。1,293 个登记键按[状态判定](#状态判定)分为 1,220 个 `stable`、4 个 `experimental`、69 个 `unverified`。

下表按**单套构建**统计，同一行内各构建结果相同。分派列为通过键数，后三列依次为 **通过 / 失败 / 未知** 的键数。x86_64 仅适用 745 个标量键，其余 548 个不计。编译失败的 `rvclang` 无运行结果。

| 构建代号 | 分派通过 | 实现 | 数值 | 边界 |
| --- | ---: | ---: | ---: | ---: |
| `xgcc`、`xclang` | 745 | 724 / 21 / 0 | 207 / 26 / 512 | 203 / 1 / 541 |
| `rvgcc`、`rvgcc126`、`rvgcc117` | 1293 | 1267 / 26 / 0 | 226 / 41 / 1026 | 219 / 3 / 1071 |
| `rvclang126`、`rvclang117` | 1293 | 1267 / 26 / 0 | 224 / 43 / 1026 | 218 / 4 / 1071 |
| `rvclang` | 0 | 0 / 0 / 1293 | 0 / 0 / 1293 | 0 / 0 / 1293 |

七套成功构建共核对 7,955 组构建与登记键。五套交叉库在 K3 X100（`vlenb=32`）和 A100（`vlenb=128`）各查一次，每套每核簇的 1,293 次查询得到 1,288 个不同地址。scalar、RVV、IME1、IME2 分别命中 748、371、55、119 次。4 个 RVV L2 NC 键回退 scalar，1 个 Col2Im 标量键命中 RVV。合成架构位只用于[核对分派](TEMPLATE.md#复核方法)。

### 怎样读每一格

每个键在同一构建的同一维度只计一次。只要存在有效反例就记失败，证据不足记未知。登记状态与各维度的实测结果分开判断。

- **声明、编译与链接**分别检查公开头中的声明、整套库的编译结果和具体符号能否链接。后端直调实例须单独检查。
- **实现与分派**分别检查库中是否存在实现、工厂返回的地址是否与预期一致。空实现和缺失分支记实现失败，有依据的回退可通过分派检查。
- **数值与边界**分别检查参考值和实际读写。应写未写记数值失败。仅取到地址时数值未知。输出保护区未变也可能发生跨块误读。
- **性能**仅对 `rvgcc` 的[键 978](matrix.md#验证范围)做过 K3 A100 单核计时，未设性能阈值。

[数值与边界专项](TEMPLATE.md#重测数值与边界)覆盖 174 个键，按构建、平台、用例计次。数值通过 6,230/6,340 次，输出保护区通过 6,340/6,340 次。标量对照 5,780 次全部通过。[K3 复测程序](TEMPLATE.md#k3-复测程序)的失败均来自 `rvclang126` 和 `rvclang117`。

- [RVV int8 ReLU](pointwise.md#okf-001) 在两类核簇共失败 104 次，含标量对照共通过 416/520 次。
- [IME2 Unpack](pack.md#okf-006) 在 A100 上单块 8×8 通过，16×16、32×32、65×65 跨块行读取错误，共失败 6 次。含标量对照共通过 34/40 次。

### 布局与调用示例

七套成功构建各通过 79 个文档程序，包括 4 个完整试点、73 个专题查找和 2 个公共示例。查找中有 1 个预期空返回。

[完整示例](#完整示例)另按运行次数统计。每个程序在两套本机库各运行一次，在五套交叉库上分别用 QEMU 10.1.2（CPU max）、K3 X100、K3 A100 运行，共 17 次。

- 首批 10 个示例通过 170/170 次，含上述 4 个试点、转置、L2 NC、RMSNorm、平均池化、Im2Col、步幅 2 的直接卷积。直接卷积逐一核对 3,927 个输出。
- 新增的 Softmax、浮点与量化 PReLU、LayerNorm 与 RMSNorm 三个布局示例通过 51/51 次，为六个键补齐七套构建的数值与边界证据。其中转置、L2 NC、RMSNorm、平均池化、Im2Col、直接卷积及三个新增示例均用 `march=0` 选中 scalar，结果不推及 RVV、IME2 或 EP 扩展。

### 项目回归

五套交叉库分别在 X100 上运行 IME1、RVV 套件，在 A100 上运行 IME2、RVV 套件。每套件分 8 片，按 XML 核对用例集合。共 **121,970 次，120,087 通过，1,520 跳过，363 失败**。下表按单套构建列出 **通过 / 跳过 / 失败**。

| 构建代号 | X100 IME1 | X100 RVV | A100 IME2 | A100 RVV |
| --- | --- | --- | --- | --- |
| `rvgcc`、`rvgcc117` | 1871 / 0 / 0 | 9951 / 64 / 0 | 2471 / 0 / 22 | 9775 / 240 / 0 |
| `rvgcc126` | 1871 / 0 / 0 | 9951 / 64 / 0 | 2469 / 0 / 24 | 9775 / 240 / 0 |
| `rvclang126` | 1871 / 0 / 0 | 9937 / 64 / 14 | 2372 / 0 / 121 | 9761 / 240 / 14 |
| `rvclang117` | 1871 / 0 / 0 | 9937 / 64 / 14 | 2375 / 0 / 118 | 9761 / 240 / 14 |

原始失败包括 [RVV int8 ReLU](pointwise.md#okf-001) 56 次、[IME2 Unpack](pack.md#okf-006) 10 次、[IME2 HP 重打包](matrix.md#okf-008) 100 次、[IME2 FP16 直接卷积](convolution.md#fp16-conv2d) 13 次、[IME2 普通 int8 残差重量化](matrix.md#普通-int8-残差重量化) 184 次。独立诊断复测保留原始失败计数。
