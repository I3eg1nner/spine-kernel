# 分块累加与打包

[接口索引](INDEX.md) · [公共声明](../../inc/spe_kernel_decl.h) · [数值测试](../../tests/unit-tests/common/test_kchunk.cc) · [基准](../../benchmarks/kernels/bench_kchunk.cc)

包含 `<spe_kernel_cxx.h>`，在 `mlir::speir::spekernel` 中直调对应后端的显式实例。以下接口与现有 MMT4D、DirectConv 和整块 Im2Col 打包接口并存。调用方选择后端、分片和工作区，内核只处理传入的范围。

## 分片约定

两个累加入口的 `k` 都是**本次分片的有效长度**。MMT4D 传归约元素数，直接卷积传每组输入通道数。后者的 KH、KW 由模板给出。内核根据左操作数的 `logical_tile_c` 得到 KB，执行 `ceil(k / KB)` 个完整块。以 KB=8、总 K=25 为例，先传 16，再传 9，后一次仍需准备两个块。调用方将指针定位到分片起点。原始 K 长度与块数的类型均为 int64_t，迁移旧调用时要将块数实参换成有效长度。

- 输入、权重和累加区按完整 tile 分配。浮点 K 尾部补零。量化数据按编码填充，行列补偿必须与各分片实际参与点积的填充值和长度一致。INT32 点积、分片和及校正值须在可表示范围内。
- 顺序累加时首片传 `init_zero=true`，后续片传 `false` 并复用同一累加区。`k<=0` 直接返回，不能用于清零。
- 并行分片分别写入独立的累加区。调用方等待所有分片完成，按分片顺序合并并执行一次后处理。不要并发更新同一累加 tile。不同的分片方式可能改变浮点加法顺序。
- 以下累加、合并和 K 切片打包的步长均按字节计。DirectConv 输入打包和 Tile 拷贝的输入步长按元素计。

### spe_mmt4d_kchunk_acc

输入为 `ConstPackedPtr`，左侧布局为 `[MC,KC,MB,KB]`，右侧为 `[NC,KC,NB,KB]` 或内块转置的 `[NC,KC,KB,NB]`。输出为可写的 `PackedPtr`，外层顺序是 `[MC,NC]`。三个步长数组依次描述各自的两个外轴。最后四个参数为 `m,n,k,init_zero`。IME 路径要求每个面板内的 K 块连续。

| 后端 | 输入及 MB×NB×KB | 右侧内块 | 累加内块 |
|---|---|---|---|
| Scalar、RVV | FP32 4×16×8、8×16×8、8×32×8，FP16 4×16×8、8×16×8 | Tile2D_T | FP32 Tile2D |
| Scalar | FP32、FP16 16×32×8 | Tile2D | FP32 Tile2D |
| Scalar | INT8 8×8×8、8×16×8、16×8×8、16×32×16 | Tile2D | INT32 Tile2D |
| IME1，VLEN256 | INT8 8×16×8 | Tile2D | INT32 `TileLayout<R<2>,C<4>,R<4>,C<4>>` |
| IME2，VLEN1024 | FP16 16×32×8、INT8 16×32×16 | Tile2D | FP32 或 INT32 `TileLayout<R<2>,C<4>,R<8>,C<8>>` |

### spe_direct_conv2d_kchunk_acc

输入、权重和累加区的外层步长分别对应 `[H,MC,KC]`、`[NC,KC,KH,KW]`、`[OH,MC,NC]`。输入按宽度分 M 块。权重内块为 `[NB,KB]`。末尾传 `h,w,n,k,init_zero`。IME 要求输入 K 块连续，权重的 K 块及窗口紧排。输入应覆盖整个卷积窗口，包括跨 M 块的右侧采样。

| 输入 | MB×NB×KB | 后端 | 单位步幅窗口 |
|---|---|---|---|
| INT8 | 8×16×8 | Scalar、IME1 | 3×3、1×3、1×5、1×7、1×11 |
| INT8 | 16×32×16 | Scalar、IME2 | 同上 |
| FP16 | 16×32×8 | Scalar、IME2 | 3×3 |

对应后端的累加布局和 VLEN 要求与 MMT4D 相同。每个输出高度位置分别调用一次合并入口。

### spe_dense_epilogue_finalize

使用与生产者布局相同的只读累加视图。传 `acc_tile_stride={MC 间距,NC 间距}`。顺序累加传 `split_stride=0, split_count=1`，并行分片传相邻分片起点的字节间距和分片数。`out_rhs` 和 `out` 使用 `Tile2D<1,1>`，步长为相邻 M 块、相邻行的字节间距，列连续。指针已定位到本次输出区域。`m_start,n_start` 按逻辑位置选择对应的整块行列补偿、偏置和比例。

- 浮点支持无后处理、加偏置、加偏置并裁剪。FP16 16×32 另有半精度偏置路径。带裁剪的实例可在裁剪后加同型残差，空视图表示无残差。
- INT32 累加支持输出 INT32、再量化为 INT8 或反量化为 FP16、FP32。Scalar 和 IME1 另有 HP 量化实例。HP 路径的补偿折入半精度偏置。量化参数通过 `spe_epilogue_params_t<float>` 传入，按选定实例准备整块元数据。
- 生产和合并必须匹配同一布局。IME 的折叠布局与 Scalar 的行主序布局不能混用。参见 [IME1](../../tests/unit-tests/ime1/test_kchunk.cc) 和 [IME2](../../tests/unit-tests/ime2/test_kchunk.cc) 串联用例。

### spe_im2col_pack_kslice_2d

### spe_im2col_pack_kslice_3d

Scalar、RVV 支持等宽搬运。1 字节的 MB×KB 可取 8×8、16×8、16×16，2 或 4 字节可取 4×8、8×8、16×8。每次处理一个批次和组。输入已定位到组内首通道，通道连续，空间尺寸和步长按 H/W 或 D/H/W 排列。调用方传入全局空间范围内的 `m_start,m_count` 和按窗口顺序展开的 `k_begin,k_count`，后者以通道为最内轴，可从采样点中间开始。输出为局部 `[ceil(m_count/MB),ceil(k_count/KB),MB,KB]`，支持外层间距。窗口越界和 M/K 尾块使用指定标量填充，空指针表示零。

### spe_direct_conv2d_pack

把一组输入特征打包为紧排的 `[行数,MC,KC,MB,KB]`。传入输入 H/W、物理行列距、填充后平面上的起始行列、输出范围 `{行数,MC,KC}`、顶部与左侧填充、有效输入通道数及可选标量填充值。KC 须容纳所有有效通道。内部复用已有的 pack、slide 和 fill 实现。

Scalar 提供 INT8 8×8、16×16 和 FP16 16×8。RVV 提供 INT8 两种组合，IME2 提供 INT8 16×16 和 FP16 16×8。RVV 在 VLEN256、IME2 在 VLEN1024 使用对应的定宽打包实现，其他向量长度回退同布局 Scalar。

### spe_tile_cpy_nc

二维 NHWC 输入按 `tile_start,tile_size` 取窗口，输出为紧排的 `[tile_h,tile_w,out_channel]`。输入指针已偏移到目标通道起点。传完整的 `in_channel`，并保证从起点可连续读取 `out_channel` 项。空间越界写入标量填充值或零。Scalar 支持 FP16、FP32、INT8，RVV 支持 FP16、FP32。
