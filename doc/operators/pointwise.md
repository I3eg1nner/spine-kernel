# 逐元素与量化

[接口索引](INDEX.md) · [公共声明](../../inc/spe_kernel_decl.h) · [单元测试](../../tests/unit-tests/common)

下列二维计算接口在 `<spe_kernel_cxx.h>` 中声明。使用 `mlir::speir::spekernel` 下的 `scalar::` 或 `rvv::` 显式实例，调用方负责确认构建包含该后端，目标支持所需指令。模板声明不保证所有类型和操作组合均有实例。

## 逐元素参数容量

每个视图传入基址、字节偏移和字节行距，列连续。正行距时，非空视图至少需要 `offset + (rows-1)*stride + cols*sizeof(T)` 字节。零行或零列不访问数据。负维度或不兼容的广播维度抛出 `std::invalid_argument`。避免部分重叠，广播复用的输入不得与输出重叠。

### spe_unary_2d

`<In,Out,op>(in,io,is,out,oo,os,rows,cols,config)`。按 `spe_unary_op` 传入 `spe_unary_config`，例如 LeakyRelu 使用 `parameters.LeakyRelu.alpha`。无参数的 Relu 可传空指针。

### spe_binary_2d

`<L,R,Out,op>(lhs,lo,ls,rhs,ro,rs,out,oo,os,lrows,lcols,rrows,rcols)`。两轴独立广播，同一轴长度相等或至少一侧为 1。SUB、DIV、PReLU 保持左右顺序。MUL_ADD 累加到已有输出，调用前须初始化。GeGLU、SwiGLU 要求两个输入形状完全一致。混合类型的 RVV 特化只提供两个 FP32 输入相乘写入 FP16 的组合，其他混合类型按已提供的 scalar 实例调用。

```cpp
#include <spe_kernel_cxx.h>
int main() {
    using namespace mlir::speir::spekernel;
    float x[] = {1,2,3,4}, scale = 2;
    _spe_fp16_ y[4];
    scalar::spe_binary_2d<float,float,_spe_fp16_,spe_binary_op::MUL>(
        x,0,16,&scale,0,4,y,0,8,1,4,1,1);
    for(int i=0;i<4;++i) if(float(y[i]) != 2*x[i]) return 1;
}
```

### spe_unary_2d_quantize

在一元参数后追加输入、输出两组 `(float scale, int32_t zero_point)`。支持的操作按 INT8、UINT8 实例区分。量化 Clip 从配置读取浮点上下界。

### spe_binary_2d_quantize

在二元形状后追加左输入、右输入、输出三组比例与零点。INT8 支持 ADD、MUL 和 PReLU，UINT8 支持 ADD 和 MUL。两侧各用自己的编码。

### spe_cast_2d

`<In,Out>(in,io,is,out,oo,os,rows,cols)`。按输入和输出类型分别计算行距。改变元素宽度时使用独立缓冲区。

### spe_clip_2d

`<T>(in,io,is,out,oo,os,rows,cols,minimum,maximum)`。上下界与元素同型，先取下界再取上界。允许完全原位操作。

### spe_quantize_2d

`<In,Out>(in,io,is,out,oo,os,rows,cols,scale,zero_point)`。默认在 FP32 乘比例的倒数。对 FP16 或 FP32 输入和 INT8 或 UINT8 输出，可用第三个模板参数 `float` 或 `_spe_fp16_` 明确除法精度。先舍入归一化值，再加零点并饱和。默认舍入环境取最近偶数。

### spe_dequantize_2d

参数顺序同量化。计算 `(x-zero_point)*scale`。scalar 和 RVV 的 INT8、UINT8 输入均可输出 FP16 或 FP32，INT16 和 INT32 可输出 FP32。INT32 输入先用 64 位整数减零点，保留大零点附近的差值，再转 FP32 乘比例。按轴量化或反量化时，将相同编码的连续元素组成一段，每段用自己的偏移、比例和零点调用一次。逐行编码可传 `rows=1`，见 `PerAxisQdqUsesOneEncodingPerPitchedRow` 测试。

### spe_requantize_2d

在 Cast 的视图和形状之后依次传入输入比例、输入零点、输出比例、输出零点。支持 INT8 到 INT8 和 UINT8 到 UINT8。两个比例均须为有限正数，零点在对应的 8 位编码范围内。比例之比大于等于 256 时，非零差值必然饱和。计算时将比值上限设为 256，确保输入零点映射到输出零点。

## 逐列斜率与量化

PReLU 的右操作数是斜率。将 `[1,C]` 广播到 `[N,C]`，浮点用二元接口，量化用带独立斜率编码的二元量化接口。

### PReLU 调用示例

```cpp
#include <spe_kernel_cxx.h>
int main() {
    using namespace mlir::speir::spekernel;
    int8_t x[] = {-8,-8,0,4,4,0}, slope[] = {1,2}, y[6]{};
    scalar::spe_binary_2d_quantize<int8_t,int8_t,int8_t,spe_binary_op::PReLU>(
        x,0,3,slope,0,2,y,0,3,2,2,1,2,1.f,0,.25f,0,1.f,0);
    return y[0]!=-2 || y[1]!=-4 || y[2]!=0 || y[3]!=4 || y[4]!=4 || y[5]!=0;
}
```

### OKF-001

历史记录中的 INT8 ReLU 全部输出 127 对应已删除的一维接口。二维入口的回归测试为 `QuantizedReluClampsAtTheOutputZeroPoint`，检查非零零点、饱和和行尾留白。
