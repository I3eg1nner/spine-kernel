// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_cxx.h"
#include <benchmark/benchmark.h>
#include <vector>

namespace {
using namespace mlir::speir::spekernel;
constexpr auto half_pixel = spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL;
constexpr auto floor_mode = spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR;
constexpr auto bias_clip  = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP;
constexpr auto none       = EPILOGUE_TYPE_NONE;

// One block, including a channel tail. Source records have 16 elements.
// A 10x10 input gives an 8x8 interior for the 3x3 stride-one windows.
struct Buffers {
    std::vector<float>   x = std::vector<float>(1600, .5f), y = std::vector<float>(64 * 9 * 16);
    std::vector<float>   weight = std::vector<float>(9 * 32, .25f), scale = std::vector<float>(16, .25f);
    std::vector<int8_t>  q = std::vector<int8_t>(1600, 3), r = std::vector<int8_t>(64 * 16);
    std::vector<int32_t> acc = std::vector<int32_t>(64 * 16, 4);
    const float *        rows[10];
    const int8_t *       qrows[10];

    Buffers() {
        for (int i = 0; i < 10; ++i) {
            rows[i]  = x.data() + i * 160;
            qrows[i] = q.data() + i * 160;
        }
    }
};

template <class Invoke> void Register(const char * name, Invoke invoke) {
    benchmark::RegisterBenchmark(name,
                                 [invoke](benchmark::State & state) {
                                     Buffers data;
                                     for (auto _ : state) {
                                         invoke(data, state.range(0));
                                         benchmark::ClobberMemory();
                                     }
                                 })
        ->ArgName("channels")
        ->Arg(13)
        ->Arg(16);
}

#define CASE(ns, name, ...) Register(#ns "/" #name, [](Buffers & b, int64_t c) { ns::name __VA_ARGS__; })
#define SPATIAL(ns)                                                                                                    \
    CASE(ns, spe_conv2d_dw_nc,                                                                                         \
         <float, 16, 3, 3, 1, 1, 1, 1, bias_clip>(b.rows, b.weight.data(), b.y.data(), 10, 0, 10, 16, c, 8, 8, 128,    \
                                                  16, nullptr, nullptr));                                              \
    CASE(ns, spe_conv2d_dw_nc_common,                                                                                  \
         <float, 16, bias_clip>(b.rows, b.weight.data(), b.y.data(), 10, 0, 10, 16, c, 8, 8, 128, 16, 3, 3, 1, 1, 1,   \
                                1, nullptr, nullptr));                                                                 \
    CASE(ns, spe_conv2d_gdw_nc,                                                                                        \
         <float, 16, 2, bias_clip>(b.rows, b.weight.data(), b.y.data(), 10, 0, 10, 16, c, 8, 8, 256, 32, 3, 3, 1, 1,   \
                                   1, 1, nullptr, nullptr));                                                           \
    CASE(ns, spe_pool2d_avg_nc,                                                                                        \
         <float, 32, 3, 3, 1, 1, 1, 1, none>(b.rows, b.y.data(), 10, 0, 10, 16, c, 8, 8, 128, 16, 0));                 \
    CASE(ns, spe_pool2d_max_nc,                                                                                        \
         <float, 32, 3, 3, 1, 1, 1, 1, none>(b.rows, b.y.data(), 10, 0, 10, 16, c, 8, 8, 128, 16));                    \
    CASE(ns, spe_pool2d_avg_quantize_nc,                                                                               \
         <int8_t, 32, 3, 3, 1, 1, 1, 1, none>(b.qrows, b.r.data(), 10, 0, 10, 16, c, 8, 8, 128, 16, 0, .5f, 0, .25f,   \
                                              1));                                                                     \
    CASE(ns, spe_poolnd_avg_nc, <float>(b.rows, b.y.data(), 9, c, 9));                                                 \
    CASE(ns, spe_poolnd_max_nc, <float>(b.rows, b.y.data(), 9, c));                                                    \
    CASE(ns, spe_poolnd_avg_quantize_nc, <int8_t>(b.qrows, b.r.data(), 9, c, 9, .5f, 0, .25f, 1));                     \
    CASE(ns, spe_resize1d_linear_nc,                                                                                   \
         <float, 32, half_pixel>(b.x.data(), b.y.data(), c, { 8 }, { 16 }, { 8 }, { 0 }, { 0 }, { 16 }, { 16 },        \
                                 { 16 }));                                                                             \
    CASE(ns, spe_resize1d_nearest_nc,                                                                                  \
         <float, 32, half_pixel, floor_mode>(b.x.data(), b.y.data(), c, { 8 }, { 16 }, { 8 }, { 0 }, { 0 }, { 16 },    \
                                             { 16 }, { 16 }));                                                         \
    CASE(ns, spe_resize2d_linear_nc,                                                                                   \
         <float, 32, half_pixel>(b.x.data(), b.y.data(), c, { 4, 4 }, { 8, 8 }, { 4, 4 }, { 0, 0 }, { 0, 0 },          \
                                 { 8, 8 }, { 64, 16 }, { 128, 16 }));                                                  \
    CASE(ns, spe_resize2d_nearest_nc,                                                                                  \
         <float, 32, half_pixel, floor_mode>(b.x.data(), b.y.data(), c, { 4, 4 }, { 8, 8 }, { 4, 4 }, { 0, 0 },        \
                                             { 0, 0 }, { 8, 8 }, { 64, 16 }, { 128, 16 }));                            \
    CASE(ns, spe_resize3d_linear_nc,                                                                                   \
         <float, 32, half_pixel>(b.x.data(), b.y.data(), c, { 2, 2, 2 }, { 4, 4, 4 }, { 2, 2, 2 }, { 0, 0, 0 },        \
                                 { 0, 0, 0 }, { 4, 4, 4 }, { 64, 32, 16 }, { 256, 64, 16 }));                          \
    CASE(ns, spe_resize3d_nearest_nc,                                                                                  \
         <float, 32, half_pixel, floor_mode>(b.x.data(), b.y.data(), c, { 2, 2, 2 }, { 4, 4, 4 }, { 2, 2, 2 },         \
                                             { 0, 0, 0 }, { 0, 0, 0 }, { 4, 4, 4 }, { 64, 32, 16 }, { 256, 64, 16 })); \
    CASE(ns, spe_im2col_2d_nc,                                                                                         \
         <float, 3, 3, 1, 1>(b.x.data(), b.y.data(), { 10, 10 }, { 160, 16 }, { 0, 0 }, { 8, 8 }, 0, 0, c, 16,         \
                             nullptr));                                                                                \
    CASE(ns, spe_im2col_2d_nc_common,                                                                                  \
         <float>(b.x.data(), b.y.data(), { 10, 10 }, { 160, 16 }, { 0, 0 }, { 8, 8 }, 3, 3, 1, 1, 1, 1, 0, 0, c, 16,   \
                 nullptr));                                                                                            \
    CASE(ns, spe_col2im_2d_nc,                                                                                         \
         <float, float, 2, 2, 2, 2>(b.x.data(), b.y.data(), { 4, 4 }, { 0, 0 }, { 4, 4 }, { 256, 64, 16 }, 0, 4,       \
                                    { 0, 0 }, { 8, 8 }, { 128, 16 }, c, 0, 0));                                        \
    CASE(ns, spe_col2im_2d_nc_common,                                                                                  \
         <float, float>(b.x.data(), b.y.data(), { 4, 4 }, { 0, 0 }, { 4, 4 }, { 256, 64, 16 }, 0, 4, { 0, 0 },         \
                        { 8, 8 }, { 128, 16 }, c, 2, 2, 2, 2, 1, 1, 0, 0));                                            \
    CASE(ns, spe_conv2d_transpose_finalize,                                                                            \
         <float>(b.x.data(), nullptr, b.y.data(), { 8, 8 }, { 128, 16 }, { 128, 16 }, c, -1.f, 1.f));                  \
    CASE(ns, spe_conv2d_transpose_finalize_quantize,                                                                   \
         (b.acc.data(), nullptr, b.scale.data(), b.r.data(), { 8, 8 }, { 128, 16 }, { 128, 16 }, c, 0));               \
    CASE(ns, spe_rotary_non_interleaved,                                                                               \
         <float>(b.x.data(), b.weight.data(), b.scale.data(), b.y.data(), 64, 64, 64, 0, 0, c / 2, (c % 2) * 4))

[[maybe_unused]] const bool registered = [] {
#ifdef BENCH_REGISTER_SCALAR
    SPATIAL(scalar);
    CASE(scalar, spe_conv2d_dw_pack_weight, <float>(b.x.data(), b.weight.data(), c, 3, 3, 16));
    CASE(scalar, spe_conv2d_gdw_pack_weight, <float>(b.x.data(), b.weight.data(), c, 3, 3, 16, 2));
#endif
#ifdef BENCH_REGISTER_RVV
    SPATIAL(rvv);
#endif
    return true;
}();
#undef SPATIAL
#undef CASE
}  // namespace
