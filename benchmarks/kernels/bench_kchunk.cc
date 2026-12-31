// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_cxx.h"
#include <benchmark/benchmark.h>
#include <vector>

namespace mlir::speir::spekernel {
namespace {
using Left    = ConstPackedPtr<float, Tile2D<8, 8>>;
using Right   = ConstPackedPtr<float, Tile2D_T<16, 8>>;
using Partial = PackedPtr<float, Tile2D<8, 16>>;
using Output  = PackedPtr<float, Tile2D<1, 1>>;
using Image   = ConstPackedPtr<int8_t, Tile2D<1, 1>>;
using Packed  = PackedPtr<int8_t, Tile2D<8, 8>>;
using Feature = ConstPackedPtr<int8_t, Tile2D<8, 8>>;
using Weights = ConstPackedPtr<int8_t, Tile2D<16, 8>>;
using IntAcc  = PackedPtr<int32_t, Tile2D<8, 16>>;

template <auto fn> void Matrix(benchmark::State & state) {
    const int64_t      k = state.range(0), padded = (k + 7) / 8 * 8;
    std::vector<float> a(8 * padded, 1), b(16 * padded, 1), c(128);
    for (auto _ : state) {
        fn(Left(a.data()), { 8 * padded * 4, 256 }, Right(b.data()), { 16 * padded * 4, 512 }, Partial(c.data()),
           { 512, 512 }, 8, 16, k, true);
        benchmark::ClobberMemory();
    }
}

template <auto fn> void Direct(benchmark::State & state) {
    const int64_t        k = state.range(0), blocks = (k + 7) / 8;
    std::vector<int8_t>  a(3 * 2 * blocks * 64, 1), b(blocks * 9 * 128, 1);
    std::vector<int32_t> c(128);
    for (auto _ : state) {
        fn(Feature(a.data()), { 2 * blocks * 64, blocks * 64, 64 }, Weights(b.data()),
           { blocks * 9 * 128, 9 * 128, 3 * 128, 128 }, IntAcc(c.data()), { 512, 512, 512 }, 1, 8, 16, k, true);
        benchmark::ClobberMemory();
    }
}

template <auto fn> void Finalize(benchmark::State & state) {
    const int64_t      splits = state.range(0);
    std::vector<float> a(splits * 128, 1), out(128);
    for (auto _ : state) {
        fn(ConstPackedPtr<float, Tile2D<8, 16>>(a.data()), { 512, 512 }, 512, splits, {}, { 0, 0 }, Output(out.data()),
           { 512, 64 }, 8, 16, 0, 0, nullptr);
        benchmark::ClobberMemory();
    }
}

template <auto fn, int rank> void Slice(benchmark::State & state) {
    const int64_t       k = state.range(0), bytes = (k + 7) / 8 * 64;
    std::vector<int8_t> in(4 * 8 * 8 * 16, 1), packed(bytes);
    for (auto _ : state) {
        if constexpr (rank == 2) {
            fn(Image(in.data()), { 128, 16 }, Packed(packed.data()), { bytes, 64 }, { 8, 8 }, { 6, 6 }, 4, 8, 3, 3, 1,
               1, 1, 1, 0, 0, 16, 3, k, nullptr);
        } else {
            fn(Image(in.data()), { 1024, 128, 16 }, Packed(packed.data()), { bytes, 64 }, { 4, 8, 8 }, { 2, 6, 6 }, 4,
               8, { 3, 3, 3 }, { 1, 1, 1 }, { 1, 1, 1 }, { 0, 0, 0 }, 16, 3, k, nullptr);
        }
        benchmark::ClobberMemory();
    }
}

template <auto fn> void Pack(benchmark::State & state) {
    const int64_t       k = state.range(0);
    std::vector<int8_t> x(8 * 8 * k, 1), out(8 * 8 * ((k + 7) / 8) * 8);
    for (auto _ : state) {
        fn(x.data(), Packed(out.data()), { 8, 8 }, { 8 * k, k }, { 0, 0 }, { 8, 1, (k + 7) / 8 }, 0, 0, k, nullptr);
        benchmark::ClobberMemory();
    }
}

template <auto fn> void Copy(benchmark::State & state) {
    const int64_t      c = state.range(0);
    std::vector<float> x(8 * 8 * c, 1), out(10 * 10 * c);
    for (auto _ : state) {
        fn(x.data(), out.data(), nullptr, c, c, { 8, 8 }, { 8 * c, c }, { -1, -1 }, { 10, 10 });
        benchmark::ClobberMemory();
    }
}

#define KCHUNK_BENCH(ns)                                                                                             \
    BENCHMARK_TEMPLATE(Matrix, ns::spe_mmt4d_kchunk_acc<Left, Right, Partial>)                                       \
        ->Name(#ns "/spe_mmt4d_kchunk_acc")                                                                          \
        ->ArgName("k")                                                                                               \
        ->Arg(64)                                                                                                    \
        ->Arg(65);                                                                                                   \
    BENCHMARK_TEMPLATE(                                                                                              \
        Finalize, ns::spe_dense_epilogue_finalize<ConstPackedPtr<float, Tile2D<8, 16>>, Output, EPILOGUE_TYPE_NONE>) \
        ->Name(#ns "/spe_dense_epilogue_finalize")                                                                   \
        ->ArgName("splits")                                                                                          \
        ->Arg(1)                                                                                                     \
        ->Arg(4);                                                                                                    \
    BENCHMARK_TEMPLATE(Slice, ns::spe_im2col_pack_kslice_2d<Image, Packed>, 2)                                       \
        ->Name(#ns "/spe_im2col_pack_kslice_2d")                                                                     \
        ->ArgName("k")                                                                                               \
        ->Arg(64)                                                                                                    \
        ->Arg(65);                                                                                                   \
    BENCHMARK_TEMPLATE(Slice, ns::spe_im2col_pack_kslice_3d<Image, Packed>, 3)                                       \
        ->Name(#ns "/spe_im2col_pack_kslice_3d")                                                                     \
        ->ArgName("k")                                                                                               \
        ->Arg(64)                                                                                                    \
        ->Arg(65);                                                                                                   \
    BENCHMARK_TEMPLATE(Pack, ns::spe_direct_conv2d_pack<Packed>)                                                     \
        ->Name(#ns "/spe_direct_conv2d_pack")                                                                        \
        ->ArgName("channels")                                                                                        \
        ->Arg(64)                                                                                                    \
        ->Arg(65);                                                                                                   \
    BENCHMARK_TEMPLATE(Copy, ns::spe_tile_cpy_nc<float, 2>)                                                          \
        ->Name(#ns "/spe_tile_cpy_nc")                                                                               \
        ->ArgName("channels")                                                                                        \
        ->Arg(64)                                                                                                    \
        ->Arg(65)
#ifdef BENCH_REGISTER_SCALAR
KCHUNK_BENCH(scalar);
BENCHMARK_TEMPLATE(Direct, scalar::spe_direct_conv2d_kchunk_acc<Feature, Weights, IntAcc, 3, 3, 1, 1>)
    ->Name("scalar/spe_direct_conv2d_kchunk_acc")
    ->ArgName("k")
    ->Arg(64)
    ->Arg(65);
#endif
#ifdef BENCH_REGISTER_RVV
KCHUNK_BENCH(rvv);
#endif
#undef KCHUNK_BENCH
}  // namespace
}  // namespace mlir::speir::spekernel
