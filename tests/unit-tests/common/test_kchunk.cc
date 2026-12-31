// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "../../include/kchunk_test.h"

namespace mlir::speir::spekernel::test {

TEST(KChunkScalar, F32) {
    using C     = KChunk<float, 8, 16, 8, Tile2D<8, 16>, Tile2D_T<16, 8>>;
    auto finish = scalar::spe_dense_epilogue_finalize<C::ReadAcc, C::Out, EPILOGUE_TYPE_NONE>;
    C::Matrix(scalar::spe_mmt4d_kchunk_acc<C::A, C::B, C::Acc>, finish);
}

TEST(KChunkScalar, F32Wide) {
    using C     = KChunk<float, 8, 32, 8, Tile2D<8, 32>, Tile2D_T<32, 8>>;
    auto finish = scalar::spe_dense_epilogue_finalize<C::ReadAcc, C::Out, EPILOGUE_TYPE_NONE>;
    C::Matrix(scalar::spe_mmt4d_kchunk_acc<C::A, C::B, C::Acc>, finish);
}

TEST(KChunkScalar, F16) {
    using C     = KChunk<_spe_fp16_, 8, 16, 8, Tile2D<8, 16>, Tile2D_T<16, 8>>;
    auto finish = scalar::spe_dense_epilogue_finalize<C::ReadAcc, C::Out, EPILOGUE_TYPE_NONE>;
    C::Matrix(scalar::spe_mmt4d_kchunk_acc<C::A, C::B, C::Acc>, finish);
}

TEST(KChunkScalar, I8) {
    using C     = KChunk<int8_t, 8, 16, 8>;
    auto finish = scalar::spe_dense_epilogue_finalize<C::ReadAcc, C::Out, EPILOGUE_TYPE_NONE>;
    C::Matrix(scalar::spe_mmt4d_kchunk_acc<C::A, C::B, C::Acc>, finish);
    C::Direct<3, 3>(scalar::spe_direct_conv2d_kchunk_acc<C::A, C::B, C::Acc, 3, 3, 1, 1>, finish);
    C::Direct<1, 3>(scalar::spe_direct_conv2d_kchunk_acc<C::A, C::B, C::Acc, 1, 3, 1, 1>, finish);
    C::Direct<1, 5>(scalar::spe_direct_conv2d_kchunk_acc<C::A, C::B, C::Acc, 1, 5, 1, 1>, finish);
    C::Direct<1, 7>(scalar::spe_direct_conv2d_kchunk_acc<C::A, C::B, C::Acc, 1, 7, 1, 1>, finish);
    C::Direct<1, 11>(scalar::spe_direct_conv2d_kchunk_acc<C::A, C::B, C::Acc, 1, 11, 1, 1>, finish);
}

TEST(KChunkScalar, I8Wide) {
    using C     = KChunk<int8_t, 16, 32, 16>;
    auto finish = scalar::spe_dense_epilogue_finalize<C::ReadAcc, C::Out, EPILOGUE_TYPE_NONE>;
    C::Matrix(scalar::spe_mmt4d_kchunk_acc<C::A, C::B, C::Acc>, finish);
    C::Direct<3, 3>(scalar::spe_direct_conv2d_kchunk_acc<C::A, C::B, C::Acc, 3, 3, 1, 1>, finish);
    C::Direct<1, 3>(scalar::spe_direct_conv2d_kchunk_acc<C::A, C::B, C::Acc, 1, 3, 1, 1>, finish);
    C::Direct<1, 5>(scalar::spe_direct_conv2d_kchunk_acc<C::A, C::B, C::Acc, 1, 5, 1, 1>, finish);
    C::Direct<1, 7>(scalar::spe_direct_conv2d_kchunk_acc<C::A, C::B, C::Acc, 1, 7, 1, 1>, finish);
    C::Direct<1, 11>(scalar::spe_direct_conv2d_kchunk_acc<C::A, C::B, C::Acc, 1, 11, 1, 1>, finish);
}

TEST(KChunkScalar, F16Direct) {
    using C     = KChunk<_spe_fp16_, 16, 32, 8>;
    auto finish = scalar::spe_dense_epilogue_finalize<C::ReadAcc, C::Out, EPILOGUE_TYPE_NONE>;
    C::Matrix(scalar::spe_mmt4d_kchunk_acc<C::A, C::B, C::Acc>, finish);
    C::Direct<3, 3>(scalar::spe_direct_conv2d_kchunk_acc<C::A, C::B, C::Acc, 3, 3, 1, 1>, finish);
}
}  // namespace mlir::speir::spekernel::test

namespace mlir::speir::spekernel::test {
namespace {
template <class T, int MB, int KB, class Pack2D, class Pack3D> void CheckSlices(Pack2D pack2, Pack3D pack3) {
    // Select from the middle of a tap and cross both a tap and a panel boundary.
    constexpr int     ic = 5, row = 4 * 7 + 3, plane = 3 * row + 2, start = 3, count = MB + 1;
    constexpr int     len = KB + 3, first = 4, block = MB * KB + 2, panel = 2 * block + 3;
    constexpr int64_t bytes = sizeof(T);
    using Src               = ConstPackedPtr<T, Tile2D<1, 1>>;
    using Dst               = PackedPtr<T, Tile2D<MB, KB>>;
    std::vector<T> x(3 * plane);
    for (int i = 0; i < int(x.size()); ++i) {
        x[i] = T(i % 97);
    }
    T pad = T(-5);
    for (bool volume : { false, true }) {
        std::vector<T> out(2 * panel, T(-7)), expected = out;
        if (volume) {
            pack3(Src(x.data()), { plane * bytes, row * bytes, 7 * bytes }, Dst(out.data()),
                  { panel * bytes, block * bytes }, { 3, 3, 4 }, { 3, 3, 4 }, start, count, { 2, 2, 2 }, { 1, 1, 1 },
                  { 1, 1, 2 }, { 1, 1, 1 }, ic, first + ic * 3, len, &pad);
        } else {
            pack2(Src(x.data()), { row * bytes, 7 * bytes }, Dst(out.data()), { panel * bytes, block * bytes },
                  { 3, 4 }, { 3, 4 }, start, count, 2, 3, 1, 1, 1, 2, 1, 1, ic, first, len, &pad);
        }
        for (int r = 0; r < 2 * MB; ++r) {
            for (int j = 0; j < 2 * KB; ++j) {
                int  m = start + r, k = first + j + (volume ? ic * 3 : 0), tap = k / ic;
                int  z     = volume ? m / 12 + tap / 4 - 1 : 0;
                int  h     = m / 4 % 3 + (volume ? tap / 2 % 2 : tap / 3) - 1;
                int  w     = m % 4 + 2 * (tap % (volume ? 2 : 3)) - 1;
                bool valid = r < count && j < len && z >= 0 && z < 3 && h >= 0 && h < 3 && w >= 0 && w < 4;
                expected[r / MB * panel + j / KB * block + r % MB * KB + j % KB] =
                    valid ? x[z * plane + h * row + w * 7 + k % ic] : pad;
            }
        }
        for (int i = 0; i < int(out.size()); ++i) {
            ASSERT_EQ(float(out[i]), float(expected[i])) << volume << " " << i;
        }
    }
}

template <class T, class Copy> void CheckCopy(Copy copy) {
    constexpr int  pitch = 23, channels = 17;
    std::vector<T> src(4 * pitch), out(12 * channels + 1, T(42));
    for (int i = 0; i < 4 * pitch; ++i) {
        src[i] = T(i);
    }
    T pad = T(-3);
    copy(src.data() + 2, out.data(), &pad, pitch, channels, { 2, 2 }, { 2 * pitch, pitch }, { -1, -1 }, { 3, 4 });
    for (int h = 0; h < 3; ++h) {
        for (int w = 0; w < 4; ++w) {
            for (int c = 0; c < channels; ++c) {
                auto expected = (h > 0 && w >= 1 && w <= 2) ? src[((h - 1) * 2 + w - 1) * pitch + 2 + c] : pad;
                ASSERT_EQ(float(out[(h * 4 + w) * channels + c]), float(expected));
            }
        }
    }
    EXPECT_EQ(float(out.back()), 42);
}

TEST(KChunkPack, PitchedIm2colSlices) {
    using Src = ConstPackedPtr<int8_t, Tile2D<1, 1>>;
    using Dst = PackedPtr<int8_t, Tile2D<8, 8>>;
    using F   = ConstPackedPtr<float, Tile2D<1, 1>>;
    using P   = PackedPtr<float, Tile2D<4, 8>>;
    CheckSlices<int8_t, 8, 8>(scalar::spe_im2col_pack_kslice_2d<Src, Dst>, scalar::spe_im2col_pack_kslice_3d<Src, Dst>);
    CheckSlices<float, 4, 8>(scalar::spe_im2col_pack_kslice_2d<F, P>, scalar::spe_im2col_pack_kslice_3d<F, P>);
#ifdef SPINE_KERNEL_TEST_RVV
    CheckSlices<int8_t, 8, 8>(rvv::spe_im2col_pack_kslice_2d<Src, Dst>, rvv::spe_im2col_pack_kslice_3d<Src, Dst>);
    CheckSlices<float, 4, 8>(rvv::spe_im2col_pack_kslice_2d<F, P>, rvv::spe_im2col_pack_kslice_3d<F, P>);
#endif
}

TEST(KChunkPack, TileCopyChannelOffsetAndHalo) {
    CheckCopy<int8_t>(scalar::spe_tile_cpy_nc<int8_t, 2>);
    CheckCopy<float>(scalar::spe_tile_cpy_nc<float, 2>);
    CheckCopy<_spe_fp16_>(scalar::spe_tile_cpy_nc<_spe_fp16_, 2>);
#ifdef SPINE_KERNEL_TEST_RVV
    CheckCopy<float>(rvv::spe_tile_cpy_nc<float, 2>);
    CheckCopy<_spe_fp16_>(rvv::spe_tile_cpy_nc<_spe_fp16_, 2>);
#endif
}

TEST(KChunkPack, DirectRows) {
    CheckDirectPack<int8_t, 8, 8>(scalar::spe_direct_conv2d_pack<PackedPtr<int8_t, Tile2D<8, 8>>>);
    CheckDirectPack<_spe_fp16_, 16, 8>(scalar::spe_direct_conv2d_pack<PackedPtr<_spe_fp16_, Tile2D<16, 8>>>);
#ifdef SPINE_KERNEL_TEST_RVV
    CheckDirectPack<int8_t, 8, 8>(rvv::spe_direct_conv2d_pack<PackedPtr<int8_t, Tile2D<8, 8>>>);
    CheckDirectPack<int8_t, 16, 16>(rvv::spe_direct_conv2d_pack<PackedPtr<int8_t, Tile2D<16, 16>>>);
#endif
}

TEST(KChunkFinalize, SplitBiasClipThenInPlaceResidual) {
    using Acc          = ConstPackedPtr<float, Tile2D<8, 16>>;
    using Out          = PackedPtr<float, Tile2D<1, 1>>;
    float partial[256] = { 1, 2, -3 };
    partial[128]       = 4;
    float bias[32]     = {};
    bias[16]           = 1;
    bias[17]           = 1;
    bias[18]           = -1;
    spe_epilogue_params_t<float> ep{};
    ep.parameters.AddBias.bias           = bias;
    ep.parameters.AddBias.bias_stride_0  = 64;
    ep.parameters.MinMaxClip.f_min_value = -3;
    ep.parameters.MinMaxClip.f_max_value = 4;
    auto check                           = [&](auto fn) {
        float out[] = { 2, 1, -1, 123 };
        fn(Acc(partial), { 512, 512 }, 512, 2, ConstPackedPtr<float, Tile2D<1, 1>>(out), { 128, 16 }, Out(out),
                                     { 128, 16 }, 1, 3, 0, 16, &ep);
        EXPECT_EQ(out[0], 6);
        EXPECT_EQ(out[1], 4);
        EXPECT_EQ(out[2], -4);
        EXPECT_EQ(out[3], 123);
    };
    check(scalar::spe_dense_epilogue_finalize<Acc, Out, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>);
#ifdef SPINE_KERNEL_TEST_RVV
    check(rvv::spe_dense_epilogue_finalize<Acc, Out, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>);
#endif
}

TEST(KChunkFinalize, Int8CorrectionsAndRoundingAppliedOnce) {
    using Acc                              = ConstPackedPtr<int32_t, Tile2D<8, 16>>;
    using Out                              = PackedPtr<int8_t, Tile2D<1, 1>>;
    int32_t partial[256]                   = { 1, 2, -3, 1000 };
    partial[128]                           = 2;
    float                        scale[16] = { .5f, .5f, .5f, 1.f }, bias[16] = { 0, 1 };
    int32_t                      rows[8] = { 1 }, cols[16] = { -1, 1, -1 };
    spe_epilogue_params_t<float> ep{};
    ep.parameters.MMT4D.rows_sum               = rows;
    ep.parameters.MMT4D.cols_sum               = cols;
    ep.parameters.ReQuantAndDeQuant.scale      = scale;
    ep.parameters.ReQuantAndDeQuant.zero_point = 3;
    ep.parameters.AddBias.bias                 = bias;
    ep.parameters.MinMaxClip.min_value         = -100;
    ep.parameters.MinMaxClip.max_value         = 100;
    int8_t out[5]                              = { 0, 0, 0, 0, -42 };
    scalar::spe_dense_epilogue_finalize<Acc, Out, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
        Acc(partial), { 512, 512 }, 512, 2, {}, { 0, 0 }, Out(out), { 40, 5 }, 1, 4, 0, 0, &ep);
    EXPECT_EQ(std::vector<int8_t>(out, out + 5), (std::vector<int8_t>{ 5, 6, 1, 100, -42 }));
}
}  // namespace
}  // namespace mlir::speir::spekernel::test
