// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#ifdef SPINE_KERNEL_TEST_RVV

#    include <gtest/gtest.h>
#    include <riscv_vector.h>

#    include <algorithm>
#    include <array>
#    include <cmath>
#    include <cstdint>
#    include <initializer_list>
#    include <limits>
#    include <sys/mman.h>
#    include <type_traits>
#    include <unistd.h>
#    include <utility>
#    include <vector>

#    include "spe_kernel_cxx.h"

namespace {

template <typename T> T TestValue(int64_t index) {
    if constexpr (std::is_same_v<T, int8_t>) {
        return static_cast<int8_t>((index * 13 + 3) % 256 - 128);
    }
    return static_cast<T>(static_cast<float>((index * 13 + 3) % 31 - 15) / 8.0f);
}

template <typename T> void ExpectExact(const std::vector<T> & expected, const std::vector<T> & actual) {
    ASSERT_EQ(expected.size(), actual.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(expected[i], actual[i]) << "index=" << i;
    }
}

template <typename T, size_t kh, size_t kw, size_t sh, size_t sw>
void RunIm2colCase(std::array<int64_t, 2> in_size,
                   int64_t                input_channels,
                   int64_t                group_channels,
                   int64_t                channel_offset,
                   int64_t                row_padding,
                   std::array<int64_t, 2> o_start,
                   std::array<int64_t, 2> o_size,
                   int64_t                pad_t,
                   int64_t                pad_l,
                   T                      pad_value = T{ 0 }) {
    const int64_t  row_stride = in_size[1] * input_channels + row_padding;
    std::vector<T> input(in_size[0] * row_stride);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = TestValue<T>(static_cast<int64_t>(i));
    }
    const int64_t  output_count = o_size[0] * o_size[1] * kh * kw * group_channels;
    std::vector<T> expected(output_count);
    std::vector<T> actual(output_count);
    T *            input_base = input.data() + channel_offset;

    {
        mlir::speir::spekernel::scalar::spe_im2col_2d_nc<T, kh, kw, sh, sw>(
            input_base, expected.data(), in_size, { row_stride, input_channels }, o_start, o_size, pad_t, pad_l,
            group_channels, input_channels, &pad_value);
    }
    {
        mlir::speir::spekernel::rvv::spe_im2col_2d_nc<T, kh, kw, sh, sw>(
            input_base, actual.data(), in_size, { row_stride, input_channels }, o_start, o_size, pad_t, pad_l,
            group_channels, input_channels, &pad_value);
    }
    ExpectExact(expected, actual);
}

// Runtime-geometry counterpart of RunIm2colCase: the common ABI carries the
// geometry (dilation included) as runtime arguments, so one call covers every
// case below and the scalar reference is the semantic contract it must match.
template <typename T>
void RunCommonIm2colCase(std::array<int64_t, 2> in_size,
                         int64_t                input_channels,
                         int64_t                group_channels,
                         int64_t                channel_offset,
                         int64_t                row_padding,
                         std::array<int64_t, 2> o_start,
                         std::array<int64_t, 2> o_size,
                         int64_t                kh,
                         int64_t                kw,
                         int64_t                sh,
                         int64_t                sw,
                         int64_t                dh,
                         int64_t                dw,
                         int64_t                pad_t,
                         int64_t                pad_l,
                         T                      pad_value = T{ 0 }) {
    const int64_t  row_stride = in_size[1] * input_channels + row_padding;
    std::vector<T> input(in_size[0] * row_stride);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = TestValue<T>(static_cast<int64_t>(i));
    }
    const int64_t  output_count = o_size[0] * o_size[1] * kh * kw * group_channels;
    std::vector<T> expected(output_count);
    std::vector<T> actual(output_count);
    T *            input_base = input.data() + channel_offset;

    {
        mlir::speir::spekernel::scalar::spe_im2col_2d_nc_common<T>(
            input_base, expected.data(), in_size, { row_stride, input_channels }, o_start, o_size, kh, kw, sh, sw, dh,
            dw, pad_t, pad_l, group_channels, input_channels, &pad_value);
    }
    {
        mlir::speir::spekernel::rvv::spe_im2col_2d_nc_common<T>(
            input_base, actual.data(), in_size, { row_stride, input_channels }, o_start, o_size, kh, kw, sh, sw, dh, dw,
            pad_t, pad_l, group_channels, input_channels, &pad_value);
    }
    ExpectExact(expected, actual);
}

TEST(SpePackPadTest, CommonIm2colUsesExplicitPadForBoundary) {
    std::vector<float> input{ 1.0f, 2.0f, 3.0f, 4.0f };
    std::vector<float> output(2 * 2, 0.0f);
    float              pad = 9.0f;
    mlir::speir::spekernel::scalar::spe_im2col_2d_nc_common<float>(
        input.data(), output.data(), { 2, 2 }, { 2, 1 }, { 0, 0 }, { 1, 1 }, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, &pad);
    const std::vector<float> expected{ pad, pad, pad, 1.0f };
    ExpectExact(expected, output);
}

TEST(SpePackPadTest, Im2colPreservesStridedChannelSections) {
    const auto check = [](auto zero) {
        using T = decltype(zero);
        // A two-channel split view starts halfway through a four-channel
        // allocation. Logical C equals group C, but adjacent pixels have gaps.
        std::vector<T> input(3 * 3 * 4);
        for (size_t i = 0; i < input.size(); ++i) {
            input[i] = static_cast<T>(i + 1);
        }
        T              pad = static_cast<T>(-3);
        std::vector<T> expected;
        for (int h = 0; h < 3; ++h) {
            for (int w = 0; w < 3; ++w) {
                for (int kh = 0; kh < 3; ++kh) {
                    for (int kw = 0; kw < 3; ++kw) {
                        for (int c = 0; c < 2; ++c) {
                            const int ih = h + kh - 1, iw = w + kw - 1;
                            expected.push_back(
                                ih < 0 || ih >= 3 || iw < 0 || iw >= 3 ? pad : input[(ih * 3 + iw) * 4 + 2 + c]);
                        }
                    }
                }
            }
        }
        std::vector<T> actual(expected.size());
        mlir::speir::spekernel::scalar::spe_im2col_2d_nc<T, 3, 3, 1, 1>(
            input.data() + 2, actual.data(), { 3, 3 }, { 12, 4 }, { 0, 0 }, { 3, 3 }, 1, 1, 2, 2, &pad);
        ExpectExact(expected, actual);
        mlir::speir::spekernel::scalar::spe_im2col_2d_nc_common<T>(input.data() + 2, actual.data(), { 3, 3 }, { 12, 4 },
                                                                   { 0, 0 }, { 3, 3 }, 3, 3, 1, 1, 1, 1, 1, 1, 2, 2,
                                                                   &pad);
        ExpectExact(expected, actual);

        {
            mlir::speir::spekernel::rvv::spe_im2col_2d_nc<T, 3, 3, 1, 1>(
                input.data() + 2, actual.data(), { 3, 3 }, { 12, 4 }, { 0, 0 }, { 3, 3 }, 1, 1, 2, 2, &pad);
        }
        ExpectExact(expected, actual);
    };
    check(float{});
    check(_spe_fp16_{});
    check(int8_t{});
}

TEST(SpeIm2col2dNcRvvTest, F32OneByOneStrideTwoMatchesScalar) {
    RunIm2colCase<float, 1, 1, 2, 2>({ 7, 8 }, 35, 35, 0, 5, { 0, 0 }, { 4, 5 }, 1, 1, 1.5f);
    RunIm2colCase<float, 1, 1, 2, 2>({ 7, 8 }, 32, 32, 0, 0, { 1, 1 }, { 2, 3 }, 0, 0);
}

TEST(SpeIm2col2dNcRvvTest, F16OneByOneStrideTwoMatchesScalarWithGroups) {
    RunIm2colCase<_spe_fp16_, 1, 1, 2, 2>({ 5, 7 }, 23, 11, 7, 9, { 0, 0 }, { 4, 5 }, 1, 1,
                                          static_cast<_spe_fp16_>(1.5f));
}

TEST(SpeIm2col2dNcRvvTest, F32ThreeByThreeStrideTwoMatchesScalarForFourOutputReuseAndBoundary) {
    RunIm2colCase<float, 3, 3, 2, 2>({ 7, 15 }, 35, 35, 0, 3, { 0, 0 }, { 4, 8 }, 1, 1);
}

TEST(SpeIm2col2dNcRvvTest, F16ThreeByThreeStrideTwoMatchesScalarWithGroups) {
    RunIm2colCase<_spe_fp16_, 3, 3, 2, 2>({ 6, 15 }, 23, 9, 5, 11, { 1, 0 }, { 3, 7 }, 1, 1);
}

TEST(SpeIm2col2dNcRvvTest, F32ThreeByThreeStrideOneMatchesScalarForSevenOutputReuseAndBoundary) {
    RunIm2colCase<float, 3, 3, 1, 1>({ 7, 12 }, 37, 37, 0, 5, { 0, 0 }, { 7, 12 }, 1, 1);
}

TEST(SpeIm2col2dNcRvvTest, F16ThreeByThreeStrideOneMatchesScalarWithGroupsAndCustomStride) {
    RunIm2colCase<_spe_fp16_, 3, 3, 1, 1>({ 7, 12 }, 23, 9, 5, 11, { 1, 1 }, { 5, 9 }, 1, 1);
}

TEST(SpeIm2col2dNcRvvTest, F32SevenBySevenStrideTwoMatchesScalarForInteriorReuseAndBoundary) {
    RunIm2colCase<float, 7, 7, 2, 2>({ 17, 23 }, 35, 35, 0, 3, { 0, 0 }, { 6, 10 }, 3, 3);
}

TEST(SpeIm2col2dNcRvvTest, F16SevenBySevenStrideTwoMatchesScalarWithGroupsAndTail) {
    RunIm2colCase<_spe_fp16_, 7, 7, 2, 2>({ 15, 21 }, 37, 19, 7, 5, { 1, 1 }, { 5, 8 }, 2, 3);
}

TEST(SpeIm2col2dNcRvvTest, NewRequestedGeometriesMatchScalar) {
    RunIm2colCase<float, 1, 7, 1, 1>({ 9, 15 }, 35, 17, 3, 5, { 0, 0 }, { 5, 9 }, 1, 2);
    RunIm2colCase<_spe_fp16_, 1, 7, 1, 1>({ 9, 15 }, 37, 19, 5, 7, { 1, 1 }, { 4, 8 }, 2, 1);
    RunIm2colCase<float, 7, 1, 1, 1>({ 15, 9 }, 35, 17, 3, 5, { 0, 0 }, { 9, 5 }, 2, 1);
    RunIm2colCase<_spe_fp16_, 7, 1, 1, 1>({ 15, 9 }, 37, 19, 5, 7, { 1, 1 }, { 8, 4 }, 1, 2);
    RunIm2colCase<float, 1, 3, 1, 1>({ 7, 13 }, 35, 17, 3, 5, { 0, 0 }, { 5, 9 }, 1, 2);
    RunIm2colCase<_spe_fp16_, 1, 3, 1, 1>({ 7, 13 }, 37, 19, 5, 7, { 1, 1 }, { 4, 8 }, 2, 1);
    RunIm2colCase<float, 3, 1, 1, 1>({ 13, 7 }, 35, 17, 3, 5, { 0, 0 }, { 9, 5 }, 2, 1);
    RunIm2colCase<_spe_fp16_, 3, 1, 1, 1>({ 13, 7 }, 37, 19, 5, 7, { 1, 1 }, { 8, 4 }, 1, 2);
    RunIm2colCase<float, 5, 5, 2, 2>({ 13, 15 }, 35, 17, 3, 5, { 0, 0 }, { 5, 6 }, 2, 2);
    RunIm2colCase<_spe_fp16_, 5, 5, 2, 2>({ 13, 15 }, 37, 19, 5, 7, { 1, 1 }, { 4, 5 }, 1, 3);
    RunIm2colCase<float, 5, 5, 1, 1>({ 11, 13 }, 35, 17, 3, 5, { 0, 0 }, { 5, 7 }, 2, 1);
    RunIm2colCase<_spe_fp16_, 5, 5, 1, 1>({ 11, 13 }, 37, 19, 5, 7, { 1, 1 }, { 4, 6 }, 1, 2);
}

TEST(SpeIm2col2dNcRvvTest, Int8K1x1S1x1InteriorBoundaryAndGroups) {
    RunIm2colCase<int8_t, 1, 1, 1, 1>({ 17, 23 }, 129, 129, 0, 5, { 0, 0 }, { 9, 12 }, 3, 3, -17);
    RunIm2colCase<int8_t, 1, 1, 1, 1>({ 17, 23 }, 43, 19, 7, 9, { 1, 1 }, { 8, 11 }, 2, 3, 23);
}

TEST(SpeIm2col2dNcRvvTest, Int8K1x1S2x2InteriorBoundaryAndGroups) {
    RunIm2colCase<int8_t, 1, 1, 2, 2>({ 17, 23 }, 129, 129, 0, 5, { 0, 0 }, { 9, 12 }, 3, 3, -17);
    RunIm2colCase<int8_t, 1, 1, 2, 2>({ 17, 23 }, 43, 19, 7, 9, { 1, 1 }, { 8, 11 }, 2, 3, 23);
}

TEST(SpeIm2col2dNcRvvTest, Int8K3x3S1x1InteriorBoundaryAndGroups) {
    RunIm2colCase<int8_t, 3, 3, 1, 1>({ 17, 23 }, 129, 129, 0, 5, { 0, 0 }, { 9, 12 }, 3, 3, -17);
    RunIm2colCase<int8_t, 3, 3, 1, 1>({ 17, 23 }, 43, 19, 7, 9, { 1, 1 }, { 8, 11 }, 2, 3, 23);
}

TEST(SpeIm2col2dNcRvvTest, Int8K3x3S2x2InteriorBoundaryAndGroups) {
    RunIm2colCase<int8_t, 3, 3, 2, 2>({ 17, 23 }, 129, 129, 0, 5, { 0, 0 }, { 9, 12 }, 3, 3, -17);
    RunIm2colCase<int8_t, 3, 3, 2, 2>({ 17, 23 }, 43, 19, 7, 9, { 1, 1 }, { 8, 11 }, 2, 3, 23);
}

TEST(SpeIm2col2dNcRvvTest, Int8K5x5S1x1InteriorBoundaryAndGroups) {
    RunIm2colCase<int8_t, 5, 5, 1, 1>({ 17, 23 }, 129, 129, 0, 5, { 0, 0 }, { 9, 12 }, 3, 3, -17);
    RunIm2colCase<int8_t, 5, 5, 1, 1>({ 17, 23 }, 43, 19, 7, 9, { 1, 1 }, { 8, 11 }, 2, 3, 23);
}

TEST(SpeIm2col2dNcRvvTest, Int8K5x5S2x2InteriorBoundaryAndGroups) {
    RunIm2colCase<int8_t, 5, 5, 2, 2>({ 17, 23 }, 129, 129, 0, 5, { 0, 0 }, { 9, 12 }, 3, 3, -17);
    RunIm2colCase<int8_t, 5, 5, 2, 2>({ 17, 23 }, 43, 19, 7, 9, { 1, 1 }, { 8, 11 }, 2, 3, 23);
}

TEST(SpeIm2col2dNcRvvTest, Int8K7x7S2x2InteriorBoundaryAndGroups) {
    RunIm2colCase<int8_t, 7, 7, 2, 2>({ 17, 23 }, 129, 129, 0, 5, { 0, 0 }, { 9, 12 }, 3, 3, -17);
    RunIm2colCase<int8_t, 7, 7, 2, 2>({ 17, 23 }, 43, 19, 7, 9, { 1, 1 }, { 8, 11 }, 2, 3, 23);
}

TEST(SpeIm2col2dNcRvvTest, Int8K1x3S1x1InteriorBoundaryAndGroups) {
    RunIm2colCase<int8_t, 1, 3, 1, 1>({ 17, 23 }, 129, 129, 0, 5, { 0, 0 }, { 9, 12 }, 3, 3, -17);
    RunIm2colCase<int8_t, 1, 3, 1, 1>({ 17, 23 }, 43, 19, 7, 9, { 1, 1 }, { 8, 11 }, 2, 3, 23);
}

TEST(SpeIm2col2dNcRvvTest, Int8K3x1S1x1InteriorBoundaryAndGroups) {
    RunIm2colCase<int8_t, 3, 1, 1, 1>({ 17, 23 }, 129, 129, 0, 5, { 0, 0 }, { 9, 12 }, 3, 3, -17);
    RunIm2colCase<int8_t, 3, 1, 1, 1>({ 17, 23 }, 43, 19, 7, 9, { 1, 1 }, { 8, 11 }, 2, 3, 23);
}

TEST(SpeIm2col2dNcRvvTest, Int8K1x7S1x1InteriorBoundaryAndGroups) {
    RunIm2colCase<int8_t, 1, 7, 1, 1>({ 17, 23 }, 129, 129, 0, 5, { 0, 0 }, { 9, 12 }, 3, 3, -17);
    RunIm2colCase<int8_t, 1, 7, 1, 1>({ 17, 23 }, 43, 19, 7, 9, { 1, 1 }, { 8, 11 }, 2, 3, 23);
}

TEST(SpeIm2col2dNcRvvTest, Int8K7x1S1x1InteriorBoundaryAndGroups) {
    RunIm2colCase<int8_t, 7, 1, 1, 1>({ 17, 23 }, 129, 129, 0, 5, { 0, 0 }, { 9, 12 }, 3, 3, -17);
    RunIm2colCase<int8_t, 7, 1, 1, 1>({ 17, 23 }, 43, 19, 7, 9, { 1, 1 }, { 8, 11 }, 2, 3, 23);
}

TEST(SpeIm2col2dNcRvvTest, Int8VerticalPaddingSpansMultipleVectors) {
    // One more channel than e8,m8 VLMAX on K3. Exercise both padded edges and an unpaired last row.
    RunIm2colCase<int8_t, 7, 1, 1, 1>({ 9, 2 }, 1025, 1025, 0, 0, { 0, 0 }, { 9, 2 }, 3, 0, -113);
}

// The common ABI is the lowering fallback for dilated convolutions and for
// geometries the fixed-template inventory does not export. These cases pin the
// rvv body to the scalar reference over the whole runtime-geometry surface:
// dilation on either or both axes, strides that differ per axis, split channel
// views, vector-lane and window tails, and the implicit zero pad.
TEST(SpeIm2col2dNcCommonRvvTest, DilationGeometriesMatchScalar) {
    // Vertical dilation only: the horizontal taps stay coalesced (dw == 1).
    RunCommonIm2colCase<float>({ 9, 13 }, 37, 37, 0, 5, { 0, 0 }, { 5, 7 }, 3, 3, 1, 1, 2, 1, 1, 1, 1.5f);
    // Horizontal dilation only: one vector copy per tap.
    RunCommonIm2colCase<_spe_fp16_>({ 9, 13 }, 37, 37, 0, 5, { 1, 1 }, { 4, 6 }, 3, 3, 1, 1, 1, 2, 2, 3,
                                    static_cast<_spe_fp16_>(1.5f));
    // Both axes dilated, with a strided output tile.
    RunCommonIm2colCase<int8_t>({ 9, 13 }, 43, 43, 0, 5, { 0, 0 }, { 4, 6 }, 3, 3, 2, 2, 2, 2, 2, 2, -17);
}

TEST(SpeIm2col2dNcCommonRvvTest, UnlistedGeometriesAndAxisStridesMatchScalar) {
    // 2x2 s1 and 4x4 s3 have no fixed-geometry instance, and the common ABI is
    // the only form that can carry sh != sw at all.
    RunCommonIm2colCase<float>({ 11, 14 }, 37, 37, 0, 5, { 0, 0 }, { 6, 8 }, 2, 2, 1, 1, 1, 1, 1, 1, 2.5f);
    RunCommonIm2colCase<_spe_fp16_>({ 13, 15 }, 35, 35, 0, 3, { 1, 1 }, { 4, 5 }, 4, 4, 3, 3, 1, 1, 2, 2,
                                    static_cast<_spe_fp16_>(-1.5f));
    RunCommonIm2colCase<int8_t>({ 11, 14 }, 129, 129, 0, 5, { 0, 0 }, { 6, 8 }, 4, 4, 2, 2, 1, 1, 2, 2, 23);
    RunCommonIm2colCase<float>({ 13, 15 }, 35, 35, 0, 3, { 0, 0 }, { 5, 7 }, 3, 2, 2, 1, 1, 1, 1, 2, 1.5f);
}

TEST(SpeIm2col2dNcCommonRvvTest, StridedChannelViewsMatchScalar) {
    // group_channels below the input channel count with a physical pixel stride
    // wider than the block: adjacent window columns are NOT contiguous, so the
    // run merge must stay off and the gather follow the physical stride.
    RunCommonIm2colCase<float>({ 9, 12 }, 43, 19, 7, 9, { 0, 0 }, { 5, 7 }, 3, 3, 1, 1, 1, 1, 2, 1, 3.5f);
    RunCommonIm2colCase<_spe_fp16_>({ 9, 12 }, 43, 19, 7, 9, { 1, 1 }, { 4, 6 }, 3, 3, 1, 1, 1, 2, 1, 3,
                                    static_cast<_spe_fp16_>(2.5f));
    RunCommonIm2colCase<int8_t>({ 9, 12 }, 45, 21, 9, 11, { 0, 0 }, { 5, 7 }, 3, 3, 2, 2, 2, 2, 1, 1, -23);
}

TEST(SpeIm2col2dNcCommonRvvTest, ChannelAndWindowTailsMatchScalar) {
    // Channel blocks that are not a whole number of vector registers, and a
    // window wider than the image so every tap column of the last outputs is
    // out of range.
    RunCommonIm2colCase<float>({ 5, 3 }, 37, 37, 0, 1, { 0, 0 }, { 3, 2 }, 3, 5, 1, 1, 1, 1, 1, 1, 0.5f);
    RunCommonIm2colCase<int8_t>({ 5, 3 }, 129, 129, 0, 1, { 0, 0 }, { 3, 2 }, 5, 7, 1, 1, 1, 1, 2, 2, 31);
}

// Kernel == stride with unit dilation and no padding: the windows tile the
// input exactly, which is the geometry the rvv body specializes into a
// source-sequential walk. Multi-pixel tiles, a nonzero tile origin, channel
// tails and the K == 1 whole-plane copy go through that body; the near misses
// below (padding, overlapping strides, a tile running past the plane, a split
// channel view) must stay on the guarded path and still match.
TEST(SpeIm2col2dNcCommonRvvTest, TiledPatchGeometriesMatchScalar) {
    RunCommonIm2colCase<float>({ 8, 8 }, 3, 3, 0, 0, { 0, 0 }, { 4, 4 }, 2, 2, 2, 2, 1, 1, 0, 0);
    RunCommonIm2colCase<float>({ 8, 8 }, 8, 8, 0, 3, { 0, 0 }, { 2, 2 }, 4, 4, 4, 4, 1, 1, 0, 0);
    // Tile origin inside the plane: the production case, one tile of a bigger
    // output plane, still walks its own rows sequentially.
    RunCommonIm2colCase<_spe_fp16_>({ 12, 12 }, 3, 3, 0, 0, { 1, 1 }, { 4, 4 }, 2, 2, 2, 2, 1, 1, 0, 0);
    // Channel tail above one vector register.
    RunCommonIm2colCase<int8_t>({ 9, 9 }, 33, 33, 0, 5, { 0, 0 }, { 3, 3 }, 3, 3, 3, 3, 1, 1, 0, 0);
    // K == 1 degenerates to one contiguous whole-plane copy.
    RunCommonIm2colCase<float>({ 5, 5 }, 37, 37, 0, 3, { 0, 0 }, { 5, 5 }, 1, 1, 1, 1, 1, 1, 0, 0);

    // Near misses: a single padding element, a stride pair that no longer
    // tiles, a tile that runs past the plane, and a split channel view.
    RunCommonIm2colCase<float>({ 8, 8 }, 3, 3, 0, 0, { 0, 0 }, { 4, 4 }, 2, 2, 2, 2, 1, 1, 1, 1);
    RunCommonIm2colCase<_spe_fp16_>({ 8, 8 }, 3, 3, 0, 0, { 0, 0 }, { 4, 5 }, 2, 2, 2, 3, 1, 1, 0, 0);
    RunCommonIm2colCase<int8_t>({ 8, 8 }, 33, 19, 0, 0, { 0, 0 }, { 4, 4 }, 2, 2, 2, 2, 1, 1, 0, 0);
}

// The runtime geometry is exactly what the scalar reference and the rvv body
// could agree on while both being wrong, so pin the dilated tap arithmetic to
// an independent expectation: row = local_row * sh + khi * dh - pad_t,
// col = local_col * sw + kwi * dw - pad_l.
TEST(SpeIm2col2dNcCommonRvvTest, DilatedTapsMatchNaiveReference) {
    constexpr int64_t  ih = 5, iw = 6, ic = 3;
    constexpr int64_t  kh = 3, kw = 2, dh = 2, dw = 3, pad_t = 1, pad_l = 2;
    std::vector<float> input(ih * iw * ic);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(i) + 0.5f;
    }
    float                        pad = -7.0f;
    const std::array<int64_t, 2> o_size{ 5, 6 };
    std::vector<float>           expected(o_size[0] * o_size[1] * kh * kw * ic);
    size_t                       at = 0;
    for (int64_t lh = 0; lh < o_size[0]; ++lh) {
        for (int64_t lw = 0; lw < o_size[1]; ++lw) {
            for (int64_t khi = 0; khi < kh; ++khi) {
                const int64_t row = lh + khi * dh - pad_t;
                for (int64_t kwi = 0; kwi < kw; ++kwi) {
                    const int64_t col = lw + kwi * dw - pad_l;
                    for (int64_t c = 0; c < ic; ++c) {
                        expected[at++] =
                            row < 0 || row >= ih || col < 0 || col >= iw ? pad : input[(row * iw + col) * ic + c];
                    }
                }
            }
        }
    }
    std::vector<float> actual(expected.size(), 0.0f);

    {
        mlir::speir::spekernel::rvv::spe_im2col_2d_nc_common<float>(input.data(), actual.data(), { ih, iw },
                                                                    { iw * ic, ic }, { 0, 0 }, o_size, kh, kw, 1, 1, dh,
                                                                    dw, pad_t, pad_l, ic, ic, &pad);
    }
    ExpectExact(expected, actual);
}

// A null pad pointer means zero fill, matching the scalar reference's default.
TEST(SpeIm2col2dNcCommonRvvTest, NullPadFillsZeroAtBoundaries) {
    std::vector<float>       input{ 1.0f, 2.0f, 3.0f, 4.0f };
    const std::vector<float> expected{ 0.0f, 0.0f, 0.0f, 1.0f };
    std::vector<float>       actual(4, -1.0f);

    {
        mlir::speir::spekernel::rvv::spe_im2col_2d_nc_common<float>(
            input.data(), actual.data(), { 2, 2 }, { 2, 1 }, { 0, 0 }, { 1, 1 }, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, nullptr);
    }
    ExpectExact(expected, actual);
}

}  // namespace

#endif
