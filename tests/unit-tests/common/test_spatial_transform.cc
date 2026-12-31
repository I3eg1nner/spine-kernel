// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_cxx_helper.h"
#include <gtest/gtest.h>

#include <array>
#include <cstring>
#include <vector>

namespace {
using namespace mlir::speir::spekernel;
constexpr auto clip = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP;

// Exercise the actual producer/consumer boundary on a partial second block.
// Each tap and each multiplier lane carry a different coefficient.
template <int mult> void CheckPackedConvolution() {
    constexpr int      nb = 16, channels = 19;
    std::vector<float> weights(channels * mult * 9), packed(2 * 9 * mult * nb, 99.f);
    for (int i = 0; i < channels * mult * 9; ++i) {
        weights[i] = float(1 + i % 23);
    }
    if constexpr (mult == 1) {
        scalar::spe_conv2d_dw_pack_weight<float>(weights.data(), packed.data(), channels, 3, 3, nb);
    } else {
        scalar::spe_conv2d_gdw_pack_weight<float>(weights.data(), packed.data(), channels, 3, 3, nb, mult);
    }
    for (int start : { 0, nb }) {
        int                live = std::min(nb, channels - start);
        std::vector<float> input(9 * live);
        for (int i = 0; i < 9 * live; ++i) {
            input[i] = float(i % 17 - 8);
        }
        const float * rows[] = { input.data(), input.data() + 3 * live, input.data() + 6 * live };
        auto          check  = [&](auto fn) {
            std::vector<float> y(live * mult + 1, 12345.f);
            float *            w = packed.data() + start * 9 * mult;
            if constexpr (mult == 1) {
                fn(rows, w, y.data(), 3, 0, 3, live, live, 1, 1, live, live, nullptr, nullptr);
            } else {
                fn(rows, w, y.data(), 3, 0, 3, live, live, 1, 1, live * mult, live * mult, 3, 3, 1, 1, 1, 1, nullptr,
                             nullptr);
            }
            for (int oc = 0; oc < live * mult; ++oc) {
                float ref = 0;
                for (int t = 0; t < 9; ++t) {
                    ref += input[t * live + oc / mult] * weights[(start * mult + oc) * 9 + t];
                }
                ASSERT_EQ(y[oc], ref) << oc;
            }
            EXPECT_EQ(y.back(), 12345.f);
        };
        if constexpr (mult == 1) {
            check(scalar::spe_conv2d_dw_nc<float, nb, 3, 3, 1, 1, 1, 1, clip>);
#ifdef SPINE_KERNEL_TEST_RVV
            check(rvv::spe_conv2d_dw_nc<float, nb, 3, 3, 1, 1, 1, 1, clip>);
#endif
        } else {
            check(scalar::spe_conv2d_gdw_nc<float, nb, mult, clip>);
#ifdef SPINE_KERNEL_TEST_RVV
            check(rvv::spe_conv2d_gdw_nc<float, nb, mult, clip>);
#endif
        }
    }
}

TEST(SpatialTransform, DepthwiseWeightBlockAndMultiplierLayout) {
    CheckPackedConvolution<1>();
    CheckPackedConvolution<2>();
    CheckPackedConvolution<4>();
}

TEST(SpatialTransform, Im2colKeepsOnlyWorkingNonImageRanksInTheFactory) {
    for (int bytes : { 1, 2, 4 }) {
        EXPECT_FALSE(get_spe_im2col_function(0, bytes, 0));
        EXPECT_FALSE(get_spe_im2col_function(0, bytes, 2));
        for (int rank : { 1, 3 }) {
            auto fn = get_spe_im2col_function(0, bytes, rank);
            ASSERT_TRUE(fn);
            int64_t                shape[] = { 2, 2, 2 }, ones[] = { 1, 1, 1 }, pad[] = { 0, 0, 0, 0, 0, 0 };
            std::array<int32_t, 8> input{ 1, 2, 3, 4, 5, 6, 7, 8 }, out{};
            int32_t                fill  = 0;
            int                    count = rank == 1 ? 2 : 8;
            fn(input.data(), 1, 1, shape, shape, ones, ones, ones, pad, rank, 0, count, out.data(), &fill);
            EXPECT_EQ(std::memcmp(out.data(), input.data(), count * bytes), 0);
        }
    }
}

TEST(SpatialTransform, Im2colAndResizeUsePhysicalPitches) {
    float x[]    = { 2, 3, 99, 4, 5, 99 };
    float out[4] = {};
    scalar::spe_im2col_2d_nc_common<float>(x, out, { 2, 2 }, { 3, 1 }, { 0, 0 }, { 1, 1 }, 2, 2, 1, 1, 1, 1, 0, 0, 1, 1,
                                           nullptr);
    EXPECT_EQ(std::vector<float>(out, out + 4), (std::vector<float>{ 2, 3, 4, 5 }));
    float resized[6] = {};
    scalar::spe_resize2d_nearest_nc<float, 32, spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
                                    spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR>(
        x, resized, 1, { 2, 2 }, { 4, 4 }, { 2, 2 }, { 0, 0 }, { 1, 1 }, { 2, 2 }, { 3, 1 }, { 3, 1 });
    EXPECT_EQ(std::vector<float>(resized, resized + 6), (std::vector<float>{ 2, 3, 0, 4, 5, 0 }));
}
}  // namespace
