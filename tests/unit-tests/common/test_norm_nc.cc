// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_cxx.h"
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <vector>

namespace {
namespace sk = mlir::speir::spekernel;

#ifdef SPINE_KERNEL_TEST_RVV
#    define KERNELS(name, ...)                                          \
        std::array {                                                    \
            &sk::scalar::name<__VA_ARGS__>, &sk::rvv::name<__VA_ARGS__> \
        }
#else
#    define KERNELS(name, ...)             \
        std::array {                       \
            &sk::scalar::name<__VA_ARGS__> \
        }
#endif

// Distinct row/channel pitches and nonzero offsets expose accidental dense
// addressing while C=67 covers vector tails on the supported RVV targets.
template <typename I, typename O> struct Rows {
    static constexpr int64_t n = 2, c = 67, in_offset = 2, out_offset = 3;
    static constexpr int64_t input_pitch = 2 * c + 5, output_pitch = 3 * c + 7;
    std::vector<I>           x = std::vector<I>(in_offset + n * input_pitch, I(9));
    std::vector<O>           g = std::vector<O>(c);
    std::vector<O>           y = std::vector<O>(out_offset + n * output_pitch, O(17));

    Rows() {
        for (int64_t i = 0; i < c; ++i) {
            g[i] = O(.75f + (i % 5) / 16.f);
            for (int64_t row = 0; row < n; ++row) {
                x[in_offset + row * input_pitch + 2 * i] = I((int((i * 13 + row) % 43) - 21) / 16.f);
            }
        }
    }

    float Input(int64_t row, int64_t i) const { return float(x[in_offset + row * input_pitch + 2 * i]); }

    void Expect(int64_t row, int64_t i, float expected) const {
        EXPECT_NEAR(float(y[out_offset + row * output_pitch + 3 * i]), float(O(expected)),
                    sizeof(O) == 2 ? .002 : 3e-6);
    }

    void CheckPadding() const {
        for (size_t i = 0; i < y.size(); ++i) {
            const int64_t relative = int64_t(i) - out_offset;
            const bool    active   = relative >= 0 && relative / output_pitch < n && relative % output_pitch < 3 * c &&
                                relative % output_pitch % 3 == 0;
            if (!active) {
                EXPECT_EQ(float(y[i]), 17);
            }
        }
    }
};

template <typename I, typename O> void CheckRms() {
    for (auto kernel : KERNELS(spe_rms_norm_nc, I, O)) {
        Rows<I, O> rows;
        kernel(rows.x.data(), rows.in_offset * sizeof(I), rows.input_pitch * sizeof(I), 2 * sizeof(I), rows.g.data(),
               rows.y.data(), rows.out_offset * sizeof(O), rows.output_pitch * sizeof(O), 3 * sizeof(O), rows.n, rows.c,
               1e-5f);
        for (int64_t row = 0; row < rows.n; ++row) {
            float square = 0;
            for (int64_t i = 0; i < rows.c; ++i) {
                const float v = rows.Input(row, i);
                square += v * v;
            }
            const float inv = 1.f / std::sqrt(square / rows.c + 1e-5f);
            for (int64_t i = 0; i < rows.c; ++i) {
                rows.Expect(row, i, float(I(rows.Input(row, i) * inv)) * float(rows.g[i]));
            }
        }
        rows.CheckPadding();
    }
}

TEST(NormalizationNc, RmsRoundsNormalizedInputBeforeMixedAffine) {
    CheckRms<float, float>();
    CheckRms<float, _spe_fp16_>();
    CheckRms<_spe_fp16_, float>();
    CheckRms<_spe_fp16_, _spe_fp16_>();
}

template <typename I, typename O> void CheckSimplified() {
    for (auto kernel : KERNELS(spe_simplified_layer_norm_nc, I, O)) {
        Rows<I, O>         rows;
        std::vector<float> inverse(rows.n);
        for (const bool emit_inverse : { true, false }) {
            kernel(rows.x.data(), rows.in_offset * sizeof(I), rows.input_pitch * sizeof(I), 2 * sizeof(I),
                   rows.g.data(), rows.y.data(), rows.out_offset * sizeof(O), rows.output_pitch * sizeof(O),
                   3 * sizeof(O), emit_inverse ? inverse.data() : nullptr, rows.n, rows.c, 1e-5f);
            for (int64_t row = 0; row < rows.n; ++row) {
                float square = 0;
                for (int64_t i = 0; i < rows.c; ++i) {
                    const float v = rows.Input(row, i);
                    square += v * v;
                }
                const float inv = 1.f / std::sqrt(square / rows.c + 1e-5f);
                if (emit_inverse) {
                    EXPECT_NEAR(inverse[row], inv, 2e-6);
                }
                for (int64_t i = 0; i < rows.c; ++i) {
                    rows.Expect(row, i, rows.Input(row, i) * inv * float(rows.g[i]));
                }
            }
            rows.CheckPadding();
        }
    }
}

TEST(NormalizationNc, SimplifiedRetainsFloatIntermediatesAndOptionalInverse) {
    CheckSimplified<float, float>();
    CheckSimplified<float, _spe_fp16_>();
    CheckSimplified<_spe_fp16_, float>();
    CheckSimplified<_spe_fp16_, _spe_fp16_>();
}

template <typename I, typename O> void CheckSkip() {
    for (auto kernel : KERNELS(spe_skip_simplified_layer_norm_nc, I, O)) {
        Rows<I, O>         rows;
        std::vector<I>     skip(rows.n * rows.c), pre(rows.c), residual(rows.n * rows.c);
        std::vector<float> inverse(rows.n), mean(rows.n);
        for (int64_t i = 0; i < rows.c; ++i) {
            pre[i] = I((int(i % 3) - 1) / 64.f);
            for (int64_t row = 0; row < rows.n; ++row) {
                // The small skip/bias contributions must survive FP32 summation
                // even when the stored residual rounds them away in FP16.
                rows.x[rows.in_offset + row * rows.input_pitch + 2 * i] = I(16 + rows.Input(row, i));
                skip[row * rows.c + i]                                  = I((int(i % 7) - 3) / 1024.f);
            }
        }
        for (const bool emit_residual : { true, false }) {
            kernel(rows.x.data(), rows.in_offset * sizeof(I), rows.input_pitch * sizeof(I), 2 * sizeof(I),
                   rows.g.data(), skip.data(), pre.data(), rows.y.data(), rows.out_offset * sizeof(O),
                   rows.output_pitch * sizeof(O), 3 * sizeof(O), emit_residual ? residual.data() : nullptr,
                   emit_residual ? nullptr : mean.data(), emit_residual ? nullptr : inverse.data(), rows.n, rows.c,
                   1e-5f);
            for (int64_t row = 0; row < rows.n; ++row) {
                const auto value = [&](int64_t i) {
                    return rows.Input(row, i) + float(skip[row * rows.c + i]) + float(pre[i]);
                };
                float square = 0;
                for (int64_t i = 0; i < rows.c; ++i) {
                    const float v = value(i);
                    square += v * v;
                }
                const float inv = 1.f / std::sqrt(square / rows.c + 1e-5f);
                if (!emit_residual) {
                    EXPECT_NEAR(inverse[row], inv, 1e-8);
                    EXPECT_FLOAT_EQ(mean[row], 0);
                }
                for (int64_t i = 0; i < rows.c; ++i) {
                    rows.Expect(row, i, value(i) * inv * float(rows.g[i]));
                    if (emit_residual) {
                        EXPECT_EQ(float(residual[row * rows.c + i]), float(I(value(i))));
                    }
                }
            }
            rows.CheckPadding();
        }
    }
}

TEST(NormalizationNc, SkipPreservesSumPrecisionAndIndependentOptionalOutputs) {
    CheckSkip<float, float>();
    CheckSkip<float, _spe_fp16_>();
    CheckSkip<_spe_fp16_, float>();
    CheckSkip<_spe_fp16_, _spe_fp16_>();
}

TEST(NormalizationNc, ContiguousAndStridedChannelsMatchScalar) {
    auto verify = [](auto value, int64_t in_step, int64_t out_step) {
        using T             = decltype(value);
        constexpr int64_t n = 3, c = 131;
        const int64_t     in_row = c * in_step + 3, out_row = c * out_step + 5;
        std::vector<T>    x(n * in_row, T(0)), skip(n * c), pre(c), gamma(c);
        std::vector<T>    y_ref(n * out_row, T(17)), y_test(n * out_row, T(17));
        for (int64_t i = 0; i < c; ++i) {
            gamma[i] = T(0.8f + (i % 7) * 0.05f);
            pre[i]   = T(((i % 3) - 1) * 0.0625f);
            for (int64_t r = 0; r < n; ++r) {
                x[r * in_row + i * in_step] = T(((r * 17 + i * 11) % 29 - 14) * 0.125f);
                skip[r * c + i]             = T(((r * 5 + i * 3) % 13 - 6) * 0.0625f);
            }
        }
        const float tol = sizeof(T) == 2 ? 2e-3f : 3e-6f;
        auto        cmp = [&]() {
            for (size_t i = 0; i < y_ref.size(); ++i) {
                EXPECT_NEAR(float(y_test[i]), float(y_ref[i]), tol);
            }
        };

        std::fill(y_ref.begin(), y_ref.end(), T(17));
        sk::scalar::spe_rms_norm_nc<T, T>(x.data(), 0, in_row * sizeof(T), in_step * sizeof(T), gamma.data(),
                                          y_ref.data(), 0, out_row * sizeof(T), out_step * sizeof(T), n, c, 1e-5f);
        for (auto kernel : KERNELS(spe_rms_norm_nc, T, T)) {
            std::fill(y_test.begin(), y_test.end(), T(17));
            kernel(x.data(), 0, in_row * sizeof(T), in_step * sizeof(T), gamma.data(), y_test.data(), 0,
                   out_row * sizeof(T), out_step * sizeof(T), n, c, 1e-5f);
            cmp();
        }

        std::vector<float> inv_ref(n), inv_test(n);
        std::fill(y_ref.begin(), y_ref.end(), T(17));
        sk::scalar::spe_simplified_layer_norm_nc<T, T>(x.data(), 0, in_row * sizeof(T), in_step * sizeof(T),
                                                       gamma.data(), y_ref.data(), 0, out_row * sizeof(T),
                                                       out_step * sizeof(T), inv_ref.data(), n, c, 1e-5f);
        for (auto kernel : KERNELS(spe_simplified_layer_norm_nc, T, T)) {
            std::fill(y_test.begin(), y_test.end(), T(17));
            kernel(x.data(), 0, in_row * sizeof(T), in_step * sizeof(T), gamma.data(), y_test.data(), 0,
                   out_row * sizeof(T), out_step * sizeof(T), inv_test.data(), n, c, 1e-5f);
            cmp();
            for (int64_t r = 0; r < n; ++r) {
                EXPECT_NEAR(inv_test[r], inv_ref[r], 2e-6f);
            }
        }

        std::vector<T> res_ref(n * c), res_test(n * c);
        std::fill(y_ref.begin(), y_ref.end(), T(17));
        sk::scalar::spe_skip_simplified_layer_norm_nc<T, T>(
            x.data(), 0, in_row * sizeof(T), in_step * sizeof(T), gamma.data(), skip.data(), pre.data(), y_ref.data(),
            0, out_row * sizeof(T), out_step * sizeof(T), res_ref.data(), nullptr, inv_ref.data(), n, c, 1e-5f);
        for (auto kernel : KERNELS(spe_skip_simplified_layer_norm_nc, T, T)) {
            std::fill(y_test.begin(), y_test.end(), T(17));
            kernel(x.data(), 0, in_row * sizeof(T), in_step * sizeof(T), gamma.data(), skip.data(), pre.data(),
                   y_test.data(), 0, out_row * sizeof(T), out_step * sizeof(T), res_test.data(), nullptr,
                   inv_test.data(), n, c, 1e-5f);
            cmp();
            for (size_t i = 0; i < res_ref.size(); ++i) {
                EXPECT_NEAR(float(res_test[i]), float(res_ref[i]), tol);
            }
        }
    };
    for (int64_t in_step : { 1, 2 }) {
        for (int64_t out_step : { 1, 2 }) {
            verify(float{}, in_step, out_step);
            verify(_spe_fp16_{}, in_step, out_step);
        }
    }
}

}  // namespace
