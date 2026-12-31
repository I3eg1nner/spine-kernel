// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_cxx.h"
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace {
using namespace mlir::speir::spekernel;
using Op = spe_reduce_op;
#ifdef SPINE_KERNEL_TEST_RVV
#    define BOTH(layout, ...) { &scalar::spe_reduce_##layout<__VA_ARGS__>, &rvv::spe_reduce_##layout<__VA_ARGS__> }
#else
#    define BOTH(layout, ...) { &scalar::spe_reduce_##layout<__VA_ARGS__> }
#endif

template <typename T, bool nc> void CheckExtrema(int64_t n) {
    constexpr int64_t c     = 5;
    const int64_t     pitch = (nc ? c : n) + 7;
    const int64_t     rows  = nc ? n : c;
    std::vector<T>    x(3 + rows * pitch, T(99));
    auto              at = [&](int64_t i, int64_t j) -> T & {
        return x[3 + (nc ? j * pitch + i : i * pitch + j)];
    };
    for (int64_t i = 0; i < c; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            at(i, j) = T(0);
        }
        if (n > 1) {
            at(i, n - 1) = T(9);
            at(i, n / 2) = T(-7);
            at(i, 0)     = T(-7);
            if (n > 4) {
                at(i, 2) = T(9);
            }
        }
    }
    for (int64_t j = 0; j < n; ++j) {
        at(1, j) = T(4);
        at(2, j) = T(-4);
        if constexpr (!std::is_integral_v<T>) {
            at(1, j) = T(INFINITY);
            at(2, j) = T(-INFINITY);
            at(3, j) = T(NAN);
        }
    }
    if (n > 1) {
        at(4, n - 1) = T(-11);
    }
    if constexpr (!std::is_integral_v<T>) {
        if (n > 4) {
            at(4, 1) = T(NAN);
        }
    }
    constexpr int64_t b = sizeof(T);
    for (auto op : { Op::ArgMax, Op::ArgMin }) {
        auto check = [&](auto fn) {
            std::vector<int64_t> result(c + 2, -1);
            fn(x.data(), 3 * b, { pitch * b, b }, result.data(), 8, { 8, 8 }, c, n);
            EXPECT_EQ(result.front(), -1);
            EXPECT_EQ(result.back(), -1);
            for (int64_t i = 0; i < c; ++i) {
                int64_t best = 0;
                for (int64_t j = 1; j < n; ++j) {
                    if (op == Op::ArgMax ? at(i, j) > at(i, best) : at(i, j) < at(i, best)) {
                        best = j;
                    }
                }
                EXPECT_EQ(result[i + 1], best) << i;
            }
        };
        if constexpr (nc) {
            if (op == Op::ArgMax) {
                for (auto fn : BOTH(nc, T, int64_t, Op::ArgMax)) {
                    check(fn);
                }
            } else {
                for (auto fn : BOTH(nc, T, int64_t, Op::ArgMin)) {
                    check(fn);
                }
            }
        } else {
            if (op == Op::ArgMax) {
                for (auto fn : BOTH(cn, T, int64_t, Op::ArgMax)) {
                    check(fn);
                }
            } else {
                for (auto fn : BOTH(cn, T, int64_t, Op::ArgMin)) {
                    check(fn);
                }
            }
        }
    }
    if constexpr (!std::is_integral_v<T>) {
        auto check = [&](auto fn) {
            std::vector<T> result(c * 2 + 2, T(88));
            fn(x.data(), 3 * b, { pitch * b, b }, result.data(), b, { 2 * b, b }, c, n);
            EXPECT_EQ(float(result.front()), 88.f);
            EXPECT_EQ(float(result.back()), 88.f);
            for (int64_t i = 0; i < c; ++i) {
                float low = NAN, high = NAN;
                for (int64_t j = 0; j < n; ++j) {
                    low  = std::fmin(low, float(at(i, j)));
                    high = std::fmax(high, float(at(i, j)));
                }
                const float l = float(result[1 + 2 * i]), h = float(result[2 + 2 * i]);
                if (std::isnan(low)) {
                    EXPECT_TRUE(std::isnan(l));
                    EXPECT_TRUE(std::isnan(h));
                } else {
                    EXPECT_EQ(l, low);
                    EXPECT_EQ(h, high);
                }
            }
        };
        if constexpr (nc) {
            for (auto fn : BOTH(nc, T, T, Op::ReduceMinMax)) {
                check(fn);
            }
        } else {
            for (auto fn : BOTH(cn, T, T, Op::ReduceMinMax)) {
                check(fn);
            }
        }
    }
}

TEST(ReduceExtrema, PitchedViewsFirstTiesAndInfinity) {
    for (int n : { 1, 2, 5, 33, 129, 517, 1025 }) {
        SCOPED_TRACE(n);
        CheckExtrema<float, true>(n);
        CheckExtrema<float, false>(n);
        CheckExtrema<_spe_fp16_, true>(n);
        CheckExtrema<_spe_fp16_, false>(n);
        CheckExtrema<int8_t, true>(n);
        CheckExtrema<int8_t, false>(n);
    }
}

#undef BOTH
}  // namespace
