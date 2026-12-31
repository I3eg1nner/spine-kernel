// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "spe_kernel_cxx.h"
#include <array>
#include <cstring>
#include <gtest/gtest.h>
#include <vector>
#if defined(__linux__)
#    include <sys/mman.h>
#    include <unistd.h>
#endif

namespace mlir::speir::spekernel::test {

// Use an independent dense dot product to check both the packed operands and
// the native accumulator layout. All products and sums are exactly representable.
template <class T, int MB, int NB, int KB, class Layout = Tile2D<MB, NB>, class Rhs = Tile2D<NB, KB>> struct KChunk {
    using Sum                   = std::conditional_t<std::is_same_v<T, int8_t>, int32_t, float>;
    using Result                = std::conditional_t<std::is_same_v<T, int8_t>, int32_t, T>;
    using A                     = ConstPackedPtr<T, Tile2D<MB, KB>>;
    using B                     = ConstPackedPtr<T, Rhs>;
    using Acc                   = PackedPtr<Sum, Layout>;
    using ReadAcc               = ConstPackedPtr<Sum, Layout>;
    using Out                   = PackedPtr<Result, Tile2D<1, 1>>;
    using ReadOut               = ConstPackedPtr<Result, Tile2D<1, 1>>;
    static constexpr int64_t ab = A::tile_bytes, bb = B::tile_bytes, cb = Acc::tile_bytes;

    template <class Multiply, class Finish> static void Matrix(Multiply multiply, Finish finish) {
        constexpr int                m = MB + 1, n = NB + 3, pitch = n + 2;
        constexpr int64_t            span = 4 * MB * NB;
        const std::array<int64_t, 2> strides{ 2 * cb, cb };
        for (int k : { 1, KB - 1, KB, KB + 1, 3 * KB + 3 }) {
            SCOPED_TRACE(k);
            const int      blocks = (k + KB - 1) / KB;
            std::vector<T> a(2 * blocks * MB * KB, T(0)), b(2 * blocks * NB * KB, T(0));
            auto           x = [](int r, int j) {
                return (r + 2 * j) % 5 - 2;
            };
            auto y = [](int c, int j) {
                return (c * 3 + j) % 7 - 3;
            };
            for (int j = 0; j < k; ++j) {
                for (int r = 0; r < m; ++r) {
                    a[((r / MB) * blocks + j / KB) * MB * KB + (r % MB) * KB + j % KB] = T(x(r, j));
                }
                for (int c = 0; c < n; ++c) {
                    b[((c / NB) * blocks + j / KB) * NB * KB + Rhs::logical_offset(c % NB, j % KB)] = T(y(c, j));
                }
            }
            std::vector<Sum> partial(2 * span, Sum(99));
            auto             run = [&](int first, int length, int slot, bool init) {
                multiply(A(a.data() + first * MB), { blocks * ab, ab }, B(b.data() + first * NB), { blocks * bb, bb },
                                     Acc(partial.data() + slot * span), strides, m, n, length, init);
            };
            auto check = [&](int splits) {
                std::vector<Result> out(m * pitch, Result(123));
                finish(ReadAcc(partial.data()), strides, span * sizeof(Sum), splits, ReadOut{}, { 0, 0 },
                       Out(out.data()), { MB * pitch * sizeof(Result), pitch * sizeof(Result) }, m, n, 0, 0, nullptr);
                for (int r = 0; r < m; ++r) {
                    for (int c = 0; c < pitch; ++c) {
                        int expected = 0;
                        for (int j = 0; j < k; ++j) {
                            expected += x(r, j) * y(c, j);
                        }
                        ASSERT_EQ(float(out[r * pitch + c]), c < n ? expected : 123) << r << " " << c;
                    }
                }
            };
            run(0, k, 0, true);
            run(0, 0, 0, true);
            check(1);
            if (k > KB) {
                run(0, KB, 0, true);
                run(KB, k - KB, 1, true);
                check(2);
                run(KB, k - KB, 0, false);
                check(1);
            }
        }
    }

    template <int KH, int KW, class Conv, class Finish> static void Direct(Conv conv, Finish finish) {
        constexpr int n = NB - 3, taps = KH * KW;
        // The last tap ends exactly at a tile boundary, then one column past it.
        constexpr int edge = ((MB + KW - 2) / MB) * MB - (KW - 1);
        for (int width : { edge, edge + 1, MB }) {
            std::vector<Sum> acc(MB * NB, Sum(99));
            std::vector<int> ref(width * n);
            for (int k : { KB + 1, KB - 1 }) {
                const int      blocks = (k + KB - 1) / KB;
                const int      mc     = (width + KW - 2) / MB + 1;
                std::vector<T> a(KH * mc * blocks * MB * KB, T(0)), b(blocks * taps * NB * KB, T(0));
                for (int j = 0; j < k; ++j) {
                    for (int h = 0; h < KH; ++h) {
                        for (int u = 0; u < width + KW - 1; ++u) {
                            a[((h * mc + u / MB) * blocks + j / KB) * MB * KB + u % MB * KB + j % KB] =
                                T((u + j + h) % 5 - 2);
                        }
                    }
                    for (int t = 0; t < taps; ++t) {
                        for (int c = 0; c < n; ++c) {
                            b[((j / KB * taps + t) * NB + c) * KB + j % KB] = T((j + t + 2 * c) % 7 - 3);
                        }
                    }
                    for (int u = 0; u < width; ++u) {
                        for (int c = 0; c < n; ++c) {
                            for (int t = 0; t < taps; ++t) {
                                ref[u * n + c] += ((u + t % KW + j + t / KW) % 5 - 2) * ((j + t + 2 * c) % 7 - 3);
                            }
                        }
                    }
                }
                const T * feature = a.data();
#if defined(__linux__)
                // Numerical checks cannot observe speculative reads for discarded lanes.
                // Put the last complete input tile immediately before an inaccessible page.
                const long page = sysconf(_SC_PAGESIZE);
                ASSERT_GT(page, 0);
                const size_t bytes = a.size() * sizeof(T);
                const size_t span  = ((bytes + page - 1) / page) * page;
                auto *       base  = static_cast<char *>(
                    mmap(nullptr, span + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
                ASSERT_NE(base, MAP_FAILED);
                ASSERT_EQ(mprotect(base + span, page, PROT_NONE), 0);
                std::memcpy(base + span - bytes, a.data(), bytes);
                feature = reinterpret_cast<const T *>(base + span - bytes);
#endif
                conv(A(feature), { mc * blocks * ab, blocks * ab, ab }, B(b.data()),
                     { blocks * taps * bb, taps * bb, KW * bb, bb }, Acc(acc.data()), { cb, cb, cb }, 1, width, n, k,
                     k > KB);
#if defined(__linux__)
                ASSERT_EQ(munmap(base, span + page), 0);
#endif
            }
            std::vector<Result> out(width * n + 1, Result(123));
            finish(ReadAcc(acc.data()), { cb, cb }, 0, 1, ReadOut{}, { 0, 0 }, Out(out.data()),
                   { MB * n * sizeof(Result), n * sizeof(Result) }, width, n, 0, 0, nullptr);
            for (int i = 0; i < width * n; ++i) {
                ASSERT_EQ(float(out[i]), ref[i]) << i;
            }
            EXPECT_EQ(float(out.back()), 123);
        }
    }
};

template <class T, int MB, int KB, class Pack> void CheckDirectPack(Pack pack) {
    using Dst         = PackedPtr<T, Tile2D<MB, KB>>;
    constexpr int  ic = KB + 1, pixel = ic + 2, row = 5 * pixel + 3;
    std::vector<T> input(2 * row);
    for (int i = 0; i < 2 * row; ++i) {
        input[i] = T(i % 101);
    }
    T pad = T(-1);
    for (int left : { 0, MB + 2, 3 * MB }) {
        std::vector<T> out(3 * 3 * 2 * MB * KB + 1, T(77));
        pack(input.data(), Dst(out.data()), { 2, 5 }, { row, pixel }, { 0, 0 }, { 3, 3, 2 }, 1, left, ic, &pad);
        for (int h = 0; h < 3; ++h) {
            for (int w = 0; w < 3 * MB; ++w) {
                for (int c = 0; c < 2 * KB; ++c) {
                    int pos = (((h * 3 + w / MB) * 2 + c / KB) * MB + w % MB) * KB + c % KB;
                    T   val =
                        h && w >= left && w < left + 5 && c < ic ? input[(h - 1) * row + (w - left) * pixel + c] : pad;
                    ASSERT_EQ(float(out[pos]), float(val)) << left << " " << h << " " << w << " " << c;
                }
            }
        }
        EXPECT_EQ(float(out.back()), 77);
    }
}
}  // namespace mlir::speir::spekernel::test
