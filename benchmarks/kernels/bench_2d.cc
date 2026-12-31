// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_cxx.h"
#include <benchmark/benchmark.h>
#include <vector>

namespace {
using namespace mlir::speir::spekernel;

// Resolve the exact backend at registration. Allocate all operands and
// scratch before timing, including padding for independent row pitches.
template <auto kernel, class Invoke> void Measure(benchmark::State & state, Invoke invoke) {
    for (auto _ : state) {
        invoke(kernel);
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * state.range(0) * state.range(1));
}

template <auto kernel, class Invoke> void Register(const char * name, Invoke invoke) {
    benchmark::RegisterBenchmark(name,
                                 [invoke](benchmark::State & state) {
                                     const int64_t      rows = state.range(0), cols = state.range(1);
                                     const int64_t      ip = cols + state.range(2), op = cols + 2 * state.range(2);
                                     std::vector<float> input(rows * ip), output(rows * op), gamma(cols, 1.f),
                                         skip(rows * cols, .25f);
                                     std::vector<int8_t>     q(rows * ip, 7), r(rows * op);
                                     std::vector<_spe_fp16_> half(rows * op);
                                     std::vector<float> scratch(std::max(SoftmaxWorkspaceElements(true, cols, rows),
                                                                         SoftmaxWorkspaceElements(false, rows, cols)));
                                     for (size_t i = 0; i < input.size(); ++i) {
                                         input[i] = float(int(i % 31) - 15) * .125f;
                                     }
                                     Measure<kernel>(state, [&](auto fn) {
                                         invoke(fn, rows, cols, ip, op, input.data(), output.data(), gamma.data(),
                                                skip.data(), q.data(), r.data(), half.data(), scratch.data());
                                     });
                                 })
        ->Args({ 1, 128, 0 })
        ->Args({ 17, 131, 5 })
        ->Args({ 32, 1024, 0 })
        ->ArgNames({ "rows", "cols", "padding" });
}

#define BENCH_2D(ns, function, call, ...)                                                                             \
    Register<&ns::function<__VA_ARGS__>>(                                                                             \
        #ns "/" #function, [](auto fn, int64_t n, int64_t c, int64_t ip, int64_t op, float * x, float * y, float * g, \
                              float * skip, int8_t * q, int8_t * r, _spe_fp16_ * half, float * scratch) { fn call; })

#define REGISTER_2D(ns)                                                                                                \
    BENCH_2D(ns, spe_unary_2d, (x, 0, ip * 4, y, 0, op * 4, n, c, nullptr), float, float, spe_unary_op::Relu);         \
    BENCH_2D(ns, spe_binary_2d, (x, 0, ip * 4, g, 0, c * 4, y, 0, op * 4, n, c, 1, c), float, float, float,            \
             spe_binary_op::ADD);                                                                                      \
    BENCH_2D(ns, spe_unary_2d_quantize, (q, 0, ip, r, 0, op, n, c, nullptr, .125f, 0, .25f, 0), int8_t, int8_t,        \
             spe_unary_op::Relu);                                                                                      \
    BENCH_2D(ns, spe_binary_2d_quantize, (q, 0, ip, q, 0, ip, r, 0, op, n, c, n, c, .125f, 0, .125f, 0, .25f, 0),      \
             int8_t, int8_t, int8_t, spe_binary_op::ADD);                                                              \
    BENCH_2D(ns, spe_cast_2d, (x, 0, ip * 4, half, 0, op * 2, n, c), float, _spe_fp16_);                               \
    BENCH_2D(ns, spe_clip_2d, (x, 0, ip * 4, y, 0, op * 4, n, c, -1.f, 1.f), float);                                   \
    BENCH_2D(ns, spe_quantize_2d, (x, 0, ip * 4, r, 0, op, n, c, .125f, 0), float, int8_t);                            \
    BENCH_2D(ns, spe_dequantize_2d, (q, 0, ip, y, 0, op * 4, n, c, .125f, 0), int8_t, float);                          \
    BENCH_2D(ns, spe_requantize_2d, (q, 0, ip, r, 0, op, n, c, .125f, 0, .25f, 0), int8_t, int8_t);                    \
    BENCH_2D(ns, spe_softmax_nc, (x, 0, { ip * 4, 4 }, y, 0, { op * 4, 4 }, c, n, scratch), float);                    \
    BENCH_2D(ns, spe_softmax_cn, (x, 0, { ip * 4, 4 }, y, 0, { op * 4, 4 }, n, c, scratch), float);                    \
    BENCH_2D(ns, spe_layernorm_nc, (x, 0, ip * 4, 4, g, 0, nullptr, 0, y, 0, op * 4, 4, n, c, 1e-5f, nullptr), float); \
    BENCH_2D(ns, spe_rms_norm_nc, (x, 0, ip * 4, 4, g, y, 0, op * 4, 4, n, c, 1e-5f), float, float);                   \
    BENCH_2D(ns, spe_simplified_layer_norm_nc, (x, 0, ip * 4, 4, g, y, 0, op * 4, 4, nullptr, n, c, 1e-5f), float,     \
             float);                                                                                                   \
    BENCH_2D(ns, spe_skip_simplified_layer_norm_nc,                                                                    \
             (x, 0, ip * 4, 4, g, skip, nullptr, y, 0, op * 4, 4, nullptr, nullptr, nullptr, n, c, 1e-5f), float,      \
             float)

[[maybe_unused]] const bool registered = [] {
#ifdef BENCH_REGISTER_SCALAR
    REGISTER_2D(scalar);
#endif
#ifdef BENCH_REGISTER_RVV
    REGISTER_2D(rvv);
#endif
    return true;
}();
#undef REGISTER_2D
#undef BENCH_2D
}  // namespace
