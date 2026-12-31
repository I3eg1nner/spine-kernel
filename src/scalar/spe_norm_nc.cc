// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "common/spe_norm.h"
#include "spe_kernel_cxx.h"
#include <cassert>
#include <type_traits>

namespace mlir::speir::spekernel::scalar {
namespace {
using namespace norm_detail;

// Address traversal is independent of the exact tensor narrowing sequence.
template <NormKind kind, typename InT>
inline float NormalizeValue(float value, const NormStatistics & statistics, float gamma, float beta, bool has_beta) {
    using Policy = NormPolicy<kind, InT>;
    if constexpr (Policy::center_value) {
        value -= statistics.mean;
    }
    value *= statistics.normalizer;
    if constexpr (Policy::round_normalized) {
        value = float(InT(value));
    }
    value *= gamma;
    if (has_beta) {
        value += beta;
    }
    return value;
}

template <typename T> float LoadChannel(const int8_t * base, int64_t index, int64_t stride) {
    return float(*reinterpret_cast<const T *>(base + index * stride));
}

template <NormKind kind, typename InT, typename OutT> void RunNorm(const NormArgs & args) {
    using Policy = NormPolicy<kind, InT>;
    if (args.n <= 0 || args.c <= 0) {
        return;
    }
    const auto * gamma    = static_cast<const OutT *>(args.gamma);
    const auto * beta     = static_cast<const OutT *>(args.beta);
    const auto * skip     = static_cast<const InT *>(args.skip);
    const auto * pre_bias = static_cast<const InT *>(args.pre_bias);
    auto *       residual = static_cast<InT *>(args.residual);
    for (int64_t row = 0; row < args.n; ++row) {
        const auto * input  = args.input.Row(row);
        auto *       output = args.output.Row(row);
        const auto   value  = [&](int64_t index) {
            float v = LoadChannel<InT>(input, index, args.input.channel_stride);
            if constexpr (Policy::skip_input) {
                if (skip) {
                    v += float(skip[row * args.c + index]);
                }
                if (pre_bias) {
                    v += float(pre_bias[index]);
                }
            }
            return v;
        };
        float sum = 0.f, square = 0.f;
        for (int64_t i = 0; i < args.c; ++i) {
            const float v = value(i);
            if constexpr (kind == NormKind::kLayer) {
                sum += v;
                square = std::fma(v, v, square);
            } else {
                square += v * v;
            }
        }
        const float mean       = Policy::Mean(sum, args.c);
        const auto  statistics = Policy::Statistics(mean, square, args.c, args.epsilon);
        if constexpr (kind == NormKind::kSimplified || kind == NormKind::kSkipSimplified) {
            if (args.inverse) {
                args.inverse[row] = statistics.normalizer;
            }
        }
        if constexpr (Policy::skip_input) {
            if (args.mean) {
                args.mean[row] = 0.f;
            }
        }
        for (int64_t i = 0; i < args.c; ++i) {
            float v = value(i);
            if constexpr (Policy::skip_input) {
                if (residual) {
                    residual[row * args.c + i] = InT(v);
                }
            }
            v = NormalizeValue<kind, InT>(v, statistics, float(gamma[i]), beta ? float(beta[i]) : 0.f, beta != nullptr);
            *reinterpret_cast<OutT *>(output + i * args.output.channel_stride) = OutT(v);
        }
    }
}
}  // namespace

template <typename in_type>
void spe_layernorm_nc(void *  in,
                      int64_t in_offset,
                      int64_t in_row_stride,
                      int64_t in_chan_stride,
                      void *  gamma,
                      int64_t gamma_offset,
                      void *  beta,
                      int64_t beta_offset,
                      void *  out,
                      int64_t out_offset,
                      int64_t out_row_stride,
                      int64_t out_chan_stride,
                      int64_t n,
                      int64_t c,
                      float   epsilon,
                      void *  workspace) {
    (void) workspace;
    static_assert(std::is_same_v<in_type, float> || std::is_same_v<in_type, _spe_fp16_>);
    assert(n > 0 && c > 0);
    assert(epsilon >= 0.f);
    assert(in_chan_stride > 0 && out_chan_stride > 0);
    NormArgs args{
        { in,  in_offset,  in_row_stride,  in_chan_stride  },
        { out, out_offset, out_row_stride, out_chan_stride },
        gamma,
        n,
        c,
        epsilon
    };
    args.gamma = static_cast<const int8_t *>(gamma) + gamma_offset;
    args.beta  = beta ? static_cast<const int8_t *>(beta) + beta_offset : nullptr;
    RunNorm<NormKind::kLayer, in_type, in_type>(args);
}

template <typename InT, typename OutT>
void spe_rms_norm_nc(void *  in,
                     int64_t in_offset,
                     int64_t in_row_stride,
                     int64_t in_chan_stride,
                     void *  gamma,
                     void *  out,
                     int64_t out_offset,
                     int64_t out_row_stride,
                     int64_t out_chan_stride,
                     int64_t n,
                     int64_t c,
                     float   epsilon) {
    NormArgs args{
        { in,  in_offset,  in_row_stride,  in_chan_stride  },
        { out, out_offset, out_row_stride, out_chan_stride },
        gamma,
        n,
        c,
        epsilon
    };
    RunNorm<NormKind::kRms, InT, OutT>(args);
}

template <typename InT, typename OutT>
void spe_simplified_layer_norm_nc(void *  in,
                                  int64_t in_offset,
                                  int64_t in_row_stride,
                                  int64_t in_chan_stride,
                                  void *  gamma,
                                  void *  out,
                                  int64_t out_offset,
                                  int64_t out_row_stride,
                                  int64_t out_chan_stride,
                                  float * inverse,
                                  int64_t n,
                                  int64_t c,
                                  float   epsilon) {
    NormArgs args{
        { in,  in_offset,  in_row_stride,  in_chan_stride  },
        { out, out_offset, out_row_stride, out_chan_stride },
        gamma,
        n,
        c,
        epsilon
    };
    args.inverse = inverse;
    RunNorm<NormKind::kSimplified, InT, OutT>(args);
}

template <typename InT, typename OutT>
void spe_skip_simplified_layer_norm_nc(void *  in,
                                       int64_t in_offset,
                                       int64_t in_row_stride,
                                       int64_t in_chan_stride,
                                       void *  gamma,
                                       void *  skip,
                                       void *  pre_bias,
                                       void *  out,
                                       int64_t out_offset,
                                       int64_t out_row_stride,
                                       int64_t out_chan_stride,
                                       void *  residual,
                                       float * mean,
                                       float * inverse,
                                       int64_t n,
                                       int64_t c,
                                       float   epsilon) {
    NormArgs args{
        { in,  in_offset,  in_row_stride,  in_chan_stride  },
        { out, out_offset, out_row_stride, out_chan_stride },
        gamma,
        n,
        c,
        epsilon
    };
    args.inverse  = inverse;
    args.skip     = skip;
    args.pre_bias = pre_bias;
    args.residual = residual;
    args.mean     = mean;
    RunNorm<NormKind::kSkipSimplified, InT, OutT>(args);
}

#define INSTANTIATE_NORM_PAIR(InT, OutT)                                                                              \
    template void spe_rms_norm_nc<InT, OutT>(void *, int64_t, int64_t, int64_t, void *, void *, int64_t, int64_t,     \
                                             int64_t, int64_t, int64_t, float);                                       \
    template void spe_simplified_layer_norm_nc<InT, OutT>(void *, int64_t, int64_t, int64_t, void *, void *, int64_t, \
                                                          int64_t, int64_t, float *, int64_t, int64_t, float);        \
    template void spe_skip_simplified_layer_norm_nc<InT, OutT>(void *, int64_t, int64_t, int64_t, void *, void *,     \
                                                               void *, void *, int64_t, int64_t, int64_t, void *,     \
                                                               float *, float *, int64_t, int64_t, float);

INSTANTIATE_NORM_PAIR(float, float)
INSTANTIATE_NORM_PAIR(float, _spe_fp16_)
INSTANTIATE_NORM_PAIR(_spe_fp16_, float)
INSTANTIATE_NORM_PAIR(_spe_fp16_, _spe_fp16_)

#undef INSTANTIATE_NORM_PAIR

#define INSTANTIATE_NORM_TYPE(T)                                                                                   \
    template void spe_layernorm_nc<T>(void *, int64_t, int64_t, int64_t, void *, int64_t, void *, int64_t, void *, \
                                      int64_t, int64_t, int64_t, int64_t, int64_t, float, void *);

INSTANTIATE_NORM_TYPE(float)
INSTANTIATE_NORM_TYPE(_spe_fp16_)

#undef INSTANTIATE_NORM_TYPE

}  // namespace mlir::speir::spekernel::scalar
