// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "../../include/kchunk_test.h"

namespace mlir::speir::spekernel::test {

TEST(KChunkRvv, F32) {
    using C     = KChunk<float, 8, 16, 8, Tile2D<8, 16>, Tile2D_T<16, 8>>;
    auto finish = rvv::spe_dense_epilogue_finalize<C::ReadAcc, C::Out, EPILOGUE_TYPE_NONE>;
    C::Matrix(rvv::spe_mmt4d_kchunk_acc<C::A, C::B, C::Acc>, finish);
}

TEST(KChunkRvv, F32Wide) {
    using C     = KChunk<float, 8, 32, 8, Tile2D<8, 32>, Tile2D_T<32, 8>>;
    auto finish = rvv::spe_dense_epilogue_finalize<C::ReadAcc, C::Out, EPILOGUE_TYPE_NONE>;
    C::Matrix(rvv::spe_mmt4d_kchunk_acc<C::A, C::B, C::Acc>, finish);
}

TEST(KChunkRvv, F16) {
    using C     = KChunk<_spe_fp16_, 8, 16, 8, Tile2D<8, 16>, Tile2D_T<16, 8>>;
    auto finish = rvv::spe_dense_epilogue_finalize<C::ReadAcc, C::Out, EPILOGUE_TYPE_NONE>;
    C::Matrix(rvv::spe_mmt4d_kchunk_acc<C::A, C::B, C::Acc>, finish);
}
}  // namespace mlir::speir::spekernel::test
