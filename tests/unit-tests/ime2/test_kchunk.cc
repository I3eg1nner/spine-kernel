// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "../../include/kchunk_test.h"

#include <riscv_vector.h>

namespace mlir::speir::spekernel::test {

TEST(KChunkIme2, I8Wide) {
    if (__riscv_vlenb() != 128) {
        GTEST_SKIP();
    }
    using C     = KChunk<int8_t, 16, 32, 16, TileLayout<R<2>, C<4>, R<8>, C<8>>>;
    auto finish = ime2::spe_dense_epilogue_finalize<C::ReadAcc, C::Out, EPILOGUE_TYPE_NONE>;
    C::Matrix(ime2::spe_mmt4d_kchunk_acc<C::A, C::B, C::Acc>, finish);
    C::Direct<3, 3>(ime2::spe_direct_conv2d_kchunk_acc<C::A, C::B, C::Acc, 3, 3, 1, 1>, finish);
    C::Direct<1, 3>(ime2::spe_direct_conv2d_kchunk_acc<C::A, C::B, C::Acc, 1, 3, 1, 1>, finish);
    C::Direct<1, 5>(ime2::spe_direct_conv2d_kchunk_acc<C::A, C::B, C::Acc, 1, 5, 1, 1>, finish);
    C::Direct<1, 7>(ime2::spe_direct_conv2d_kchunk_acc<C::A, C::B, C::Acc, 1, 7, 1, 1>, finish);
    C::Direct<1, 11>(ime2::spe_direct_conv2d_kchunk_acc<C::A, C::B, C::Acc, 1, 11, 1, 1>, finish);
}

TEST(KChunkIme2, F16Direct) {
    if (__riscv_vlenb() != 128) {
        GTEST_SKIP();
    }
    using C     = KChunk<_spe_fp16_, 16, 32, 8, TileLayout<R<2>, C<4>, R<8>, C<8>>>;
    auto finish = ime2::spe_dense_epilogue_finalize<C::ReadAcc, C::Out, EPILOGUE_TYPE_NONE>;
    C::Matrix(ime2::spe_mmt4d_kchunk_acc<C::A, C::B, C::Acc>, finish);
    C::Direct<3, 3>(ime2::spe_direct_conv2d_kchunk_acc<C::A, C::B, C::Acc, 3, 3, 1, 1>, finish);
}

TEST(KChunkIme2, DirectRows) {
    if (__riscv_vlenb() != 128) {
        GTEST_SKIP();
    }
    CheckDirectPack<_spe_fp16_, 16, 8>(ime2::spe_direct_conv2d_pack<PackedPtr<_spe_fp16_, Tile2D<16, 8>>>);
    CheckDirectPack<int8_t, 16, 16>(ime2::spe_direct_conv2d_pack<PackedPtr<int8_t, Tile2D<16, 16>>>);
}
}  // namespace mlir::speir::spekernel::test
