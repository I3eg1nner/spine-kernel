// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "../../include/kchunk_test.h"

#include <riscv_vector.h>

namespace mlir::speir::spekernel::test {

TEST(KChunkIme1, I8) {
    if (__riscv_vlenb() != 32) {
        GTEST_SKIP();
    }
    using C     = KChunk<int8_t, 8, 16, 8, TileLayout<R<2>, C<4>, R<4>, C<4>>>;
    auto finish = ime1::spe_dense_epilogue_finalize<C::ReadAcc, C::Out, EPILOGUE_TYPE_NONE>;
    C::Matrix(ime1::spe_mmt4d_kchunk_acc<C::A, C::B, C::Acc>, finish);
    C::Direct<3, 3>(ime1::spe_direct_conv2d_kchunk_acc<C::A, C::B, C::Acc, 3, 3, 1, 1>, finish);
    C::Direct<1, 3>(ime1::spe_direct_conv2d_kchunk_acc<C::A, C::B, C::Acc, 1, 3, 1, 1>, finish);
    C::Direct<1, 5>(ime1::spe_direct_conv2d_kchunk_acc<C::A, C::B, C::Acc, 1, 5, 1, 1>, finish);
    C::Direct<1, 7>(ime1::spe_direct_conv2d_kchunk_acc<C::A, C::B, C::Acc, 1, 7, 1, 1>, finish);
    C::Direct<1, 11>(ime1::spe_direct_conv2d_kchunk_acc<C::A, C::B, C::Acc, 1, 11, 1, 1>, finish);
}
}  // namespace mlir::speir::spekernel::test
