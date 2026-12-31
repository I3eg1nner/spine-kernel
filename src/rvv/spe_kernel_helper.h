// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_common_inner.h"
#include "spe_kernel_common_inner_v2.h"

namespace mlir::speir::spekernel::rvv {

GET_OP_DECL_MEMCPY;
GET_OP_DECL_FILL_N;
GET_OP_DECL_MEMCPY2D;

GET_OP_DECL_PERMUTE;

GET_OP_DECL_IM2COL;

GET_OP_DECL_REPACK;

// V2 kernel factories.
GET_OP_DECL_MMT4D_V2;
GET_OP_DECL_MMT4D_ADD_V2;
GET_OP_DECL_PACK_V2;
GET_OP_DECL_PACK_SLIDE_V2;
GET_OP_DECL_IM2COL_PACK_2D_V2;

}  // namespace mlir::speir::spekernel::rvv
