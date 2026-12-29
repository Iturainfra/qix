// Vendored from ml-explore/mlx mlx/backend/metal/kernels/steel/defines.h at e3bfb83227c593f289824ee011d1e13e1f44ceb7 (v0.33.0), MIT License: csrc/metal/shaders/mlx/LICENSE.
// Copyright © 2024 Apple Inc.

#pragma once

#define STEEL_CONST static constant constexpr const
#define STEEL_PRAGMA_UNROLL _Pragma("clang loop unroll(full)")
#define STEEL_PRAGMA_NO_UNROLL _Pragma("clang loop unroll(disable)")
