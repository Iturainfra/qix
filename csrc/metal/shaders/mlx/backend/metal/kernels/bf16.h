// Vendored from ml-explore/mlx mlx/backend/metal/kernels/bf16.h at e3bfb83227c593f289824ee011d1e13e1f44ceb7 (v0.33.0), MIT License: csrc/metal/shaders/mlx/LICENSE.
// Copyright © 2023 Apple Inc.

#pragma once

#include <metal_stdlib>

using namespace metal;

typedef bfloat bfloat16_t;
inline uint16_t bfloat16_to_uint16(const bfloat16_t x) {
  return as_type<uint16_t>(x);
}

inline bfloat16_t uint16_to_bfloat16(const uint16_t x) {
  return as_type<bfloat16_t>(x);
}
