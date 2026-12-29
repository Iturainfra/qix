// Vendored from ml-explore/mlx mlx/backend/metal/kernels/logging.h at e3bfb83227c593f289824ee011d1e13e1f44ceb7 (v0.33.0), MIT License: csrc/metal/shaders/mlx/LICENSE.
// Copyright © 2025 Apple Inc.

#pragma once

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 320)
#include <metal_logging>

namespace mlx {
using os_log = metal::os_log;
} // namespace mlx

#else

namespace mlx {
struct os_log {
  constexpr os_log(constant char*, constant char*) constant {}

  template <typename... Args>
  void log_debug(constant char*, Args...) const thread {}

  template <typename... Args>
  void log_debug(constant char*, Args...) const constant {}
};
} // namespace mlx

#endif