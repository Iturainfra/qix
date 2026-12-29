#pragma once
// Extension: the Gated DeltaNet mixer (Qwen3.5, 3.6 and 3.8). Same rules as ops.h.
#include "csrc/metal/ops.h"

namespace tnd::metal {

struct GatedDeltaLayer {
  QuantMatrix in_qkv, in_z, in_a, in_b, out;
  Buffer conv_weight, a_log, dt_bias, norm_weight;
  DType conv_dtype = DType::kBF16, a_log_dtype = DType::kBF16, dt_bias_dtype = DType::kBF16, norm_dtype = DType::kBF16;
  int key_heads = 0, value_heads = 0, key_dim = 0, value_dim = 0, conv_kernel = 0;
  float eps = 0;
};

// One request's memory in one layer, instead of keys and values: the last conv_kernel - 1 inputs of the
// convolution, and one [key_dim, value_dim] float matrix per value head. `base` holds [slots, state_bytes].
size_t gated_delta_state_bytes(const GatedDeltaLayer &l, DType dt);
size_t gated_delta_scratch_bytes(const GatedDeltaLayer &l, int max_tokens, DType dt);

struct RecurrentBatch {
  Buffer query_start;  // int32 [rows + 1], as PagedBatch
  Buffer slots;        // int32 [rows]: the row's state slot; -1 = start from zero and keep nothing
  Buffer fresh;        // int32 [rows]: 1 = the row starts at position 0, so its state is zero first
  int rows = 0;
  int tokens = 0;
};
// out[tokens, hidden] from x[tokens, hidden]; each row's state moves forward by its tokens, in order.
// A row split over several steps gives the same result as one step. out does not alias x.
void gated_delta(MetalContext &ctx, Stream &s, DType dt, Buffer x, const RecurrentBatch &b, const GatedDeltaLayer &l,
                 Buffer states, Buffer scratch, Buffer out);

}  // namespace tnd::metal
