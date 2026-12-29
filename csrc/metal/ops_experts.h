#pragma once
// Extension: a mixture-of-experts feed-forward. Same rules as ops.h.
#include "csrc/metal/ops.h"

namespace tnd::metal {

// One projection of every expert, quantized: weight [experts, rows, packed cols], scales
// [experts, rows, groups], biases the same for affine and empty for MXFP4, bias [experts, rows] or empty.
struct ExpertMatrix {
  QuantMatrix all;    // rows and cols are ONE expert's; the buffers start at expert 0
  int experts = 0;
  Buffer bias;        // the additive bias; empty = none
  DType bias_dtype = DType::kBF16;
};

struct ExpertLayer {
  QuantMatrix router;  // [experts, hidden], with its own `bias`
  ExpertMatrix gate, up, down;
  int per_token = 0;
  float swiglu_limit = 0;
};

size_t expert_scratch_bytes(const ExpertLayer &l, int max_tokens, DType dt);
// out[n, hidden] = sum over the top `per_token` experts of softmax(router(x))[e] * expert_e(x).
// The softmax runs over the chosen experts only, in float. out does not alias x.
void expert_ffn(MetalContext &ctx, Stream &s, DType dt, Buffer x, int n, const ExpertLayer &l, Buffer scratch, Buffer out);

}  // namespace tnd::metal
