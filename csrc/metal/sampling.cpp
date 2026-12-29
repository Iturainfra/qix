// Sampling and the in-flight token fix-up. Each function encodes one dispatch.
#include <algorithm>
#include <stdexcept>
#include <string>

#include "csrc/metal/ops.h"

namespace tnd::metal {
namespace {

constexpr const char *kFile = "sampling.metal";
constexpr size_t kBins = 64;  // the histogram width in sampling.metal

// Parts of a row for sample_greedy: more than any Apple GPU has cores (80 on an M3 Ultra), so one row
// fills the GPU. Other values are UNMEASURED.
constexpr int kArgmaxParts = 128;

size_t round16(size_t bytes) { return (bytes + 15) / 16 * 16; }

}  // namespace

void resolve_in_flight_tokens(MetalContext &ctx, Stream &s, Buffer ids, Buffer source, int n, Buffer last_token) {
  if (n < 0) throw std::invalid_argument("resolve_in_flight_tokens: n " + std::to_string(n) + " is negative");
  if (n == 0) return;
  const Pipeline p = ctx.pipeline(kFile, "resolve_in_flight");
  s.set_pipeline(p);
  s.set_buffer(ids, 0);
  s.set_buffer(source, 1);
  s.set_buffer(last_token, 2);
  s.dispatch_threads({static_cast<size_t>(n)}, {std::min(p.max_threads, static_cast<size_t>(n))});
}

void sample(MetalContext &ctx, Stream &s, DType dt, Buffer logits, int n, int vocab, Buffer rows, Buffer mask,
            Buffer tokens, Buffer last_token) {
  if (dt != DType::kF16 && dt != DType::kBF16)
    throw std::invalid_argument("sample: logits dtype " + std::to_string(static_cast<int>(dt)) +
                                " is not f16 or bf16");
  // Token counts are summed as float, exact up to 2^24.
  if (n < 0 || vocab <= 0 || vocab > (1 << 24))
    throw std::invalid_argument("sample: logits shape [" + std::to_string(n) + ", " + std::to_string(vocab) + "]");
  if (!rows || !tokens || !last_token) throw std::invalid_argument("sample: rows, tokens or last_token is empty");
  if (n == 0) return;
  const Pipeline p = ctx.pipeline(kFile, dt == DType::kBF16 ? "sample_bf16" : "sample_f16");
  const size_t simd = p.simd_width;
  const size_t threads = std::min(p.max_threads, size_t{1024}) / simd * simd;
  const struct {
    uint32_t vocab;
    uint32_t has_mask;
  } params{static_cast<uint32_t>(vocab), mask ? 1u : 0u};
  s.set_pipeline(p);
  s.set_buffer(logits, 0);
  s.set_buffer(rows, 1);
  s.set_buffer(mask ? mask : logits, 2);  // unread without a mask, but the slot must be bound
  s.set_buffer(tokens, 3);
  s.set_buffer(last_token, 4);
  s.set_bytes(&params, sizeof params, 5);
  s.set_threadgroup_memory(round16(threads * sizeof(float)), 0);
  s.set_threadgroup_memory(round16(threads * sizeof(uint32_t)), 1);
  s.set_threadgroup_memory(round16(threads / simd * kBins * sizeof(float)), 2);
  s.dispatch_threadgroups({static_cast<size_t>(n)}, {threads});
}

size_t argmax_scratch_bytes(int n) { return static_cast<size_t>(std::max(n, 1)) * kArgmaxParts * 8; }

void sample_greedy(MetalContext &ctx, Stream &s, DType dt, Buffer logits, int n, int vocab, int store, Buffer scratch,
                   Buffer tokens, Buffer last_token) {
  if (dt != DType::kF16 && dt != DType::kBF16)
    throw std::invalid_argument("sample_greedy: logits dtype " + std::to_string(static_cast<int>(dt)));
  if (n < 0 || vocab <= 0 || store < 0)
    throw std::invalid_argument("sample_greedy: logits shape [" + std::to_string(n) + ", " + std::to_string(vocab) +
                                "], store " + std::to_string(store));
  if (n == 0) return;
  if (!logits || !scratch || !tokens || !last_token) throw std::invalid_argument("sample_greedy: an empty buffer");
  const struct {
    uint32_t vocab, parts;
    int32_t store;
  } params{static_cast<uint32_t>(vocab), kArgmaxParts, store};
  const Pipeline part = ctx.pipeline(kFile, dt == DType::kBF16 ? "argmax_part_bf16" : "argmax_part_f16");
  const size_t threads = std::min<size_t>(part.max_threads, 128);
  s.set_pipeline(part);
  s.set_buffer(logits, 0);
  s.set_buffer(scratch, 1);
  s.set_bytes(&params, sizeof params, 2);
  s.set_threadgroup_memory(round16(threads * 4), 0);
  s.set_threadgroup_memory(round16(threads * 4), 1);
  s.dispatch_threadgroups({kArgmaxParts, static_cast<size_t>(n)}, {threads});
  s.barrier();
  const Pipeline pick = ctx.pipeline(kFile, "argmax_pick");
  s.set_pipeline(pick);
  s.set_buffer(scratch, 0);
  s.set_buffer(tokens, 1);
  s.set_bytes(&params, sizeof params, 2);
  s.set_buffer(last_token, 3);
  s.dispatch_threads({static_cast<size_t>(n)}, {std::min(pick.max_threads, static_cast<size_t>(n))});
}

}  // namespace tnd::metal
