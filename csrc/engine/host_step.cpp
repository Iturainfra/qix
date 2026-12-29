#include "csrc/engine/host_step.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace tnd::engine {
namespace {

constexpr int32_t kBlockSize = 16;  // tokens per KV block, as python/tnd/kv_cache.py
// The chunk mlx-lm prefills by default (mlx_lm/generate.py, prefill_step_size). Other sizes are UNMEASURED.
constexpr int32_t kPrefillChunk = 2048;
// One row per this many tokens of pool. UNMEASURED: no concurrency run exists yet.
constexpr uint64_t kPoolTokensPerRow = 2048;

float load_half(uint16_t u, bool bf16) {
  if (bf16) {
    const uint32_t b = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
  }
  _Float16 h;
  std::memcpy(&h, &u, 2);
  return static_cast<float>(h);
}

uint16_t store_half(float f, bool bf16) {
  uint16_t u;
  if (bf16) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    u = static_cast<uint16_t>(b >> 16);
  } else {
    const _Float16 h = static_cast<_Float16>(f);
    std::memcpy(&u, &h, 2);
  }
  return u;
}

std::string gib(uint64_t bytes) { return std::to_string(bytes / 1048576) + " MiB"; }

}  // namespace

ExecutorLimits plan_memory(const MemoryAsk &a, const ExecutorOptions &opt) {
  if (a.kv_token_bytes == 0) throw std::runtime_error("the model has no attention layer, so no KV block to plan");
  if (a.weights >= a.budget)
    throw std::runtime_error("the weights hold " + gib(a.weights) + " and this machine's GPU can use " + gib(a.budget));
  const uint64_t B = kBlockSize, block_bytes = a.kv_token_bytes * B;
  const int32_t want_seq = opt.max_seq_len > 0 ? std::min(opt.max_seq_len, a.context) : a.context;
  const uint64_t seq_blocks = (static_cast<uint64_t>(want_seq) + B - 1) / B;
  const uint64_t free_bytes = (a.budget - a.weights) / 2;
  const uint64_t pool_cap = a.max_buffer / block_bytes;  // the pool is one allocation
  uint64_t blocks = 0, rows = 0;
  if (opt.max_rows > 0) {
    rows = static_cast<uint64_t>(opt.max_rows);
    const uint64_t states = rows * a.row_bytes;
    if (states >= free_bytes)
      throw std::runtime_error(std::to_string(rows) + " rows of state hold " + gib(states) + ", more than the " +
                               gib(free_bytes) + " the pool and the states may use");
    blocks = std::min({seq_blocks * rows, (free_bytes - states) / block_bytes, pool_cap});
  } else {
    // A row's state is charged to the pool tokens that bring the row: kPoolTokensPerRow / B blocks.
    const uint64_t per_block = block_bytes + a.row_bytes * B / kPoolTokensPerRow;
    blocks = std::min({seq_blocks, free_bytes / per_block, pool_cap});
    rows = std::max<uint64_t>(1, blocks * B / kPoolTokensPerRow);
    if (blocks * block_bytes + rows * a.row_bytes > free_bytes)  // the one row the floor adds
      blocks = a.row_bytes < free_bytes ? std::min(blocks, (free_bytes - a.row_bytes) / block_bytes) : 0;
  }
  if (blocks == 0)
    throw std::runtime_error("no room for one KV block of " + std::to_string(block_bytes) + " bytes beside " +
                             std::to_string(rows) + " rows of " + std::to_string(a.row_bytes) + " state bytes");
  ExecutorLimits l;
  l.block_size = kBlockSize;
  l.num_blocks = static_cast<int32_t>(std::min<uint64_t>(blocks, INT32_MAX));
  l.max_seq_len = static_cast<int32_t>(std::min<uint64_t>(want_seq, blocks * B));
  l.max_rows = static_cast<int32_t>(std::min<uint64_t>(rows, INT32_MAX));
  l.max_tokens_per_step =
      std::max(l.max_rows, opt.max_tokens_per_step > 0 ? opt.max_tokens_per_step : std::min(kPrefillChunk, l.max_seq_len));
  l.weight_bytes = a.weights;
  l.kv_pool_bytes = static_cast<uint64_t>(l.num_blocks) * block_bytes;
  l.state_bytes = rows * a.row_bytes;
  l.request_slots = a.row_bytes > 0;
  // A prefix hit would have to restore a recurrent state at the hit's last block; nothing saves one yet.
  l.prefix_caching = a.row_bytes == 0;
  return l;
}

SampleSettings sample_settings(const tnd::server::ServerSamplingParams &step, const tnd::server::RowSampling *rows,
                               int i, uint64_t req_id, uint64_t unseeded) {
  SampleSettings r;
  r.temperature = rows && rows->temperature ? rows->temperature[i] : step.temperature;
  r.top_p = rows && rows->top_p ? rows->top_p[i] : step.top_p;
  r.min_p = rows && rows->min_p ? rows->min_p[i] : step.min_p;
  r.top_k = std::max(0, rows && rows->top_k ? rows->top_k[i] : static_cast<int32_t>(step.top_k));
  const int64_t seed = rows && rows->seeds ? rows->seeds[i] : step.seed;
  r.seed = seed >= 0 ? static_cast<uint64_t>(seed) : unseeded ^ (req_id * 0x9E3779B97F4A7C15ull);
  return r;
}

bool copy_token_masks(const Batch &b, int words, int tokenizer_words, uint32_t *out) {
  if (b.num_grammar_rows == 0 || !b.logit_bitmasks) return false;
  const int have = std::min(words, tokenizer_words);
  for (int i = 0; i < b.num_reqs; ++i) {
    const uint32_t *src = b.logit_bitmasks + static_cast<size_t>(i) * tokenizer_words;
    const bool open = std::all_of(src, src + tokenizer_words, [](uint32_t w) { return w == 0xFFFFFFFFu; });
    std::memcpy(out, src, static_cast<size_t>(have) * 4);
    std::fill(out + have, out + words, open ? 0xFFFFFFFFu : 0u);
    out += words;
  }
  return true;
}

void PenaltyBook::seed(const tnd::server::RowSampling &r) {
  for (int j = 0; j < r.n_seeds; ++j) {
    History h;
    for (int k = r.seed_offsets[j]; k < r.seed_offsets[j + 1]; ++k) {
      if (k - r.seed_offsets[j] < r.seed_prompt_len[j]) h.prompt.insert(r.seed_tokens[k]);
      else ++h.outputs[r.seed_tokens[k]];
    }
    slots_[r.seed_slot[j]] = std::move(h);
  }
}

void PenaltyBook::apply(const tnd::server::RowSampling &r, int rows, uint16_t *logits, int vocab, bool bf16) const {
  for (int i = 0; i < rows; ++i) {
    if (r.penalty_slot[i] < 0) continue;
    const auto it = slots_.find(r.penalty_slot[i]);
    if (it == slots_.end()) continue;
    const History &h = it->second;
    uint16_t *row = logits + static_cast<size_t>(i) * vocab;
    auto penalise = [&](int32_t token, int count) {
      if (token < 0 || token >= vocab) return;
      float v = load_half(row[token], bf16);
      const float rep = r.repetition_penalty[i];
      v = v > 0 ? v / rep : v * rep;
      if (count > 0) v -= r.frequency_penalty[i] * count + r.presence_penalty[i];
      row[token] = store_half(v, bf16);
    };
    for (const auto &t : h.outputs) penalise(t.first, t.second);
    for (int32_t t : h.prompt)
      if (!h.outputs.count(t)) penalise(t, 0);
  }
}

void PenaltyBook::count(const tnd::server::RowSampling &r, int rows, const int32_t *tokens) {
  for (int i = 0; i < rows; ++i)
    if (r.penalty_slot[i] >= 0) ++slots_[r.penalty_slot[i]].outputs[tokens[i]];
}

bool in_flight_sources(const Batch &b, int slot, int previous_slot, const std::vector<uint64_t> &previous,
                       int max_rows, int32_t *source) {
  bool any = false;
  for (int i = 0; i < b.num_reqs; ++i) {
    if (!b.row_token_in_flight || !b.row_token_in_flight[i]) continue;
    if (!any) std::fill(source, source + b.num_tokens, -1);
    any = true;
    if (previous_slot < 0) throw std::logic_error("launch: a token is in flight and no step ran");
    const auto it = std::find(previous.begin(), previous.end(), b.req_ids[i]);
    if (previous_slot == slot || it == previous.end())
      throw std::logic_error("launch: request " + std::to_string(b.req_ids[i]) + " has no token in flight");
    source[b.query_start_loc[i + 1] - 1] = previous_slot * max_rows + static_cast<int32_t>(it - previous.begin());
  }
  return any;
}

void fresh_rows(const Batch &b, int32_t *fresh) {
  for (int i = 0; i < b.num_reqs; ++i) fresh[i] = b.positions[b.query_start_loc[i]] == 0 ? 1 : 0;
}

}  // namespace tnd::engine
