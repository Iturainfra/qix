// The model executor on a tiny Qwen3 checkpoint with random weights: every way ServeLoop can cut a request into
// steps gives the same tokens, and the sampler settings of a step reach the GPU.
#include "csrc/engine/model_executor.h"

#include <gtest/gtest.h>
#include <stdlib.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <random>
#include <set>
#include <vector>

namespace {

namespace fs = std::filesystem;
using nlohmann::json;
using namespace tnd::engine;
using Batch = tnd::BatchAssembler::AssembledBatch;

constexpr int kVocab = 256, kHidden = 128, kHeads = 2, kHeadDim = 64, kLayers = 2;
constexpr int kMaxSeq = 64, kBlocksPerSeq = kMaxSeq / 16;

// An MLX folder: 4-bit weights in groups of 64, half scales, every token id an end-of-sequence id.
struct TinyModel {
  std::string path = (fs::temp_directory_path() / "tnd_qwen3_XXXXXX").string();
  json header;
  std::string data;
  std::mt19937 rng{11};

  void tensor(const std::string &name, const char *type, std::vector<int> shape, const std::string &bytes) {
    header[name] = {{"dtype", type}, {"shape", shape}, {"data_offsets", {data.size(), data.size() + bytes.size()}}};
    data += bytes;
  }
  std::string halves(size_t n, float value) {
    const _Float16 h = static_cast<_Float16>(value);
    std::string out(n * 2, '\0');
    for (size_t i = 0; i < n; ++i) std::memcpy(&out[i * 2], &h, 2);
    return out;
  }
  void matrix(const std::string &name, int rows, int cols) {
    std::string w(static_cast<size_t>(rows) * cols / 2, '\0');
    for (char &c : w) c = static_cast<char>(rng());
    tensor(name + ".weight", "U32", {rows, cols / 8}, w);
    // Weights spread over -0.15 .. 0.15.
    tensor(name + ".scales", "F16", {rows, cols / 64}, halves(static_cast<size_t>(rows) * cols / 64, 0.02f));
    tensor(name + ".biases", "F16", {rows, cols / 64}, halves(static_cast<size_t>(rows) * cols / 64, -0.15f));
  }

  TinyModel() {
    EXPECT_NE(::mkdtemp(path.data()), nullptr);
    std::vector<int> every(kVocab);
    for (int i = 0; i < kVocab; ++i) every[i] = i;
    json config = {{"model_type", "qwen3"},        {"num_hidden_layers", kLayers},
                   {"num_attention_heads", kHeads}, {"num_key_value_heads", 1},
                   {"head_dim", kHeadDim},          {"hidden_size", kHidden},
                   {"intermediate_size", 192},      {"vocab_size", kVocab},
                   {"max_position_embeddings", 512}, {"rms_norm_eps", 1e-6},
                   {"rope_theta", 1000000},         {"eos_token_id", every},
                   {"quantization", {{"group_size", 64}, {"bits", 4}}}};
    std::ofstream(path + "/config.json") << config.dump();
    matrix("model.embed_tokens", kVocab, kHidden);
    matrix("lm_head", kVocab, kHidden);
    tensor("model.norm.weight", "F16", {kHidden}, halves(kHidden, 1));
    for (int i = 0; i < kLayers; ++i) {
      const std::string p = "model.layers." + std::to_string(i) + ".";
      for (const char *n : {"input_layernorm.weight", "post_attention_layernorm.weight"})
        tensor(p + n, "F16", {kHidden}, halves(kHidden, 1));
      for (const char *n : {"self_attn.q_norm.weight", "self_attn.k_norm.weight"})
        tensor(p + n, "F16", {kHeadDim}, halves(kHeadDim, 1));
      matrix(p + "self_attn.q_proj", kHeads * kHeadDim, kHidden);
      matrix(p + "self_attn.k_proj", kHeadDim, kHidden);
      matrix(p + "self_attn.v_proj", kHeadDim, kHidden);
      matrix(p + "self_attn.o_proj", kHidden, kHeads * kHeadDim);
      matrix(p + "mlp.gate_proj", 192, kHidden);
      matrix(p + "mlp.up_proj", 192, kHidden);
      matrix(p + "mlp.down_proj", kHidden, 192);
    }
    const std::string h = header.dump();
    std::string size;
    for (int i = 0; i < 8; ++i) size += static_cast<char>((h.size() >> (8 * i)) & 0xff);
    std::ofstream(path + "/model.safetensors", std::ios::binary) << size << h << data;
  }
  ~TinyModel() { fs::remove_all(path); }

  std::unique_ptr<ModelExecutor> open() {
    ExecutorOptions o;
    o.max_seq_len = kMaxSeq;
    o.max_rows = 3;
    o.max_tokens_per_step = 48;
    std::string error;
    auto e = make_model_executor(path, o, &error);
    EXPECT_NE(e, nullptr) << error;
    return e;
  }
};

// One row of a step: `ids` enter the request's sequence at position `at`.
struct Row {
  uint64_t request;
  std::vector<int32_t> ids;
  int at;
  bool in_flight = false;
};

struct Step {
  std::vector<int32_t> ids, positions, slots, starts{0}, table, samples, lens;
  std::vector<uint64_t> requests;
  std::vector<uint8_t> in_flight;
  Batch b{};

  explicit Step(const std::vector<Row> &rows) {
    for (const Row &r : rows) {
      // Request r owns kBlocksPerSeq scattered blocks of the pool.
      std::vector<int32_t> blocks;
      for (int i = 0; i < kBlocksPerSeq; ++i) blocks.push_back(static_cast<int32_t>(((i * 3 + r.request) * 5) % 12));
      for (size_t i = 0; i < r.ids.size(); ++i) {
        const int pos = r.at + static_cast<int>(i);
        ids.push_back(r.in_flight ? kVocab - 1 : r.ids[i]);  // a stale id the executor must not read
        positions.push_back(pos);
        slots.push_back(blocks[pos / 16] * 16 + pos % 16);
      }
      table.insert(table.end(), blocks.begin(), blocks.end());
      starts.push_back(static_cast<int32_t>(ids.size()));
      samples.push_back(static_cast<int32_t>(ids.size()) - 1);
      lens.push_back(positions.back() + 1);
      requests.push_back(r.request);
      in_flight.push_back(r.in_flight);
    }
    b.num_reqs = static_cast<int32_t>(rows.size());
    b.num_tokens = static_cast<int32_t>(ids.size());
    b.token_ids = ids.data();
    b.positions = positions.data();
    b.slot_mapping = slots.data();
    b.query_start_loc = starts.data();
    b.block_table = table.data();
    b.sample_indices = samples.data();
    b.seq_lens = lens.data();
    b.req_ids = requests.data();
    b.row_token_in_flight = in_flight.data();
  }
};

tnd::server::ServerSamplingParams greedy() {
  tnd::server::ServerSamplingParams p;
  p.temperature = 0;
  return p;
}

std::vector<int32_t> collect(Executor &e, int slot, int rows, std::vector<bool> *finished = nullptr) {
  uint64_t requests[3];
  int32_t tokens[3];
  bool done[3];
  EXPECT_EQ(e.collect(slot, requests, tokens, done), rows);
  if (finished) finished->assign(done, done + rows);
  return {tokens, tokens + rows};
}

TEST(ModelExecutor, BatchedChunkedAndInFlightStepsMatchOneRequestAlone) {
  TinyModel model;
  auto e = model.open();
  ASSERT_NE(e, nullptr);
  std::vector<int32_t> a(37), b(5);
  std::mt19937 rng(5);
  for (auto *p : {&a, &b})
    for (int32_t &t : *p) t = static_cast<int32_t>(rng() % 200);

  // Alone: the whole prompt, then one token a step, each collected before the next.
  constexpr int kNew = 10;
  const auto alone = [&](uint64_t request, const std::vector<int32_t> &prompt) {
    std::vector<int32_t> out, next = prompt;
    int at = 0;
    for (int i = 0; i < kNew; ++i) {
      Step s({{request, next, at}});
      e->launch(s.b, greedy(), nullptr, 0);
      at += static_cast<int>(next.size());
      next = collect(*e, 0, 1);
      out.push_back(next[0]);
    }
    return out;
  };
  const auto want_a = alone(0, a), want_b = alone(1, b);
  EXPECT_GT(std::set<int32_t>(want_a.begin(), want_a.end()).size(), 2u) << "the tiny model repeats itself";

  // Together: a's prompt in two chunks beside b, then steps launched before the last one is collected.
  std::vector<int32_t> got_a, got_b;
  Step first({{0, {a.begin(), a.begin() + 20}, 0}, {1, b, 0}});
  Step second({{1, {0}, 5, true}, {0, {a.begin() + 20, a.end()}, 20}});
  e->launch(first.b, greedy(), nullptr, 0);
  e->launch(second.b, greedy(), nullptr, 1);
  got_b.push_back(collect(*e, 0, 2)[1]);
  int pos_a = 37, pos_b = 6, slot = 0;
  for (int i = 0; i + 1 < kNew; ++i, slot ^= 1) {
    Step s({{0, {0}, pos_a++, true}, {1, {0}, pos_b++, true}});
    e->launch(s.b, greedy(), nullptr, slot);
    const auto t = collect(*e, slot ^ 1, 2);
    got_a.push_back(t[i == 0 ? 1 : 0]);
    got_b.push_back(t[i == 0 ? 0 : 1]);
  }
  got_a.push_back(collect(*e, slot ^ 1, 2)[0]);
  EXPECT_EQ(got_a, want_a);
  EXPECT_EQ(got_b, want_b);
}

TEST(ModelExecutor, EosMaskAndPenaltiesReachTheRowTheyBelongTo) {
  TinyModel model;
  auto e = model.open();
  ASSERT_NE(e, nullptr);
  Step s({{0, {1, 2, 3}, 0}, {1, {1, 2, 3}, 0}});
  const uint8_t ignore[2] = {1, 0};
  tnd::server::RowSampling rows;
  rows.ignore_eos = ignore;
  std::vector<bool> finished;
  e->launch(s.b, greedy(), &rows, 0);
  const auto plain = collect(*e, 0, 2, &finished);
  EXPECT_EQ(plain[0], plain[1]);
  EXPECT_EQ(finished, (std::vector<bool>{false, true}));

  // Row 1 may only say token 200; row 0 is free.
  std::vector<uint32_t> mask(2 * kVocab / 32, 0xFFFFFFFFu);
  std::fill(mask.begin() + kVocab / 32, mask.end(), 0u);
  mask[kVocab / 32 + 200 / 32] = 1u << (200 % 32);
  s.b.logit_bitmasks = mask.data();
  s.b.num_grammar_rows = 1;
  e->launch(s.b, greedy(), nullptr, 0);
  EXPECT_EQ(collect(*e, 0, 2), (std::vector<int32_t>{plain[0], 200}));
  s.b.num_grammar_rows = 0;

  // Row 1 is charged for every token it said, so each run of the same step gives a new token.
  const int32_t penalty_slot[2] = {-1, 0}, seed_slot = 0, prompt_len = 0, offsets[2] = {0, 1};
  const float repetition[2] = {1, 1}, frequency[2] = {0, 1000}, presence[2] = {0, 0};
  rows.penalty_slot = penalty_slot;
  rows.repetition_penalty = repetition;
  rows.frequency_penalty = frequency;
  rows.presence_penalty = presence;
  rows.penalty_rows = 1;
  rows.penalty_num_slots = 1;
  rows.n_seeds = 1;
  rows.seed_slot = &seed_slot;
  rows.seed_prompt_len = &prompt_len;
  rows.seed_offsets = offsets;
  rows.seed_tokens = &plain[1];
  std::vector<int32_t> said{plain[1]};
  for (int i = 0; i < 2; ++i) {
    e->launch(s.b, greedy(), &rows, 0);
    const auto t = collect(*e, 0, 2);
    EXPECT_EQ(t[0], plain[0]);
    EXPECT_EQ(std::count(said.begin(), said.end(), t[1]), 0) << "token " << t[1] << " was charged and came back";
    said.push_back(t[1]);
    rows.n_seeds = 0;
  }
}

}  // namespace
