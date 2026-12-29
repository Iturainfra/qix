// The Metal executor (model_executor.h): one forward for every family, walking ModelSpec::layers.
//
// One step is one command buffer: embed, the layers, the head, the sampler. launch() encodes and
// commits it; collect() waits for it. Two steps can be in flight: Metal's hazard tracking runs the
// second after the first, because both write the same activation arena, KV pool and states.
//
// A layer is one mixer and one feed-forward (metal_layers.h). Between layers, `tmp_` holds the normed
// input of the next mixer and `hidden_` the residual stream; a mixer and a feed-forward write `out_`.
//
// The last layer runs only for the tokens that are sampled. The other tokens of a prompt need what the
// last layer leaves behind, not its output. An attention mixer then writes every token's keys and
// values and computes only the sampled rows. A recurrent mixer has to read every token to move its state,
// so it runs whole, and only its feed-forward is cut to the sampled rows.
//
// A row whose input token is still in flight takes it on the GPU from `last_token_`: step `slot`
// writes row i's token at slot * max_rows + i, and the next step reads it there (host_step.h).
#include "csrc/engine/model_executor.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <vector>

#include "csrc/engine/metal_layers.h"
#include "csrc/engine/model_spec.h"
#include "csrc/engine/native_server.h"
#include "csrc/metal/mlx_checkpoint.h"
#include "csrc/metal/ops.h"
#include "csrc/tokenize/tokenizer.h"

namespace tnd {
namespace engine {
namespace {

using namespace tnd::metal;

constexpr int kSlots = 2;

[[noreturn]] void refuse(const std::string &why) { throw std::runtime_error(why); }

class MetalModel final : public ModelExecutor {
 public:
  MetalModel(const std::string &dir, const ExecutorOptions &opt, const LoadProgress &progress) {
    std::string why;
    spec_ = read_model_spec(dir, &why);
    if (!spec_) refuse(why);
    ckpt_ = MlxCheckpoint::open(dir, &why);
    if (!ckpt_) refuse(why);
    ctx_ = MetalContext::create(&why);
    if (!ctx_) refuse(why);
    weights_ = std::make_unique<Weights>(*ctx_, *ckpt_, spec_->tensor_prefix, progress);
    bind();
    plan(opt);
    allocate();
    // The stop set: config.json's ids, and the shared tokenizer's (tokenizer_config.json and
    // generation_config.json, tnd::tokenize::Tokenizer::stop_token_ids). The token mask is as wide as the
    // tokenizer, which can be narrower than the head. A folder with no tokenizer runs no server, so no
    // grammar row arrives and config.json's ids are the whole set.
    std::unordered_set<int32_t> stop(spec_->eos_token_ids.begin(), spec_->eos_token_ids.end());
    tokenizer_words_ = (spec_->vocab_size + 31) / 32;
    int32_t tok_len = -1;
    try {
      tok_len = tokenizer_length(dir);
    } catch (const std::exception &) {
    }
    if (tok_len > spec_->vocab_size)
      refuse("the tokenizer has " + std::to_string(tok_len) + " ids, more than the model's " +
             std::to_string(spec_->vocab_size) + " logits");
    if (tok_len >= 0) {
      tokenizer_words_ = (tok_len + 31) / 32;
      if (auto tok = tnd::tokenize::Tokenizer::from_pretrained(dir))
        stop.insert(tok->stop_token_ids().begin(), tok->stop_token_ids().end());
    }
    eos_.assign(stop.begin(), stop.end());
    std::sort(eos_.begin(), eos_.end());
    unseeded_ = (static_cast<uint64_t>(std::random_device{}()) << 32) | std::random_device{}();
    warm_up();
  }

  ~MetalModel() override {
    std::string ignored;
    for (Slot &s : slots_)
      if (s.stream) s.stream->wait(&ignored);
  }

  const ExecutorLimits &limits() const override { return limits_; }
  ExecutorFacts facts() const override {
    // The model-wide setting; a checkpoint with per-module settings only reports its first matrix.
    const Quantization q = ckpt_->default_quantization();
    return {ctx_->info().name, ctx_->info().recommended_working_set_bytes, q.bits > 0 ? q.bits : weights_->bits(),
            q.bits > 0 ? q.group_size : weights_->group_size()};
  }
  uint64_t peak_memory_bytes() const override { return peak_; }
  double gpu_seconds() const override { return gpu_s_; }

  void launch(const Batch &b, const tnd::server::ServerSamplingParams &step, const tnd::server::RowSampling *rows,
              int32_t slot) override {
    if (slot < 0 || slot >= kSlots) throw std::invalid_argument("launch: slot " + std::to_string(slot));
    Slot &s = slots_[slot];
    if (s.stream) throw std::logic_error("launch: slot " + std::to_string(slot) + " is still in flight");
    const int R = b.num_reqs, T = b.num_tokens;
    s.req_ids.assign(b.req_ids, b.req_ids + R);
    s.ignore_eos.assign(R, step.ignore_eos ? 1 : 0);
    if (rows && rows->ignore_eos) s.ignore_eos.assign(rows->ignore_eos, rows->ignore_eos + R);
    if (R == 0) return;
    if (R > limits_.max_rows || T > limits_.max_tokens_per_step || T < R)
      throw std::invalid_argument("launch: " + std::to_string(R) + " rows with " + std::to_string(T) +
                                  " tokens do not fit the limits");
    const bool in_flight = fill_inputs(b, slot);
    const bool masked = fill_sampling(b, step, rows, slot);
    const bool penalised = rows && rows->penalty_rows > 0;

    auto stream = ctx_->new_stream();
    encode_forward(*stream, s, R, T, in_flight);
    if (penalised) {
      // Penalties need each row's token history, which lives on the host. Such a step waits here.
      finish(*stream);
      penalties_.seed(*rows);
      penalties_.apply(*rows, R, static_cast<uint16_t *>(ctx_->contents(logits_)), spec_->vocab_size,
                       dt_ == DType::kBF16);
      stream = ctx_->new_stream();
    } else {
      stream->barrier();
    }
    const auto *set = static_cast<const SampleRow *>(ctx_->contents(s.rows));
    if (!masked && std::all_of(set, set + R, [](const SampleRow &r) { return r.temperature == 0; }))
      sample_greedy(*ctx_, *stream, dt_, logits_, R, spec_->vocab_size, slot * limits_.max_rows, argmax_, s.tokens,
                    last_token_);
    else
      sample(*ctx_, *stream, dt_, logits_, R, spec_->vocab_size, s.rows, masked ? s.mask : Buffer{}, s.tokens,
             last_token_);
    stream->commit();
    if (penalised) {
      finish(*stream);
      penalties_.count(*rows, R, ints(s.tokens));
    }
    s.stream = std::move(stream);
    last_slot_ = slot;
    peak_ = std::max(peak_, ctx_->allocated_bytes());
  }

  int32_t collect(int32_t slot, uint64_t *req_ids, int32_t *tokens, bool *finished) override {
    if (slot < 0 || slot >= kSlots) throw std::invalid_argument("collect: slot " + std::to_string(slot));
    Slot &s = slots_[slot];
    const int R = static_cast<int>(s.req_ids.size());
    if (R == 0) return 0;
    if (!s.stream) throw std::logic_error("collect: slot " + std::to_string(slot) + " has no step in flight");
    const auto stream = std::move(s.stream);
    finish(*stream);
    const int32_t *tok = ints(s.tokens);
    for (int i = 0; i < R; ++i) {
      req_ids[i] = s.req_ids[i];
      tokens[i] = tok[i];
      finished[i] = !s.ignore_eos[i] && std::binary_search(eos_.begin(), eos_.end(), tok[i]);
    }
    return R;
  }

 private:
  struct Slot {
    Buffer ids, positions, query_start, block_table, kv_slots, source;  // the batch
    Buffer sampled, sampled_positions, one_per_row;                     // the last layer's rows
    Buffer req_slots, fresh;                                            // the recurrent rows
    Buffer rows, mask, tokens;                                          // the sampler
    std::vector<uint64_t> req_ids;
    std::vector<uint8_t> ignore_eos;
    int max_seq_len = 0;
    std::unique_ptr<Stream> stream;
  };

  int32_t *ints(const Buffer &b) const { return static_cast<int32_t *>(ctx_->contents(b)); }

  void finish(Stream &s) {
    std::string why;
    if (!s.wait(&why)) refuse("metal step failed: " + why);
    gpu_s_ += s.gpu_seconds();
  }

  Buffer room(uint64_t bytes, const char *what) {
    const Buffer b = ctx_->allocate(std::max<uint64_t>(bytes, 16));
    if (!b) refuse(std::string("the GPU refused ") + std::to_string(bytes) + " bytes for " + what);
    return b;
  }

  // -- weights: one mixer and one feed-forward object per kind the spec lists ---------------------

  void bind() {
    const int H = spec_->hidden_size;
    embed_ = weights_->matrix("model.embed_tokens", spec_->vocab_size, H);
    head_ = spec_->tie_word_embeddings ? embed_ : weights_->matrix("lm_head", spec_->vocab_size, H);
    dt_ = embed_.mode == QuantMode::kAffine ? embed_.scale_dtype : DType::kBF16;
    if (dt_ != DType::kBF16 && dt_ != DType::kF16) refuse("activation type must be bf16 or f16");
    const int L = static_cast<int>(spec_->layers.size());
    std::map<MixerKind, std::vector<int>> mixers;
    std::map<FfnKind, std::vector<int>> ffns;
    for (int i = 0; i < L; ++i) {
      mixers[spec_->layers[i].mixer].push_back(i);
      ffns[spec_->layers[i].ffn].push_back(i);
      input_norms_.push_back(weights_->norm(layer_prefix(i) + "input_layernorm", H));
      post_norms_.push_back(weights_->norm(layer_prefix(i) + "post_attention_layernorm", H));
    }
    mixer_of_.resize(L);
    ffn_of_.resize(L);
    for (const auto &k : mixers) {
      mixers_.push_back(make_mixer(k.first, *spec_, k.second, *weights_, dt_));
      for (int i : k.second) mixer_of_[i] = mixers_.back().get();
    }
    for (const auto &k : ffns) {
      ffns_.push_back(make_ffn(k.first, *spec_, k.second, *weights_, dt_));
      for (int i : k.second) ffn_of_[i] = ffns_.back().get();
    }
    final_norm_ = weights_->norm("model.norm", H);
    weights_->require_all_taken();
  }

  // -- sizes and memory (host_step.h plan_memory) --------------------------------------------------

  void plan(const ExecutorOptions &opt) {
    MemoryAsk ask;
    ask.budget = ctx_->info().recommended_working_set_bytes;
    ask.max_buffer = ctx_->info().max_buffer_bytes;
    ask.weights = weights_->bytes();
    ask.context = spec_->max_position_embeddings;
    for (const auto &m : mixers_) {
      ask.kv_token_bytes += m->kv_token_bytes();
      ask.row_bytes += m->row_bytes();
    }
    limits_ = plan_memory(ask, opt);
    limits_.vocab_size = spec_->vocab_size;
    max_blocks_ = (limits_.max_seq_len + limits_.block_size - 1) / limits_.block_size;
  }

  void allocate() {
    const uint64_t T = limits_.max_tokens_per_step, R = limits_.max_rows, E = dtype_size(dt_);
    const uint64_t H = T * spec_->hidden_size * E;
    const Sizes z{limits_.block_size, limits_.num_blocks, limits_.max_rows, limits_.max_tokens_per_step};
    uint64_t shared = 0;
    for (const auto &m : mixers_) {
      m->allocate([this](uint64_t bytes, const char *what) { return room(bytes, what); }, z);
      shared = std::max(shared, m->scratch_bytes(static_cast<int>(T), static_cast<int>(R)));
    }
    // A mixer's scratch and a feed-forward's input with its scratch are never live together, so they share.
    for (const auto &f : ffns_) shared = std::max(shared, H + f->scratch_bytes(static_cast<int>(T)));
    const Buffer arena = room(3 * H + shared, "activations");
    hidden_ = arena;
    tmp_ = arena.at(H);
    out_ = arena.at(2 * H);
    shared_ = arena.at(3 * H);
    ffn_in_ = shared_;
    ffn_scratch_ = shared_.at(H);
    hidden_rows_ = room(R * spec_->hidden_size * E, "the sampled rows");
    x_rows_ = room(R * spec_->hidden_size * E, "the sampled rows");
    logits_ = room(R * spec_->vocab_size * E, "logits");
    argmax_ = room(argmax_scratch_bytes(limits_.max_rows), "the greedy search");
    last_token_ = room(kSlots * R * 4, "sampled tokens");
    for (Slot &s : slots_) {
      s.ids = room(T * 4, "ids");
      s.positions = room(T * 4, "positions");
      s.kv_slots = room(T * 4, "slots");
      s.source = room(T * 4, "sources");
      s.query_start = room((R + 1) * 4, "row starts");
      s.block_table = room(R * max_blocks_ * 4, "the block table");
      s.sampled = room(R * 4, "sample rows");
      s.sampled_positions = room(R * 4, "sample positions");
      s.one_per_row = room((R + 1) * 4, "row counts");
      for (uint64_t i = 0; i <= R; ++i) ints(s.one_per_row)[i] = static_cast<int32_t>(i);
      s.req_slots = room(R * 4, "request slots");
      s.fresh = room(R * 4, "fresh rows");
      s.rows = room(R * sizeof(SampleRow), "sampling settings");
      s.mask = room(R * ((spec_->vocab_size + 31) / 32) * 4, "token masks");
      s.tokens = room(R * 4, "tokens");
    }
    peak_ = ctx_->allocated_bytes();
  }

  // -- one step -------------------------------------------------------------------------------------

  // Copies the batch to the slot's buffers. True when some row's input token is still on the GPU.
  bool fill_inputs(const Batch &b, int slot) {
    Slot &s = slots_[slot];
    const int R = b.num_reqs, T = b.num_tokens;
    std::memcpy(ints(s.ids), b.token_ids, T * 4);
    std::memcpy(ints(s.positions), b.positions, T * 4);
    std::memcpy(ints(s.kv_slots), b.slot_mapping, T * 4);
    std::memcpy(ints(s.query_start), b.query_start_loc, (R + 1) * 4);
    std::memcpy(ints(s.block_table), b.block_table, static_cast<size_t>(R) * max_blocks_ * 4);
    std::memcpy(ints(s.sampled), b.sample_indices, R * 4);
    s.max_seq_len = 0;
    for (int i = 0; i < R; ++i) {
      const int at = b.sample_indices[i];
      if (at < 0 || at >= T) throw std::invalid_argument("launch: sample index " + std::to_string(at));
      ints(s.sampled_positions)[i] = b.positions[at];
      s.max_seq_len = std::max(s.max_seq_len, b.positions[at] + 1);
    }
    if (limits_.request_slots) {
      if (b.req_slot) {
        std::memcpy(ints(s.req_slots), b.req_slot, R * 4);
        for (int i = 0; i < R; ++i)
          if (b.req_slot[i] < -1 || b.req_slot[i] >= limits_.max_rows)
            throw std::invalid_argument("launch: request slot " + std::to_string(b.req_slot[i]) + " is outside the " +
                                        std::to_string(limits_.max_rows) + " the executor holds");
      } else if (warming_) {
        std::fill(ints(s.req_slots), ints(s.req_slots) + R, -1);  // keep nothing
      } else {
        throw std::invalid_argument("launch: this model keeps a state per request, and the batch has no request "
                                    "slots (ExecutorLimits::request_slots)");
      }
      fresh_rows(b, ints(s.fresh));
    }
    return in_flight_sources(b, slot, last_slot_, last_slot_ < 0 ? s.req_ids : slots_[last_slot_].req_ids,
                             limits_.max_rows, ints(s.source));
  }

  // Writes the rows' sampling settings and the token masks. True when a mask applies.
  bool fill_sampling(const Batch &b, const tnd::server::ServerSamplingParams &step,
                     const tnd::server::RowSampling *rows, int slot) {
    Slot &s = slots_[slot];
    auto *out = static_cast<SampleRow *>(ctx_->contents(s.rows));
    for (int i = 0; i < b.num_reqs; ++i) {
      const SampleSettings set = sample_settings(step, rows, i, b.req_ids[i], unseeded_);
      SampleRow r;
      r.temperature = set.temperature;
      r.top_p = set.top_p;
      r.min_p = set.min_p;
      r.top_k = set.top_k;
      r.seed_lo = static_cast<uint32_t>(set.seed);
      r.seed_hi = static_cast<uint32_t>(set.seed >> 32);
      r.step = static_cast<uint32_t>(ints(s.sampled_positions)[i]);
      r.store_slot = slot * limits_.max_rows + i;
      out[i] = r;
    }
    return copy_token_masks(b, (spec_->vocab_size + 31) / 32, tokenizer_words_,
                            static_cast<uint32_t *>(ctx_->contents(s.mask)));
  }

  // Encodes ids -> logits_ [R, vocab].
  void encode_forward(Stream &s, const Slot &in, int R, int T, bool in_flight) {
    MetalContext &c = *ctx_;
    const int H = spec_->hidden_size, L = static_cast<int>(spec_->layers.size());
    const float eps = spec_->rms_norm_eps;
    if (in_flight) {
      resolve_in_flight_tokens(c, s, in.ids, in.source, T, last_token_);
      s.barrier();
    }
    Step st;
    st.ctx = &c;
    st.dt = dt_;
    st.rows = R;
    st.tokens = T;
    st.max_blocks = max_blocks_;
    st.max_seq_len = in.max_seq_len;
    st.positions = in.positions;
    st.query_start = in.query_start;
    st.block_table = in.block_table;
    st.kv_slots = in.kv_slots;
    st.sampled = in.sampled;
    st.sampled_positions = in.sampled_positions;
    st.one_per_row = in.one_per_row;
    st.req_slots = in.req_slots;
    st.fresh = in.fresh;
    quantized_embedding(c, s, dt_, in.ids, T, embed_, hidden_);
    for (const auto &m : mixers_) m->begin_step(s, st);

    Buffer h = hidden_;
    int n = T;  // tokens that still need an output
    s.barrier();
    rms_norm(c, s, dt_, h, n, H, input_norms_[0].weight, input_norms_[0].dtype, eps, tmp_);
    for (int i = 0; i < L; ++i) {
      Mixer &mixer = *mixer_of_[i];
      const bool cut = i + 1 == L && T > R;
      s.barrier();
      MixerIo io{tmp_, false, Buffer{}, out_};
      if (cut && mixer.rows_only()) {
        gather_rows(c, s, dt_, tmp_, H, in.sampled, R, x_rows_);
        gather_rows(c, s, dt_, h, H, in.sampled, R, hidden_rows_);
        s.barrier();
        io.rows_only = true;
        io.x_rows = x_rows_;
        h = hidden_rows_;
        n = R;
      }
      mixer.encode(s, st, i, io, shared_);
      Buffer mixed = out_;
      s.barrier();
      if (cut && !io.rows_only) {
        gather_rows(c, s, dt_, out_, H, in.sampled, R, x_rows_);
        gather_rows(c, s, dt_, h, H, in.sampled, R, hidden_rows_);
        s.barrier();
        mixed = x_rows_;
        h = hidden_rows_;
        n = R;
      }
      add_rms_norm(c, s, dt_, h, mixed, n, H, post_norms_[i].weight, post_norms_[i].dtype, eps, ffn_in_);
      s.barrier();
      ffn_of_[i]->encode(s, st, i, ffn_in_, n, ffn_scratch_, out_);
      s.barrier();
      const Norm &next = i + 1 == L ? final_norm_ : input_norms_[i + 1];
      add_rms_norm(c, s, dt_, h, out_, n, H, next.weight, next.dtype, eps, tmp_);
    }
    s.barrier();
    quantized_matmul(c, s, dt_, tmp_, R, head_, logits_);
  }

  // Runs a full prompt step and a one-token step, so that no request pays for compiling the kernels.
  // Slot -1 writes no KV, request slot -1 keeps no state, and the outputs are dropped.
  void warm_up() {
    warming_ = true;
    for (int T : {limits_.max_tokens_per_step, 1}) {
      std::vector<int32_t> zeros(T, 0), table(max_blocks_, 0), skip(T, -1), pos(T);
      for (int i = 0; i < T; ++i) pos[i] = std::min(i, limits_.max_seq_len - 1);
      int32_t starts[2] = {0, T}, last = T - 1;
      uint64_t rid = 0;
      Batch b{};
      b.num_reqs = 1;
      b.num_tokens = T;
      b.token_ids = zeros.data();
      b.positions = pos.data();
      b.slot_mapping = skip.data();
      b.query_start_loc = starts;
      b.block_table = table.data();
      b.sample_indices = &last;
      b.req_ids = &rid;
      tnd::server::ServerSamplingParams greedy;
      greedy.temperature = 0;
      launch(b, greedy, nullptr, 0);
      int32_t tok;
      bool fin;
      collect(0, &rid, &tok, &fin);
    }
    warming_ = false;
    last_slot_ = -1;
    gpu_s_ = 0;
  }

  std::unique_ptr<ModelSpec> spec_;
  std::unique_ptr<MlxCheckpoint> ckpt_;  // outlives ctx_: the GPU can read its mapping
  std::unique_ptr<MetalContext> ctx_;
  std::unique_ptr<Weights> weights_;
  ExecutorLimits limits_;
  DType dt_ = DType::kBF16;
  QuantMatrix embed_, head_;
  std::vector<Norm> input_norms_, post_norms_;
  Norm final_norm_{};
  std::vector<std::unique_ptr<Mixer>> mixers_;
  std::vector<std::unique_ptr<Ffn>> ffns_;
  std::vector<Mixer *> mixer_of_;  // per layer
  std::vector<Ffn *> ffn_of_;
  Buffer hidden_, tmp_, out_, shared_, ffn_in_, ffn_scratch_, hidden_rows_, x_rows_, logits_, argmax_, last_token_;
  Slot slots_[kSlots];
  PenaltyBook penalties_;
  std::vector<int32_t> eos_;  // sorted
  int max_blocks_ = 0, tokenizer_words_ = 0, last_slot_ = -1;
  bool warming_ = false;
  uint64_t unseeded_ = 0, peak_ = 0;
  double gpu_s_ = 0;
};

}  // namespace

std::unique_ptr<ModelExecutor> make_model_executor(const std::string &model_dir, const ExecutorOptions &options,
                                                   std::string *error, const LoadProgress &progress) {
  try {
    return std::make_unique<MetalModel>(model_dir, options, progress);
  } catch (const std::exception &e) {
    if (error) *error = model_dir + ": " + e.what();
    return nullptr;
  }
}

}  // namespace engine
}  // namespace tnd
