// The attention mixer (metal_layers.h): softmax attention over the paged KV pool, for every family's
// variant as data: q/k norm or none, biases, a rotation table (YaRN and partial rotation included), a
// window per layer, sink logits, and an output gate.
//
// The pool holds only the attention layers, so a hybrid model's pool is as small as its attention.
// The rotation angles of a step are computed once, in begin_step, and every attention layer reads them.
#include <cstring>
#include <map>
#include <stdexcept>

#include "csrc/engine/metal_layers.h"

namespace tnd::engine {
namespace {

using namespace tnd::metal;

[[noreturn]] void refuse(const std::string &why) { throw std::runtime_error(why); }

// A copy of `rows` rows of `row_bytes` each, from `src` in the order `from` gives: row r of the copy is
// row from[r] of `src`.
Buffer reorder(Weights &w, Buffer src, uint64_t row_bytes, const std::vector<int> &from, const char *what) {
  const Buffer dst = w.room(row_bytes * from.size(), what);
  const auto *in = static_cast<const char *>(w.ctx().contents(src));
  auto *out = static_cast<char *>(w.ctx().contents(dst));
  for (size_t r = 0; r < from.size(); ++r) std::memcpy(out + r * row_bytes, in + from[r] * row_bytes, row_bytes);
  return dst;
}

uint64_t scale_bytes(const QuantMatrix &m) { return m.mode == QuantMode::kMxfp4 ? 1 : dtype_size(m.scale_dtype); }

class Attention final : public Mixer {
 public:
  Attention(const ModelSpec &spec, const std::vector<int> &layers, Weights &w, DType dt)
      : ctx_(w.ctx()), a_(spec.attention), dt_(dt), hidden_(spec.hidden_size), eps_(spec.rms_norm_eps) {
    const int D = a_.head_dim, Q = a_.heads * D, KV = a_.kv_heads * D, H = hidden_;
    pairs_ = static_cast<int>(a_.rope.inverse_frequencies.size());
    if (pairs_ < 1 || pairs_ > D / 2)
      refuse("attention: " + std::to_string(pairs_) + " rotated pairs for head_dim " + std::to_string(D));
    for (int i : layers) {
      const std::string p = layer_prefix(i) + "self_attn.";
      Layer l;
      l.window = spec.layers[i].window;
      l.pool_layer = static_cast<int>(layers_.size());
      if (a_.output_gate) {
        // q_proj makes, per head, head_dim query rows and then head_dim gate rows. One copy puts every
        // query row first and every gate row after, so each half is one plain matrix.
        const QuantMatrix both = w.matrix(p + "q_proj", 2 * Q, H);
        std::vector<int> from;
        for (int half = 0; half < 2; ++half)
          for (int h = 0; h < a_.heads; ++h)
            for (int d = 0; d < D; ++d) from.push_back(h * 2 * D + half * D + d);
        QuantMatrix all = both;
        all.weight = reorder(w, both.weight, static_cast<uint64_t>(H) * both.bits / 8, from, "the reordered q_proj");
        const uint64_t groups = static_cast<uint64_t>(H) / both.group_size;
        all.scales = reorder(w, both.scales, groups * scale_bytes(both), from, "the reordered q_proj");
        if (both.biases) all.biases = reorder(w, both.biases, groups * dtype_size(both.scale_dtype), from, "the reordered q_proj");
        if (both.bias) all.bias = reorder(w, both.bias, dtype_size(both.bias_dtype), from, "the reordered q_proj");
        l.q = l.gate = all;
        l.q.rows = l.gate.rows = Q;
        l.gate.weight = all.weight.at(static_cast<uint64_t>(Q) * H * both.bits / 8);
        l.gate.scales = all.scales.at(Q * groups * scale_bytes(both));
        if (all.biases) l.gate.biases = all.biases.at(Q * groups * dtype_size(both.scale_dtype));
        if (all.bias) l.gate.bias = all.bias.at(Q * dtype_size(both.bias_dtype));
      } else {
        l.q = w.matrix(p + "q_proj", Q, H);
      }
      l.k = w.matrix(p + "k_proj", KV, H);
      l.v = w.matrix(p + "v_proj", KV, H);
      l.o = w.matrix(p + "o_proj", H, Q);
      if (a_.qkv_bias && !(l.q.bias && l.k.bias && l.v.bias))
        refuse(w.prefix() + p + "q_proj, k_proj and v_proj need a .bias each: the config says they have one");
      if (a_.out_bias && !l.o.bias) refuse(w.prefix() + p + "o_proj needs a .bias: the config says it has one");
      if (a_.qk_norm) {
        l.q_norm = w.norm(p + "q_norm", D);
        l.k_norm = w.norm(p + "k_norm", D);
      }
      if (a_.sinks) l.sinks = w.tensor(p + "sinks", {a_.heads}, &l.sinks_dtype);
      layers_.push_back(l);
      ordinal_[i] = l.pool_layer;
    }
  }

  uint64_t kv_token_bytes() const override {
    return static_cast<uint64_t>(layers_.size()) * 2 * a_.kv_heads * a_.head_dim * dtype_size(dt_);
  }
  uint64_t scratch_bytes(int tokens, int) const override {
    const uint64_t T = tokens, Q = static_cast<uint64_t>(a_.heads) * a_.head_dim,
                   KV = static_cast<uint64_t>(a_.kv_heads) * a_.head_dim;
    return T * (2 * Q + 2 * KV + (a_.output_gate ? Q : 0)) * dtype_size(dt_);
  }
  void allocate(const std::function<Buffer(uint64_t, const char *)> &room, const Sizes &z) override {
    pool_.base = room(static_cast<uint64_t>(z.num_blocks) * z.block_size * kv_token_bytes(), "the KV pool");
    pool_.layers = static_cast<int>(layers_.size());
    pool_.num_blocks = z.num_blocks;
    pool_.kv_heads = a_.kv_heads;
    pool_.block_size = z.block_size;
    pool_.head_dim = a_.head_dim;
    pool_.dtype = dt_;
    frequencies_ = room(pairs_ * sizeof(float), "the rotation table");
    std::memcpy(ctx_.contents(frequencies_), a_.rope.inverse_frequencies.data(), pairs_ * sizeof(float));
    angles_ = room(static_cast<uint64_t>(z.max_tokens) * pairs_ * 2 * sizeof(float), "rotation angles");
    angles_rows_ = room(static_cast<uint64_t>(z.max_rows) * pairs_ * 2 * sizeof(float), "rotation angles");
  }

  void begin_step(Stream &s, const Step &st) override {
    rope_angles(*st.ctx, s, st.positions, st.tokens, frequencies_, pairs_, a_.rope.scale, angles_);
    if (st.tokens > st.rows)
      rope_angles(*st.ctx, s, st.sampled_positions, st.rows, frequencies_, pairs_, a_.rope.scale, angles_rows_);
    all_ = PagedBatch{};
    all_.block_table = st.block_table;
    all_.query_start = st.query_start;
    all_.positions = st.positions;
    all_.rows = st.rows;
    all_.max_blocks = st.max_blocks;
    all_.tokens = st.tokens;
    all_.max_seq_len = st.max_seq_len;
    all_.decode_only = st.tokens == st.rows;
    sampled_ = all_;
    sampled_.query_start = st.one_per_row;
    sampled_.positions = st.sampled_positions;
    sampled_.tokens = st.rows;
    sampled_.decode_only = true;
  }

  bool rows_only() const override { return true; }

  void encode(Stream &s, const Step &st, int layer, const MixerIo &io, Buffer scratch) override {
    MetalContext &c = *st.ctx;
    const Layer &l = layers_[ordinal_.at(layer)];
    const int D = a_.head_dim, A = a_.heads, T = st.tokens, n = io.rows_only ? st.rows : T;
    const uint64_t E = dtype_size(dt_), Q = static_cast<uint64_t>(A) * D * E * T,
                   KV = static_cast<uint64_t>(a_.kv_heads) * D * E * T;
    const Buffer q0 = scratch, q1 = scratch.at(Q), k = scratch.at(2 * Q), v = scratch.at(2 * Q + KV),
                 gate = scratch.at(2 * Q + 2 * KV);
    const Buffer query_in = io.rows_only ? io.x_rows : io.x;
    quantized_matmul(c, s, dt_, query_in, n, l.q, q0);
    if (a_.output_gate) quantized_matmul(c, s, dt_, query_in, n, l.gate, gate);
    quantized_matmul(c, s, dt_, io.x, T, l.k, k);
    quantized_matmul(c, s, dt_, io.x, T, l.v, v);
    s.barrier();
    norm_rope(c, s, dt_, q0, n, A, D, l.q_norm.weight, l.q_norm.dtype, eps_, n < T ? angles_rows_ : angles_, pairs_, q1);
    norm_rope_kv_write(c, s, pool_, l.pool_layer, k, v, T, l.k_norm.weight, l.k_norm.dtype, eps_, angles_, pairs_,
                       st.kv_slots);
    s.barrier();
    PagedBatch b = io.rows_only ? sampled_ : all_;
    b.window = l.window;
    b.sinks = l.sinks;
    b.sinks_dtype = l.sinks_dtype;
    paged_attention(c, s, dt_, pool_, l.pool_layer, b, q1, A, q0);
    s.barrier();
    if (a_.output_gate) {
      sigmoid_gate(c, s, dt_, q0, gate, static_cast<size_t>(n) * A * D, q0);
      s.barrier();
    }
    quantized_matmul(c, s, dt_, q0, n, l.o, io.out);
  }

 private:
  struct Layer {
    QuantMatrix q, gate, k, v, o;
    Norm q_norm, k_norm;  // empty weight: no norm
    Buffer sinks;         // empty: none
    DType sinks_dtype = DType::kBF16;
    int window = 0, pool_layer = 0;
  };
  MetalContext &ctx_;
  AttentionSpec a_;
  DType dt_;
  int hidden_ = 0, pairs_ = 0;
  float eps_ = 0;
  std::vector<Layer> layers_;
  std::map<int, int> ordinal_;  // model layer -> index in layers_ and in the pool
  KvPool pool_;
  Buffer frequencies_, angles_, angles_rows_;
  PagedBatch all_, sampled_;
};

}  // namespace

std::unique_ptr<Mixer> make_attention(const ModelSpec &spec, const std::vector<int> &layers, Weights &w, DType dt) {
  return std::make_unique<Attention>(spec, layers, w, dt);
}

}  // namespace tnd::engine
