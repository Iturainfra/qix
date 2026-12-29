// The Gated DeltaNet mixer (metal_layers.h) of Qwen3.5, 3.6 and 3.8: a recurrent layer. It keeps, per
// request slot and per layer, the last conv_kernel - 1 inputs of its convolution and one
// [key_dim, value_dim] matrix per value head (csrc/metal/ops_gated_delta.h). That state replaces keys
// and values, so it takes no room in the KV pool.
//
// Which slot a row uses comes from the serving loop (AssembledBatch::req_slot, executor.h): a request
// holds one slot from admission until it ends, is cancelled or is preempted. A row whose first token
// stands at position 0 starts from a zero state, so a slot needs no clearing when its next holder
// arrives, and a preempted request that comes back starts over at position 0.
#include <map>
#include <stdexcept>

#include "csrc/engine/metal_layers.h"
#include "csrc/metal/ops_gated_delta.h"

namespace tnd::engine {
namespace {

using namespace tnd::metal;

class GatedDelta final : public Mixer {
 public:
  GatedDelta(const ModelSpec &spec, const std::vector<int> &layers, Weights &w, DType dt) : dt_(dt) {
    const GatedDeltaSpec &g = spec.gated_delta;
    const int H = spec.hidden_size, V = g.value_heads * g.value_dim, C = 2 * g.key_heads * g.key_dim + V;
    for (int i : layers) {
      const std::string p = layer_prefix(i) + "linear_attn.";
      GatedDeltaLayer l;
      l.in_qkv = w.matrix(p + "in_proj_qkv", C, H);
      l.in_z = w.matrix(p + "in_proj_z", V, H);
      l.in_a = w.matrix(p + "in_proj_a", g.value_heads, H);
      l.in_b = w.matrix(p + "in_proj_b", g.value_heads, H);
      l.out = w.matrix(p + "out_proj", H, V);
      // mlx-lm stores the depthwise convolution as [channels, kernel, 1] (qwen3_5.py sanitize moves the axis).
      l.conv_weight = w.tensor(p + "conv1d.weight", {C, g.conv_kernel, 1}, &l.conv_dtype);
      l.a_log = w.tensor(p + "A_log", {g.value_heads}, &l.a_log_dtype);
      l.dt_bias = w.tensor(p + "dt_bias", {g.value_heads}, &l.dt_bias_dtype);
      l.norm_weight = w.tensor(p + "norm.weight", {g.value_dim}, &l.norm_dtype);
      l.key_heads = g.key_heads;
      l.value_heads = g.value_heads;
      l.key_dim = g.key_dim;
      l.value_dim = g.value_dim;
      l.conv_kernel = g.conv_kernel;
      l.eps = spec.rms_norm_eps;
      ordinal_[i] = static_cast<int>(layers_.size());
      layers_.push_back(l);
    }
    state_bytes_ = gated_delta_state_bytes(layers_.front(), dt_);
  }

  uint64_t row_bytes() const override { return state_bytes_ * layers_.size(); }
  uint64_t scratch_bytes(int tokens, int) const override { return gated_delta_scratch_bytes(layers_.front(), tokens, dt_); }
  void allocate(const std::function<Buffer(uint64_t, const char *)> &room, const Sizes &z) override {
    for (size_t i = 0; i < layers_.size(); ++i)
      states_.push_back(room(state_bytes_ * static_cast<uint64_t>(z.max_rows), "the recurrent states"));
  }
  bool rows_only() const override { return false; }

  void encode(Stream &s, const Step &st, int layer, const MixerIo &io, Buffer scratch) override {
    const int k = ordinal_.at(layer);
    RecurrentBatch b;
    b.query_start = st.query_start;
    b.slots = st.req_slots;
    b.fresh = st.fresh;
    b.rows = st.rows;
    b.tokens = st.tokens;
    gated_delta(*st.ctx, s, dt_, io.x, b, layers_[k], states_[k], scratch, io.out);
  }

 private:
  DType dt_;
  std::vector<GatedDeltaLayer> layers_;
  std::map<int, int> ordinal_;
  std::vector<Buffer> states_;  // one per layer: [max_rows, state_bytes_]
  uint64_t state_bytes_ = 0;
};

}  // namespace

std::unique_ptr<Mixer> make_gated_delta(const ModelSpec &spec, const std::vector<int> &layers, Weights &w, DType dt) {
  return std::make_unique<GatedDelta>(spec, layers, w, dt);
}

}  // namespace tnd::engine
