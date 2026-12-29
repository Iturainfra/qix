// The gated MLP feed-forward (metal_layers.h): down(silu(gate(x)) * up(x)), as Qwen2, Qwen3 and Qwen3.5 have it.
#include <map>

#include "csrc/engine/metal_layers.h"

namespace tnd::engine {
namespace {

using namespace tnd::metal;

class GatedMlp final : public Ffn {
 public:
  GatedMlp(const ModelSpec &spec, const std::vector<int> &layers, Weights &w, DType dt)
      : dt_(dt), inter_(spec.intermediate_size) {
    const int H = spec.hidden_size, I = inter_;
    for (int i : layers) {
      const std::string p = layer_prefix(i) + "mlp.";
      ordinal_[i] = static_cast<int>(layers_.size());
      layers_.push_back({w.matrix(p + "gate_proj", I, H), w.matrix(p + "up_proj", I, H), w.matrix(p + "down_proj", H, I)});
    }
  }

  uint64_t scratch_bytes(int tokens) const override {
    return 2 * static_cast<uint64_t>(tokens) * inter_ * dtype_size(dt_);
  }

  void encode(Stream &s, const Step &st, int layer, Buffer x, int n, Buffer scratch, Buffer out) override {
    MetalContext &c = *st.ctx;
    const Layer &l = layers_[ordinal_.at(layer)];
    const Buffer gate = scratch, up = scratch.at(static_cast<uint64_t>(st.tokens) * inter_ * dtype_size(dt_));
    quantized_matmul(c, s, dt_, x, n, l.gate, gate);
    quantized_matmul(c, s, dt_, x, n, l.up, up);
    s.barrier();
    silu_mul(c, s, dt_, gate, up, static_cast<size_t>(n) * inter_, gate);
    s.barrier();
    quantized_matmul(c, s, dt_, gate, n, l.down, out);
  }

 private:
  struct Layer {
    QuantMatrix gate, up, down;
  };
  DType dt_;
  int inter_;
  std::vector<Layer> layers_;
  std::map<int, int> ordinal_;
};

}  // namespace

std::unique_ptr<Ffn> make_gated_mlp(const ModelSpec &spec, const std::vector<int> &layers, Weights &w, DType dt) {
  return std::make_unique<GatedMlp>(spec, layers, w, dt);
}

}  // namespace tnd::engine
