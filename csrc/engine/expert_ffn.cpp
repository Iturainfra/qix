// The mixture-of-experts feed-forward (metal_layers.h) of gpt-oss: a router picks per_token experts per
// token, each a clamped SwiGLU MLP with biases (csrc/metal/ops_experts.h).
#include <map>
#include <stdexcept>

#include "csrc/engine/metal_layers.h"
#include "csrc/metal/ops_experts.h"

namespace tnd::engine {
namespace {

using namespace tnd::metal;

class Experts final : public Ffn {
 public:
  Experts(const ModelSpec &spec, const std::vector<int> &layers, Weights &w, DType dt) : dt_(dt) {
    const ExpertSpec &e = spec.experts;
    const int H = spec.hidden_size, I = e.intermediate_size, E = e.experts;
    for (int i : layers) {
      const std::string p = layer_prefix(i) + "mlp.";
      ExpertLayer l;
      l.router = w.matrix(p + "router", E, H);
      const auto expert = [&](const char *name, int rows, int cols, ExpertMatrix *m) {
        m->all = w.expert_matrix(p + "experts." + name, E, rows, cols, &m->bias, &m->bias_dtype);
        m->experts = E;
        if (e.bias && !m->bias)
          throw std::runtime_error(w.prefix() + p + "experts." + name + " needs a .bias: the config says experts have one");
      };
      expert("gate_proj", I, H, &l.gate);
      expert("up_proj", I, H, &l.up);
      expert("down_proj", H, I, &l.down);
      l.per_token = e.per_token;
      l.swiglu_limit = e.swiglu_limit;
      ordinal_[i] = static_cast<int>(layers_.size());
      layers_.push_back(l);
    }
  }

  uint64_t scratch_bytes(int tokens) const override { return expert_scratch_bytes(layers_.front(), tokens, dt_); }

  void encode(Stream &s, const Step &st, int layer, Buffer x, int n, Buffer scratch, Buffer out) override {
    expert_ffn(*st.ctx, s, dt_, x, n, layers_[ordinal_.at(layer)], scratch, out);
  }

 private:
  DType dt_;
  std::vector<ExpertLayer> layers_;
  std::map<int, int> ordinal_;
};

}  // namespace

std::unique_ptr<Ffn> make_experts(const ModelSpec &spec, const std::vector<int> &layers, Weights &w, DType dt) {
  return std::make_unique<Experts>(spec, layers, w, dt);
}

}  // namespace tnd::engine
