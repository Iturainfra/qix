// Weights (metal_layers.h): the checkpoint's tensors as GPU memory, and the table of layer kinds.
#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "csrc/engine/metal_layers.h"

namespace tnd::engine {
namespace {

using tnd::metal::MlxCheckpoint;
using tnd::metal::Quantization;
using tnd::metal::TensorInfo;

[[noreturn]] void refuse(const std::string &why) { throw std::runtime_error(why); }

uint64_t alignment(const TensorInfo &t) {
  return t.dtype == "U32" || t.dtype == "F32" ? 4 : t.dtype == "U8" ? 1 : 2;
}

DType float_type(const std::string &name, const std::string &tensor) {
  if (name == "BF16") return DType::kBF16;
  if (name == "F16") return DType::kF16;
  if (name == "F32") return DType::kF32;
  refuse("tensor " + tensor + " has type " + name + ", expected BF16, F16 or F32");
}

std::string shape_text(const std::vector<int64_t> &s) {
  std::string out = "[";
  for (size_t i = 0; i < s.size(); ++i) out += (i ? "," : "") + std::to_string(s[i]);
  return out + "]";
}

bool starts_with(const std::string &s, const std::string &p) { return s.compare(0, p.size(), p) == 0; }

}  // namespace

std::string layer_prefix(int layer) { return "model.layers." + std::to_string(layer) + "."; }

// The GPU reads a shard in the file's own pages when every tensor starts at a multiple of its element size.
// A safetensors header can have any length, so some files miss that (mlx-community/Qwen3-8B-4bit does). Such
// a shard is copied once, shifted into place, and its mapping is not given to the GPU: one copy, not two.
// Only the tensors under the prefix are placed: a vision tower beside the text model costs nothing.
Weights::Weights(MetalContext &ctx, const MlxCheckpoint &ckpt, const std::string &prefix, const LoadProgress &progress)
    : ctx_(ctx), ckpt_(ckpt), prefix_(prefix) {
  std::vector<std::vector<const TensorInfo *>> held(ckpt.shards().size());
  double total = 0;
  for (const std::string &name : ckpt.names()) {
    if (!starts_with(name, prefix)) continue;
    const TensorInfo *t = ckpt.find(name);
    held[t->shard].push_back(t);
    total += static_cast<double>(t->bytes);
  }
  shards_.resize(held.size());
  double placed = 0;
  const auto report = [&](double bytes) {
    if (progress) progress(total > 0 ? std::min(1.0, bytes / total) : 1.0);
  };
  report(0);
  for (size_t i = 0; i < held.size(); ++i) {
    if (held[i].empty()) continue;
    const auto &tensors = held[i];
    const tnd::metal::Shard &shard = ckpt.shards()[i];
    double bytes = 0;
    for (const TensorInfo *t : tensors) bytes += static_cast<double>(t->bytes);
    ShardMemory m;
    const bool aligned = std::all_of(tensors.begin(), tensors.end(),
                                     [](const TensorInfo *t) { return t->offset % alignment(*t) == 0; });
    if (aligned) {
      std::string why;  // a refusal leaves an empty Buffer, and the shard is copied
      m.buffer = ctx.wrap_no_copy(shard.base, shard.mapped_bytes, &why);
    }
    if (!m.buffer) {
      uint64_t begin = UINT64_MAX, end = 0;
      for (const TensorInfo *t : tensors) {
        begin = std::min(begin, t->offset);
        end = std::max(end, t->offset + t->bytes);
      }
      m.first = begin;
      m.buffer = ctx.allocate(std::max<uint64_t>(end - begin, 16));
      if (!m.buffer) refuse("the GPU refused " + std::to_string(end - begin) + " bytes for the weights");
      // A hundredth of the checkpoint at a time: the progress a reader sees has two decimals.
      const uint64_t range = end - begin, piece = std::max<uint64_t>(static_cast<uint64_t>(total / 100), 1);
      for (uint64_t at = 0; at < range; at += piece) {
        const uint64_t n = std::min(piece, range - at);
        std::memcpy(static_cast<char *>(ctx.contents(m.buffer)) + at, static_cast<const char *>(shard.base) + begin + at, n);
        report(placed + static_cast<double>(at + n) / static_cast<double>(range) * bytes);
      }
    }
    shards_[i] = m;
    placed += bytes;
    placed_ += static_cast<uint64_t>(bytes);
    report(placed);
  }
}

bool Weights::has(const std::string &name) const { return ckpt_.find(prefix_ + name) != nullptr; }

Buffer Weights::place(const TensorInfo &t, const std::string &name) {
  const ShardMemory &m = shards_[t.shard];
  const uint64_t at = t.offset - m.first;
  if (at % alignment(t))
    refuse("tensor " + name + " starts at byte " + std::to_string(at) + " of the weights, not a multiple of its element size");
  take(name);
  return m.buffer.at(at);
}

namespace {
const TensorInfo &find(const MlxCheckpoint &ck, const std::string &name, const std::vector<int64_t> &shape) {
  const TensorInfo *t = ck.find(name);
  if (!t) refuse("the checkpoint has no tensor " + name);
  if (t->shape != shape)
    refuse("tensor " + name + " is " + shape_text(t->shape) + ", the model needs " + shape_text(shape));
  return *t;
}
}  // namespace

Buffer Weights::tensor(const std::string &name, const std::vector<int64_t> &shape, DType *type) {
  const std::string full = prefix_ + name;
  const TensorInfo &t = find(ckpt_, full, shape);
  *type = float_type(t.dtype, full);
  return place(t, full);
}

Norm Weights::norm(const std::string &module, int dim) {
  Norm n;
  n.weight = tensor(module + ".weight", {dim}, &n.dtype);
  return n;
}

QuantMatrix Weights::expert_matrix(const std::string &module, int experts, int rows, int cols, Buffer *bias,
                                   DType *bias_dtype) {
  const std::string full = prefix_ + module;
  const Quantization q = ckpt_.quantization_of(full);
  if (q.bits == 0) refuse(full + " is not quantized: this engine reads 4-bit and 8-bit MLX weights");
  if (cols % q.group_size != 0 || (static_cast<int64_t>(cols) * q.bits) % 32 != 0)
    refuse(full + ": " + std::to_string(cols) + " columns do not split into groups of " + std::to_string(q.group_size));
  QuantMatrix m;
  m.rows = rows;
  m.cols = cols;
  m.bits = q.bits;
  m.group_size = q.group_size;
  m.mode = q.mode == Quantization::Mode::kMxfp4 ? tnd::metal::QuantMode::kMxfp4 : tnd::metal::QuantMode::kAffine;
  // experts == 0: one matrix, with no experts' dimension in front.
  const auto shaped = [&](std::vector<int64_t> s) {
    if (experts > 0) s.insert(s.begin(), experts);
    return s;
  };
  const TensorInfo &w = find(ckpt_, full + ".weight", shaped({rows, static_cast<int64_t>(cols) * q.bits / 32}));
  if (w.dtype != "U32") refuse(full + ".weight has type " + w.dtype + ", expected U32");
  m.weight = place(w, full + ".weight");
  const auto groups = shaped({rows, cols / q.group_size});
  const TensorInfo &sc = find(ckpt_, full + ".scales", groups);
  if (m.mode == tnd::metal::QuantMode::kMxfp4) {
    if (sc.dtype != "U8") refuse(full + ".scales has type " + sc.dtype + ", expected U8 for mxfp4");
    if (ckpt_.find(full + ".biases")) refuse(full + " is mxfp4 and also has .biases, which mxfp4 does not use");
    m.scales = place(sc, full + ".scales");
  } else {
    m.scale_dtype = float_type(sc.dtype, full + ".scales");
    m.scales = place(sc, full + ".scales");
    const TensorInfo &bi = find(ckpt_, full + ".biases", groups);
    if (bi.dtype != sc.dtype) refuse(full + ": scales are " + sc.dtype + " and biases are " + bi.dtype);
    m.biases = place(bi, full + ".biases");
  }
  if (ckpt_.find(full + ".bias")) {
    const TensorInfo &b = find(ckpt_, full + ".bias", shaped({rows}));
    *bias_dtype = float_type(b.dtype, full + ".bias");
    *bias = place(b, full + ".bias");
  }
  if (bits_ == 0) {
    bits_ = m.bits;
    group_size_ = m.group_size;
  }
  return m;
}

QuantMatrix Weights::matrix(const std::string &module, int rows, int cols) {
  QuantMatrix m;
  Buffer bias;
  DType bias_dtype = DType::kBF16;
  m = expert_matrix(module, 0, rows, cols, &bias, &bias_dtype);
  m.bias = bias;
  m.bias_dtype = bias_dtype;
  return m;
}

Buffer Weights::room(uint64_t bytes, const char *what) {
  const Buffer b = ctx_.allocate(std::max<uint64_t>(bytes, 16));
  if (!b) refuse(std::string("the GPU refused ") + std::to_string(bytes) + " bytes for " + what);
  extra_ += bytes;
  return b;
}

void Weights::require_all_taken() const {
  std::vector<std::string> taken = taken_;
  std::sort(taken.begin(), taken.end());
  for (const std::string &name : ckpt_.names())
    if (starts_with(name, prefix_) && !std::binary_search(taken.begin(), taken.end(), name))
      refuse("tensor " + name + " is in the checkpoint and no layer of this model reads it: the model has a part "
             "this engine does not run");
}

std::unique_ptr<Mixer> make_mixer(MixerKind kind, const ModelSpec &spec, const std::vector<int> &layers, Weights &w,
                                  DType dt) {
  switch (kind) {
    case MixerKind::kAttention: return make_attention(spec, layers, w, dt);
    case MixerKind::kGatedDelta: return make_gated_delta(spec, layers, w, dt);
  }
  refuse("layer " + std::to_string(layers.front()) + ": a mixer kind this build does not know");
}

std::unique_ptr<Ffn> make_ffn(FfnKind kind, const ModelSpec &spec, const std::vector<int> &layers, Weights &w, DType dt) {
  switch (kind) {
    case FfnKind::kGatedMlp: return make_gated_mlp(spec, layers, w, dt);
    case FfnKind::kExperts: return make_experts(spec, layers, w, dt);
  }
  refuse("layer " + std::to_string(layers.front()) + ": a feed-forward kind this build does not know");
}

}  // namespace tnd::engine
