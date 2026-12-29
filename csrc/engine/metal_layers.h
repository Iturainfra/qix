#pragma once
// The layer kinds of the Metal executor (model_executor.cpp). A model is a list of layers, each one
// mixer (attention, Gated DeltaNet) and one feed-forward (gated MLP, experts), as ModelSpec lists them.
// Each kind is one class in one file, behind the two interfaces below: bind its weights, say what
// memory it needs, encode its ops. Adding a kind touches no other kind; the executor's step, sampling,
// in-flight tokens, the two async slots, the last-layer cut and the warm-up exist once, in the executor.
//
// Encoding follows csrc/metal/ops.h: a layer puts s.barrier() between its own dependent ops, and the
// executor puts one before and after every layer's encode.
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "csrc/engine/executor.h"
#include "csrc/engine/model_spec.h"
#include "csrc/metal/mlx_checkpoint.h"
#include "csrc/metal/ops.h"

namespace tnd::engine {

using tnd::metal::Buffer;
using tnd::metal::DType;
using tnd::metal::MetalContext;
using tnd::metal::QuantMatrix;
using tnd::metal::Stream;

struct Norm {
  Buffer weight;
  DType dtype = DType::kBF16;
};

// The checkpoint's tensors as GPU memory. Every tensor under the spec's prefix is placed at start, and
// every one of them must be taken by some layer (require_all_taken): a tensor no kind reads is a
// part of the model this engine would silently skip.
class Weights {
 public:
  Weights(MetalContext &ctx, const tnd::metal::MlxCheckpoint &ckpt, const std::string &prefix,
          const LoadProgress &progress);
  MetalContext &ctx() { return ctx_; }
  const std::string &prefix() const { return prefix_; }
  bool has(const std::string &name) const;  // `name` without the prefix, as every call below
  // A float tensor (BF16, F16, F32) of exactly `shape`.
  Buffer tensor(const std::string &name, const std::vector<int64_t> &shape, DType *type);
  Norm norm(const std::string &module, int dim);  // module.weight [dim]
  // A quantized matrix [rows, cols] in either storage, with module.bias [rows] when the checkpoint has one.
  QuantMatrix matrix(const std::string &module, int rows, int cols);
  // Experts: module.weight [experts, rows, packed cols] and the rest with the experts' dimension first.
  QuantMatrix expert_matrix(const std::string &module, int experts, int rows, int cols, Buffer *bias, DType *bias_dtype);
  // GPU memory the weights need beyond the checkpoint's own tensors (a reordered copy), counted in bytes().
  Buffer room(uint64_t bytes, const char *what);
  void require_all_taken() const;
  uint64_t bytes() const { return placed_ + extra_; }
  int bits() const { return bits_; }  // the first quantized matrix's, for ExecutorFacts
  int group_size() const { return group_size_; }

 private:
  struct ShardMemory {
    Buffer buffer;
    uint64_t first = 0;  // the file offset of the buffer's first byte
  };
  Buffer place(const tnd::metal::TensorInfo &t, const std::string &name);
  void take(const std::string &full) { taken_.push_back(full); }

  MetalContext &ctx_;
  const tnd::metal::MlxCheckpoint &ckpt_;
  std::string prefix_;
  std::vector<ShardMemory> shards_;
  std::vector<std::string> taken_;
  uint64_t placed_ = 0, extra_ = 0;
  int bits_ = 0, group_size_ = 0;
};

// What one step hands every layer. Buffers are int32 GPU copies of the batch (executor.h).
struct Step {
  MetalContext *ctx = nullptr;
  DType dt = DType::kBF16;
  int rows = 0, tokens = 0, max_blocks = 0, max_seq_len = 0;
  Buffer positions, query_start, block_table, kv_slots;  // [T], [R + 1], [R, max_blocks], [T]
  Buffer sampled, sampled_positions, one_per_row;       // [R]: each row's sampled token, its position, 0..R
  Buffer req_slots, fresh;                              // [R]: the row's request slot (-1: none); 1 = starts at 0
};

// What every kind is sized by.
struct Sizes {
  int block_size = 0, num_blocks = 0, max_rows = 0, max_tokens = 0;
};

// The input and output of a mixer. x and out never alias.
struct MixerIo {
  Buffer x;        // [T, hidden]: every token's normed input
  bool rows_only;  // out holds only the sampled tokens' rows, in row order (Mixer::rows_only)
  Buffer x_rows;   // [R, hidden]: the sampled tokens' x, set when rows_only
  Buffer out;      // [rows_only ? R : T, hidden]
};

class Mixer {
 public:
  virtual ~Mixer() = default;
  virtual uint64_t kv_token_bytes() const { return 0; }  // KV pool bytes of one token, every layer of this kind
  virtual uint64_t row_bytes() const { return 0; }    // state bytes of one request slot, every layer of this kind
  virtual uint64_t scratch_bytes(int tokens, int rows) const = 0;  // the shared arena one layer uses in a step
  // Takes its memory (KV pool, states, per-step tables) once the executor has planned the sizes.
  virtual void allocate(const std::function<Buffer(uint64_t, const char *)> &room, const Sizes &sizes) = 0;
  // Work its layers share, once per step, before the first layer (rotation angles).
  virtual void begin_step(Stream &, const Step &) {}
  // True when the mixer can give only the sampled tokens' outputs and still write what every token
  // leaves behind (its keys and values). A recurrent mixer must run every token, so it says false.
  virtual bool rows_only() const = 0;
  virtual void encode(Stream &s, const Step &step, int layer, const MixerIo &io, Buffer scratch) = 0;
};

class Ffn {
 public:
  virtual ~Ffn() = default;
  virtual uint64_t scratch_bytes(int tokens) const = 0;
  // out[n, hidden] = ffn(x[n, hidden]); x and out never alias.
  virtual void encode(Stream &s, const Step &step, int layer, Buffer x, int n, Buffer scratch, Buffer out) = 0;
};

// One object per kind, holding every layer of that kind: `layers` are the model's layer indices.
// The weights are bound here. A kind this build cannot run is refused with the layer it would serve.
std::unique_ptr<Mixer> make_mixer(MixerKind kind, const ModelSpec &spec, const std::vector<int> &layers, Weights &w,
                                  DType dt);
std::unique_ptr<Ffn> make_ffn(FfnKind kind, const ModelSpec &spec, const std::vector<int> &layers, Weights &w,
                              DType dt);

// The kinds' own constructors, one file each.
std::unique_ptr<Mixer> make_attention(const ModelSpec &spec, const std::vector<int> &layers, Weights &w, DType dt);
std::unique_ptr<Mixer> make_gated_delta(const ModelSpec &spec, const std::vector<int> &layers, Weights &w, DType dt);
std::unique_ptr<Ffn> make_gated_mlp(const ModelSpec &spec, const std::vector<int> &layers, Weights &w, DType dt);
std::unique_ptr<Ffn> make_experts(const ModelSpec &spec, const std::vector<int> &layers, Weights &w, DType dt);

// "model.layers.<i>." under the spec's prefix: where a layer's tensors start.
std::string layer_prefix(int layer);

}  // namespace tnd::engine
