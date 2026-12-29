#pragma once
// Reads an MLX model folder (safetensors plus config.json's "quantization") without copying the weights.
// Plain C++: it maps the files, says where each tensor is and how each module is quantized. What the
// tensors mean is the model spec's business (csrc/engine/model_spec.h); this reader knows no family.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tnd::metal {

struct TensorInfo {
  std::string dtype;           // safetensors name: "U8", "U32", "BF16", "F16", "F32", ...
  std::vector<int64_t> shape;
  int shard = 0;               // index into shards()
  uint64_t offset = 0;         // bytes from the shard's base to the tensor's first byte
  uint64_t bytes = 0;
};

struct Quantization {
  enum class Mode { kAffine, kMxfp4 };
  int bits = 0;  // 0 = not quantized
  int group_size = 0;
  // kAffine: value = scale * q + bias, `.scales` and `.biases` of one float type.
  // kMxfp4: 4-bit e2m1 values in groups of 32, `.scales` one uint8 power-of-two exponent per group, no `.biases`.
  Mode mode = Mode::kAffine;
};

// A whole safetensors file, mapped read-only. `base` is page-aligned and `mapped_bytes` is a multiple
// of the page size, so MetalContext::wrap_no_copy takes them as they are.
struct Shard {
  std::string path;
  void *base = nullptr;
  uint64_t mapped_bytes = 0;
  uint64_t file_bytes = 0;
};

// The largest safetensors header this reader parses: 16 MiB. The format's own reader allows 100,000,000
// bytes (huggingface/safetensors, MAX_HEADER_SIZE). The largest header of the five MLX checkpoints this
// engine was checked on is 104,654 bytes (Qwen3.8-27B-4bit, first shard; Qwen3-8B-4bit: 103,454), about 80
// bytes a tensor, so 16 MiB still holds some 200,000 tensors in one file, while a hostile header cannot
// make the parser hold gigabytes.
constexpr uint64_t kMaxSafetensorsHeaderBytes = 16ull << 20;

class MlxCheckpoint {
 public:
  // nullptr plus `error` (file, tensor and value named) for a folder that cannot be read: a missing
  // or cut file, a header larger than kMaxSafetensorsHeaderBytes or one that disagrees with the file
  // size, or an unsupported quantization.
  static std::unique_ptr<MlxCheckpoint> open(const std::string &dir, std::string *error);
  virtual ~MlxCheckpoint() = default;
  virtual const std::vector<Shard> &shards() const = 0;
  virtual const TensorInfo *find(const std::string &name) const = 0;  // nullptr when absent
  virtual std::vector<std::string> names() const = 0;                 // sorted
  // The quantization of one module ("model.layers.0.self_attn.q_proj"): the per-module entry of
  // config.json when there is one, else the default; bits = 0 when the module has no `.scales` tensor.
  virtual Quantization quantization_of(const std::string &module) const = 0;
  virtual Quantization default_quantization() const = 0;  // config.json's model-wide entry
  virtual uint64_t weight_bytes() const = 0;  // the sum over all tensors
};

}  // namespace tnd::metal
