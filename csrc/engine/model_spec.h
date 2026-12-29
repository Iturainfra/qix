#pragma once
// What a checkpoint is, in one form for every model family: read from config.json, never from the
// model's name. The executor walks `layers` and calls one op set per kind, so a new family is a new
// reader here plus, when it has a layer no other family has, one new kind with its op set.
// Plain C++: no GPU type appears here, so any backend can read it.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tnd::engine {

enum class MixerKind { kAttention, kGatedDelta };
enum class FfnKind { kGatedMlp, kExperts };

struct LayerSpec {
  MixerKind mixer = MixerKind::kAttention;
  int window = 0;  // attention only: a token reads this many positions, itself included; 0 = all
  FfnKind ffn = FfnKind::kGatedMlp;
};

struct RopeSpec {
  // One entry per rotated pair. Pairs past the end of the table are not rotated (partial rotation).
  std::vector<float> inverse_frequencies;
  float scale = 1;  // multiplies cos and sin (YaRN's attention factor)
};

struct AttentionSpec {
  int heads = 0, kv_heads = 0, head_dim = 0;
  bool qkv_bias = false, out_bias = false;
  bool qk_norm = false;
  bool output_gate = false;  // q_proj also makes a gate: out = sigmoid(gate) * attention, before o_proj
  bool sinks = false;        // one learned logit per head joins every softmax row (gpt-oss: self_attn.sinks)
  RopeSpec rope;
};

struct GatedDeltaSpec {  // Gated DeltaNet (Qwen3.5, 3.6, 3.8)
  int key_heads = 0, value_heads = 0, key_dim = 0, value_dim = 0;  // the dims are per head
  int conv_kernel = 0;
};

struct ExpertSpec {
  int experts = 0, per_token = 0, intermediate_size = 0;
  bool bias = false;
  float swiglu_limit = 0;  // gpt-oss's clamped SwiGLU
};

struct ModelSpec {
  std::string family;         // config.json model_type, for messages only
  std::string tensor_prefix;  // "" or "language_model."
  int hidden_size = 0, intermediate_size = 0, vocab_size = 0, max_position_embeddings = 0;
  float rms_norm_eps = 0;
  bool tie_word_embeddings = false;
  AttentionSpec attention;
  GatedDeltaSpec gated_delta;  // set when a layer uses it
  ExpertSpec experts;          // set when a layer uses it
  std::vector<LayerSpec> layers;
  // config.json's own eos_token_id (text_config's too). The full stop set is this plus
  // tnd::tokenize::Tokenizer::stop_token_ids(), which already reads tokenizer_config.json and
  // generation_config.json: the executor takes the union, so no second reader of those files exists.
  std::vector<int32_t> eos_token_ids;
};

// Reads config.json. nullptr plus `error`, naming the field and its value, for a model this engine
// cannot run: it never guesses a missing field.
std::unique_ptr<ModelSpec> read_model_spec(const std::string &dir, std::string *error);

// The model_type values read_model_spec has a reader for, sorted.
std::vector<std::string> model_families();

// One line per fact, for a person checking what was read: the layer pattern, the shapes, the rotation.
std::string describe(const ModelSpec &spec);

}  // namespace tnd::engine
