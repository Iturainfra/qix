// read_model_spec (model_spec.h): one reader per config.json model_type, each a short function that
// fills ModelSpec. Whatever a reader needs and the config does not say is a refusal, never a guess.
//
// config.json is untrusted input: a refusal names the field, and prints its value only when the value
// is a number, a bool or a short string. An array or an object is named by its type.
#include "csrc/engine/model_spec.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace tnd::engine {
namespace {

namespace fs = std::filesystem;
using nlohmann::json;

struct Refusal : std::runtime_error {
  using std::runtime_error::runtime_error;
};

std::string shown(const json &v) {
  if (v.is_string()) {
    const std::string s = v.get<std::string>();
    return s.size() <= 64 ? v.dump() : json(s.substr(0, 64)).dump() + "...";
  }
  if (v.is_array()) return "an array of " + std::to_string(v.size());
  if (v.is_object()) return "an object";
  return v.dump();
}

// A JSON object and the path a refusal names it by ("config.json text_config").
struct Fields {
  const json &obj;
  std::string where;

  [[noreturn]] void refuse(const std::string &key, const std::string &why) const {
    throw Refusal(where + ": " + key + (obj.contains(key) ? " = " + shown(obj[key]) : "") + " " + why);
  }
  bool has(const std::string &key) const { return obj.contains(key) && !obj[key].is_null(); }
  const json &at(const std::string &key) const {
    if (!has(key)) throw Refusal(where + ": " + key + " is missing");
    return obj[key];
  }
  int integer(const std::string &key) const {
    const json &v = at(key);
    const bool whole = v.is_number_integer() || v.is_number_unsigned();
    if (!whole || v.get<int64_t>() <= 0 || v.get<int64_t>() > std::numeric_limits<int32_t>::max())
      refuse(key, "is not a positive 32-bit integer");
    return static_cast<int>(v.get<int64_t>());
  }
  int integer_or(const std::string &key, int fallback) const { return has(key) ? integer(key) : fallback; }
  double number(const std::string &key) const {
    const json &v = at(key);
    const double d = v.is_number() ? v.get<double>() : 0.0;
    if (!(d > 0) || !std::isfinite(d) || d > std::numeric_limits<float>::max()) refuse(key, "is not a positive number");
    return d;
  }
  double number_or(const std::string &key, double fallback) const { return has(key) ? number(key) : fallback; }
  bool boolean_or(const std::string &key, bool fallback) const {
    if (!has(key)) return fallback;
    if (!obj[key].is_boolean()) refuse(key, "is not a bool");
    return obj[key].get<bool>();
  }
  std::string text_or(const std::string &key, const std::string &fallback) const {
    if (!has(key)) return fallback;
    if (!obj[key].is_string()) refuse(key, "is not a string");
    return obj[key].get<std::string>();
  }
  Fields child(const std::string &key) const {
    if (!at(key).is_object()) refuse(key, "is not an object");
    return {obj[key], where + " " + key};
  }
  // `key` must be absent, null or equal to `allowed`.
  void only(const std::string &key, const json &allowed, const std::string &why) const {
    if (has(key) && obj[key] != allowed) refuse(key, why);
  }
};

void add_eos(const Fields &f, std::vector<int32_t> *ids) {
  if (!f.has("eos_token_id")) return;
  const json &v = f.obj["eos_token_id"];
  for (const json &id : v.is_array() ? v : json::array({v})) {
    const bool whole = id.is_number_integer() || id.is_number_unsigned();
    if (!whole || id.get<int64_t>() < 0 || id.get<int64_t>() > std::numeric_limits<int32_t>::max())
      f.refuse("eos_token_id", "holds " + shown(id) + ", not a token id");
    const auto id32 = static_cast<int32_t>(id.get<int64_t>());
    if (std::find(ids->begin(), ids->end(), id32) == ids->end()) ids->push_back(id32);
  }
}

// -- what every reader shares ----------------------------------------------------------------

void read_common(const Fields &c, ModelSpec *s) {
  s->hidden_size = c.integer("hidden_size");
  s->vocab_size = c.integer("vocab_size");
  s->max_position_embeddings = c.integer("max_position_embeddings");
  s->rms_norm_eps = static_cast<float>(c.number("rms_norm_eps"));
  s->tie_word_embeddings = c.boolean_or("tie_word_embeddings", false);
}

void read_gated_mlp(const Fields &c, ModelSpec *s) {
  s->intermediate_size = c.integer("intermediate_size");
  c.only("hidden_act", "silu", "is not implemented (silu)");
}

void read_heads(const Fields &c, AttentionSpec *a, int hidden) {
  a->heads = c.integer("num_attention_heads");
  a->kv_heads = c.integer("num_key_value_heads");
  if (a->heads % a->kv_heads != 0) c.refuse("num_key_value_heads", "does not divide num_attention_heads");
  if (c.has("head_dim")) {
    a->head_dim = c.integer("head_dim");
  } else {
    if (hidden % a->heads != 0) c.refuse("num_attention_heads", "does not divide hidden_size, and head_dim is absent");
    a->head_dim = hidden / a->heads;
  }
  if (a->head_dim % 2 != 0) c.refuse("head_dim", "is odd: the rotation pairs dimensions");
}

// The rotation: rope_theta, then rope_scaling (or transformers 5's rope_parameters) for its type.
// `rotated` dimensions of a head rotate; the table has rotated / 2 entries, frequency theta^(-2i / rotated),
// as mlx-lm's initialize_rope (mlx_lm/models/rope_utils.py) builds it.
void read_rope(const Fields &c, int rotated, RopeSpec *r) {
  const bool nested = !c.has("rope_theta") && c.has("rope_parameters");
  const Fields theta_at = nested ? c.child("rope_parameters") : c;
  const double theta = theta_at.number("rope_theta");
  const int pairs = rotated / 2;
  r->inverse_frequencies.resize(pairs);
  // In float, as the Metal rope op computed its own table before it took one, so Qwen3's table is unchanged.
  const float base = static_cast<float>(theta);
  for (int i = 0; i < pairs; ++i)
    r->inverse_frequencies[i] = 1.0f / std::pow(base, static_cast<float>(2 * i) / static_cast<float>(rotated));
  r->scale = 1;

  const char *key = c.has("rope_scaling") ? "rope_scaling" : c.has("rope_parameters") ? "rope_parameters" : nullptr;
  if (!key) return;
  const Fields sc = c.child(key);
  const char *type_key = sc.has("rope_type") ? "rope_type" : "type";
  const std::string type = sc.text_or(type_key, "default");
  if (type == "default") return;
  if (type == "linear") {
    const double factor = sc.number("factor");
    for (float &f : r->inverse_frequencies) f = static_cast<float>(f / factor);
    return;
  }
  if (type != "yarn") sc.refuse(type_key, "is not implemented (default, linear, yarn)");
  // YaRN (arXiv 2309.00071), as Hugging Face's _compute_yarn_parameters: pairs below `low` keep their
  // frequency, pairs above `high` take frequency / factor, with a linear ramp between. `truncate`
  // (default true) rounds low down and high up; gpt-oss sets it false. mlx-lm's YarnRoPE always rounds.
  const double factor = sc.number("factor"), original = sc.number("original_max_position_embeddings");
  const double fast = sc.number_or("beta_fast", 32), slow = sc.number_or("beta_slow", 1);
  const double mscale = sc.number_or("mscale", 1);
  const double mscale_all = sc.has("mscale_all_dim") && sc.at("mscale_all_dim").is_number()
                                ? sc.at("mscale_all_dim").get<double>() : 0.0;
  const bool truncate = sc.boolean_or("truncate", true);
  const auto dim_of = [&](double rotations) {
    return rotated * std::log(original / (rotations * 2 * M_PI)) / (2 * std::log(theta));
  };
  double low = dim_of(fast), high = dim_of(slow);
  if (truncate) {
    low = std::floor(low);
    high = std::ceil(high);
  }
  low = std::max(low, 0.0);
  high = std::min(high, static_cast<double>(rotated - 1));
  if (high == low) high += 0.001;  // both references avoid the division by zero this way
  const auto get_mscale = [](double scale, double m) { return scale <= 1 ? 1.0 : 0.1 * m * std::log(scale) + 1.0; };
  for (int i = 0; i < pairs; ++i) {
    const double extra = 1.0 / std::pow(theta, 2.0 * i / rotated);
    const double keep = 1.0 - std::min(1.0, std::max(0.0, (i - low) / (high - low)));  // 1 = original frequency
    r->inverse_frequencies[i] = static_cast<float>(extra / factor * (1 - keep) + extra * keep);
  }
  r->scale = static_cast<float>(sc.has("attention_factor") ? sc.number("attention_factor")
                                                           : get_mscale(factor, mscale) / get_mscale(factor, mscale_all));
}

void all_layers(int n, MixerKind mixer, FfnKind ffn, ModelSpec *s) { s->layers.assign(n, LayerSpec{mixer, 0, ffn}); }

const json &layer_types(const Fields &c, int n) {
  const json &types = c.at("layer_types");
  if (!types.is_array() || static_cast<int>(types.size()) != n)
    c.refuse("layer_types", "does not list num_hidden_layers = " + std::to_string(n) + " entries");
  return types;
}

// -- one reader per family -----------------------------------------------------------------

// Qwen3 (mlx_lm/models/qwen3.py): q/k RMS norm per head; attention_bias puts a bias on q, k, v and o.
void read_qwen3(const Fields &c, ModelSpec *s) {
  read_common(c, s);
  read_gated_mlp(c, s);
  AttentionSpec &a = s->attention;
  read_heads(c, &a, s->hidden_size);
  a.qk_norm = true;
  a.qkv_bias = a.out_bias = c.boolean_or("attention_bias", false);
  c.only("use_sliding_window", false, "is not implemented: every layer reads the whole sequence here");
  read_rope(c, a.head_dim, &a.rope);
  all_layers(c.integer("num_hidden_layers"), MixerKind::kAttention, FfnKind::kGatedMlp, s);
}

// Qwen2 and Qwen2.5 (mlx_lm/models/qwen2.py): a bias on q, k and v, none on o; no q/k norm.
void read_qwen2(const Fields &c, ModelSpec *s) {
  read_common(c, s);
  read_gated_mlp(c, s);
  AttentionSpec &a = s->attention;
  read_heads(c, &a, s->hidden_size);
  a.qkv_bias = true;
  c.only("use_sliding_window", false, "is not implemented: every layer reads the whole sequence here");
  read_rope(c, a.head_dim, &a.rope);
  all_layers(c.integer("num_hidden_layers"), MixerKind::kAttention, FfnKind::kGatedMlp, s);
}

// gpt-oss (mlx_lm/models/gpt_oss.py): biased projections, a sink logit per head, YaRN, layers that
// alternate a sliding window and full attention, and a mixture of experts in every layer.
void read_gpt_oss(const Fields &c, ModelSpec *s) {
  read_common(c, s);
  AttentionSpec &a = s->attention;
  read_heads(c, &a, s->hidden_size);
  a.qkv_bias = a.out_bias = c.boolean_or("attention_bias", true);
  a.sinks = true;
  read_rope(c, a.head_dim, &a.rope);
  const int n = c.integer("num_hidden_layers");
  ExpertSpec &e = s->experts;
  e.experts = c.integer("num_local_experts");
  e.per_token = c.has("num_experts_per_tok") ? c.integer("num_experts_per_tok") : c.integer("experts_per_token");
  if (e.per_token > e.experts) c.refuse("num_experts_per_tok", "is more than num_local_experts");
  e.intermediate_size = c.integer("intermediate_size");
  e.bias = true;
  e.swiglu_limit = static_cast<float>(c.number("swiglu_limit"));
  all_layers(n, MixerKind::kAttention, FfnKind::kExperts, s);
  const int window = c.integer("sliding_window");
  const json &types = layer_types(c, n);
  for (int i = 0; i < n; ++i) {
    if (types[i] == "sliding_attention") s->layers[i].window = window;
    else if (types[i] != "full_attention")
      c.refuse("layer_types", "holds " + shown(types[i]) + " at " + std::to_string(i) +
                                  " (sliding_attention or full_attention)");
  }
}

// Qwen3.5, 3.6 and 3.8 (mlx_lm/models/qwen3_5.py): the text model sits in text_config. Three of every
// four layers are Gated DeltaNet, the fourth gated attention that rotates a part of each head. The vision
// tower is not read: its tensors sit outside the text model's prefix, and this engine serves text.
void read_qwen3_5(const Fields &top, ModelSpec *s) {
  const bool nested = top.has("text_config");
  const Fields c = nested ? top.child("text_config") : top;
  if (nested) s->tensor_prefix = "language_model.";
  if (c.integer_or("num_experts", 1) > 1)
    c.refuse("num_experts", "is not implemented: the mixture-of-experts variants of this family do not run here");
  read_common(c, s);
  if (!c.has("tie_word_embeddings")) s->tie_word_embeddings = top.boolean_or("tie_word_embeddings", false);
  read_gated_mlp(c, s);
  AttentionSpec &a = s->attention;
  read_heads(c, &a, s->hidden_size);
  a.qk_norm = true;
  a.qkv_bias = a.out_bias = c.boolean_or("attention_bias", false);
  a.output_gate = c.boolean_or("attn_output_gate", true);
  if (!a.output_gate) c.refuse("attn_output_gate", "is not implemented: mlx-lm's reference always gates");
  const Fields rp = c.has("rope_parameters") ? c.child("rope_parameters") : c;
  const double partial = rp.has("partial_rotary_factor") ? rp.number("partial_rotary_factor")
                                                         : c.number("partial_rotary_factor");
  const int rotated = static_cast<int>(a.head_dim * partial);
  if (partial > 1 || rotated < 2 || rotated % 2 != 0)
    rp.refuse("partial_rotary_factor", "gives " + std::to_string(rotated) + " rotated dimensions of " +
                                           std::to_string(a.head_dim));
  // Text positions are the same on every multimodal axis, so the sections rotate as one plain table.
  if (rp.has("mrope_section")) {
    const json &sec = rp.at("mrope_section");
    if (!sec.is_array() || sec.size() > 8) rp.refuse("mrope_section", "is not a short list");
    int sum = 0;
    for (const json &v : sec) sum += v.is_number_integer() ? v.get<int>() : -1000000;
    if (sum != rotated / 2)
      rp.refuse("mrope_section", "does not sum to the " + std::to_string(rotated / 2) + " rotated pairs");
  }
  read_rope(c, rotated, &a.rope);

  GatedDeltaSpec &g = s->gated_delta;
  g.key_heads = c.integer("linear_num_key_heads");
  g.value_heads = c.integer("linear_num_value_heads");
  g.key_dim = c.integer("linear_key_head_dim");
  g.value_dim = c.integer("linear_value_head_dim");
  g.conv_kernel = c.integer("linear_conv_kernel_dim");
  if (g.value_heads % g.key_heads != 0) c.refuse("linear_num_key_heads", "does not divide linear_num_value_heads");
  c.only("output_gate_type", "swish", "is not implemented (swish)");

  const int n = c.integer("num_hidden_layers");
  const int interval = c.integer_or("full_attention_interval", 0);
  all_layers(n, MixerKind::kGatedDelta, FfnKind::kGatedMlp, s);
  if (c.has("layer_types")) {
    const json &types = layer_types(c, n);
    for (int i = 0; i < n; ++i) {
      const bool full = types[i] == "full_attention";
      if (!full && types[i] != "linear_attention")
        c.refuse("layer_types", "holds " + shown(types[i]) + " at " + std::to_string(i) +
                                    " (linear_attention or full_attention)");
      // mlx-lm places the layers by the interval alone; a list that disagrees has no reference to match.
      if (interval > 0 && full != ((i + 1) % interval == 0))
        c.refuse("layer_types", "disagrees with full_attention_interval = " + std::to_string(interval) +
                                    " at layer " + std::to_string(i));
      if (full) s->layers[i].mixer = MixerKind::kAttention;
    }
  } else {
    if (interval == 0) c.refuse("full_attention_interval", "is missing, and so is layer_types");
    for (int i = interval - 1; i < n; i += interval) s->layers[i].mixer = MixerKind::kAttention;
  }
  add_eos(c, &s->eos_token_ids);
}

using Reader = void (*)(const Fields &, ModelSpec *);
const std::map<std::string, Reader> &readers() {
  static const std::map<std::string, Reader> table = {
      {"gpt_oss", read_gpt_oss}, {"qwen2", read_qwen2}, {"qwen3", read_qwen3}, {"qwen3_5", read_qwen3_5}};
  return table;
}

}  // namespace

std::vector<std::string> model_families() {
  std::vector<std::string> out;
  for (const auto &r : readers()) out.push_back(r.first);
  return out;
}

std::unique_ptr<ModelSpec> read_model_spec(const std::string &dir, std::string *error) {
  try {
    const std::string path = (fs::path(dir) / "config.json").string();
    std::ifstream in(path, std::ios::binary);
    if (!in) throw Refusal(path + ": cannot open");
    const json j = json::parse(in, nullptr, /*allow_exceptions=*/false);
    if (!j.is_object()) throw Refusal(path + ": not a JSON object");
    const Fields c{j, path};
    const std::string type = c.text_or("model_type", "");
    const auto it = readers().find(type);
    if (it == readers().end()) {
      std::string known;
      for (const std::string &f : model_families()) known += (known.empty() ? "" : ", ") + f;
      c.refuse("model_type", type.empty() ? "is missing" : "has no reader (" + known + ")");
    }
    auto spec = std::make_unique<ModelSpec>();
    spec->family = type;
    it->second(c, spec.get());
    add_eos(c, &spec->eos_token_ids);
    return spec;
  } catch (const Refusal &e) {
    if (error) *error = e.what();
  } catch (const std::exception &e) {
    if (error) *error = dir + ": " + e.what();
  }
  return nullptr;
}

std::string describe(const ModelSpec &s) {
  std::ostringstream o;
  int attention = 0, delta = 0, windowed = 0, experts = 0, window = 0;
  for (const LayerSpec &l : s.layers) {
    attention += l.mixer == MixerKind::kAttention;
    delta += l.mixer == MixerKind::kGatedDelta;
    windowed += l.window > 0;
    window = std::max(window, l.window);
    experts += l.ffn == FfnKind::kExperts;
  }
  const AttentionSpec &a = s.attention;
  o << "family " << s.family << (s.tensor_prefix.empty() ? "" : ", tensors under " + s.tensor_prefix) << "\n"
    << "layers " << s.layers.size() << ": " << attention << " attention (" << windowed << " with a window of "
    << window << "), " << delta << " gated delta, " << experts << " with experts\n"
    << "hidden " << s.hidden_size << ", intermediate " << s.intermediate_size << ", vocab " << s.vocab_size
    << ", context " << s.max_position_embeddings << ", eps " << s.rms_norm_eps
    << (s.tie_word_embeddings ? ", tied head" : "") << "\n"
    << "attention " << a.heads << " heads, " << a.kv_heads << " kv heads, head_dim " << a.head_dim
    << (a.qk_norm ? ", qk norm" : "") << (a.qkv_bias ? ", qkv bias" : "") << (a.out_bias ? ", out bias" : "")
    << (a.output_gate ? ", output gate" : "") << (a.sinks ? ", sinks" : "") << "\n"
    << "rope " << a.rope.inverse_frequencies.size() << " pairs, scale " << a.rope.scale;
  if (!a.rope.inverse_frequencies.empty())
    o << ", frequency " << a.rope.inverse_frequencies.front() << " .. " << a.rope.inverse_frequencies.back();
  o << "\n";
  if (delta)
    o << "gated delta " << s.gated_delta.key_heads << " key heads x " << s.gated_delta.key_dim << ", "
      << s.gated_delta.value_heads << " value heads x " << s.gated_delta.value_dim << ", conv "
      << s.gated_delta.conv_kernel << "\n";
  if (experts)
    o << "experts " << s.experts.experts << ", " << s.experts.per_token << " a token, intermediate "
      << s.experts.intermediate_size << (s.experts.bias ? ", bias" : "") << ", swiglu limit "
      << s.experts.swiglu_limit << "\n";
  o << "eos";
  for (int32_t id : s.eos_token_ids) o << " " << id;
  return o.str();
}

}  // namespace tnd::engine
