// read_model_spec on small literal configs of every family it has a reader for, and the refusals that
// name the field a model needs and this engine does not run.
#include "csrc/engine/model_spec.h"

#include <gtest/gtest.h>
#include <stdlib.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>

namespace {

namespace fs = std::filesystem;
using nlohmann::json;
using namespace tnd::engine;

struct Folder {
  std::string path = (fs::temp_directory_path() / "tnd_spec_XXXXXX").string();
  Folder() { EXPECT_NE(::mkdtemp(path.data()), nullptr); }
  ~Folder() { fs::remove_all(path); }
  std::unique_ptr<ModelSpec> read(const json &config, std::string *error) {
    std::ofstream(path + "/config.json") << config.dump();
    return read_model_spec(path, error);
  }
};

json dense(const char *type) {
  return {{"model_type", type},          {"num_hidden_layers", 2},   {"num_attention_heads", 4},
          {"num_key_value_heads", 2},    {"hidden_size", 64},        {"intermediate_size", 96},
          {"vocab_size", 100},           {"max_position_embeddings", 256}, {"rms_norm_eps", 1e-6},
          {"rope_theta", 10000},         {"eos_token_id", 7},        {"hidden_act", "silu"}};
}

TEST(ModelSpec, ReadsEveryFamilyIntoOneForm) {
  Folder f;
  std::string error;

  auto qwen3 = f.read(dense("qwen3"), &error);
  ASSERT_NE(qwen3, nullptr) << error;
  EXPECT_EQ(qwen3->attention.head_dim, 16);
  EXPECT_TRUE(qwen3->attention.qk_norm);
  EXPECT_FALSE(qwen3->attention.qkv_bias);
  ASSERT_EQ(qwen3->attention.rope.inverse_frequencies.size(), 8u);
  EXPECT_FLOAT_EQ(qwen3->attention.rope.inverse_frequencies[1], 1.0f / std::pow(10000.0f, 2.0f / 16.0f));
  EXPECT_EQ(qwen3->eos_token_ids, (std::vector<int32_t>{7}));

  auto qwen2 = f.read(dense("qwen2"), &error);
  ASSERT_NE(qwen2, nullptr) << error;
  EXPECT_TRUE(qwen2->attention.qkv_bias);
  EXPECT_FALSE(qwen2->attention.out_bias);
  EXPECT_FALSE(qwen2->attention.qk_norm);

  json oss = dense("gpt_oss");
  oss.erase("hidden_act");
  oss.erase("intermediate_size");
  oss.update({{"intermediate_size", 32}, {"num_local_experts", 4}, {"num_experts_per_tok", 2}, {"swiglu_limit", 7.0},
              {"sliding_window", 8}, {"layer_types", {"sliding_attention", "full_attention"}},
              {"rope_scaling", {{"rope_type", "yarn"}, {"factor", 32.0}, {"beta_fast", 32.0}, {"beta_slow", 1.0},
                                {"original_max_position_embeddings", 64}, {"truncate", false}}}});
  auto gpt = f.read(oss, &error);
  ASSERT_NE(gpt, nullptr) << error;
  EXPECT_TRUE(gpt->attention.sinks);
  EXPECT_TRUE(gpt->attention.out_bias);
  EXPECT_EQ(gpt->layers[0].window, 8);
  EXPECT_EQ(gpt->layers[1].window, 0);
  EXPECT_EQ(gpt->layers[1].ffn, FfnKind::kExperts);
  EXPECT_EQ(gpt->experts.per_token, 2);
  // YaRN: the attention factor 0.1 ln(32) + 1, the first pair keeps its frequency, the last is divided.
  EXPECT_NEAR(gpt->attention.rope.scale, 0.1 * std::log(32.0) + 1, 1e-6);
  EXPECT_FLOAT_EQ(gpt->attention.rope.inverse_frequencies[0], 1.0f);
  EXPECT_NEAR(gpt->attention.rope.inverse_frequencies[7], std::pow(10000.0, -14.0 / 16) / 32, 1e-9);

  json text = dense("qwen3_5_text");
  text.update({{"num_hidden_layers", 4}, {"head_dim", 32}, {"full_attention_interval", 4},
               {"linear_num_key_heads", 2}, {"linear_num_value_heads", 4}, {"linear_key_head_dim", 16},
               {"linear_value_head_dim", 16}, {"linear_conv_kernel_dim", 4},
               {"layer_types", {"linear_attention", "linear_attention", "linear_attention", "full_attention"}},
               {"rope_parameters", {{"rope_type", "default"}, {"rope_theta", 1e7}, {"partial_rotary_factor", 0.25},
                                    {"mrope_section", {2, 1, 1}}}}});
  text.erase("rope_theta");
  auto hybrid = f.read({{"model_type", "qwen3_5"}, {"text_config", text}, {"eos_token_id", {7, 9}}}, &error);
  ASSERT_NE(hybrid, nullptr) << error;
  EXPECT_EQ(hybrid->tensor_prefix, "language_model.");
  EXPECT_EQ(hybrid->layers[0].mixer, MixerKind::kGatedDelta);
  EXPECT_EQ(hybrid->layers[3].mixer, MixerKind::kAttention);
  EXPECT_TRUE(hybrid->attention.output_gate);
  EXPECT_EQ(hybrid->attention.rope.inverse_frequencies.size(), 4u);  // a quarter of 32 dimensions rotate
  EXPECT_EQ(hybrid->gated_delta.value_heads, 4);
  EXPECT_EQ(hybrid->eos_token_ids, (std::vector<int32_t>{7, 9}));
}

TEST(ModelSpec, RefusesWhatItDoesNotRunAndNamesTheField) {
  Folder f;
  const auto refusal = [&](const json &config) {
    std::string error;
    EXPECT_EQ(f.read(config, &error), nullptr);
    return error;
  };
  json c = dense("llama");
  EXPECT_NE(refusal(c).find("model_type = \"llama\" has no reader"), std::string::npos);
  c = dense("qwen2");
  c["use_sliding_window"] = true;
  EXPECT_NE(refusal(c).find("use_sliding_window = true"), std::string::npos);
  c = dense("qwen3");
  c["rope_scaling"] = {{"rope_type", "longrope"}, {"factor", 4.0}};
  EXPECT_NE(refusal(c).find("rope_type = \"longrope\""), std::string::npos);
  c = dense("qwen3");
  c.erase("num_key_value_heads");
  EXPECT_NE(refusal(c).find("num_key_value_heads is missing"), std::string::npos);
  c = dense("qwen3");
  c["hidden_size"] = json::array({json::array({1, 2})});  // a nested value is named, never printed
  const std::string nested = refusal(c);
  EXPECT_NE(nested.find("hidden_size = an array of 1"), std::string::npos) << nested;
  c = dense("qwen3_5");
  c["num_experts"] = 64;
  EXPECT_NE(refusal(c).find("num_experts = 64"), std::string::npos);
}

}  // namespace
