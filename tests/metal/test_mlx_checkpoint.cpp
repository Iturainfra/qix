#include "csrc/metal/mlx_checkpoint.h"

#include <gtest/gtest.h>
#include <stdlib.h>
#include <unistd.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>

namespace {

namespace fs = std::filesystem;
using nlohmann::json;
using tnd::metal::MlxCheckpoint;

struct TempDir {
  std::string path = (fs::temp_directory_path() / "tnd_mlx_XXXXXX").string();
  TempDir() { EXPECT_NE(::mkdtemp(path.data()), nullptr); }
  ~TempDir() { fs::remove_all(path); }
};

void write_file(const std::string &path, const std::string &bytes) {
  std::ofstream(path, std::ios::binary) << bytes;
}

std::string safetensors(const json &header, const std::string &data) {
  const std::string h = header.dump();
  std::string out;
  for (int i = 0; i < 8; ++i) out += static_cast<char>((h.size() >> (8 * i)) & 0xff);
  return out + h + data;
}

json tensor(const char *dtype, std::vector<int> shape, int begin, int end) {
  return {{"dtype", dtype}, {"shape", shape}, {"data_offsets", {begin, end}}};
}

json qwen3_config() {
  return {{"model_type", "qwen3"},      {"num_hidden_layers", 1},
          {"num_attention_heads", 4},   {"num_key_value_heads", 2},
          {"hidden_size", 64},          {"intermediate_size", 128},
          {"vocab_size", 100},          {"max_position_embeddings", 32},
          {"rms_norm_eps", 1e-6},       {"rope_theta", 1000000},
          {"eos_token_id", 7}};
}

TEST(MlxCheckpoint, ReadsShardedQuantizedFolder) {
  TempDir dir;
  json config = qwen3_config();
  config["quantization"] = {{"group_size", 64},
                            {"bits", 4},
                            {"a.proj", {{"group_size", 32}, {"bits", 8}}}};
  write_file(dir.path + "/config.json", config.dump());
  write_file(dir.path + "/generation_config.json", json{{"eos_token_id", {7, 9}}}.dump());
  write_file(dir.path + "/model.safetensors.index.json",
             json{{"weight_map",
                   {{"a.proj.scales", "one.safetensors"}, {"b.proj.scales", "two.safetensors"}}}}
                 .dump());
  write_file(dir.path + "/one.safetensors",
             safetensors({{"__metadata__", {{"format", "mlx"}}},
                          {"a.proj.scales", tensor("BF16", {2}, 0, 4)}},
                         "abcd"));
  write_file(dir.path + "/two.safetensors",
             safetensors({{"b.proj.scales", tensor("U32", {1, 2}, 0, 8)}}, "efghijkl"));

  std::string error;
  const auto ck = MlxCheckpoint::open(dir.path, &error);
  ASSERT_NE(ck, nullptr) << error;
  EXPECT_EQ(ck->default_quantization().bits, 4);
  EXPECT_EQ(ck->names(), (std::vector<std::string>{"a.proj.scales", "b.proj.scales"}));
  EXPECT_EQ(ck->weight_bytes(), 12u);
  EXPECT_EQ(ck->quantization_of("a.proj").bits, 8);
  EXPECT_EQ(ck->quantization_of("b.proj").group_size, 64);
  EXPECT_EQ(ck->quantization_of("c.proj").bits, 0);

  const auto *info = ck->find("b.proj.scales");
  ASSERT_NE(info, nullptr);
  const auto &shard = ck->shards().at(info->shard);
  EXPECT_EQ(shard.mapped_bytes % static_cast<uint64_t>(::getpagesize()), 0u);
  EXPECT_EQ(std::memcmp(static_cast<const char *>(shard.base) + info->offset, "efghijkl", 8), 0);
}

TEST(MlxCheckpoint, RefusesBrokenFolderAndNamesTheCause) {
  TempDir dir;
  const std::string weights = dir.path + "/model.safetensors";
  const auto refusal = [&] {
    std::string error;
    EXPECT_EQ(MlxCheckpoint::open(dir.path, &error), nullptr);
    return error;
  };
  write_file(dir.path + "/config.json", qwen3_config().dump());

  const std::string whole = safetensors({{"w", tensor("F32", {2}, 0, 8)}}, "abcdefgh");
  write_file(weights, whole.substr(0, whole.size() - 1));
  EXPECT_NE(refusal().find("truncated"), std::string::npos);
  write_file(weights, whole.substr(0, 20));
  EXPECT_NE(refusal().find("header length"), std::string::npos);

  write_file(weights, safetensors({{"w", tensor("F32", {2}, 8, 16)}}, "abcdefgh"));
  EXPECT_NE(refusal().find("[8,16]"), std::string::npos);

  // A header longer than the reader's limit is refused before it is parsed, and its size is named.
  std::string huge(8, '\0');
  const uint64_t len = tnd::metal::kMaxSafetensorsHeaderBytes + 1;
  for (int i = 0; i < 8; ++i) huge[i] = static_cast<char>((len >> (8 * i)) & 0xff);
  huge.resize(8 + len + 8, ' ');
  write_file(weights, huge);
  EXPECT_NE(refusal().find("over this reader's limit"), std::string::npos);

  json config = qwen3_config();
  config["quantization"] = {{"group_size", 64}, {"bits", 4}, {"mode", "fp8"}};
  write_file(dir.path + "/config.json", config.dump());
  EXPECT_NE(refusal().find("\"fp8\""), std::string::npos);
}

}  // namespace
