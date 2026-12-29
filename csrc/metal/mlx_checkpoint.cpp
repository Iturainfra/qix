#include "csrc/metal/mlx_checkpoint.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace tnd::metal {
namespace {

namespace fs = std::filesystem;
using nlohmann::json;

// Thrown inside this file only; open() turns it into `error`.
struct Refusal : std::runtime_error {
  using std::runtime_error::runtime_error;
};

[[noreturn]] void refuse(const std::string &where, const std::string &what) {
  throw Refusal(where + ": " + what);
}

// The folder is untrusted, so a refusal prints a value only when it is short: a number, a bool, or a
// string of at most 64 characters. An array or an object is named by its type, never printed.
std::string shown(const json &v) {
  if (v.is_string()) {
    const std::string s = v.get<std::string>();
    return s.size() <= 64 ? json(s).dump() : json(s.substr(0, 64)).dump() + "...";
  }
  if (v.is_array()) return "an array of " + std::to_string(v.size());
  if (v.is_object()) return "an object";
  return v.dump();
}
// A tensor or module name from a header, cut the same way.
std::string named(const std::string &name) { return name.size() <= 128 ? name : name.substr(0, 128) + "..."; }

json parse_object(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) refuse(path, "cannot open");
  json j = json::parse(in, nullptr, /*allow_exceptions=*/false);
  if (!j.is_object()) refuse(path, "not a JSON object");
  return j;
}

// A JSON integer in [0, INT64_MAX]; a float, a negative or a larger unsigned value is refused.
int64_t non_negative(const json &v, const std::string &where, const std::string &key) {
  const bool ok = v.is_number_unsigned()
                      ? v.get<uint64_t>() <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())
                      : v.is_number_integer() && v.get<int64_t>() >= 0;
  if (!ok) refuse(where, key + " = " + shown(v) + " is not a non-negative integer");
  return v.get<int64_t>();
}

const json &member(const json &obj, const std::string &where, const char *key) {
  const auto it = obj.find(key);
  if (it == obj.end()) refuse(where, std::string(key) + " is missing");
  return *it;
}

int positive_int(const json &obj, const std::string &where, const char *key) {
  const json &v = member(obj, where, key);
  const int64_t n = non_negative(v, where, key);
  if (n == 0 || n > std::numeric_limits<int32_t>::max())
    refuse(where, std::string(key) + " = " + shown(v) + " is out of range");
  return static_cast<int>(n);
}

// One entry of config.json's "quantization". `inherit` is the model-wide mode: mlx-lm's own default
// for a per-module entry without "mode" is affine (nn.QuantizedLinear), so only the top entry has one.
Quantization parse_quantization(const json &q, const std::string &where, const std::string &key) {
  if (!q.is_object()) refuse(where, key + " = " + shown(q) + " is not an object");
  Quantization out;
  if (q.contains("mode")) {
    if (q["mode"] == "mxfp4") out.mode = Quantization::Mode::kMxfp4;
    else if (q["mode"] != "affine") refuse(where, key + ".mode = " + shown(q["mode"]) + " is unsupported (affine, mxfp4)");
  }
  out.bits = positive_int(q, where + " " + key, "bits");
  out.group_size = positive_int(q, where + " " + key, "group_size");
  if (out.mode == Quantization::Mode::kMxfp4) {
    if (out.bits != 4 || out.group_size != 32)
      refuse(where, key + ": mxfp4 is 4 bits in groups of 32, not " + std::to_string(out.bits) + " bits in groups of " +
                        std::to_string(out.group_size));
    return out;
  }
  if (out.bits != 4 && out.bits != 8)
    refuse(where, key + ".bits = " + std::to_string(out.bits) + " is unsupported (4 or 8)");
  if (out.group_size != 32 && out.group_size != 64 && out.group_size != 128)
    refuse(where, key + ".group_size = " + std::to_string(out.group_size) +
                      " is unsupported (32, 64 or 128)");
  return out;
}

uint64_t dtype_size(const std::string &dtype) {
  static const std::map<std::string, uint64_t> sizes = {
      {"BOOL", 1}, {"U8", 1},  {"I8", 1},  {"U16", 2}, {"I16", 2}, {"F16", 2}, {"BF16", 2},
      {"U32", 4},  {"I32", 4}, {"F32", 4}, {"U64", 8}, {"I64", 8}, {"F64", 8}};
  const auto it = sizes.find(dtype);
  return it == sizes.end() ? 0 : it->second;
}

class Checkpoint final : public MlxCheckpoint {
 public:
  Checkpoint() = default;
  Checkpoint(const Checkpoint &) = delete;
  Checkpoint &operator=(const Checkpoint &) = delete;
  ~Checkpoint() override {
    for (const Shard &s : shards_)
      if (s.base) ::munmap(s.base, s.mapped_bytes);
  }

  const std::vector<Shard> &shards() const override { return shards_; }
  const TensorInfo *find(const std::string &name) const override {
    const auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
  }
  std::vector<std::string> names() const override {
    std::vector<std::string> out;
    out.reserve(tensors_.size());
    for (const auto &entry : tensors_) out.push_back(entry.first);
    return out;
  }
  Quantization quantization_of(const std::string &module) const override {
    if (!find(module + ".scales")) return {};
    const auto it = overrides_.find(module);
    return it == overrides_.end() ? default_ : it->second;
  }
  Quantization default_quantization() const override { return default_; }
  uint64_t weight_bytes() const override { return weight_bytes_; }

  void load(const std::string &dir) {
    load_quantization(dir);
    load_weights(dir);
  }

 private:
  void load_quantization(const std::string &dir) {
    const std::string path = (fs::path(dir) / "config.json").string();
    const json j = parse_object(path);
    if (!j.contains("quantization") || j["quantization"].is_null()) return;
    const json &q = j["quantization"];
    default_ = parse_quantization(q, path, "quantization");
    for (const auto &item : q.items()) {
      if (item.key() == "bits" || item.key() == "group_size" || item.key() == "mode") continue;
      const std::string key = "quantization[\"" + named(item.key()) + "\"]";
      overrides_[item.key()] = item.value() == false ? Quantization{} : parse_quantization(item.value(), path, key);
    }
  }

  void load_weights(const std::string &dir) {
    const fs::path index = fs::path(dir) / "model.safetensors.index.json";
    if (!fs::exists(index)) {
      add_shard((fs::path(dir) / "model.safetensors").string());
    } else {
      const std::string path = index.string();
      const json j = parse_object(path);
      const json &map = member(j, path, "weight_map");
      if (!map.is_object() || map.empty()) refuse(path, "weight_map is not a non-empty object");
      std::set<std::string> files;
      for (const auto &item : map.items()) {
        const std::string file = item.value().is_string() ? item.value().get<std::string>() : "";
        // A shard is a file of this folder, never a path out of it.
        if (file.empty() || file.find('/') != std::string::npos || file == "." || file == "..")
          refuse(path, "weight_map[\"" + named(item.key()) + "\"] = " + shown(item.value()) + " is not a file name");
        files.insert(file);
      }
      for (const std::string &file : files) {
        const std::string shard = (fs::path(dir) / file).string();
        for (const std::string &name : add_shard(shard))
          if (!map.contains(name) || map[name] != file)
            refuse(shard, "tensor " + named(name) + " is not mapped to this file by " + path);
      }
      for (const auto &item : map.items())
        if (!tensors_.count(item.key()))
          refuse(path, "tensor " + named(item.key()) + " is not in " + named(item.value().get<std::string>()));
    }

    const std::string suffix = ".scales";
    for (const auto &entry : tensors_) {
      const std::string &name = entry.first;
      if (name.size() <= suffix.size() ||
          name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0)
        continue;
      const std::string module = name.substr(0, name.size() - suffix.size());
      if (quantization_of(module).bits == 0)
        refuse((fs::path(dir) / "config.json").string(),
               "tensor " + named(name) + " exists but quantization gives " + named(module) + " no bits");
    }
  }

  // Maps one file, records its tensors and returns their names.
  std::vector<std::string> add_shard(const std::string &path) {
    shards_.push_back(Shard{path, nullptr, 0, 0});
    Shard &shard = shards_.back();
    const int index = static_cast<int>(shards_.size()) - 1;

    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) refuse(path, std::string("cannot open: ") + std::strerror(errno));
    struct stat st {};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 8) {
      ::close(fd);
      refuse(path, "not a regular file of at least 8 bytes");
    }
    const auto size = static_cast<uint64_t>(st.st_size);
    const auto page = static_cast<uint64_t>(::getpagesize());
    const uint64_t mapped = (size + page - 1) / page * page;
    void *base = ::mmap(nullptr, mapped, PROT_READ, MAP_PRIVATE, fd, 0);
    const int map_errno = errno;
    ::close(fd);
    if (base == MAP_FAILED) refuse(path, std::string("cannot map: ") + std::strerror(map_errno));
    shard.base = base;
    shard.mapped_bytes = mapped;
    shard.file_bytes = size;

    const auto *bytes = static_cast<const unsigned char *>(base);
    uint64_t header_len = 0;
    for (int i = 7; i >= 0; --i) header_len = (header_len << 8) | bytes[i];
    if (header_len > kMaxSafetensorsHeaderBytes)
      refuse(path, "header length " + std::to_string(header_len) + " is over this reader's limit of " +
                       std::to_string(kMaxSafetensorsHeaderBytes) + " bytes");
    if (header_len > size - 8)
      refuse(path, "header length " + std::to_string(header_len) + " exceeds the file size " +
                       std::to_string(size));
    const json header =
        json::parse(bytes + 8, bytes + 8 + header_len, nullptr, /*allow_exceptions=*/false);
    if (!header.is_object()) refuse(path, "header is not a JSON object");
    const uint64_t data_start = 8 + header_len;
    const uint64_t data_bytes = size - data_start;

    std::vector<std::string> added;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;  // [begin, end) of each non-empty tensor
    for (const auto &item : header.items()) {
      if (item.key() == "__metadata__") continue;
      const std::string where = path + " tensor " + named(item.key());
      const json &e = item.value();
      if (!e.is_object()) refuse(where, "entry is not an object");

      TensorInfo t;
      t.shard = index;
      const json &dtype = member(e, where, "dtype");
      t.dtype = dtype.is_string() ? dtype.get<std::string>() : "";
      uint64_t need = dtype_size(t.dtype);
      if (need == 0) refuse(where, "dtype = " + shown(dtype) + " is unknown");

      const json &shape = member(e, where, "shape");
      if (!shape.is_array()) refuse(where, "shape = " + shown(shape) + " is not an array");
      if (shape.size() > 8) refuse(where, "shape has " + std::to_string(shape.size()) + " dimensions, more than 8");
      std::string dims;
      for (const json &v : shape) {
        const int64_t d = non_negative(v, where, "shape");
        t.shape.push_back(d);
        dims += (dims.empty() ? "" : ",") + std::to_string(d);
        if (d != 0 && need > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(d))
          refuse(where, "shape = [" + dims + "...] overflows");
        need *= static_cast<uint64_t>(d);
      }

      const json &offsets = member(e, where, "data_offsets");
      if (!offsets.is_array() || offsets.size() != 2)
        refuse(where, "data_offsets = " + shown(offsets) + " is not a pair");
      const auto begin = static_cast<uint64_t>(non_negative(offsets[0], where, "data_offsets"));
      const auto end = static_cast<uint64_t>(non_negative(offsets[1], where, "data_offsets"));
      const std::string pair = "[" + std::to_string(begin) + "," + std::to_string(end) + "]";
      if (begin > end || end > data_bytes)
        refuse(where, "data_offsets = " + pair + " is outside the " + std::to_string(data_bytes) +
                          " data bytes (truncated file?)");
      if (end - begin != need)
        refuse(where, "data_offsets = " + pair + " holds " + std::to_string(end - begin) +
                          " bytes, dtype and shape need " + std::to_string(need));
      t.offset = data_start + begin;
      t.bytes = need;
      if (need != 0) ranges.emplace_back(begin, end);

      weight_bytes_ += need;
      if (!tensors_.emplace(item.key(), std::move(t)).second)
        refuse(where, "is also in another shard");
      added.push_back(item.key());
    }

    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i)
      if (ranges[i].first < ranges[i - 1].second)
        refuse(path, "two tensors overlap at data offset " + std::to_string(ranges[i].first));
    return added;
  }

  Quantization default_;
  std::vector<Shard> shards_;
  std::map<std::string, TensorInfo> tensors_;
  std::map<std::string, Quantization> overrides_;
  uint64_t weight_bytes_ = 0;
};

}  // namespace

std::unique_ptr<MlxCheckpoint> MlxCheckpoint::open(const std::string &dir, std::string *error) {
  try {
    auto checkpoint = std::make_unique<Checkpoint>();
    checkpoint->load(dir);
    return checkpoint;
  } catch (const Refusal &e) {
    if (error) *error = e.what();
  } catch (const std::exception &e) {
    // Filesystem and allocation failures carry no folder of their own.
    if (error) *error = dir + ": " + e.what();
  }
  return nullptr;
}

}  // namespace tnd::metal
