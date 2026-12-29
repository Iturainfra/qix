#pragma once
// The Metal device, its queue, its buffers and its compiled kernels, behind a plain C++ interface.
// Only metal_context.mm is Objective-C++: every op in csrc/metal is ordinary C++ over this header.
//
// Shaders are compiled from source at run time. Their text is built into the library
// (embedded_shaders.h). A file name, and a quoted #include, is a path under csrc/metal/shaders; each
// include is pasted in once. <metal_stdlib> style includes pass through.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tnd::metal {

enum class DType { kF16, kBF16, kF32, kI32, kU32 };
inline size_t dtype_size(DType t) { return t == DType::kF16 || t == DType::kBF16 ? 2 : 4; }

// A borrowed MTLBuffer plus a byte offset. The MetalContext that made it owns it.
struct Buffer {
  void *handle = nullptr;
  uint64_t offset = 0;
  explicit operator bool() const { return handle != nullptr; }
  Buffer at(uint64_t bytes) const { return {handle, offset + bytes}; }
};

struct DeviceInfo {
  std::string name;          // "Apple M4 Max"
  std::string architecture;  // "applegpu_g16s"
  uint64_t recommended_working_set_bytes = 0;
  uint64_t max_buffer_bytes = 0;
  uint64_t max_threadgroup_memory_bytes = 0;
  uint64_t physical_memory_bytes = 0;
  int architecture_generation = 0;  // 16 for applegpu_g16s; 0 when the name has another form
  char architecture_tier = 0;       // 's' for applegpu_g16s; 0 when unknown
};

// A function constant of a kernel, by index.
struct FunctionConstant {
  enum class Kind { kBool, kInt, kFloat } kind;
  int index;
  union { bool b; int32_t i; float f; };
  static FunctionConstant Bool(int index, bool v) { FunctionConstant c{Kind::kBool, index, {}}; c.b = v; return c; }
  static FunctionConstant Int(int index, int32_t v) { FunctionConstant c{Kind::kInt, index, {}}; c.i = v; return c; }
  static FunctionConstant Float(int index, float v) { FunctionConstant c{Kind::kFloat, index, {}}; c.f = v; return c; }
};

struct Size3 { size_t x = 1, y = 1, z = 1; };

struct Pipeline {
  void *handle = nullptr;
  size_t simd_width = 0;       // threadExecutionWidth: read it, do not assume 32
  size_t max_threads = 0;      // maxTotalThreadsPerThreadgroup
};

// One command buffer with one CONCURRENT compute encoder. Dispatches may overlap: call barrier()
// between a dispatch and the one that reads its output. Streams run on the queue in commit order.
class Stream {
 public:
  virtual ~Stream() = default;
  virtual void set_pipeline(const Pipeline &p) = 0;
  virtual void set_buffer(const Buffer &b, int index) = 0;
  virtual void set_bytes(const void *data, size_t len, int index) = 0;
  virtual void set_threadgroup_memory(size_t bytes, int index) = 0;
  virtual void dispatch_threads(Size3 grid, Size3 threadgroup) = 0;
  virtual void dispatch_threadgroups(Size3 groups, Size3 threadgroup) = 0;
  virtual void barrier() = 0;
  virtual void commit() = 0;
  // Waits for the GPU. False when the command buffer failed; `error` then says why.
  virtual bool wait(std::string *error) = 0;
  virtual double gpu_seconds() const = 0;  // valid after wait()
};

class MetalContext {
 public:
  static std::unique_ptr<MetalContext> create(std::string *error);
  virtual ~MetalContext() = default;
  virtual const DeviceInfo &info() const = 0;
  // Zero-filled shared memory. Empty Buffer when the device refuses the size.
  virtual Buffer allocate(uint64_t bytes) = 0;
  // Wraps page-aligned memory the caller keeps mapped for the context's life. `base` and `bytes`
  // must be multiples of the page size. Empty Buffer plus `error` on refusal: the caller then copies.
  virtual Buffer wrap_no_copy(void *base, uint64_t bytes, std::string *error) = 0;
  virtual void *contents(const Buffer &b) const = 0;  // already moved by b.offset
  virtual uint64_t allocated_bytes() const = 0;       // MTLDevice.currentAllocatedSize
  // Compiled once per (file, function, constants) and cached. Throws std::runtime_error with the
  // compiler's text: a kernel that does not compile is a bug, not a condition to handle.
  virtual Pipeline pipeline(const std::string &file, const std::string &function,
                            const std::vector<FunctionConstant> &constants = {}) = 0;
  virtual std::unique_ptr<Stream> new_stream() = 0;
};

}  // namespace tnd::metal
