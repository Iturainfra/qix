#include "csrc/metal/metal_context.h"

#include "csrc/metal/embedded_shaders.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <unistd.h>

#include <cctype>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>

namespace tnd::metal {
namespace {

std::string text(NSError *e) { return e ? std::string(e.localizedDescription.UTF8String) : "unknown error"; }

// Pastes quoted includes into one source, each file once.
void flatten(const std::string &file, std::set<std::string> &seen, std::ostream &out) {
  if (!seen.insert(file).second) return;
  const auto it = embedded_shaders().find(file);
  if (it == embedded_shaders().end()) throw std::runtime_error("metal shader not in this build: " + file);
  std::istringstream in(it->second);
  std::string line;
  while (std::getline(in, line)) {
    const size_t p = line.find_first_not_of(" \t");
    if (p != std::string::npos && line.compare(p, 8, "#include") == 0) {
      const size_t a = line.find('"', p);
      const size_t b = a == std::string::npos ? a : line.find('"', a + 1);
      if (b != std::string::npos) {
        flatten(line.substr(a + 1, b - a - 1), seen, out);
        continue;
      }
    }
    if (line.find("#pragma once") == std::string::npos) out << line << '\n';
  }
}

class StreamImpl final : public Stream {
 public:
  explicit StreamImpl(id<MTLCommandQueue> q) {
    @autoreleasepool {
      cb_ = [q commandBuffer];
      enc_ = [cb_ computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    }
    if (!cb_ || !enc_) throw std::runtime_error("metal: no command buffer");
  }
  // Metal asserts when an encoder is freed before endEncoding.
  ~StreamImpl() override { if (enc_) [enc_ endEncoding]; }
  void set_pipeline(const Pipeline &p) override {
    [enc_ setComputePipelineState:(__bridge id<MTLComputePipelineState>)p.handle];
  }
  void set_buffer(const Buffer &b, int i) override {
    [enc_ setBuffer:(__bridge id<MTLBuffer>)b.handle offset:b.offset atIndex:i];
  }
  void set_bytes(const void *d, size_t n, int i) override { [enc_ setBytes:d length:n atIndex:i]; }
  void set_threadgroup_memory(size_t n, int i) override { [enc_ setThreadgroupMemoryLength:n atIndex:i]; }
  void dispatch_threads(Size3 g, Size3 t) override {
    [enc_ dispatchThreads:MTLSizeMake(g.x, g.y, g.z) threadsPerThreadgroup:MTLSizeMake(t.x, t.y, t.z)];
  }
  void dispatch_threadgroups(Size3 g, Size3 t) override {
    [enc_ dispatchThreadgroups:MTLSizeMake(g.x, g.y, g.z) threadsPerThreadgroup:MTLSizeMake(t.x, t.y, t.z)];
  }
  void barrier() override { [enc_ memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
  void commit() override {
    if (!enc_) return;
    [enc_ endEncoding];
    enc_ = nil;
    [cb_ commit];
  }
  bool wait(std::string *error) override {
    commit();
    [cb_ waitUntilCompleted];
    if (cb_.status == MTLCommandBufferStatusCompleted) return true;
    if (error) *error = text(cb_.error);
    return false;
  }
  double gpu_seconds() const override { return cb_.GPUEndTime - cb_.GPUStartTime; }

 private:
  id<MTLCommandBuffer> cb_ = nil;
  id<MTLComputeCommandEncoder> enc_ = nil;
};

class ContextImpl final : public MetalContext {
 public:
  explicit ContextImpl(id<MTLDevice> d) : dev_(d) {
    queue_ = [dev_ newCommandQueue];
    if (!queue_) throw std::runtime_error("metal: no command queue");
    if (@available(macOS 15.0, *)) {
      MTLResidencySetDescriptor *desc = [MTLResidencySetDescriptor new];
      resident_ = [dev_ newResidencySetWithDescriptor:desc error:nil];
      if (resident_) [queue_ addResidencySet:resident_];
    }
    info_.name = dev_.name.UTF8String;
    if (@available(macOS 14.0, *)) info_.architecture = dev_.architecture.name.UTF8String;
    info_.recommended_working_set_bytes = dev_.recommendedMaxWorkingSetSize;
    info_.max_buffer_bytes = dev_.maxBufferLength;
    info_.max_threadgroup_memory_bytes = dev_.maxThreadgroupMemoryLength;
    info_.physical_memory_bytes = NSProcessInfo.processInfo.physicalMemory;
    const std::string prefix = "applegpu_g";
    if (info_.architecture.rfind(prefix, 0) == 0) {
      size_t i = prefix.size();
      for (; i < info_.architecture.size() && std::isdigit(static_cast<unsigned char>(info_.architecture[i])); ++i)
        info_.architecture_generation = info_.architecture_generation * 10 + (info_.architecture[i] - '0');
      if (i < info_.architecture.size()) info_.architecture_tier = info_.architecture[i];
    }
  }
  const DeviceInfo &info() const override { return info_; }

  Buffer allocate(uint64_t bytes) override {
    if (bytes == 0 || bytes > info_.max_buffer_bytes) return {};
    id<MTLBuffer> b = [dev_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b) return {};
    std::memset(b.contents, 0, bytes);
    return keep(b);
  }
  Buffer wrap_no_copy(void *base, uint64_t bytes, std::string *error) override {
    const uint64_t page = static_cast<uint64_t>(getpagesize());
    std::string why;
    if (reinterpret_cast<uintptr_t>(base) % page != 0 || bytes % page != 0 || bytes == 0)
      why = "base and length must be non-zero multiples of the page size";
    else if (bytes > info_.max_buffer_bytes)
      why = "larger than the device's maximum buffer";
    if (why.empty()) {
      id<MTLBuffer> b = [dev_ newBufferWithBytesNoCopy:base length:bytes
                                               options:MTLResourceStorageModeShared deallocator:nil];
      if (b) return keep(b);
      why = "the device refused the mapping";
    }
    if (error) *error = "metal no-copy buffer: " + why;
    return {};
  }
  void *contents(const Buffer &b) const override {
    return static_cast<char *>(((__bridge id<MTLBuffer>)b.handle).contents) + b.offset;
  }
  uint64_t allocated_bytes() const override { return dev_.currentAllocatedSize; }

  Pipeline pipeline(const std::string &file, const std::string &fn,
                    const std::vector<FunctionConstant> &constants) override {
    std::string key = file + "|" + fn;
    for (const auto &c : constants) {
      uint32_t bits = 0;
      if (c.kind == FunctionConstant::Kind::kBool) bits = c.b ? 1u : 0u;
      else std::memcpy(&bits, &c.i, sizeof bits);
      key += "|" + std::to_string(static_cast<int>(c.kind)) + ":" + std::to_string(c.index) + "=" + std::to_string(bits);
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (auto it = pipelines_.find(key); it != pipelines_.end()) return describe(it->second);
    @autoreleasepool {
      id<MTLLibrary> lib = library(file);
      MTLFunctionConstantValues *v = [MTLFunctionConstantValues new];
      for (const auto &c : constants) {
        const MTLDataType t = c.kind == FunctionConstant::Kind::kBool  ? MTLDataTypeBool
                              : c.kind == FunctionConstant::Kind::kInt ? MTLDataTypeInt : MTLDataTypeFloat;
        [v setConstantValue:&c.b type:t atIndex:c.index];
      }
      NSError *e = nil;
      id<MTLFunction> f = [lib newFunctionWithName:@(fn.c_str()) constantValues:v error:&e];
      if (!f) throw std::runtime_error("metal function " + fn + " in " + file + ": " + text(e));
      id<MTLComputePipelineState> p = [dev_ newComputePipelineStateWithFunction:f error:&e];
      if (!p) throw std::runtime_error("metal pipeline " + fn + " in " + file + ": " + text(e));
      pipelines_[key] = p;
      return describe(p);
    }
  }
  std::unique_ptr<Stream> new_stream() override { return std::make_unique<StreamImpl>(queue_); }

 private:
  static Pipeline describe(id<MTLComputePipelineState> p) {
    return {(__bridge void *)p, p.threadExecutionWidth, p.maxTotalThreadsPerThreadgroup};
  }
  Buffer keep(id<MTLBuffer> b) {
    std::lock_guard<std::mutex> lk(mu_);
    buffers_.push_back(b);
    if (@available(macOS 15.0, *)) {
      if (resident_) {
        [resident_ addAllocation:b];
        [resident_ commit];
      }
    }
    return {(__bridge void *)b, 0};
  }
  id<MTLLibrary> library(const std::string &file) {
    if (auto it = libraries_.find(file); it != libraries_.end()) return it->second;
    std::set<std::string> seen;
    std::ostringstream src;
    flatten(file, seen, src);
    NSError *e = nil;
    id<MTLLibrary> lib = [dev_ newLibraryWithSource:@(src.str().c_str()) options:[MTLCompileOptions new] error:&e];
    if (!lib) throw std::runtime_error("metal compile " + file + ": " + text(e));
    return libraries_[file] = lib;
  }

  id<MTLDevice> dev_;
  id<MTLCommandQueue> queue_ = nil;
  id<MTLResidencySet> resident_ API_AVAILABLE(macos(15.0)) = nil;
  DeviceInfo info_;
  std::mutex mu_;
  std::vector<id<MTLBuffer>> buffers_;
  std::map<std::string, id<MTLLibrary>> libraries_;
  std::map<std::string, id<MTLComputePipelineState>> pipelines_;
};

}  // namespace

std::unique_ptr<MetalContext> MetalContext::create(std::string *error) {
  @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    if (!d) {
      if (error) *error = "no Metal device";
      return nullptr;
    }
    return std::make_unique<ContextImpl>(d);
  }
}

}  // namespace tnd::metal
