#pragma once
// The Metal executor: an MLX checkpoint of any family read_model_spec knows, the ops of csrc/metal, one
// paged KV pool for its attention layers and one state table for its recurrent layers.
#include <cstdint>
#include <memory>
#include <string>

#include "csrc/engine/executor.h"
#include "csrc/engine/host_step.h"

namespace tnd {
namespace engine {

class ModelExecutor : public Executor {
public:
  // MTLDevice.currentAllocatedSize, sampled after every launch: the highest value so far.
  virtual uint64_t peak_memory_bytes() const = 0;
  // Seconds the GPU spent on the steps collected so far.
  virtual double gpu_seconds() const = 0;
};

// nullptr plus *error when the checkpoint or this machine cannot serve.
std::unique_ptr<ModelExecutor> make_model_executor(const std::string &model_dir, const ExecutorOptions &options,
                                                   std::string *error, const LoadProgress &progress = {});

}  // namespace engine
}  // namespace tnd
