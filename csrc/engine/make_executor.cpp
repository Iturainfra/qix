// make_executor() for the Metal build: an MLX checkpoint of a family read_model_spec knows.
// A folder the Metal reader refuses gets its reason back, and qix-engine exits.
#include "csrc/engine/executor.h"
#include "csrc/engine/model_executor.h"

namespace tnd {
namespace engine {

std::unique_ptr<Executor> make_executor(const std::string &model_dir, std::string *error,
                                        const LoadProgress &progress) {
  return make_model_executor(model_dir, ExecutorOptions{}, error, progress);
}

}  // namespace engine
}  // namespace tnd
