#pragma once

// The model executor of qix-engine: the one seam between the C++ serving stack
// (ServeLoop, HttpServer, native_server.h) and a model that runs one step.
//
// The serving stack owns scheduling, KV block bookkeeping, batch assembly,
// tokenization and HTTP. The executor owns the weights, the KV pool memory, the
// forward and the sampler. NativeServer builds both of ServeLoop's forward forms
// from the two calls below:
//   * the async loop (AsyncForwardFns, forward_bridge.h): launch(step k+1) runs
//     before collect(step k), so the device never waits for the host between
//     steps;
//   * the synchronous loop (ForwardSampleFn): launch(slot 0), then collect(0).
//
// THREADING. Every call comes from one thread, ServeLoop's driver thread, and
// never two at once. limits() is also called before the driver starts, from the
// thread that builds NativeServer. An executor needs no lock for its own state.
//
// SLOTS. There are two slots, 0 and 1. Step k runs on slot k % 2 on the async
// loop and on slot 0 on the synchronous loop. A batch handed to launch() stays
// valid, with every array it points to, until collect() of the same slot returns.
// At most one step is in flight per slot.
//
// WHAT launch() MUST READ from `batch` (csrc/core/batch_assembler.h,
// AssembledBatch). All arrays are host memory owned by the serving stack:
//   * num_reqs, num_tokens: the rows and the flat token count of the step;
//   * token_ids [num_tokens], positions [num_tokens]: the input tokens and their
//     absolute positions, rows packed in batch order;
//   * query_start_loc [num_reqs + 1]: row i's tokens are
//     [query_start_loc[i], query_start_loc[i + 1]);
//   * seq_lens [num_reqs]: tokens of row i in the KV cache after this step;
//   * block_table [num_reqs * max_blocks_per_seq]: row i's KV block ids, where
//     max_blocks_per_seq = ceil(limits().max_seq_len / limits().block_size);
//   * slot_mapping [num_tokens]: the KV slot (block * block_size + offset) each
//     new token writes; -1 means write nothing;
//   * sample_indices [num_reqs]: the flat token index row i samples from;
//   * req_ids [num_reqs]: the request of each row, echoed back by collect();
//   * row_token_in_flight [num_reqs]: 1 when row i's input token is NOT on the
//     host. That happens on the async loop only: the row's request had a step in
//     flight when this one was launched, so its last sampled token was not
//     collected yet. token_ids holds a stale value for that row. The executor
//     MUST take the row's input token from its own device-side store of the
//     token it sampled last for that request (req_ids[i]). It is always 0 on the
//     synchronous loop;
//   * logit_bitmasks [num_reqs * ceil(vocab/32)] with num_grammar_rows: the
//     structured-output token mask, bit 1 = allowed. With num_grammar_rows == 0
//     every row's mask is all ones and the executor CAN skip it.
//   * req_slot [num_reqs]: row i's request slot, in [0, max_rows), held from
//     admission until the request finishes, is cancelled or is preempted. Set
//     when limits().request_slots is true, null otherwise. A request that
//     comes back after a preemption starts again at position 0.
// Fields this interface does not list (cascade, window ring, convoy, spec,
// embedding) stay at their off values: NativeServer runs no speculation, no EP
// convoy and no embedding task.
//
// SAMPLING. `step` holds the shared settings when rows->uniform is true, and row
// 0's otherwise. `rows` (forward_bridge.h, RowSampling) holds every row's own
// temperature, top_p, top_k, min_p, seed, ignore_eos and penalties, in batch row
// order. rows is null only on an empty batch.
//
// OUTPUT. collect(slot, req_ids, tokens, finished) waits for the step launched
// on `slot` and writes one entry per batch row, in the batch's row order:
// req_ids[i] = batch.req_ids[i], tokens[i] = the token sampled for row i, and
// finished[i] = true when that token is one of the model's end-of-sequence ids
// and rows->ignore_eos[i] is 0. It returns the row count (batch.num_reqs). The
// output buffers hold limits().max_rows entries. Every row gets an entry, a
// prompt chunk that is not the prompt's last one too, as the Python runner does
// (python/tnd/model_runner.py samples every row).
//
// ERRORS. A throw from launch() or collect() is a forward failure: ServeLoop
// fails the step's requests, closes acceptance and NativeServer stops its HTTP
// listener. The process then exits non-zero (qix_engine_main.cpp).

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "csrc/core/batch_assembler.h"
#include "csrc/server/forward_bridge.h"
#include "csrc/server/openai_schema.h"

namespace tnd {
namespace engine {

// What the executor can serve, measured or derived by the executor from the
// model and the machine. NativeServer sizes ServeLoop from these values alone.
struct ExecutorLimits {
  int32_t vocab_size = 0;           // the LM head's logits width
  int32_t block_size = 0;           // tokens per KV block
  int32_t num_blocks = 0;           // KV blocks in the pool
  int32_t max_rows = 0;             // rows (requests) one step can hold
  int32_t max_tokens_per_step = 0;  // flat tokens one step can hold
  int32_t max_seq_len = 0;          // prompt + output tokens of one request
  uint64_t weight_bytes = 0;        // memory the weights hold
  uint64_t kv_pool_bytes = 0;       // memory the KV pool of num_blocks holds
  uint64_t state_bytes = 0;         // memory the per-request states of max_rows requests hold
  // The model keeps a state per request beside the KV pool (a recurrent layer), one row of a table
  // of max_rows. The serving loop must then hand each request a slot of that table
  // (ServeLoop::set_request_slots) and every batch carries it (AssembledBatch::req_slot).
  bool request_slots = false;
  // A prefix hit may skip the tokens it covers. False when skipping them would skip a recurrent
  // state that nothing saved; the serving loop then runs with caching off.
  bool prefix_caching = true;
};

// What the executor knows about the machine and the weights, for a reader of
// /tnd/engine_info. "" and 0 mean unknown.
struct ExecutorFacts {
  std::string gpu;            // the device's name
  uint64_t budget_bytes = 0;  // the GPU memory the system lets one process use
  int32_t quant_bits = 0;     // 0 too when the weights are not quantized
  int32_t quant_group_size = 0;
};

// "" when every value can size a ServeLoop, else why not.
std::string limits_problem(const ExecutorLimits &l);

class Executor {
public:
  virtual ~Executor() = default;
  virtual const ExecutorLimits &limits() const = 0;
  // Read once by NativeServer, before the driver starts.
  virtual ExecutorFacts facts() const { return {}; }
  // Enqueue the forward and the sampling of `batch` on `slot` (0 or 1) and
  // return without waiting for the result.
  virtual void launch(const tnd::BatchAssembler::AssembledBatch &batch,
                      const tnd::server::ServerSamplingParams &step,
                      const tnd::server::RowSampling *rows, int32_t slot) = 0;
  // Wait for the step launched on `slot` and fill its outputs; returns the row count.
  virtual int32_t collect(int32_t slot, uint64_t *req_ids, int32_t *tokens, bool *finished) = 0;
};

// Weight bytes placed for the GPU over the total, 0 to 1. It never decreases,
// and reaches 1 once every weight is placed. Called on the loading thread.
using LoadProgress = std::function<void(double)>;

// The executor for the checkpoint in `model_dir`. Returns nullptr and sets
// *error when this build has no executor for it, or it cannot load.
std::unique_ptr<Executor> make_executor(const std::string &model_dir, std::string *error,
                                        const LoadProgress &progress = {});

}  // namespace engine
}  // namespace tnd
