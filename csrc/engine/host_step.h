#pragma once
// The host side of an executor step, the same for every backend: memory planning, the sampling
// settings of each row, token masks, penalties and in-flight tokens. No GPU type appears here, so a
// CUDA executor can use it as the Metal one does (model_executor.cpp).
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "csrc/core/batch_assembler.h"
#include "csrc/engine/executor.h"
#include "csrc/server/forward_bridge.h"
#include "csrc/server/openai_schema.h"

namespace tnd::engine {

using Batch = tnd::BatchAssembler::AssembledBatch;

// 0 means "derive it from the model and this machine" (plan_memory).
struct ExecutorOptions {
  int32_t max_seq_len = 0;
  int32_t max_rows = 0;
  int32_t max_tokens_per_step = 0;
};

// What the model asks of memory, from its layers.
struct MemoryAsk {
  uint64_t budget = 0;      // the GPU memory the system lets this process use
  uint64_t max_buffer = 0;  // the largest single allocation
  uint64_t weights = 0;     // bytes the weights hold
  uint64_t kv_token_bytes = 0;  // KV bytes of one token, every attention layer together
  uint64_t row_bytes = 0;   // state bytes of one request slot, every recurrent layer together
  int32_t context = 0;      // the model's max_position_embeddings
};

// The pool and the rows, from the ask and the options. Throws std::runtime_error, naming the sizes,
// when not one block and one row fit. Fills every ExecutorLimits field but vocab_size.
//  * The KV pool holds attention layers only. A recurrent layer keeps one state per request slot
//    instead, max_rows of them, beside the pool.
//  * Pool and states take half of the memory the weights leave free, or less: the other half stays
//    with the rest of the machine. UNMEASURED split.
//  * Without max_rows, one row per kPoolTokensPerRow tokens of pool, and a row's state is charged to
//    those tokens. UNMEASURED: no concurrency run exists yet.
ExecutorLimits plan_memory(const MemoryAsk &ask, const ExecutorOptions &options);

// One row's sampling settings: the row's own when `rows` carries them, else the step's.
struct SampleSettings {
  float temperature = 0, top_p = 1, min_p = 0;
  int32_t top_k = 0;  // 0 = off
  uint64_t seed = 0;  // the noise key: the request's seed, or `unseeded` mixed with the request id
};
SampleSettings sample_settings(const tnd::server::ServerSamplingParams &step, const tnd::server::RowSampling *rows,
                               int row, uint64_t req_id, uint64_t unseeded);

// Copies the step's token masks into `out` [num_reqs, words]: `words` = ceil(head width / 32), while
// the batch's masks are `tokenizer_words` wide. An id the tokenizer does not have is allowed only in a
// row whose mask allows every id. False, and nothing written, when no row has a mask.
bool copy_token_masks(const Batch &b, int words, int tokenizer_words, uint32_t *out);

// Repetition, frequency and presence penalties by OpenAI's and Hugging Face's rules: repetition divides
// a positive logit and multiplies a negative one for every token of the prompt and the output;
// frequency and presence count output tokens only. Each penalty slot keeps its request's tokens.
class PenaltyBook {
 public:
  // Takes the token lists RowSampling seeds this step with.
  void seed(const tnd::server::RowSampling &r);
  // Applies them to `rows` logits rows of `vocab` 16-bit floats (bfloat16 when `bf16`, else half).
  void apply(const tnd::server::RowSampling &r, int rows, uint16_t *logits, int vocab, bool bf16) const;
  // Counts each penalised row's new token.
  void count(const tnd::server::RowSampling &r, int rows, const int32_t *tokens);

 private:
  struct History {
    std::set<int32_t> prompt;
    std::map<int32_t, int> outputs;
  };
  std::map<int32_t, History> slots_;
};

// The rows whose input token is still on the device (AssembledBatch::row_token_in_flight): source[t] is
// the device token store's index for the row's last token t, previous_slot * max_rows + the row's place
// in the previous step, and -1 for every other token. `previous` holds the req_ids of the step launched
// on `previous_slot`. False, and `source` untouched, when no row's token is in flight. Throws
// std::logic_error when a row says its token is in flight and the previous step did not sample it.
bool in_flight_sources(const Batch &b, int slot, int previous_slot, const std::vector<uint64_t> &previous,
                       int max_rows, int32_t *source);

// True when a row's mixer state must start from zero: its first token stands at position 0.
// fresh[i] for each row of `b`.
void fresh_rows(const Batch &b, int32_t *fresh);

}  // namespace tnd::engine
