#pragma once

// The host-work budget hook (tnd/plugin/work_budget.h) bound to the grammar
// compile service's gate (CompileGate, grammar_compile_lanes.h).
//
// A QUOTA-stage ADMISSION provider may carry a work-budget table in the last
// field of its table (tnd_admission_v1.work_budget). When it does, this file
// calls the table's `attach` once and installs a CompileGate whose `admit` and
// `done` call the table's `admit` and `done`. When it does not, nothing is
// installed and the compile path is exactly the one without plugins: the
// service's gate pointer stays null (grammar_compiler.cpp).
//
// What this binding does NOT do: it never calls `select`, `tick` or
// `on_cache`; it reports caps 0 (no CPU, memory, kill or cache ownership); of
// the grant it acts on `lane` only. work_budget.h says the same.

#include <cstdint>
#include <string>

#include "tnd/plugin/admission.h"
#include "tnd/plugin/work_budget.h"

namespace tnd {
namespace server {

class GrammarCompilerService;
struct CompileRequest;
struct CompileVerdict;
struct CompileUsage;

// The work-budget table a quota provider carries, or null: no provider, a
// table too old to hold the pointer (struct_size below 40 bytes), or a NULL
// pointer.
const tnd_work_budget_v0 *work_budget_of(const tnd_admission_v1 *quota);

// Installs the gate on `svc` when `quota` carries a work-budget table. Returns
// false, and installs nothing, when it carries none. Throws std::runtime_error
// when the table's `attach` returns a status other than TND_OK: the caller
// then builds no compile service, and every request with a grammar is
// answered 400 (fail closed: a configured budget that cannot run never serves
// compiles unbudgeted).
bool install_work_budget(GrammarCompilerService &svc, const tnd_admission_v1 *quota, void *ctx);

// The two mappings the gate makes, exposed for the tests. Neither throws.
CompileVerdict work_budget_admit(const tnd_work_budget_v0 *wb, void *ctx, const CompileRequest &r,
                                 uint32_t n_waiting, uint32_t n_http_workers);
void work_budget_done(const tnd_work_budget_v0 *wb, void *ctx, const CompileUsage &u,
                      uint32_t threads);

} // namespace server
} // namespace tnd
