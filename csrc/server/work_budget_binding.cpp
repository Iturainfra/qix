// The host-work budget hook bound to the compile gate (work_budget_binding.h).

#include "csrc/server/work_budget_binding.h"

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "csrc/plugin_host/plugin_host.h"
#include "csrc/server/grammar_compile_lanes.h"
#include "csrc/server/grammar_compiler.h"
#include "csrc/server/openai_schema.h"

namespace tnd {
namespace server {
namespace {

int64_t mono_ns() {
  return static_cast<int64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  std::chrono::steady_clock::now().time_since_epoch())
                                  .count());
}

uint32_t source_of(int kind) {
  switch (static_cast<GrammarSpec::Kind>(kind)) {
  case GrammarSpec::Kind::kJsonSchema: return TND_WORK_SRC_JSON_SCHEMA;
  case GrammarSpec::Kind::kJsonObject: return TND_WORK_SRC_JSON_OBJECT;
  case GrammarSpec::Kind::kRegex: return TND_WORK_SRC_REGEX;
  case GrammarSpec::Kind::kEbnf: return TND_WORK_SRC_EBNF;
  case GrammarSpec::Kind::kChoice: return TND_WORK_SRC_CHOICE;
  default: return 0;
  }
}

uint32_t lane_of(CompileLane l) {
  return l == CompileLane::kLong ? TND_WORK_LANE_LONG : TND_WORK_LANE_SHORT;
}

CompileVerdict refuse_500(const char *why) {
  CompileVerdict v;
  v.action = CompileVerdict::Action::kRefuse;
  v.status = 500;
  v.retry_after_ms = 1000;
  v.code = "tenant_compile_budget";
  v.reason = why;
  return v;
}

} // namespace

const tnd_work_budget_v0 *work_budget_of(const tnd_admission_v1 *quota) {
  if (quota == nullptr) return nullptr;
  if (quota->struct_size < offsetof(tnd_admission_v1, work_budget) + sizeof(void *)) return nullptr;
  return quota->work_budget;
}

CompileVerdict work_budget_admit(const tnd_work_budget_v0 *wb, void *ctx, const CompileRequest &r,
                                 uint32_t n_waiting, uint32_t n_http_workers) {
  if (wb->admit == nullptr) return CompileVerdict(); // a NULL call is the builtin: admit
  try {
    tnd_work_job job{};
    job.struct_size = sizeof(job);
    job.work_class = TND_WORK_GRAMMAR_COMPILE;
    job.job_id = r.job_id;
    job.source = source_of(r.source);
    job.lane = lane_of(r.lane);
    job.cache_state = TND_WORK_CACHE_MISS;
    if (r.cost_units > 0) {
      job.est_flags = TND_WORK_EST_CPU;
      // One cost unit is about one millisecond of one-thread compile (grammar_cost.h).
      job.est_cpu_ns = static_cast<uint64_t>(r.cost_units * 1e6);
    }
    job.text_bytes = r.text_bytes;
    job.deadline_ns = r.deadline_at_ns;
    job.arrival_ns = mono_ns();
    job.n_waiting = n_waiting;
    job.n_http_workers = n_http_workers;
    tnd_request_ctx empty{};
    empty.struct_size = sizeof(empty);
    empty.req_id = r.req_id;
    empty.tenant_id = r.owner;
    const tnd_request_ctx *rctx = r.rctx != nullptr ? r.rctx : &empty;
    tnd_admit_verdict v{};
    v.struct_size = sizeof(v);
    tnd_work_grant g{};
    g.struct_size = sizeof(g);
    tnd_ph_count_call(TND_KIND_ADMISSION); // plan P14: one count per provider call
    const tnd_status st = wb->admit(ctx, rctx, &job, &v, &g);
    if (st != TND_OK) {
      std::fprintf(stderr, "[TND-ADMISSION] work-budget provider returned status %d on a grammar "
                           "compile; answered 500 (fail closed)\n", static_cast<int>(st));
      return refuse_500("the structured-output constraint was not compiled: the compile budget "
                        "add-on failed");
    }
    CompileVerdict out;
    if (v.verdict == TND_ADMIT_ADMIT) {
      if (g.lane == TND_WORK_LANE_LONG) out.action = CompileVerdict::Action::kDemote;
      return out;
    }
    if (v.verdict == TND_ADMIT_DEGRADE) {
      out.action = CompileVerdict::Action::kDemote;
      return out;
    }
    v.reason[sizeof(v.reason) - 1] = '\0';
    out.action = CompileVerdict::Action::kRefuse;
    out.status = v.http_status != 0 ? static_cast<int>(v.http_status)
                                    : (v.verdict == TND_ADMIT_REJECT ? 403 : 503);
    out.retry_after_ms = v.retry_after_ms; // GrammarCompileRefused holds it at 1 s or more
    out.code = "tenant_compile_budget";
    out.reason = v.reason[0] ? v.reason
                             : "the structured-output constraint was not compiled: the compile "
                               "budget refused it";
    return out;
  } catch (...) {
    // Out of memory building the answer: fail closed, never admit unbudgeted.
    return refuse_500("the structured-output constraint was not compiled: the compile budget "
                      "check failed");
  }
}

void work_budget_done(const tnd_work_budget_v0 *wb, void *ctx, const CompileUsage &u,
                      uint32_t threads) {
  if (wb->done == nullptr) return;
  tnd_work_usage w{};
  w.struct_size = sizeof(w);
  w.outcome = u.compiled ? TND_WORK_DONE_OK
                         : (u.started ? TND_WORK_DONE_INVALID : TND_WORK_DONE_NEVER_RAN);
  w.threads = threads;
  w.lane = lane_of(u.lane);
  w.queue_wait_ns = u.waited.count() > 0 ? static_cast<uint64_t>(u.waited.count()) : 0;
  w.wall_ns = u.ran.count() > 0 ? static_cast<uint64_t>(u.ran.count()) : 0;
  tnd_ph_count_call(TND_KIND_ADMISSION);
  wb->done(ctx, u.job_id, u.req_id, u.owner, &w);
}

bool install_work_budget(GrammarCompilerService &svc, const tnd_admission_v1 *quota, void *ctx) {
  const tnd_work_budget_v0 *wb = work_budget_of(quota);
  if (wb == nullptr) return false;
  const CompileLaneOptions &lo = svc.lanes().options();
  const GrammarCompilerOptions &go = svc.options();
  const uint32_t threads = go.compile_threads > 0 ? static_cast<uint32_t>(go.compile_threads) : 1u;
  if (wb->attach != nullptr) {
    tnd_work_host_v0 host{};
    host.struct_size = sizeof(host);
    host.caps = 0;
    host.slots_long = lo.long_slots > 0 ? static_cast<uint32_t>(lo.long_slots) : 0u;
    host.slots_short = lo.slots > lo.long_slots ? static_cast<uint32_t>(lo.slots - lo.long_slots) : 0u;
    host.threads_per_slot = threads;
    const int64_t cap = svc.cache_limit_bytes();
    host.cache_limit_bytes = cap > 0 ? static_cast<uint64_t>(cap) : 0u;
    tnd_ph_count_call(TND_KIND_ADMISSION);
    const tnd_status st = wb->attach(ctx, &host);
    if (st != TND_OK)
      throw std::runtime_error("the compile budget add-on refused to attach (status " +
                               std::to_string(static_cast<int>(st)) +
                               "); structured output is off so no compile runs unbudgeted");
  }
  const uint32_t http_workers = lo.http_workers > 0 ? static_cast<uint32_t>(lo.http_workers) : 0u;
  CompileLanes *lanes = &svc.lanes();
  CompileGate gate;
  gate.admit = [wb, ctx, lanes, http_workers](const CompileRequest &r) {
    uint32_t waiting = 0;
    try {
      const CompileLanes::Stats st = lanes->stats();
      waiting = static_cast<uint32_t>(st.short_waiting + st.long_waiting);
    } catch (...) {
    }
    return work_budget_admit(wb, ctx, r, waiting, http_workers);
  };
  gate.done = [wb, ctx, threads](const CompileUsage &u) { work_budget_done(wb, ctx, u, threads); };
  gate.fail_closed = true; // an exception refuses the compile (500), never admits it unbudgeted
  svc.set_compile_gate(std::move(gate));
  std::fprintf(stderr,
               "[tnd] work-budget provider attached to grammar compiles: admit before each compile "
               "queues, done after it frees its slot; select, tick and on_cache are not called; "
               "caps 0; of the grant only lane is acted on\n");
  return true;
}

} // namespace server
} // namespace tnd
