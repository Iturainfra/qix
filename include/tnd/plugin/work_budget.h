/* work_budget.h -- host work a request causes before it reaches the GPU (version 0).
 *
 * Plan: docs/cpp_server/plans/plan-2026-12-27-tenant-limits-hooks-cpp_server.md.
 *
 * Version 0: the calls and structs here may change in a minor release
 * (tnd_plugin.h rule 5). The table is not a kind of its own. A plugin hands it
 * to the host through the last field of its QUOTA-stage ADMISSION table,
 * `tnd_admission_v1.work_budget` (admission.h). The host reads that field only
 * when the table's struct_size covers it and only from the provider whose
 * `stage` is TND_ADMIT_STAGE_QUOTA. The loader refuses a provider of any other
 * stage whose table names one, and refuses a table whose struct_size is below
 * TND_WORK_BUDGET_V0_MIN_SIZE or whose `version` is not TND_WORK_BUDGET_VERSION.
 * ADMISSION fails closed, so such a plugin stops the start.
 *
 * With no table the engine makes none of these calls and the compile path is
 * exactly the one without plugins.
 *
 * The one work class today is the structured-output grammar compile. Every call
 * runs on an HTTP worker thread or on the compile service's own threads, never
 * on the driver thread.
 *
 * What THIS host calls, and what it does not:
 *   - `attach`, once, when the compile service is built, before any `admit`.
 *     A status other than TND_OK turns structured output off for the process
 *     (every request that carries a grammar is answered 400), with one log line.
 *   - `admit`, once per compile that would take a place in a compile queue:
 *     after the schema bounds, the cost estimate and the lookup in the table of
 *     compiled grammars, before the compile queues. NOT called for a grammar
 *     already compiled, for a request that waits for another request's running
 *     compile of the same grammar, nor for a grammar the open cost limits refuse.
 *   - `done`, exactly once for every compile `admit` did not refuse, when the
 *     compile holds no slot any more. It follows the slot, not the waiting
 *     request: a request that gave up at its deadline while its compile ran is
 *     reported when that compile ends.
 *   - `select`, `tick` and `on_cache` are declared so the table's layout does not
 *     move when a later host calls them. This host never calls them; a provider
 *     may leave them NULL.
 *   - `tnd_work_host_v0.caps` is 0: this host measures neither CPU time nor
 *     memory per compile, cannot stop a running compile, and does not own the
 *     grammar cache. `cache_evict` and `job_stop` are NULL.
 *   - Of `tnd_work_grant`, only `lane` is acted on (LONG sends the compile to
 *     the long lane). The budgets, `flow_id`, `tick_ns`, `max_threads` and
 *     `flags` are not acted on.
 *   - `done` reports outcome OK, INVALID or NEVER_RAN. INVALID covers every
 *     compile that held a slot and ended with no grammar. JOINED, ABANDONED,
 *     KILLED and OOM are not reported by this host.
 *
 * Verdicts of `admit` (admission.h's tnd_admit_verdict):
 *   - ADMIT: the compile queues in the lane the estimate chose, or in the long
 *     lane when `grant->lane` is TND_WORK_LANE_LONG.
 *   - DEGRADE: the compile queues in the long lane.
 *   - HOLD, QUEUE, SHED, REJECT: the compile does not queue and no thread is
 *     made. The HTTP answer carries `http_status` (0: 403 for REJECT, else 503),
 *     Retry-After from `retry_after_ms` (held at 1 s or more), error code
 *     "tenant_compile_budget" and `reason` as the message. A 429 answer has
 *     error type "rate_limit_error". The verdict's extra `headers` are not sent.
 *     A refused compile gets no `done`.
 *   - A call that returns a status other than TND_OK refuses the compile with
 *     HTTP 500 and one log line: a broken budget provider fails closed.
 */
#ifndef TND_PLUGIN_WORK_BUDGET_H
#define TND_PLUGIN_WORK_BUDGET_H

#include <stddef.h>
#include <stdint.h>

#include "tnd/plugin/admission.h"
#include "tnd/plugin/request.h"
#include "tnd/plugin/tnd_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TND_WORK_BUDGET_VERSION 0u
/* The tnd_plugin.h ABI minor from which the engine calls the ADMISSION quota
 * stage and reads tnd_admission_v1.work_budget. A quota plugin that must know
 * it is asked checks host->abi_minor >= TND_WORK_BUDGET_ABI_MINOR in init: an
 * engine below it loads the plugin and never calls it. */
#define TND_WORK_BUDGET_ABI_MINOR 3u

#define TND_WORK_GRAMMAR_COMPILE 1u /* work_class */

#define TND_WORK_LANE_SHORT 1u
#define TND_WORK_LANE_LONG  2u

#define TND_WORK_SRC_JSON_SCHEMA 1u /* source: what the client sent */
#define TND_WORK_SRC_REGEX       2u
#define TND_WORK_SRC_EBNF        3u
#define TND_WORK_SRC_CHOICE      4u
#define TND_WORK_SRC_FORCED_TOOL 5u /* reserved: this host reports a forced tool as JSON_SCHEMA */
#define TND_WORK_SRC_JSON_OBJECT 6u /* any JSON object */

#define TND_WORK_CACHE_MISS     0u
#define TND_WORK_CACHE_INFLIGHT 1u /* reserved: this host does not call admit for a joined job */

/* What a host can measure and enforce (tnd_work_host_v0.caps, tnd_work_usage.measured). */
#define TND_WORK_CAP_CPU_TIME    0x01u /* cpu_ns covers every thread of the job */
#define TND_WORK_CAP_PEAK_RSS    0x02u /* peak_rss_bytes is the job's own */
#define TND_WORK_CAP_KILL        0x04u /* a running job can be stopped */
#define TND_WORK_CAP_RSS_LIMIT   0x08u /* rss_limit_bytes is enforced */
#define TND_WORK_CAP_THREADS     0x10u /* max_threads is honoured per job */
#define TND_WORK_CAP_DEMOTE      0x20u /* a running job's OS priority can be lowered */
#define TND_WORK_CAP_CACHE_OWNED 0x40u /* the host owns the cache: on_cache and cache_evict work */

/* est_flags of tnd_work_job: which est_* fields the host set. */
#define TND_WORK_EST_CPU    0x1u /* est_cpu_ns: from the open cost estimate (grammar_cost.h) */
#define TND_WORK_EST_PEAK   0x2u
#define TND_WORK_EST_RESULT 0x4u

/* One job, as the host knows it before it runs. Valid only during the call.
 * 104 bytes. */
typedef struct tnd_work_job {
  uint32_t struct_size;
  uint32_t work_class;       /* TND_WORK_* */
  uint64_t job_id;           /* unique in this process, never 0; `done` carries the same id */
  uint8_t  key[16];          /* reserved: zero in this host (no host-owned cache) */
  uint32_t source;           /* TND_WORK_SRC_* */
  uint32_t lane;             /* TND_WORK_LANE_*: the host's choice, from the estimate */
  uint32_t cache_state;      /* TND_WORK_CACHE_*; MISS in this host */
  uint32_t est_flags;        /* TND_WORK_EST_*: which est_* fields are set */
  uint64_t text_bytes;       /* bytes of the constraint text the client sent */
  uint64_t est_cpu_ns;       /* predicted one-thread compile time. This host derives it
                                from the open estimate: one cost unit is about one
                                millisecond of one-thread compile (grammar_cost.h) */
  uint64_t est_peak_bytes;   /* 0 in this host */
  uint64_t est_result_bytes; /* 0 in this host */
  uint64_t deadline_ns;      /* the request's stated deadline, CLOCK_MONOTONIC; 0 = none */
  int64_t  arrival_ns;       /* CLOCK_MONOTONIC when the host built this job */
  uint32_t n_waiting;        /* compiles waiting in both lanes now, all tenants */
  uint32_t n_http_workers;   /* HTTP workers the compile queues may hold; 0 = not known */
} tnd_work_job;

#define TND_WORK_GRANT_NO_CACHE 0x1u /* do not keep the result in the cache (not acted on here) */

/* The limits for one admitted job. The engine zeroes it and sets struct_size
 * before `admit`. Zero = no limit. 64 bytes. */
typedef struct tnd_work_grant {
  uint32_t struct_size;
  uint32_t lane;             /* 0 = keep the host's. LONG demotes. SHORT is ignored for a job
                                the host put in the long lane */
  uint64_t flow_id;          /* the queue the job belongs to; 0 = rctx->tenant_id */
  uint64_t wait_budget_ns;   /* longest time in the queue */
  uint64_t wall_budget_ns;   /* longest time in the slot */
  uint64_t cpu_budget_ns;    /* needs TND_WORK_CAP_CPU_TIME */
  uint64_t rss_limit_bytes;  /* needs TND_WORK_CAP_RSS_LIMIT */
  uint64_t tick_ns;          /* 0 = no tick calls for this job */
  uint32_t max_threads;      /* needs TND_WORK_CAP_THREADS */
  uint32_t flags;            /* TND_WORK_GRANT_* */
} tnd_work_grant;

/* The waiting jobs of one lane, as parallel arrays, and the flows that hold
 * slots now (`select`; not called by this host). 80 bytes. */
typedef struct tnd_work_queue {
  uint32_t struct_size;
  uint32_t work_class;
  uint32_t lane;             /* the lane whose slot is free */
  uint32_t n;                /* waiting jobs, >= 1 */
  uint32_t n_running;
  uint32_t slots_total;      /* slots of this lane */
  const uint64_t *job_id;
  const uint64_t *flow_id;
  const int64_t  *arrival_ns;
  const uint64_t *est_cpu_ns;
  const uint64_t *deadline_ns;
  const uint64_t *running_flow_id;  /* n_running entries */
  const int64_t  *running_start_ns; /* n_running entries */
} tnd_work_queue;
#define TND_WORK_PICK_NONE 0xFFFFFFFFu

#define TND_WORK_RUNNING        0u /* tick only */
#define TND_WORK_DONE_OK        1u
#define TND_WORK_DONE_INVALID   2u /* held a slot and ended with no grammar */
#define TND_WORK_DONE_JOINED    3u /* waited on another job's compile */
#define TND_WORK_DONE_NEVER_RAN 4u /* left the queue: deadline, wait limit, full queue, no thread */
#define TND_WORK_DONE_ABANDONED 5u /* the waiter left; the compile ran to its end in the slot */
#define TND_WORK_DONE_KILLED    6u /* stopped at a time or CPU budget */
#define TND_WORK_DONE_OOM       7u /* stopped at rss_limit_bytes */

/* What a job used. 64 bytes. */
typedef struct tnd_work_usage {
  uint32_t struct_size;
  uint32_t outcome;          /* TND_WORK_RUNNING or TND_WORK_DONE_* */
  uint32_t measured;         /* TND_WORK_CAP_CPU_TIME | _PEAK_RSS: which fields below are real */
  uint32_t threads;          /* threads the slot could use */
  uint32_t lane;             /* TND_WORK_LANE_*, as admitted (after a demotion) */
  uint32_t applied;          /* tick actions the host carried out, as TND_WORK_ACT_* bits */
  uint64_t queue_wait_ns;
  uint64_t wall_ns;          /* time in the slot. slot-seconds = wall_ns * threads */
  uint64_t cpu_ns;           /* with TND_WORK_CAP_CPU_TIME in `measured` */
  uint64_t peak_rss_bytes;   /* with TND_WORK_CAP_PEAK_RSS in `measured` */
  uint64_t result_bytes;     /* size of the compiled grammar; 0 in this host */
} tnd_work_usage;

#define TND_WORK_ACT_CONTINUE     0x0u
#define TND_WORK_ACT_DEMOTE       0x1u /* lower its OS priority */
#define TND_WORK_ACT_STOP_WAITING 0x2u /* answer the client now; the compile may run on */
#define TND_WORK_ACT_KILL         0x4u /* stop the compile; needs TND_WORK_CAP_KILL */

#define TND_WORK_CACHE_EV_HIT    1u
#define TND_WORK_CACHE_EV_INSERT 2u
#define TND_WORK_CACHE_EV_EVICT  3u

/* One event of a host-owned cache (`on_cache`; not called by this host). 64 bytes. */
typedef struct tnd_work_cache_event {
  uint32_t struct_size;
  uint32_t event;            /* TND_WORK_CACHE_EV_* */
  uint8_t  key[16];
  uint64_t bytes;            /* size of this entry */
  uint64_t tenant_id;        /* HIT: who asked. INSERT and EVICT: who compiled it */
  uint64_t job_id;           /* INSERT: the job; otherwise 0 */
  uint64_t cache_bytes;      /* total held after the event */
  uint64_t cache_limit_bytes;
} tnd_work_cache_event;

/* What the host is, and the calls a provider may make on it, from any thread
 * but the driver thread. Valid from `attach` until the plugin's shutdown.
 * 48 bytes. */
typedef struct tnd_work_host_v0 {
  uint32_t struct_size;
  uint32_t caps;             /* TND_WORK_CAP_*; 0 in this host */
  uint32_t slots_short;      /* compile slots that are never long */
  uint32_t slots_long;       /* compile slots a long compile may hold */
  uint32_t threads_per_slot; /* threads one compile may use */
  uint32_t reserved0;
  uint64_t cache_limit_bytes; /* the compiled-grammar table's cap; 0 = none */
  tnd_status (*cache_evict)(const uint8_t key[16]);         /* needs CAP_CACHE_OWNED; NULL here */
  tnd_status (*job_stop)(uint64_t job_id, uint32_t action); /* TND_WORK_ACT_*; NULL here */
} tnd_work_host_v0;

/* The provider's table. 56 bytes in version 0. */
typedef struct tnd_work_budget_v0 {
  uint32_t struct_size;
  uint32_t version;          /* TND_WORK_BUDGET_VERSION */
  tnd_status (*attach)(void *ctx, const tnd_work_host_v0 *host);
  /* `verdict` is admission.h's struct: the engine zeroes it and sets struct_size.
   * `grant` holds the limits. `rctx` is the request's context after its quota
   * `admit`; valid only during the call. */
  tnd_status (*admit)(void *ctx, const tnd_request_ctx *rctx, const tnd_work_job *job,
                      tnd_admit_verdict *verdict, tnd_work_grant *grant);
  tnd_status (*select)(void *ctx, const tnd_work_queue *q, uint32_t *index, uint64_t *recheck_ns);
  tnd_status (*tick)(void *ctx, uint64_t job_id, const tnd_work_usage *so_far, uint32_t *action);
  /* `req_id` and `tenant_id` are the ones `admit` saw in `rctx` (0 for a compile
   * with no request context, such as a test's). */
  void (*done)(void *ctx, uint64_t job_id, uint64_t req_id, uint64_t tenant_id,
               const tnd_work_usage *final_usage);
  void (*on_cache)(void *ctx, const tnd_work_cache_event *ev);
} tnd_work_budget_v0;

/* The smallest table the host accepts: version 0 as first published, through `on_cache`. */
#define TND_WORK_BUDGET_V0_MIN_SIZE 56u

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TND_PLUGIN_WORK_BUDGET_H */
