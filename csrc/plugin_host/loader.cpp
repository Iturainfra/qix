// loader.cpp -- load, check and select plugin providers; the provider table
// (MODEL_SOURCE fail-closed; ADMISSION fail-closed, #1090).
//
// Plan: §3-§6.
//
// The rule (D46 §3, plugin-seams §3.4): a plugin provider replaces the builtin
// only when it loads and its ABI matches; otherwise the builtin runs and the
// table says why. Two exceptions: when the config names a MODEL_SOURCE or an
// ADMISSION provider, any failure stops start-up. The builtin reader would read a
// model the operator meant to gate, and the builtin admission admits every
// request on every route the operator meant to guard (fails_closed below).
//
// The start-up report and the ready gate (posture.h) live here too,
// because the report is read from this file's provider table: "Start-up report
// and ready gate" below.
#include "csrc/plugin_host/plugin_host.h"

#include <dlfcn.h>
#include <time.h>

#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "csrc/plugin_host/events.h"
#include "csrc/plugin_host/host_internal.h"

namespace tnd::plugin_host {
namespace {

struct Loaded {
  PluginEntry entry;
  void *handle = nullptr;
  const tnd_plugin_desc *desc = nullptr;
  void *ctx = nullptr;
  bool inited = false;
};

struct Candidate {
  const tnd_provider *prov = nullptr;
  Loaded *plugin = nullptr;
};

struct KindSlot {
  std::vector<Candidate> candidates;
  Candidate selected;
  std::string note;  // why the builtin runs, when a plugin offered this kind
};

// A ready gate a plugin registered in its init (posture.h).
struct Gate {
  Loaded *plugin = nullptr;
  tnd_posture_gate_fn fn = nullptr;
};

struct State {
  bool loaded = false;
  uint32_t role = 0;
  std::string config_path;  // empty: none configured
  std::vector<std::unique_ptr<Loaded>> plugins;
  KindSlot slots[kLastKind + 1];
  std::vector<std::string> refusals;
  std::vector<uint32_t> declared_elsewhere;  // kinds a plugin declares that this role does not run
  // Set when a load stopped start-up. Sticky: every later load and model open
  // fails with the same reason, so a retry cannot turn a refused model source
  // into the builtin reader.
  std::string fatal;
  Loaded *initialising = nullptr;  // the plugin whose init is running (config_get sees it)
  void *model = nullptr;           // the model handle the model source's open returned
  // ---- the start-up report and the ready gate (posture.h) ----
  std::vector<PluginEntry> configured;   // the enabled entries of the config, in file order
  std::map<std::string, nlohmann::json> facts;  // deposited by tnd_ph_posture_fact
  std::vector<Gate> gates;               // in load order
  uint32_t stage = 0;                    // the last stage the gates ran at; 0: none yet
  bool final_done = false;               // tnd_ph_ready_gate ran; it never runs twice
};

std::mutex g_mu;
State g_state;
// The two counters the loader raises itself. TND_PH_COUNT_PROVIDER_CALLS has no slot
// here: it is the sum of g_calls, raised only by tnd_ph_count_call(kind). `bump` takes
// this enum and not a uint32_t so that the old spelling,
// `bump(TND_PH_COUNT_PROVIDER_CALLS)`, does not compile. A branch written before
// that still has that line (the MODEL_SOURCE `close` of PR #1046, say) then
// fails to build after a merge instead of counting into a slot nobody reads; the fix
// at such a line is `tnd_ph_count_call(<the provider's kind>)`.
enum class HostCount : uint32_t {
  kDlopens = TND_PH_COUNT_DLOPENS,
  kConfigReads = TND_PH_COUNT_CONFIG_READS,
  kGateCalls = TND_PH_COUNT_GATE_CALLS,
};
// Slot TND_PH_COUNT_PROVIDER_CALLS (2) is never written: tnd_ph_counter answers it
// with the sum of g_calls before it reads g_counters.
constexpr uint32_t kHostCounts = 4;
static_assert(TND_PH_COUNT_DLOPENS < kHostCounts && TND_PH_COUNT_CONFIG_READS < kHostCounts &&
                  TND_PH_COUNT_GATE_CALLS < kHostCounts &&
                  TND_PH_COUNT_PROVIDER_CALLS < kHostCounts,
              "g_counters holds the loader's own counters; the provider-call slot stays 0");
std::atomic<uint64_t> g_counters[kHostCounts];

void bump(HostCount which) {
  g_counters[static_cast<uint32_t>(which)].fetch_add(1, std::memory_order_relaxed);
}

// Provider calls, one counter per kind (index = kind; 0 is unused). Each counter
// has a cache line of its own, so two threads that call providers of two kinds
// (the driver and a stream thread, say) do not write the same line. The line size
// comes from the compiler where it says; 64 bytes otherwise, which is the line
// size of x86-64 and of the aarch64 servers TND builds for. The spacing is
// UNMEASURED: no call site on this branch runs per step.
#ifdef __cpp_lib_hardware_interference_size
constexpr size_t kCounterLine = std::hardware_destructive_interference_size;
#else
constexpr size_t kCounterLine = 64;
#endif
struct alignas(kCounterLine) CallCount {
  std::atomic<uint64_t> n{0};
};
CallCount g_calls[kLastKind + 1];

void set_why(char *why, size_t why_len, const std::string &s) {
  if (why == nullptr || why_len == 0) return;
  std::strncpy(why, s.c_str(), why_len - 1);
  why[why_len - 1] = '\0';
}

// ---- the services the engine offers a plugin (tnd_plugin.h) ----------------
void host_log(uint32_t level, const char *plugin, const char *msg) {
  static const char *kLevel[] = {"error", "warn", "info", "debug"};
  std::fprintf(stderr, "[plugin %s] %s: %s\n", plugin ? plugin : "?",
               level < 4 ? kLevel[level] : "log", msg ? msg : "");
}

// A plugin names itself by its descriptor name (what it knows) or by its config
// entry name. Entry names are unique (config.cpp) and two loaded plugins may not
// share a descriptor name (load_entry), so one plugin never reads another's
// config. Runs on the loading thread during init, which already holds g_mu.
const char *host_config_get(const char *plugin, const char *key) {
  if (plugin == nullptr || key == nullptr) return nullptr;
  auto lookup = [&](const Loaded *p) -> const char * {
    const bool named = p->entry.name == plugin ||
                       (p->desc && p->desc->name && std::strcmp(p->desc->name, plugin) == 0);
    if (!named) return nullptr;
    auto it = p->entry.config.find(key);
    return it == p->entry.config.end() ? nullptr : it->second.c_str();
  };
  if (g_state.initialising != nullptr) {
    if (const char *v = lookup(g_state.initialising)) return v;
  }
  for (const auto &p : g_state.plugins)
    if (const char *v = lookup(p.get())) return v;
  return nullptr;
}

// The workspace calls carry a pool id (tnd_plugin.h, ABI plan A28). This build
// wires no ALLOCATOR, so the engine has given no plugin a pool. The only id a
// plugin can hold is TND_POOL_HOST_DEFAULT, and it answers TND_E_UNSUPPORTED as
// before. Any other id is one the engine did not give: TND_E_INVALID, which is
// what the header says for it. No memory is taken either way, so free has
// nothing to return.
tnd_status host_workspace_alloc(int32_t, tnd_pool pool, size_t, void **out) {
  if (out) *out = nullptr;
  if (pool != TND_POOL_HOST_DEFAULT) return TND_E_INVALID;
  return TND_E_UNSUPPORTED;  // no ALLOCATOR is wired in this build
}

void host_workspace_free(int32_t, tnd_pool, void *) {}

uint64_t host_now_ns() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
}

// A plugin writes a SECURITY or ADMIN event (tnd_plugin.h, tnd_events_host_v0).
// The rules live here, not in the bus: only those two classes, only a code at
// or above TND_EV_CODE_PROVIDER, and a payload that fits the record. A record
// that breaks a rule is not written and uses no seq. The rest is EventBus::post,
// the call the engine's own SECURITY and ADMIN writers make: with no subscriber
// it returns at its first branch.
tnd_status host_events_post(uint32_t kind, uint64_t req_id, uint64_t tenant_id,
                            const void *payload, size_t n) {
  const uint32_t cls = TND_EV_CLASS(kind);
  if (cls != TND_EV_SECURITY && cls != TND_EV_ADMIN) return TND_E_INVALID;
  if ((kind & 0x00FFFFFFu) < TND_EV_CODE_PROVIDER) return TND_E_INVALID;
  if (n > TND_EV_PAYLOAD_BYTES || (payload == nullptr && n != 0)) return TND_E_INVALID;
  return tnd::plugin_host::EventBus::get().post(kind, req_id, tenant_id, payload, n) ? TND_OK
                                                                                      : TND_E_DENIED;
}

uint32_t host_events_subscribed(uint32_t cls) {
  return cls < TND_EV_N_CLASSES && tnd::plugin_host::EventBus::get().on(cls) ? 1u : 0u;
}

const tnd_events_host_v0 kEventsHost = {sizeof(tnd_events_host_v0), TND_EVENTS_HOST_VERSION,
                                        host_events_post, host_events_subscribed};

// The provider's thread pumps; the engine calls its drain from inside (events.h).
size_t host_events_pump(void *, size_t max_events) {
  return tnd::plugin_host::EventBus::get().pump(max_events);
}

// ---- Start-up report and ready gate (posture.h) -------------------
// The report is facts only: the provider table below, the refusals, the
// admission provider of each stage, the configured entries, and the facts the
// engine's own code deposited (tnd_ph_posture_fact). The host judges none of it.
// A plugin that registered a gate judges it, at the end of the load (SELECTED)
// and, in a rank, once more just before ready (FINAL, tnd_ph_ready_gate).
//
// The report and gate_ready calls are made by a plugin from inside init or a
// gate, where this thread already holds g_mu. t_in_host marks that, so the
// report call reads the state without taking the lock a second time.
thread_local bool t_in_host = false;

struct InHost {
  InHost() { t_in_host = true; }
  ~InHost() { t_in_host = false; }
};

// A tnd_ph_* entry point that takes g_mu calls this first. It answers true when
// the call comes from inside a plugin's init or ready gate: that thread already
// holds g_mu, and std::mutex is not re-entrant, so taking it again would wait
// forever. The caller then refuses the call with its failure value, and this
// prints one error line that names the call.
bool reentered(const char *fn) {
  if (!t_in_host) return false;
  std::fprintf(stderr,
               "[plugins] error: %s was called from inside a plugin's init or ready gate; "
               "the plugin host refuses it (posture.h, \"Threads\")\n",
               fn);
  return true;
}

const char *const kReentered =
    "plugins: called from inside a plugin's init or ready gate, which the plugin host refuses";

const char *stage_name(uint32_t stage) {
  return stage == TND_POSTURE_STAGE_SELECTED ? "selected"
         : stage == TND_POSTURE_STAGE_FINAL  ? "final"
                                             : "none";
}

const char *role_name(uint32_t role) {
  switch (role) {
    case TND_PH_ROLE_LAUNCHER: return "launcher";
    case TND_PH_ROLE_ROUTER: return "router";
    case TND_PH_ROLE_RANK: return "rank";
    case TND_PH_ROLE_TEST: return "test";
    default: return "none";
  }
}

std::string report_locked() {
  using nlohmann::json;
  json r = json::object();
  r["schema"] = TND_POSTURE_SCHEMA;
  r["stage"] = stage_name(g_state.stage);
  r["role"] = role_name(g_state.role);
  r["abi"] = {{"major", TND_PLUGIN_ABI_MAJOR}, {"minor", TND_PLUGIN_ABI_MINOR}};
  r["config"] = g_state.config_path.empty() ? json(nullptr) : json(g_state.config_path);
  r["start_up_stopped"] = g_state.fatal.empty() ? json(nullptr) : json(g_state.fatal);
  json kinds = json::array();
  for (uint32_t k = kFirstKind; k <= kLastKind; ++k) {
    const KindInfo &info = kind_info(k);
    const KindSlot &s = g_state.slots[k];
    json row = {{"kind", info.name}, {"hosted", role_hosts(g_state.role, k)}, {"wired", info.wired}};
    if (s.selected.prov != nullptr) {
      const tnd_plugin_desc *d = s.selected.plugin->desc;
      row["provider"] = s.selected.prov->name;
      row["builtin"] = false;
      row["plugin"] = s.selected.plugin->entry.name;
      row["path"] = s.selected.plugin->entry.path;
      row["version"] = d->version ? d->version : "";
    } else {
      row["provider"] = info.builtin;
      row["builtin"] = true;
    }
    row["note"] = s.note;
    kinds.push_back(row);
  }
  r["kinds"] = kinds;
  // The admission provider of each stage, as tnd_ph_admission finds it.
  json adm = json::object();
  const KindSlot &as = g_state.slots[TND_KIND_ADMISSION];
  const char *stages[] = {"identity", "quota", "capacity"};
  for (uint32_t st = TND_ADMIT_STAGE_IDENTITY; st <= TND_ADMIT_STAGE_CAPACITY; ++st) {
    const Candidate *hit = nullptr;
    auto match = [st](const Candidate &c) {
      return c.prov != nullptr && static_cast<const tnd_admission_v1 *>(c.prov->vtable)->stage == st;
    };
    if (as.selected.prov != nullptr && match(as.selected)) hit = &as.selected;
    for (const Candidate &c : as.candidates)
      if (hit == nullptr && match(c)) hit = &c;
    adm[stages[st - TND_ADMIT_STAGE_IDENTITY]] = hit ? json(hit->prov->name) : json(nullptr);
  }
  r["admission"] = adm;
  json entries = json::array();
  for (const PluginEntry &e : g_state.configured) {
    json ks = json::array();
    for (uint32_t k : e.kinds) ks.push_back(kind_info(k).name);
    bool loaded = false;
    for (const auto &p : g_state.plugins) loaded = loaded || p->entry.name == e.name;
    entries.push_back({{"name", e.name}, {"path", e.path}, {"kinds", ks}, {"loaded", loaded}});
  }
  r["plugins"] = entries;
  r["refusals"] = g_state.refusals;
  json gates = json::array();
  for (const Gate &g : g_state.gates) gates.push_back(g.plugin->entry.name);
  r["ready_gates"] = gates;
  json facts = json::object();
  for (const auto &kv : g_state.facts) facts[kv.first] = kv.second;
  r["facts"] = facts;
  return r.dump();
}

size_t copy_out(const std::string &t, char *buf, size_t cap) {
  if (buf != nullptr && cap > 0) {
    const size_t n = t.size() < cap - 1 ? t.size() : cap - 1;
    std::memcpy(buf, t.data(), n);
    buf[n] = '\0';
  }
  return t.size();
}

size_t posture_report(char *buf, size_t cap) {
  if (t_in_host) return copy_out(report_locked(), buf, cap);
  std::lock_guard<std::mutex> lk(g_mu);
  return copy_out(report_locked(), buf, cap);
}

// Valid only inside init: the host holds g_mu there and knows whose init runs.
tnd_status posture_gate_ready(tnd_posture_gate_fn gate) {
  if (!t_in_host || g_state.initialising == nullptr || gate == nullptr) return TND_E_INVALID;
  for (Gate &g : g_state.gates)
    if (g.plugin == g_state.initialising) {
      g.fn = gate;
      return TND_OK;
    }
  g_state.gates.push_back({g_state.initialising, gate});
  return TND_OK;
}

// Run every gate at `stage`, under g_mu. "" when all pass, else the fatal line.
std::string run_gates_locked(uint32_t stage) {
  g_state.stage = stage;
  if (g_state.gates.empty()) return "";
  const std::string report = report_locked();
  InHost in;
  for (const Gate &g : g_state.gates) {
    char gwhy[512] = {0};
    bump(HostCount::kGateCalls);
    const tnd_status st =
        g.fn(g.plugin->ctx, stage, report.c_str(), report.size(), gwhy, sizeof gwhy);
    gwhy[sizeof gwhy - 1] = '\0';
    if (st != TND_OK)
      return "plugins: the ready gate of " + g.plugin->entry.name + " (" + g.plugin->entry.path +
             ") refused start-up at the " + stage_name(stage) + " stage (status " +
             std::to_string(st) + "): " + (gwhy[0] ? gwhy : "no reason given");
  }
  return "";
}

const tnd_posture_v0 kPosture = {sizeof(tnd_posture_v0), TND_POSTURE_VERSION, posture_report,
                                 posture_gate_ready};

const tnd_host_api kHostApi = {
    sizeof(tnd_host_api), TND_PLUGIN_ABI_MAJOR, TND_PLUGIN_ABI_MINOR, 0u,
    host_log, host_config_get, host_workspace_alloc, host_workspace_free, host_now_ns,
    /*cuda_runtime_version=*/0, /*cuda_driver_version=*/0, host_events_pump,
    /*lifecycle=*/nullptr, &kPosture, &kEventsHost};

bool declares(const PluginEntry &e, uint32_t kind) {
  for (uint32_t k : e.kinds)
    if (k == kind) return true;
  return false;
}

bool hosts_any(uint32_t role, const PluginEntry &e) {
  for (uint32_t k : e.kinds)
    if (role_hosts(role, k)) return true;
  return false;
}

// Check one provider against the kind's ABI. "" when it may be used.
std::string check_provider(const PluginEntry &e, const tnd_provider &p) {
  if (p.struct_size < sizeof(tnd_provider))
    return "provider struct_size " + std::to_string(p.struct_size) + " is below v1.0's " +
           std::to_string(sizeof(tnd_provider));
  if (p.kind < kFirstKind || p.kind > kLastKind)
    return "provider kind " + std::to_string(p.kind) + " is not a kind this engine knows";
  const KindInfo &k = kind_info(p.kind);
  const std::string name = p.name ? p.name : "";
  if (name.empty()) return std::string("a ") + k.name + " provider has no name";
  if (name.rfind("builtin.", 0) == 0) return "provider name " + name + " uses the reserved builtin. prefix";
  if (!declares(e, p.kind))
    return std::string("provider ") + name + " is a " + k.name +
           " provider, and the config does not list " + k.name + " in this plugin's kinds";
  if (k.version == 0 ? p.kind_abi_version != 0
                     : (p.kind_abi_version < 1 || p.kind_abi_version > k.version))
    return std::string(k.name) + " table version " + std::to_string(p.kind_abi_version) +
           ", this engine reads " + std::to_string(k.version);
  if (p.vtable == nullptr) return "provider " + name + " has no call table";
  const uint32_t table_size = *static_cast<const uint32_t *>(p.vtable);
  if (table_size < k.table_size)
    return std::string(k.name) + " table struct_size " + std::to_string(table_size) +
           " is below this version's " + std::to_string(k.table_size);
  if (p.kind == TND_KIND_MODEL_SOURCE &&
      static_cast<const tnd_model_source_v1 *>(p.vtable)->open == nullptr)
    return "model source " + name + " has no open call";
  if (p.kind == TND_KIND_ADMISSION) {
    // A provider fills one stage slot (admission.h). A stage outside the range
    // fills none, so no caller could ever reach the provider.
    const uint32_t stage = static_cast<const tnd_admission_v1 *>(p.vtable)->stage;
    if (stage < TND_ADMIT_STAGE_IDENTITY || stage > TND_ADMIT_STAGE_CAPACITY)
      return "admission provider " + name + " has stage " + std::to_string(stage) +
             ", and the stages are " + std::to_string(TND_ADMIT_STAGE_IDENTITY) + " to " +
             std::to_string(TND_ADMIT_STAGE_CAPACITY);
    // The work-budget table (work_budget.h) rides on the QUOTA-stage table only.
    // A table too old to hold the pointer has none.
    const auto *adm = static_cast<const tnd_admission_v1 *>(p.vtable);
    const bool has_wb = table_size >= offsetof(tnd_admission_v1, work_budget) + sizeof(void *) &&
                        adm->work_budget != nullptr;
    if (has_wb && stage != TND_ADMIT_STAGE_QUOTA)
      return "admission provider " + name + " names a work_budget table on stage " +
             std::to_string(stage) + "; only the quota stage (" +
             std::to_string(TND_ADMIT_STAGE_QUOTA) + ") may carry one";
    if (has_wb) {
      const tnd_work_budget_v0 *wb = adm->work_budget;
      if (wb->struct_size < TND_WORK_BUDGET_V0_MIN_SIZE)
        return "admission provider " + name + ": work_budget table struct_size " +
               std::to_string(wb->struct_size) + " is below version 0's " +
               std::to_string(TND_WORK_BUDGET_V0_MIN_SIZE);
      if (wb->version != TND_WORK_BUDGET_VERSION)
        return "admission provider " + name + ": work_budget table version " +
               std::to_string(wb->version) + ", this engine reads " +
               std::to_string(TND_WORK_BUDGET_VERSION);
    }
  }
  if (p.kind == TND_KIND_EVENTS) {
    // events.h, "The drain period": a period of 0 steps has no meaning, and the
    // host sizes no queue from it. tnd_events_drain_period_used() is the ABI's
    // rule and returns 0 only for that case. The loader has no waiting-queue cap
    // and no per-step admission cap (the server owns both), so it passes 0 for
    // them and reads only the zero answer. The cap on a long period, and its
    // start-up log line, belong to the code that sizes the queues (EVENTS
    // builtin): no queue exists on this branch.
    const uint32_t asked = static_cast<const tnd_events_v1 *>(p.vtable)->drain_period_steps;
    if (tnd_events_drain_period_used(asked, 0u, 0u) == 0u)
      return "events provider " + name + " has drain_period_steps 0, and the period is at least 1 step";
  }
  return "";
}

// A kind whose builtin would undo what the operator configured the plugin for, so a
// configured provider of it has no fallback: MODEL_SOURCE (the builtin reads any
// model) and ADMISSION (the builtin admits every request, so every route is open).
bool fails_closed(uint32_t kind) {
  return kind == TND_KIND_MODEL_SOURCE || kind == TND_KIND_ADMISSION;
}

// The fatal line for a configured fail-closed provider that cannot be used.
std::string no_fallback(uint32_t kind, const PluginEntry &e, const std::string &reason) {
  if (kind == TND_KIND_MODEL_SOURCE)
    return "model source " + e.name + " (" + e.path + "): " + reason +
           "; a configured model source has no fallback";
  return "admission plugin " + e.name + " (" + e.path + "): " + reason +
         "; a configured admission provider has no fallback (builtin.admission would admit "
         "every request)";
}

std::string refused_line(const PluginEntry &e, const std::string &reason) {
  std::string kinds;
  for (uint32_t k : e.kinds) kinds += std::string(kinds.empty() ? "" : ", ") + kind_info(k).builtin;
  return "plugins: refused " + e.name + " (" + e.path + "): " + reason + " -- " + kinds + " runs";
}

void unload_all() {
  for (auto it = g_state.plugins.rbegin(); it != g_state.plugins.rend(); ++it) {
    Loaded &p = **it;
    if (p.inited && p.desc && p.desc->shutdown) p.desc->shutdown(p.ctx);
    if (p.handle) dlclose(p.handle);
  }
  tnd::plugin_host::EventBus::get().attach(nullptr, nullptr);
  g_state = State{};
}

// Load one config entry. Returns false only for a fatal error (with *fatal set).
bool load_entry(uint32_t role, const PluginEntry &e, std::string *fatal) {
  // The fail-closed kinds this entry configures in this process, MODEL_SOURCE first.
  std::vector<uint32_t> gated;
  for (uint32_t k : {uint32_t(TND_KIND_MODEL_SOURCE), uint32_t(TND_KIND_ADMISSION)})
    if (declares(e, k) && role_hosts(role, k)) gated.push_back(k);
  auto gates = [&](uint32_t k) {
    for (uint32_t g : gated)
      if (g == k) return true;
    return false;
  };
  // `kind` names the fail-closed kind the reason is about; 0 means the whole entry.
  auto refuse = [&](const std::string &reason, uint32_t kind = 0) {
    if (kind == 0 && !gated.empty()) kind = gated.front();
    if (kind != 0 && gates(kind)) {
      *fatal = no_fallback(kind, e, reason);
      return false;
    }
    // "required": true makes any kind fail closed for this entry (an open
    // hook): a plugin the operator cannot run without, such as an audit
    // record, stops start-up when it is refused instead of leaving the engine
    // to serve without it.
    if (e.required) {
      *fatal = "required plugin " + e.name + " (" + e.path + "): " + reason +
               "; the config marks it required, so the engine does not start without it";
      return false;
    }
    g_state.refusals.push_back(refused_line(e, reason));
    for (uint32_t k : e.kinds)
      if (role_hosts(role, k) && g_state.slots[k].note.empty())
        g_state.slots[k].note = e.name + " was refused";
    return true;
  };

  std::string real_path;
  const std::string hyg = hygiene_check(e.path, &real_path);
  if (!hyg.empty()) return refuse(hyg);
  bump(HostCount::kDlopens);
  void *h = dlopen(real_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (h == nullptr) {
    const char *err = dlerror();
    return refuse(std::string("dlopen failed: ") + (err ? err : "unknown error"));
  }
  auto loaded = std::make_unique<Loaded>();
  loaded->entry = e;
  loaded->handle = h;
  dlerror();
  auto get = reinterpret_cast<tnd_plugin_get_v1_fn>(dlsym(h, TND_PLUGIN_ENTRY_SYMBOL));
  if (get == nullptr) {
    dlclose(h);
    return refuse(std::string("no ") + TND_PLUGIN_ENTRY_SYMBOL + " symbol");
  }
  const tnd_plugin_desc *d = get();
  std::string reason;
  if (d == nullptr) reason = std::string(TND_PLUGIN_ENTRY_SYMBOL) + " returned NULL";
  else if (d->struct_size < sizeof(tnd_plugin_desc))
    reason = "descriptor struct_size " + std::to_string(d->struct_size) + " is below v1.0's " +
             std::to_string(sizeof(tnd_plugin_desc));
  else if (d->abi_major != TND_PLUGIN_ABI_MAJOR)
    reason = "abi_major " + std::to_string(d->abi_major) + ", this engine reads " +
             std::to_string(TND_PLUGIN_ABI_MAJOR);
  else if (d->n_providers == 0 || d->providers == nullptr)
    reason = "the plugin offers no providers";
  if (reason.empty() && d->name != nullptr) {
    for (const auto &other : g_state.plugins)
      if (other->handle == h)
        reason = "the same library is already loaded as " + other->entry.name;
      else if (other->desc->name && std::strcmp(other->desc->name, d->name) == 0)
        reason = std::string("plugin name \"") + d->name + "\" is already loaded as " + other->entry.name;
  }
  if (!reason.empty()) {
    dlclose(h);
    return refuse(reason);
  }
  loaded->desc = d;

  // Check each provider this process runs. The array's stride is the plugin's own
  // tnd_provider size, so a later minor that appends fields still reads. Every
  // element is read with the ABI's tnd_provider_at, never providers[i]; the
  // n_providers == 0 case was refused above, so the accessor may be called.
  const size_t stride = tnd_provider_at(d, 0)->struct_size;
  if (stride < sizeof(tnd_provider)) {
    dlclose(h);
    return refuse("provider struct_size " + std::to_string(stride) + " is below v1.0's " +
                  std::to_string(sizeof(tnd_provider)));
  }
  for (uint32_t i = 1; i < d->n_providers; ++i) {
    const tnd_provider *p = tnd_provider_at(d, i);
    if (p->struct_size != stride) {
      dlclose(h);
      return refuse("providers[" + std::to_string(i) + "].struct_size " +
                    std::to_string(p->struct_size) + " differs from providers[0]'s " +
                    std::to_string(stride));
    }
  }
  std::vector<const tnd_provider *> accepted;
  size_t other_stage = 0;  // router only: admission providers of a stage it does not call
  for (uint32_t i = 0; i < d->n_providers; ++i) {
    const tnd_provider *p = tnd_provider_at(d, i);
    const std::string bad = check_provider(e, *p);
    if (!bad.empty()) {
      if (fails_closed(p->kind) && gates(p->kind)) {
        const uint32_t kind = p->kind;  // read before dlclose unmaps the provider array
        dlclose(h);
        return refuse(bad, kind);
      }
      if (e.required && p->kind >= kFirstKind && p->kind <= kLastKind && role_hosts(role, p->kind)) {
        dlclose(h);
        return refuse(bad);
      }
      if (p->kind >= kFirstKind && p->kind <= kLastKind && role_hosts(role, p->kind)) {
        g_state.refusals.push_back("plugins: refused provider of " + e.name + " (" + e.path +
                                   "): " + bad + " -- " + kind_info(p->kind).builtin + " runs");
        if (g_state.slots[p->kind].note.empty())
          g_state.slots[p->kind].note = e.name + "'s provider was refused";
      }
      continue;
    }
    if (!role_hosts(role, p->kind)) continue;
    // The router calls the identity stage only. Its quota and capacity
    // providers stay in the ranks, so the router neither selects them nor runs
    // the plugin's init for them.
    if (role == TND_PH_ROLE_ROUTER && p->kind == TND_KIND_ADMISSION &&
        static_cast<const tnd_admission_v1 *>(p->vtable)->stage != TND_ADMIT_STAGE_IDENTITY) {
      ++other_stage;
      continue;
    }
    accepted.push_back(p);
  }
  for (uint32_t k : gated) {
    bool offered = false;
    for (const tnd_provider *p : accepted) offered = offered || p->kind == k;
    // The router's admission is offered when the plugin has admission providers
    // of the other stages: the ranks load and enforce them.
    if (k == TND_KIND_ADMISSION && other_stage > 0) offered = true;
    if (offered) continue;
    dlclose(h);
    if (k == TND_KIND_MODEL_SOURCE)
      return refuse("the config lists model_source in its kinds and the plugin offers no model source", k);
    return refuse("the config lists admission in its kinds and the plugin offers no admission provider", k);
  }
  if (other_stage > 0)
    // A limit a quota provider keeps is per process: each rank keeps its own
    // count. The operator needs that rule at start (tenant-limits review,
    // 2026-12-27): N ranks admit up to N times a per-team limit.
    std::fprintf(stderr,
                 "[tnd] plugins: %s: %zu admission provider(s) of the quota or capacity stage "
                 "run in each rank, not in the router; any limit they keep is kept per rank, so "
                 "behind this router a team can be served up to the rank count times that limit\n",
                 e.name.c_str(), other_stage);
  if (accepted.empty() && other_stage > 0) {
    // A plugin of quota or capacity providers only: nothing for the router to
    // call. That is not a refusal; the ranks load it.
    dlclose(h);
    return true;
  }
  if (accepted.empty()) {
    dlclose(h);
    return refuse("no usable provider for the kinds this process runs");
  }

  if (d->init != nullptr) {
    char why[256] = {0};
    g_state.initialising = loaded.get();
    tnd_status st;
    {
      InHost in;
      st = d->init(&kHostApi, &loaded->ctx, why, sizeof why);
    }
    g_state.initialising = nullptr;
    why[sizeof why - 1] = '\0';
    if (st != TND_OK) {
      // A gate it registered before failing goes with it.
      for (size_t i = g_state.gates.size(); i-- > 0;)
        if (g_state.gates[i].plugin == loaded.get()) g_state.gates.erase(g_state.gates.begin() + i);
      dlclose(h);
      return refuse("init failed (status " + std::to_string(st) + ")" +
                    (why[0] ? std::string(": ") + why : std::string()));
    }
  }
  loaded->inited = true;
  for (uint32_t k : e.kinds) {
    bool offered = false;
    for (const tnd_provider *p : accepted) offered = offered || p->kind == k;
    if (!offered && role_hosts(role, k) && g_state.slots[k].note.empty() &&
        !(k == TND_KIND_ADMISSION && other_stage > 0))
      g_state.slots[k].note = e.name + " lists it in kinds and offers no usable provider";
  }
  Loaded *raw = loaded.get();
  g_state.plugins.push_back(std::move(loaded));
  for (const tnd_provider *p : accepted) g_state.slots[p->kind].candidates.push_back({p, raw});
  return true;
}

// ADMISSION takes one provider per stage (admission.h). The check runs per stage:
// a stage with more than one loaded provider is ambiguous, unless `preferred` (the
// config's prefer.admission, or NULL) names one of that stage's providers. A
// "prefer" that names a provider of another stage, or one that did not load,
// settles nothing for this stage. "prefer" holds one name per kind, so it settles
// one stage: with two crowded stages the message says to disable config entries.
// "" when no stage is ambiguous.
std::string admission_stage_conflict(const KindSlot &s, const std::string *preferred) {
  auto stage_of = [](const Candidate &c) {
    return static_cast<const tnd_admission_v1 *>(c.prov->vtable)->stage;
  };
  // Stages that hold more than one provider, in load order of their first provider.
  std::vector<uint32_t> crowded;
  for (size_t i = 0; i < s.candidates.size(); ++i) {
    const uint32_t stage = stage_of(s.candidates[i]);
    bool first = true;
    size_t count = 0;
    for (size_t j = 0; j < s.candidates.size(); ++j) {
      if (stage_of(s.candidates[j]) != stage) continue;
      first = first && j >= i;
      ++count;
    }
    if (first && count > 1) crowded.push_back(stage);
  }
  for (uint32_t stage : crowded) {
    std::string names;
    size_t count = 0;
    bool settled = false;
    for (const Candidate &c : s.candidates) {
      if (stage_of(c) != stage) continue;
      settled = settled || (preferred != nullptr && *preferred == c.prov->name);
      names += std::string(count++ == 0 ? "" : " and ") + c.prov->name + " (" +
               c.plugin->entry.name + ")";
    }
    if (settled) continue;
    std::string msg = (count == 2 ? std::string("two") : std::to_string(count)) +
                      " admission providers for stage " + std::to_string(stage) + ": " + names + "; ";
    if (preferred != nullptr)
      msg += "prefer.admission names " + *preferred + ", which is not one of them; ";
    if (crowded.size() > 1)
      return msg + std::to_string(crowded.size()) +
             " stages hold more than one provider and \"prefer\" settles one stage; disable "
             "config entries until at most one stage holds more than one";
    return msg + "name one of them in the config's \"prefer\", or disable the other config " +
           (count == 2 ? "entry" : "entries");
  }
  return "";
}

// Pick one provider per kind. Returns false (with *fatal) on an ambiguity the
// config must resolve.
bool select_providers(uint32_t role, const PluginConfig &cfg, std::string *fatal) {
  for (uint32_t k = kFirstKind; k <= kLastKind; ++k) {
    if (!role_hosts(role, k)) continue;
    KindSlot &s = g_state.slots[k];
    const KindInfo &info = kind_info(k);
    auto pref = cfg.prefer.find(k);
    if (k == TND_KIND_ADMISSION) {
      // Runs on every path, before "prefer" selects: a named provider settles its
      // own stage only.
      *fatal = admission_stage_conflict(s, pref != cfg.prefer.end() ? &pref->second : nullptr);
      if (!fatal->empty()) return false;
    }
    if (pref != cfg.prefer.end()) {
      int matches = 0;
      for (const Candidate &c : s.candidates)
        if (pref->second == c.prov->name) {
          if (matches++ == 0) s.selected = c;
        }
      if (matches > 1) {
        *fatal = std::string("prefer.") + info.name + " names " + pref->second +
                 ", and more than one loaded plugin offers a provider of that name";
        return false;
      }
      if (s.selected.prov == nullptr) {
        const std::string msg = std::string("prefer.") + info.name + " names " + pref->second +
                                ", which no loaded plugin provides";
        if (k == TND_KIND_MODEL_SOURCE) {
          *fatal = msg + "; a configured model source has no fallback";
          return false;
        }
        if (k == TND_KIND_ADMISSION) {
          *fatal = msg + "; a configured admission provider has no fallback";
          return false;
        }
        g_state.refusals.push_back("plugins: " + msg + " -- " + info.builtin + " runs");
        s.note = "prefer names a provider that did not load";
      }
      continue;
    }
    if (k == TND_KIND_ADMISSION) {
      // One provider per stage (admission.h). Two for one stage need "prefer".
      for (size_t i = 0; i < s.candidates.size(); ++i)
        for (size_t j = i + 1; j < s.candidates.size(); ++j) {
          const auto *a = static_cast<const tnd_admission_v1 *>(s.candidates[i].prov->vtable);
          const auto *b = static_cast<const tnd_admission_v1 *>(s.candidates[j].prov->vtable);
          if (a->stage == b->stage) {
            *fatal = std::string("two admission providers for stage ") +
                     std::to_string(a->stage) + ": " + s.candidates[i].prov->name + " and " +
                     s.candidates[j].prov->name + "; name one in the config's \"prefer\"";
            return false;
          }
        }
    }
    if (s.candidates.size() > 1 && info.exclusive) {
      std::string names;
      for (const Candidate &c : s.candidates)
        names += std::string(names.empty() ? "" : " and ") + c.prov->name + " (" +
                 c.plugin->entry.name + ")";
      *fatal = std::string("two providers for ") + info.name + ": " + names +
               "; name one in the config's \"prefer\"";
      return false;
    }
    if (!s.candidates.empty()) s.selected = s.candidates.front();
  }
  return true;
}

void append_row(std::string *out, uint32_t k) {
  const KindInfo &info = kind_info(k);
  const KindSlot &s = g_state.slots[k];
  std::string row = std::string("provider ") + info.name + " = ";
  if (!role_hosts(g_state.role, k)) {
    bool declared = false;
    for (uint32_t d : g_state.declared_elsewhere) declared = declared || d == k;
    row += std::string(info.builtin) + " -- " +
           (declared ? "a plugin declares it; the process that runs it resolves it and prints the result"
                     : std::string("in-engine (") + info.builtin_what + ")");
  } else if (s.selected.prov != nullptr) {
    const tnd_plugin_desc *d = s.selected.plugin->desc;
    row += std::string(s.selected.prov->name) + " " + (d->version ? d->version : "") + " (" +
           s.selected.plugin->entry.path + ")";
    if (!info.wired) row += std::string(" -- loaded; not called in this build, ") + info.builtin + " runs";
    for (const Candidate &c : s.candidates)
      if (c.prov != s.selected.prov) row += std::string(", then ") + c.prov->name;
  } else {
    row += std::string(info.builtin) + " -- in-engine (" + info.builtin_what + ")";
    if (!s.note.empty()) row += "; " + s.note;
  }
  *out += row + "\n";
}

std::string table_text() {
  std::string out;
  if (g_state.config_path.empty()) {
    out = "plugins: none configured (no --plugin-config, TND_PLUGIN_CONFIG unset); 16 kinds, "
          "every one builtin\n";
  } else {
    std::string names;
    for (const auto &p : g_state.plugins)
      names += std::string(names.empty() ? "" : ", ") + p->entry.name + " " + p->entry.path;
    out = "plugins: config " + g_state.config_path + ", " + std::to_string(g_state.plugins.size()) +
          " plugin(s) loaded" + (names.empty() ? "" : " (" + names + ")") + "\n";
  }
  if (!g_state.fatal.empty()) out += "plugins: START-UP STOPPED -- " + g_state.fatal + "\n";
  for (uint32_t k = kFirstKind; k <= kLastKind; ++k) append_row(&out, k);
  for (const std::string &r : g_state.refusals) out += r + "\n";
  if (!g_state.gates.empty()) {
    std::string names;
    for (const Gate &g : g_state.gates) names += std::string(names.empty() ? "" : ", ") + g.plugin->entry.name;
    out += "plugins: " + std::to_string(g_state.gates.size()) + " ready gate(s): " + names +
           "; start-up stops if one refuses\n";
  }
  return out;
}

int load_locked(uint32_t role, const char *flag, char *why, size_t why_len) {
  if (role < TND_PH_ROLE_LAUNCHER || role > TND_PH_ROLE_TEST) {
    set_why(why, why_len, "plugins: unknown role " + std::to_string(role));
    return TND_PH_FATAL;
  }
  g_state.loaded = true;
  g_state.role = role;
  const char *path = tnd_ph_config_path(flag);
  if (path == nullptr) return TND_PH_OK;
  g_state.config_path = path;
  // The config decides whether a model source or an admission provider is
  // configured, so a file another user can rewrite could drop that entry and let
  // the builtin reader or the admit-all builtin run. Check the real
  // file and its real parents with the rule the plugin libraries get, before the
  // first byte is read, and read the resolved path.
  std::string real_config;
  std::string err = real_path_check(path, &real_config);
  if (!err.empty()) {
    set_why(why, why_len,
            "plugins: config " + std::string(path) + ": " + err +
                "; the file may configure a model source or an admission provider, "
                "so start-up stops");
    return TND_PH_FATAL;
  }
  bump(HostCount::kConfigReads);
  PluginConfig cfg;
  if (!read_config(real_config, &cfg, &err)) {
    set_why(why, why_len,
            "plugins: " + err +
                "; the file may configure a model source or an admission provider, "
                "so start-up stops");
    return TND_PH_FATAL;
  }
  for (const PluginEntry &e : cfg.plugins) {
    if (!e.enabled) continue;
    g_state.configured.push_back(e);
    for (uint32_t k : e.kinds)
      if (!role_hosts(role, k)) g_state.declared_elsewhere.push_back(k);
  }
  // Two passes: entries that list a model source first, so a model source that
  // stops start-up does so before any other plugin's init runs.
  for (int pass = 0; pass < 2; ++pass) {
    for (const PluginEntry &e : cfg.plugins) {
      if (!e.enabled || !hosts_any(role, e)) continue;  // nothing here for this process: no dlopen
      if (declares(e, TND_KIND_MODEL_SOURCE) != (pass == 0)) continue;
      std::string fatal;
      if (!load_entry(role, e, &fatal)) {
        set_why(why, why_len, fatal);
        return TND_PH_FATAL;
      }
    }
  }
  std::string fatal;
  if (!select_providers(role, cfg, &fatal)) {
    set_why(why, why_len, "plugins: " + fatal);
    return TND_PH_FATAL;
  }
  // EVENTS: the selected provider's subscription decides what is ever written.
  const Candidate &ev = g_state.slots[TND_KIND_EVENTS].selected;
  if (ev.prov != nullptr)
    tnd::plugin_host::EventBus::get().attach(static_cast<const tnd_events_v1 *>(ev.prov->vtable),
                                             ev.plugin->ctx);
  // Every provider is chosen: the ready gates judge the report (posture.h). With no
  // gate registered this sets the stage and returns.
  fatal = run_gates_locked(TND_POSTURE_STAGE_SELECTED);
  if (!fatal.empty()) {
    set_why(why, why_len, fatal);
    return TND_PH_FATAL;
  }
  return TND_PH_OK;
}

uint64_t g_instance_marker = 0;

}  // namespace
}  // namespace tnd::plugin_host

using namespace tnd::plugin_host;

extern "C" {

const char *tnd_ph_config_path(const char *flag) {
  if (flag != nullptr && flag[0] != '\0') return flag;
  const char *env = std::getenv("TND_PLUGIN_CONFIG");
  return (env != nullptr && env[0] != '\0') ? env : nullptr;
}

int tnd_ph_load(uint32_t role, const char *config_path, char *why, size_t why_len) {
  if (reentered("tnd_ph_load")) {
    set_why(why, why_len, kReentered);
    return TND_PH_FATAL;
  }
  std::lock_guard<std::mutex> lk(g_mu);
  if (why && why_len) why[0] = '\0';
  if (!g_state.fatal.empty()) {
    set_why(why, why_len, g_state.fatal);
    return TND_PH_FATAL;
  }
  if (g_state.loaded) {
    // One load per process. A second call changes nothing: the same role gets OK,
    // another role is refused, and no running plugin is unloaded.
    set_why(why, why_len, "the plugin host is already loaded in this process");
    return g_state.role == role ? TND_PH_OK : TND_PH_FATAL;
  }
  const int rc = load_locked(role, config_path, why, why_len);
  if (rc == TND_PH_FATAL) {
    g_state.fatal = (why && why[0]) ? why : "plugins: start-up stopped";
    for (uint32_t k = kFirstKind; k <= kLastKind; ++k)
      if (role_hosts(role, k)) g_state.slots[k].note = "start-up stopped: " + g_state.fatal;
    // Keep the table readable for the fatal line, but drop every plugin: nothing
    // may run once start-up has been told to stop.
    for (auto it = g_state.plugins.rbegin(); it != g_state.plugins.rend(); ++it) {
      Loaded &p = **it;
      if (p.inited && p.desc && p.desc->shutdown) p.desc->shutdown(p.ctx);
      if (p.handle) dlclose(p.handle);
    }
    g_state.plugins.clear();
    g_state.gates.clear();
    for (KindSlot &sl : g_state.slots) {
      sl.candidates.clear();
      sl.selected = Candidate{};
    }
  }
  return rc;
}

size_t tnd_ph_table(char *buf, size_t cap) {
  if (reentered("tnd_ph_table")) return copy_out("", buf, cap);
  std::lock_guard<std::mutex> lk(g_mu);
  return copy_out(table_text(), buf, cap);
}

int tnd_ph_posture_fact(const char *key, const char *json_text) {
  if (key == nullptr || key[0] == '\0' || json_text == nullptr) return 0;
  if (reentered("tnd_ph_posture_fact")) return 0;
  nlohmann::json v = nlohmann::json::parse(json_text, nullptr, /*allow_exceptions=*/false);
  if (v.is_discarded()) return 0;
  std::lock_guard<std::mutex> lk(g_mu);
  g_state.facts[key] = std::move(v);
  return 1;
}

size_t tnd_ph_posture_report(char *buf, size_t cap) { return posture_report(buf, cap); }

int tnd_ph_ready_gate(char *why, size_t why_len) {
  if (reentered("tnd_ph_ready_gate")) {
    set_why(why, why_len, kReentered);
    return TND_PH_FATAL;
  }
  std::lock_guard<std::mutex> lk(g_mu);
  if (why && why_len) why[0] = '\0';
  if (!g_state.fatal.empty()) {
    set_why(why, why_len, g_state.fatal);
    return TND_PH_FATAL;
  }
  if (g_state.final_done) return TND_PH_OK;  // a gate is never called after FINAL
  g_state.final_done = true;
  const std::string fatal = run_gates_locked(TND_POSTURE_STAGE_FINAL);
  if (fatal.empty()) return TND_PH_OK;
  // Sticky, like a refused load: a later model open or gate call fails the same way.
  g_state.fatal = fatal;
  set_why(why, why_len, fatal);
  return TND_PH_FATAL;
}

const void *tnd_ph_provider(uint32_t kind, void **ctx) {
  if (ctx) *ctx = nullptr;
  if (reentered("tnd_ph_provider")) return nullptr;
  std::lock_guard<std::mutex> lk(g_mu);
  if (kind < kFirstKind || kind > kLastKind) return nullptr;
  const Candidate &c = g_state.slots[kind].selected;
  if (c.prov == nullptr) return nullptr;
  if (ctx) *ctx = c.plugin->ctx;
  return c.prov->vtable;
}

const void *tnd_ph_admission(uint32_t stage, void **ctx) {
  if (ctx) *ctx = nullptr;
  if (reentered("tnd_ph_admission")) return nullptr;
  std::lock_guard<std::mutex> lk(g_mu);
  const KindSlot &s = g_state.slots[TND_KIND_ADMISSION];
  // "prefer" pins one provider for the kind; it serves only its own stage.
  auto match = [stage](const Candidate &c) {
    return c.prov != nullptr &&
           static_cast<const tnd_admission_v1 *>(c.prov->vtable)->stage == stage;
  };
  const Candidate *hit = nullptr;
  if (s.selected.prov != nullptr && match(s.selected)) hit = &s.selected;
  for (const Candidate &c : s.candidates)
    if (hit == nullptr && match(c)) hit = &c;
  if (hit == nullptr) return nullptr;
  if (ctx) *ctx = hit->plugin->ctx;
  return hit->prov->vtable;
}

int tnd_ph_model_open(const char *uri, const char *revision, char *root, size_t root_cap,
                      char *why, size_t why_len) {
  // g_mu is released before the admin record is posted: a post may wait for the
  // provider's pump (TND_EV_OVERFLOW_BLOCK), and nothing may wait under g_mu.
  if (reentered("tnd_ph_model_open")) {
    if (root != nullptr && root_cap > 0) root[0] = '\0';
    set_why(why, why_len, kReentered);
    return TND_PH_FATAL;
  }
  std::unique_lock<std::mutex> lk(g_mu);
  if (why && why_len) why[0] = '\0';
  if (!g_state.fatal.empty()) {
    set_why(why, why_len, g_state.fatal);
    return TND_PH_FATAL;
  }
  if (!g_state.loaded) {
    // Fail closed: without a load the host cannot know whether a model source is
    // configured.
    set_why(why, why_len, "plugins: tnd_ph_model_open before tnd_ph_load");
    return TND_PH_FATAL;
  }
  const Candidate &c = g_state.slots[TND_KIND_MODEL_SOURCE].selected;
  if (c.prov == nullptr) {
    // The builtin reader opens the model. The admin record is written here too,
    // so every model open leaves one, not only a provider's; with no EVENTS
    // subscriber the post returns at its first branch. It is written before the
    // read, under the same rule as below: a refused record stops start-up.
    lk.unlock();
    if (!tnd::plugin_host::EventBus::get().post(TND_EV_ADMIN_MODEL_OPEN, 0, 0, uri,
                                                uri ? std::strlen(uri) : 0)) {
      set_why(why, why_len,
              "builtin model reader: the model-open admin event was refused (the no-loss event "
              "queue is full or has no room, and a refused admin event fails its action); the "
              "model is not opened");
      return TND_PH_FATAL;
    }
    return TND_PH_OK;
  }
  if (root == nullptr || root_cap < 2) {
    set_why(why, why_len, "model source: no room for the root");
    return TND_PH_FATAL;
  }
  const auto *ms = static_cast<const tnd_model_source_v1 *>(c.prov->vtable);
  root[0] = '\0';
  void *model = nullptr;
  char pwhy[256] = {0};
  tnd_ph_count_call(TND_KIND_MODEL_SOURCE);
  const tnd_status st = ms->open(c.plugin->ctx, uri ? uri : "", revision ? revision : "", root,
                                 root_cap, &model, pwhy, sizeof pwhy);
  pwhy[sizeof pwhy - 1] = '\0';
  const std::string who = std::string("model source ") + c.prov->name;
  if (st != TND_OK) {
    set_why(why, why_len,
            who + ": open " + (uri ? uri : "") + " returned status " + std::to_string(st) +
                (pwhy[0] ? std::string(": ") + pwhy : std::string()) +
                "; a configured model source has no fallback");
    return TND_PH_FATAL;
  }
  if (memchr(root, '\0', root_cap) == nullptr || root[0] != '/') {
    root[0] = '\0';
    set_why(why, why_len, who + ": open returned TND_OK without an absolute root");
    return TND_PH_FATAL;
  }
  // The engine reads every model file under this root, so the root must be a real
  // directory, and the caller gets its canonical path: a root that is a file, that
  // does not exist, or that does not fit `root` stops start-up.
  std::string canonical;
  const std::string bad = model_root_check(root, &canonical);
  if (!bad.empty() || canonical.size() + 1 > root_cap) {
    root[0] = '\0';
    set_why(why, why_len,
            who + ": open returned TND_OK, but " +
                (bad.empty() ? "the canonical root " + canonical + " needs " +
                                   std::to_string(canonical.size() + 1) + " bytes and the caller gave " +
                                   std::to_string(root_cap)
                             : bad) +
                "; a configured model source has no fallback");
    return TND_PH_FATAL;
  }
  std::memcpy(root, canonical.c_str(), canonical.size() + 1);
  void *const pctx = c.plugin->ctx;
  lk.unlock();
  // An admin record names what was opened (the first bytes of the URI). With no
  // EVENTS subscriber the post returns at its first branch. A refused record
  // fails the open, as a refused admin record fails every action (events.h,
  // TND_EV_OVERFLOW_FAIL_CLOSED): the model is closed, no root is returned and
  // start-up stops. The refused record still shows as a seq gap and a drop count.
  if (!tnd::plugin_host::EventBus::get().post(TND_EV_ADMIN_MODEL_OPEN, 0, 0, uri,
                                              uri ? std::strlen(uri) : 0)) {
    if (ms->close != nullptr) {
      tnd_ph_count_call(TND_KIND_MODEL_SOURCE);
      ms->close(pctx, model);
    }
    root[0] = '\0';
    set_why(why, why_len,
            who + ": the model-open admin event was refused (the no-loss event queue is full "
                  "or has no room, and a refused admin event fails its action); the model is "
                  "not opened");
    return TND_PH_FATAL;
  }
  lk.lock();
  g_state.model = model;
  return TND_PH_OPENED;
}

int tnd_ph_event_post(uint32_t kind, uint64_t req_id, uint64_t tenant_id, const void *payload,
                      size_t n) {
  return tnd::plugin_host::EventBus::get().post(kind, req_id, tenant_id, payload, n) ? 1 : 0;
}

void tnd_ph_events_size(uint32_t http_threads, uint32_t row_cap, uint32_t waiting_queue_cap,
                        uint32_t admit_cap_per_step, uint32_t fault_sources) {
  tnd::plugin_host::EventsSizing s;
  s.http_threads = http_threads;
  s.row_cap = row_cap;
  s.waiting_queue_cap = waiting_queue_cap;
  s.admit_cap_per_step = admit_cap_per_step;
  s.fault_sources = fault_sources;
  tnd::plugin_host::EventBus::get().size(s);
}

int tnd_ph_events_on(uint32_t cls) { return tnd::plugin_host::EventBus::get().on(cls) ? 1 : 0; }

int tnd_ph_usage_reserve(void) {
  using tnd::plugin_host::EventBus;
  const EventBus::Place p = EventBus::get().usage_reserve();
  return p == EventBus::Place::kHeld ? 1 : p == EventBus::Place::kRefused ? -1 : 0;
}

void tnd_ph_usage_give_back(void) { tnd::plugin_host::EventBus::get().usage_give_back(); }

void tnd_ph_usage_write(uint64_t req_id, uint64_t tenant_id, const struct tnd_usage *usage) {
  tnd::plugin_host::EventBus::get().usage_write(req_id, tenant_id, usage);
}

uint64_t tnd_ph_events_written(void) { return tnd::plugin_host::EventBus::get().writes(); }

void tnd_ph_count_call(uint32_t kind) {
  if (kind < kFirstKind || kind > kLastKind) return;
  g_calls[kind].n.fetch_add(1, std::memory_order_relaxed);
}

uint64_t tnd_ph_calls(uint32_t kind) {
  if (kind < kFirstKind || kind > kLastKind) return 0;
  return g_calls[kind].n.load(std::memory_order_relaxed);
}

uint64_t tnd_ph_counter(uint32_t which) {
  if (which == TND_PH_COUNT_PROVIDER_CALLS) {
    uint64_t sum = 0;
    for (uint32_t k = kFirstKind; k <= kLastKind; ++k)
      sum += g_calls[k].n.load(std::memory_order_relaxed);
    return sum;
  }
  return which < kHostCounts ? g_counters[which].load(std::memory_order_relaxed) : 0;
}

uint64_t tnd_ph_instance_id(void) {
  return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&g_instance_marker));
}

void tnd_ph_reset_for_test(void) {
  if (reentered("tnd_ph_reset_for_test")) return;
  std::lock_guard<std::mutex> lk(g_mu);
  unload_all();
  for (auto &c : g_counters) c.store(0, std::memory_order_relaxed);
  for (auto &c : g_calls) c.n.store(0, std::memory_order_relaxed);
}

}  // extern "C"
