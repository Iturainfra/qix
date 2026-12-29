/* posture.h -- the start-up report and the ready gate. Version 0.
 *
 * The start-up report ("posture report") is one JSON object the engine builds
 * from what it already knows at start: which provider runs each kind, which
 * plugins were refused and why, which admission provider fills each stage, and
 * the facts the engine's own code deposited (the offline switch, which file
 * formats may be read, the world size, and so on). It holds facts only. It
 * holds no prompt text, no key and no credential, and the open engine judges
 * none of it.
 *
 * A ready gate is one call a plugin registers during its init. The engine calls
 * every registered gate twice in a process:
 *   TND_POSTURE_STAGE_SELECTED  at the end of the plugin load, once every
 *                               provider is chosen, in every process that loads
 *                               plugins (tnd-serve, the router, each rank);
 *   TND_POSTURE_STAGE_FINAL     once more in a rank, with the facts of the
 *                               finished start: rank 0 just before it reports
 *                               ready, and a tensor-parallel follower rank just
 *                               before it starts to follow rank 0. The router
 *                               and tnd-serve have no FINAL stage.
 * A gate that returns anything but TND_OK stops start-up: the process ends with
 * exit status 2 and prints the gate's `why`. A gate is never called after
 * FINAL, and never on a per-step or per-request path.
 *
 * The table is reached through tnd_host_api.posture, appended in ABI 1.1. A
 * plugin built against 1.0 never reads it. A plugin that needs it checks all of
 *   host->abi_minor >= TND_POSTURE_ABI_MINOR
 *   host->struct_size >= offsetof(tnd_host_api, posture) + sizeof(void *)
 *   host->posture != NULL and host->posture->version == TND_POSTURE_VERSION
 * before it reads the table. The minor check matters: another table appended to
 * tnd_host_api in a later minor can have the same size and shape, so struct_size
 * alone cannot tell them apart.
 *
 * Threads: init and the gates run while the engine holds its plugin-host lock.
 * Call report() and gate_ready() on the thread that is running init or the gate.
 * A thread the plugin started that calls report() waits until init or the gate
 * returns, so init and the gate must never wait on such a thread. The engine's
 * own tnd_ph_* functions are not for plugins: one called from inside init or a
 * gate is refused (it prints an error line and returns its failure value) rather
 * than waiting on the lock its caller holds.
 *
 * Reserved fact: facts.http, deposited by the open static API key and TLS work
 * once it lands; nothing deposits it today. Its shape:
 *   {"api_key": bool, "api_key_routes": ["inference", "admin", "metrics"],
 *    "tls": bool}
 * api_key_routes lists the route classes the static key guards; "inference"
 * means every /v1 request.
 *
 * Report keys are append-only, and the top-level "schema" key is
 * "tnd.posture.v0" (json.h rule 6). docs/user/plugins.md, "Start-up report and
 * ready gate", lists the keys.
 */
#ifndef TND_PLUGIN_POSTURE_H
#define TND_PLUGIN_POSTURE_H

#include "tnd/plugin/tnd_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TND_POSTURE_VERSION 0u
/* The tnd_plugin.h ABI minor that appended tnd_host_api.posture. */
#define TND_POSTURE_ABI_MINOR 1u
#define TND_POSTURE_SCHEMA "tnd.posture.v0"

/* The two moments a gate is called. */
#define TND_POSTURE_STAGE_SELECTED 1u
#define TND_POSTURE_STAGE_FINAL    2u

/* A ready gate. `ctx` is the ctx the plugin's init returned. `report` is the
 * start-up report as of this stage, `report_len` bytes, NUL-terminated, valid
 * for the call only. Return TND_OK to let start-up go on; anything else stops
 * it, with the reason written into `why` (at most why_len bytes, NUL included). */
typedef tnd_status (*tnd_posture_gate_fn)(void *ctx, uint32_t stage, const char *report,
                                          size_t report_len, char *why, size_t why_len);

typedef struct tnd_posture_v0 {
  uint32_t struct_size;
  uint32_t version; /* TND_POSTURE_VERSION */
  /* The start-up report as it stands now. Writes at most cap-1 bytes and a NUL
   * into buf and returns the length the whole report needs; buf may be NULL with
   * cap 0 to ask for the length. Call it from init or from a gate, on the
   * thread that runs it. */
  size_t (*report)(char *buf, size_t cap);
  /* Register `gate` for the plugin whose init is running. Call it from init
   * only; at any other time it returns TND_E_INVALID. One gate per plugin: a
   * second call replaces the first. */
  tnd_status (*gate_ready)(tnd_posture_gate_fn gate);
} tnd_posture_v0;

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TND_PLUGIN_POSTURE_H */
