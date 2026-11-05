/* The plugin-specific API of libskein's iree backend (libskein-backend-iree.so), reached with sk_plugin_symbol(ctx, "iree", "<name>").
 * Bindings use it for what is not a computation: the StableHLO of a graph, the devices, compiled modules on disk, the placement planner.
 * Strings returned (char *) are malloc'd JSON or text: release them with skein_iree_free. */
#ifndef SKEIN_IREE_H
#define SKEIN_IREE_H

#include "skein.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SKEIN_IREE_API_VERSION 1

/* "skein_iree_stablehlo": the StableHLO (MLIR text) the backend compiles for a graph; the last result is a Bool vector of run-time checks
 * when there are any (checks false: none) */
typedef sk_status (*skein_iree_stablehlo_fn)(const sk_graph *g, bool checks, char **out);
/* "skein_iree_devices": the devices IREE drives (enumerating starts the GPU drivers): a JSON list of {name, kind, label, arch, memory,
 * max_allocation, physical, unified, link_gbps, id}; id is the DLPack device id (type kDLExtDev) of tensors on it */
typedef char *(*skein_iree_devices_fn)(void);
/* "skein_iree_info": {runtime, compiler (null when not available, then compiler_error), cache_dir, devices} */
typedef char *(*skein_iree_info_fn)(void);
/* "skein_iree_fingerprint": the identity of the devices and drivers (a device profile carries it) */
typedef char *(*skein_iree_fingerprint_fn)(void);
/* "skein_iree_compile": compiles a graph ahead of time into one file (module and weights). target: cpu, cuda, vulkan, hip, metal, with an
 * architecture (cuda:sm_80, vulkan:gfx906) or a device index (cuda:0). options "key=<json>": cpu, cuda_ptx, opt, flags, checks, cache */
typedef sk_status (*skein_iree_compile_fn)(const sk_graph *g, const char *path, const char *target, const char *const *options, size_t noptions);
/* "skein_iree_load": a file written by compile as a graph (one external node run by this backend; the weights are the mapped file) */
typedef sk_status (*skein_iree_load_fn)(sk_context *ctx, const char *path, sk_graph **out);
/* "skein_iree_placement": where the backend would run a graph, as JSON {stages, seconds, measured_profile, extent, report}. options as for
 * withBackend('iree', ...): devices, placement, dimensions, pins, profile, workload, simulate; inputs (by name) give the sizes of unknown
 * dimensions when there are no bounds */
typedef sk_status (*skein_iree_placement_fn)(const sk_graph *g, const char *const *options, size_t noptions, const char *const *input_names,
                                             const DLManagedTensorVersioned *const *input_tensors, size_t ninputs, char **json);
/* "skein_iree_free" */
typedef void (*skein_iree_free_fn)(void *p);

#ifdef __cplusplus
}
#endif
#endif
