/* The plugin-specific API of libskein's onnxruntime backend (libskein-backend-onnxruntime.so), reached with sk_plugin_symbol(ctx, "onnxruntime",
 * "<name>"). Bindings use it for what is not a computation: the library's state, ONNX export, whole models as one node. */
#ifndef SKEIN_ONNXRUNTIME_H
#define SKEIN_ONNXRUNTIME_H

#include "skein.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SKEIN_ONNXRUNTIME_API_VERSION 1

typedef struct skein_onnxruntime_info {
	bool available;                 /* the library was found and loaded */
	const char *library;            /* its path */
	const char *version;            /* "1.31.1" */
	int api_version;                /* the C API version in use */
	int header_api_version;         /* the C API version this plugin was built against */
	unsigned sessions;              /* sessions in the process-wide cache */
	const char *error;              /* why it is not available */
	int cuda_devices;               /* GPUs the CUDA runtime sees (0: see cuda_error) */
	const char *cuda_error;
} skein_onnxruntime_info;

/* "skein_onnxruntime_get_info" */
typedef void (*skein_onnxruntime_get_info_fn)(skein_onnxruntime_info *out);
/* "skein_onnxruntime_save": the program of a graph as an ONNX model file (opset 21, IR 10) */
typedef sk_status (*skein_onnxruntime_save_fn)(const sk_graph *g, const char *path);
/* "skein_onnxruntime_load_opaque": an ONNX model as one external node (run by this backend only, with a session of its own): a graph with the
 * model's inputs and outputs. options: "key=<json>" as for sk_backend_spec (the session options). */
typedef sk_status (*skein_onnxruntime_load_opaque_fn)(sk_context *ctx, const char *path, const char *const *options, size_t noptions, sk_graph **out);

#ifdef __cplusplus
}
#endif
#endif
