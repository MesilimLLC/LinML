/*
 * linml.h — C ABI for LinML (https://github.com/mesalimllc/LinML)
 *
 * In-process inference against a compiled LinML/ORT session. This is the
 * same pipeline `linml run` uses (provider selection, plugin EP registration,
 * artifact-aware session creation), exposed for embedding: Python ctypes,
 * Go (cgo), Rust (extern "C"), or any FFI that can call C.
 *
 * Concurrency: a session handle may be used from one thread at a time.
 * Separate handles may be used on separate threads. liblinml.so is
 * thread-safe.
 *
 * Error reporting: functions returning pointers return NULL on failure;
 * linml_last_error() then describes the failure for the calling thread.
 * linml_last_error() returns a pointer valid until the next linml_* call
 * on the same thread; it is never NULL (returns "" when no error is set).
 *
 * Ownership: pointers returned by linml_session_run (and linml_session_provider)
 * are heap-allocated and must be released with linml_string_free().
 * Session handles must be released with linml_session_free().
 *
 * Search paths for libonnxruntime.so: liblinml.so carries RPATH=$ORIGIN and
 * expects the ONNX Runtime native library next to it (as shipped in the
 * platform wheels). Alternatives: LD_LIBRARY_PATH, or preload with
 * RTLD_GLOBAL. CPU inference works out of the box; GPU EPs additionally
 * need their provider libraries discoverable (same rules as the CLI).
 */
#ifndef LINML_H
#define LINML_H

#ifdef __cplusplus
extern "C" {
#endif

#define LINML_ABI_VERSION 1

/* Version string, e.g. "linml/0.7.0". Static storage; do not free. */
const char *linml_version(void);

/* Last error for the calling thread, or "" if none. Valid until the next call. */
const char *linml_last_error(void);

/*
 * Create a session.
 *   model_path        - path to an .onnx model (required)
 *   provider          - NULL/"" for auto selection, or a CLI alias
 *                       ("cpu", "cuda", "trt", "trt-rtx", "openvino", "migraphx", "qnn")
 *                       or a raw EP name ("CPUExecutionProvider").
 *   ep_options_json   - NULL, or a flat JSON object of string -> string options,
 *                       e.g. {"trt:trt_engine_cache_enabled":"1"}; provider:key
 *                       scoping matches the CLI's --ep-option. LINML_EP_LIBRARIES
 *                       is honored for plugin libraries.
 *   require_provider  - non-zero: fail unless the requested provider is used
 *                       (exit-3 semantics from the CLI)
 * Returns NULL on failure; see linml_last_error().
 */
void *linml_session_create(const char *model_path,
                           const char *provider,
                           const char *ep_options_json,
                           int require_provider);

/*
 * Run inference. inputs_json matches the `linml run --inputs` schema:
 *   {"tensors":[{"name":"x","type":"float32","shape":[3,2],"data":[1,2,3,4,5,6]}]}
 * Returns a newly allocated JSON string (same shape as `linml run --json`),
 * or NULL on failure (bad input, inference error, provider died, ...).
 * Free with linml_string_free.
 */
char *linml_session_run(void *session, const char *inputs_json);

/* Provider actually selected for this session (e.g. "CPUExecutionProvider").
 * Newly allocated; free with linml_string_free. NULL on failure. */
char *linml_session_provider(void *session);

/* Release a session created by linml_session_create. Passing NULL is a no-op. */
void linml_session_free(void *session);

/* Free a string returned by this library. Passing NULL is a no-op. */
void linml_string_free(char *s);

#ifdef __cplusplus
}
#endif

#endif /* LINML_H */
