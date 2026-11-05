<?php

/** @generate-function-entries */

namespace Skein\onnx;

/** Whether the ONNX Runtime library was found and loaded (INI skein.onnxruntime_library, environment variable SKEIN_ONNXRUNTIME_LIBRARY). */
function available(): bool {}

/** The library: path, version and the C API version in use, and the compiled-in API version; or the reason it was not loaded. */
function info(): array {}

/**
 * Imports an ONNX model: the result is a Graph of Expressions (primitives; composites such as GroupQueryAttention, which the onnxruntime backend
 * runs as the operator and other backends as their decomposition; opaque nodes for operators without a mapping, onnxruntime only). Its inputs and
 * outputs (names, dtypes, symbolic dimensions) are those of the model; weights are constant Tensors (memory mapped where the file allows it).
 * Needs no ONNX Runtime library to import; running on the onnxruntime backend does. Sessions are cached per process, so PHP-FPM workers pay once.
 * $providers: 'cpu' (default) or 'cuda' / 'cuda:N' first. $options: 'threads', 'optimization' ('disabled', 'basic', 'extended', 'all') (anything
 * given pins the graph to the onnxruntime backend with these), 'fold' (default true: constant nodes are computed at import), 'import' (false: the
 * whole model as one opaque external node with a session of its own).
 */
function load(string $path, array $providers = ['cpu'], array $options = []): \Skein\Graph {}

/**
 * Writes the program of a graph as an ONNX model (opset 21): inputs and outputs keep their names (not starting with _, no output named like an input),
 * captured tensors and scalars become initializers, composites and opaque nodes are written as the operators they were. Needs the ONNX Runtime
 * library (the translation is the backend's).
 */
function save(\Skein\Graph $graph, string $path): void {}

/** The CUDA devices that the CUDA runtime sees (['devices' => n]), or why it does not (['devices' => 0, 'error' => ...]). */
function cuda_info(): array {}

/**
 * Copies the elements of $src into $dst (same shape and dtype), where either may be in host or CUDA memory (an upload or a download into memory that already exists: the way to feed
 * the fixed tensors of a CUDA graph run). `$dst` must be writable.
 */
function copy_into(\Buffers\Tensor $dst, \Buffers\Tensor $src): void {}
/** @internal A read-only Tensor over the memory of a Tensor (constants of the importer are folded into memory that may then be treated as weights: baked into the plan). */
function _freeze(\Buffers\Tensor $t): \Buffers\Tensor {}
/** @internal The reader of ONNX files, for the importer. */
function _parse(string $path): array {}
/** @internal An ONNX operator as an external node of the graph. */
function _external(string $raw, string $op, string $domain, int $opset, array $present, array $operands, array $outputs, ?string $decomposer = null): array {}

/** The CUDA device `cuda:N` of the onnxruntime backend, as a Buffers\Device: tensors on it are CUDA memory ($t->to(new CudaDevice(0)) uploads, ->to(CpuDevice::get()) downloads). */
final class CudaDevice
{
    public function __construct(int $id = 0) {}
}
