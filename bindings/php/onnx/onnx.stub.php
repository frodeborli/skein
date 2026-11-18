<?php // SPDX-License-Identifier: MIT OR Apache-2.0

/**
 * @generate-function-entries
 * @generate-legacy-arginfo 80300
 */

namespace Skein\onnx;

/**
 * Imports an ONNX model with libskein's importer (no ONNX Runtime): the result is a Graph of Expressions (primitives; ONNX nodes with a
 * decomposition such as GroupQueryAttention become their named operations; operators without a mapping are opaque nodes, which no backend
 * runs). Its inputs and outputs (names, dtypes, symbolic dimensions) are those of the model; weights are constant Tensors (memory mapped where
 * the file allows it). $options: 'fold' (default true: constant nodes are computed at import), 'kv_cache' ('shared': GroupQueryAttention's
 * caches as preallocated tensors written in place).
 */
function load(string $path, array $options = []): \Skein\Graph {}

/**
 * Writes the program of a graph as an ONNX model (opset 21): inputs and outputs keep their names (not starting with _, no output named like an input),
 * captured tensors and scalars become initializers, nodes with a decomposition and opaque nodes are written as the operators they were. libskein's writer.
 */
function save(\Skein\Graph $graph, string $path): void {}
