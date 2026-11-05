<?php

/** @generate-function-entries */

namespace Skein\iree;

/**
 * The StableHLO (MLIR text) of a graph: the translation that the iree backend compiles. Inputs, captured tensors and scalars become the arguments of
 * `@main` in the order of the program; the last result is a Bool vector of run-time checks when there are any.
 */
function stablehlo(\Skein\Graph $graph, bool $checks = true): string {}

/**
 * The devices IREE can drive: the host CPU (`cpu`, compiled with llvm-cpu; its tensors are ordinary host tensors) and, where the driver libraries are present,
 * `iree-cuda:N`, `iree-vulkan:N`, `iree-hip:N`, `iree-metal:N`. Each entry: name, kind, label, arch (the compiler's name for it), memory (bytes, 0 unknown),
 * max_allocation, physical, unified (shares memory with the host), link_gbps (host link bandwidth, 0 until measured) and id.
 */
function devices(): array {}

/**
 * Compiles a graph ahead of time and writes the result to $path: a header, the IREE module and the captured tensors (weights). $target is `cpu` (llvm-cpu, for the host CPU, or
 * with options['cpu'] = a CPU name for a portable module), `cuda` (PTX for `cuda:sm_80`; default sm_80 with PTX 7.0: a driver of 450.80 or newer),
 * `vulkan` (`vulkan:rtx3090`, `vulkan:gfx906`, ... the compiler's names for a GPU), `hip:gfx906` or `metal` (the last two are written from the documentation and untested), or
 * a device index (`cuda:0`: compile for that GPU). Needs the IREE compiler library. Options: 'cpu', 'cuda_ptx', 'opt', 'flags' (more compiler flags), 'checks' (false: no run-time checks).
 */
function compile(\Skein\Graph $graph, string $path, string $target = 'cpu', array $options = []): void {}

/**
 * Loads a module written by compile(): a Graph with the inputs of the compiled graph (names, dtypes, shapes as they were) and its outputs. Needs the runtime only (the compiler is
 * not loaded). The weights are tensors over the mapped file. Run it with the iree backend on a device of the kind it was compiled for.
 */
function load(string $path): \Skein\Graph {}

/** The identity of the devices and their drivers: the device profile carries it, and is stale when it differs. */
function fingerprint(): string {}

/** The runtime version, the compiler (its version, or the reason it is not available: it is loaded the first time a module has to be compiled), the cache directory and the number of devices. */
function info(): array {}

/**
 * Where the iree backend would run a graph: the stages (a device, the program steps, the memory of weights, state and activations, the bytes passed on to the next stage) and a readable
 * report, for the options of `withBackend('iree', $options)`: 'devices' (a list of names, or name => memory cap: `['cuda:0' => '20G', 'vulkan:0' => '28G', 'cpu' => '16G']`),
 * 'placement' ('auto', 'pipeline', 'single', 'replicate'), 'dimensions' (bounds, default those of the graph's withDimensions()),
 * 'pins' (operation name => device, e.g. ['take' => 'cpu']), 'profile' (device name => measured speeds, as in the profile file; else the profile file, else defaults by kind),
 * 'workload' (a list of ['<dimension>' => size, ..., 'weight' => w]: the sizes the graph is used with), 'simulate' (name => ['kind' => 'cuda', 'memory' => '24G', 'link_gbps' => 12, ...profile keys]:
 * devices that do not exist, for planning only; 'devices' then names them). $inputs (name => Tensor, optional) give the sizes of unknown dimensions when there are no bounds. Throws a
 * ValueError with the breakdown (weights, state, activations, what is available) when the graph does not fit.
 *
 * @return array{stages: list<array>, seconds: float, measured_profile: bool, report: string, extent: array{typical: int, max: int}}
 */
function placement(\Skein\Graph $graph, array $options = [], array $inputs = []): array {}

/** A GPU (or other accelerator) of the iree backend, as a Buffers\Device: tensors on it are IREE device memory ($t->to(new Device('iree-cuda:0')) uploads, ->to(CpuDevice::get()) downloads). */
final class Device
{
    public function __construct(string $name) {}
}
