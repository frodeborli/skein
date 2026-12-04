<?php // SPDX-License-Identifier: MIT OR Apache-2.0

/**
 * @generate-function-entries
 * @generate-legacy-arginfo 80300
 */

namespace Skein\ggml;

/** A GPU of the ggml backend (ggml-vulkan:N, ggml-cuda:N, ggml-hip:N), as a Buffers\Device: tensors on it are ggml device memory ($t->to(new Device('ggml-vulkan:0')) uploads, ->to(CpuDevice::get()) downloads). */
final class Device
{
    public function __construct(string $name) {}
}

namespace Skein\pjrt;

/** A device of the pjrt backend (pjrt-cuda:N: XLA through its PJRT plugin), as a Buffers\Device: tensors on it are PJRT buffers ($t->to(new Device('pjrt-cuda:0')) uploads, ->to(CpuDevice::get()) downloads). */
final class Device
{
    public function __construct(string $name) {}
}

namespace Skein\node;

/** (round 104) A device of a skein-node, another machine's (the backend "node": "<node name>/ggml-cuda:0"), as a Buffers\Device: tensors on it live on the node ($t->to(CpuDevice::get()) brings them here). */
final class Device
{
    public function __construct(string $name) {}
}
