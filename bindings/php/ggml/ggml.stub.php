<?php

/** @generate-function-entries */

namespace Skein\ggml;

/** A GPU of the ggml backend (ggml-vulkan:N, ggml-cuda:N, ggml-hip:N), as a Buffers\Device: tensors on it are ggml device memory ($t->to(new Device('ggml-vulkan:0')) uploads, ->to(CpuDevice::get()) downloads). */
final class Device
{
    public function __construct(string $name) {}
}
