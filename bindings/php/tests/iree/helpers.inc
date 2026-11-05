<?php
use Buffers\{Buffer, DType, Tensor};

function f32(array $flat, array $shape): Tensor { return Buffer::fromString(pack('g*', ...$flat))->view(DType::Float32, $shape); }
function i64(array $flat, array $shape): Tensor { return Buffer::fromString(pack('q*', ...$flat))->view(DType::Int64, $shape); }
function host(Tensor $t): Tensor { return $t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()); }
/** the values of a tensor as nested arrays, floats rounded */
function vals($t, int $digits = 4) { $a = json_decode(json_encode(host($t)), true); return rounded($a, $digits); }
function rounded($x, int $d) { return is_array($x) ? array_map(fn($y) => rounded($y, $d), $x) : (is_float($x) ? round($x, $d) : $x); }
function skip_without_compiler(): void { if (!extension_loaded('skein') || Skein\iree\info()['compiler'] === null) die('skip the IREE compiler library is not available'); }
function skip_without_device(string $kind): void
{
    skip_without_compiler();
    if (getenv('SKEIN_IREE_NO_GPU')) die('skip GPU tests are not run under valgrind');
    foreach (Skein\iree\devices() as $d) if ($d['kind'] === $kind && !str_contains($d['label'], 'llvmpipe')) return;
    die("skip no $kind device");
}
