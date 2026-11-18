--TEST--
pjrt: computeInto() with a destination that is also an input (the in-place update) donates that buffer to the result: the same values as without (results as if computed before anything was written), and the plan says so (the plain executable, never run, is never compiled)
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['pjrt'])) die('skip no PJRT plugin (SKEIN_PJRT_PLUGIN)'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use Skein\Sum;
$dev = new Skein\pjrt\Device(Skein\backends()['pjrt'][0]);
$p = new Input('p', DType::Float32, [4]); $m = new Input('m', DType::Float32, [4]);
$g = new Graph(['p' => $p - $m * 0.5, 'm' => $m * 0.9 + $p, 'n' => new Sum($p * $p)]);
$pr = new Skein\Project(backend: 'pjrt');
$pt = Buffer::fromString(pack('g*', 1, 2, 3, 4))->view(DType::Float32, [4])->to($dev);
$mt = Buffer::fromString(pack('g*', 1, 1, 1, 1))->view(DType::Float32, [4])->to($dev);
$n = (new Buffer(4))->view(DType::Float32, []);
for ($i = 0; $i < 3; $i++) $pr->computeInto($g, ['p' => $pt, 'm' => $mt, 'n' => $n], ['p' => $pt, 'm' => $mt]);
echo json_encode($pt->to(Buffers\CpuDevice::get())->jsonSerialize()), ' ', json_encode($mt->to(Buffers\CpuDevice::get())->jsonSerialize()), ' ', $n->value, "\n";
foreach ($pr->stats($g)['plans'] as $pl) echo json_encode($pl['outputs']), ': ', $pl['backend_info']['donation_variants'], " donating executable(s), the plain one ", $pl['backend_info']['plain_compiled'] ? 'compiled' : 'never compiled', "\n";
?>
--EXPECT--
[-1.5550000667572021,-2.005000114440918,-2.455000162124634,-2.9049999713897705] [1.5390000343322754,3.749000072479248,5.9589996337890625,8.168999671936035] 1.6099996566772
["p","m","n"]: 1 donating executable(s), the plain one never compiled
