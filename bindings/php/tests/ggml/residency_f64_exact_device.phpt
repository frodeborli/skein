--TEST--
pjrt: (residency) a device that holds Float64 exactly (pjrt) does get a Float64 tensor made resident, with its values unchanged: the rule is the device's, not the dtype's
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['pjrt'] ?? [])) die('skip no pjrt device (SKEIN_PJRT_PLUGIN, SKEIN_PLUGIN_PATH)'); ?>
--ENV--
SKEIN_PROFILE=none
TF_CPP_MIN_LOG_LEVEL=3
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Sum};

$dev = array_values(Skein\backends()['pjrt'])[0];
$k = 1024;   // 8 MB of Float64
$v = 1.0 + 1e-9;
$w = Buffer::fromString(str_repeat(pack('e', $v), $k * $k))->view(DType::Float64, [$k, $k]);
$g = new Graph(['y' => new Sum(new Input('w', DType::Float64, [$k, $k]))]);
$p = new Project(backend: 'pjrt', options: ['device' => $dev]);
for ($run = 0; $run < 8; $run++) $y = $p->compute($g, ['w' => $w])[0]->toArray();
echo "the sum is exact: ", abs($y - $k * $k * $v) < 1e-6 ? 'yes' : "NO $y", "\n";
echo "the Float64 tensor is on the device: ", $w->buffer->isHostAccessible() ? 'NO, host memory' : 'yes', "\n";
echo "its values are as they were: ", $w->toArray()[0][0] === $v ? 'yes' : 'NO', "\n";
?>
--EXPECT--
the sum is exact: yes
the Float64 tensor is on the device: yes
its values are as they were: yes
