--TEST--
ggml: (residency) a Tensor libskein made resident stays usable by every operator: an eager operation on it (+, %, **) takes it back to host memory and computes there, as for any host Tensor, and plans read it again afterwards
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc'))) die('skip no device that is not host memory'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Sum};

$gpu = array_values(array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')))[0];
$x = Buffer::fromString(pack('l*', 7, -7, 9))->view(DType::Int32, [3]);
$g = new Graph(['y' => new Sum(new Input('x', DType::Int32, [3]) + 1)]);
$p = new Project(backend: 'ggml', options: ['device' => $gpu]);
for ($run = 0; $run < 8; $run++) $p->compute($g, ['x' => $x]);
echo "x became resident: ", Skein\resident($x) ? 'yes' : 'no', "\n";
echo "x still reports the host: ", $x->buffer->device->name, " ", $x->buffer->isHostAccessible() ? 'host-accessible' : 'device', "\n";
echo "x % 4: ", json_encode(($x % 4)->toArray()), "\n";
echo "x is host memory again: ", Skein\resident($x) ? 'no' : 'yes', "\n";
echo "x ** 2: ", json_encode(($x ** 2)->toArray()), "\n";
$x %= 5;
echo "x %= 5: ", json_encode($x->toArray()), "\n";
for ($run = 0; $run < 8; $run++) $y = $p->compute($g, ['x' => $x])[0]->toArray();
echo "a plan reads the new values: ", $y, "\n";
?>
--EXPECT--
x became resident: yes
x still reports the host: cpu host-accessible
x % 4: [3,-3,1]
x is host memory again: yes
x ** 2: [49,49,81]
x %= 5: [2,-2,4]
a plan reads the new values: 7
