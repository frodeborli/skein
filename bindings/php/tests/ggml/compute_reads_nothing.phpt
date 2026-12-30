--TEST--
ggml: a repeated tiny compute reads no files (the devices' live memory figures, the cgroup's and /proc/self/status, were read for every result tensor: 80 system calls, 0.1 ms and more a compute)
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['ggml'])) die('skip needs ggml');
if (!is_readable('/proc/self/io')) die('skip needs /proc/self/io');
if (!is_file(__DIR__ . '/../../skein-std/vendor/autoload.php') && !getenv('SKEIN_STD')) die('skip needs skein-std'); ?>
--INI--
memory_limit=1G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{DType, Tensor};
require getenv('SKEIN_STD') ? getenv('SKEIN_STD') . '/vendor/autoload.php' : __DIR__ . '/../../skein-std/vendor/autoload.php';
use Skein\{Graph, Input, Project, RandomUniform};
$rchar = fn() => (int)preg_replace('/^.*rchar: (\d+).*$/s', '$1', file_get_contents('/proc/self/io'));
$p = Project::default();
$g = new Graph([new RandomUniform(new Input('seed', DType::Int64, []), new Input('offset', DType::Int64, []), [4096])]);
$in = ['seed' => Tensor::fromArray(1, DType::Int64), 'offset' => Tensor::fromArray(5, DType::Int64)];
for ($i = 0; $i < 20; $i++) $p->compute($g, $in);
$a = $rchar();
for ($i = 0; $i < 100; $i++) $p->compute($g, $in);
$per = ($rchar() - $a) / 100;
echo "bytes read from files by a compute: ", $per < 200 ? 'none to speak of' : "NO ($per)", "\n";
?>
--EXPECT--
bytes read from files by a compute: none to speak of
