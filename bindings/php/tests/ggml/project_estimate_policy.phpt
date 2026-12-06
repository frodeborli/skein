--TEST--
Skein\Project (widen round 7): the arrangement's estimate of a placed graph plans it under the graph's policy: attention_grad, which the ggml plugin
claims only with fused kernels, counts as the plugin's, not as its decomposition over [B, H, T, T]. Before, the estimate's program could have no
policy (fused kernels off): this graph's estimate was 4.63 GB, a LoRA step counted its 16 attentions and their gradients as decompositions
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cuda:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use Skein\{Attention, Graph, Input, Mul, Project, Sum};
$p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cuda:0']]);
$in = fn($n) => new Input($n, DType::Float32, [1, 8, 4096, 64]);
$q = $in('q');
$g = new Graph(Skein\grad(new Sum(new Mul(new Attention($q, $in('k'), $in('v'), null, null, true), $in('r'))), ['dq' => $q]));
$p->add($g, name: 'attn');
$p->placement($g);
preg_match("/'attn'[^\n]*?all of it \(([0-9.]+) (MB|GB)\)/", $p->explain(), $m) || print($p->explain());
$mb = (float)$m[1] * ($m[2] === 'GB' ? 1000 : 1);
echo $mb < 1000 ? "the plugin's attention_grad counted\n" : "estimated $m[1] $m[2]: the decomposition counted\n";
?>
--EXPECT--
the plugin's attention_grad counted
