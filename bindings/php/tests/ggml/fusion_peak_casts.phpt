--TEST--
ggml-cuda (compiler 4): fusion's measure of a plan's peak (stats "fusion_peak_bytes": unfused, its groups formed; the memory rule's figures) counts a cast as a value of its own. It counted one as a view, as it was while ggml held a BFloat16 product in Float32; the plugin holds BFloat16 as it is now, and its widenings are copies. Counted as none, the unfused peak of a norm and residual add of BFloat16 rows was 16.8 MB against ggml's 41.9, and Qwen3's backward norms with their widenings were refused as holding more than the plan's peak. Here the predicted peaks against what ggml lays out, unfused and fused
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=2G
--ENV--
SKEIN_FUSE_MEASURE=0
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../vision.inc';
/* (a known limit, not a bound of this test: fusion's measure does not see what the backend makes inside a named operation of its own. A norm
 * gradient whose dw the plugin computes (the product of dy and the normed x, its transposed copy and the column sum) was predicted at 25.2 MB
 * fused against the 58.7 MB ggml lays out, of [4096, 1024] BFloat16 rows) */
use Buffers\DType;
use Skein\{Add, Cast, Graph, Input, RmsNorm};
$R = 4096; $D = 1024;
$x = new Input('x', DType::BFloat16, [$R, $D]); $r = new Input('r', DType::BFloat16, [$R, $D]); $w = new Input('w', DType::Float32, [$D]);
$h = new Cast(new RmsNorm(new Cast($x, DType::Float32), $w), DType::BFloat16);
$s = new Cast(new Add(new Cast($h, DType::Float32), new Cast($r, DType::Float32)), DType::BFloat16);
$g = new Graph(['s' => $s, 'y' => new Cast(new RmsNorm(new Cast($s, DType::Float32), $w), DType::BFloat16)]);
$in = ['x' => vis_rand([$R, $D], 1.0, DType::BFloat16), 'r' => vis_rand([$R, $D], 1.0, DType::BFloat16), 'w' => vis_rand([$D], 1.0, null, 1.0)];
$laid = [];
foreach (['0', '1'] as $fz) {   /* (unfused, then fused: what ggml lays out each way) */
    putenv("SKEIN_FUSE=$fz");
    $p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
    $p->compute($g, $in);
    foreach ($p->stats($g)['plans'] as $pl) {
        if ($fz === '0') $laid[0] = $pl['backend_info']['graph_bytes'];
        elseif (isset($pl['fusion_peak_bytes'])) { $laid[1] = $pl['backend_info']['graph_bytes']; $pred = $pl['fusion_peak_bytes']; }
    }
}
putenv('SKEIN_FUSE');
foreach (['unfused', 'fused'] as $k => $what) {
    $q = $pred[$k] / $laid[$k];
    printf("%s: predicted within a third of ggml's: %s\n", $what, $q > 2 / 3 && $q < 4 / 3 ? 'yes' : sprintf('no (%.1f MB against %.1f)', $pred[$k] / 1048576, $laid[$k] / 1048576));
}
?>
--EXPECT--
unfused: predicted within a third of ggml's: yes
fused: predicted within a third of ggml's: yes
