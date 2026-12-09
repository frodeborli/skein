--TEST--
ggml: conv2d on every ggml device (ggml-cuda: the plugin's own kernel where the weight and the precision allow, vision.cu; else ggml's im2col and a product) equals the reference within matmul's contract at each precision: strides, padding, dilation, odd sizes, 1x1, Float32/Float16/BFloat16 weights
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--INI--
memory_limit=2G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../vision.inc';
$targets = [];
foreach (Skein\backends()['ggml'] as $d) if (!str_starts_with($d, 'ggml-rpc')) $targets[$d] = ['ggml', ['device' => $d]];
vis_conv_check($targets);
vis_conv_range($targets);
/* each of the plugin's kernels on every case, whatever the shape: the implicit product on the tensor cores (5x3, 5x5 and 7x7 kernels are
 * not its: those run as the other), the staged columns with cuBLAS's product */
foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) foreach (['implicit', 'gemm'] as $kind)
    vis_conv_check(["$d conv2d_kernel=$kind" => ['ggml', ['device' => $d, 'conv2d_kernel' => $kind]]], ['medium', 'high'], [
        'many positions (the implicit kernel by default), 70 channels, 100 outputs' => [[1, 70, 37, 41], [100, 70, 3, 3], true, 1, 1, 1],
        '3x3 stride 2, 33 outputs, 19 x 35' => [[2, 20, 19, 35], [33, 20, 3, 3], true, 2, 1, 1],
        '3 outputs (an image)' => [[1, 32, 24, 24], [3, 32, 3, 3], true, 1, 1, 1],
        '2x2 stride 2 (a patch)' => [[1, 3, 34, 30], [48, 3, 2, 2], true, 2, 0, 1],
        '3x3 dilation 2' => [[1, 17, 20, 20], [18, 17, 3, 3], false, 1, 2, 2],
    ]);
/* the plugin's own kernel off (ggml's im2col and product): the same contract */
$cuda = array_filter($targets, fn($k) => str_starts_with($k, 'ggml-cuda'), ARRAY_FILTER_USE_KEY);
foreach ($cuda as $d => $t) vis_conv_check(["$d conv2d_kernel=off" => ['ggml', ['device' => $d, 'conv2d_kernel' => 'off']]], ['medium']);
/* a convolution whose staged columns pass the staging bound (128 MiB): several bands of output rows, the last one shorter */
foreach ($cuda as $d => $t) vis_conv_check([$d => $t], ['medium'], ['bands' => [[1, 64, 300, 301], [8, 64, 3, 3], true, 1, 1, 1]]);
/* which ran: the plugin's own nodes */
foreach ($cuda as $d => $t) {
    $p = new Skein\Project(backend: 'ggml', options: ['device' => $d]);
    $g = new Skein\Graph(['y' => new Skein\Conv2d(new Skein\Input('x', Buffers\DType::Float32, [1, 4, 6, 6]), vis_rand([5, 4, 3, 3]), vis_rand([5]), 1, 1)]);
    $p->compute($g, ['x' => vis_rand([1, 4, 6, 6])]);
    $info = $p->stats($g)['plans'][0]['backend_info'] ?? [];
    echo "own nodes on $d: ", ($info['own_nodes'] ?? '?'), "\n";
}
if (!array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cuda'))) echo "no ggml-cuda device: its own nodes not checked\n";
?>
--EXPECTREGEX--
(?s)every conv2d case within the contract
every conv2d range case within the contract
(.*own nodes on ggml-cuda:0: 1\b.*|no ggml-cuda device: its own nodes not checked\n?)
