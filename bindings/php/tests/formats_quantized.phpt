--TEST--
load() of quantised safetensors checkpoints (tools/formats/make_fixtures.py: made with vLLM's AWQ/GPTQ packers, compressed-tensors' compressors, transformers' gpt-oss MXFP4 conversion; FP8 block scales, ModelOpt NVFP4 and MLX by their formulas): one tensor under the dense name, converted to a block format where that holds the values (exact, or Q4_1 within the Float16 rounding of its minimum), else the dequantisation; 'convert' => false: the dequantisation, equal to the reference (NVFP4: within Float32 rounding of the global scale); FP8 blocks that do not divide the weight (regression: the block size was taken from the scale's shape)
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use Skein\Cast;

$base = __DIR__ . '/formats/q';
function fmt($e): string
{
    if ($e instanceof Skein\Expression && $e->op->value === 'tensor' && $e->dtype === null && preg_match('/\[dtype\] => (\S+)/', print_r($e, true), $m)) return $m[1];
    return 'dequantised';
}
function vals($e): array
{
    $j = (new Skein\Graph(['v' => new Cast($e, DType::Float64)]))->compute([])[0]->jsonSerialize();
    $o = [];
    array_walk_recursive($j, function ($x) use (&$o) { $o[] = $x; });
    return $o;
}
foreach (glob("$base/*", GLOB_ONLYDIR) as $d) {
    $r = vals(Skein\load("$d/ref.npy")->outputs['ref']);
    $mx = max(array_map('abs', $r));
    $info = Skein\tensors_info($d)['tensors'];
    $name = null;
    foreach ($info as $n => $t) if ($t['layout'] !== 'dense') $name = $n;
    $line = sprintf('%-16s %-18s %-14s', basename($d), $info[$name]['layout'], json_encode($info[$name]['shape']));
    foreach ([true, false] as $conv) {
        $e = Skein\load($d, ['names' => [$name], 'convert' => $conv])->outputs[$name];
        $v = vals($e);
        $md = 0.0;
        foreach ($r as $i => $x) $md = max($md, abs($x - $v[$i]));
        $q = $md == 0 ? 'exact' : ($md <= 1e-7 * $mx ? 'within 1e-7' : ($md <= 3e-4 * $mx ? 'within 3e-4' : sprintf('OFF by %.3g of the largest', $md / $mx)));
        $line .= $conv ? sprintf(' %-11s %-12s', fmt($e), $q) : " dequantised $q";
    }
    echo rtrim($line), "\n";
}
?>
--EXPECT--
awq_g128         awq                [64,128]       q4_1        within 3e-4  dequantised exact
awq_g16          awq                [64,128]       dequantised exact        dequantised exact
awq_g32          awq                [64,128]       q4_1        within 3e-4  dequantised exact
ct_fp8_block     fp8                [64,128]       dequantised exact        dequantised exact
ct_fp8_channel   fp8                [64,128]       dequantised exact        dequantised exact
ct_fp8_tensor    fp8                [64,128]       dequantised exact        dequantised exact
ct_int4_asym     compressed-tensors [64,128]       q4_1        within 3e-4  dequantised exact
ct_int4_sym      compressed-tensors [64,128]       q4_0        exact        dequantised exact
ct_int8_channel  int8               [64,128]       q8_0        exact        dequantised exact
ct_mxfp4         mxfp4              [64,128]       mxfp4       exact        dequantised exact
ct_nvfp4         nvfp4              [64,128]       dequantised within 1e-7  dequantised within 1e-7
fp8_block        fp8                [200,300]      dequantised within 1e-7  dequantised within 1e-7
gptq_8bit        gptq               [64,128]       q8_0        exact        dequantised exact
gptq_actorder    gptq               [64,128]       dequantised exact        dequantised exact
gptq_asym        gptq               [64,128]       q4_1        within 3e-4  dequantised exact
gptq_gidx        gptq               [64,128]       q4_0        exact        dequantised exact
gptq_sym         gptq               [64,128]       q4_0        exact        dequantised exact
mlx_2bit         mlx                [64,128]       dequantised exact        dequantised exact
mlx_4bit         mlx                [64,128]       q4_1        exact        dequantised exact
mlx_4bit_bf16    mlx                [64,128]       q4_1        exact        dequantised exact
mlx_8bit         mlx                [64,128]       dequantised exact        dequantised exact
mxfp4_gptoss     mxfp4              [2,48,128]     mxfp4       exact        dequantised exact
nvfp4_modelopt   nvfp4              [64,128]       dequantised within 1e-7  dequantised within 1e-7
