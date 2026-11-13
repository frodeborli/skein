--TEST--
save() of a graph as a model directory and load() of it: model.safetensors holds the weights under the names they had in the checkpoint they were loaded from (regression: views handed back by the binding lost their file, the names became skein.tensor.N), config.json the Hugging Face fields given and the "skein" section (inputs, outputs, nodes: named operations, topk, attention, a scan, a tap's label; settings; metadata); the loaded graph computes the same outputs bit for bit; graph => false gives the weights; errors
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\DType;
use Skein\{Input, Graph};
use function Skein\{matmul, rms_norm, add, mul, silu, reshape, cast, scan_loop, tap, topk, attention, take};

$d = sys_get_temp_dir() . '/skein-fmt-model-' . getmypid();
@mkdir($d);
$rnd = fn(array $shape, int $seed) => T(DType::Float32, $shape, array_map(fn($i) => sin($i * 0.37 + $seed), range(0, array_product($shape) - 1)));
Skein\save(['w1' => $rnd([8, 16], 1), 'w2' => $rnd([16, 8], 2), 'norm' => $rnd([8], 3), 'emb' => $rnd([10, 8], 4)], "$d/ck.safetensors");
$w = Skein\load("$d/ck.safetensors")->outputs;   // views of the mapped file (the scan's initial carry and rows below are new tensors: skein.tensor.N)

$x = new Input('x', DType::Float32, [null, 8]);
$ids = new Input('ids', DType::Int64, [null]);
$h = rms_norm(add($x, take($w['emb'], $ids, 0)), $w['norm'], 1e-5);
$y = tap(add(matmul(silu(matmul($h, $w['w1'])), $w['w2']), 0.5), 'mlp_out');
[$vals, $idx] = topk($y, 3);
$q = reshape($y, [1, -1, 2, 4]);
$c = new Input('c', DType::Float32, [8]);
$r = new Input('r', DType::Float32, [8]);
[$cf, $ys] = scan_loop([add(mul($c, 0.5), $r), mul($r, $w['norm'])], [$c], [$r], [$rnd([8], 5)], [$rnd([3, 8], 6)], 3);
$g = (new Graph(['y' => $y, 'vals' => $vals, 'idx' => $idx, 'att' => attention($q, $q, $q, null, null, true), 'cf' => $cf, 'ys' => $ys, 'yh' => cast($y, DType::Float16)]))->withMetadata(['note' => 'test']);
$g->config(['max_batch' => 4, 'matmul_precision' => 'highest']);
Skein\save($g, "$d/model", ['config' => ['architectures' => ['TestForCausalLM'], 'hidden_size' => 8]]);

echo json_encode(array_map('basename', glob("$d/model/*"))), "\n";
echo json_encode(array_keys(Skein\tensors_info("$d/model/model.safetensors")['tensors'])), "\n";
$cfg = json_decode(file_get_contents("$d/model/config.json"), true);
echo json_encode($cfg['architectures']), ' ', $cfg['hidden_size'], ' skein version ', $cfg['skein']['version'], ', weights ', $cfg['skein']['weights'], "\n";

$g2 = Skein\load("$d/model");
$in = ['x' => $rnd([5, 8], 7), 'ids' => T(DType::Int64, [5], [1, 2, 3, 0, 9])];
$o1 = $g->compute($in);
$o2 = $g2->compute($in);
foreach (array_keys($g->outputs) as $i => $k) echo $k, ': ', json_encode($o1[$i]->jsonSerialize()) === json_encode($o2[$i]->jsonSerialize()) ? 'the same' : 'differs', "\n";
echo json_encode(array_keys($g2->inputs)), ' ', json_encode(array_keys($g2->outputs)), "\n";
echo json_encode($g2->config()['max_batch']), ' ', $g2->config()['matmul_precision'], ' ', json_encode($g2->stats()['metadata']), ' ', json_encode($g2->labels()), "\n";
echo json_encode(array_keys(Skein\load("$d/model", ['graph' => false])->outputs)), "\n";

/* saved again from the loaded graph: the same files */
Skein\save($g2, "$d/model2");
echo 'saved again: ', md5_file("$d/model/model.safetensors") === md5_file("$d/model2/model.safetensors") ? 'the same weights' : 'other weights', "\n";

foreach ([fn() => Skein\save(new Graph(['y' => $x]), "$d/m3", ['config' => 'nope']), fn() => Skein\load("$d/none")] as $f) {
    try { $f(); echo "no error\n"; } catch (Throwable $e) { echo get_class($e), ': ', str_replace($d, '<d>', $e->getMessage()), "\n"; }
}
$rm = function ($p) use (&$rm) { if (is_dir($p)) { foreach (glob("$p/*") as $f) $rm($f); rmdir($p); } else unlink($p); };
$rm($d);
?>
--EXPECT--
["config.json","model.safetensors"]
["norm","emb","w1","w2","skein.tensor.4","skein.tensor.5"]
["TestForCausalLM"] 8 skein version 1, weights model.safetensors
y: the same
vals: the same
idx: the same
att: the same
cf: the same
ys: the same
yh: the same
["x","ids"] ["y","vals","idx","att","cf","ys","yh"]
4 highest {"note":"test"} ["mlp_out"]
["norm","emb","w1","w2","skein.tensor.4","skein.tensor.5"]
saved again: the same weights
ValueError: save(): the option config must be a JSON object (the Hugging Face config.json fields)
RuntimeException: load(): no such file or directory: '<d>/none'
