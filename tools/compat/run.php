<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* The compatibility survey's runner: for every architecture that export.py wrote to <out>/<arch>/, imports model.onnx (and model_dyn.onnx)
 * with Skein\onnx\load(), runs it on the reference backend and on ggml-cpu (where ggml declines a part: again with the reference backend as the
 * fallback device, "ggml+ref"), and compares with torch's outputs (io.npz; the dynamic graph also at a second length, io_alt.npz: "reference@13"); tries the model_type
 * route (Skein\models\load() on the saved checkpoint, hf/) and the tokenizer of the architecture's family (tokenizers/<name>/tokenizer.json
 * against Hugging Face tokenizers' ids). Prints one line per architecture and route, and writes <out>/results.json.
 *
 * usage: php run.php <out dir> [arch ...]        (tools/compat/run.sh sets up the extensions, the plugin, NUMA and the memory cap)
 * Status per check: pass (agrees within the tolerance), fail (runs, disagrees), blocked (does not run: the first error is the blocker), skip.
 * Exit status 0 when no check went backwards from expect.json (the gate: every arch's expected status per check), 1 otherwise. */
require __DIR__ . '/../../bindings/php/skein-std/vendor/autoload.php';

use Skein\Project;

$out = $argv[1] ?? exit("usage: php run.php <out dir> [arch ...]\n");
$only = array_slice($argv, 2);
$TOL = ['reference' => 1e-4, 'ggml' => 2e-3];   // max |skein - torch| / max |torch|, per output; ggml-cpu sums in other orders and rounds exp/tanh
$results = [];

/** the first line of an error, shortened */
function why(Throwable $e): string
{
    $m = preg_replace('/\s+/', ' ', $e->getMessage());
    return (new ReflectionClass($e))->getShortName() . ': ' . (strlen($m) > 300 ? substr($m, 0, 300) . '...' : $m);
}

function flat(Buffers\Tensor $t): array
{
    if ($t->dtype !== Buffers\DType::Float32 && $t->dtype !== Buffers\DType::Int64 && $t->dtype !== Buffers\DType::Int32) $t = (new Skein\Cast($t, Buffers\DType::Float32))->compute();
    $j = $t->ndim === 0 ? [$t->value] : $t->toArray();
    $o = [];
    array_walk_recursive($j, function ($x) use (&$o) { $o[] = (float)$x; });
    return $o;
}

/** max |a - b| / max |a| (INF on a shape mismatch, NAN on a non-finite value in b) */
function relerr(Buffers\Tensor $ref, Buffers\Tensor $got): float
{
    if ($ref->shape->toArray() !== $got->shape->toArray()) return INF;
    $a = flat($ref);
    $b = flat($got);
    $m = 1e-6;
    $d = 0.0;
    foreach ($a as $i => $x) {
        if (!is_finite($b[$i])) return NAN;
        $m = max($m, abs($x));
        $d = max($d, abs($x - $b[$i]));
    }
    return $d / $m;
}

/** runs $g on the project with $in; ['status', 'err' (max over outputs), 'ms' (a second call), 'why', 'moves' (parts placed off the device)] */
function check(Skein\Graph $g, array $in, array $ref, Project $p, float $tol): array
{
    try {
        $t0 = hrtime(true);
        $r = array_values($p->compute($g, $in));
        $first = (hrtime(true) - $t0) / 1e6;   // (planning and compiling for the shapes, and one run)
        $t0 = hrtime(true);
        $p->compute($g, $in);
        $ms = (hrtime(true) - $t0) / 1e6;
    } catch (Throwable $e) {
        return ['status' => 'blocked', 'why' => why($e)];
    }
    $err = 0.0;
    foreach ($ref as $k => $t) {
        $e = isset($r[$k]) ? relerr($t, $r[$k]) : INF;
        $err = is_nan($e) || is_nan($err) ? NAN : max($err, $e);
    }
    $res = ['status' => $err <= $tol ? 'pass' : 'fail', 'err' => is_finite($err) ? round($err, 8) : (is_nan($err) ? 'NaN' : 'shape'), 'ms' => round($ms, 2), 'first_ms' => round($first, 1)];
    $ex = $p->explain($g);
    if (preg_match_all('/^.*(?:moved|declined|placed on|runs on reference|fallback).*$/mi', $ex, $mm)) $res['moves'] = array_slice(array_map('trim', $mm[0]), 0, 4);
    return $res;
}

foreach (glob("$out/*/meta.json") as $mf) {
    $meta = json_decode(file_get_contents($mf), true);
    $arch = $meta['arch'];
    if ($only && !in_array($arch, $only, true)) continue;
    $d = dirname($mf);
    $res = ['modality' => $meta['modality'] ?? '', 'route' => $meta['route'] ?? '', 'needs' => $meta['needs'] ?? '', 'torch_ms' => $meta['torch_ms'] ?? null];
    if (isset($meta['build_error'])) {
        $res['torch'] = ['status' => 'blocked', 'why' => 'torch build: ' . $meta['build_error']];
        $results[$arch] = $res;
        continue;
    }
    $iog = Skein\load("$d/io.npz");
    $io = array_combine(array_keys($iog->outputs), $iog->compute([]));
    $ins = $refs = [];
    foreach ($io as $k => $t) {
        if (preg_match('/^out\d+$/', $k)) $refs[] = $t;
        else $ins[$k] = $t;
    }
    foreach (['model', 'model_dyn'] as $tag) {
        if (!isset($meta[$tag])) continue;
        $m = $meta[$tag];
        $r = ['exporter' => $m['exporter'] ?? null, 'ort_err' => $m['ort_rel_err'] ?? null];
        if (isset($m['export_error'])) {
            $r['import'] = ['status' => 'blocked', 'why' => 'export: ' . $m['export_error']];
            $res[$tag] = $r;
            continue;
        }
        try {
            $g = Skein\onnx\load("$d/$tag.onnx");
            $r['import'] = ['status' => 'pass'];
        } catch (Throwable $e) {
            $r['import'] = ['status' => 'blocked', 'why' => why($e)];
            $res[$tag] = $r;
            continue;
        }
        $in = array_intersect_key($ins, $g->inputs);
        $r['reference'] = check($g, $in, $refs, new Project(backend: 'reference'), $TOL['reference']);
        if ($tag === 'model_dyn' && is_file("$d/io_alt.npz")) {   // another length than the one traced: the graph must not have kept the traced one
            $ag = Skein\load("$d/io_alt.npz");
            $alt = array_combine(array_keys($ag->outputs), $ag->compute([]));
            $ain = $arefs = [];
            foreach ($alt as $k => $t) { if (preg_match('/^out\d+$/', $k)) $arefs[] = $t; else $ain[$k] = $t; }
            $r['reference@13'] = check($g, array_intersect_key($ain, $g->inputs), $arefs, new Project(backend: 'reference'), $TOL['reference']);
        }
        $r['ggml'] = check($g, $in, $refs, new Project('ggml:ggml-cpu:0'), $TOL['ggml']);
        if ($r['ggml']['status'] === 'blocked')   // what ggml declines placed on the reference backend (the planner's fallback)
            $r['ggml+ref'] = check($g, $in, $refs, new Project('ggml:ggml-cpu:0, reference:cpu'), $TOL['ggml']);
        $res[$tag] = $r;
    }
    if (is_dir("$d/hf")) {   // the model_type route
        try {
            $model = Skein\models\load("$d/hf");
            $tok = $ins['input_ids'];
            $n = $tok->shape[1];
            $fw = $model->forward($n);
            $tk = ['tokens' => (new Skein\Reshape($tok, [$n]))->compute()];
            $lg = $fw->compute($tk);
            $t0 = hrtime(true);
            $fw->compute($tk);
            $ms = (hrtime(true) - $t0) / 1e6;
            $got = $lg[0];
            $want = $refs[0];
            if ($got->shape->toArray() !== $want->shape->toArray()) $got = (new Skein\Reshape($got, $want->shape->toArray()))->compute();
            $e = relerr($want, $got);
            $res['model_type'] = ['status' => $e <= $TOL['ggml'] ? 'pass' : 'fail', 'err' => is_finite($e) ? round($e, 8) : 'NaN', 'ms' => round($ms, 2)];
        } catch (Throwable $e) {
            $res['model_type'] = ['status' => 'blocked', 'why' => why($e)];
        }
    }
    $results[$arch] = $res;
}

/* tokenizers: Skein\tokenizers\load() against Hugging Face tokenizers' ids */
$tokres = [];
foreach (glob("$out/tokenizers/*.json") as $tf) {
    $name = basename($tf, '.json');
    if ($only && !in_array($name, $only, true)) continue;
    $t = json_decode(file_get_contents($tf), true);
    if (isset($t['error'])) { $tokres[$name] = ['kind' => $t['kind'], 'status' => 'skip', 'why' => 'download: ' . $t['error']]; continue; }
    try {
        $tok = Skein\tokenizers\load("$out/tokenizers/$name/tokenizer.json");
    } catch (Throwable $e) {
        $tokres[$name] = ['kind' => $t['kind'], 'model' => $t['model'], 'status' => 'blocked', 'why' => why($e)];
        continue;
    }
    $bad = [];
    foreach ($t['cases'] as $c) {
        try {
            $ids = $tok->encode($c['text']);
            if ($ids !== $c['ids']) $bad[] = json_encode($c['text'], JSON_UNESCAPED_UNICODE);
        } catch (Throwable $e) {
            $bad[] = json_encode($c['text'], JSON_UNESCAPED_UNICODE) . ': ' . why($e);
        }
    }
    $tokres[$name] = ['kind' => $t['kind'], 'model' => $t['model'], 'status' => $bad ? 'fail' : 'pass', 'agree' => (count($t['cases']) - count($bad)) . '/' . count($t['cases'])]
        + ($bad ? ['why' => 'differs on ' . implode(', ', array_slice($bad, 0, 3))] : []);
}

/* the report */
$st = fn($c) => $c === null ? '-' : $c['status'] . (isset($c['err']) && $c['status'] !== 'blocked' ? sprintf('(%.1e)', (float)$c['err']) : '');
printf("%-18s %-9s %-16s %-20s %-14s %-26s %-20s %s\n", 'arch', 'export', 'onnx reference', 'onnx ggml-cpu', 'dyn export', 'dyn reference', 'dyn ggml-cpu', 'model_type');
foreach ($results as $arch => $r) {
    $m = $r['model'] ?? null;
    $y = $r['model_dyn'] ?? null;
    $gg = fn($c) => isset($c['ggml+ref']) ? 'ref:' . $st($c['ggml+ref']) : $st($c['ggml'] ?? $c['import'] ?? null);   // ref: ggml declined parts, placed on the reference
    printf("%-18s %-9s %-16s %-20s %-14s %-26s %-20s %s\n", $arch, $m['exporter'] ?? 'FAIL', $st($m['reference'] ?? $m['import'] ?? null), $m ? $gg($m) : '-',
        $y ? ($y['exporter'] ?? 'FAIL') : '-', $st($y['reference'] ?? $y['import'] ?? null) . (isset($y['reference@13']) ? ($y['reference@13']['status'] === 'pass' ? '+13' : ' 13:' . $y['reference@13']['status']) : ''), $y ? $gg($y) : '-', $st($r['model_type'] ?? null));
}
echo "\nfirst blockers:\n";
foreach ($results as $arch => $r) {
    foreach (['torch', 'model', 'model_dyn', 'model_type'] as $k) {
        $c = $r[$k] ?? null;
        if ($c === null) continue;
        $names = ['import', 'reference', 'reference@13', 'ggml', 'ggml+ref'];
        foreach ($k === 'torch' || $k === 'model_type' ? [$c] : [$c['import'] ?? null, $c['reference'] ?? null, $c['reference@13'] ?? null, $c['ggml'] ?? null, $c['ggml+ref'] ?? null] as $i => $x) {
            if ($x && $x['status'] !== 'pass') {
                printf("  %-18s %-10s %s\n", $arch, $k . ($k === 'model' || $k === 'model_dyn' ? '/' . $names[$i] : ''), $x['why'] ?? ('error ' . ($x['err'] ?? '?')));
                if ($k === 'torch' || $k === 'model_type' || $i < 3 && $i !== 2 || $i === 4) break;   // (the other length; ggml's refusal, then what the fallback to the reference did)
            }
        }
    }
}
echo "\ntokenizers:\n";
foreach ($tokres as $n => $t) printf("  %-12s %-50s %-8s %s\n", $n, $t['kind'], $t['status'] . (isset($t['agree']) ? ' ' . $t['agree'] : ''), $t['why'] ?? '');
file_put_contents("$out/results.json", json_encode(['archs' => $results, 'tokenizers' => $tokres], JSON_PRETTY_PRINT | JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES));

/* the gate: expect.json holds the status each check had when the survey was last accepted; a check that was pass and is not now fails the run */
$exp = is_file(__DIR__ . '/expect.json') ? json_decode(file_get_contents(__DIR__ . '/expect.json'), true) : [];
$worse = [];
$now = [];
foreach ($results as $arch => $r) {
    foreach (['model', 'model_dyn'] as $tag) foreach (['import', 'reference', 'reference@13', 'ggml', 'ggml+ref'] as $k) if (isset($r[$tag][$k])) $now["$arch.$tag.$k"] = $r[$tag][$k]['status'];
    if (isset($r['model_type'])) $now["$arch.model_type"] = $r['model_type']['status'];
}
foreach ($tokres as $n => $t) $now["tokenizer.$n"] = $t['status'];
foreach ($exp as $k => $s) if ($s === 'pass' && isset($now[$k]) && $now[$k] !== 'pass') $worse[] = "$k: was pass, now {$now[$k]}";
/* (round 100) a passing check that is not there at all (its arch not exported, the exporter crashed) is a regression too, unless only some
 * archs were asked for */
if (!$only) foreach ($exp as $k => $s) if ($s === 'pass' && !isset($now[$k])) $worse[] = "$k: was pass, now missing";
file_put_contents("$out/status.json", json_encode($now, JSON_PRETTY_PRINT));
if ($worse) { echo "\nREGRESSIONS against tools/compat/expect.json:\n  ", implode("\n  ", $worse), "\n"; exit(1); }
echo "\nno regressions against tools/compat/expect.json (", count(array_filter($now, fn($s) => $s === 'pass')), '/', count($now), " checks pass; status.json has them all)\n";
