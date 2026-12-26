<?php // SPDX-License-Identifier: MIT OR Apache-2.0
// (compiler round 4, item 0) CausalLM::padded(): a prompt's piece padded past its valid tokens gives the logits and the states of the exact piece.
// (After Qwen4ExpTest.php in the runner's order: it uses q4_tiny().)
use Buffers\{Buffer, DType, Tensor};
use Skein\Graph;
use function Skein\models\load;

/** the logits and the states after a run of $g ($tokens: one row a list, or a list of rows; $valid null: the exact graph, no valid input) */
function vm_run(Skein\Project $p, Graph $g, array $state, array $tokens, ?array $valid, array $pos, ?array $slots): array
{
    $ints = fn(array $v, array $shape) => Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, $shape);
    if ($slots !== null) check(count(array_unique(array_map('count', $tokens))) === 1, 'the rows of a pass have the same length');
    if ($slots === null) {
        $in = ['position' => $ints($pos, [1]), 'tokens' => $ints($tokens, [count($tokens)])];
    } else {
        $in = ['positions' => $ints($pos, [count($pos)]), 'slots' => $ints($slots, [count($slots)]), 'tokens' => $ints(array_merge(...$tokens), [count($tokens), count($tokens[0])])];
    }
    if ($valid !== null) $in['valid'] = $ints($valid, [count($valid)]);
    $names = array_map(fn($k) => "out.$k", array_keys($state));
    $r = $p->compute($g, $in + $state, 'logits', ...$names);
    return [flat($r[0]), array_combine(array_keys($state), array_slice($r, 1))];
}

/** padded() against decoder() for a model: one sequence, and two rows of different lengths in one pass of the slot form */
function vm_check($m, int $cap, array $ix): void
{
    $p = P();
    $P = [3, 9, 4];            // a prefix run exactly (states not zero)
    $X = [11, 2, 7, 13, 6];    // the piece: 5 valid tokens in T = 8
    $Y = [5, 8, 10];           // the next piece, run exactly: it writes over the padded positions' keys
    $cacheAxis = fn(array $shape) => in_array($cap, $shape, true);   // (a cache along the positions: its padded positions differ until written over)
    $same = function (array $a, array $b, string $what, bool $all) use ($cacheAxis, $m, $cap) {
        $spec = $m->stateSpec($cap);
        foreach ($a as $k => $t) {
            if (!$all && $cacheAxis($spec[$k][1])) continue;
            close(flat($b[$k]), flat($t), 1e-4, "$what: state $k");
        }
    };
    // one sequence (no slots)
    $exact = $m->decoder($cap);
    $pad = $m->padded($cap);
    check($pad !== null, get_class($m) . ' has a padded form');
    [, $s0] = vm_run($p, $exact, $m->newState($cap), $P, null, [0], null);
    [$la, $sa] = vm_run($p, $exact, $s0, $X, null, [3], null);
    [$lb, $sb] = vm_run($p, $pad, $s0, [...$X, 0, 0, 0], [5], [3], null);
    close($lb, $la, 1e-4, 'one sequence: the logits of the padded piece');
    $same($sa, $sb, 'one sequence, padded piece', false);
    [$lf, ] = vm_run($p, $pad, $s0, $X, [5], [3], null);
    close($lf, $la, 1e-4, 'one sequence: padded() with no padding');
    [$lc, $sc] = vm_run($p, $exact, $sa, $Y, null, [8], null);
    [$ld, $sd] = vm_run($p, $exact, $sb, $Y, null, [8], null);
    close($ld, $lc, 1e-4, 'one sequence: the next piece\'s logits');
    $same($sc, $sd, 'one sequence, the next piece', true);
    // two rows in one pass of the slot form, 5 and 2 valid tokens, against each row exact
    $spec = [];
    foreach ($m->stateSpec($cap) as $k => [$dt, $shape]) { $shape[0] = 2; $spec[$k] = [$dt, $shape]; }
    $exact = $m->decoder($cap, true, 0, 2);
    $pad = $m->padded($cap, true, 0, 2);
    [, $s0] = vm_run($p, $exact, $m->newState($cap, $spec), [$P, [7, 7, 1]], null, [0, 0], [0, 1]);
    [$l0, $s1] = vm_run($p, $exact, $s0, [$X], null, [3], [0]);
    [$l1, $s1] = vm_run($p, $exact, $s1, [[12, 4]], null, [3], [1]);
    [$lb, $sb] = vm_run($p, $pad, $s0, [[...$X, 0, 0, 0], [12, 4, 0, 0, 0, 0, 0, 0]], [5, 2], [3, 3], [0, 1]);
    $v = count($l0);
    close(array_slice($lb, 0, $v), $l0, 1e-4, 'two rows: row 0\'s logits');
    close(array_slice($lb, $v), $l1, 1e-4, 'two rows: row 1\'s logits');
    $same($s1, $sb, 'two rows, padded pass', false);
    $next = [[...$Y, 1, 2, 3], [9, 9, 9, 3, 1, 2]];   // (row 1's next piece writes over its 6 padded positions, row 0's over its 3)
    [$lc, $sc] = vm_run($p, $exact, $s1, $next, null, [8, 5], [0, 1]);
    [$ld, $sd] = vm_run($p, $exact, $sb, $next, null, [8, 5], [0, 1]);
    close($ld, $lc, 1e-4, 'two rows: the next pass\'s logits');
    $same($sc, $sd, 'two rows, the next pass', true);
}

t('padded pieces (compiler round 4, item 0): Llama, a padded piece and the exact piece give the same logits and states, one sequence and two rows (reference)', function () {
    vm_check(load(__DIR__ . '/data/llama-tiny', DType::Float32, project: P()), 40, []);
});

t('padded pieces (compiler round 4, item 0): Qwen3.5 (gated delta rule, its convolution, full attention), a padded piece and the exact piece give the same logits and states (reference)', function () {
    vm_check(load(__DIR__ . '/data/qwen3_5-tiny', DType::Float32, project: P()), 40, []);
});

t('padded pieces (compiler round 4, item 0): Qwen4Exp (n-gram states, the indexer), a padded piece and the exact piece give the same logits and states (reference)', function () {
    $f = sys_get_temp_dir() . '/q4pad' . getmypid() . '.gguf';
    q4_tiny($f);
    try {
        vm_check(load($f, DType::Float32, project: P()), 40, []);
    } finally {
        @unlink($f);
    }
});

use Skein\models\Generator;

t('padded pieces (compiler round 4, item 0): the size a piece pads to, given the sizes compiled', function () {
    $all = [512, 256, 128, 64, 32, 16, 8, 4, 2];
    check(Generator::padTo(5, $all, 1024, 4096) === 8, 'the smallest compiled size at or above it');
    check(Generator::padTo(8, $all, 1024, 4096) === 8, 'a piece of a compiled size: that size');
    check(Generator::padTo(2, $all, 1024, 4096) === 2, 'two tokens: 2');
    check(Generator::padTo(5, [], 1024, 4096) === 1024, 'nothing compiled but the chunk: the chunk');
    check(Generator::padTo(700, $all, 1024, 4096) === 1024, 'above the largest smaller size: the chunk');
    check(Generator::padTo(1024, $all, 1024, 4096) === 1024, 'a whole chunk: the chunk');
    check(Generator::padTo(3, [16, 4, 64], 1024, 4096) === 4, 'the compiled sizes in any order');
    check(Generator::padTo(5, [8, 16], 1024, 12) === 8, 'within the cache positions left');
    check(Generator::padTo(5, [8, 16], 1024, 6) === 5, 'no size within the positions left: the piece as it is');
    check(Generator::padTo(5, [2048, 8], 1024, 4096) === 8 && Generator::padTo(900, [2048], 1024, 4096) === 1024, 'a size above the chunk is not used (the chunk changed)');
});

t('padded pieces (compiler round 4, item 0): the order the sizes are compiled in, largest first', function () {
    check(Generator::pieceOrder(1024) === [1024, 512, 256, 128, 64, 32, 16, 8, 4, 2], json_encode(Generator::pieceOrder(1024)));
    check(Generator::pieceOrder(960) === [960, 480, 240, 120, 60, 30, 15, 7, 3], json_encode(Generator::pieceOrder(960)));
    check(Generator::pieceOrder(2) === [2] && Generator::pieceOrder(1) === [], 'a chunk of 2: one size; of 1: none (the decode step)');
});

t('padded pieces (compiler round 4, item 0): pruning from measured passes: a size no faster than the next larger one goes, with every size below it', function () {
    $l = [1024, 512, 256, 128, 64, 32];
    check(Generator::prunedSizes($l, []) === $l, 'nothing measured: all kept');
    check(Generator::prunedSizes($l, [1024 => 80.0, 512 => 41.0, 256 => 22.0, 128 => 22.5, 64 => 21.0]) === [1024, 512, 256], '128 is no faster than 256: 128 and below go (64 too, measured faster)');
    check(Generator::prunedSizes($l, [1024 => 80.0, 512 => 41.0, 256 => 22.0, 128 => 22.0]) === [1024, 512, 256], 'as fast: no faster');
    check(Generator::prunedSizes($l, [1024 => 80.0, 512 => 41.0, 128 => 50.0]) === $l, 'only neighbours measured both count (256 not measured)');
    check(Generator::prunedSizes($l, [1024 => 80.0, 512 => 80.0]) === [1024], 'the chunk always stays');
    check(Generator::prunedSizes($l, [1024 => 80.0, 512 => 41.0, 256 => 22.0, 128 => 12.0, 64 => 7.0, 32 => 5.0]) === $l, 'each faster than the next larger: all kept');
});

/* A server's stream of prompt lengths: once the sizes are compiled, 200 prompts of random lengths compile no plan (pieces and decode steps), and their
 * tokens are those of the single form. A size measured no faster than the one above it is pruned, the list is saved, and a later Generator
 * compiles exactly that list. In a cache dir of its own (the saved list) */
t('padded pieces (compiler round 4, item 0): 200 prompts of random lengths compile nothing once the sizes are compiled; the list kept is saved and compiled by a later Generator (ggml-cpu)', function () {
    if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) { echo "     (skipped: no ggml-cpu)\n"; return; }
    $old = getenv('SKEIN_STD_CACHE_DIR');
    $dir = sys_get_temp_dir() . '/skein-pieces-test-' . getmypid();
    putenv("SKEIN_STD_CACHE_DIR=$dir");
    $loop = function (callable $fn) {
        $f = new Fiber($fn);
        $s = $f->start();
        while (!$f->isTerminated()) { $r = [$s]; $w = $e = null; if (!stream_select($r, $w, $e, 60)) throw new RuntimeException('timeout'); $s = $f->resume(); }
    };
    $make = fn() => new Generator(load(__DIR__ . '/data/qwen3_5-tiny', project: new Skein\Project(['ggml-cpu:0'], backend: 'ggml'), slots: 2, settings: ['maxBatchTokens' => 64]),
        200, ['backend' => 'ggml', 'device' => 'ggml-cpu:0', 'prefillChunk' => 64]);
    try {
        Skein\setup_async(fn($s) => Fiber::suspend($s));
        $g = $make();
        $loop(fn() => $g->prewarm());
        check($g->stats()['pieces']['sizes'] === [64, 32, 16, 8, 4, 2], 'compiled: ' . json_encode($g->stats()['pieces']['sizes']));
        $prompt = fn($n, $seed) => array_map(fn($i) => 5 + ($i * 7 + $seed * 13) % 90, range(1, $n));
        mt_srand(11);
        $lens = [];
        for ($i = 0; $i < 200; $i++) $lens[] = mt_rand(2, 190);
        $first = null;
        $loop(function () use ($g, $prompt, $lens, &$first) {
            foreach ($lens as $i => $n) {
                iterator_to_array($g->generate($prompt($n, $i), 2), false);
                if ($i === 0) $first = [count($g->stats()['plans']), count($g->stats()['pieces']['plans'])];
            }
        });
        $after = [count($g->stats()['plans']), count($g->stats()['pieces']['plans'])];
        check($after === $first && $first[1] === 6, 'after the first prompt, 199 more made no plan: decode steps and pieces ' . json_encode($first) . ' then ' . json_encode($after));
        // the tokens: those of the single form (no slots, no padding) for a few of the lengths
        $one = new Generator(load(__DIR__ . '/data/qwen3_5-tiny', project: new Skein\Project(['ggml-cpu:0'], backend: 'ggml')), 200, ['backend' => 'ggml', 'device' => 'ggml-cpu:0', 'prefillChunk' => 64]);
        $got = $want = [];
        $loop(function () use ($g, $one, $prompt, &$got, &$want) {
            foreach ([2, 3, 9, 17, 64, 65, 100, 190] as $n) { $got[$n] = iterator_to_array($g->generate($prompt($n, 1), 3), false); $one->reset(); $want[$n] = iterator_to_array($one->generate($prompt($n, 1), 3), false); }
        });
        check($got === $want, 'the tokens of padded pieces are the single form\'s: ' . json_encode($got) . ' against ' . json_encode($want));
        // pruning and the saved list: the list as pruned, if a size was measured no faster; a later Generator compiles exactly it
        $kept = $g->stats()['pieces']['list'];
        $files = glob("$dir/pieces/*.json");
        check(($kept !== [64, 32, 16, 8, 4, 2]) === (count($files) === 1), 'a list pruned is saved, one unpruned is not: ' . json_encode($kept) . ', ' . count($files) . ' file(s)');
        if ($files) {
            check(json_decode(file_get_contents($files[0]), true)['sizes'] === $kept, 'the file holds the list kept');
            $h = $make();
            $loop(fn() => $h->prewarm());
            check($h->stats()['pieces']['sizes'] === $kept, 'a later Generator compiles the list kept: ' . json_encode($h->stats()['pieces']['sizes']) . ' against ' . json_encode($kept));
        }
    } finally {
        Skein\reset_async();
        $old === false ? putenv('SKEIN_STD_CACHE_DIR') : putenv("SKEIN_STD_CACHE_DIR=$old");
        foreach (glob("$dir/pieces/*") ?: [] as $f) @unlink($f);
        @rmdir("$dir/pieces");
        @rmdir($dir);
    }
});
