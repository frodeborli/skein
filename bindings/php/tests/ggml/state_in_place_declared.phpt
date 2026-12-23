--TEST--
placement + ggml (compiler round 15): a state that is no copy of its input (a recurrent state made from the old one, a convolution's window) and is written into that input's memory is declared to the stage's backend like an optimizer's weights (the stage option in_place, compiler round 14, which had a test for the copy kind only): the plan is laid out before its first run as the run binds it (the guess is the measure), every step gives the reference's values whichever destinations the runs then name, and a declaration the run does not keep, or keeps crosswise, gives the same values in no more memory
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--INI--
memory_limit=2G
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, CpuDevice, DType};
use Skein\{Graph, Input, Project};
use Skein\{Concat, Contiguous, Slice, Sum};
const R = 256; const C = 1024;
function f32(array $shape, int $seed): Buffers\Tensor { mt_srand($seed); $s = ''; for ($i = 0; $i < array_product($shape); $i++) $s .= pack('g', mt_rand() / mt_getrandmax() - 0.5); return Buffer::fromString($s)->view(DType::Float32, $shape); }
// a: a recurrent state (its new value reads the old one); b: a window (the last R rows of [old; x]); y reads both old states
$graph = function () {
    $a = new Input('a', DType::Float32, [R, C]); $b = new Input('b', DType::Float32, [R, C]); $x = new Input('x', DType::Float32, [1, C]);
    return new Graph(['a2' => $a * 0.5 + $x, 'b2' => new Slice(new Concat([$b, $x], 0), [[1, R + 1]]), 'y' => new Sum($a, 0) + new Sum($b * $b, 0)]);
};
$ref = new Project(backend: 'reference');
$bytes = fn($t) => (new Contiguous($t->to(CpuDevice::get())))->compute()->buffer->toString();
$close = function (string $p, string $q): bool { $u = unpack('g*', $p); $v = unpack('g*', $q); foreach ($u as $j => $w) if (abs($w - $v[$j]) > 1e-4) return false; return count($u) === count($v); };
foreach (Skein\backends()['ggml'] as $name) {
    $d = new Skein\ggml\Device($name);
    $host = Skein\devices()[array_search($name, array_column(Skein\devices(), 'name'))]['host_accessible'];
    // the steps of one project: [the state read as a, the one read as b, where a2 goes (0, 1: the state; 2: another tensor), where b2 goes]
    $steps = function (Project $p, Graph $g, array $seq, ?callable $after = null) use ($d, $ref, $bytes, $close) {
        $st = [f32([R, C], 1)->to($d), f32([R, C], 2)->to($d)];
        $hs = [f32([R, C], 1), f32([R, C], 2)];
        $other = f32([R, C], 3)->to($d);
        $bad = 0;
        foreach ($seq as $step => [$ia, $ib, $da, $db]) {
            $in = ['x' => f32([1, C], 10 + $step)];
            $want = array_map($bytes, $ref->compute($g, $in + ['a' => $hs[$ia], 'b' => $hs[$ib]]));
            $dst = fn($k) => $k === 2 ? $other : $st[$k];
            $y = Buffer::fromString(str_repeat("\0", 4 * C))->view(DType::Float32, [C]);
            $p->computeInto($g, ['a2' => $dst($da), 'b2' => $dst($db), 'y' => $y], $in + ['a' => $st[$ia], 'b' => $st[$ib]]);
            if (!$close($bytes($dst($da)), $want[0]) || !$close($bytes($dst($db)), $want[1]) || !$close($bytes($y), $want[2])) $bad++;
            $new = [0 => null, 1 => null];
            if ($da !== 2) $hs[$da] = Buffer::fromString($want[0])->view(DType::Float32, [R, C]); else $new[0] = $want[0];
            $hs[$db] = Buffer::fromString($want[1])->view(DType::Float32, [R, C]);
            if ($da === 2) { [$st[0], $other] = [$other, $st[0]]; $hs[0] = Buffer::fromString($want[0])->view(DType::Float32, [R, C]); }   // (the other tensor is now the state)
            if ($after && !$step) $after();
        }
        return $bad ? "$bad steps wrong" : 'every step as the reference';
    };
    $seq = [[0, 1, 0, 1], [0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 2, 1], [0, 1, 1, 0], [0, 1, 0, 1]];
    // placed: the first run's destinations are the declaration
    $g = $graph();
    $p = new Project(backend: 'auto', options: ['devices' => ["ggml:$name"]]);
    $guess = null;
    $r = $steps($p, $g, $seq, function () use ($p, $g, &$guess) { $guess = $p->placement($g)['stages'][0]; });
    // (a device in host memory: its states are the caller's buffers, not declared; nothing is asked of its guess here)
    printf("%s, placed: %s; the guess before the first run is the measure: %s\n", $name, $r, $host ? 'not asked' : var_export($guess['temporary_guess'] === $guess['temporary'], true));
    if (getenv('SKEIN_TEST_VERBOSE')) printf("  (%s: guess %d, measured %d; a state is %d)\n", $guess['temporary_source'], $guess['temporary_guess'], $guess['temporary'], 4 * R * C);
    // the plugin told directly: kept by the run, not kept (fresh results), kept crosswise (a2 declared into b's memory, written into a's)
    $ord = array_keys($graph()->inputs);
    $ia = array_search('a', $ord); $ib = array_search('b', $ord);
    $gb = [];
    foreach (['declared' => "0:$ia,1:$ib", 'declared crosswise' => "0:$ib,1:$ia", 'plain' => null] as $case => $decl) {
        $g = $graph();
        $p = new Project(backend: 'ggml', options: ['device' => $name] + ($decl ? ['in_place' => $decl] : []));
        $r = $steps($p, $g, [[0, 1, 0, 1], [0, 1, 0, 1]]);
        $gb[$case] = $p->plan($g)['plans'][0]['info']['graph_bytes'];
        if ($r !== 'every step as the reference') echo "$name, $case: $r\n";
        // and run to fresh results
        $g = $graph();
        $p = new Project(backend: 'ggml', options: ['device' => $name] + ($decl ? ['in_place' => $decl] : []));
        $in = ['x' => f32([1, C], 10), 'a' => f32([R, C], 1), 'b' => f32([R, C], 2)];
        $want = array_map($bytes, $ref->compute($g, $in));
        $out = array_map($bytes, $p->compute($g, ['x' => $in['x'], 'a' => $in['a']->to($d), 'b' => $in['b']->to($d)]));
        foreach ([0, 1, 2] as $k) if (!$close($out[$k], $want[$k])) echo "$name, $case, fresh results: result $k differs\n";
        $gb["$case fresh"] = $p->plan($g)['plans'][0]['info']['graph_bytes'];
    }
    // (no more, not the same: a plan told is reserved without the states as values, one that learns of them at its first run was reserved
    // with them and keeps what it took: 5.2 MB against 4.2 on ggml-vulkan; and a declaration not kept is measured again as its run binds)
    $le = fn($x, $y) => $gb[$x] <= $gb[$y];
    printf("%s, the plugin told: the reference's values kept, not kept and crosswise; the plan's memory no more than without the declaration: %s\n", $name,
        var_export($le('declared', 'plain') && $le('declared crosswise', 'plain') && $le('declared fresh', 'plain fresh') && $le('declared crosswise fresh', 'plain fresh'), true));
    if (getenv('SKEIN_TEST_VERBOSE')) echo '  ', json_encode($gb), "\n";
}
?>
--EXPECTREGEX--
(ggml-[a-z]+:\d+, placed: every step as the reference; the guess before the first run is the measure: (true|not asked)
ggml-[a-z]+:\d+, the plugin told: the reference's values kept, not kept and crosswise; the plan's memory no more than without the declaration: true\n?)+
