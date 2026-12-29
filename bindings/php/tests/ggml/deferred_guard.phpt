--TEST--
ggml: a plan with a guarded index (indices computed in the graph) defers like any other: the run returns before the work is done, and an index out of range is reported by a later run of the plan, naming the run it came from (not at the call that queued it, never lost)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!in_array('ggml-cuda:0', Skein\backends()['ggml'], true)) die('skip no ggml-cuda:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, CpuDevice, DType};
use Skein\{Graph, Input, MatMul, Mul, Project, Take};

$dev = new Skein\ggml\Device('ggml-cuda:0');
$n = 2048;
$w = Buffer::fromString(str_repeat(pack('g*', 0.0003, 0.0004, 0.0005, 0.0006), $n * $n / 4))->view(DType::Float32, [$n, $n])->to($dev);
$table = Buffer::fromString(pack('g*', ...range(1, 24)))->view(DType::Float32, [12, 2])->to($dev);
$ids = new Input('ids', DType::Int64, [3]);
$x = new Input('x', DType::Float32, [$n, $n]);
$wi = new Input('w', DType::Float32, [$n, $n]);
$ti = new Input('table', DType::Float32, [12, 2]);
$y = $x;
for ($i = 0; $i < 6; $i++) $y = new MatMul($y, $wi);
$g = new Graph(['y' => $y, 'rows' => new Take($ti, new Mul($ids, $ids))]);   // (the rows of ids squared: in range for 0..3)
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
$ids = fn(array $v) => Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [3])->to($dev);
$start = Buffer::fromString(str_repeat(pack('g*', 1.0, 2.0, 3.0, 4.0), $n * $n / 4))->view(DType::Float32, [$n, $n])->to($dev);
$yd = [$start->to($dev), $start->to($dev)];
$rd = Buffer::fromString(str_repeat("\0", 24))->view(DType::Float32, [3, 2])->to($dev);
$good = $ids([1, 2, 3]); $bad = $ids([4, 1, 1]);   // (made before: an upload in the loop would wait for the queue)
$run = function (int $s, array $v) use ($p, $g, $w, $table, $good, $bad, &$yd, $rd) {
    $p->computeInto($g, ['y' => $yd[($s + 1) % 2], 'rows' => $rd], ['x' => $yd[$s % 2], 'w' => $w, 'table' => $table, 'ids' => $v === [1, 2, 3] ? $good : $bad]);
};
$run(0, [1, 2, 3]); $run(1, [1, 2, 3]); Skein\ready($yd[0]); Skein\ready($yd[1]);   // (made, warm)
// the plan defers: the calls return before the work is done (the best of three, a card another process shares is slower in one)
$ratio = 1.0;
for ($rep = 0; $rep < 3; $rep++) {
    $t0 = hrtime(true);
    $was = Skein\defer_runs(true);
    for ($s = 0; $s < 8; $s++) $run($s, [1, 2, 3]);
    Skein\defer_runs($was);
    $queued = hrtime(true) - $t0;
    Skein\ready($yd[0]); Skein\ready($yd[1]); Skein\ready($rd);
    $ratio = min($ratio, $queued / (hrtime(true) - $t0));
}
echo "a guarded plan returns before the work is done: ", $ratio < 0.5 ? 'yes' : sprintf('NO (%.2f)', $ratio), "\n";
// an index out of range in a deferred run: the call returns; a later run of the plan raises, naming the run
$was = Skein\defer_runs(true);
$seen = null; $at = null;
$run(0, [1, 2, 3]);
try { $run(1, [4, 1, 1]); $badCall = 'returned'; } catch (Throwable $e) { $badCall = 'raised: ' . $e->getMessage(); }   // (4 * 4 = 16: out of range for 12)
echo "the call with the index out of range: $badCall\n";
for ($k = 2; $k < 8 && $seen === null; $k++) {
    try { $run($k, [1, 2, 3]); } catch (Throwable $e) { $seen = $e->getMessage(); $at = $k; }
}
Skein\defer_runs($was);
echo "a later run raised: ", $seen === null ? 'NO, lost' : ($at <= 6 ? 'yes' : "NO, only at run $at"), "\n";
echo "it names the index and the run: ", $seen !== null && preg_match('/out of range for an axis of 12/', $seen) && preg_match('/run \d+ of this plan/', $seen) ? 'yes' : "NO: $seen", "\n";
// the delayed read: an index out of range in a deferred run, the result read with no run after it: the read raises
$was = Skein\defer_runs(true);
$run(0, [1, 2, 3]); $run(1, [4, 1, 1]);
Skein\defer_runs($was);
try { $got = $rd->to(CpuDevice::get())->toArray(); $msg = 'no error: the error of the deferred run was lost'; } catch (Throwable $e) { $msg = $e->getMessage(); }
echo "the read of a deferred result raises the run's error: ", preg_match('/out of range for an axis of 12.*run \d+ of this plan/', $msg) ? 'yes' : "NO: $msg", "\n";
// an error is its project's: a call on another project does not raise it, the owner's next call does
$was = Skein\defer_runs(true);
$run(0, [1, 2, 3]); $run(1, [4, 1, 1]);
Skein\defer_runs($was);
$q = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
$qy = Buffer::fromString(str_repeat("\0", 4 * $n * $n))->view(DType::Float32, [$n, $n])->to($dev);
$qr = Buffer::fromString(str_repeat("\0", 24))->view(DType::Float32, [3, 2])->to($dev);
try { $q->computeInto($g, ['y' => $qy, 'rows' => $qr], ['x' => $start, 'w' => $w, 'table' => $table, 'ids' => $good]); Skein\ready($qy); $other = 'no error'; } catch (Throwable $e) { $other = $e->getMessage(); }
echo "a call on another project does not raise it: ", $other === 'no error' ? 'yes' : "NO: $other", "\n";
$seen = null;
for ($k = 2; $k < 8 && $seen === null; $k++) { try { $run($k, [1, 2, 3]); } catch (Throwable $e) { $seen = $e->getMessage(); } }
echo "the owner's next call raises it: ", $seen !== null && preg_match('/out of range for an axis of 12.*run \d+ of this plan/', $seen) ? 'yes' : 'NO: ' . ($seen ?? 'lost'), "\n";
echo "the plan runs on after it: ", json_encode($p->compute($g, ['x' => $yd[0], 'w' => $w, 'table' => $table, 'ids' => $ids([0, 1, 2])])[1]->to(CpuDevice::get())->toArray()), "\n";
?>
--EXPECT--
a guarded plan returns before the work is done: yes
the call with the index out of range: returned
a later run raised: yes
it names the index and the run: yes
the read of a deferred result raises the run's error: yes
a call on another project does not raise it: yes
the owner's next call raises it: yes
the plan runs on after it: [[1,2],[3,4],[9,10]]
