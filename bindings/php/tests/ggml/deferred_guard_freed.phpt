--TEST--
ggml: a project freed with the error of a deferred run nobody was told of (an index out of range) reports it as a warning naming the plan and the run, and raises it nowhere
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!in_array('ggml-cuda:0', Skein\backends()['ggml'], true)) die('skip no ggml-cuda:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Mul, Project, Take};

if (getenv('SKEIN_TEST_FREED_CHILD')) {   // a process of its own: its stderr is a terminal, the warning comes with its output
    $dev = new Skein\ggml\Device('ggml-cuda:0');
    $table = Buffer::fromString(pack('g*', ...range(1, 24)))->view(DType::Float32, [12, 2])->to($dev);
    $ids = new Input('ids', DType::Int64, [3]);
    $g = new Graph(['rows' => new Take(new Input('table', DType::Float32, [12, 2]), new Mul($ids, $ids))]);
    $idv = fn(array $v) => Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [3])->to($dev);
    $good = $idv([1, 2, 3]); $bad = $idv([4, 1, 1]);
    $rd = Buffer::fromString(str_repeat("\0", 24))->view(DType::Float32, [3, 2])->to($dev);
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
    $p->computeInto($g, ['rows' => $rd], ['table' => $table, 'ids' => $good]);
    Skein\defer_runs(true);
    $p->computeInto($g, ['rows' => $rd], ['table' => $table, 'ids' => $bad]);
    Skein\defer_runs(false);
    unset($p, $g);   // (the plan goes with its graph and project)
    gc_collect_cycles();
    echo "the project is gone\n";
    exit;
}
$args = is_readable('/proc/self/cmdline') ? explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"))
    : preg_split('/\s+/', trim((string)shell_exec('ps -o args= -p ' . getmypid())));
$php = [];
for ($i = 1; $i < count($args) && !str_ends_with($args[$i], '.php'); $i++) if ($args[$i] !== '-f') $php[] = escapeshellarg($args[$i]);
$cmd = 'env SKEIN_PROFILE=none SKEIN_TEST_FREED_CHILD=1 ' . escapeshellarg(PHP_BINARY) . ' ' . implode(' ', $php) . ' ' . escapeshellarg(__FILE__);
$out = str_replace("\r", '', (string)shell_exec('script -qec ' . escapeshellarg($cmd) . ' /dev/null'));
echo "the child ran on: ", str_contains($out, 'the project is gone') ? 'yes' : "NO: $out", "\n";
echo "a warning names the run and the index: ", preg_match('/freed with an error of a deferred run nobody was told of: .*out of range for an axis of 12.*run \d+ of this plan/', $out) ? 'yes' : "NO: $out", "\n";
?>
--EXPECT--
the child ran on: yes
a warning names the run and the index: yes
