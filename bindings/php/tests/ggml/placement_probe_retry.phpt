--TEST--
placement (compiler 4): the bandwidth probe (an addition of 16M floats) is thin evidence where it reads far below the matrix-vector probe on the same device (both read its memory): it is measured again, the better kept; where it stays that low it is not remembered, so that the next process measures it again. On black's shared card the addition read 42 to 75 GB/s against the product's 1449 (1011 quiet), and that figure stayed for every later process: a step estimated 0.24 s against 0.047 s, two AdamW stages on the CPU. The slow readings come from the ggml plugin's test hook add_delay_us (one slow probe: x1)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use Skein\{Graph, Input, MatMul, Project};
if (($argv[1] ?? '') === 'child') {
    $x = new Input('x', DType::Float32, [256, 256]);
    $g = new Graph(['y' => new MatMul($x, $x)]);
    $opts = ['devices' => ['ggml:ggml-cuda:0']];
    if ($argv[2] !== 'none') $opts['stage_options'] = ['ggml' => ['add_delay_us' => 'ggml-cuda:0=' . $argv[2]]];
    (new Project(backend: 'auto', options: $opts))->placement($g);
    $l = json_decode((string)@file_get_contents(getenv('SKEIN_CACHE_DIR') . '/placement-learned.json'), true) ?? [];
    $bw = null; foreach ($l as $k => $v) if (str_starts_with($k, 'speed|') && str_ends_with($k, '|bw') && str_contains($k, 'cuda')) $bw = $v;
    echo json_encode(['bw' => $bw]), "\n";
    exit;
}
$args = explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"));
$php = [];
for ($i = 1; $i < count($args) && !str_ends_with($args[$i], '.php'); $i++) if ($args[$i] !== '-f') $php[] = escapeshellarg($args[$i]);
$run = function (string $hook) use ($php) {
    $tmp = sys_get_temp_dir() . '/skein-probe-retry-' . getmypid() . '-' . md5($hook);
    exec('rm -rf ' . escapeshellarg($tmp)); @mkdir($tmp, 0777, true);
    $out = [];
    exec('env -u SKEIN_PROFILE SKEIN_PLACE_DEBUG=1 SKEIN_CACHE_DIR=' . escapeshellarg($tmp) . ' ' . escapeshellarg(PHP_BINARY) . ' ' . implode(' ', $php) . ' ' . escapeshellarg(__FILE__) . " child $hook 2>&1", $out);
    exec('rm -rf ' . escapeshellarg($tmp));
    $text = implode("\n", $out);
    return [json_decode((string)end($out), true)['bw'] ?? -1, str_contains($text, 'measured again'), str_contains($text, 'not remembered'), $text];
};
[$quiet] = $run('none');
[$once, $again1, $forgot1] = $run('100000x1');   /* (one probe 0.1 s a run: some 2 GB/s) */
[$always, $again2, $forgot2, $t2] = $run('100000');
echo 'quiet: ', $quiet > 0 ? 'remembered' : "not remembered ($quiet)", "\n";
echo 'one slow reading: ', $again1 && !$forgot1 && $once > 0.25 * $quiet ? 'measured again, the good figure remembered' : json_encode([$again1, $forgot1, $once, $quiet]), "\n";
echo 'every reading slow: ', $again2 && $forgot2 && !$always ? 'measured again, not remembered' : json_encode([$again2, $forgot2, $always]), "\n";
?>
--EXPECT--
quiet: remembered
one slow reading: measured again, the good figure remembered
every reading slow: measured again, not remembered
