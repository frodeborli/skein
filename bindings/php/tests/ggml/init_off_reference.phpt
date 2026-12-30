--TEST--
ggml: a parameter's initial values are computed by the general graph on a fast backend, not by the reference backend (the bulk of a model's start: 14 s for 40M weights); the numbers are the Philox numbers of the seed on every backend. Only a normal's transform (log and cos, rounded like on no other backend) runs on the reference backend, one run per tensor
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['ggml'])) die('skip needs ggml');
if (!is_file(__DIR__ . '/../../skein-std/vendor/autoload.php') && !getenv('SKEIN_STD')) die('skip needs skein-std'); ?>
--INI--
memory_limit=2G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
if (($argv[1] ?? '') === 'child') {
    require getenv('SKEIN_STD') ? getenv('SKEIN_STD') . '/vendor/autoload.php' : __DIR__ . '/../../skein-std/vendor/autoload.php';
    Skein\seed(1);
    [$w, $b] = Skein\nn\init\linear_weights(512, 2048);
    $o = [$w, $b, Skein\nn\init\normal([13, 1, 64], std: 1.0), Skein\nn\init\normal([1, 128, 512], std: 0.02), Skein\nn\init\constant([512], 1.0), Skein\nn\init\uniform([3, 5])];
    [$w] = Skein\nn\init\linear_weights(7, 5, null, false);
    $o[] = $w;
    foreach ($o as $t) echo 'W ', md5($t->buffer->toString()), "\n";
    Skein\nn\init\uniform([64, 64]); Skein\nn\init\constant([64], 1.0);   // (made once)
    fwrite(STDERR, "MARK\n");
    for ($i = 0; $i < 5; $i++) { Skein\nn\init\uniform([64, 64]); Skein\nn\init\constant([64], 1.0); }
    Skein\nn\init\uniform([5, 3]); Skein\nn\init\uniform([15]); Skein\nn\init\uniform([4, 4]);   // (the draw of [3, 5] was 16 long: the same plan)   // (another offset each: the same plan)
    exit;
}
$args = is_readable('/proc/self/cmdline') ? explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"))
    : preg_split('/\s+/', trim((string)shell_exec('ps -o args= -p ' . getmypid())));
$php = [];
for ($i = 1; $i < count($args) && !str_ends_with($args[$i], '.php'); $i++) if ($args[$i] !== '-f') $php[] = escapeshellarg($args[$i]);
$out = [];
exec('env SKEIN_PROFILE=none SKEIN_TIMING=1 ' . escapeshellarg(PHP_BINARY) . ' ' . implode(' ', $php) . ' ' . escapeshellarg(__FILE__) . ' child 2>&1', $out);
$text = implode("\n", $out);
echo "reference runs: ", preg_match_all('/libskein: run 1 on reference /', $text), " (two normals)\n";
foreach ($out as $l) if (str_starts_with($l, 'W ')) echo $l, "\n";
$after = substr($text, strpos($text, 'MARK') + 4);
echo "plans compiled by ten repeated init calls: ", preg_match_all('/libskein: compile of /', $after), "\n";
?>
--EXPECT--
reference runs: 2 (two normals)
W 6b8877fc5df6bb0ce1b6871fbc700401
W 58b6cfd98d755fc890edcf05158cddc9
W bc45c8c78e78f0ba4fc0fcd248f04991
W f25ee95616a47f536ef6833d2e6ac84b
W 201de8ae7a00d0718dd57dcccfedf2fd
W eaa860d5b8dc117188d967c8d148217b
W 0bbb998338139f6163d76d41410fbe2f
plans compiled by ten repeated init calls: 0
