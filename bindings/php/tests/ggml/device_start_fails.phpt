--TEST--
ggml: a device that fails to start while the plugin loads is left out, with a message; the process goes on with the other devices. Before, ggml-vulkan's
vk::InitializationFailedError at its VkDevice's creation was uncaught and aborted the process (control.phpt under the ggml suite's load). The start
is made to fail by a virtual-memory limit just below what ggml-vulkan needs: the test finds that limit, then loads the plugin in children at limits below it.
Some of those children crash inside the NVIDIA driver's own start (libnvidia-eglcore, a failed allocation it does not check): not the plugin's, not counted
--SKIPIF--
<?php if (!in_array('ggml-vulkan:0', Skein\backends()['ggml'] ?? [], true)) echo 'skip needs ggml-vulkan:0'; ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
if (getenv('START_CHILD')) { echo json_encode(Skein\backends()['ggml'] ?? []), "\n"; exit; }
$cmd = array_map('strval', explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0")));
/* the plugin loaded in a child under a limit of $mb MB of virtual memory: [its exit code, its devices or null, its stderr] */
$child = function (int $mb) use ($cmd): array {
    $p = proc_open(array_merge(['sh', '-c', 'ulimit -v ' . ($mb * 1024) . '; exec "$@"', 'sh'], $cmd), [1 => ['pipe', 'w'], 2 => ['pipe', 'w']], $pipes, null,
        getenv() + ['START_CHILD' => '1', 'SKEIN_PROFILE' => 'none']);
    $out = stream_get_contents($pipes[1]);
    $err = stream_get_contents($pipes[2]);
    return [proc_close($p), json_decode(trim($out), true), $err];
};
/* the least limit at which the child lists every device this process does (to 16 MB). Not ggml-vulkan:0 alone: a little lower ggml-cuda does not
 * start, and what it leaves free lets ggml-vulkan start again */
$all = Skein\backends()['ggml'];
$has = fn(array $r) => ($r[1] ?? []) === $all;
[$lo, $hi] = [512, 32768];
if ($has($child($lo)) || !$has($child($hi))) { echo "no limit found\n"; exit; }
while ($hi - $lo > 16) { $m = intdiv($lo + $hi, 2); $has($child($m)) ? $hi = $m : $lo = $m; }
// below it: ggml-vulkan does not start
[$thrown, $left] = [[], 0];
for ($mb = $hi - 16; $mb >= $hi - 400; $mb -= 16) {
    [$code, $devs, $err] = $child($mb);
    if (preg_match('/terminate called after throwing.*\n.*/', $err, $m)) $thrown[] = "$mb MB: exit $code: " . str_replace("\n", ' ', $m[0]);
    if (str_contains($err, 'ggml plugin: Vulkan0 did not start')) $left++;
}
echo $thrown ? "uncaught:\n" . implode("\n", $thrown) . "\n" : "no child ended on an uncaught exception\n";
echo "a child left ggml-vulkan:0 out: ", $left ? 'yes' : 'no', "\n";
?>
--EXPECT--
no child ended on an uncaught exception
a child left ggml-vulkan:0 out: yes
