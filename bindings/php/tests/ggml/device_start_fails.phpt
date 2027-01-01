--TEST--
ggml (compiler 4): a device starts at its first plan or buffer, not when the plugin loads, as PyTorch makes a device's context at its first use; one that does not start is unavailable from then on. The plugin lists ggml-vulkan:0 from its physical device alone (no VkDevice); the first product placed there fails with the device and the cause (ggml-vulkan's vk::InitializationFailedError at its VkDevice's creation: uncaught at load, it aborted the process before, control.phpt under the ggml suite's load); a product placed automatically after that runs on another device (the device is listed with SK_DEVICE_UNAVAILABLE); ggml-vulkan:0 named again fails with the same error. The start is made to fail by an address-space limit the child sets on itself once it has listed the devices (prlimit), just below what ggml-vulkan's start needs: the test finds that room, then runs children with less. Some of those children crash inside the NVIDIA driver's own start (libnvidia-eglcore, a failed allocation it does not check): not the plugin's, not counted
--SKIPIF--
<?php if (!in_array('ggml-vulkan:0', Skein\backends()['ggml'] ?? [], true)) echo 'skip needs ggml-vulkan:0'; ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMul, Project};
/* the process's address-space limit (prlimit on itself: soft, the hard one unlimited); null: none */
$limit = function (?int $mb) { shell_exec('prlimit --pid ' . getmypid() . ' --as=' . ($mb === null ? 'unlimited' : $mb << 20) . ':unlimited'); };
if ($more = getenv('START_CHILD')) {   // (the child: its devices; a product on ggml-vulkan:0 named, under a limit of what it holds and $more MB; one placed automatically; ggml-vulkan:0 named again)
    $devices = Skein\backends()['ggml'] ?? [];
    $x = Buffer::fromString(str_repeat(pack('g', 0.5), 64 * 64))->view(DType::Float32, [64, 64]);
    $run = function (?string $dev) use ($x) {
        try {
            $p = $dev ? new Project(backend: 'ggml', options: ['device' => $dev]) : new Project(backend: 'ggml');
            $g = new Graph(['y' => new MatMul(new Input('x', DType::Float32, [64, 64]), new Input('w', DType::Float32, [64, 64]))]);
            [$y] = $p->compute($g, ['x' => $x, 'w' => $x]);
            return ['ran', $y->toArray()[0][0]];
        } catch (Throwable $e) { return ['refused', $e->getMessage()]; }
    };
    preg_match('/VmSize:\s+(\d+) kB/', file_get_contents('/proc/self/status'), $m);
    $limit(intdiv((int)$m[1], 1024) + (int)$more);
    $named = $run('ggml-vulkan:0');
    $limit(null);
    echo json_encode(['devices' => $devices, 'named' => $named, 'auto' => $run(null), 'again' => $run('ggml-vulkan:0')]), "\n";
    exit;
}
$cmd = array_map('strval', explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0")));
/* the child with $more MB of address space above what it holds when it has listed the devices: [its exit code, what it printed or null, its stderr] */
$child = function (int $more) use ($cmd): array {
    $p = proc_open(array_merge(['timeout', '-k', '10', '120'], $cmd), [1 => ['pipe', 'w'], 2 => ['pipe', 'w']], $pipes, null,
        ['START_CHILD' => (string)$more, 'SKEIN_PROFILE' => 'none', 'CUDA_VISIBLE_DEVICES' => '-1'] + getenv());   // (no CUDA device: the limit breaks CUDA's start too, and the product placed automatically runs on ggml-cpu)
    $out = stream_get_contents($pipes[1]);
    $err = stream_get_contents($pipes[2]);
    return [proc_close($p), json_decode(trim($out), true), $err];
};
/* the least room at which the child's product on ggml-vulkan:0 runs (to 16 MB); the devices it lists without a limit */
$all = $child(16384)[1]['devices'] ?? null;
$runs = fn(array $r) => ($r[1]['named'][0] ?? '') === 'ran';
[$lo, $hi] = [16, 16384];
if ($runs($child($lo)) || !$runs($child($hi))) { echo "no limit found\n"; exit; }
while ($hi - $lo > 16) { $m = intdiv($lo + $hi, 2); $runs($child($m)) ? $hi = $m : $lo = $m; }
// below it: ggml-vulkan:0 does not start
[$thrown, $seen, $a, $b, $c, $d] = [[], 0, 0, 0, 0, 0];
for ($mb = $hi - 16; $mb >= max(16, $hi - 400); $mb -= 16) {
    [$code, $r, $err] = $child($mb);
    if (preg_match('/terminate called after throwing.*\n.*/', $err, $m)) $thrown[] = "$mb MB: exit $code: " . str_replace("\n", ' ', $m[0]);
    if (!$r || ($r['named'][0] ?? '') !== 'refused') continue;
    $seen++;
    $a += ($r['devices'] ?? []) === $all;
    $b += str_contains($r['named'][1], 'ggml-vulkan:0 did not start (') ? 1 : 0;
    $c += ($r['auto'][0] ?? '') === 'ran' ? 1 : 0;   /* (it ran: not on ggml-vulkan:0, which runs nothing) */
    $d += ($r['again'] ?? null) === $r['named'] ? 1 : 0;
    if (getenv('SKEIN_TEST_VERBOSE')) echo "  ($mb MB: ", json_encode($r), ")\n";
}
echo $thrown ? "uncaught:\n" . implode("\n", $thrown) . "\n" : "no child ended on an uncaught exception\n";
echo "a child whose ggml-vulkan:0 did not start: ", $seen ? 'yes' : 'no', "\n";
echo "  it listed every device: ", $seen && $a === $seen ? 'yes' : "$a of $seen", "\n";
echo "  its product on ggml-vulkan:0 failed with the device and the cause: ", $seen && $b === $seen ? 'yes' : "$b of $seen", "\n";
echo "  one placed automatically after it ran on another device: ", $seen && $c === $seen ? 'yes' : "$c of $seen", "\n";
echo "  ggml-vulkan:0 named again failed with the same error: ", $seen && $d === $seen ? 'yes' : "$d of $seen", "\n";
?>
--EXPECT--
no child ended on an uncaught exception
a child whose ggml-vulkan:0 did not start: yes
  it listed every device: yes
  its product on ggml-vulkan:0 failed with the device and the cause: yes
  one placed automatically after it ran on another device: yes
  ggml-vulkan:0 named again failed with the same error: yes
