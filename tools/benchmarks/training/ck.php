<?php
/* ck.php <model dir> <tokens> [steps]: a checkpointed training step on ggml-cuda:0 against the clock: seconds per step, the plan */
$GLOBALS['argv'] = ['ck.php', '__nothing__'];
$T = getenv('SKEIN_STD') . '/tests';
require "$T/bootstrap.php";
use Skein\train\{AdamW, Trainer};
use function Skein\text\next_token_batch;
use Skein\CrossEntropy;
[$name, $size, $steps] = [$_SERVER['argv'][1], (int)$_SERVER['argv'][2], (int)($_SERVER['argv'][3] ?? 6)];
$devices = explode(",", getenv("DEVS") ?: "ggml:ggml-cuda:0"); if (getenv("CAPS")) $devices = array_combine($devices, explode(",", getenv("CAPS")));
$row = []; for ($i = 0; $i <= $size; $i++) $row[] = ($i * 7 + 3) % 100;
$b = next_token_batch($row);
$t = new Trainer(Skein\models\load($name), loss: fn($o, $b) => new CrossEntropy($o['logits'], $b['targets']), optimizer: new AdamW(lr: 1e-4), devices: $devices, checkpointLayers: true);
$where = function () use ($t) {
    $r = new ReflectionObject($t); $c = [];
    $st = $r->getProperty('state')->getValue($t);
    foreach (['values' => $t->values(), 'state' => $st] as $prop => $list) foreach ($list as $n => $v) {
        $d = $v->buffer->device; $k = $prop . ' on ' . ($d->hostAccessible ? 'host' : ($d->name ?? get_class($d))); $c[$k] = ($c[$k] ?? 0) + $v->buffer->byteLength;
        if (getenv('NAMES') && $d->hostAccessible) $c["$prop $n (host)"] = $v->buffer->byteLength;
    }
    return json_encode(array_map(fn($x) => round($x / 1e6) . ' MB', $c));
};
echo "before: ", $where(), "\n";
for ($s = 0; $s < $steps; $s++) {
    $t0 = hrtime(true); $loss = $t->step($b)->value; $dt = (hrtime(true) - $t0) / 1e9;
    printf("step %d: %.3f s, loss %.4f\n", $s, $dt, $loss); if (getenv("CM")) { fflush(STDOUT); shell_exec("kill -USR1 " . getmypid()); usleep(200000); }
    if ($s == 0 || $s == $steps - 1) {
        $p = $t->placement();
        foreach ($p['stages'] as $k => $st) echo "  stage $k: ", json_encode(array_filter($st, fn($v) => is_scalar($v))), "\n";
        foreach (array_slice($p['explain'] ?? [], 0, 6) as $l) echo "  explain: ", substr(is_array($l) ? json_encode($l) : $l, 0, 300), "\n";
        echo "  where: ", $where(), "\n";
        if ($s == 0 && getenv('KEYS')) echo '  keys: ', implode(',', array_keys($p)), ' | stage: ', implode(',', array_keys($p['stages'][0])), "\n";
    }
}
$o = shell_exec('nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits'); foreach (explode("\n", (string)$o) as $l) { $f = array_map('trim', explode(',', $l)); if (count($f) == 2 && (int)$f[0] == getmypid()) echo "card: {$f[1]} MiB\n"; }
