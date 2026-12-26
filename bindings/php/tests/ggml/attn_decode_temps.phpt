--TEST--
ggml-cuda: the bound on a decode step's temporaries counts the plugin's decode attention by what it allocates (its result and its split parts), not by the slot pools it reads in place. Counted as a product's operands, the pools were: SkeinApp's Qwen3-0.6B with 20 slots of 10,240 positions had its first decode step refused for 0.8 GB of temporaries (one layer's keys and values of every slot), on a card that had the room for what the step uses. Also: the refusal's message gives the figures it compared and the free memory, not the program's weights (the test hook temp_test caps the memory seen free for temporaries)
--SKIPIF--
<?php if (getenv('SKEIN_PHPT_PARALLEL')) die('skip temp_test: runs in the serial pass'); if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=2G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, AttentionKv, Full};

// one row decoding (T = 1) in slot 15 of 16, at position 8,000 of 8,192; 8 query heads over 2 key heads of 128: each pool 64 MiB of Float16
[$H, $Hk, $D, $S, $MAX] = [8, 2, 128, 16, 8192];
$cs = [$S, $Hk, $MAX, $D];
$pool = (new Full($cs, 0.5, DType::Float16))->compute();
$q = (new Full([1, 1, $H * $D], 0.25, DType::Float16))->compute();
$kv = (new Full([1, 1, $Hk * $D], 0.5, DType::Float16))->compute();
$i = fn(array $v) => Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [count($v)]);
$in = fn($name, $t) => new Input($name, $t->dtype, $t->shape->toArray());
[$o] = array_values((new AttentionKv($in('q', $q), $in('k', $kv), $in('v', $kv), $in('kp', $pool), $in('vp', $pool), new Input('pos', DType::Int64, ['batch']), $H, $Hk, null, 0, 'heads', new Input('sl', DType::Int64, ['batch'])))->results);
$g = new Graph(['o' => $o]);
$args = ['q' => $q, 'k' => $kv, 'v' => $kv, 'kp' => $pool, 'vp' => $pool, 'pos' => $i([8000]), 'sl' => $i([15])];
$poolBytes = array_product($cs) * 2;

// 1. refused (1 byte seen free): the message names the growth it compared and what is free
$tiny = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0', 'temp_test' => 1]);
try { $tiny->compute($g, $args); echo "not refused\n"; }
catch (Skein\DoesNotFitException $e) {
    $m = $e->getMessage();
    echo "refused; the message gives the growth: ", preg_match('/would grow the device\'s by [0-9.]+ [GM]B/', $m) ? 'yes' : "no ($m)", "; and what is free: ", preg_match('/[0-9.]+ [GM]B is free/', $m) ? 'yes' : 'no', "\n";
}

// 2. 16 MiB seen free: the step fits (its pools are given, not temporaries) and computes; the plan's bound is far below one pool
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0', 'temp_test' => 16 << 20]);
try {
    $r = iterator_to_array(new RecursiveIteratorIterator(new RecursiveArrayIterator($p->compute($g, $args)[0]->to(Buffers\CpuDevice::get())->toArray())), false);
    echo "computed; every value 0.5: ", count($r) === $H * $D && max(array_map(fn($x) => abs($x - 0.5), $r)) < 1e-3 ? 'yes' : 'no (' . json_encode(array_slice($r, 0, 4)) . ')', "\n";
} catch (Skein\DoesNotFitException $e) { echo "refused: ", substr($e->getMessage(), 0, 300), "\n"; }
$tb = 0;
foreach ($p->stats($g)['plans'] ?? [] as $pl) $tb = max($tb, (int)($pl['backend_info']['temp_bytes'] ?? 0));
echo "the plan's temporaries below a tenth of one pool: ", $tb > 0 && $tb < $poolBytes / 10 ? 'yes' : "no ($tb of $poolBytes)", "\n";
?>
--EXPECT--
refused; the message gives the growth: yes; and what is free: yes
computed; every value 0.5: yes
the plan's temporaries below a tenth of one pool: yes
