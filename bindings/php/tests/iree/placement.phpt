--TEST--
iree placement: pipeline over capped devices, fit errors, one physical device, pins, host gathers in place, interleaving only when it gains, many small devices, unified memory, determinism
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--INI--
memory_limit=2G
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\{DType, Buffer};
use Skein\{Input, Graph};
use function Skein\{matmul, take};

function zeros(array $shape, DType $t = DType::Float32): Buffers\Tensor { return Buffer::fromString(str_repeat("\0", array_product($shape) * 4))->view($t, $shape); }
function chain(int $layers, int $dim): Graph
{
    $h = $x = new Input('x', DType::Float32, ['n', $dim]);
    for ($i = 0; $i < $layers; $i++) $h = matmul($h, zeros([$dim, $dim])) + 1.0;
    return new Graph(['y' => $h]);
}
/** "g1(3) > g2(3)": the devices of the stages with their matrix multiplications */
function plan(Graph $g, array $o): string
{
    try {
        $r = Skein\iree\placement($g, $o + ['dimensions' => ['n' => [1, 1, 8]]]);
    } catch (ValueError $e) { return 'ValueError: ' . substr($e->getMessage(), 0, 60); }
    return implode(' > ', array_map(fn($s) => ($s['host_in_place'] ? 'host:' : '') . $s['device'] . '(' . ($s['op_counts']['matmul'] ?? ($s['op_counts']['take'] ?? 0)) . ')', $r['stages']));
}
$gpu = ['kind' => 'cuda', 'memory' => '1G', 'link_gbps' => 12, 'bw_gbps' => 600, 'matmul_gflops' => ['f32' => 10000, 'f16' => 30000, 'i8' => 30000], 'op_latency_us' => 6, 'run_overhead_us' => 80, 'hop_latency_us' => 40];
$sim = ['g1' => $gpu, 'g2' => ['kind' => 'vulkan'] + $gpu, 'c' => ['kind' => 'cpu', 'memory' => '8G']];

// 6 layers of 16 MB: 96 MB of weights
$g = chain(6, 2048);
echo plan($g, ['devices' => ['g1' => '64M', 'g2' => '64M', 'c' => '4G'], 'simulate' => $sim]), "\n";      // two stages on the GPUs
echo plan($g, ['devices' => ['g1' => '64M', 'c' => '4G'], 'simulate' => $sim]), "\n";                      // the CPU takes the rest
echo plan($g, ['devices' => ['g1' => '200M', 'g2' => '200M', 'c' => '4G'], 'simulate' => $sim]), "\n";    // fits one GPU: one stage
echo plan($g, ['devices' => ['g1' => '64M'], 'simulate' => $sim]), "\n";                                   // does not fit
echo plan($g, ['devices' => ['g1' => '64M', 'g2' => '64M'], 'simulate' => $sim, 'placement' => 'single']), "\n";
// two drivers of one card share its memory: 100 MB of it, 64M each does not make 128M
$same = $sim; $same['g1']['phys'] = $same['g2']['phys'] = 'card'; $same['g1']['memory'] = $same['g2']['memory'] = '100M';
echo plan($g, ['devices' => ['g1' => '64M', 'g2' => '64M', 'c' => '4G'], 'simulate' => $same]), "\n";
// the breakdown and what to do
try { Skein\iree\placement($g, ['devices' => ['g1' => '64M'], 'simulate' => $sim]); } catch (ValueError $e) { foreach (['weights 96.0 MB', 'state', 'activations', 'available: g1 64.0 MB', 'short by about 32', 'withDimensions', "'cpu' =>"] as $needle) echo str_contains($e->getMessage(), $needle) ? 'has ' : 'MISSING ', $needle, "\n"; }
// determinism
$o = ['devices' => ['g1' => '64M', 'g2' => '64M', 'c' => '4G'], 'simulate' => $sim];
$a = Skein\iree\placement($g, $o); $b = Skein\iree\placement($g, $o);
var_dump($a === $b);
// pins
echo plan($g, ['devices' => ['g1' => '200M', 'c' => '4G'], 'simulate' => $sim, 'pins' => ['matmul' => 'c']]), "\n";
// a gather from a big mapped table runs in place on the host; only the rows move
$ids = new Input('ids', DType::Int64, [null]);
$h = take(zeros([8192, 2048]), $ids, 0);
for ($i = 0; $i < 2; $i++) $h = matmul($h, zeros([2048, 2048])) + 1.0;
$ge = new Graph(['y' => $h]);
echo plan($ge, ['devices' => ['g1' => '100M', 'c' => '4G'], 'simulate' => $sim]), "\n";   // the GPU cannot hold all the weights
$r = Skein\iree\placement($ge, ['devices' => ['g1' => '100M', 'c' => '4G'], 'simulate' => $sim]);
var_dump($r['stages'][0]['weights'], $r['stages'][1]['weights'] === 2 * 2048 * 2048 * 4);
echo plan($ge, ['devices' => ['g1' => '200M', 'c' => '4G'], 'simulate' => $sim]), "\n";   // it can: the table goes there too, one stage
// interleaving: compute bound work on a device with throughput, bandwidth bound work on one with bandwidth
$x = new Input('x', DType::Float32, [1024, 1024]);
$h = matmul($x, zeros([1024, 1024]));
for ($i = 0; $i < 20; $i++) $h = $h + 1.0;
$h = matmul($h, zeros([1024, 1024]));
$gi = new Graph(['y' => $h]);
$P = ['kind' => 'cuda', 'memory' => '1G', 'link_gbps' => 500, 'bw_gbps' => 100, 'matmul_gflops' => ['f32' => 100000, 'f16' => 100000, 'i8' => 100000], 'op_latency_us' => 1, 'run_overhead_us' => 10, 'hop_latency_us' => 5];
$Q = ['kind' => 'vulkan', 'memory' => '1G', 'link_gbps' => 500, 'bw_gbps' => 2000, 'matmul_gflops' => ['f32' => 1000, 'f16' => 1000, 'i8' => 1000], 'op_latency_us' => 1, 'run_overhead_us' => 10, 'hop_latency_us' => 5];
function ops(Graph $g, array $o): string { $r = Skein\iree\placement($g, $o); return implode(' > ', array_map(fn($s) => $s['device'] . '[' . implode(',', array_map(fn($k, $v) => "$k $v", array_keys($s['op_counts']), $s['op_counts'])) . ']', $r['stages'])); }
echo ops($gi, ['devices' => ['P', 'Q'], 'simulate' => ['P' => $P, 'Q' => $Q]]), "\n";
echo ops($gi, ['devices' => ['P', 'Q'], 'simulate' => ['P' => ['hop_latency_us' => 20000] + $P, 'Q' => ['hop_latency_us' => 20000] + $Q]]), "\n";   // a hop costs more than it gains
// eight small devices, 1 GB/s links: 8 stages
$many = []; $names = [];
for ($i = 0; $i < 8; $i++) { $many["d$i"] = ['kind' => 'vulkan', 'memory' => '4G', 'link_gbps' => 1, 'bw_gbps' => 200, 'matmul_gflops' => ['f32' => 3000, 'f16' => 3000, 'i8' => 3000]]; $names["d$i"] = '20M'; }
echo plan(chain(8, 2048), ['devices' => $names, 'simulate' => $many]), "\n";
// unified memory: no link to pay
$uni = ['u' => ['kind' => 'cuda', 'memory' => '1G', 'unified' => true, 'bw_gbps' => 250], 'c' => ['kind' => 'cpu', 'memory' => '4G']];
$uni['u']['unified'] = true; $disc = $uni; $disc['u']['unified'] = false; $disc['u']['link_gbps'] = 12;
$a = Skein\iree\placement($g, ['devices' => ['u' => '64M', 'c' => '4G'], 'simulate' => $uni]);
$b = Skein\iree\placement($g, ['devices' => ['u' => '64M', 'c' => '4G'], 'simulate' => $disc]);
echo plan($g, ['devices' => ['u' => '64M', 'c' => '4G'], 'simulate' => $uni]), "\n";
var_dump($a['seconds'] < $b['seconds']);
// the sizes the graph is used with decide: bandwidth bound at one row, compute bound at 4096 rows
$xn = new Input('x', DType::Float32, ['n', 1024]);
$gn = (new Graph(['y' => matmul($xn, zeros([1024, 1024]))]));
$A = ['kind' => 'cuda', 'memory' => '1G', 'bw_gbps' => 1000, 'matmul_gflops' => ['f32' => 1000, 'f16' => 1000, 'i8' => 1000], 'op_latency_us' => 1, 'run_overhead_us' => 5, 'link_gbps' => 100];
$B = ['kind' => 'vulkan', 'memory' => '1G', 'bw_gbps' => 100, 'matmul_gflops' => ['f32' => 100000, 'f16' => 100000, 'i8' => 100000], 'op_latency_us' => 1, 'run_overhead_us' => 5, 'link_gbps' => 100];
$devs = ['A' => '900M', 'B' => '900M'];
$where = fn(array $o) => implode('', array_map(fn($s) => $s['device'], Skein\iree\placement($gn, ['devices' => $devs, 'simulate' => ['A' => $A, 'B' => $B]] + $o)['stages']));
echo $where(['dimensions' => ['n' => [1, 1, 4096]]]), $where(['dimensions' => ['n' => [1, 4096, 4096]]]), "\n";
echo $where(['dimensions' => ['n' => [1, 1, 4096]], 'workload' => [['n' => 1, 'weight' => 0.9999], ['n' => 4096, 'weight' => 0.0001]]]), $where(['dimensions' => ['n' => [1, 1, 4096]], 'workload' => [['n' => 1, 'weight' => 0.5], ['n' => 4096, 'weight' => 0.5]]]), "\n";
?>
--EXPECT--
g1(3) > g2(3)
g1(3) > c(3)
g1(6)
ValueError: The program does not fit the devices: weights 96.0 MB, state
ValueError: The program does not fit the devices: weights 96.0 MB, state
g1(2) > g2(2) > c(2)
has weights 96.0 MB
has state
has activations
has available: g1 64.0 MB
has short by about 32
has withDimensions
has 'cpu' =>
bool(true)
c(6)
host:cpu(1) > g1(2)
int(0)
bool(true)
g1(2)
P[matmul 1] > Q[add 20] > P[matmul 1]
P[add 20,matmul 2]
d0(1) > d1(1) > d2(1) > d3(1) > d4(1) > d5(1) > d6(1) > d7(1)
u(3) > c(3)
bool(true)
AB
AB
