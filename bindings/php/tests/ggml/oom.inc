<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* (memory round) the out-of-memory tests: the device filled with results this process holds until little is free, as another process would
 * hold it. They fill the whole card, so they run one at a time (their SKIPIF names SKEIN_PHPT_PARALLEL). */
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMul, Full, Project};

/* the card's free memory (nvidia-smi: Skein\devices() says what was free when the plugin started) */
function oom_free(): int
{
    return (int)trim((string)@shell_exec('nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null')) * (1 << 20);
}

/* results held on the device (the returned list) until at most $left bytes are free */
function oom_hog(int $left): array
{
    $p = new Project(['ggml:ggml-cuda:0']);
    $held = [];
    $steps = [[2 ** 14, 2 ** 14], [2 ** 12, 2 ** 13], [2 ** 10, 2 ** 8]];   // 1 GB steps, then 128 MB, then 1 MB
    $level = 0;
    for ($i = 0; ($room = oom_free() - $left) > 0 && $i < 600; $i++) {
        while ($level < 2 && $room <= ($level == 0 ? 3 << 30 : 192 << 20)) $level++;
        try { $held[] = $p->compute(new Graph(['y' => new Full($steps[$level], 1.0 + $i, DType::Float32)]))[0]; }
        catch (Skein\DoesNotFitException) {   // (the card is full enough for this step: a smaller one; plans no longer outlive their graph, so the working memory of the last step is not kept warm for the next)
            if ($level == 2) break;
            $level++;
        }
    }
    return $held;
}

/* the product of exp(x) [$M, 4096] and a 4096 square weight of 0.25: the plan needs about 2 * $M * 16 KB of values, its weights 64 MB */
function oom_graph(int $M): array
{
    $K = 4096;
    $W = Buffer::fromString(str_repeat(pack('f', 0.25), $K * $K))->view(DType::Float32, [$K, $K]);
    return [new Graph(['y' => new MatMul(new Skein\Exp(new Input('x', DType::Float32, [$M, $K])), $W)]),
        ['x' => Buffer::fromString(str_repeat(pack('f', 0.0), $K * $M))->view(DType::Float32, [$M, $K])]];   // exp(0) = 1: every element of the product is 4096 * 0.25
}

function oom_skip(): string
{
    if (!extension_loaded('skein') || getenv('SKEIN_PHPT_PARALLEL')) return 'skip run one at a time';
    if (!in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) return 'skip needs ggml-cuda:0';
    return oom_free() ? '' : 'skip needs nvidia-smi';
}
