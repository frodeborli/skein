<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\models;

use Buffers\Tensor;

/**
 * Temperature, top-k and top-p (nucleus) sampling of one logits vector, in PHP: sorting 250000 logits is not a graph operation (see the feature ledger), but only the few hundred that
 * carry probability need to be sorted. Greedy decoding does not come here: it is an argmax in the graph.
 */
final class Sampler
{
    private \Random\Randomizer $rng;
    /** the seed: of the host's generator, and (round 96) of the device's random numbers when the Generator samples on the device */
    public readonly int $seed;

    /** $minP (round 96): candidates whose probability is below $minP times the most likely one's are dropped */
    public function __construct(private float $temperature = 1.0, private float $topP = 1.0, private int $topK = 0, ?int $seed = null, private float $minP = 0.0)
    {
        $this->seed = $seed ?? random_int(0, PHP_INT_MAX);
        $this->rng = new \Random\Randomizer($seed !== null ? new \Random\Engine\Mt19937($seed) : new \Random\Engine\Secure());
    }

    /**
     * (round 96) the device sampler's input (deviceGraph()), computed here: 1 / temperature; the least (v - max) / temperature kept, the
     * larger of -20 (the candidates) and log(min_p); top_k (0: the vocabulary); top_p
     */
    public function params(int $vocab): array
    {
        return [1.0 / $this->temperature, max(-20.0, $this->minP > 0.0 ? log($this->minP) : -20.0), (float)($this->topK > 0 ? min($this->topK, $vocab) : $vocab), $this->topP];
    }

    /**
     * Samples among candidates the device has chosen: the K highest logits, best first, with their token ids.
     *
     * @param list<float> $values  @param list<int> $ids
     */
    public function sampleCandidates(array $values, array $ids): int
    {
        $max = $values[0];
        $probs = [];
        $z = 0.0;
        foreach ($values as $j => $v) {
            if ($v < $max - 20.0 * $this->temperature) {
                break;
            }
            $p = exp(($v - $max) / $this->temperature);
            if ($p < $this->minP) break;
            $z += $probs[$j] = $p;
        }
        if ($this->topK > 0) {
            $probs = array_slice($probs, 0, $this->topK, true);
        }
        $keep = [];
        $cum = 0.0;
        foreach ($probs as $j => $p) {
            $keep[$j] = $p;
            $cum += $p / $z;
            if ($this->topP < 1.0 && $cum >= $this->topP) {
                break;
            }
        }
        $r = $this->rng->nextFloat() * array_sum($keep);
        $acc = 0.0;
        foreach ($keep as $j => $p) {
            $acc += $p;
            if ($r <= $acc) {
                return $ids[$j];
            }
        }
        return $ids[array_key_first($keep)];
    }

    /** @param Tensor $logits [1, vocab] or [vocab], Float32 on the host */
    public function sample(Tensor $logits): int
    {
        $flat = unpack('g*', $logits->buffer->toString());
        $max = max($flat);
        // tokens more than 20 / temperature below the maximum have a probability below 2e-9 of it: they are not candidates
        $cut = $max - 20.0 * $this->temperature;
        $cand = [];
        foreach ($flat as $i => $v) {
            if ($v >= $cut) {
                $cand[$i - 1] = $v;
            }
        }
        arsort($cand);
        if ($this->topK > 0) {
            $cand = array_slice($cand, 0, $this->topK, true);
        }
        $probs = [];
        $z = 0.0;
        foreach ($cand as $i => $v) {
            $p = exp(($v - $max) / $this->temperature);
            if ($p < $this->minP) break;   // (sorted: the rest are below too)
            $z += $probs[$i] = $p;
        }
        $keep = [];
        $cum = 0.0;
        foreach ($probs as $i => $p) {   // the smallest set of top tokens that reaches top_p
            $keep[$i] = $p;
            $cum += $p / $z;
            if ($this->topP < 1.0 && $cum >= $this->topP) {
                break;
            }
        }
        $r = $this->rng->nextFloat() * array_sum($keep);
        $acc = 0.0;
        foreach ($keep as $i => $p) {
            $acc += $p;
            if ($r <= $acc) {
                return $i;
            }
        }
        return array_key_first($keep);
    }

    /** (round 96) whether the device sampler sorts: top_k or top_p set (deviceGraph()) */
    public function sorts(): bool
    {
        return $this->topK > 0 || $this->topP < 1.0;
    }

    /**
     * (round 96) the device sampler's uniform number for a step (counter: the position): PCG of (seed, counter), 24 bits, in (0, 1) (never 0 or 1, so
     * that the inverse CDF picks a token of non-zero probability). The same seed gives the same numbers, so the same tokens
     */
    public static function uniform(int $seed, int $counter): float
    {
        $r = new \Random\Randomizer(new \Random\Engine\PcgOneseq128XslRr64(pack('qq', $seed, $counter)));
        return ($r->getInt(0, (1 << 24) - 1) + 0.5) / (1 << 24);
    }

    /** the upper triangle of ones [n, n]: x [.., n] times it is x's inclusive running sum (one matmul) */
    private static function upper(int $n): \Buffers\Tensor
    {
        $u = '';
        $one = pack('g', 1.0); $zero = pack('g', 0.0);
        for ($i = 0; $i < $n; $i++) $u .= str_repeat($zero, $i) . str_repeat($one, $n - $i);
        return \Buffers\Buffer::fromString($u)->view(\Buffers\DType::Float32, [$n, $n]);
    }

    /** Float32 [1, 1]: how many of b [1, n] are true */
    private static function count(\Skein\Expression $b): \Skein\Expression
    {
        return new \Skein\Sum(new \Skein\Cast($b, \Buffers\DType::Float32), -1, true);
    }

    /**
     * Int64 [1] of a Float32 index i [1, 1] in [0, n - 1]: how many of 1 .. n - 1 are below i + 0.5, which is i; a sum of Bool casts, whose range
     * [0, n - 1] libskein proves (a take() by it needs no guard; a cast of a Float32 would, and its read back would keep the run from being queued)
     */
    private static function index(\Skein\Expression $i, int $n): \Skein\Expression
    {
        if ($n === 1) return new \Skein\Full([1], 0, \Buffers\DType::Int64);
        $k = new \Skein\Reshape(new \Skein\Arange(1, $n, 1, \Buffers\DType::Float32), [1, $n - 1]);
        return new \Skein\Reshape(new \Skein\Sum(new \Skein\Cast(new \Skein\Less($k, new \Skein\Add($i, 0.5)), \Buffers\DType::Int64), -1, true), [1]);
    }

    /**
     * Int64 [1] of a Float32 index f [1, 1] in [0, min(R * C, V) - 1] of R rows of C: its row (how many row starts C, 2C ... are at most f), its
     * place in the row (index()), joined; small counts, not one over the vocabulary (a reduction of one row of 248320 runs on one block)
     */
    private static function flatIndex(\Skein\Expression $f, int $R, int $C, int $V): \Skein\Expression
    {
        $I = \Buffers\DType::Int64;
        if ($R === 1) return self::index($f, min($C, $V));
        $starts = new \Skein\Reshape(new \Skein\Arange($C, $R * $C, $C, \Buffers\DType::Float32), [1, $R - 1]);
        $r = new \Skein\Sum(new \Skein\Cast(new \Skein\Less($starts, new \Skein\Add($f, 0.5)), $I), -1, true);   // [0, R - 1]
        $j = self::index(new \Skein\Sub($f, new \Skein\Mul(new \Skein\Cast($r, \Buffers\DType::Float32), (float)$C)), $C);   // [0, C - 1]
        $x = new \Skein\Add(new \Skein\Reshape(new \Skein\Mul($r, new \Skein\Full([1, 1], $C, $I)), [1]), $j);   // [0, R C - 1]
        return $R * $C > $V ? new \Skein\Minimum($x, new \Skein\Full([1], $V - 1, $I)) : $x;
    }

    /**
     * the first index of x [R, C] (R rows of C, read as one row, its values >= 0) where its running sum reaches t [1, 1] (t at most the sum): the
     * row r, how many rows' running sums (rc [1, R], of the row sums rs) are below t; the sum before it, of those rows; then the place in row r
     * by its running sum, never past its last value that is not 0 (rounding). Running sums as [1, n] times the upper triangle (vector products,
     * Float32). Float32 [1, 1]
     */
    private static function search(\Skein\Expression $x2, \Skein\Expression $rs, \Skein\Expression $rc, \Skein\Expression $t, int $R, int $C): \Skein\Expression
    {
        $below = new \Skein\Less($rc, $t);
        $r = new \Skein\Minimum(self::count($below), (float)($R - 1));
        $before = new \Skein\Sum(new \Skein\Mul($rs, new \Skein\Cast($below, \Buffers\DType::Float32)), -1, true);
        $cc = new \Skein\MatMul(new \Skein\Take($x2, self::index($r, $R), 0), self::upper($C));
        $j = new \Skein\Minimum(self::count(new \Skein\Less($cc, new \Skein\Sub($t, $before))), self::count(new \Skein\Less($cc, new \Skein\Slice($cc, [[0, 1], [$C - 1, $C]]))));
        return new \Skein\Add(new \Skein\Mul($r, (float)$C), $j);
    }

    /**
     * (round 96) the device's sampler over one row of logits, Sampler::sample()'s rule over the whole vocabulary: z = (v - max) / temperature,
     * the probabilities exp(z) of the tokens whose z is at least params()' cutoff (within 20 / temperature of the largest, at least min_p of its
     * probability); with top_k or top_p ($sorted: the logits sorted, best first) the first top_k of them, then the smallest prefix whose share
     * reaches top_p; the token by the inverse CDF of one uniform number u (uniform()), in vocabulary order without a sort, best first with one
     * (search(), rows of 512). NaN logits have no probability. Inputs: logits [1, V], sampling [4] (params()), u [1, 1]. Output next [1]
     */
    public static function deviceGraph(int $V, bool $sorted = true): \Skein\Graph
    {
        $f = \Buffers\DType::Float32;
        $logits = new \Skein\Input('logits', $f, [1, $V]);
        $p = new \Skein\Input('sampling', $f, [4]);
        $u = new \Skein\Input('u', $f, [1, 1]);
        $at = fn(int $k) => new \Skein\Reshape(new \Skein\Slice($p, [[$k, $k + 1]]), [1, 1]);
        [$invT, $cut, $TK, $TP] = [$at(0), $at(1), $at(2), $at(3)];
        $C = min(512, $V);
        $R = intdiv($V + $C - 1, $C);
        $N = $R * $C;
        $clean = new \Skein\Where(new \Skein\Equal($logits, $logits), $logits, new \Skein\Full([1, 1], -1e30, $f));   // (NaN: no probability; and a sort with no NaN to flag)
        $top = $sorted ? new \Skein\Topk($clean, $V, -1) : null;
        $v = $sorted ? $top->values : $clean;
        if ($N > $V) $v = new \Skein\Pad($v, [[0, 0], [0, $N - $V]], -1e30);
        $mx = $sorted ? new \Skein\Slice($v, [[0, 1], [0, 1]]) : new \Skein\Max(new \Skein\Reshape(new \Skein\Max(new \Skein\Reshape($v, [$R, $C]), -1), [1, $R]), -1, true);   // (in two steps: one row's reduction runs on one block)
        $z = new \Skein\Mul(new \Skein\Sub($v, $mx), $invT);
        if ($sorted) $z = new \Skein\Where(new \Skein\Less(new \Skein\Reshape(new \Skein\Arange(0, $N, 1, $f), [1, $N]), $TK), $z, -1e30);   // (top_k)
        $pa = new \Skein\Where(new \Skein\Less($z, $cut), 0.0, new \Skein\Exp($z));
        $x2 = new \Skein\Reshape($pa, [$R, $C]);
        $rs = new \Skein\Reshape(new \Skein\Sum($x2, -1), [1, $R]);
        $rc = new \Skein\MatMul($rs, self::upper($R));
        $z1 = new \Skein\Slice($rc, [[0, 1], [$R - 1, $R]]);
        if (!$sorted) {
            $j = self::search($x2, $rs, $rc, new \Skein\Mul($u, $z1), $R, $C);
        } else {   // every condition keeps a prefix (sorted); top_p's: up to the first place where the running share reaches it (top_p 1: the last)
            $np = self::search($x2, $rs, $rc, new \Skein\Mul($TP, $z1), $R, $C);
            $in = new \Skein\Cast(new \Skein\Less(new \Skein\Reshape(new \Skein\Arange(0, $N, 1, $f), [$R, $C]), new \Skein\Add($np, 0.5)), $f);
            $S = new \Skein\Sum(new \Skein\Reshape(new \Skein\Sum(new \Skein\Mul($x2, $in), -1), [1, $R]), -1, true);   // (the nucleus' mass, in two steps)
            $j = new \Skein\Minimum(self::search($x2, $rs, $rc, new \Skein\Mul($u, $S), $R, $C), $np);
        }
        $ji = self::flatIndex(new \Skein\Minimum($j, (float)($V - 1)), $R, $C, $V);
        return new \Skein\Graph(['next' => $sorted ? new \Skein\Reshape(new \Skein\Take($top->indices, $ji, 1), [1]) : $ji]);
    }
}
