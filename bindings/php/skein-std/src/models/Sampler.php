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

    public function __construct(private float $temperature = 1.0, private float $topP = 1.0, private int $topK = 0, ?int $seed = null)
    {
        $this->rng = new \Random\Randomizer($seed !== null ? new \Random\Engine\Mt19937($seed) : new \Random\Engine\Secure());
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
            $z += $probs[$j] = exp(($v - $max) / $this->temperature);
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
            $z += $probs[$i] = exp(($v - $max) / $this->temperature);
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
}
