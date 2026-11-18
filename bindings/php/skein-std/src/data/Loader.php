<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\data;

use Buffers\{Buffer, DType};

/**
 * Batches of fixed shape from tokenized documents, for training and evaluation.
 *
 * Order: the documents of each epoch in a seeded permutation (PHP's PCG engine with seed + epoch: the same order for the same seed on any machine);
 * $shuffle false: their own order. Packing ($pack, the default): the documents of the epoch are one stream of tokens, cut into rows of $seqLen + 1
 * tokens that overlap by one (the inputs are the first $seqLen, the targets the last $seqLen: every token is a target once); the stream's tail that does
 * not fill a row ends the epoch. With $documents the rows also carry `segments` (the document of each token) and `positions` (its position in it:
 * CausalLM::$documentMask attends inside a document and restarts the rotary positions), and a target that starts the next document is ignored.
 * Without packing each document is one row: its first $seqLen + 1 tokens, padded with $pad, the padding's targets ignored (IGNORE, cross_entropy's
 * ignoreIndex).
 *
 * The position (epoch, document, offset, the token carried into the next row) is state() / restore(): with Skein\train\Checkpoint a run resumed in
 * the middle of an epoch gets exactly the batches it would have had.
 */
final class Loader
{
    public const IGNORE = -100;

    private int $epoch = 0, $i = 0, $off = 0, $row = 0;
    /** the last token of the previous row (packed rows overlap by one), its document and position; null at the start of an epoch */
    private ?array $carry = null;
    /** @var list<int> */
    private array $order = [];
    private int $orderEpoch = -1;

    /**
     * @param int $batch rows per batch; 0: one row, shaped [$seqLen] (CausalLM::forward($seqLen) without a batch)
     */
    public function __construct(public readonly Tokens $tokens, public readonly int $seqLen, public readonly int $batch = 0, public readonly int $seed = 0,
        public readonly bool $shuffle = true, public readonly bool $pack = true, public readonly bool $documents = false, public readonly int $pad = 0)
    {
        if ($seqLen < 1 || $batch < 0) throw new \ValueError("Loader: seqLen is the tokens of a row (1 or more) and batch the rows of a batch (0 or more; 0: one row without a batch axis), not seqLen $seqLen, batch $batch");
        if ($tokens->count() === 0) throw new \ValueError('Loader: no documents');
    }

    /** rows per epoch */
    public function rowsPerEpoch(): int
    {
        return $this->pack ? intdiv(max(0, $this->tokens->total() - 1), $this->seqLen) : $this->tokens->count();
    }

    /** batches per epoch (whole batches only) */
    public function batchesPerEpoch(): int
    {
        return intdiv($this->rowsPerEpoch(), max(1, $this->batch));
    }

    public function epoch(): int { return $this->epoch; }

    /** the next batch; past the end of an epoch the next epoch starts (a new order) */
    public function next(): Batch
    {
        $rows = [];
        $n = max(1, $this->batch);
        while (count($rows) < $n) {
            $r = $this->pack ? $this->packedRow() : $this->docRow();
            if ($r === null) { $this->nextEpoch(); continue; }
            $rows[] = $r;
        }
        return $this->make($rows);
    }

    /**
     * the batches of one whole epoch from its start, without moving this loader (evaluation: a Loader with $shuffle false over the validation set)
     *
     * @return \Generator<int, Batch>
     */
    public function epochBatches(int $epoch = 0): \Generator
    {
        $l = clone $this;
        $l->restore(['epoch' => $epoch, 'i' => 0, 'off' => 0, 'row' => 0, 'carry' => null]);
        for ($k = $this->batchesPerEpoch(); $k > 0; $k--) yield $l->next();
    }

    /** @return array{epoch: int, i: int, off: int, row: int, carry: ?array} */
    public function state(): array
    {
        return ['epoch' => $this->epoch, 'i' => $this->i, 'off' => $this->off, 'row' => $this->row, 'carry' => $this->carry];
    }

    public function restore(array $s): void
    {
        [$this->epoch, $this->i, $this->off, $this->row, $this->carry] = [(int)$s['epoch'], (int)$s['i'], (int)$s['off'], (int)$s['row'], $s['carry'] ?? null];
    }

    /** the documents of epoch $e in order */
    private function order(): array
    {
        if ($this->orderEpoch !== $this->epoch) {
            $ids = $this->tokens->count() ? range(0, $this->tokens->count() - 1) : [];   // (range(0, -1) is [0, -1])
            $this->order = $this->shuffle ? (new \Random\Randomizer(new \Random\Engine\PcgOneseq128XslRr64($this->seed * 1000003 + $this->epoch)))->shuffleArray($ids) : $ids;
            $this->orderEpoch = $this->epoch;
        }
        return $this->order;
    }

    private function nextEpoch(): void
    {
        $this->epoch++;
        $this->i = $this->off = $this->row = 0;
        $this->carry = null;
    }

    /** a packed row: [tokens, documents, positions] of $seqLen + 1 tokens, or null at the end of the epoch */
    private function packedRow(): ?array
    {
        $order = $this->order();
        $need = $this->seqLen + ($this->carry === null ? 1 : 0);
        $tok = $doc = $pos = [];
        if ($this->carry !== null) [$tok[], $doc[], $pos[]] = $this->carry;
        [$i, $off] = [$this->i, $this->off];
        while ($need > 0) {
            if ($i >= count($order)) return null;   /* (the tail: the epoch ends, the position stays for state()) */
            $d = $order[$i];
            $take = min($need, $this->tokens->length($d) - $off);
            if ($take > 0) {
                array_push($tok, ...$this->tokens->slice($d, $off, $take));
                array_push($doc, ...array_fill(0, $take, $d));
                array_push($pos, ...range($off, $off + $take - 1));
                $off += $take;
                $need -= $take;
            }
            if ($off >= $this->tokens->length($d)) { $i++; $off = 0; }
        }
        [$this->i, $this->off] = [$i, $off];
        $this->carry = [end($tok), end($doc), end($pos)];
        $this->row++;
        return [$tok, $doc, $pos];
    }

    /** one document as a row (its first $seqLen + 1 tokens, padded), or null at the end of the epoch */
    private function docRow(): ?array
    {
        $order = $this->order();
        if ($this->i >= count($order)) return null;
        $d = $order[$this->i++];
        $this->row++;
        $tok = $this->tokens->slice($d, 0, min($this->seqLen + 1, $this->tokens->length($d)));
        $len = count($tok);
        $pos = $len ? range(0, $len - 1) : [];
        for ($k = $len; $k < $this->seqLen + 1; $k++) { $tok[] = -1; $pos[] = $k; }   /* (padding: -1 marks it; make() writes $pad, the target IGNORE) */
        return [$tok, array_fill(0, $this->seqLen + 1, $d), $pos];
    }

    /** the tensors of a batch of rows */
    private function make(array $rows): Batch
    {
        $T = $this->seqLen;
        $in = $tg = $sg = $ps = [];
        $count = 0;
        foreach ($rows as [$tok, $doc, $pos]) {
            for ($k = 0; $k < $T; $k++) {
                $x = $tok[$k]; $y = $tok[$k + 1];
                $in[] = $x < 0 ? $this->pad : $x;
                $ignore = $y < 0 || ($this->documents && $doc[$k + 1] !== $doc[$k]);
                $tg[] = $ignore ? self::IGNORE : $y;
                if (!$ignore) $count++;
                $sg[] = $doc[$k];
                $ps[] = $pos[$k];
            }
        }
        $shape = $this->batch ? [$this->batch, $T] : [$T];
        $i64 = fn(array $v) => Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, $shape);
        $inputs = ['tokens' => $i64($in), 'targets' => $i64($tg)];
        if ($this->documents) $inputs += ['segments' => $i64($sg), 'positions' => $i64($ps)];
        return new Batch($inputs, $count);
    }
}
