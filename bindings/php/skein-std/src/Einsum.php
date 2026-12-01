<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/**
 * Einstein summation (numpy.einsum, torch.einsum) of one or more operands: "ij,jk->ik", "bhqd,bhkd->bhqk", "...ij,...jk->...ik", "ii->i" (a label
 * twice in one operand: its diagonal), "ii" (the trace). "..." stands for the leading axes an operand's labels do not name (right-aligned across
 * operands; size-1 axes broadcast, as in numpy). Without "->" the output is "..." and then the labels that occur once, in alphabetical order. Each
 * pair is a batched matmul (permute, reshape, matmul), operands from left to right; a label of one operand that is not in the output is summed
 * first, a diagonal is a product with the identity and a sum.
 */
final class Einsum extends Expression
{
    public function __construct(string $spec, Tensor|Expression ...$operands)
    {
        $spec = str_replace(' ', '', $spec);
        [$ins, $out] = str_contains($spec, '->') ? explode('->', $spec, 2) : [$spec, null];
        $ins = explode(',', $ins);
        if (count($ins) !== count($operands)) throw new \ValueError('Einsum: ' . count($ins) . ' operand specs, ' . count($operands) . ' operands');
        foreach ([...$ins, $out ?? ''] as $l) if (!preg_match('/^[a-zA-Z]*(\.\.\.)?[a-zA-Z]*$/', $l)) throw new \ValueError("Einsum: '$l' is not labels with at most one '...'");
        /* "...": the axes no label names, labelled '0', '1' ... (the leading ones of the longest; right-aligned) */
        $named = static fn(string $l) => strlen(str_replace('...', '', $l));
        $ne = 0;
        foreach ($ins as $k => $l) if (str_contains($l, '...')) $ne = \max($ne, $operands[$k]->ndim - $named($l));
        $ell = implode('', array_map(static fn($j) => chr(48 + $j), $ne ? range(0, $ne - 1) : []));
        foreach ($ins as $k => $l) {
            if (!str_contains($l, '...')) continue;
            $m = $operands[$k]->ndim - $named($l);
            if ($m < 0) throw new \ValueError("Einsum: '$l' names more axes than the operand's {$operands[$k]->ndim}");
            $ins[$k] = str_replace('...', substr($ell, $ne - $m), $l);
        }
        if ($out === null) {
            $cnt = count_chars(preg_replace('/[0-9]/', '', implode('', $ins)), 1);
            $out = $ell . implode('', array_map('chr', array_keys(array_filter($cnt, static fn($c) => $c === 1))));
        } else $out = str_replace('...', $ell, $out);
        if (count(array_unique(str_split($out))) !== strlen($out)) throw new \ValueError("Einsum: the output '$out' repeats a label");
        $size = [];
        foreach ($ins as $k => $l) {
            if (strlen($l) !== $operands[$k]->ndim) throw new \ValueError("Einsum: '$l' names " . strlen($l) . " axes of an operand of {$operands[$k]->ndim}");
            foreach (str_split($l) as $j => $c) {
                if ($l === '') break;
                $d = $operands[$k]->shape[$j];
                if (!isset($size[$c]) || $size[$c] === 1) $size[$c] = $d;
                elseif ($d !== 1 && $d !== $size[$c]) throw new \ValueError("Einsum: label $c has sizes {$size[$c]} and $d");
            }
        }
        foreach ($ins as $k => $l) {   /* size-1 axes broadcast; a repeated label: the diagonal of its two axes */
            $ls = $l === '' ? [] : str_split($l);
            $x = $operands[$k];
            $target = array_map(static fn($c) => $size[$c], $ls);
            if ($target !== $x->shape->toArray()) $x = new BroadcastTo($x, $target);
            while (count(array_unique($ls)) < count($ls)) {
                $j2 = array_key_first(array_diff_key($ls, array_unique($ls)));
                $j1 = array_search($ls[$j2], $ls, true);
                $nd = count($ls);
                $x = new Sum($x * new Cast(new Equal(new Iota($nd, $j1, $size[$ls[$j1]]), new Iota($nd, $j2, $size[$ls[$j1]])), $x->dtype), $j2);
                array_splice($ls, $j2, 1);
            }
            $operands[$k] = $x;
            $ins[$k] = implode('', $ls);
        }
        $labels = static fn(string $s) => $s === '' ? [] : str_split($s);
        /* sums away the labels of $x ($l) that are not in $keep: [Expression, labels left] */
        $reduce = static function (Tensor|Expression $x, array $l, array $keep): array {
            $axes = array_keys(array_filter($l, static fn($c) => !in_array($c, $keep, true)));
            return $axes ? [new Sum($x, $axes), array_values(array_intersect($l, $keep))] : [$x, $l];
        };
        $outL = $labels($out);
        [$acc, $al] = $reduce($operands[0], $labels($ins[0]), array_merge($outL, ...array_map($labels, array_slice($ins, 1))));
        for ($k = 1; $k < count($operands); $k++) {
            $later = array_merge($outL, ...array_map($labels, array_slice($ins, $k + 1)));
            [$b, $bl] = $reduce($operands[$k], $labels($ins[$k]), array_merge($later, $al));
            [$acc, $al] = $reduce($acc, $al, array_merge($later, $bl));
            $batch = array_values(array_filter($al, static fn($c) => in_array($c, $bl, true) && in_array($c, $later, true)));
            $con = array_values(array_filter($al, static fn($c) => in_array($c, $bl, true) && !in_array($c, $later, true)));
            $am = array_values(array_diff($al, $bl));
            $bn = array_values(array_diff($bl, $al));
            $p = static fn(array $ls) => array_product(array_map(static fn($c) => $size[$c], $ls));
            $A = new Reshape(new Permute($acc, array_map(static fn($c) => array_search($c, $al, true), [...$batch, ...$am, ...$con])), [$p($batch), $p($am), $p($con)]);
            $B = new Reshape(new Permute($b, array_map(static fn($c) => array_search($c, $bl, true), [...$batch, ...$con, ...$bn])), [$p($batch), $p($con), $p($bn)]);
            $al = [...$batch, ...$am, ...$bn];
            $acc = new Reshape(new MatMul($A, $B), array_map(static fn($c) => $size[$c], $al));
        }
        [$acc, $al] = $reduce($acc, $al, $outL);
        if (count($al) !== count($outL) || array_diff($outL, $al)) throw new \ValueError("Einsum: an output label is not in any operand");
        $perm = array_map(static fn($c) => array_search($c, $al, true), $outL);
        parent::__construct($perm === array_keys($perm) ? $acc + 0 : new Permute($acc, $perm));
    }
}
