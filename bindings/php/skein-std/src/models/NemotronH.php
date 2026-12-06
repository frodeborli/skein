<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\models;

use Buffers\DType;
use Skein\{Arange, Argmax, AttentionKv, BroadcastTo, Cast, CausalConv1d, Equal, Exp, Graph, Input, Less, MatMul, Maximum, Permute, Relu, Reshape, RmsNorm, SetRows, Silu, Slice, Softplus, Take, Topk, Where};

/**
 * Nemotron-H (NVIDIA; text): a stack of blocks, each `x + mixer(rms_norm(x))` with one of three mixers by the layer's head_count_kv and feed-forward length:
 *  - Mamba2 (head_count_kv 0, no feed-forward): in_proj gives z (inner), the convolved features xBC (inner + 2 * groups * state) and dt (heads); xBC goes through a
 *    causal depthwise convolution (bias, silu) and splits into x [heads, head dim], B and C [groups, state]; the state space recurrence per head
 *    S_t = exp(dt_t A) S_{t-1} + dt_t x_t B_t^T, y_t = S_t C_t + D x_t (dt = softplus(dt + bias), A < 0 per head, head h reads group h / (heads / groups)) is computed
 *    in its quadratic dual form over the T tokens of a run, y = (L o C B^T) (dt x) + the decayed incoming state read by C, with L the decays exp(cs_i - cs_j) of the
 *    cumulative sums of dt A (the state after the run likewise); then y * silu(z), a grouped RMS norm (weight [groups, inner / groups]) and out_proj;
 *  - attention (head_count_kv > 0): grouped query attention without rotary embeddings, no norms of queries and keys, scale 1 / sqrt(head dim);
 *  - feed-forward: up_proj, relu squared, down_proj.
 * No block has a post norm; the head is tied or its own.
 */
class NemotronH extends CausalLM
{
    protected function embeddingName(): string
    {
        return $this->prefix . 'embed_tokens.weight';
    }

    private function cfg(string $k, mixed $d = null): mixed { return $this->config[$k] ?? $d; }

    private function kind(int $l): string
    {
        if ($this->cfg('layer_kv_heads')[$l] > 0) return 'attention';
        return $this->cfg('layer_ff')[$l] > 0 ? 'mlp' : 'mamba';
    }

    private function convChannels(): int
    {
        return (int)$this->cfg('ssm_inner') + 2 * (int)$this->cfg('ssm_groups') * (int)$this->cfg('ssm_state');
    }

    public function stateSpec(int $maxLen): array
    {
        $spec = [];
        $d = (int)$this->cfg('head_dim');
        $heads = (int)$this->cfg('ssm_heads');
        for ($l = 0; $l < (int)$this->cfg('num_hidden_layers'); $l++) {
            switch ($this->kind($l)) {
                case 'attention':
                    $hk = (int)$this->cfg('layer_kv_heads')[$l];
                    $spec["k.$l"] = [$this->cacheDtype, $this->cacheShape($hk, $maxLen, $d)];
                    $spec["v.$l"] = [$this->cacheDtype, $this->cacheShape($hk, $maxLen, $d)];
                    break;
                case 'mamba':
                    $spec["conv.$l"] = [$this->dtype, [1, $this->convChannels(), (int)$this->cfg('ssm_conv_kernel') - 1]];
                    $spec["ssm.$l"] = [DType::Float32, [1, $heads, intdiv((int)$this->cfg('ssm_inner'), $heads), (int)$this->cfg('ssm_state')]];
                    break;
            }
        }
        return $spec;
    }

    public function decoder(int $maxLen, bool $embedInGraph = true, int $sampleK = 0, int $slots = 0): Graph
    {
        $eps = (float)$this->cfg('rms_norm_eps', 1e-5);
        $h = (int)$this->cfg('num_attention_heads');
        $hid = $this->hiddenSize();
        $nl = (int)$this->cfg('num_hidden_layers');
        $d = (int)$this->cfg('head_dim');
        $norm = fn($x, string $w) => new RmsNorm($x, $this->w($w), $eps, false);
        $position = new Input($slots ? 'positions' : 'position', DType::Int64, [$slots ? 'batch' : 1]);
        $slotsIn = $slots ? new Input('slots', DType::Int64, ['batch']) : null;
        if ($embedInGraph) {
            $token = new Input('tokens', DType::Int64, $slots ? ['batch', 'seq'] : ['seq']);
            if ($slots) {
                [$b, $t] = [$token->shape[0], $token->shape[1]];
                $x = $this->widen(new Take($this->weights->converted($this->embeddingName(), $this->weightDtype), $token, 0));
            } else {
                $b = 1; $t = $token->shape[0];
                $x = new Reshape($this->widen(new Take($this->weights->converted($this->embeddingName(), $this->weightDtype), $token, 0)), [1, $t, $hid]);
            }
        } else {
            $x = new Input('embeds', $this->dtype, [$slots ? 'batch' : 1, 'seq', $hid]);
            [$b, $t] = [$x->shape[0], $x->shape[1]];
        }
        $state = [];
        foreach ($this->stateSpec($maxLen) as $name => [$dt, $shape]) {
            if ($slots) $shape[0] = $slots;
            $state[$name] = new Input($name, $dt, $shape);
        }
        $idx = new Arange(0, $t);
        $causal = new Less(new Reshape($idx, [1, $t]), new Reshape($idx, [$t, 1]) + 1);   // [T, T]: true where column <= row
        $tri = new Cast($causal, DType::Float32);
        $out = [];
        for ($l = 0; $l < $nl; $l++) {
            $p = "layers.$l.";
            $n = $this->label($norm($x, $p . 'input_layernorm.weight'), $l, 'attn_norm');
            switch ($this->kind($l)) {
                case 'attention':
                    $hk = (int)$this->cfg('layer_kv_heads')[$l];
                    $q = $this->linear($n, $p . 'self_attn.q_proj');
                    $k = $this->linear($n, $p . 'self_attn.k_proj');
                    $v = $this->linear($n, $p . 'self_attn.v_proj');
                    $a = new AttentionKv($q, $this->toCache($k), $this->toCache($v), $state["k.$l"], $state["v.$l"], $position, $h, $hk, null, 0, $this->cacheLayout, $slotsIn);
                    [$out["out.k.$l"], $out["out.v.$l"]] = [$a->kCache, $a->vCache];
                    $mix = $this->linear($this->label($a, $l, 'attention'), $p . 'self_attn.o_proj');
                    break;
                case 'mlp':
                    $r = new Relu($this->linear($n, $p . 'mlp.up_proj'));
                    $mix = $this->linear($r * $r, $p . 'mlp.down_proj');
                    break;
                default:
                    [$mix, $conv, $ssm] = $this->mamba($l, $n, $state, $b, $t, $tri, $causal, $slotsIn, $position);
                    $out["out.conv.$l"] = $conv;
                    $out["out.ssm.$l"] = $ssm;
            }
            $x = $this->label($x + $mix, $l, 'out');
        }
        $x = new Take($x, new Reshape($t - 1, [1]), 1);
        $t = $b;
        $x = \Skein\tap($norm($x, 'norm.weight'), 'norm');
        $headName = $this->weights->has('lm_head.weight') ? 'lm_head.weight' : $this->embeddingName();
        $headW = $this->held($headName);
        $logits = \Skein\tap(new Cast(new Reshape(new MatMul($this->act($x, $headName), new Permute($headW, [1, 0])), [$t, $this->vocabSize()]), DType::Float32), 'logits');
        $extra = [];
        if ($sampleK > 0) $extra = ['top.values' => $top = new Topk($logits, $sampleK, -1), 'top.indices' => $top->indices];
        return $this->describe(new Graph(['logits' => $logits, 'next' => new Argmax($logits, -1)] + $extra + $out));
    }

    /** the Mamba2 mixer of layer $l over x [B, T, hidden]: [output, new conv state, new ssm state] */
    private function mamba(int $l, $x, array $state, $b, $t, $tri, $causal, $slotsIn, $position): array
    {
        $p = "layers.$l.mixer.";
        $inner = (int)$this->cfg('ssm_inner');
        $heads = (int)$this->cfg('ssm_heads');
        $groups = (int)$this->cfg('ssm_groups');
        $dState = (int)$this->cfg('ssm_state');
        $hd = intdiv($inner, $heads);   // head dimension P
        $cc = $this->convChannels();
        $f = DType::Float32;
        $zxbcdt = $this->linear($x, $p . 'in_proj');   // [B, T, inner + cc + heads]
        $z = new Slice($zxbcdt, [[null, null], [null, null], [0, $inner]]);
        $xbc = new Slice($zxbcdt, [[null, null], [null, null], [$inner, $inner + $cc]]);
        $dtRaw = new Slice($zxbcdt, [[null, null], [null, null], [$inner + $cc, $inner + $cc + $heads]]);
        $cs = $state["conv.$l"];
        $ss = $state["ssm.$l"];
        if ($slotsIn !== null) {   // the slots' rows of the pools; a row at position 0 starts from nothing
            $fresh = new Equal($position, 0);
            $cs = new Where(new Reshape($fresh, [$b, 1, 1]), 0.0, new Take($cs, $slotsIn, 0));
            $ss = new Where(new Reshape($fresh, [$b, 1, 1, 1]), 0.0, new Take($ss, $slotsIn, 0));
        }
        $conv = new CausalConv1d($xbc, $cs, $this->w($p . 'conv1d.weight'), false);
        $xbc = new Silu($conv + $this->w($p . 'conv1d.bias'));
        $newConv = $slotsIn !== null ? new SetRows($state["conv.$l"], $slotsIn, $conv->state) : $conv->state;
        $xs = new Cast(new Slice($xbc, [[null, null], [null, null], [0, $inner]]), $f);
        $B = new Cast(new Slice($xbc, [[null, null], [null, null], [$inner, $inner + $groups * $dState]]), $f);
        $C = new Cast(new Slice($xbc, [[null, null], [null, null], [$inner + $groups * $dState, $cc]]), $f);
        $dt = new Softplus(new Cast($dtRaw, $f) + $this->w($p . 'dt_bias'));   // [B, T, H]
        $A = new Reshape($this->w($p . 'A'), [1, 1, $heads]);
        $perHead = intdiv($heads, $groups);
        $toHeads = fn($e) => new Reshape(new BroadcastTo(new Reshape($e, [$b, $groups, 1, $t, $dState]), [$b, $groups, $perHead, $t, $dState]), [$b, $heads, $t, $dState]);
        $Bh = $toHeads(new Permute(new Reshape($B, [$b, $t, $groups, $dState]), [0, 2, 1, 3]));    // [B, H, T, N]
        $Ch = $toHeads(new Permute(new Reshape($C, [$b, $t, $groups, $dState]), [0, 2, 1, 3]));
        $xh = new Permute(new Reshape($xs, [$b, $t, $heads, $hd]), [0, 2, 1, 3]);                   // [B, H, T, P]
        $a = new Permute($dt * $A, [0, 2, 1]);                                                       // [B, H, T]: dt A
        $dtT = new Permute($dt, [0, 2, 1]);                                                          // [B, H, T]
        $cum = new MatMul($a, new Permute($tri, [1, 0]));                                            // [B, H, T]: the running sums over the tokens
        $diff = new Reshape($cum, [$b, $heads, $t, 1]) - new Reshape($cum, [$b, $heads, 1, $t]);     // [B, H, T, T]: cs_i - cs_j
        $L = new Where($causal, new Exp(new Where($causal, $diff, 0.0)), 0.0);
        $cb = new MatMul($Ch, new Permute($Bh, [0, 1, 3, 2]));                                       // [B, H, T, T]: C_i . B_j
        $xdt = $xh * new Reshape($dtT, [$b, $heads, $t, 1]);
        $y = new MatMul($L * $cb, $xdt);                                                             // [B, H, T, P]
        $y = $y + new MatMul($Ch, new Permute($ss, [0, 1, 3, 2])) * new Exp(new Reshape($cum, [$b, $heads, $t, 1]));   // the state read by C, decayed
        $last = new Take($cum, new Reshape($t - 1, [1]), 2);                                          // [B, H, 1]: the run's total decay
        $w = new Exp($last - $cum) * $dtT;                                                           // [B, H, T]: exp(cs_T - cs_j) dt_j
        $newSsm = $ss * new Reshape(new Exp($last), [$b, $heads, 1, 1]) + new MatMul(new Permute($xh * new Reshape($w, [$b, $heads, $t, 1]), [0, 1, 3, 2]), $Bh);   // [B, H, P, N]
        $newSsm = $slotsIn !== null ? new SetRows($state["ssm.$l"], $slotsIn, $newSsm) : $newSsm;
        $y = $y + $xh * new Reshape($this->w($p . 'D'), [1, $heads, 1, 1]);
        $y = new Reshape(new Permute($y, [0, 2, 1, 3]), [$b, $t, $inner]) * new Silu(new Cast($z, $f));
        $y = new Reshape($y, [$b, $t, $groups, intdiv($inner, $groups)]);
        $y = new RmsNorm($y, null, (float)$this->cfg('rms_norm_eps', 1e-5)) * $this->w($p . 'norm.weight');
        $y = new Cast(new Reshape($y, [$b, $t, $inner]), $this->dtype);
        return [$this->linear($y, $p . 'out_proj'), $newConv, $newSsm];
    }
}
