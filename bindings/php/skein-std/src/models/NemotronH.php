<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\models;

use Buffers\DType;
use Skein\{Argmax, AttentionKv, BroadcastTo, Cast, CausalConv1d, Equal, Graph, Input, MatMul, Permute, Relu, Reshape, RmsNorm, SetRows, Sigmoid, Silu, Slice, SsmScan, Sum, Take, Topk, Where};

/**
 * Nemotron-H (NVIDIA; text): a stack of blocks, each `x + mixer(rms_norm(x))` with one of three mixers by the layer's head_count_kv and feed-forward length:
 *  - Mamba2 (head_count_kv 0, no feed-forward): in_proj gives z (inner), the convolved features xBC (inner + 2 * groups * state) and dt (heads); xBC goes through a
 *    causal depthwise convolution (bias, silu) and splits into x [heads, head dim], B and C [groups, state]; the state space recurrence per head
 *    S_t = exp(dt_t A) S_{t-1} + dt_t x_t B_t^T, y_t = S_t C_t + D x_t (dt = softplus(dt + bias), A < 0 per head, head h reads group h / (heads / groups)) is computed
 *    by the named operation ssm_scan (ggml's; its decomposition is the quadratic dual form over the T tokens of a run); then y * silu(z), a grouped RMS norm (weight [groups, inner / groups]) and out_proj;
 *  - attention (head_count_kv > 0): grouped query attention without rotary embeddings, no norms of queries and keys, scale 1 / sqrt(head dim);
 *  - feed-forward: up_proj, relu squared, down_proj;
 *  - mixture of experts (the 30B): a sigmoid router whose top num_experts_per_tok (picked by sigmoid + a bias, weighted by the sigmoid alone, renormalised and
 *    scaled) choose experts of up_proj, relu squared, down_proj (no gate), plus a shared expert of the same form.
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
        if ($this->cfg('layer_ff')[$l] > 0) return $this->cfg('num_experts', 0) > 0 ? 'moe' : 'mlp';
        return 'mamba';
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
        return $this->build($maxLen, $embedInGraph, $sampleK, $slots);
    }

    /** (compiler 4, item 1+4) the flat token batch: Llama::flatDecoder()'s inputs and results (no tpos: no layer rotates) */
    public function flatDecoder(int $maxLen, int $rows, int $pool, int $sampleK = 0): Graph
    {
        return $this->build($maxLen, true, $sampleK, $pool, $rows);
    }

    /** $slots > 0: the batch form over slot pools; $flat > 0: the flat token batch of $flat sequences over pools of $slots rows */
    private function build(int $maxLen, bool $embedInGraph, int $sampleK, int $slots, int $flat = 0): Graph
    {
        $eps = (float)$this->cfg('rms_norm_eps', 1e-5);
        $h = (int)$this->cfg('num_attention_heads');
        $hid = $this->hiddenSize();
        $nl = (int)$this->cfg('num_hidden_layers');
        $d = (int)$this->cfg('head_dim');
        $norm = fn($x, string $w) => new RmsNorm($x, $this->w($w), $eps, false);
        $position = new Input($slots ? 'positions' : 'position', DType::Int64, [$flat ?: ($slots ? 'batch' : 1)]);
        $slotsIn = $slots ? new Input('slots', DType::Int64, [$flat ?: 'batch']) : null;
        $startsIn = $flat ? new Input('starts', DType::Int64, [$flat + 1]) : null;
        if ($embedInGraph) {   // (the flat token batch: tokens [1, N], one row of every sequence's tokens)
            $token = new Input('tokens', DType::Int64, $flat ? [1, 'tokens'] : ($slots ? ['batch', 'seq'] : ['seq']));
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
                    $a = new AttentionKv($q, $this->toCache($k), $this->toCache($v), $state["k.$l"], $state["v.$l"], $position, $h, $hk, null, 0, $this->cacheLayout, $slotsIn, starts: $startsIn);
                    [$out["out.k.$l"], $out["out.v.$l"]] = [$a->kCache, $a->vCache];
                    $mix = $this->linear($this->label($a, $l, 'attention'), $p . 'self_attn.o_proj');
                    break;
                case 'mlp':
                    $r = new Relu($this->linear($n, $p . 'mlp.up_proj'));
                    $mix = $this->linear($r * $r, $p . 'mlp.down_proj');
                    break;
                case 'moe':
                    $mix = $this->moe($n, $p . 'mlp.', $b, $t);
                    break;
                default:
                    [$mix, $conv, $ssm] = $this->mamba($l, $n, $state, $b, $t, $slotsIn, $position, $startsIn, $flat);
                    $out["out.conv.$l"] = $conv;
                    $out["out.ssm.$l"] = $ssm;
            }
            $x = $this->label($x + $mix, $l, 'out');
        }
        if ($flat) {   // each sequence's last token: [R, hidden]
            $x = new Take(new Reshape($x, [$t, $hid]), new Input('last', DType::Int64, [$flat]), 0);
            $t = $flat;
        } else {
            $x = new Take($x, new Reshape($t - 1, [1]), 1);
            $t = $b;
        }
        $x = \Skein\tap($norm($x, 'norm.weight'), 'norm');
        $headName = $this->weights->has('lm_head.weight') ? 'lm_head.weight' : $this->embeddingName();
        $headW = $this->held($headName);
        $logits = \Skein\tap(new Cast(new Reshape(new MatMul($this->act($x, $headName), new Permute($headW, [1, 0])), [$t, $this->vocabSize()]), DType::Float32), 'logits');
        $extra = [];
        if ($sampleK > 0) $extra = ['top.values' => $top = new Topk($logits, $sampleK, -1), 'top.indices' => $top->indices];
        return $this->describe(new Graph(['logits' => $logits, 'next' => new Argmax($logits, -1)] + $extra + $out));
    }

    /** the Mamba2 mixer of layer $l over x [B, T, hidden]: [output, new conv state, new ssm state]; $starts: the flat token batch's ($flat sequences) */
    private function mamba(int $l, $x, array $state, $b, $t, $slotsIn, $position, ?Input $starts = null, int $flat = 0): array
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
            $cs = new Where(new Reshape($fresh, [$flat ?: $b, 1, 1]), 0.0, new Take($cs, $slotsIn, 0));
            $ss = new Where(new Reshape($fresh, [$flat ?: $b, 1, 1, 1]), 0.0, new Take($ss, $slotsIn, 0));
        }
        $conv = new CausalConv1d($xbc, $cs, $this->w($p . 'conv1d.weight'), false, $starts);
        $xbc = new Silu($conv + $this->w($p . 'conv1d.bias'));
        $newConv = $slotsIn !== null ? new SetRows($state["conv.$l"], $slotsIn, $conv->state) : $conv->state;
        $xs = new Cast(new Slice($xbc, [[null, null], [null, null], [0, $inner]]), $f);
        $B = new Cast(new Slice($xbc, [[null, null], [null, null], [$inner, $inner + $groups * $dState]]), $f);
        $C = new Cast(new Slice($xbc, [[null, null], [null, null], [$inner + $groups * $dState, $cc]]), $f);
        $scan = new SsmScan(new Reshape($xs, [$b, $t, $heads, $hd]), new Cast($dtRaw, $f) + $this->w($p . 'dt_bias'), new Reshape($this->w($p . 'A'), [$heads]),
            new Reshape($B, [$b, $t, $groups, $dState]), new Reshape($C, [$b, $t, $groups, $dState]), $ss, $starts);   // the recurrence (dt through softplus inside); y [B, T, H, P]
        $newSsm = $slotsIn !== null ? new SetRows($state["ssm.$l"], $slotsIn, $scan->state) : $scan->state;
        $y = $scan + new Reshape($xs, [$b, $t, $heads, $hd]) * new Reshape($this->w($p . 'D'), [1, 1, $heads, 1]);
        $y = new Reshape($y, [$b, $t, $inner]) * new Silu(new Cast($z, $f));
        $y = new Reshape($y, [$b, $t, $groups, intdiv($inner, $groups)]);
        $y = new RmsNorm($y, null, (float)$this->cfg('rms_norm_eps', 1e-5)) * $this->w($p . 'norm.weight');
        $y = new Cast(new Reshape($y, [$b, $t, $inner]), $this->dtype);
        return [$this->linear($y, $p . 'out_proj'), $newConv, $newSsm];
    }

    /** the experts of layer prefix $p over x [B, T, hidden]: the routed ones and the shared one */
    private function moe($x, string $p, $b, $t)
    {
        $c = $this->config;
        $k = (int)$c['num_experts_per_tok'];
        $hid = $this->hiddenSize();
        $probs = new Sigmoid(new Cast(new Reshape($this->linear($x, $p . 'gate'), [$b, $t, (int)$c['num_experts']]), DType::Float32));
        $bias = $this->w($p . 'exp_probs.bias');
        $top = new Topk($probs + $bias, $k, -1);   // chosen by the biased scores
        $idx = $top->indices;
        $w = $top - new Take($bias, $idx, 0);       // weighted by the sigmoid alone
        if ($c['expert_weights_norm'] ?? false) $w = $w / new Sum($w, -1, true);
        $w = $w * (float)($c['expert_weights_scale'] ?? 1.0);
        $idx = new Reshape($idx, [$b, -1]);
        $e = function (string $n) use ($p, $idx) {   // [B, T * k, out, in]: the chosen experts' rows of the stored tensor, then the compute dtype
            $name = $this->prefix . $p . "experts.$n.weight";
            return new Cast(new Take($this->weights->quantFormat($name) !== null || $this->weights->layout($name) !== null ? $this->weights->quantized($name) : $this->weights->get($name), $idx, 0), $this->dtype);
        };
        $xb = new Reshape(new BroadcastTo(new Reshape($x, [$b, $t, 1, $hid]), [$b, $t, $k, $hid]), [$b, -1, 1, $hid]);
        $a = fn($v, string $n) => $this->act($v, $this->prefix . $p . "experts.$n.weight");
        $r = new Relu(new MatMul($a($xb, 'up_proj'), new Permute($e('up_proj'), [0, 1, 3, 2])));
        $y = new MatMul($a($r * $r, 'down_proj'), new Permute($e('down_proj'), [0, 1, 3, 2]));
        $routed = new Sum(new Reshape($y, [$b, $t, $k, $hid]) * new Reshape(new Cast($w, $this->dtype), [$b, $t, $k, 1]), 2);
        $sh = new Relu($this->linear($x, $p . 'shared_experts.up_proj'));
        return $routed + $this->linear($sh * $sh, $p . 'shared_experts.down_proj');
    }
}
