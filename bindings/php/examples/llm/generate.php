<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * Greedy text generation with a Hugging Face ONNX export of a Llama-style model (SmolLM2-135M-Instruct, "with past" export), KV cache included.
 *
 *   php generate.php <model.onnx> <tokenizer.json> "prompt" [--tokens=50] [--chat] [--backend=reference|ggml] [--device=ggml-cuda:0] [--ids] [--fixed]
 *                    [--devices='{"ggml:ggml-cuda:0": "664M", "ggml:ggml-vulkan:0": "580M"}'] (caps include the backend's own memory) [--placement=pipeline]
 *
 * The backend: ggml when its plugin is there (--device: a ggml device; the cache then stays in its memory), else the reference backend. The ONNX file
 * is imported by libskein (Skein\onnx\load()): no ONNX Runtime.
 *
 * The model is a node in a Buffers graph; the choice of the next token (an argmax) is written with Buffers primitives on top of its logits
 * and runs in the same graph, so only a single Int32 comes back per token, besides the new key/value tensors that are fed straight back in.
 */
require __DIR__ . '/Tokenizer.php';

use Buffers\{Buffer, DType, Tensor};
use Skein\Graph;
use Skein\{Cast, Reshape, Slice};

$args = array_slice($argv, 1);
$opts = ['tokens' => 50, 'chat' => false, 'ids' => false, 'backend' => null, 'cache' => 'shared', 'device' => null, 'fixed' => false, 'devices' => null, 'placement' => null];
$pos = [];
foreach ($args as $a) {
    if (preg_match('/^--(tokens|backend|cache|device|devices|placement)=(.*)$/s', $a, $m)) {
        $opts[$m[1]] = $m[2];
    } elseif ($a === '--chat' || $a === '--ids' || $a === '--fixed') {
        $opts[substr($a, 2)] = true;
    } else {
        $pos[] = $a;
    }
}
if (count($pos) < 3) {
    fwrite(STDERR, "usage: php generate.php <model.onnx> <tokenizer.json> \"prompt\" [--tokens=50] [--chat] [--backend=reference|ggml] [--device=ggml-cuda:0] [--ids]\n");
    exit(2);
}
[$modelPath, $tokenizerPath, $prompt] = $pos;
if ($opts['chat']) {
    $prompt = "<|im_start|>user\n$prompt<|im_end|>\n<|im_start|>assistant\n";
}

$tok = new Tokenizer($tokenizerPath);
$shared = $opts['cache'] === 'shared';
$model = Skein\onnx\load($modelPath, $shared ? ['kv_cache' => 'shared'] : []);
$opts['backend'] ??= isset(Skein\backends()['ggml']) ? 'ggml' : 'reference';
if ($opts['backend'] === 'ggml') $opts['device'] ??= Skein\backends()['ggml'][0];

// the cache tensors: every input called past_key_values.N.key|value has a present.N.key|value output
$layers = 0;
foreach ($model->inputs as $name => $_) {
    if (preg_match('/^past_key_values\.(\d+)\.key$/', $name, $m)) {
        $layers = \max($layers, (int)$m[1] + 1);
    }
}
$heads = $model->inputs['past_key_values.0.key']->shape[1];
$headDim = $model->inputs['past_key_values.0.key']->shape[3];
$vocab = $model->outputs['logits']->shape[2];

// next token = the first index of the largest logit of the last position, computed on top of the model's output
$last = new Reshape(new Slice($model->outputs['logits'], [[0, 1], [-1, null], [null, null]]), [$vocab]);
// topk(.., 1): the first index of the largest logit (the lower index wins ties, as argmax)
$outputs = ['next' => new Cast(new Reshape((new Skein\Topk($last, 1, 0))->indices, []), DType::Int32)];
for ($l = 0; $l < $layers; $l++) {
    foreach (['key', 'value'] as $kv) {
        $outputs["present.$l.$kv"] = $model->outputs["present.$l.$kv"];
    }
}
$step = new Graph($outputs);
// where the step runs is the Project's: "reference" runs the decompositions into primitives, slowly
if ($opts['backend'] === 'reference') {
    $project = new Skein\Project(backend: 'reference');
} elseif ($opts['devices'] !== null) {   // placement: stages on several targets (backend:device), split by the memory caps
    // bounds: one sequence, the prompt as the longest step, the cache as long as the generation (the planner plans memory for the maximum sizes)
    $longest = count($tok->encode($prompt)) + (int)$opts['tokens'];
    $step = $step->withDimensions(['batch_size' => 1, 'sequence_length' => [1, 1, $longest], 'past_sequence_length' => [1, $longest, $longest], 'total_sequence_length' => [1, $longest, $longest]]);
    $project = new Skein\Project(backend: 'auto', options: ['devices' => json_decode($opts['devices'], true, 8, JSON_THROW_ON_ERROR)] + ($opts['placement'] ? ['placement' => $opts['placement']] : []));
} else {
    $project = new Skein\Project(backend: $opts['backend'], options: $opts['device'] !== null ? ['device' => $opts['device']] : []);
}

/** A [1, n] Int64 tensor */
function ints(array $v): Tensor
{
    return Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [1, count($v)]);
}

$prompt_ids = $tok->encode($prompt);

// the KV cache: "shared" preallocates [1, heads, max, headDim] tensors once and every step writes its present.* outputs over the
// past_key_values.* inputs with computeInto() (GroupQueryAttention's shared buffer mode); "concat" feeds fresh tensors back each step
$past = [];
$cap = $shared ? count($prompt_ids) + (int)$opts['tokens'] : 0;
$kvType = $model->inputs['past_key_values.0.key']->dtype;   // Float32, or Float16 for a half precision export
$kvBytes = $kvType->byteSize();
$empty = (new Buffer(\max(4, $kvBytes * $heads * $cap * $headDim)))->view($kvType, [1, $heads, $cap, $headDim]);
$nextOut = (new Buffer(4))->view(DType::Int32, []);
// ggml: the cache (and the token) live in the device's memory between the steps; only the next token id is read back
$device = $opts['backend'] === 'ggml' && $opts['devices'] === null && $shared ? new Skein\ggml\Device($opts['device']) : null;
if ($opts['backend'] === 'ggml' && !$shared) {
    fwrite(STDERR, "ggml needs --cache=shared\n");
    exit(2);
}
if ($device) {
    $nextOut = $nextOut->to($device);
}
for ($l = 0; $l < $layers; $l++) {
    foreach (['key', 'value'] as $kv) {
        $past["past_key_values.$l.$kv"] = !$shared ? $empty : ($device
            ? (new Buffer($kvBytes * $heads * $cap * $headDim))->view($kvType, [1, $heads, $cap, $headDim])->to($device)
            : (new Buffer($kvBytes * $heads * $cap * $headDim))->view($kvType, [1, $heads, $cap, $headDim]));
    }
}
// --fixed: every step has the same shapes (one token, the attention mask at its final length): one plan for the whole generation
$fixed = $opts['fixed'];
if ($fixed && !$shared) {
    fwrite(STDERR, "fixed shapes need --cache=shared\n");
    exit(2);
}
if ($fixed) {
    $mask = array_fill(0, $cap, 0);
}
$generated = [];
$feed = $prompt_ids;
$total = 0;
$eos = 2;
$t0 = microtime(true);
$first = null;
for ($i = 0; $i < (int)$opts['tokens']; $i++) {
    $n = count($feed);
    if ($fixed) {
        foreach ($feed as $f) {
            $mask[$total] = 1;
            $fin = ['input_ids' => ints([$f]), 'attention_mask' => ints($mask), 'position_ids' => ints([$total])];
            $project->computeInto($step, ['next' => $nextOut] + array_combine(array_map(fn($k) => 'present.' . substr($k, 16), array_keys($past)), $past), $fin + $past);
            $total++;
        }
        $next = (int)$nextOut->to(Buffers\CpuDevice::get())->value;
        if ($first === null) {
            $first = microtime(true);
        }
        $generated[] = $next;
        $feed = [$next];
        if ($next === $eos) {
            break;
        }
        continue;
    }
    $inputs = ['input_ids' => ints($feed), 'attention_mask' => ints(array_fill(0, $total + $n, 1)), 'position_ids' => ints(range($total, $total + $n - 1))] + $past;
    if ($shared) {
        $project->computeInto($step, ['next' => $nextOut] + array_combine(array_map(fn($k) => 'present.' . substr($k, 16), array_keys($past)), $past), $inputs);
        $next = (int)($device ? $nextOut->to(Buffers\CpuDevice::get())->value : $nextOut->value);
    } else {
        $res = $project->compute($step, $inputs);
        $next = (int)$res[0]->value;
    }
    if ($first === null) {
        $first = microtime(true);
    }
    $total += $n;
    if (!$shared) {
        $r = 1;
        foreach (array_keys($past) as $name) {
            $past[$name] = $res[$r++];
        }
    }
    $generated[] = $next;
    $feed = [$next];
    if ($next === $eos) {
        break;
    }
}
$t1 = microtime(true);
if ($opts['devices'] !== null) {   // the plan, and what the hand-overs between the stages cost
    $pp = $project->placement($step);
    fwrite(STDERR, $pp['report']);
    fprintf(STDERR, "hand-overs: %.1f per step, %.1f KB, %.3f ms of %.2f ms per step\n", $pp['handover']['transfers_per_run'], $pp['handover']['bytes_per_run'] / 1024, $pp['handover']['ms_per_run'], $pp['handover']['run_ms']);
    foreach ($pp['ran'] ?? [] as $i => $r) {   // the stages as they ran: time per run (the first, compiling, included), and how the named operations ran there
        $named = array_count_values($r['named']);
        fprintf(STDERR, "  ran stage %d on %s: %.2f ms per run over %d runs after the first%s\n", $i, $r['target'], $r['ms_per_run'], $r['runs'], $named ? '; ' . implode(', ', array_map(fn($k, $v) => "$v x $k", array_keys($named), $named)) : '');
    }
}

if ($opts['ids']) {
    echo json_encode($generated), "\n";
} else {
    echo $prompt, $tok->decode($generated), "\n";
}
$n = count($generated);
fprintf(STDERR, "prompt %d tokens, generated %d tokens; first token %.0f ms, then %.1f tokens/s (%.1f tokens/s overall)\n",
    count($prompt_ids), $n, ($first - $t0) * 1000, $n > 1 ? ($n - 1) / ($t1 - $first) : 0, $n / ($t1 - $t0));
