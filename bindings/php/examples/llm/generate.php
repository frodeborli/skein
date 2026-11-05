<?php
/**
 * Greedy text generation with a Hugging Face ONNX export of a Llama-style model (SmolLM2-135M-Instruct, "with past" export), KV cache included.
 *
 *   php generate.php <model.onnx> <tokenizer.json> "prompt" [--tokens=50] [--chat] [--providers=cpu|cuda,cpu] [--backend=reference|onnxruntime|iree] [--target=cuda:0] [--ids]
 *                    [--devices='{"onnxruntime:cuda:0": "664M", "iree:iree-vulkan:0": "580M", "0": "iree:cpu"}'] (caps include the backend's own memory) [--placement=pipeline]
 *
 * The model is a node in a Buffers graph; the choice of the next token (an argmax) is written with Buffers primitives on top of its logits
 * and runs in the same graph, so only a single Int32 comes back per token, besides the new key/value tensors that are fed straight back in.
 */
require __DIR__ . '/Tokenizer.php';

use Buffers\{Buffer, DType, Tensor};
use Skein\Graph;
use function Skein\{arange, cast, equal, flip, max, reshape, slice, sub, where};

$args = array_slice($argv, 1);
$opts = ['tokens' => 50, 'chat' => false, 'providers' => 'cpu', 'ids' => false, 'backend' => null, 'threads' => null, 'cache' => 'shared', 'device' => 'cpu', 'graph' => false, 'fixed' => false, 'target' => null, 'devices' => null, 'placement' => null];
$pos = [];
foreach ($args as $a) {
    if (preg_match('/^--(tokens|providers|backend|threads|cache|device|target|devices|placement)=(.*)$/s', $a, $m)) {
        $opts[$m[1]] = $m[2];
    } elseif ($a === '--chat' || $a === '--ids' || $a === '--graph' || $a === '--fixed') {
        $opts[substr($a, 2)] = true;
    } else {
        $pos[] = $a;
    }
}
if (count($pos) < 3) {
    fwrite(STDERR, "usage: php generate.php <model.onnx> <tokenizer.json> \"prompt\" [--tokens=50] [--chat] [--providers=cpu|cuda,cpu] [--ids]\n");
    exit(2);
}
[$modelPath, $tokenizerPath, $prompt] = $pos;
if ($opts['chat']) {
    $prompt = "<|im_start|>user\n$prompt<|im_end|>\n<|im_start|>assistant\n";
}

$tok = new Tokenizer($tokenizerPath);
$shared = $opts['cache'] === 'shared';
$model = Skein\onnx\load($modelPath, ['cpu'], $shared ? ['kv_cache' => 'shared'] : []);
$backend = ['providers' => explode(',', $opts['providers'])] + ($opts['threads'] !== null ? ['threads' => (int)$opts['threads']] : []) + ($opts['graph'] ? ['cuda_graph' => true] : []);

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
$last = reshape(slice($model->outputs['logits'], [[0, 1], [-1, null], [null, null]]), [$vocab]);
// onnxruntime: topk(.., 1), the first index of the largest logit (the lower index wins ties, as argmax), one TopK kernel instead of reductions over the vocabulary.
// iree lowers topk to a sort of the whole vocabulary, whose CUDA kernel needs more shared memory than a GPU has (plugins/iree/NOTES.md): the reductions there
if (str_contains(($opts['backend'] ?? '') . ($opts['devices'] ?? ''), 'iree')) {
    $ids = arange(0, $vocab, 1, DType::Int32);
    $score = where(equal($last, max($last, axis: 0)), flip($ids), -1);   // vocab-1-index where the logit is the maximum
    $outputs = ['next' => sub($vocab - 1, max($score, axis: 0))];
} else {
    $outputs = ['next' => cast(reshape(Skein\topk($last, 1, 0)[1], []), DType::Int32)];
}
for ($l = 0; $l < $layers; $l++) {
    foreach (['key', 'value'] as $kv) {
        $outputs["present.$l.$kv"] = $model->outputs["present.$l.$kv"];
    }
}
$step = new Graph($outputs);
// the backend and its options belong to the Graph that is computed (load() returned another one): "reference" runs the decompositions into primitives, slowly
if ($opts['backend'] === 'reference') {
    $step = $step->withBackend('reference');
} elseif ($opts['devices'] !== null) {   // placement: stages on several targets (backend:device), split by the memory caps
    // bounds: one sequence, the prompt as the longest step, the cache as long as the generation (the planner plans memory for the maximum sizes)
    $longest = count($tok->encode($prompt)) + (int)$opts['tokens'];
    $step = $step->withDimensions(['batch_size' => 1, 'sequence_length' => [1, 1, $longest], 'past_sequence_length' => [1, $longest, $longest], 'total_sequence_length' => [1, $longest, $longest]]);
    $step = $step->withBackend($opts['backend'] ?? 'auto', ['devices' => json_decode($opts['devices'], true, 8, JSON_THROW_ON_ERROR)] + ($opts['placement'] ? ['placement' => $opts['placement']] : []));
} elseif ($opts['backend'] === 'iree') {   // --target: an IREE device (iree-cuda:0, iree-vulkan:0), default the host CPU
    $step = $step->withBackend('iree', $opts['target'] !== null ? ['target' => $opts['target']] : []);
} elseif ($opts['backend'] || $opts['threads'] !== null || $opts['providers'] !== 'cpu') {
    $step = $step->withBackend('onnxruntime', $backend);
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
// --device=cuda: the cache (and the token) live in GPU memory between the steps; only the next token id is read back
$device = match (true) {
    $opts['device'] === 'cuda' => new Skein\onnx\CudaDevice(0),
    str_starts_with($opts['device'], 'iree-') => new Skein\iree\Device($opts['device']),   // --device=iree-cuda:0, iree-vulkan:0: the cache stays in that device's memory
    default => null,
};
if ($device && !$shared) {
    fwrite(STDERR, "--device=cuda needs --cache=shared\n");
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
// --graph (with --device=cuda): ONNX Runtime captures the step once and replays it. That needs the same device addresses and shapes at every step: the cache and these three fixed tensors, written
// in place before each step; the attention mask has the final length with ones for the tokens so far, and the prompt goes through one token at a time
// --fixed (implied by --graph and by the iree backend): every step has the same shapes (one token, the attention mask at its final length), so a backend that
// compiles for static shapes (iree) compiles one module for the whole generation
$fixed = $opts['graph'] || $opts['fixed'] || $opts['backend'] === 'iree';
if ($fixed && !$shared) {
    fwrite(STDERR, "fixed shapes need --cache=shared\n");
    exit(2);
}
if ($fixed) {
    $mask = array_fill(0, $cap, 0);
}
if ($opts['graph']) {
    if (!$device) {
        fwrite(STDERR, "--graph needs --device=cuda\n");
        exit(2);
    }
    $gIds = (new Buffer(8))->view(DType::Int64, [1, 1])->to($device);
    $gPos = (new Buffer(8))->view(DType::Int64, [1, 1])->to($device);
    $gMask = (new Buffer(8 * $cap))->view(DType::Int64, [1, $cap])->to($device);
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
            if ($opts['graph']) {   // CUDA graph replay: the same device addresses at every step
                Skein\onnx\copy_into($gIds, ints([$f]));
                Skein\onnx\copy_into($gPos, ints([$total]));
                Skein\onnx\copy_into($gMask, ints($mask));
                $fin = ['input_ids' => $gIds, 'attention_mask' => $gMask, 'position_ids' => $gPos];
            } else {
                $fin = ['input_ids' => ints([$f]), 'attention_mask' => ints($mask), 'position_ids' => ints([$total])];
            }
            $step->computeInto(['next' => $nextOut] + array_combine(array_map(fn($k) => 'present.' . substr($k, 16), array_keys($past)), $past), $fin + $past);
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
        $step->computeInto(['next' => $nextOut] + array_combine(array_map(fn($k) => 'present.' . substr($k, 16), array_keys($past)), $past), $inputs);
        $next = (int)($device ? $nextOut->to(Buffers\CpuDevice::get())->value : $nextOut->value);
    } else {
        $res = $step->compute($inputs);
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
    $pp = $step->placement();
    fwrite(STDERR, $pp['report']);
    fprintf(STDERR, "hand-overs: %.1f per step, %.1f KB, %.3f ms of %.2f ms per step\n", $pp['handover']['transfers_per_run'], $pp['handover']['bytes_per_run'] / 1024, $pp['handover']['ms_per_run'], $pp['handover']['run_ms']);
}

if ($opts['ids']) {
    echo json_encode($generated), "\n";
} else {
    echo $prompt, $tok->decode($generated), "\n";
}
$n = count($generated);
fprintf(STDERR, "prompt %d tokens, generated %d tokens; first token %.0f ms, then %.1f tokens/s (%.1f tokens/s overall)\n",
    count($prompt_ids), $n, ($first - $t0) * 1000, $n > 1 ? ($n - 1) / ($t1 - $first) : 0, $n / ($t1 - $t0));
