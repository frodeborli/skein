# AGENTS.md: Skein for coding agents

Skein runs tensor programs from PHP. It has two packages:

- **`skein/ext-skein`** is the PHP extension `skein`. It contains libskein: the compiler, the runtime, placement over devices, dynamic
  batching and autodiff. The ggml backend runs on CUDA, Vulkan, Metal and the CPU. It needs the extension **`buffers`**
  (`frodeborli/ext-buffers`), which provides `Buffers\Tensor`, `Buffers\DType` and the devices. ext-buffers' C API only grows, so `skein`
  runs with the ext-buffers it was built against or any later one; an older one stops PHP at startup with "skein needs ext-buffers API n or later".
- **`skein/std`** is the PHP library on top of it: models (Llama, Qwen3.5, Gemma3, Stable Diffusion), tokenizers, safetensors/GGUF loading,
  a Generator with continuous batching, `nn` layers and training. Its namespaces are `Skein\models`, `Skein\nn`, `Skein\train` and so on.

Every example below is a complete program. `bindings/php/skein-std/tests/DocsTest.php` runs each one, with the model paths pointed at the
models of the test machine (and at small ones where any model will do). Paths such as `/models/Qwen3.5-0.8B` are Hugging Face model
directories (`config.json` and safetensors) or GGUF files.

| more | where |
|---|---|
| Install (PIE, Composer, from source) | [docs/install.md](docs/install.md) |
| The extension's API, every class and function | [bindings/php/skein.stub.php](bindings/php/skein.stub.php) (docblocks), [README-PHP.md](README-PHP.md) |
| skein/std's API | [bindings/php/skein-std/README.md](bindings/php/skein-std/README.md), the docblocks in `bindings/php/skein-std/src/` |
| What works, measured; open bugs | [STATUS.md](STATUS.md) |
| Words used in the docs (recipe, plan, placement, slot ...) | [docs/glossary.md](docs/glossary.md) |

## Setup

```sh
pie install frodeborli/ext-buffers && pie install skein/ext-skein     # builds libskein and ggml with the GPU toolkits it finds
composer require skein/std
php -d memory_limit=-1 app.php                                        # models need more than PHP's default 128M
```

Without PIE (a source build, `tools/build.sh`), load the extensions with `-d extension=buffers.so -d extension=skein.so` and point
`SKEIN_PLUGIN_PATH` at `libskein-backend-ggml.so`. Check what was found with `php -r 'print_r(Skein\backends());'`, for example
`['reference' => [...], 'ggml' => ['ggml-cuda:0', 'ggml-cpu:0']]`.

## Compute with tensors

```php
<?php
require 'vendor/autoload.php';
use Buffers\{Tensor, DType};
use Skein\{Input, MatMul, Softmax, Graph};

$x = new Input('x', DType::Float32, ['batch', 3]);                 // a named input; 'batch' is a symbolic dimension
$w = Tensor::fromArray([[1, 0], [0, 1], [1, 1]], DType::Float32);
$g = new Graph(['probs' => new Softmax(new MatMul($x, $w) * 2.0)]);
[$probs] = $g->compute(['x' => Tensor::fromArray([[1, 2, 3], [4, 5, 6]], DType::Float32)]);   // compiled once per shape, then reused
print_r($probs->toArray());                                         // a result on a GPU is read through a host copy, made once
```

Expressions build a program and nothing runs until `compute()`. `$g->compute()` runs on the default project, which runs a graph that
names no device on the best device found: the first GPU found (CUDA, ROCm, Vulkan, Metal ...), else ggml's CPU device, else the reference backend. `Skein\Project::default()->explain()` says which and
why. `new Skein\Project('ggml:ggml-cuda:0')` chooses the device and settings yourself (see Placement below).

## Load a model and generate text

```php
<?php
require 'vendor/autoload.php';
use Buffers\DType;

$dir   = '/models/Qwen3.5-0.8B';
$model = Skein\models\load($dir, DType::Float16);                  // safetensors directory or .gguf; Float32 by default
$tok   = Skein\tokenizers\load($dir);
$gen   = new Skein\models\Generator($model, maxLen: 1024);          // on the first ggml device; options: ['device' => 'ggml-cuda:0']
$ids   = [];
$chat  = Skein\chat\Template::fromModel($dir);                     // the model's chat template (GGUF metadata, chat_template.jinja, tokenizer_config.json)
$prompt = $tok->encode($chat->render([['role' => 'user', 'content' => 'Name three colours.']], addGenerationPrompt: true, vars: ['enable_thinking' => false]));
foreach ($gen->generate($prompt, 32, ['temperature' => 0.7, 'top_p' => 0.9, 'seed' => 1, 'stop' => [$tok->id('<|im_end|>')]]) as $id) $ids[] = $id;
echo $tok->decode($ids), "\n";                                      // decode the whole list: one token may be part of a UTF-8 character
```

`generate()` yields token ids. Sampling (`temperature`, `top_k`, `top_p`, `min_p`, `seed`) runs on the device on CUDA and in PHP elsewhere. Greedy decoding is
temperature 0, the default. A `seed` gives the same tokens on every run. With one sequence on CUDA the loop queues each step on the device
while the previous one computes.

## Many requests at once: fibers

The Generator batches the sequences that generate concurrently, at every step (continuous batching). Run each request in a Fiber and
let Skein suspend the fiber while the device works:

```php
<?php
require 'vendor/autoload.php';
use Buffers\DType;

$dir   = '/models/Qwen3.5-0.8B';
$model = Skein\models\load($dir, DType::Float16, slots: 4);         // up to 4 sequences in one batch
$tok   = Skein\tokenizers\load($dir);
$gen   = new Skein\models\Generator($model, maxLen: 512);
// waiting: the fiber gives its stream to the loop below; gathering: it gives null, and the loop resumes it after the others had a turn
Skein\setup_async(fn($stream) => Fiber::suspend($stream), fn() => Fiber::suspend(null));
$answers = $fibers = $waits = [];
foreach (['a colour', 'a fruit', 'a city', 'a planet'] as $i => $what) {
    $fibers[$i] = new Fiber(function () use ($gen, $tok, $what, $i, &$answers) {
        $ids = [];
        foreach ($gen->generate($tok->encode("<|im_start|>user\nName $what.<|im_end|>\n<|im_start|>assistant\n"), 12) as $id) $ids[] = $id;
        $answers[$i] = $tok->decode($ids);
    });
    $waits[$i] = $fibers[$i]->start();
}
while ($fibers) {
    foreach ($fibers as $i => $f) if ($f->isTerminated()) unset($fibers[$i], $waits[$i]);
    foreach (array_keys(array_filter($waits, fn($w) => $w === null)) as $i) $waits[$i] = $fibers[$i]->resume();   // gatherers first
    $ready = array_filter($waits, 'is_resource');
    if (!$ready) continue;
    $w = $e = null;
    stream_select($ready, $w, $e, 60);
    foreach (array_keys($ready) as $i) $waits[$i] = $fibers[$i]->resume();
}
Skein\reset_async();
ksort($answers);
print_r($answers);
```

With phasync the setup is one line, and phasync's scheduler does the loop:
`Skein\setup_async(fn($s) => phasync::readable($s), fn() => phasync::sleep(0.001));`.

The second closure is optional. It is called once before a call would start a partial batch on an idle device, and the device is held
while it runs, so the calls other fibers make meanwhile join that batch. Without it, the first request starts alone and the others join the
next step. A Generator whose slots are all taken makes a new `generate()` wait in its fiber for a free slot. Outside a fiber that is a
`LogicException`.

## Chat, tools and reasoning

`chat\Template` renders the conversation with the model's own template; `chat\OutputParser` splits what the model writes into the answer,
its reasoning and its tool calls, as the text arrives. The calls come out in the form the template takes back in the next turn.

```php
<?php
require 'vendor/autoload.php';
use Buffers\DType;
use Skein\chat\{OutputParser, Template};

$dir   = '/models/Qwen3.5-0.8B';
$tok   = Skein\tokenizers\load($dir);
$gen   = new Skein\models\Generator(Skein\models\load($dir, DType::Float16), maxLen: 2048);
$chat  = Template::fromModel($dir);                                // GGUF metadata, chat_template.jinja or tokenizer_config.json
$tools = [['type' => 'function', 'function' => ['name' => 'get_weather', 'description' => 'Current weather in a city',
    'parameters' => ['type' => 'object', 'properties' => ['city' => ['type' => 'string']], 'required' => ['city']]]]];
$msgs  = [['role' => 'user', 'content' => 'What is the weather in Oslo? Use the tool.']];
for ($turn = 0; $turn < 2; $turn++) {
    $text   = $chat->render($msgs, $tools, true, ['enable_thinking' => false]);
    $parser = OutputParser::forTemplate($chat, $text, $tools);       // formats from the template; whether the output starts in <think>
    $ids = []; $seen = ''; $reply = ['role' => 'assistant', 'content' => '', 'tool_calls' => []];
    $gen->reset();
    $end = $tok->id('<|im_end|>');
    foreach ($gen->generate($tok->encode($text), 300, ['stop' => [$end]]) as $id) {
        if ($id === $end) break;                                       // (the stop token is yielded too)
        $ids[] = $id;
        $all = $tok->decode($ids);                                     // events as the text arrives: content, reasoning, tool_call
        foreach ($parser->push(substr($all, strlen($seen))) as $e) $e['type'] === 'tool_call' ? $reply['tool_calls'][] = $e['call'] : ($e['type'] === 'content' ? $reply['content'] .= $e['text'] : null);
        $seen = $all;
    }
    foreach ($parser->finish() as $e) $e['type'] === 'tool_call' ? $reply['tool_calls'][] = $e['call'] : ($e['type'] === 'content' ? $reply['content'] .= $e['text'] : null);
    $msgs[] = $reply;
    if (!$reply['tool_calls']) break;
    foreach ($reply['tool_calls'] as $c) $msgs[] = ['role' => 'tool', 'content' => json_encode(['city' => $c['function']['arguments']['city'] ?? '', 'sky' => 'clear', 'celsius' => -3])];
}
echo trim(end($msgs)['content']), "\n";
```

`$parser->parse($wholeOutput)` gives `['content', 'reasoning', 'tool_calls']` at once. Formats: `<tool_call>` with Hermes JSON or Qwen's
`<function=...><parameter=...>` XML (parameters typed by the tools' JSON schemas), Gemma 4's `<|tool_call>call:...`, DeepSeek's
`<｜tool▁calls▁begin｜>`, Mistral's `[TOOL_CALLS]`, Llama 3's `<|python_tag|>` or bare JSON; reasoning in `<think>` or Gemma 4's
`<|channel>thought`. A block that does not parse (a call cut by the token limit) stays in the answer as text.

## Images in the prompt: Qwen3.5 vision

```php
<?php
require 'vendor/autoload.php';
use Buffers\DType;

$dir    = '/models/Qwen3.5-0.8B';                                 // a Qwen3.5 directory with its vision tower; or a GGUF with its mmproj file:
$model  = Skein\models\load($dir, DType::Float16);                 //   new QwenVision('mmproj.gguf', tokenizer: $tok) (Ollama's projector layer is one)
$tok    = Skein\tokenizers\load($dir);
$vision = new Skein\models\QwenVision($dir, maxPixels: 512 * 512); // the image resized as transformers' processor resizes it, within maxPixels
$gen    = new Skein\models\Generator($model, maxLen: 2048);
$image  = Skein\vision\Image::load('/images/circle.png');          // PNG, JPEG ... (ext-imagick or ext-gd; PNG also without them)
$prompt = $vision->prompt($tok->encode("<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>What is in the picture?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"), [$image]);
$ids = [];
foreach ($gen->generate($prompt, 24, ['stop' => [$tok->id('<|im_end|>')]]) as $id) $ids[] = $id;
echo $tok->decode($ids), "\n";
```

One `<|image_pad|>` per image, where the chat template puts it; `prompt()` expands it to the image's tokens and computes their three-dimensional
positions (M-RoPE). A later turn (another `generate()` without `reset()`, with or without images) continues the positions where transformers
puts them for the whole conversation. Not yet: video, slot pools (`slots:`) and `mtp` with images, other vision towers (Gemma 3, LLaVA, Pixtral).

## Embeddings

```php
<?php
require 'vendor/autoload.php';
use Buffers\DType;

$model = Skein\models\load('/models/Qwen3.5-0.8B', DType::Float32);
$e = $model->embed(42);                                            // the input embedding of token 42: [1, 1, hidden], read from the file
echo implode('x', $e->shape->toArray()), "\n";
$logits = $model->forward(4)->compute(['tokens' => Buffers\Tensor::fromArray([1, 2, 3, 4], DType::Int64)]);   // logits of every position
echo implode('x', $logits[0]->shape->toArray()), "\n";
```

There is no sentence-embedding model class yet: no pooled last hidden state, and no BERT-style encoders. See Gaps below.

## Images: Stable Diffusion

```php
<?php
require 'vendor/autoload.php';

$sd  = new Skein\models\StableDiffusion('/models/bk-sdm-tiny');     // a diffusers directory (SD 1.x family); runs on the best device found
$img = $sd->generate('a red apple on a wooden table', steps: 4, height: 128, width: 128, guidance: 7.5, seed: 1);
Skein\models\StableDiffusion::savePng($img, __DIR__ . '/apple.png');
echo filesize(__DIR__ . '/apple.png') > 0 ? "saved\n" : "empty\n";
```

`generate()` returns a host tensor `[3, height, width]` in -1 .. 1. `dtype: Buffers\DType::Float16` in the constructor holds the weights in Float16 (half the memory; on ggml-cuda also closer to the Float32 result under the default precision, and what its transformer kernels take). For PyTorch-fp16-like speed give the project the plugin option `f16_sums`: `new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0', 'f16_sums' => 'on'])` sums the transformer blocks' products in Float16 too (SDXL's UNet 305 ms to 257 ms a step at 1024 x 1024; a 20-step image stays 65 dB PSNR from the default's). It is not the default: the default keeps Float32 sums. Calls in fibers (with `setup_async`) batch their denoising steps.
Larger images and the default 25 steps take seconds on a GPU and minutes on a CPU (README-PHP.md: Models).

## Train and fine-tune

```php
<?php
require 'vendor/autoload.php';
use Skein\train\{AdamW, Schedule, Trainer};
use function Skein\text\next_token_batch;

$model = Skein\models\load('/models/SmolLM2-135M');                 // a safetensors directory: GGUF weights cannot be trained
$train = new Trainer($model,
    loss: fn($out, $batch) => new Skein\CrossEntropy($out['logits'], $batch['targets']),
    optimizer: new AdamW(lr: 1e-3, weightDecay: 1e-2, clipNorm: 1.0),
    schedule: Schedule::warmupCosine(lr: 1e-3, warmup: 2, steps: 10));
foreach ([[1, 5, 9, 12, 7, 3, 2], [4, 4, 8, 1, 6, 2, 9]] as $tokens) {
    $loss = $train->step(next_token_batch($tokens));                // one optimizer step: forward, gradients, update (returns once queued)
    echo 'loss ', $loss, "\n";                                       // a lazy Loss: reading it (->value, echo) waits for the step, as loss.item() does
}
$train->save(__DIR__ . '/ckpt');                                    // Trainer::resume(__DIR__ . '/ckpt', loss: ...) continues it
```

- LoRA: `new Skein\train\Lora($model->weights, ['q_proj', 'v_proj'], rank: 8, alpha: 16.0)`, then `$model->adapter = $lora`. The full
  program, with data loading, validation, checkpoints, resume and GGUF export, is
  `bindings/php/skein-std/examples/finetune_lora.php`.
- Your own networks: the `Skein\nn` layers (`Linear`, `Conv2d`, `LayerNorm`, `Embedding` ...) build Expressions, and `Trainer` takes an
  Expression or a Graph too (README-PHP.md: Gradients and training). `Skein\grad($y, [$w])` gives gradients directly.

## Placement and devices

```php
<?php
require 'vendor/autoload.php';
use Buffers\{Tensor, DType};
use Skein\{Graph, Input, MatMul};

foreach (Skein\devices() as $d) echo $d['backend'], ' ', $d['name'], ' ', round($d['memory_bytes'] / 2**30, 1), " GB\n";
$p = new Skein\Project('ggml:ggml-cuda:0=4G');                     // one device, at most 4 GB of it; '' = every device found
$g = new Graph(['y' => new MatMul(new Input('x', DType::Float32, [8, 64]), Tensor::fromArray(array_fill(0, 64, array_fill(0, 32, 0.5)), DType::Float32))]);
$p->compute($g, ['x' => Tensor::fromArray(array_fill(0, 8, array_fill(0, 64, 1.0)), DType::Float32)]);
echo $p->explain($g);                                               // where each part runs, memory, why; ->stats($g): plans and timings
```

- Devices strings: `'ggml:ggml-cuda:0'`, `'cuda:0=20G, vulkan:0=10G'` (a model is split across both), `'cpu:overflow'` (host memory for
  weights moved off a GPU). README-PHP.md: Backends and placement.
- Settings per project: `prefer: 'speed' | 'accuracy'`, `maxBatch`, `deterministic`, `matmulPrecision`. Under `prefer: 'accuracy'` and
  `deterministic` calls still coalesce: the composition of a batch is an input, and the same batch gives the same bits.
- Deterministic recipes are planned once and never again (no re-placement, no autoTune switching, a stable default device);
  `$p->plan($g)` records the plan with a fingerprint, `$p->replay($g, $record)` runs exactly that plan in another process. A missing
  device or another Skein or plugin build is an error unless `replan: true` (then a warning and a new plan). README-PHP.md: prefer and deterministic.
- A model loaded into a project: `Skein\models\load($dir, project: $p)`.
- `Skein\DoesNotFitException` means the graph does not fit the budgets. Its message says by how much.

## SkeinLang recipes

A recipe is a SkeinLang script whose value is a function. `Skein\lang\build()` turns it into Expressions without running anything:

```php
<?php
require 'vendor/autoload.php';
use Buffers\{Tensor, DType};
use Skein\Input;

$b = Skein\lang\build(__DIR__ . '/inline.skein', ['x' => new Input('x', DType::Float32, [2, 3]), 'w' => ['a' => Tensor::fromArray([[1, 0, 0], [0, 1, 0]], DType::Float32)]],
    'skein 1; (x: f32[n, d], w) => { y: x.linear(w["a"]), total: sum(x) }');
$x = Tensor::fromArray([[1, 2, 3], [4, 5, 6]], DType::Float32);
echo json_encode($b['outputs']['y']->compute(['x' => $x])->toArray()), ' ', $b['outputs']['total']->compute(['x' => $x])->toArray(), "\n";
```

The shipped model recipes are in `models/` (`models/llm/qwen3_5.skein`). `$model->withRecipe()` runs a Qwen3.5 model through its recipe
in the Generator, with the same tokens as the class. The language: [skeinlang/README.md](skeinlang/README.md).

## Debugging

```php
<?php
require 'vendor/autoload.php';
use Buffers\{Tensor, DType};
use Skein\{Graph, Input, Log, Sqrt};

$x = new Input('x', DType::Float32, [3]);
$g = new Graph(['y' => new Sqrt(Skein\tap(new Log($x), 'log_x'))]);  // tap(): a name for a value inside the graph
$in = ['x' => Tensor::fromArray([1.0, 0.5, 0.0], DType::Float32)];
print_r($g->findNonFinite($in));                                     // the first operation that made a NaN/Inf from finite operands
print_r($g->withTaps(['log_x'])->compute($in)[1]->toArray());        // a tapped value as one more output
```

- `Skein\eager('reference', $inputs)` runs one operation at a time on the reference backend, so `echo $expr` prints values.
  `Skein\eager(false)` turns it off.
- `$project->explain($graph)` and `$project->stats($graph)`: placement, memory, plans, timings and batching.
- `$graph->eager($inputs, fn($label, $op, $value) => ...)` sees every value as it is computed.
- A backend that refuses an operation says which one. `Skein\op_schema('name')` describes an operation.

## Traps

- **The reference backend runs only where named.** It is the definition of every operation, single-threaded and slow. Without a ggml
  or pjrt device it is what the default project uses (`explain()` says so); to compare against it, name it:
  `new Skein\Project(backend: 'reference')`. Results of the default project are on its device (often a GPU): see the next trap. A
  graph with an operation or dtype the chosen device's backend declines (Float64 on ggml) is placed: the declined parts run on the
  backend's CPU device or the reference backend, the rest stays on the device; `explain()` lists the move under Events.
- **Results stay on their device.** A result can live on a GPU (`$t->buffer->isHostAccessible()` is false). Reading it from PHP
  (`toArray()`, indexing, `toString()`) downloads it once into a host copy, which later reads reuse; a PHP write goes to the copy and is
  uploaded before the next run reads the tensor. A loop that reads a device result element by element is fast after the first read.
  It needs ext-buffers 0.2.0-beta2 (C API 4); with an older one the default project runs on the reference backend.
- **memory_limit.** Model weights are mapped, but the tokenizer and the plans live in PHP memory: use `-d memory_limit=-1`.
- **The first call compiles.** A new shape compiles a plan; later calls of that shape reuse it. Benchmark after a warm-up.
- **Async only in fibers.** Without `setup_async()` or outside a Fiber, `compute()` blocks. A `compute()` inside the readable or gather
  closure runs synchronously. `Skein\reset_async()` removes the setup. `Skein\set_waiter()` is deprecated: use `setup_async()`.
- **Chat templates are Jinja run in PHP.** `chat\Template` renders a model's template as transformers does (jinja2 with
  `trim_blocks`/`lstrip_blocks`, its `tojson`, Python's `str()` of values); a construct it does not know raises `chat\TemplateError`.
  Templates written in Go's template language (some Ollama models without a Jinja template in the GGUF) are not read.
- **Decode whole sequences.** A token can be part of a UTF-8 character, so `decode([$id])` alone may print a broken byte.
- **GGUF is inference only.** `trainable()` (and so `Trainer`) needs a safetensors directory.
- **Determinism and batching.** A deterministic recipe coalesces like any other; its bits depend on which calls shared the batch.
- **A recorded plan is tied to its builds.** replay() of a plan recorded with another Skein or plugin build fails (replan: true to re-plan).
- **ggml and random numbers.** Random numbers on ggml are drawn on the host when the graph reaches them (one wait per draw). The seed
  and offset must be below 2^31 there.

## Gaps (0.1.0-beta1)

- No pooled hidden-state or sentence-embedding API; no encoder models (BERT, CLIP's text encoder outside Stable Diffusion).
- Vision: Qwen3.5/3.6/3.8's image input only (QwenVision: safetensors or mmproj GGUF); no video, no other vision towers (Gemma 3, LLaVA, Pixtral). `models\load()` loads the text part of a multimodal checkpoint.
- Tokenizers: BPE (GPT-2 style, SentencePiece-BPE) only, no WordPiece or Unigram.
- Windows: not supported (PIE builds Linux and macOS).
- The ggml plugin uses ggml at one pinned llama.cpp commit (built by PIE); another ggml is untested.
- One sequence is not pipelined across several devices: the stages run one after another.
- The placement's stage estimate can jump by orders of magnitude depending on where the cuts fall (STATUS.md, open bug from round 96).
