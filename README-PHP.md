# Skein for PHP

Skein is a tensor compute library: a C++ core with a C ABI (libskein), backend plugins loaded at run time, and bindings. This document covers the PHP
binding (`ext-skein`, namespace `Skein\`) and the PHP model library on top of it (`skein-std`). Status: 0.1.0-beta1, Linux; macOS on Apple Silicon (Metal) with the gaps listed under Known gaps. [STATUS.md](STATUS.md) says in one page what works today, measured, and what is missing.

**Coding agents (and people in a hurry): start with [AGENTS.md](AGENTS.md)**, a task map of the PHP API (generate, batch with fibers,
images, training, placement, recipes, debugging), each task with a working program, and the known traps and gaps. Installing with PIE and
Composer: [docs/install.md](docs/install.md).

The design in four sentences:
- You build a lazy **expression graph** from a small set of **primitives**, plus a few **named operations** (attention, rms_norm, rope, ...).
- Every named operation is *defined* by a decomposition into primitives. A backend may run its own kernel for it, but only within the operation's stated
  numerical contract, so every operation means one thing on every backend.
- A graph can run on one backend, or be **placed** across several (backend, device) targets, for example ggml-cuda plus ggml-vulkan on one machine.
- Models, from safetensors, GGUF or ONNX, are built as ordinary expression graphs. Nothing is a black box that only one runtime can execute.

## Words

The words this document and the code use, in short ([docs/glossary.md](docs/glossary.md) has them all, with examples):

- **Everything you compute is an Expression**: an operation applied to Tensors, Inputs and other Expressions, not computed until asked
  (`compute()`, `getTensor()`). It has a readable `op` and `operands`.
- An **Input** is a named hole in an Expression, filled with numbers at compute time or with another Expression (`withInputs()`). Holes are
  objects: two Inputs of one name in one Expression are an error; sharing a hole is passing the same Input.
- A **Parameter** is a Tensor training may change (a weight), its own class: computing reads its value, training updates it. It is named
  by the property holding it (`conv1.weight`), as PyTorch names a state_dict.
- An **Operation** is one node: every operation has its own generated class (`Skein\MatMul`, `Skein\Add`, ... also the gradient, multi-result
  and control-flow ones), and a node Skein makes itself (a gradient, an ONNX import) is an object of that class too. `Operation` has no public
  constructor: you build a node with the class of its operation, `new MatMul($a, $b)`. A **Callback** runs PHP on the numbers on every compute.
  A **composite** (`Skein\Relu`, `Skein\LogSoftmax`, `Skein\nn\functional\Conv2d`) is a class of the library extending Expression that builds a
  chain of them in its constructor, short enough to read (docs/design/expressions.md). Whatever builds a recipe is a class; the functions that
  remain (`grad()`, `tap()`, `op_schema()`, `load()`, `seed()`, ...) build none.
- A **layer** is an Expression built with its own Parameters (`new Linear(8, 16)`: a hole `x`, Parameters weight and bias); there is no
  layer base class, `Linear` extends Expression. Layers are built on each other; a network is a class extending Expression that builds one,
  or a PHP function that returns one.
- A **Graph** is the runnable form: several named outputs compiled for devices (`new Graph(['logits' => $y, 'loss' => $loss])`). It reads the
  Parameters, it does not own them. Expressions and Graphs are **recipes**: they say what to compute, not where or how.
- A **Project** is the runtime: it runs recipes on its devices under its settings, and is the one place for both (which devices, how much
  memory, `prefer`, matmul precision, batching ...). `$graph->compute()` runs in the default project.
- The verbs: **create** Parameters, **build** Expressions, **compile** (automatic, once per shape), **compute** (every step or request).

## Install

With PIE and Composer (`pie install frodeborli/ext-buffers`, `pie install skein/ext-skein`, `composer require skein/std`): [docs/install.md](docs/install.md).
The rest of this section builds everything from a checkout instead.

From source, Linux (Debian 13; any distribution with PHP 8.3 or later) or macOS on Apple Silicon. ext-buffers (0.2.0-beta2), the extension and
skein-std build and pass their tests on PHP 8.3, 8.4 and 8.5; the commands below use 8.4. Three source trees sit side by side: libskein
(this repository), ext-buffers at the commit libskein is tested with, and llama.cpp at the commit the ggml plugin is tested with
(plugins/ggml/NOTES.md). The build writes everything to one directory, `build/` here; nothing is installed system-wide.

**1. Tools and PHP.** Debian 13 / Ubuntu 25.04 or later (as root, or with sudo):

```sh
apt-get install -y build-essential cmake git php8.4-cli php8.4-dev php8.4-mbstring php8.4-intl composer
```

macOS (Xcode Command Line Tools: `xcode-select --install`; Homebrew):

```sh
eval "$(/opt/homebrew/bin/brew shellenv)"        # Homebrew's setup, if this shell hasn't run it (ssh, cron: then autoconf isn't found)
brew install cmake autoconf automake libtool php composer
export PATH="$(brew --prefix php)/bin:$PATH"     # Homebrew's php, phpize and php-config first
```

Without installing packages (no admin rights, or a shared Homebrew): CMake from a Python venv and Composer's phar, in the directory of step 2:

```sh
python3 -m venv tools && tools/bin/pip install cmake
php -r "copy('https://getcomposer.org/installer', 'composer-setup.php');" && php composer-setup.php --install-dir=tools/bin --filename=composer
export PATH="$PWD/tools/bin:$PATH"
```

**2. The sources**, in one directory:

```sh
mkdir skein-src && cd skein-src
git clone https://github.com/frodeborli/skein.git libskein
git clone https://github.com/frodeborli/php-ext-buffers.git ext-buffers && git -C ext-buffers checkout 0.2.0-beta2
git clone https://github.com/ggml-org/llama.cpp.git && git -C llama.cpp checkout 29b52d398
```

**3. ggml**, from llama.cpp. CPU only:

```sh
cmake -S llama.cpp -B ggml-build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF -DGGML_BACKEND_DL=OFF
cmake --build ggml-build -j --target ggml
```

Add `-DGGML_CUDA=ON` (the CUDA toolkit) and/or `-DGGML_VULKAN=ON` (the Vulkan SDK, `glslc`) for those GPUs. On macOS add
`-DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF -DCMAKE_BUILD_RPATH=@loader_path` (Metal; ggml-cpu then sums
as on Linux).

A ggml with CUDA (or Vulkan) does not load on a machine without that GPU's driver (a container without `--gpus`: `libcuda.so.1` is missing), and
the plugin with it. To ship one package for GPU servers and laptops, also build ggml without the GPU backends (a second `ggml-build-cpu` with the CPU
flags above) and pass `-DSKEIN_GGML_FALLBACK_LIB_DIR=$PWD/ggml-build-cpu/bin` to step 4: it builds `libskein-fallback-ggml.so` beside the plugin,
which libskein loads, CPU only, when `libskein-backend-ggml.so` does not load.

**4. libskein, the ggml plugin, ext-buffers and ext-skein:**

```sh
BUFFERS_SRC=$PWD/ext-buffers CMAKE_ARGS="-DSKEIN_PLUGIN_GGML=ON -DGGML_LIB_DIR=$PWD/ggml-build/bin -DGGML_INCLUDE_DIR=$PWD/llama.cpp/ggml/include" \
    libskein/tools/build.sh $PWD/build
(cd libskein/bindings/php/skein-std && composer dump-autoload)     # skein-std's autoloader
```

`tools/build.sh` uses the `phpize` and `php-config` first on `PATH` (`PHP_BIN=<dir>` for another PHP). It ends with `built <dir>: ...`,
and prints the build log when a step fails.

**5. Run** a first training (a few seconds on the CPU):

```sh
export SKEIN_PLUGIN_PATH=$PWD/build/cmake/plugins/ggml/libskein-backend-ggml.so
php -d extension=$PWD/build/buffers/modules/buffers.so -d extension=$PWD/build/php/modules/skein.so libskein/bindings/php/skein-std/examples/train_classifier.php
php -d extension=$PWD/build/buffers/modules/buffers.so -d extension=$PWD/build/php/modules/skein.so libskein/bindings/php/skein-std/examples/train_cnn.php
```

## Setup

```sh
php -d extension=buffers.so -d extension=skein.so -d memory_limit=-1 app.php     # ext-buffers provides Buffers\Tensor, Buffers\DType, devices
export SKEIN_PLUGIN_PATH=/path/libskein-backend-ggml.so:/path/libskein-backend-pjrt.so   # plugins to load (or ini skein.plugins)
```

| Backend | Devices | Notes |
|---|---|---|
| `reference` | `cpu` | always present; the definition of every op; slow |
| `ggml` | `ggml-cuda:N`, `ggml-vulkan:N`, `ggml-cpu:0`, `ggml-metal:N` | llama.cpp's kernels; runs GGUF block formats directly |
| `pjrt` | `pjrt-cuda:N`, `pjrt-cpu:0` | XLA through a PJRT plugin (ini `skein.pjrt_plugin`); training; compiles per shape |

There are no onnxruntime or IREE plugins: ggml runs ONNX files (through libskein's importer), 4-bit AWQ checkpoints and speculative decoding, and pjrt does the training. The function for copying into a tensor is `Skein\copy_into()`.

Tensors in host memory count against PHP's `memory_limit` (default 128M): a real model's checkpoint copies some of its weights there (a misaligned file, a dtype converted on the host), so give model work `-d memory_limit=-1` or a limit above the model's size.

`Skein\backends()` lists backend => devices, and `Skein\devices()` lists the devices with their memory, physical id and host accessibility.

## Expressions and graphs

`Buffers\Tensor` (ext-buffers) is a concrete strided tensor on a device. `Skein\Expression` is a lazy, immutable computation. `Skein\Input` is a named
placeholder, whose dimensions may be symbolic (`null`, or a name).

Names used throughout, the same in every function:

- `axis` is an index into the shape (an int, negative counts from the end; `axes` where a function takes several, as numpy's). `dim` is a size: `LayerNorm($dim)`, `Embedding($num, $dim)`, `MultiheadAttention($dim, $heads)`. **PyTorch's `dim=` is our `axis=`.**
- Losses take `$input`, then `$target` (PyTorch's names and order): `new CrossEntropy($input, $target)`, `new MseLoss($input, $target)`. A class's constructor takes
  the arguments PyTorch's function takes, in its order.
- Saving takes the values first, then the path: `Skein\save($values, $path)`, `Skein\safetensors\save($tensors, $path)`, `Checkpoint::save($values, $path, $step, ...)`.
- `seqLen` is the tokens of a training or data row (`Loader($tokens, $seqLen)`, `CausalLM::forward($seqLen)`); `maxLen` is a context's capacity (`new Generator($model, $maxLen)`).
- Learning-rate schedules count `steps` and floor at `minLr`.
- `Skein\internal`, `Skein\nn\internal` and `Skein\models\internal` hold the library's own helpers: not API, they may change.

```php
use Buffers\{Tensor, DType};
use Skein\{MatMul, Softmax};

$x = new Skein\Input('x', DType::Float32, ['batch', 3]);
$w = Tensor::fromArray([[1, 0], [0, 1], [1, 1]], DType::Float32);
$y = new Softmax(new MatMul($x, $w) * 2.0);               // operators + - * / % ** & | ^ ~ << >> and unary - build expressions too; % is Fmod, truncated like PHP's; == is identity, and an Expression is truthy like any object
$r = $y->compute(['x' => Tensor::fromArray([[1, 2, 3], [4, 5, 6]], DType::Float32)]);

$g = new Skein\Graph(['y' => $y, 'logits' => new MatMul($x, $w)]);   // named outputs; shared nodes run once
[$y1, $l1] = $g->compute(['x' => $input]);
$g->computeInto(['y' => $existing], ['x' => $input]);     // write into existing tensors; a destination may alias an input (in-place state updates)

$p = new Skein\Project('ggml:ggml-cuda:0', prefer: 'accuracy');   // a runtime of your own: its devices and its settings
[$y2, $l2] = $p->compute($g, ['x' => $input]);             // the same recipe, run there
$call = $p->prepare($g, ['y' => $existing], ['x' => $input]);   // a computeInto() made once: its inputs and destinations handed over once
$input[0][0] = 7.0; $call->run();                           // run again, reading the inputs as they are now (a decode step: its token, its position)
```

`$g->compute()` and `$y->compute()` are `Project::default()->compute($g, ...)`: the default project, made on first use with every device
found and the default settings. It has no setters; a program that wants other devices or settings makes a Project of its own (below).
A graph that names no backend or device runs there on the best device found (0.1.0-beta1): the GPU with the most free memory (CUDA, ROCm,
Vulkan, Metal ...; one card reached through two backends counts once), else the CPU device of a backend other than the reference backend
(ggml's), else the reference backend. The reference backend runs only where it is named (`new Project(backend: 'reference')`,
`Project::default()->add($g, backend: 'reference')`) or when no other device is there; a graph or project that names a backend or devices
runs there. A graph the chosen device does not run all of (an operation or a dtype its backend declines, such as Float64 on ggml) is placed
over that device, its backend's CPU device and the reference backend, so only the declined parts move; if that fails it runs on the backend's
CPU device, and only then on the reference backend. `explain()` lists each such move with the operation that caused it (Events). `Project::default()->explain()` says
which device it chose and why. Results may therefore be on a GPU; PHP reads them as any Tensor (below). (Before 0.1.0-beta1 such a graph ran
on the reference backend.) With ext-buffers older than 0.2.0-beta2 (C API 3), PHP cannot read device results, and the default project keeps
to the reference backend.

**Execution**
- Results stay where they were computed; a computation that needs one elsewhere gets a copy (0.1.0-beta1): the reference backend reads a
  device tensor through a copy in host memory, and a run on one device reads another device's tensor through host memory (before, the whole
  run fell back to the reference backend). `Project::explain()` counts these copies ("Copies made to read inputs"). PHP reads a device
  result (`toArray()`, `$t[i]`, `toString()`, `foreach`) through a host copy that ext-buffers keeps (C API 4): downloaded once, on the first
  read; in a fiber with `setup_async()` the read waits through the readable closure for a deferred run that still writes the tensor. A
  PHP write goes to the copy and is uploaded before a run reads the tensor; `computeInto()` or `Skein\copy_into()` into the tensor makes
  the copy stale (the next read downloads again). `explain()` counts the downloads and uploads.
- Plans are cached by the structure of the graph (ops, attributes, dtypes, shapes), never by values. A step graph with fixed shapes compiles once and can be replayed.
- `withInputs()` substitutes inputs. `withDimensions(['batch' => [1, 8, 32]])` gives symbolic dimensions bounds (min, opt, max).

**Async**
- `Skein\setup_async(fn($stream) => ..., fn() => ...)` makes `compute()` inside a Fiber non-blocking on backends that can run asynchronously; the optional second closure is called once before a call would start a partial batch on an idle device, so that other fibers' calls join it `Skein\reset_async()` removes the setup (`Skein\set_waiter()` is the deprecated form without the second closure).
- The waiter suspends the Fiber until the job's stream is readable.
- pjrt and ggml run asynchronously; `Skein\data\Prefetch` uses this to make the next batch during a training step.
- Fibers may call `compute()` on one graph, on different graphs on one device, or drive one `Generator` each, at the same time. Each call is its own job:
  plans are shared and are safe to run concurrently (the backend serialises what must be serialised), and a call's results are its own. Without a waiter
  (or outside a Fiber) `compute()` blocks as before; a `compute()` inside the waiter itself always blocks.

**Dynamic batching** (on by default)
- A graph declares a batch axis by naming an input dimension `batch`: `new Input('x', DType::Float32, ['batch', 512])`. libskein follows that axis through
  the graph and checks that its rows never mix (a reduction, a reshape or a slice across the batch, an operation not known to keep rows apart are refused).
  `$project->stats($g)['batching']` says whether it is enabled, and if not, why.
- Concurrent `compute()` calls of fibers on such a graph are coalesced. The first starts at once; calls that arrive while it runs wait and then run as
  one batch (up to `max_batch` rows: by default measured, below), first come first served; each call gets its own rows back (or has them written into its destinations).
- Settings (the project's, below): `batching` (`'dynamic'` by default, or `'off'`), `maxBatch`, `maxBatchTokens`. `maxBatchTokens` caps the tokens of a coalesced run: a call's tokens are its rows times the sizes of
  its batched inputs' other symbolic dimensions (a sequence's T); 0 is no cap, the default outside a Generator. A row's numerics depend on the rows it ran with (a GEMM over 4 rows may sum in another order than over 1): batched results equal the
  solo run within the operations' contracts. A deterministic recipe coalesces too: the composition of a batch is one of its inputs, and the same batch
  gives the same bits.
- Version 1: calls with the same per-row shapes coalesce (no ragged packing). A call larger than `max_batch` runs in parts of at most `max_batch` rows
  (7 rows at `max_batch` 4: 4, then 3) whose results are joined, so the caller sees one result (a call that writes a slot pool too: each pass writes
  its rows' slots in place). This is the one-stage case of a pipeline (below). A run does not start while the calls of the run before have not taken their results: their callers' next calls join it. Backends that run asynchronously
  (pjrt, ggml: a worker thread of the plugin runs its runs in order) coalesce.

**Slot pools** (per-sequence state: KV caches, recurrent states)
- `new Skein\SetRows($pool, $slots, $rows)`: `$pool` [S, ...] with row `$slots[b]` replaced by `$rows[b]`. `new AttentionKv(..., slots: $slots)`: the caches
  are pools [S, Hk, MAX, D], the position is per row (Int64 [B]), and row b reads and writes the cache of slot `$slots[b]`. Both are named operations
  with decompositions (a `where` over the pool; a gather of the rows' caches, a per-row causal mask); ggml claims both (`ggml_set_rows` in place, flash
  attention per row over a view of its slot).
- The batch analysis knows a pool that the rows write per row: it may only be written further or be a result. Concurrent calls that bind the same pool and
  write it into the same destination coalesce; the composed run writes the pool once. The slots of one batch must be distinct (the caller's part).
  Runs that write a pool take turns even with batching off (a run writes the pool as a whole).
- `CausalLM::decoder($maxLen, $embedInGraph, $sampleK, slots: S)` is the batch form: `tokens` [batch, T], `positions` [batch], `slots` [batch], every
  state a pool of S rows (Qwen3_5 has it; a row at position 0 starts with zero recurrent states). `load($dir, slots: S)` (or `'auto'`: as
  many as fit next to the weights) makes the model's Generators serve S sequences: each `generate()` takes a free slot first come first served and holds it until
  its last token; while every slot is taken it waits through the waiter (`Skein\waiter()`, inside a Fiber). Concurrent `generate()` calls in fibers
  coalesce into batches of up to `max_batch` rows. A pool of no slot is `Skein\DoesNotFitException` at once. With slots the generator sets
  `max_batch_tokens` (unless given) from the device's memory left after the weights and the pools (`Generator::$maxBatchTokens`, at most 8,192), and
  feeds a prompt in chunks of at most that many tokens: a prefill of several prompts is several bounded runs, and the decode steps of the other
  sequences run between its chunks (calls of other per-row shapes do not coalesce: a chunk runs, then the steps that waited).
- Every model has the batch form: Qwen3_5, Llama (Llama 2/3, Qwen2/3, Mistral, Phi-3), Gemma3, Qwen3Moe (the chosen experts per row: [B, T * k]).
- The waiter with fibers: each fiber is marked while its own waiter runs (a compute() there blocks); the marks are a set, so fibers may leave their
  waiters in any order, so a server's calls keep coalescing (ggml/waiter_fibers.phpt).
- `bindings/php/examples/chat/server.php`: an OpenAI-style `/v1/completions` server on fibers over one such Generator (`load.php` is its load test).
  The 27B at 8 concurrent sequences: docs/benchmarks/qwen38-27b-3090.md.

**Settings: the Project**
The engine's settings are shared, not per call: one fiber cannot ask for `maxBatch` 4 while another asks for 2 on the same recipe. The project
that runs a recipe holds its settings, and every call of it there, from any fiber, runs under the same ones. `compute()` carries only what belongs
to the request: its inputs (later candidates: a deadline, cancellation, a sampling seed).
```php
$p = new Skein\Project('ggml:ggml-cuda:0', prefer: 'speed', maxBatch: 8);     // the settings of everything it runs
$p->add($g, name: 'encoder', rank: 'interactive', maxBatch: 4, maxBatchTokens: 2048, matmulPrecision: 'high');   // this recipe's own, over the project's
$p->add($g, stages: [1 => ['max_batch' => 2], 'ggml-cpu:0' => ['max_batch' => 16]]);   // a pipeline stage's own limits (by index or device)
$p->settings($g);   // ['max_batch' => ['value' => 4, 'source' => 'add()'], 'prefer' => ['value' => 'speed', 'source' => 'new Project()'], 'deterministic' => ['value' => false, 'source' => 'what prefer implies'], ...]
echo $p->explain($g);   // the same in words: "matmul_precision: high (from add())"
$model = Skein\models\load($dir, project: $p, name: 'chat', slots: 8, settings: ['maxBatch' => 8]);   // a model's: every graph it makes (plus slots and numerics)
```
- Where a setting comes from, in this order: an operation's own (a product's `new MatMul($a, $b, 'highest')`) > the recipe's `add()` > the
  Project's (`new Project(...)`) > what `prefer` implies. This is the one rule; `settings()` and `explain()` name the source of each value.
- The settings: `prefer`, `matmulPrecision`, `deterministic`, `fusedKernels`, `requireKernels`, `numerics`, `batching`, `maxBatch`,
  `maxBatchTokens`, and where a recipe runs: `devices`, `backend`, `options` (the backend's), `placement`; `add()` also takes `stages` and
  `runsPerRound`. In `settings()` they are snake_case (`max_batch`), as the C API and the checkpoints have them.
- `compute()` attaches a recipe by itself the first time (under its own name, rank `'normal'`); `add()` is only needed to name it, rank it or
  give it settings of its own. A second `add()` changes what it gives (a string setting of `''`, a stage setting of null, removes its own value:
  the project's applies again). `Project::default()` takes `add()` too: a recipe's settings there.
- `numerics` says what a graph's activation quantisations (a cast to Q8_1 that casts read back: llama.cpp's numerics) are: `'exact'` removes them,
  `'llama.cpp'` keeps them (bit for bit llama.cpp's products), `'mixed'` keeps them and lets the backend run each such product with whatever kernel
  is fastest for its weight type, shape and number of rows, whatever that kernel's contract (below), and `'auto'` is `'mixed'` on a device with
  integer products of quantised activations (ggml-cuda, ggml-cpu) under `prefer: 'speed'` and `'exact'` elsewhere; unset, they are as
  written. It resolves per device: each pipeline stage for its own; `add($g, stages: [0 => ['numerics' => 'exact']])` pins a stage's.
- A change applies from the recipe's next run: calls in flight finish under the old settings. The recipe then runs as a graph of its own with the
  new settings (planned again where they differ; `stats()` counts from there). A model's settings are given when it is loaded and do not change;
  a model with other numerics is `$model->withNumerics('llama.cpp')`.
- Two projects in one script each have their own settings, and so do two recipes in one project.

**Pipelines** (a batched graph placed over several devices)
A graph with a batch axis and `devices` (placement) runs its batched calls as a pipeline: each stage of the placement is a graph of its own on its
device, with its own coalescing queue and its own limits. A graph on one device is a pipeline of one stage: the same code path.
- A call travels as rows that keep their identity (the call, its row count, each row's place). A stage runs what it has in passes of at most its
  `max_batch` rows (and `max_batch_tokens`): 16 rows through a stage of `max_batch` 2 are 8 passes, each handed on to the next stage as soon as it is done.
  A call that fits a stage's limits whole is held there until all its rows have arrived and runs as one pass (16 rows after a stage of 2, into a stage
  of 32: one pass of 16); held rows are not in the stage's queue, so the stage runs other calls meanwhile. A stage's queue merges the rows of any calls,
  first come first served; the results come together only at the exit, in each caller's order.
- Per-stage limits are measured (round 103, no settings needed): `max_batch` is `'auto'` by default, and each queue (each stage, or the graph on
  one device) measures the time of its passes by their tokens and takes its rows a pass from that: 8 at first, doubled after a full pass that
  left calls waiting, until a pass of twice the rows measured less than 5% cheaper a token; `max_batch_tokens` bounds the tokens (a Generator
  with slots sets it per stage from the memory its device has left), and so does the backend's own `pass_rows`. A deterministic recipe keeps a
  fixed 8 (the batch composition is one of its inputs). Overrides, documented and never needed: `$p->add($g, stages: [index or device =>
  ['max_batch' => n, 'max_batch_tokens' => t]])`; a plain `maxBatch` (rows; 0 or unset: measured) applies to every stage. Results equal the
  unpipelined run whatever the limits.
- `$p->stats($g)['pipeline']['stages']` (and `['batching']` for a graph on one device): per stage its backend, device, passes and rows, and how
  it ran: `busy_share`, `gather_share` (held back by the gather rule below) and `idle_share` of the time since its first pass; `batch_rows`
  (passes by rows), `mean_rows`, `pass_ms` (the measured time of a pass by its tokens), `rows_a_pass` and `rows_a_pass_source` (`max_batch`,
  `pass_rows` or `measured`), `link_ms` and `link_share` (the time its runs spent copying inputs in and results out: host memory, or a remote
  device's network, as the backend counts it). `explain($g)` says the same per stage in words.
- A sequence has at most one step in flight (token n + 1 needs token n), so one sequence never overlaps itself across stages: the overlap comes from
  other sequences (and prompt chunks) filling the stages. A Generator over `devices` with slots holds each pool on the device of the stage that
  reads it; a sequence takes the same slot in every stage, so the slots are as many as the stage with the least room holds.
- The stages are planned for one row of one token (the decode step a pipeline is for) unless the graph has dimension bounds; hand-overs go through
  host memory. Calls that do not batch (batching off) run the stages one after another as before.
- What a stage never hands over: a Bool value or a Q8_1 activation (a stage that reads one of an earlier stage computes it again from its
  operands). A slot pool is read and written in one stage: no stage ends between its first read and its write (set_rows), and the write is
  planned with the layer that made its rows. A stage that would compute nothing a later stage reads (a lone weight cast) is dropped.
- A pipeline is never one synchronous barrier (round 103). As soon as a stage has handed its rows to the next one, it runs whatever is queued in
  front of it; each stage runs what has accumulated there, so a slow later stage runs bigger passes, and a decode round is not one pass per stage
  in lockstep: sequences flow through independently (each sequence's tokens stay in order: a sequence has one step in flight).
- **The gather rule** (each queue, when its device is free and it has rows to run): it runs them now, unless rows on their way are expected within
  about the time of this pass and waiting for them is cheaper a token. With `t(n) = a + b n` fitted to the passes it ran (least squares; from
  one size alone `b = 0`, a pass costing the same at any size), the `n` tokens
  queued, and the rows on their way in the order they are expected (`k` tokens of them due in `d`, the last of them): it waits when `d <= t(n)`
  and `(d + t(n + k)) / (n + k) < t(n) / n` for some such prefix, within the pass's limits, and is woken when they are due (a quarter of a pass
  late, they are no longer counted). What is on its way: the rows of a pass running in the stage before (due when that pass ends, by its measured
  time), what waits or is on its way there (one of its passes later), and calls whose callers have not come back yet (due after the stages they
  are still to go through and the callers' measured turnaround); those are waited for only when they are within a quarter of a pass, as further
  back they are the other group of a pipeline that keeps about one group in each stage (two stages of 100 ms, 32 callers: two groups of 16).
  The windows: rows from the stage before arrive within its pass, at most about one pass of this stage when it is the slower one, hence a full
  pass; callers of the same group come back within the host's time per step, far less than a pass, while the other group is about a pass
  away, hence a quarter (measured on the two-stage tests: a full pass merged the groups, a quarter keeps them apart and gathers each). Before anything is measured it waits for what is on its way, as before round
  103. The time it waits counts as the pass's cost (its device does nothing meanwhile), so it waits only for rows that are due soon and that a
  pass takes nearly for free (a decode step is memory-bound: its time hardly grows with its rows).
- Another machine's device: `SKEIN_GGML_RPC=host:port[,...]` (a ggml built with GGML_RPC, `ggml-rpc-server` on the other end) adds ggml devices
  `ggml-rpc:0`, ... that a placement or pipeline takes like local ones, e.g. `new Project('rpc://host:50052=600M, cuda:0=20G')` (`rpc://host:port`
  is the device of the server at that address).

**prefer and deterministic**
`prefer` is `'speed'` (the default), `'balance'` or `'accuracy'`: a soft choice among defined meanings, resolved per backend and device, which may
change in later versions as faster methods appear. Today it implies: Float32 matmul precision `'medium'` / `'high'` / `'highest'`; fused kernels
with a tolerance contract (cuDNN's and ggml's fused attention) under speed and balance, none under accuracy; deterministic only under accuracy;
a GGUF model's numerics `'auto'` resolve to `'mixed'` on ggml-cuda/cpu under speed and to `'exact'` otherwise (the resolved numerics are in
`stats()` and `placement()`, `"metadata"`); the Trainer's dtype is half precision under speed unless the device's Float32 products are 2.5 times
as fast (BFloat16 unless it runs under half of Float16's speed, else Float16 with a loss scaler; measured once per device, driver and Skein build), Float32 under
balance (TF32-class products) and accuracy. Each of these can be set on its own, over what prefer implies.
```php
$p = new Skein\Project(prefer: 'accuracy');              // 'highest' products, no fused kernels, deterministic
$p->compute($g, $in);                                     // one plan per resolved setting, each reused
$p->stats($g)['plans'][0]['policy'];                      // the resolved settings, e.g. {"prefer":"accuracy","matmul_precision":"highest",...}
```
`deterministic: true` makes a recipe's results repeat bit for bit, run after run, on the same machine and build. It costs speed, and only some
runs need it: comparing two training runs, reproducing a bug, sharing a seed and settings on one machine, and resuming exactly. Per backend
(measured): ggml run alone repeats bit-identically in practice, but this is not promised; rows in a dynamic batch depend on their batch partners
(the composition of a batch is an input: the same batch gives the same bits); the plugin's Q4_K product (marlin) sums in a run-dependent order unless deterministic; XLA (pjrt)
training under `'speed'` drifts run to run from about step 8 and is bit-identical with `deterministic: true`, at 10-14% of its tokens a second.
docs/design/project.md ("What prefer means") has the details. Because what `'speed'` implies may change, the resolved settings are recorded
(`stats()`, a `Checkpoint` of the training graph), and `Trainer::resume()` gives the training graph exactly those settings again (`add()`).

**A deterministic recipe's plan is fixed and recorded** (round 99). Under `deterministic` (or `prefer: 'accuracy'`) a recipe is planned once:
- where each part runs, the kernels (the backend's options, autoTune's conclusions among them, as they were at a Generator's first batch), the
  fusion and the stages of a placement stay as first made. Nothing plans it again: a project's budgets that change do not re-place it, a
  device that fails at run time is an error instead of a placement without it, and a Generator does not switch to a later `autoTune()`'s
  conclusions.
- its default device (a recipe that names none) is chosen by what is the same in every process: the GPU with the most memory, not the one
  with the most free memory.
- `$p->plan($recipe)` (after a run) gives the record: per program its backend and device, policy, options, budgets, stages with their steps,
  the kernels in effect (the backend's plan_info: ggml's resolved `mmq_from`, `q4k_mma_rows`, `quant_head`, `f16_sums`, the convolutions by
  kernel ...), the device profile the placement used, the batcher's policy, and the builds of Skein and of each plugin (their files hashed).
  Its `fingerprint` hashes all of it but the profiles: the same plan on the same hardware and builds has the same fingerprint, in any process.
- `$p->replay($recipe, $record)` (an array, its JSON, or a file of it) makes the recipe deterministic and plans each program from the record:
  its policy, options (so another tune cache or other plugin options given now change nothing), budgets, device profile and batcher policy;
  what comes out is checked against it. A record of another build of Skein or of a plugin, one without this program (another graph, other
  input shapes), one with a device that is not here, or one that does not come out the same is an error. `replan: true` (on `replay()`,
  `add()` or `new Project()`) makes these, and a device failing at run time, a warning and a new plan.
```php
$p = new Skein\Project('ggml:ggml-cuda:0, ggml:ggml-cpu:0', deterministic: true);
$p->compute($g, $in);
file_put_contents('plan.json', json_encode($p->plan($g)));   // later, in another process on the same machine:
$q = new Skein\Project('ggml:ggml-cuda:0, ggml:ggml-cpu:0');
$q->replay($g, 'plan.json');
$q->compute($g, $in);                                      // the same plan, the same bits; an error if it cannot be
```

**Matmul precision**
Float32 products default to `'medium'` (BFloat16 inputs, Float32 accumulation, as `torch.set_float32_matmul_precision('medium')`; on the measured
training runs within PyTorch's own bfloat16-autocast deviation). `'high'` is TF32-class, `'highest'` true Float32; set it per product
(`new MatMul($a, $b, 'highest')`), per recipe (`$p->add($g, matmulPrecision: 'highest')`) or per project (`new Project(matmulPrecision: 'highest')`).
Each level's bound, relative to S = the sum of |a b| of an output over its K products: `'medium'` (2^-7 + 2^-16 + K 2^-24) S (both operands may
be rounded to BFloat16), `'high'` (2^-10 + K 2^-24) S, `'highest'` K 2^-24 S (`op_schema('matmul')`; the tests check against it,
bindings/php/tests/matmul_bound.inc). A backend runs a product only at a level it meets. Convolutions and their gradients follow the same levels.
Training uses BFloat16 autocast by default: the `Trainer` computes a Float32 step at `'medium'` (products, convolutions and their gradients
with BFloat16 operands and Float32 sums where the device has fast BFloat16 products; the weights and the optimizer stay Float32). A device
without them computes 'medium' in Float32. `'high'` is the opt-out (no operand rounded below TF32): `settings: ['matmulPrecision' => 'high']`,
a project's `matmulPrecision`, or `prefer: 'accuracy'`. On a 3090 (round 13, batch 32): ResNet-50 176.8 images/s with autocast against 161.5
at 'high', ViT-B/16 217.5 against 178.1; the families' CNN converged within 1.2e-3 of the first loss of the Float32 run over 30 AdamW steps. Inference
keeps the default above. ggml measures each GPU's Float32 products (ggml-cuda: TF32, `'high'`; ggml-vulkan and ggml-metal: Float16-staged
above 8 rows) and meets the levels above them by emulation: `'highest'` on ggml-cuda as three TF32 products of split operands (3xTF32),
`'high'` and `'highest'` on ggml-vulkan and ggml-metal in parts of 8 rows; the placement counts the emulation's temporaries. ggml-cpu and the
reference are always Float32. (A Float32 model on CUDA under `prefer: 'accuracy'` agrees with the CPU as PyTorch's CUDA Float32 does.) Other dtypes are not affected.
The level applies to every Float32 product, wherever its operands became Float32: a BFloat16 or Float16 weight cast to Float32 in the graph
(`f32(w)` in a SkeinLang recipe, a widened checkpoint) multiplies at the asked level like a Float32 weight, even where a backend folds the cast
into the weight when it loads it (round 72: ggml had multiplied such a folded weight in Float16 at `'highest'`).
A model whose inputs carry a large offset (features of 100 + N(0, 1): BFloat16 keeps 8 bits of the 100) trains as badly at `'medium'` as under
bfloat16 autocast; such a model wants `'highest'`, or `prefer: 'accuracy'`.

### Primitives

| Group | Primitives |
|---|---|
| Shape | `Reshape`, `Permute`, `Transpose`, `Squeeze`, `Unsqueeze`, `BroadcastTo`, `Slice`, `Pad`, `Flip`, `UpdateSlice`, `Concat`, `Contiguous`, `ShapeOf` |
| Elementwise | `Neg`, `Exp`, `Log`, `Sqrt`, `Sin`, `Cos`, `Tanh`, `Erf`, `Sigmoid`, `Reciprocal`, `Add`, `Sub`, `Mul`, `Div`, `Pow`, `Maximum`, `Less`, `Equal`, `FloorDivide`, `Remainder` (floor), `Fmod` (truncated; PHP's `%`), `BitwiseAnd`/`Or`/`Xor`/`LeftShift`/`RightShift`, `Where`, `Cast` |
| Reductions | `Sum`, `Max`, `Prod` |
| Other | `MatMul`, `Take`, `ScatterAdd`, `Topk` (one node: the object is the values, `->indices` the Int64 positions), `Full`, `Arange` |

Each is a class in namespace `Skein` (`new Skein\Reshape($x, [2, 3])`), generated from the operation table (`bindings/php/ops.stub.php`), with the
constructor's arguments documented there. Semantics follow the Array API / NumPy conventions; the reference backend is fuzzed against NumPy. Scalars
broadcast. The classes are all there is to build a node with: `Operation` has no public constructor (`new Operation('matmul', ...)` is gone), and
`$e->withOperands([...])` gives the same operation, in its class, over other operands: what a tool that rewrites a recipe needs.

### Named operations

Each named operation is a class (`Skein\RmsNorm`, ...) and has a decomposition, which the reference backend runs and which every backend uses when it
does not claim the operation. The docblocks in `bindings/php/ops.stub.php` give the exact definitions. An operation of several results is its first
result and names every result as a property (`$kv = new AttentionKv(...); $kv->y, $kv->kCache, $kv->vCache`); `$kv->results` has them by name.

| Operation | Meaning |
|---|---|
| `RmsNorm($x, $w, $eps, $offset, $castBeforeScale)` | x · rsqrt(mean(x²) + eps) · w; statistics in Float32 |
| `LayerNorm($x, $w, $b, $eps)` | layer normalisation over the last axis |
| `Softmax($x, $axis)` | in Float32, the result in x's dtype |
| `Silu`, `Gelu($x, $approximate)`, `Softplus` | activations |
| `Rope($x, $positions, $theta, $rotaryDim, $interleaved, $scaling)` | rotary embedding at integer positions; `$scaling`: `freq_factors` (Llama 3 rope_freqs, LongRoPE factors), `attn_factor`. Kernels may compute the angles themselves: within 1e-6·(1+position)·max\|x\| |
| `RopeTables($x, $cos, $sin, $rotaryDim, $interleaved)` | rotary embedding from your own cos/sin tables (custom position schemes) |
| `Attention($q, $k, $v, $masked, $scale, $causal)` | softmax(q kᵀ · scale) v with grouped heads; `$masked` Bool, true where a query may not look at a key (PyTorch's boolean attn_mask) |
| `AttentionKv($q, $k, $v, $kCache, $vCache, $position, $heads, $kvHeads, $scale, $window)` | causal attention over a KV cache, the cache write included; results `->y`, `->kCache`, `->vCache`; `$window` = sliding window |
| `GatedDeltaRule(...)` | linear-attention recurrence (Qwen3.5/3.6); results `->o`, `->state` |
| `CausalConv1d($x, $state, $w, $silu)` | short causal depthwise convolution with state |
| `MatMulNbits($x, $b, $scales, $zeros, $n, $k, $block)` | 4-bit weight product (AWQ / ONNX MatMulNBits) |
| `Quantized($bytes, $format, $shape)` | a GGUF block-quantised tensor (q4_0, q4_1, q5_0, q8_0, q4_k, q5_k, q6_k) over its raw bytes, zero-copy, and the class of every such tensor Skein makes; `Cast` dequantises it bit-exactly as llama.cpp does |
| `Cast($x, 'q8_1')` | llama.cpp's activation quantisation, bit-exact |
| `quantize_blocks($x, 'q8_0' \| 'q4_k')` | a host Float32 tensor's GGUF blocks as bytes (a UInt8 tensor), bit-exact with llama-quantize (no importance matrix); `Quantized` reads them back |
| `dequantize_blocks($blocks, $format, $shape)` | GGUF blocks (any format `Quantized` reads) back to a host Float32 tensor without a graph: the values of `new Cast(new Quantized(...), DType::Float32)` (`Weights::rows()` of a quantised embedding table, one token a step) |

`quantize_blocks()`, `dequantize_blocks()` and the other functions listed under "Functions that remain" below build no recipe, so they are functions.

**Exactness and tolerances**
- Exact operations are bit-identical across backends.
- Operations whose fast kernels legitimately reorder floating-point sums carry a stated tolerance. For example, attention allows 1e-3 relative, and products of Q8_1 activations allow relative 1e-3 of the largest result.
- `Skein\op_schema('attention')` returns an operation's schema: operands, attributes, outputs, and its numerical contract (`"exact"` or the tolerance a kernel must keep).

**Verifying which kernels ran**
- `new Project(requireKernels: true)` (or `add($g, requireKernels: true)`) makes it an error when a named operation would fall back to its decomposition instead of a kernel.
- `$project->placement($g)` reports which operations ran as kernels and which were decomposed.

### Classes, and the functions that remain

Whatever builds a recipe is a class: `new Skein\MatMul($a, $b)`, `new Skein\Relu($x)`, `new Skein\LogSoftmax($x, axis: -1)`,
`new Skein\nn\functional\Conv2d($x, $w, $b, stride: 2)`. There are no functions beside them (`Skein\matmul()`, `relu()`, `scan()` ... are gone). Three
kinds of class:

- **Operations**: the extension's generated classes, one per operation, extending the sealed `Skein\Operation`. Every node Skein makes, a gradient
  or an ONNX import included, is an object of its class, so `$e instanceof Skein\MatMul` tells what a node is wherever it came from.
- **Composites** (skein-std): classes extending `Expression` whose constructor chains other classes: `Relu` is `Maximum` of its input and 0,
  `LogSoftmax` is `s - log(sum(exp(s)))` over `Max`, `Exp`, `Sum` and `Log`. They are meant to be read: open the file to see what the operation means. Those that PyTorch has
  in `torch.nn.functional` (`Affine`, `Conv2d`, `MaxPool2d`, `BatchNorm`, `MseLoss`, `TransformerBlock` ...) are in the namespace `Skein\nn\functional`; the
  layers (`Skein\nn\Conv2d`) own Parameters and are another thing.
- **Multi-result classes**: the object is the first result, and its properties name every result, the first included: `$qr = new Qr($a); $qr->q, $qr->r`;
  `$s = new Scan(...); $s->carries, $s->values` (a Scan is its first stacked value, or its first carry when the body stacks none); `Svd` (`u`, `s`, `vh`), `Eigh`, `Sort` (`values`, `indices`), `Lu` (`p`, `l`, `u`), `LuFactor` (`l`, `u`, `perm`, `sign`), `Slogdet`, `AddRmsNorm`
  (`norm`, `sum`), `RopeCosSin`, `Fft` and the others (`real`, `imag`), `BatchNorm` (`y`, `mean`, `var`), `Lstm` (`y`, `h`, `c`), `Gru`, `LstmCell`,
  `Checkpoint` (`carries`). Every Operation also has `$results`, all of them by name.

What stays a function builds no recipe: `grad()` (a transformation of a recipe, like `withInputs()`; the nodes it makes have classes), `tap()` (labels a
node), `eager()`, `op_schema()`, `load()`, `save()`, `copy_into()`, `tensors_info()`, `quantize_blocks()`, `dequantize_blocks()`, `backends()`, `devices()`,
`devices_fingerprint()`, `setup_async()`, `reset_async()`, `waiter()`, `onnx\load()`, `onnx\save()`; in skein-std `seed()`, the starting values of `Skein\nn\init`, and
the loaders and tools (`data\`, `text\`, `train\`, `models\`, `gguf\`, `safetensors\`, `tokenizers\`, `nn\parameters()`, `nn\state_dict()`,
`nn\load_state_dict()`). A function's own helpers that build recipes are in the `internal` namespaces and are not API.

### Results whose size depends on the values

`Nonzero`, `Unique`, `MaskedSelect` and `x[mask]` (an Expression indexed by a Bool tensor) give as many results as the values say. Skein compiles
a graph for its shapes, as JAX does, so it decides that size when the graph is built (widen round 15):

- **Exact, where the size can be known now.** Without `size:`, the operand that decides the size (`Nonzero`'s and `Unique`'s input, the mask of
  `MaskedSelect`) must be known when the expression is built: no `Input`, `Parameter`, random draw or callback under it. It is computed then, once,
  and the result has exactly the size torch's has. Otherwise the constructor throws a `ValueError` that asks for `size:`: the size is never guessed.
  (`MaskedSelect`'s `$x` may be anything: only the mask decides the size, so gradients flow to `$x` as torch's do.)
- **Bounded, inside graphs.** With `size: n` (jax.numpy's `size=`) the result has n rows whatever the values. `->count` (Int64, 0-d) is how many
  are valid; the rows after it are `fill:` (0 by default; `Unique`'s counts there are 0). **Overflow truncates:** when the true count exceeds n, the
  result holds the first n (in torch's order) and nothing is raised; `->count` is still the true count, so `$r->count > n` is how the caller
  sees it. This form runs on every backend, in a compiled step, a
  pipeline or a Scan.
- `x[mask] = v`: Expressions are immutable, so the new value is `new MaskedScatter($x, $mask, $v)` (torch's `masked_scatter`: the selected
  positions take v's elements in order); its shape is x's, so it needs no size. For a scalar v it is `new Where($mask, v, $x)`.

```php
use Skein\{Nonzero, Unique, MaskedSelect, MaskedScatter, Input, Graph, Greater};
use Buffers\{Tensor, DType};
$x = Tensor::fromArray([[0, 1.5, 0], [2, 0, 3]], DType::Float32);
(new Nonzero($x))->compute();                    // [[0, 1], [1, 0], [1, 2]]: counted now, exact
$e = new Skein\Mul($x, 2.0);                     // an Expression ($x * 2.0 of a Buffers\Tensor is ext-buffers' eager product)
$e[new Greater($x, 1.0)];                        // x[mask], a MaskedSelect: [3, 4, 6]
$u = new Unique(Tensor::fromArray([3, 1, 3], DType::Float32));   // ->values [1, 3], ->inverse [1, 0, 1], ->counts [1, 2]
$in = new Input('x', DType::Float32, [6]);
$nz = new Nonzero($in, size: 4, fill: -1);       // in a graph: 4 rows; $nz->count says how many are valid
[$idx, $n] = (new Graph(['i' => $nz, 'n' => $nz->count]))->compute(['x' => Tensor::fromArray([0, 2, 0, 5, 1, 0], DType::Float32)]);   // [[1], [3], [4], [-1]], 3
$y = new MaskedScatter($x, new Greater($x, 1.0), Tensor::fromArray([7, 8, 9], DType::Float32));   // x[x > 1] = [7, 8, 9]: [[0, 7, 0], [8, 0, 9]]
```

Gradients follow torch: `MaskedSelect` and `x[mask]` pass theirs to the selected elements, `MaskedScatter` to `$x` where it is not written and to
`$v`'s elements written; `Nonzero` is integers. torch has no gradient for `unique`; `Unique`'s values pass theirs to the first element of each
value. Every backend runs them (integer parts on ggml as its integer rules allow: README "Known gaps" and docs/coverage.md).

### Complex numbers

`Complex64` and `Complex128` (Float32 and Float64 parts) are tensor dtypes (widen round 15). Build them with `new Complex($re, $im)` (torch.complex)
or from bytes (`Buffer::fromString(pack('g*', re0, im0, re1, im1))->view(DType::Complex64, [2])`: ext-buffers' `fromArray()` takes no complex
values); read them as `[re, im]` pairs (`toArray()`) or as parts: `Real`, `Imag`, `Conj`, `Abs` (the magnitude), `Angle`, `ViewAsReal`,
`ViewAsComplex`. `+ - * / **`, `Neg`, `Exp`, `Log`, `Sqrt`, `Sin`, `Cos`, `Reciprocal`, `Sum`, `MatMul` and `Where` take them; `%`, comparisons,
`Max` and the bitwise operators do not (no order). The Fourier transforms take a complex tensor and give one: `new Fft($z)` is complex, with
`->real`, `->imag` and `->complex`; of real parts (`new Fft($re, $im)`) the object is the real part as before, and `->complex` the whole.

Gradients follow torch's convention for complex values: for a real loss L of z = x + iy, the gradient is dL/dx + i dL/dy (the conjugate Wirtinger
derivative); a holomorphic f passes `g * conj(f'(z))`, `Real` passes `g + 0i`, `Imag` `0 + gi`, and `Complex($re, $im)` gives `real(g)` and `imag(g)`
to its parts. The reference backend computes complex values; ggml has no complex numbers, so a project over a ggml device and `reference:cpu` runs
the complex steps there (a graph on ggml alone is refused, naming the dtype), and pjrt's translation has none yet (docs/coverage.md).

## Gradients and training

`Skein\grad($y, $wrt, $seed = null)` is reverse-mode automatic differentiation in the core (`sk_grad()` in the C API). It returns, for each value of `$wrt` (Inputs, Tensors or intermediate Expressions; the keys are kept), the gradient of `$y` as an ordinary Expression over the same inputs. The result runs on any backend like any other graph. `grad()` is a function because it transforms a recipe, as `withInputs()` does, and builds no node of its own: the nodes it makes are objects of the operations' classes (`Skein\SoftmaxGrad`, `Skein\Mul`, ...).

```php
$x = new Skein\Input('x', DType::Float32, [4, 8]);
$w = new Skein\Input('w', DType::Float32, [8]);
$loss = new Skein\Sum(new Skein\RmsNorm($x, $w) * 2.0);
['x' => $gx, 'w' => $gw] = Skein\grad($loss, ['x' => $x, 'w' => $w]);
```

- Every primitive has a rule (`Skein\op_schema($op)['gradient']` says which). A named operation is differentiated through its decomposition, which is its definition. Its forward value stays the named node, so a backend's kernel still computes it.
- Float casts pass the gradient back. Quantising to Q8_1 is straight-through. Block-quantised weights are frozen: asking for their gradient is an error, and the activation's gradient flows through their dequantisation.
- Integers, Bool values, indices (`Take`'s, `Topk`'s indices, `Argmax`) and comparisons pass no gradient. A value that `$y` does not depend on gets zeros.
- Named operations compute in Float64 when given Float64. The gradients are checked against finite differences in Float64 for every primitive and named operation (`tests/grad_fd.phpt`), and against PyTorch (`skein-std/tests/tools/grad_torch.py`).

### Training a model (skein-std)

A network is layers built on each other: each layer is an Expression that owns its Parameters (`Skein\nn`'s classes, in PyTorch's shape), made in its constructor with PyTorch's formulas. The MLP of the glossary:

```php
use Skein\Relu;
use Skein\nn\Linear;
use Skein\nn\functional\MseLoss;
use Skein\train\{AdamW, Trainer};

$h = new Linear(8, 16);          // an Expression: the hole 'x' [any, 8], Parameters weight and bias
$h = new Relu($h);               // the same hole
$y = new Linear(16, 4, $h);      // built on $h: the only hole is still 'x'
$y->compute(['x' => $data]);     // fill the hole with numbers
$train = new Trainer($y, loss: fn($out, $batch) => new MseLoss($out, $batch['y']), optimizer: new AdamW(lr: 0.01));
for ($step = 0; $step < 100; $step++) $loss = $train->step(['x' => $data, 'y' => $target]);
```

`step()` returns a lazy `Skein\train\Loss`, as a PyTorch loss is: it returns once the step's work is queued on the device, so the next batch can be made while the device computes. Reading `$loss->value` (a float; `echo $loss` too) is the sync point, as `loss.item()` is in PyTorch: it waits for that step, once. Inside a fiber with `Skein\setup_async()` the wait suspends only that fiber. `$loss->isReady()` never waits. A device error of the step (an index out of range) is raised at `->value` or at the next step, naming the step. Read the loss only when you need the number (every N steps), not after every step.

The Trainer finds the Parameters by walking the Expression and updates the trainable ones. A batch fills the model's holes by name (`x`); its other entries are Inputs of the loss (`$batch['y']`). A network of its own is a class that extends Expression: its constructor builds the layers on its input and passes the last to `parent::__construct()` (`examples/train_cnn.php`). Keep the layers in properties and their Parameters are named as PyTorch names them (`$this->conv1`: `conv1.weight`):

```php
use Skein\{CrossEntropy, Expression, Input, Relu, Reshape};
use Skein\nn\{Conv2d, BatchNorm2d, MaxPool2d, Linear};
use function Skein\seed;

final class Net extends Expression
{
    public readonly Conv2d $conv1;
    public readonly BatchNorm2d $bn1;
    public readonly Linear $fc;

    public function __construct(Expression $images)
    {
        $this->conv1 = new Conv2d(1, 8, 3, $images, padding: 1);
        $this->bn1 = new BatchNorm2d(8, $this->conv1);
        $h = new MaxPool2d(2, new Relu($this->bn1));
        $this->fc = new Linear(8 * 4 * 4, 2, new Reshape($h, [64, 8 * 4 * 4]));
        parent::__construct($this->fc);                   // the object is the Expression it built
    }
}

seed(1);                                                   // the same starting weights on every run (torch.manual_seed)
$net = new Net(new Input('images', DType::Float32, [64, 1, 8, 8]));
$train = new Trainer($net, loss: fn($scores, $b) => new CrossEntropy($scores, $b['labels']), optimizer: new AdamW(lr: 0.01));
for ($step = 0; $step < 60; $step++) $train->step($batch);   // $batch: ['images' => ..., 'labels' => ...]
$scores = $net->compute(['images' => $batch['images']]);   // not training (the default): batch norm on its running statistics, no dropout
```

- The layers: `Linear`, `Conv1d`, `Conv2d`, `ConvTranspose2d`, `BatchNorm2d`, `RMSNorm`, `LayerNorm`, `GroupNorm`, `Dropout`, `Embedding`, `LSTM`, `GRU`, `MultiheadAttention`, `TransformerBlock`, `MaxPool2d`, `AvgPool2d`, `Flatten`, `ReLU`, `GELU`, `SiLU`. A layer's constructor takes its input (an Expression, or the name of its hole; `Linear`, `LayerNorm`, `Embedding` and the activations make a hole of their own without one). Those that compute over a known shape (convolutions, pooling, `GroupNorm`, the recurrent layers, attention) need an input whose shape they can read. The activations are also classes of the expression language: `Skein\Relu`, `Gelu`, `Silu`, `LeakyRelu`, `Elu`, `Selu`, `Mish`, `Hardtanh`, `Hardsigmoid`, `Hardswish`, `Softsign`, `LogSigmoid`, `Glu`, `Tanh`, `Sigmoid`.
- Holes are objects: `new Add(new Linear(8, 4), new Linear(8, 4))` has two holes named `x`, an error that says to name them (`new Linear(8, 4, 'left')`); sharing one is passing the same Input (`$x = new Input(...); new Add(new Linear(8, 8, $x), $x)`). The same weights on another input: `$layer->withInputs(['x' => $other])`.
- Names: Parameters are named by the property paths that hold them, as PyTorch names a module's: `$this->conv1` gives `conv1.weight`, an array `$this->blocks[0]->fc` gives `blocks.0.fc.weight`, so a network built as PyTorch's has PyTorch's `state_dict()` names. A layer's `name:` overrides (`new TransformerBlock(..., name: 'blocks.0')`: `blocks.0.ln1.weight`); a Parameter no property holds is `parameter.<n>`. `Skein\nn\parameters($expression)` finds the Parameters of any Expression by walking it (`trainable: false`: batch norm's running statistics, PyTorch's buffers), `Skein\nn\state_dict($net)` gives their numbers (not an Rng's seed and counter) and `Skein\nn\load_state_dict($net, 'model.safetensors')` loads a checkpoint PyTorch saved for the same network (strict; `strict: false` loads what matches). Two Parameters of one name are an error.
- Training or not: a Bool Input named `training`, which Dropout and BatchNorm2d read. It is false unless given (an Input with a default: `new Input('training', DType::Bool, [], default: false)`); a Trainer's step fills it with true, and `compute([..., 'training' => true])` does too. Batch norm's running statistics are Parameters that are not trained (`trainable: false`); their `update` is their next value, which the step writes into them.
- Several outputs: a layer is its main output, the others are properties (`LSTM`: ->output, the object, ->hidden, ->cell). A model of several outputs is a Graph: `new Trainer(new Graph(['x' => $vae, 'mu' => $vae->mu]), loss: fn($o, $b) => ...)`.
- Random numbers: a layer given no `Skein\train\Rng` draws its starting weights from the library's generator, and a Dropout its masks. `Skein\seed($n)` seeds that generator (as `torch.manual_seed`). An Rng's seed and counter are Parameters of the graph; each training step draws new numbers (the counter's update), the same seed gives the same numbers on every backend.
- Masks follow PyTorch: `true` means masked, the position is not looked at. `MultiheadAttention`, `TransformerBlock`, `functional\TransformerBlock` and `Skein\Attention` take it as `masked:` (Bool [T, S] or [B, 1, T, S]). A `key_padding_mask` [B, S] is `new Skein\BroadcastTo(new Skein\Reshape($padding, [B, 1, 1, S]), [B, 1, T, S])`; `Skein\LogicalOr` combines it with an attn_mask.
- A checkpoint (`Trainer::save()`, `Trainer::resume($dir, loss: ..., model: $built_again)`) keeps the Parameters (trained and not), the optimizer's state and the step.

#### What happens underneath

A layer is a few lines building the classes below on its Parameters; there is no second implementation. `examples/train_cnn_explained.php` is the CNN of `train_cnn.php` written with them: Parameters made by hand, one Expression of them and of the hole `images`, batch norm's updates set by hand. With the same seed it prints the same numbers.

```php
use Skein\{Input, Parameter, Relu};
use Skein\nn\functional\{Affine, MseLoss};
use Skein\nn\init;

$w1 = new Parameter(init\kaiming_uniform([16, 8]), 'fc1.weight');   $b1 = new Parameter(init\constant([16], 0.0), 'fc1.bias');
$w2 = new Parameter(init\kaiming_uniform([4, 16]), 'fc2.weight');   $b2 = new Parameter(init\constant([4], 0.0), 'fc2.bias');
$x = new Input('x', DType::Float32, [null, 8]);
$mlp = new Affine(new Relu(new Affine($x, $w1, $b1)), $w2, $b2);                 // the same Expression as the layers'
$train = new Trainer($mlp, loss: fn($out, $batch) => new MseLoss($out, $batch['y']), optimizer: new AdamW(lr: 0.01));
```

`Skein\nn\functional` (torch.nn.functional's counterpart) has the layers as classes of their parameters (PyTorch's layouts): `Affine` (x W^T + b: torch's `F.linear`), `Embedding`, `Conv1d`, `Conv2d`, `ConvTranspose2d`, `MaxPool2d`, `AvgPool2d`, `UpsampleNearest2d`, `BatchNorm` (the output `->y` and the new running statistics `->mean`, `->var`; `training:` a bool or a Bool Expression), `GroupNorm`, `Dropout`, `Mlp`, `TransformerBlock` (with `masked:`, for an encoder's padding), `LstmCell` (`->h`, `->c`), `GruCell`, and `Lstm` (`->y`, `->h`, `->c`) / `Gru` (`->y`, `->h`) over a sequence (a `Scan`: the step compiles once), and the losses (`MseLoss`, `L1Loss`, `HuberLoss`, `SmoothL1Loss`, `NllLoss`, `KlDiv`, `BinaryCrossEntropy`, `BinaryCrossEntropyWithLogits`), and `CosineSimilarity`. `Skein\LayerNorm` is a named operation. `Skein\nn\init` has PyTorch's starting values (`linear_weights`, `conv2d_weights`, `batch_norm_weights`, `constant`, the kaiming and xavier schemes). skein-std's FamiliesTest trains an MLP, a CNN with batch norm, a small ViT, a BERT-style encoder with masked tokens, an LSTM and a GRU, a small UNet that predicts a diffusion step's noise, and a VAE, built from layers, on every backend, against PyTorch.

A language model trains the same way. `Skein\models\load()` gives a `CausalLM`, which reads the batch's `'tokens'` and gives `'logits'`:

```php
use Skein\train\{AdamW, Schedule, Trainer};
use function Skein\text\next_token_batch;

$model = Skein\models\load('path/to/model');
$train = new Trainer($model,
    loss: fn($out, $batch) => new Skein\CrossEntropy($out['logits'], $batch['targets']),
    optimizer: new AdamW(lr: 1e-2, weightDecay: 1e-2, clipNorm: 1.0),
    schedule: Schedule::warmupCosine(lr: 1e-2, warmup: 3, steps: 40));
foreach ($texts as $tokens) $loss = $train->step(next_token_batch($tokens));
$train->save('ckpt/');
$train = Trainer::resume('ckpt/', loss: fn($out, $batch) => new Skein\CrossEntropy($out['logits'], $batch['targets']));   // the same loss: it is code, not data
```

The Trainer chooses, and each choice is a named argument of its constructor:

- the devices (`devices:`, or one `backend:`): every device of the ggml plugin, split by the planner;
- the number format a CausalLM computes in (`precision:`): under `prefer: 'speed'` half precision unless the fastest device's Float32 products are 2.5 times as fast (`training_precision()`: BFloat16 unless it runs under half of Float16's speed, else Float16 with a loss scaler; a close measurement is measured longer and stays half precision), under `'balance'` and `'accuracy'` Float32. It is measured once per machine (the speeds are cached by the device, its driver and the Skein build, so every later run chooses the same); `placement()['explain']` says which format and whether it was measured or cached; `resume()` keeps the checkpoint's;
- Float32 master weights when that format is narrower, and a loss scaler for Float16 (`lossScaling:`);
- activation checkpointing (`checkpointLayers:`): each layer keeps only its input for the backward pass and computes its other values again there. Automatic: on when the step does not fit the devices without it, or fits fewer devices with it (a card alone instead of a card and the CPU); `placement()['explain']` says which, why and what it costs (the layers computed again, the extra compute per step, the memory saved by the plan's estimate). Llama-like models and Qwen3.5 have it (`CausalLM::checkpointable()`; `new Skein\Checkpoint($f, $values)` checkpoints any part of a graph). It saves the layers' activations, not the weights, their gradients or the optimizer's state: SmolLM2-135M at 4096 tokens on ggml-cuda takes 7.5 GB with it, 10.3 GB without; at 1024 tokens the optimizer's update is the largest part and the two are the same (5.0 GB). On pjrt, XLA runs the layers as a loop;
- the optimizer's state, the step count, and one training graph per batch shape;
- where the steps run and under which settings (`project:`, default the default project; `settings:`, `Project::add()`'s named arguments for the training graph: `prefer`, `matmulPrecision`, `deterministic` ...). `save()` records the training graph's resolved settings in the checkpoint, and `Trainer::resume()` adds the graph with them, so a resumed run continues with exactly the same settings (and, deterministic, the same losses).

A step that does not fit the devices is an error that says what to try: a smaller batch, activation checkpointing, another device or a larger cap. Qwen3.5 0.8B trains, every weight with AdamW, on one 24 GB card with the CPU as a store (32 tokens: 19.5 GB on the card, the embedding's update on the CPU, about 9 s a step).

`Skein\text\next_token_batch($tokens)` makes `'tokens'` (all but the last) and `'targets'` (all but the first) from a list of token ids or a list of rows. `$model->trainable()` is the copy whose weights are trained. `$model->parameters()` lists those weights by name, and `$model->parameterInputs()` gives the graph inputs that stand for them. Every optimizer takes its settings as named constructor arguments, `clipNorm:` included. `examples/train_tiny.php` is the short version. `examples/train_explained.php` builds the same step by hand with comments: precision, master weights, loss scaling, the one-graph step, optimizer state and saving.

`Skein\CrossEntropy` (stable; any leading shape, reduction 'mean', 'sum' or 'none', PyTorch's ignore_index) and `Skein\Adamw` (one AdamW update: `->p`, `->m`, `->v`) are named operations, and grad() writes named backward operations (`AttentionGrad`, `RmsNormGrad`, `SoftmaxGrad`, `SiluGrad`, `RopeGrad`, `CrossEntropyGrad`) that a backend can run as its kernels (XLA: cuDNN's fused attention; ggml: its backward kernels). skein-std adds `CausalLM::forward($t)` (the logits of every token, no caches), `CausalLM::$productDtype` (autocast-style BFloat16 products), `Skein\train\Parameters` (the advanced type underneath `trainable()`: a checkpoint's tensors as trainable Inputs) and `Skein\train\AdamW` (`torch.optim.AdamW`'s update, fused with the gradients into one training-step graph; `step()` updates the parameters and moments in place). `Skein\Scan` is a loop over stacked rows as one operation (JAX's lax.scan; the pjrt backend compiles the body once, grad() of it is a reverse scan); `CausalLM::$scanLayers` makes forward() a scan over the layers. `new Skein\Shard($x, $axes)` lays a tensor out over a device mesh for SPMD partitioning on the pjrt backend (option `mesh`): data-parallel and tensor-parallel graphs, XLA inserting the collectives. `$project->stats($g)` lists a recipe's compiled plans with their compile and run times.

LoRA: `Skein\train\Lora` adapts the linear layers of a model (`$model->adapter = $lora`), starts from a PEFT adapter file and merges into the weights for inference (`Weights::withTensors($lora->merged($values))`).

**The pjrt backend** (`new Project(backend: 'pjrt', options: ['device' => 'pjrt-cuda:0', 'matmul_precision' => 'highest'])`) compiles whole graphs with XLA through a PJRT plugin loaded at run time (`SKEIN_PJRT_PLUGIN`: XLA's CUDA plugin, `xla_cuda_plugin.so` of the `jax-cuda12-pjrt` wheel). Training graphs, forward and backward, go there best: XLA fuses the decompositions itself. Float32 products follow the project's `matmul_precision` (`'medium'` by default; `'high'`, `'highest'`), the same option key as for every backend; a key no backend reads is an error that lists the accepted ones. Executables are cached on disk. See plugins/pjrt/NOTES.md.

On ggml the backward graph uses ggml's backward kernels where it has them (RMS_NORM_BACK, SOFT_MAX_BACK, SILU_BACK, ROPE_BACK, CROSS_ENTROPY_LOSS_BACK, OPT_STEP_ADAMW); attention's backward is the decomposition (ggml has no GPU flash-attention backward). ggml's Float32 products on the GPUs are not Float32: ggml-cuda's use TF32 and ggml-vulkan's stage their operands as Float16. Expect gradients within about 1e-2 relative there, against 1e-6 on the reference backend and on ggml-cpu.

### Control flow

`new Skein\WhileLoop($cond, $body, $init, $maxIterations)` and `new Skein\Cond($pred, $true, $false, $operands)` put data-dependent control flow into the graph: a loop whose number of iterations depends on the values, and a branch of which only the chosen side runs. They are the extension's operation classes and take the bodies as closures (`WhileLoop`: `->carries`; `Cond`: `->results`). `new Skein\CustomVjp($f, $bwd, $args)` gives a function a gradient of its own (`->results`); `new Skein\StopGradient($x)` is one with none. The callables may read any value from outside (inputs, tensors, expressions); libskein hoists those into operands of the node, as it does for `Scan`.

```php
use Skein\{WhileLoop, Cond, Less, Sum, Cast, Sqrt};
use function Skein\grad;
$x = new Skein\Input('x', DType::Float32, [2]);
$r = new WhileLoop(fn($c) => new Less(new Sum($c['v']), 20.0),      // while the sum is below 20
    fn($c) => ['v' => $c['v'] * 2.0, 'n' => $c['n'] + 1],            // double it, count the iterations
    ['v' => $x, 'n' => new Cast(0, DType::Int64)], maxIterations: 16);
$dx = grad(new Sum($r->carries['v']), ['x' => $x])['x'];             // reverse mode through the loop
$y = new Cond(new Less(new Sum($x), 0.0), fn() => $x * -1.0, fn() => new Sqrt($x));
```

Gradients:
- `Cond`: the gradient of the branch taken (a cond of the two branches' gradients, each recomputing its forward values).
- `WhileLoop` with `$maxIterations`: the loop also counts its iterations and keeps each iteration's carries in one stack per carry (`[$maxIterations, ...carry]`). The gradient is a second loop that runs the iterations backwards from the count, takes each iteration's carries from the stacks, recomputes the body and applies its gradient. Memory: `$maxIterations` times the carries, allocated only when the gradient is taken (otherwise the counter and stacks are dropped from the graph). Rejected iterations of an adaptive solver are iterations too. Second order works (a gradient of a gradient). The loop stops after `$maxIterations` iterations even if the predicate still holds.
- `WhileLoop` without `$maxIterations`: no gradient (an error that says to give one). JAX has the same rule (`lax.while_loop` is forward-only; `fori_loop` and `scan` are reverse-differentiable).
- `CustomVjp`: `$bwd($args, $outputs, $cotangents)` returns the gradients of the arguments; values `$f` reads from outside get none (pass them in `$args`).

| | reference | ggml (cpu, cuda, vulkan) | pjrt (XLA) |
|---|---|---|---|
| WhileLoop | libskein drives it | libskein drives it: one plan run per iteration, the predicate read after each | `stablehlo.while` (compiled whole) |
| Cond | libskein drives it | the chosen branch's plan | `stablehlo.if` |
| CustomVjp, StopGradient | its function | its function | its function |

Where a backend does not compile the loop, libskein splits the graph around it and runs the parts, reading the 0-d predicate between them (one small device-to-host read per iteration). On ggml each part is a cached plan, so a loop of tiny bodies is bound by the per-run overhead (about 2 ms an iteration on ggml-cpu for the neural ODE below); XLA has none of it.

ONNX: the importer maps `If` to `Cond` and `Loop` (its trip count, condition and carries) to `WhileLoop`; a `Loop` with scan outputs (results that grow per iteration) stays an opaque node, which no backend runs. `Skein\onnx\save()` writes `WhileLoop` as `Loop` and `Cond` as `If`, a gradient's loop with its stacks as further carries. `Skein\save()` (a model directory) writes loops and branches with their bodies; a gradient's graph, which reads a loop's saved states, is refused there (save the forward graph).

`examples/neural_ode/` trains a neural ODE through an adaptive Dormand-Prince solver written as one `WhileLoop` (`dopri5.php`), against torchdiffeq (`reference.py`): Float64 trajectories within 3e-14, gradients within 1e-15 relative of torchdiffeq's backpropagation through the solver (its `odeint`; this is not the adjoint method, which differs by about 1e-6), 100 AdamW iterations with the same losses.

## Debugging

A graph is compiled and run as a whole, so what happens inside it is out of sight. Four things bring it back, all without changing the
model's code:

- **Eager mode.** `Skein\eager('reference', $inputs)` makes `compute()` and `computeInto()` run one operation at a time (each
  operation a graph of its own, on the backend named: `'reference'`, the definition, or `'ggml'` with `['device' => 'ggml-cpu']`), with
  the same results; and an expression whose inputs have values (`$inputs`: name => Tensor) is computed as it is made, so `echo $x` prints
  its values and `$x->value()` returns them. `Skein\eager(false)` turns it off: the same training loop runs compiled again. On the tiny
  Llama a training step takes 89 ms eagerly on the reference backend against 47 ms compiled (118 against 56 ms on ggml-cpu).
- **Taps.** `Skein\tap($x, 'name')` labels a value (it stays the same value); `$graph->withTaps(['name', ...])` is the graph with those values as
  further outputs, `$graph->labels()` lists them. skein-std's models label their places: `embed`, `layer.<l>.attn_norm`, `.q`, `.k`, `.v`,
  `.attention`, `.attn`, `.mlp_norm`, `.mlp`, `.out`, `norm`, `logits`. On XLA (pjrt) a graph with taps is another program, which XLA may fuse
  otherwise: its outputs stay within the operations' tolerances but are not always bit-identical; bit-exact debugging is eager mode on the
  reference backend.
- **Every value.** `$graph->eager($inputs, fn(?string $label, string $op, Tensor $v) => ...)` calls the function with each operation's value
  as it is computed (return true to stop).
- **The NaN/Inf finder.** `$graph->findNonFinite($inputs)` computes the graph eagerly (on the reference backend unless told otherwise) and stops at
  the first operation whose value is not finite while its operands are: the operation, the model's name of the place (the nearest label
  downstream), and the ranges of its operands.

A layer whose norm weight has grown too large (here: made so on purpose):

```php
$w = new Skein\safetensors\Weights($dir);
$name = 'model.layers.1.input_layernorm.weight';
$bad = (new Skein\Project(backend: 'reference'))->compute(new Skein\Graph([new Skein\Cast($w->get($name), DType::Float32) * 1e20]))[0];
$m = Skein\models\load($dir, weights: $w->withTensors([$name => $bad]));
$g = $m->forward(8);
$r = $g->findNonFinite(['tokens' => $tokens]);
printf("first non-finite value: %s in %s, after %d operations\n", $r['name'] ?? $r['op'], $r['module'], $r['operations']);
foreach ($r['operands'] as $k => $o) printf("  operand %d: %s %s, range [%.3g, %.3g]\n", $k, $o['op'], json_encode($o['shape']), $o['min'], $o['max']);
printf("  its value: %d of %d not finite\n", $r['value']['nonfinite'], $r['value']['elements']);
```

```
first non-finite value: attention in layer.1.attention, after 51 operations
  operand 0: rope [1,4,8,16], range [-4.62e+19, 5.37e+19]
  operand 1: rope [1,2,8,16], range [-4.52e+19, 4.4e+19]
  operand 2: permute [1,2,8,16], range [-4.9e+19, 4.49e+19]
  its value: 432 of 512 not finite
```

The logits are all NaN; the finder says where it starts: the queries and keys of layer 1 are about 1e19, their products overflow the attention
scores. `$g->withTaps(['layer.1.q', 'layer.1.attn_norm'])->compute(...)` then shows the values on the way there.

**Indices out of range.** On ggml, `Take` of indices given as an input in host memory (token ids, say) throws before the run when one is out
of range, naming the index and the axis. Indices computed in the graph (or already on a device) are checked without a round trip to the host
per step: each use is clamped into range for ggml's kernel and the ones that were not are flagged in the graph, read back with the outputs (a
few bytes per use; one guard per index however many operations read it). Indices whose range the program shows (`Arange`, `Topk`'s
indices, constants, and sums, slices and reshapes of those) need no guard when that range fits the axis. A flag above 0 throws a `ValueError` after the run ("Skein\Take: an index computed in the graph is out of range for
an axis of 12 (3 of them); this run's results are not valid"), and the outputs are not returned. The same holds for the start of a dynamic
`Slice` / `UpdateSlice`, the rows of `SetRows` and the targets of `CrossEntropy` (`AttentionKv`'s slots and positions are
checked before the run when they are in host memory). The
reference backend throws at run time, and so does pjrt (its programs check their indices themselves). Two operations define what an index out
of range does instead: `OneHot` gives a row of zeros, and `CrossEntropy`'s decomposition (the reference, pjrt) a NaN loss for a target that
is not a class; `SetRows` with indices out of range is an error on ggml and writes nothing for them elsewhere.

### Misuse and untrusted input

No input should crash the process: a wrong call is a PHP exception (`ValueError`, `TypeError`, `Skein\...` errors), or a result the documentation
gives. `tools/fuzz/misuse.sh <build> <out> [fast|full] [targets...]` checks it: seeded cases (`MISUSE_SEED`) of every operation with wrong dtypes,
mismatched shapes, rank 0, ranks 7 and 9, empty and huge dimensions (beyond any device's memory), NaN and infinities, indices out of range given
and computed, non-contiguous, offset and misaligned views and inputs on another device; of the PHP entry points (Graph, `compute()`,
`computeInto()`, `withInputs()`, `withOperands()`, Input, grad(), the control operations, Project (`new Project()`, `add()`, the devices string), Trainer); and corrupt and truncated files for
every loader (npy, npz, safetensors and its shard index, gguf, onnx, saved and Hugging Face model directories). Each target (the reference, each
ggml device, pjrt) runs in a child process under a memory cap with a time limit per case: a crash, abort, hang, sanitizer report (`ASAN=<build
of tools/asan.sh>`) or a result that differs from the reference's is reported as a bug. The fast set (about 1,700 cases) is part of the suites,
the full set (about 16,000) of the gates.

What it settled:

- **Loaders** treat files as untrusted: header lengths, offsets, shapes and dtypes are checked against the file's length and each other (no
  overlap, sizes without integer overflow), a shard index names files inside its directory only, and a model directory needs a valid
  `config.json`. A file rewritten in place is read again (the cache key includes the inode and a hash of its first and last 64 KiB).
- **NaN** propagates through `Max` and `Maximum`; `Argmax` / `Argmin` give the first NaN (NumPy's, torch's); `Topk` and
  `Sort` order NaN above +inf, except `Topk` on ggml, whose sort cannot place NaN: an error after the run there (ordering it as the
  reference does cost a 27B's decode 5 to 10%). `Pow`, `FloorDivide` and `Remainder` follow C and NumPy at infinities and NaN (`x // inf` is 0 or -1,
  `x % inf` x or inf, `1 ** nan` 1).
- **Integers narrower than Int32** wrap in their dtype on every backend (`-UInt8(8)` is 248). ggml holds Int64 as Int32: an Int64 input
  beyond Int32 is refused. ggml computes integers in Float32: it runs integer arithmetic only where libskein's value ranges prove the
  values within 2^24 (an integer input taken within the largest of 2^22, 2^20 .. 2^10 that proves it, and an error when a run passes one
  past it); the rest runs on another device, or a ggml-only project refuses it. Nothing is rounded silently.
- **ggml on GPUs**: the order of equal values' indices in `Sort`, `Argsort` and `Topk` is the device's (the values are the same, and so
  are the elements the indices pick).
- **Sizes**: a value of more than 2^40 elements is refused on ggml and pjrt (more than any device holds; XLA fused some such broadcasts
  into reductions, and crashed or hung on others), and the reference backend refuses a value larger than the machine's memory before it is
  allocated (macOS would give it, lazily).
- **computeInto()** refuses destinations of another shape or dtype and read-only ones; a project's devices, backend and options and
  `eager()` refuse names that are not there.

## Backends and placement

```php
$vk = new Skein\Project('ggml:ggml-vulkan:0');                    // one device: every recipe pinned to it
$xla = new Skein\Project(backend: 'pjrt', options: ['device' => 'pjrt-cuda:0']);
$two = new Skein\Project('ggml:ggml-cuda:0=13G, ggml:ggml-vulkan:0=10G');   // several: each recipe split across them, within the budgets
print_r($two->placement($graph));   // stages, memory per stage, bytes handed over, estimated time, readable report
```

**The devices string** (`new Project($devices)`): entries separated by commas, each `target[=budget][:role]`. A target is a device
(`ggml:ggml-cuda:0`, `cuda:0`, `vulkan:1`, `cpu`) or `rpc://host:port` (the device of a ggml-rpc server the ggml plugin connected,
`SKEIN_GGML_RPC`); a budget is a size (`20G`: at most that), a share (`90%` of the device's memory) or `-2G` (all but that); a role is
`compute` (the default) or `overflow` (host memory for weights moved off a device). `''` (the default): every device found, the backends
choose. One compute device other than the CPU pins the project's recipes to it; several place them over those. An array works too:
`['ggml:ggml-cuda:0' => ['budget' => '20G', 'reserve' => '2G'], 'cpu' => ['role' => 'overflow']]`. A malformed entry is a `ValueError` naming it.

**How the planner splits a graph**
- It cuts the graph into stages and runs each stage on one target. Data is handed over between stages through host memory.
- The backend `'auto'` with the backend option `devices` (a list of targets, or target => memory cap: `new Project(backend: 'auto', options: ['devices' => [...]])`) places a recipe over targets without making them the project's devices; the placement options below go in `options` too.
- Device speeds come from `bin/skein-profile` (stored in `<cache dir>/profile.json`: `$SKEIN_CACHE_DIR`, else `~/.cache/skein`; `$SKEIN_PROFILE` names another file). A profile measured without one of this machine's devices or drivers is reported once, naming what it lacks. A device without a profile entry is measured the first time a placement uses it: memory bandwidth, Float32 and Float16 products, the cost of one run, and the host link. The results are kept in `~/.cache/skein/placement-learned.json`. `placement()['speeds']` shows what the plan assumed and where it came from.
- Memory: a stage's estimate is its weights, its state (the inputs it is given and the results it keeps) and its activations. The activations are the most memory alive while one operation runs (the values alive across it, its result and the stage's results), what a decomposition the backend runs needs at its peak (inside a loop, also the decompositions of the named operations the backend does not claim), what the backend says its lowering of an operation makes beyond the program's values (`step_workspace`: the ggml plugin translates the program for each device and counts each step's copies and intermediates, and its own kernels' scratch, such as a staged convolution's columns), and a stated margin: the stage's largest value once more and five times its largest value of a weight's or training state's size (an optimizer update's or a gradient's temporaries). Each value counts its bytes rounded up to the device's alignment (128 bytes on ggml-cuda). Measured against what ggml lays out (`runs/r54/memory.sh`: the model families, a pipeline's UNet, language models, training with activation checkpointing), the estimate stays above and within twice it. The plan keeps a device's `workspace` free on top (the backend's own memory: its context, cuBLAS). After the stages are compiled, the plan compares each device with what the backend says its stages need (`plan_memory`); where that is more, the plan is made again with the difference kept free. `placement()['beyond_estimate']` shows it per device (0 when the estimate held) and `'explain'` says it in words. The same program on the same devices always gets the same plan: nothing is learned from what else the process holds.
- Two backends on one card (`ggml-cuda:0` and `ggml-vulkan:0`) share its memory: devices with the same `physical_id` (`Skein\devices()`: the card's UUID, as every backend reports it) get one budget, the smaller of what each reports, minus each one's workspace. A device that runs out of memory is not retried on another backend of the same card.
- Tables only looked up in stay in host memory (a rule, for every graph, placed or not): a captured tensor whose every use in the graph is a lookup of rows (`Take` along axis 0) at indices that are graph inputs (or reshapes of them; in a graph placed over several devices, inputs as they are: the planner looks them up in one host stage before the work) stays where it is in host memory, read from its mapped file. Each run sends only the rows it reads to the device: one row of the hidden size per token for a language model's token embedding (10 KB a token on Qwen3.5-27B, whose 2.4 GB table no longer takes VRAM). It comes from the graph alone (no names, no model classes, no estimate): any graph built by any binding gets it. A table that something else reads too stays with the work: tied input and output embeddings (the output's product reads the table), indices computed in the graph (a draft model's own tokens), a tensor already in device memory, a packed sub-byte table (int4: not copied by row). A block-quantised table (GGUF's Q4_K, Q8_0 ...) read through its conversion is looked up too (round 68): the front copies the blocks of the rows a run reads and dequantises them on the host with libskein's conversion (llama.cpp's values, the reference backend's), and the device gets the converted rows; Mistral-7B Q4_K_M gives the same tokens with its 72 MB table off the card. On a backend without a block-quantised dtype (XLA) that also makes such a lookup runnable. On a device that is host memory (the CPU, Apple's unified memory) there is nothing to keep out. The backend option `lookup_tables => 'device'` keeps such tables on the device. `Project::explain()` says per table where it is and why, and for a table in host memory its reading rate as measured (runs, rows read and bytes sent per run and per second, the time of a lookup); `Project::stats($g)['plans'][i]['lookups']` and a placed graph's `placement()['lookups']` give the same numbers. (Prepared for: a table read at a very high rate moving to the device, or a cache of its hot rows there; neither is done.) Measured on a 3090: Qwen3.5-27B decodes at the same speed (33.8 to 34.0 tok/s either way) and prefills 2048 tokens at the same speed (1003 against 1007 tok/s); a LoRA step of an untied Qwen3-0.6B at 512 tokens takes the same time (324 ms) with 297 MB less on the card.
- Where a value lives is chosen apart from where the main work runs. When the fastest device cannot hold everything, a slower device can serve as a store. An embedding table is looked up there, and only the rows move. The optimizer's state and Float32 weights are updated there once per step: the gradients go over and the new weights come back. The heavy work stays on the fastest device, which uses the freed memory for more of it. The values and operations to move are found by a minimum cut (fewest bytes crossing per run). The plan is used only when its estimate beats program-order stages alone. `keep_apart => false` turns this off.
- `placement()['explain']` describes the plan in plain words, for example "An embedding table 'embed' on ggml:ggml-vulkan:0: 128.0 MB, looked up once per token there (only the rows it needs move)." `placement()['kept_apart']` lists those values.
- A plan that does not fit throws `Skein\DoesNotFitException`, whose `$breakdown` shows memory per device and per stage.

**Placement options** (`new Project(options: [...])` or `add($g, options: [...])`)

| Option | Values |
|---|---|
| `placement` | `auto`, `pipeline`, `single` or `replicate` |
| `pins` | operation => target |
| `stage_options` | backend => options |
| `simulate` | plan for devices you don't have |
| `keep_apart` | `false`: program-order stages only, nothing kept on a store device (default `true`) |

### Projects: several graphs on the same devices

Every recipe runs in a project, so a project is also how several graphs and models share devices. Each run of a recipe takes a lease: its turn on each device of its plan (one run at a time per device, by rank) and its memory there, checked against the budget next to what the project's other recipes hold. When the memory is not free, idle models' weights are moved off to make room, and their next run brings them back. The default project (`Project::default()`) only counts: it has every device found, no budgets, and no setters; a graph that names no device runs there on the best device found (above, "the default project").

```php
$p = new Skein\Project(['ggml:ggml-cuda:0' => ['budget' => '20G', 'reserve' => '2G']], leaseTimeout: 30.0, spill: '/var/tmp/skein');
$chat  = $p->load('/models/qwen3-0.6b', 'chat', 'interactive');   // Skein\models\load() with the model's graphs in this project
$batch = $p->load('/models/qwen2.5-0.5b', 'batch', 'background');
$p->add($graph, 'encoder');                                       // a graph of your own: its name and rank here (compute() alone attaches it as 'graph')
echo $p->explain();           // in words: the settings and where each came from, where every recipe is, what moved, when, why and what bringing it back costs
print_r($p->memory());        // the same as data: per device budget and holders; per recipe weights, state, working memory
print_r($p->memory($graph));  // the last run's memory per device, by kind
$p->reside($graph, 'host');   // by hand: weights off the device ('drop': re-read from the file; 'spill': to the spill directory)
```

- Memory is counted in three kinds: **weights** (from the backend's compiled plans; weights two graphs share are counted once), **state** (the tensors bound to a run that live on the device: KV caches, slot pools), and **working** memory (activations and scratch; ggml's plans on one device share one buffer, so the largest counts). For a compiled plan, weights + working equals what the backend reports (`plan_memory`); a placed graph also shows the placement's own estimate per device.
- A budget, or what the graphs on a device are planned to hold, that is more than the device had free when Skein found it (the free memory its backend reported: other processes hold the rest) gets a note in `explain()` under that device. The placement is not changed by it: a run that needs more than is free fails out of memory there (and a placement over several devices is placed again without it).
- Ranks are `'background'`, `'normal'` (the default) and `'interactive'`. Runs on a device go in rank order, so a chat's tokens go before a background job's; the job slows down while the chat runs and recovers after. A graph that just ran keeps the device for a moment (a few milliseconds, from the gaps between its runs) so a decode loop is not interleaved token by token.
- Making room (between runs, never during one): idle models only, whole models per device, lowest rank first, then the cheapest to bring back (measured), then the least recently used. Weights read unchanged from a file are dropped and read again; the others are kept in host memory, or written to the spill directory when host memory is full (an overflow budget: `['cpu' => ['budget' => '8G', 'role' => 'overflow']]`). On the CPU and on Apple's unified memory, keeping weights "in host memory" frees nothing, so there only dropped or spilled weights make room; `explain()` says so. State (KV caches, slot pools) is never moved off.
- A run whose turn or memory is not there yet waits, up to `leaseTimeout` seconds (30 by default; 0: refuse at once). In a fiber it suspends through the waiter (`Skein\setup_async()`), so other fibers run; a waiting fiber that is cancelled leaves the queue. Without fibers it blocks.
- A run that does not fit, or waited too long, throws `Skein\DoesNotFitException`, which names every graph holding memory on that device and says what to do. Its `$breakdown` has the same information as data. For example: *'late' (background) waited 0.001 s for its turn on ggml-cuda:0 (the project's lease timeout is 0.001 s). On ggml-cuda:0: 'busy' (background, running: weights 1.84 GB, state 48 MB, working memory 126 MB). To run it sooner: give it a higher rank, give the project more memory there, or a longer lease timeout.*
- When moving weights off is not enough, the state (KV caches, slot pools) of an idle model of a lower rank moves to host memory and comes back, bit for bit, with its next run.
- Recipes placed over several devices (a project of several devices, the backend `'auto'` with the option `devices`; a Generator's `devices` option) are arranged together within the budgets: the model that runs most gets the fast devices first, the next what is left. One that does not fit runs on the slower devices or is swapped onto the fast one when it runs, whichever costs less per round: the slowdown of its runs (the placement's estimates, scaled by its measured runs) against moving it and the models in its way (bytes over the measured restore rate, times how often it would happen). How often a model runs is counted (among the project's last 256 runs: a window of runs, not seconds, so a busy machine does not change the order), or given: `$p->setRunsPerRound('unet', 30)`. `explain()` gives the numbers behind each choice.
- Models made for one device keep it unless you allow the project to move them: `$p->load($path, $name, $rank, devices: 'any')`, or `new Project(..., movable: true)` for every model. Their Generators are then placed over their device, the project's other devices and the CPU, and arranged like the rest.
- `new Project(..., cache: $dir)`: the project's own cache directory (the device profile, the placement's measurements, skein-std's `tune.json`); plans of a placed graph are kept per project budget.
- The hold window: after a model's run, the device is kept briefly for its next run. Automatic by default (for a higher-ranked model that runs again and again: twice its usual gap, at most 50 ms); `new Project(..., holdWindow: 0.5)` or `$p->setHoldWindow(0.5)` sets it for every model, against models of its rank or lower. It belongs to the model that ran last on the device; the others wait it out after its last run.
- A project folder: `$p->save('my-workflow')` writes `project.json` (devices and budgets, lease timeout, hold window, the models by path with their ranks, runs per round, movable) and keeps the project's measurements there; `$p = Skein\Project::open('my-workflow')` gives it back, `$p->load('chat')` loads a model it refers to by name, `$p->models()` lists them. `save($dir, copyModels: true)` copies the models into the folder. Opened on another machine, the measurements are made again and devices that are not there are replaced by ones of their kind; `explain()` says what it found.
- A Generator of a model in a project keeps its token and position in host memory and resets its states with a run of the project, so its runs never block other fibers while another model's run is on the device.

## Models (skein-std)

```php
require 'vendor/autoload.php';                                       // skein-std (composer)

$gguf  = '/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf';                // or a Hugging Face model directory (config.json + safetensors)
$model = Skein\models\load($gguf);                                   // weights in the file's dtype by default (a directory: Float32); numerics: 'auto' (default) | 'exact' | 'llama.cpp'
$tok   = Skein\tokenizers\load($gguf);
$gen   = new Skein\models\Generator($model, maxLen: 512, options: ['backend' => 'ggml', 'device' => 'ggml-vulkan:0']);
foreach ($gen->generate($tok->encode('The capital of Norway is', addSpecial: true), 16) as $id) {
    echo $tok->decode([$id]);                                        // " Oslo. Oslo is a city located in ..."
}
```

**A model is a recipe.** `$model->decoder($maxLen)` returns one Graph over `T` tokens (`T` symbolic, at most `$maxLen`):
- the KV caches and recurrent states as inputs;
- their new values as outputs (`out.<name>`);
- the `logits` of the last token and the greedy `next`.

The prompt and the decoding go through the same graph. A backend that compiles per shape keeps one plan per `T` (sharing one copy of the weights), and a plan with fixed
shapes can be replayed (ggml-cuda records its CUDA graphs). Prompts are always fed in chunks (`prefillChunk`, 512 by default); token-by-token prompt processing is never the default. Every layer is plain PHP over the functions above (`src/models/`).

**Generator options**

| Option | What it does |
|---|---|
| `backend`, `device` | where the model runs |
| `embedInGraph` | **Deprecated** (round 68; it still works, with an `E_USER_DEPRECATED` notice): `false` makes the Generator look the embedding rows up itself. The lookup-table rule (placement above) keeps every table the graph only looks rows up in, block-quantised GGUF ones included, in host memory without it. (`CausalLM::decoder($maxLen, embedInGraph: false)` is not deprecated: it is how a graph takes `embeds` made elsewhere) |
| `sampleK` | top-K on the device |
| `prefillChunk` | the largest number of prompt tokens per run (512; halved when it does not fit) |
| `threads` | CPU threads |
| `devices` | placement over several targets, as the backend option `devices` |

Any other option is passed to the backend. The Generator's graphs run in the model's project (`load(project: ...)`; the default project otherwise).

**Sampling.** `generate($prompt, $max, ['temperature' => .7, 'top_p' => .9, 'top_k' => 40, 'seed' => 1, 'stop' => [...]])`. Temperature 0, the default, is greedy and stays on the device.

**Numerics of a GGUF model.** `exact`: Float32 activations and Float16 KV caches, as llama.cpp defines them. `llama.cpp` adds llama.cpp's Q8_1
activation quantisation before quantised products (Q8_0 and K-quants). That enables ggml-cuda's and ggml-cpu's integer kernels: about 2–3× faster there,
and larger models fit; the tokens are llama.cpp's. `mixed` (what `auto` resolves to under `prefer: 'speed'`, the default, on ggml-cuda and
ggml-cpu): each quantised product runs with the fastest kernel for its weight type, shape and rows. On ggml-cuda a Q4_K product of 3 to 32 rows is
the plugin's own (marlin.cu: the activation's source staged as fp16, scaled per row and 256 columns by a power of two, fp32 sums; about 1e-4 of
sum |w x|) and every other product llama.cpp's (MMVQ, MMQ of the Q8_1 activation): a pass of one or two rows (a decode step of one or two
sequences) or of more than 32 is llama.cpp's bit for bit, other passes (a short prompt, a step of 3 to 32 sequences) are not, and a sequence's
tokens can depend on what ran with it. On the 27B Q4_K_M (RTX 3090) this gives +20% decode tok/s at 4 sequences and +16% at 8 (docs/design/marlin-q4k.md); of four chat prompts, three give llama.cpp's greedy tokens for 64 tokens and one differs from token 32 on. `deterministic: true` keeps the choice and
makes the plugin's product add its partial sums in a fixed order (+11 % a product at 1 row to +87 % at 32 on the 3090). `load()` gives `auto`, the
default: the model's graphs carry the quantisations and the setting `numerics` (above) resolves them per device, so a pipeline over ggml-cuda
and ggml-vulkan runs mixed numerics on the CUDA stage and exact ones on the Vulkan stage. `$generator->settings()` shows the resolved settings;
`load($gguf, numerics: 'llama.cpp')` keeps llama.cpp's products everywhere.

**Tuning.** `$model->autoTune($cacheFile)` measures the model's products on each GPU (ggml devices; or `autoTune($file, ['ggml:ggml-cuda:0'])`) at
batch sizes 1 to 32 with each kernel (numerics `llama.cpp` and `exact`; on ggml-cuda also MMQ up to 8 rows and the plugin's Q4_K product at every
B) and keeps the measurements and conclusions in one JSON file that every model and process shares (`devices` by backend, physical id, memory,
driver series and plugin build; `measurements` by device, op, type, shape, B and kernel; `models`: per model and device the faster kernel, B* (the
batch from which more rows a pass give less than 15% more tokens a second) and, under `mixed`, the kernel chosen per product and B (`choices`) and
the plan options that give it: `mmq_from` and `q4k_mma_rows`, the rows for which the plugin's Q4_K product is at least 3% faster than ggml's best).
Without a tuning, `mixed` takes the plugin's Q4_K product from 3 to 32 rows on any CUDA device that runs it (compute capability 7.5 and later). That product adds its partial sums with atomicAdd, whose order changes from run to run: two runs of one process can give logits
that differ in their last bits, and through the next layers' Q8_1 activations by more (up to 0.5 on Qwen3-8B Q4_K_M). The plan option
`q4k_mma_sums: 'ordered'` adds them in a fixed order (the same bits every run; a deterministic plan does so too) at 11 to 19% of decode speed at 8
and 16 sequences on a 3090.
Writes lock the file, read it again under the lock and replace it by a rename; a newer format is never rewritten. Entries already there are
spot-checked and reused. The conclusions become the model's Generators' defaults per device (the numerics, when the model's are `auto`, and
`max_batch` = B*); the model's own settings (`load(settings: ...)`) win. A model that is never tuned reads the default cache (`$SKEIN_TUNE`, else `<cache dir>/tune.json`;
`SKEIN_TUNE=none`: none) without measuring.

**Text to image.** `Skein\models\StableDiffusion` reads a Stable Diffusion 1.x folder in diffusers' layout (`text_encoder/`, `unet/`, `vae/`,
`tokenizer/`; tested with nota-ai/bk-sdm-tiny). Its three graphs are the CLIP text encoder, one UNet step and the VAE decoder. The UNet step
does the classifier-free guidance and the DDIM update inside the graph.

```php
$p   = new Skein\Project('ggml:ggml-cuda:0');                     // where its graphs run (null: the default project)
$sd  = new Skein\models\StableDiffusion('/models/bk-sdm-tiny', $p, name: 'sd');   // its graphs there as 'sd.text', 'sd.unet', 'sd.vae'
$img = $sd->generate('a red apple on a wooden table', steps: 25, guidance: 7.5, seed: 1);
Skein\models\StableDiffusion::savePng($img, 'apple.png');
```

`dtype: DType::Float16` holds the weights of rank 2 and more in Float16 (a diffusers `fp16` variant is read as it is; Float32 files are
converted once): half the memory, and on ggml-cuda the convolutions and products multiply in Float16 with Float32 sums: 7 to 9 times
closer to diffusers' Float32 output than the default precision's BFloat16 rounding of Float32 weights (SD 1.5, 512 x 512). `noiseGraph($h, $w)` is the UNet's noise prediction
alone (for another sampler) and `vaeGraph($h, $w)` the decoder alone. `noiseGraph()` also builds Stable Diffusion XL's UNet (inputs
`text_embeds` and `time_ids` beside `hidden`); SDXL's two text encoders and its sampler are not here yet, so `generate()` is SD 1.x only.

`graphs()` gives the graphs to keep compiled between images. `schedule($steps)` gives DDIM's timesteps and alphas. The noise comes from
`seed` (Mt19937, not torch's numbers), or `latents:` takes the starting latents.

With diffusers' starting latents (512 x 512, DDIM 25 steps, guidance 7.5), the image against diffusers' (Float32 on the CPU), on -1 .. 1:

| device | time (all 25 steps and the decoder) | mean difference | largest |
|---|---|---|---|
| ggml-cuda (RTX 3090) | 3.7 s | 0.016 | 0.42 |
| ggml-vulkan (RTX 3090) | 22.9 s | 0.0016 | 0.088 |
| pjrt (XLA's CUDA plugin, RTX 3090; the time includes XLA's compiles) | 44.2 s | 0.011 | 0.48 |
| ggml-cpu (this host) | 230 s | 3.7e-6 | 2.9e-4 |
| ggml-metal (Mac Mini M4) | 42.0 s | 5.5e-4 | 0.029 |
| ggml-cpu (Mac Mini M4) | 228 s | 4.2e-6 | 2.1e-4 |

ggml-cuda's larger difference is its flash attention, which stages K and V as Float16; XLA's is its GPU matrix products' lower default precision. Each is the same apple.

**Other entry points**
- `Skein\onnx\load($path)` / `save($graph, $path)`: ONNX import and export as Graphs (libskein's own reader and writer: no ONNX Runtime). Operators without a mapping (operators with results of data-dependent size such as `NonZero`, and a `Loop` with scan outputs) stay opaque nodes, which no backend runs. `Conv` and `ConvTranspose` (any rank, groups, a length of unknown size) are windows and one product; `Pad` takes negative widths, widths the graph computes, and the reflect, edge and wrap modes. Which exported architectures import and run: docs/design/compat-survey.md.
- `Skein\copy_into($dst, $src)`: copies into a tensor that exists, host or device memory.
- `Skein\load()` / `save()` / `tensors_info()`: tensor files and model directories (below). `Skein\safetensors\open()` / `save()` wrap them.
- `Skein\gguf\GgufFile` for metadata.

### Tensor and model files

libskein reads and writes these itself (no zlib, no Python):

```php
$w = Skein\load('/models/Qwen3-8B-AWQ');            // a directory, a .safetensors file or model.safetensors.index.json; .npy; .npz
$w->outputs['model.layers.0.mlp.down_proj.weight'];  // a quantised layout as one tensor under the dense name
Skein\tensors_info($path);                           // names, shapes, dtypes, layouts, files and offsets without reading
Skein\save(['a' => $t, 'b' => $expr], 'x.npz', ['compress' => true]);
Skein\save($weights, 'model.safetensors', ['max_shard_size' => '5GB', 'metadata' => ['format' => 'pt']]);
Skein\save($graph, '/out/model', ['config' => $hfConfig]); // model.safetensors + config.json with the graph in its "skein" section
$g = Skein\load('/out/model');                       // the same Graph: inputs, outputs, settings, metadata
```

- **npy / npz:** read and write. Reads C and Fortran order, big-endian, every NumPy dtype that libskein has (complex too), and stored or deflated
  members (CRC checked). Writes `.npy` byte for byte as NumPy does, and `.npz` stored or deflated (ZIP64 where needed).
- **safetensors:** read and write, sharded with `model.safetensors.index.json` like transformers. Stored tensors are views of the mapped file.
  Dtypes safetensors has no name for (4-bit, block formats) are stored as bytes with a `skein` entry in `__metadata__`.
- **Quantised checkpoints** become one tensor per weight. Where a ggml block format holds the values, they are converted to it, otherwise the
  result is the dequantisation as an Expression (`'convert' => false`: always the dequantisation). Checked against the reference libraries (vLLM,
  compressed-tensors, transformers) on synthetic tensors:

  | Layout | Converted to | Exactness |
  |---|---|---|
  | AWQ (group 32, 128) | q4_1 | within the Float16 rounding of the minimum (2.5e-4 of the largest value) |
  | GPTQ symmetric, with g_idx in order / asymmetric / 8 bit | q4_0 / q4_1 / q8_0 | exact / as AWQ / exact |
  | GPTQ act-order, AWQ group 16, MLX 2 and 8 bit | (dequantisation) | exact |
  | compressed-tensors pack-quantized sym / asym, int8 channel | q4_0 / q4_1 / q8_0 | exact / as AWQ / exact |
  | MXFP4 (gpt-oss blocks, compressed-tensors) | mxfp4 | exact |
  | NVFP4 (compressed-tensors, ModelOpt), FP8 (per tensor, channel, block) | (dequantisation) | within Float32 rounding |
  | MLX 4 bit (Float16 or BFloat16 scales) | q4_1 | exact |

- **Model directories:** `save()` of a Graph writes `model.safetensors` (weights under the names they had in the checkpoints they came from) and
  `config.json`. The file holds the Hugging Face fields you give and a versioned `skein` section: the nodes of the graph, its inputs and outputs,
  metadata and dimension bounds (the settings are a project's, not the graph's: not saved). Named operations stay named. ONNX nodes are written as their decompositions, and a
  graph with an opaque node is refused. The backend is recorded but not restored.

### Supported and verified

Tokenizers: byte-level BPE (tokenizer.json), SentencePiece/BPE and WordPiece from GGUF metadata and CLIP's BPE (vocab.json + merges.txt). All are checked against Hugging Face / llama.cpp token ids. Chat
templates: `Skein\chat\Template` renders a model's own Jinja template (from its GGUF, `chat_template.jinja` or `tokenizer_config.json`) as transformers does, and `Skein\chat\OutputParser` reads answers, reasoning and tool calls back; Go-language templates (Ollama) are not supported yet.

| Architecture | Source | Verified against |
|---|---|---|
| Llama 3.2, Mistral 7B, Qwen3 | GGUF | llama.cpp (greedy tokens identical) |
| Llama-family safetensors (SmolLM2, Llama, Mistral, Qwen2/3) | safetensors | SmolLM2 against transformers |
| Gemma 3 (sliding window) | GGUF | llama.cpp, up to 1,850 tokens of context |
| Gemma 2 (soft-capped attention and logits, alternating windows; gemma2:2b and 9b Q4_0) | GGUF | llama.cpp (greedy tokens: 9b identical or within ties; 2b under llama.cpp's CPU arbiter) |
| Phi-3.5 (fused qkv, LongRoPE) | GGUF | llama.cpp |
| Qwen3-MoE (e.g. 30B-A3B) | GGUF | llama.cpp CUDA/Vulkan |
| Qwen3.5/3.6 hybrid (gated delta rule), incl. 27B AWQ int4 and MTP speculative decoding | safetensors | transformers, vLLM (identical greedy tokens) |
| Embedding encoders: BERT (all-MiniLM, mxbai-embed-large, snowflake-arctic-embed) and nomic-bert (nomic-embed-text), `Skein\models\encoder()`; Qwen3-Embedding, `decoder_embedder()` | GGUF | llama.cpp (cosine 0.99998 and above; 0.9998 for Qwen3-Embedding Q8_0) |
| Stable Diffusion 1.x (CLIP text encoder, UNet, VAE decoder; DDIM) | safetensors (diffusers folder) | diffusers: bk-sdm-tiny, each part 1e-5 on the CPU; the 25-step image 0.016 mean difference on the 3090 at the default priority (Float32 products at `'medium'`); at `'accurate'` every ggml device's 4-step images are 2e-5 to 3e-4 from diffusers' CPU image, as PyTorch's own CUDA Float32 |

Measured on one RTX 3090, decode tok/s:
- **Qwen3.8-27B AWQ int4, ggml-cuda:** 35.8 tok/s, and 61.9 with MTP speculative decoding (k = 3); numerics `auto` (the 4-bit products as
  the loader's Q4_1 under `mixed`). The onnxruntime plugin (removed) did 40.8 and 56. The GGUF Q4_K_M of the same model: 35.7 tok/s.
- **Llama 3.2 1B Q4_K_M:** 283 tok/s on ggml-vulkan with exact numerics, and 421 on ggml-cuda with llama.cpp numerics. llama.cpp itself does 477 on Vulkan and 595 on CUDA.

## Known gaps

**Coming next**
- Full macOS/Metal support.
- A multi-machine node (skein-node).
- Generated API documentation per binding.

**Not supported yet**
- Chat templates in Go's template language (Ollama models whose GGUF has no Jinja template).
- Vision towers other than Qwen3.5/3.6/3.8's (`Skein\models\QwenVision`, AGENTS.md: Images in the prompt); video.
- Unigram (SentencePiece) tokenizers (bge-m3); WordPiece is supported (the embedding encoders).

**Slow paths and limits**
- ggml-cpu with K-quant models in exact numerics.
- The planner assumes stages run one after another. With a single sequence there is no pipelining across devices yet.
- The placement's stage estimate can jump by orders of magnitude depending on where the cuts fall (seen when the norm's lifetime was extended to
  the sum's in the cut model as well: a 64-token qwen2.5-0.5b's GPU stage estimate became 50 GB). That rule is not in; the cause is open
  (STATUS.md).
- Random numbers on ggml are computed on the host where the graph reaches them (ggml has no 32-bit unsigned integers): one wait for the device per draw, and the seed and offset must be below 2^31 there.

## Licence

Dual-licensed under the [MIT licence](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE), at your option
(`SPDX-License-Identifier: MIT OR Apache-2.0`). MIT so that code can move into projects such as llama.cpp and ggml; Apache-2.0 for its
explicit patent grant (there are no patent plans). Vendored third-party files keep their own licences: `core/include/dlpack.h` and
`plugins/pjrt/third_party/pjrt_c_api.h` are Apache-2.0.

Unless you state otherwise, a contribution you submit for inclusion is dual-licensed in the same way, without further terms. Sign off
each commit (`git commit -s`) to certify the [Developer Certificate of Origin](https://developercertificate.org/).
