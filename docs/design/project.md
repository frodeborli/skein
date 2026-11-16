# Project: where you decide which resources a program may use

Status: built (rounds 48 to 60). Written as a design in round 47; the notes "Changed in implementation" and the status notes of section 10
say what was built differently. Since round 60 the Project is the runtime of every recipe and the one place for devices **and** settings
(section 1, "Settings"). Code marked *pseudocode* uses models Skein does not have yet.

## The problem in one paragraph

Today every Skein graph plans for itself. `placement()` looks at the devices, subtracts what the backend needs for its own bookkeeping, and
splits the graph over what is left. That works for one model. It breaks as soon as a program uses several models: a text-to-image pipeline
(a text encoder, a UNet run thirty times, a VAE decoder, an upscaler), or a chat model next to a batch job. Each graph plans as if it owned the
machine; the second one to start finds the card full and fails, or both fit only because the user hand-tuned memory caps. PyTorch has no
answer: it hands out memory until CUDA says no. The tools people actually use each grew their own substitute: ComfyUI's
`model_management.py` (load a model to the GPU when a node needs it, unload others when it does not fit, with a "low VRAM" mode that streams
layers), vLLM's memory manager (claim 90% of the card at start, carve it into KV-cache blocks), and Accelerate's `device_map` (the user
writes which layer goes to which device). They are all hand-built, and none of them plans more than one model at a time.

A **Project** is the place where you say which resources the program may use, and the thing that shares them out between the graphs
attached to it. Frode's words: "where you decide which resources are available to work with"; a graph attached to a project "borrows
resources when it begins computing, but those resources can be reclaimed by the project when another graph needs them".

It becomes Skein's fifth core concept:

| Concept | What it is |
|---|---|
| Buffer | bytes on a device |
| Tensor | a Buffer with a dtype, shape and strides |
| Expression | a lazy computation |
| Graph | named Expressions, compiled and run |
| **Project** | the runtime: it runs Expressions and Graphs (recipes) on its devices under its settings, and shares the devices and memory between them |

The audience this is for, besides Skein's existing users: people who build ComfyUI workflows. They are already wiring models together
(a CLIP node into a sampler into a VAE decode) without thinking of it as "model wiring". A Project is that wiring made explicit, with the
memory juggling done by a planner instead of by trial and error.

## 1. What a Project owns

### Devices and memory budgets

A project lists the devices it may use and how much of each:

```php
$p = new Skein\Project(devices: [
    'ggml:ggml-cuda:0'   => ['budget' => '20G', 'reserve' => '2G'],   // the 3090: use 20 GB, never the last 2 GB (the desktop)
    'ggml:ggml-vulkan:1' => ['budget' => '7G'],                       // the old 8 GB card
    'cpu'                => ['budget' => '32G', 'role' => 'overflow'], // host RAM: where evicted weights wait
], spill: '/var/tmp/skein-spill');                                     // disk, the last resort for weights that exist nowhere else
```

- `budget` is the most the project will ever hold on the device. `reserve` is memory the project leaves free even if the card reports it
  as free: the desktop, a browser, a game. A device with neither gets "what the device reports free when the project opens, minus the
  backend's workspace" (today's behaviour).
- Two names for one physical card (`ggml-cuda:0` and `ggml-vulkan:0` on the same 3090) share one budget, exactly as placement already does
  with `physical_id`.
- `role: 'overflow'` marks a device as a place to *keep* things (evicted weights, kept-apart tables) rather than a place to compute. The CPU
  can still compute (it is a ggml device), but the planner prefers not to.
- `spill` is a directory. Weights that were loaded from a file never need it (the file is their copy); only weights that exist nowhere
  else (trained, merged, or quantised at load) are written there when even the overflow device is full.

### Settings

*(Round 60.)* Expressions and Graphs are pure recipes: they say what to compute. The project is the runtime, and the one place where both
the devices and the settings are given. A recipe has no backend, context or settings of its own any more.

```php
$p = new Skein\Project('cuda:0=20G, cpu:overflow', prefer: 'speed', maxBatch: 8);   // devices and the settings of everything it runs
$y = $p->compute($graph, ['x' => $x]);                                               // the first compute attaches the recipe (rank 'normal')
$p->add($graph, name: 'encoder', rank: 'interactive', matmulPrecision: 'high');      // a recipe's name, rank and settings of its own
$p->settings($graph);   // key => ['value' => ..., 'source' => 'add()' | 'new Project()' | 'what prefer implies']
echo $p->explain($graph);
```

The settings: `prefer`, `matmul_precision`, `deterministic`, `fused_kernels`, `require_kernels`, `numerics`, `batching`, `max_batch`,
`max_batch_tokens` (the policy: every plan of the recipe gets them), and where it runs: `backend`, `placement`, the backend's options
(`option.<key>`, e.g. `async_min_ns`, `devices`, `simulate`), and the project's devices. `add()` also takes `devices` (names: budgets stay the
project's), `stage.<index or device>.<max_batch | max_batch_tokens | numerics>` (PHP: `stages:`) and `runs_per_round`.

**Where a value comes from, in this order:** an operation's own setting (a MatMul's `precision`) > the recipe's `add()` > the project's
(`new Project(...)`) > what `prefer` implies. That is the whole rule. `settings()` and `explain()` name each value's source; a malformed value
is refused naming the source and the bad part ("add(): prefer is 'speed', 'balance' or 'accuracy', not 'quick'") and changes nothing.

A change (a second `add()`) applies from the recipe's next run: the recipe then runs as a graph of its own with the new settings (planned
again where they differ; `stats()` counts from there); calls in flight finish under the old ones. A string setting of `''` (a stage setting of
null in PHP) removes the recipe's own value. A model takes its settings when it is attached (`Skein\models\load(..., project:, settings:)`,
`Project::load()`), and they do not change. A Trainer takes `project:` and `settings:` for its training graph; a `Checkpoint` records the
graph's resolved settings (the `policy` of `stats()`), and `Trainer::resume()` adds the graph with them, so a resumed run continues under the
same settings even if a later Skein's `'speed'` means something else.

#### What prefer means

`prefer` is `'speed'` (the default: `SK_PREFER_DEFAULT`), `'balance'` or `'accuracy'`: a soft choice among defined meanings, resolved per
backend and device, which may change in later versions as faster methods appear. Today (core/src/graph.cpp, `resolve_policy`):

| implies | speed | balance | accuracy |
|---|---|---|---|
| `matmul_precision` (Float32 products) | `'medium'` (BFloat16 inputs, Float32 sums) | `'high'` (TF32-class) | `'highest'` (Float32) |
| `fused_kernels` (kernels with a tolerance contract: cuDNN's and ggml's fused attention) | on | on | off: the decompositions |
| `deterministic` | off | off | on |
| `numerics 'auto'` of a quantised model | `'mixed'` on a device with integer products of Q8_1 activations (ggml-cuda, ggml-cpu), else `'exact'` | `'exact'` | `'exact'` |
| the training dtype (skein-std's `Trainer`, `training_precision()`) | half precision unless the device's Float32 products are 2.5x as fast (a close first measurement is measured longer; still close: half); BFloat16 unless it runs under half of Float16's speed, else Float16 with a loss scaler; measured once per device, driver and Skein build (cached) | Float32 (TF32-class products) | Float32 |

Not implied by prefer: `batching` (`'dynamic'`), `max_batch` (8), `max_batch_tokens` (0: no cap), `numerics` (as written), `require_kernels`
(off). Each implied value can be set on its own.

**deterministic.** `deterministic: true` asks that a recipe's results repeat bit for bit, run after run, on the same machine, build and
settings. It costs speed, so it is off by default and only some runs need it. Turn it on for:

1. comparing training runs (two runs that differ only in what you changed);
2. reproducing a bug (the same NaN at the same step);
3. sharing a seed and settings with someone on the same machine;
4. resuming exactly (the resumed losses are those of the run that was not interrupted).

What it means and costs per backend, measured:

- **Dynamic batching** (every backend): a deterministic recipe's calls do not coalesce. In a batch a row's numerics depend on its batch
  partners (a product over 4 rows may sum in another order than over 1); batched results equal the solo run within the operations' contracts,
  not bit for bit.
- **ggml.** A recipe run alone repeats bit-identically in practice (Stable Diffusion at 512 x 512, 3 runs in each of 2 processes, on CUDA and
  on Vulkan), but ggml does not promise it. The plugin's own Q4_K product (marlin, used by `numerics 'mixed'` on ggml-cuda from 3 to 32 rows)
  adds its partial sums in a run-dependent order unless deterministic; deterministic it adds them in a fixed order (+11% a product at 1 row
  to +87% at 32 on the 3090; docs/design/marlin-q4k.md). Under `'accuracy'` the fused attention is also replaced by its decomposition.
- **pjrt (XLA).** Training under `'speed'` drifts run to run from about step 8 (operations that accumulate in a run-dependent order: atomics
  such as the embedding gradient's scatter-add, reductions XLA splits across blocks; and each compile picking its own GEMM algorithms:
  plugins/pjrt/NOTES.md, round 22). `deterministic: true` compiles with XLA's deterministic ops and the decomposed attention (XLA 0.12's cuDNN
  attention backward fails under them): bit-identical runs, at a cost of 10-14% tokens/s (SmolLM2 full fine-tune).
- **reference.** Always deterministic.

### Devices: the devices string

`new Project($devices)` takes the devices as one string (or an array, below): entries separated by commas, each `target[=budget][:role]`.

- **target**: a device, `ggml:ggml-cuda:0`, `cuda:0`, `vulkan:1`, `cpu` (`Skein\devices()` lists them), or `rpc://host:port`: the device of
  a ggml-rpc server the ggml plugin connected (`SKEIN_GGML_RPC`; its physical id is `rpc://host:port#index`).
- **budget**: a size (`20G`: at most that), a share (`90%` of the device's memory) or `-2G` (all but that).
- **role**: `compute` (the default) or `overflow` (host memory that keeps weights moved off a device).
- `''` (the default): every device found; the backends choose.

`'cuda:0=20G, vulkan:1, rpc://10.0.0.5:50052=600M, cpu:overflow'`. With compute devices other than the CPU, the project's recipes run there:
one is a pin (the backend and its device), several a placement over them. The array form is target => `['budget', 'fraction', 'reserve',
'role']` (section "Devices and memory budgets" above). A malformed entry is a `ValueError` naming it ("new Project(devices: ...):
'cuda:0=lots': 'lots' is not a budget ..."); nothing is changed.

### The C API, and PHP as a thin layer

The Project's semantics live in libskein, so the Python, Node and Rust bindings to come get the same behaviour from the core; ext-skein only
turns named arguments into these calls (core/include/skein.h, "Round 60"):

- `sk_project_set_setting(p, key, value, source)`: a setting of the project (value `""`: unset); `source` is the words `settings()` shows.
- `sk_project_set_devices(p, devices, source)`: the devices string.
- `sk_project_add(p, recipe, name, rank, kv, n, source)`: a recipe's name, rank and settings of its own (`"key=value"`; empty value: unset).
  The entry goes with the recipe (the project does not hold it).
- `sk_project_graph(p, recipe, &out)`: the graph p runs for the recipe: made on first use, kept with the recipe, made again when the
  project's or the recipe's settings change. This is the implicit attach.
- `sk_project_settings(p, recipe, &json)`, `sk_project_explain(p, recipe, &text)`: the settings with their sources, as JSON and in words.
- `p = NULL` is the default project. Its setters (`sk_project_set_setting`, `_set_devices`, `_set_device`, the lease timeout, hold
  window, spill and cache directory, movable) fail with `SK_E_STATE`; `sk_project_add` works there (a recipe's settings in the default).

### Ranks

Each recipe in a project has a rank: `interactive`, `normal` (default) or `background`. The rank decides who waits and whose memory is taken
first (section 2). It is given with `add($recipe, rank: ...)` or `Project::load(..., rank: ...)`.

### Shared caches

Things that are per machine, not per graph, move under the project:

- the device profile (`profile.json`: measured bandwidth and speeds) and its fingerprint;
- `placement-learned.json` (measurements of devices without a profile entry);
- `tune.json` (autoTune's results per model and target);
- compiled plans (the backend caches under `SKEIN_CACHE_DIR`).

Today these live in `~/.cache/skein`. The default project keeps them there. A project with a folder (section 7) can keep its own copy so a
shared project brings its tuning along, but reads the machine's profile when the fingerprint matches.

## 2. Leases: borrowing and giving back

### Three kinds of memory

What a graph holds on a device falls into three kinds, and the rules differ:

| Kind | Examples | Lifetime | Can the project take it back? |
|---|---|---|---|
| **Working memory** | activations, temporaries, the backend's scratch | one run | it is freed at the end of the run anyway |
| **Weights** | a model's parameters, a dequantised weight | as long as the graph exists | yes, between runs: they can be put back |
| **State** | KV caches, slot pools, recurrent states, optimizer moments | across runs, owned by a sequence or a training run | only by moving it, never by dropping it |

### A lease

Every `compute()`, every Generator step and every Trainer step is a *run*. At the start of a run the graph asks the project for a lease:
the working memory its plan needs plus residency for its weights and state on the devices of its plan. The lease is held for the run and
given back at its end.

- Working memory is returned to the project at the end of the run (the project may keep the allocation pooled for the next lease of the
  same size, so a decode loop does not allocate per token).
- Weights stay where they are after the run, as a **soft claim**: nobody pays to move them, and the next run of the same graph finds them
  in place. A soft claim is the thing the project reclaims when another graph needs room.
- State stays where it is, as a **hard claim** while it is live (a sequence holds a slot; a Trainer has optimizer moments).

> **Changed in implementation (round 48).** The lease is checked *after* the plan is compiled, not before: ggml puts a plan's weights on the
> device when it compiles it, and only then does the backend know what the plan needs. A refused run therefore gives back the weights its
> compile uploaded (they are dropped, unless another graph shares them; its next run brings them back). A compile that runs out of device
> memory in a project is turned into the same `DoesNotFitException` with the holders listed. Working memory is counted per device as the
> **largest** working memory of the graphs there, not their sum: ggml's plans on one device share one graph buffer, each using it in turn.
> Weights are counted per weight buffer, so the prefill and decode graphs of one model, which share their weights, count them once; state
> tensors (a KV cache bound to two graphs) likewise. Leases are counted (running, runs) but never wait (step 6).
>
> **Changed in implementation (round 49).** In a project made with `new Project(...)` every run takes a *turn* on each physical device of
> its plan: one run at a time per device, granted by rank, then first come first served. (The default project schedules nothing; it
> only checks budgets once some are set, so code without a Project runs exactly as before.) A run that cannot have its turn or its memory
> yet becomes a waiting job; in a fiber it suspends through the waiter, without fibers `compute()` blocks. A higher-ranked graph that has
> just ended a run keeps the device for a short **hold window** (twice the gap it usually leaves between its runs, between 0.5 ms and
> 50 ms): without it a decode loop and a background job strictly alternate, because the chat's next token is asked for a moment after
> its previous run ends. A Generator writes its inputs to the device before it asks for its lease, and a write to a device waits,
> blocking the process, for what runs there; a fiber's run therefore asks for its turn only after the run in flight on that device ends.
>
> **Changed in round 50.** That ordering is fixed for models in a project: their Generators keep the token, the position and the next
> token in host memory (the run copies them to the device in its turn, on the device's worker thread), and `reset()` zeroes the states
> with a run of the project instead of a copy. A fiber's run now asks for its turn at once and waits in the queue while another runs.
> (Generators outside a project are unchanged.)
>
> **Changed in round 52: an explicit hold window.** The automatic window depends on timing: how fast the machine gets to the model's next
> run. `new Project(holdWindow: s)` / `setHoldWindow(s)` (C: `sk_project_set_hold_window`) sets it: after any model's run the device is
> kept that long for that model's next run, against models of its rank or lower, and that next run goes before the leases of its rank
> waiting there. Either way the window is the last model's on that device: another model's lease since ends it. The others wait it out
> after the model's last run, so a long window suits models that run in a sequence (a sampler's steps). The tests that check the order of
> turns (waiting and refusal, priorities) set one, so they assert the order and not the clock.

### Safe points

The project only ever reclaims memory **between runs**. That is a safe point: no kernel is running, nothing the graph will read is in flight.
Concretely:

- `compute()`: between two calls.
- Generator: between two tokens (or two speculative rounds), and between prompt chunks.
- Trainer: between two optimizer steps.
- A UNet sampling loop of 30 denoising steps is 30 runs (each step is one `compute()`), so it has 29 safe points inside it.

Never mid-kernel, never between two operations of one run. A single run that is very long (one huge prefill) is not interrupted; that is
what prompt chunking already exists for. (This matches "resumable jobs" in `accelerator-ideas.md`: safe points are its checkpoints.)

### Eviction

When a lease asks for memory the device does not have free within the budget, the project looks for soft claims to take back. The rules,
in order:

1. **Never** take memory from a graph that is running (holding a lease) right now.
2. Only weights are evicted. State is never dropped. It is moved only under rule 6.
3. Candidates are ordered by:
   1. **rank**, lowest first (background before normal before interactive);
   2. **cost to restore**, cheapest first, in seconds: bytes divided by the bandwidth from where it would go back to where it is.
      A weight loaded from a file that is still mapped costs one read from the page cache or disk. A weight that would go to host RAM
      costs one host-to-device copy. A weight that would go to the spill directory costs a disk write now and a disk read later, so it
      is the most expensive;
   3. **last used**, oldest first.
4. An evicted weight goes to the cheapest place that has room: dropped, if a file holds it unchanged; else the overflow device; else the
   spill directory.
5. Eviction stops as soon as the lease fits. The project evicts whole graphs' weights per device rather than single tensors, so a model
   is either resident on a device or not. (Partial residency, keeping half of a model's layers, is what the planner's "kept apart" stores
   and pipelines already do inside one graph; the project does not slice further.)
6. State of an **idle, lower-ranked** graph may be moved to the overflow device at a safe point, if evicting weights was not enough.
   The graph's next run moves it back before it starts. This is how a paused background job gives room to an interactive one without
   losing its KV caches.

When the evicted graph runs again, its lease brings its weights back the same way (rules 1–5 apply to whoever is in the way).

> **Changed in implementation (round 49).** Rules 1–5 are built; rule 6 is step 7. The candidates are the idle graphs with weights on
> the device that share none of them with the graph asking; they are ordered by rank, then "dropped or kept in host memory" before "written
> to the spill directory", then the measured cost to bring them back (bytes, until a restore on that device was timed), then least recently
> used. Whole models go, per device. **Dropping** frees the weights that ggml reads unchanged from a captured host tensor (the mapped
> file) and keeps in host memory only those it transformed on upload (a few KB of a quantised model; a dequantised weight in full).
> A model goes to the **spill directory** (`new Project(spill: $dir)`) when keeping it in host memory would exceed the overflow device's
> budget (`['cpu' => ['budget' => ..., 'role' => 'overflow']]`), or when the device shares its memory with the host. On a device whose
> memory *is* host memory (the CPU, Apple's unified memory, physical id `host`), moving weights to host memory frees nothing, so there
> only dropped (or spilled) bytes count as made room, and `explain()` says so. Every move, and every restore with its measured time, is an
> event in `explain()`. Round 48's `reside('drop')` dropped nothing (it looked at the program's captured tensors after the compile, when
> they are no longer set); fixed, with a test that a dropped model keeps less than 5% of its weights in host memory.
>
> **Changed in round 50 (step 7, rule 6).** Built: when moving weights off is not enough, the state of an idle model of a *lower* rank than
> the one asking (its KV caches, slot pools, recurrent states) moves to host memory, whole per device, and comes back when its next run is
> granted, bit-identical. ggml moves a state tensor by copying it to host memory and freeing its device buffer; the tensor object stays the
> same (its DLPack handle points at the plugin's record, not at device memory), and any later use of it, inside or outside a project, brings
> it back first. Not on unified memory (it would free nothing), and not beyond the overflow device's budget (state is never written to the
> spill directory). A model never makes room for itself: its own graphs (a Generator's step and its reset) are not candidates.

> Not in the design: **cached plans of graphs that are gone.** The process's plan cache keeps a compiled plan (and with ggml its weights
> on the device) after the graph that made it is gone, so the next graph of the same model and structure compiles nothing. Those plans
> belong to no project. A compile that runs out of device memory now frees the cached plans no graph uses before it evicts anything or
> fails; without that a card ran out after about a dozen models loaded and released in turn.

### Rank, dynamic batching and slot pools

- **Within one graph** nothing changes. Dynamic batching coalesces the concurrent calls of one graph into one run, and the run is one lease.
  Slot pools are state of their Generator's graph.
- **Between graphs on one device**, the project grants leases in rank order. If an interactive graph asks for a lease while a background
  graph is running, the background graph finishes its current run (its safe point comes at the end of the run) and then waits. Graphs of
  equal rank are served first come, first served.
- The background graph's slot pool memory is a hard claim while its sequences live. If the interactive graph needs that memory, rule 6
  moves the idle pool to host RAM, never discards it.
- A slot pool's size is fixed when it is made (as today). The project does not shrink a pool. A future `slots => 'auto'` could take the
  project's free budget into account instead of the device's free memory, but it remains a choice made when no sequence holds a slot.

### When even eviction cannot make room

- If the lease could never fit, even with every other graph evicted (the request is larger than the device's budget), the run fails at once
  with `Skein\DoesNotFitException` and a plain-words reason: *"The UNet needs 11.2 GB on the 3090 (weights 5.1 GB, activations 6.1 GB at
  1024x1024); this project allows 20 GB there, but the 3090 is also the only device in the plan. Smaller images, the old card as a second
  stage (devices: ...), or 'Float16' weights would fit."*
- If it would fit once other graphs finish their runs, the run **waits** for the next safe point of the graph in the way, up to a timeout
  (the project's `leaseTimeout`, default 30 s), then fails with the same exception listing who held what: *"Waited 30 s for 9.2 GB on the
  3090. Held: 'chat' (interactive, running for 31 s, 11.0 GB of weights and 2.1 GB of KV cache); 'clip' (normal, idle, 1.4 GB, not
  evicted: the overflow device is full)."*
- A waiting lease in a fiber suspends through the existing waiter, so other fibers run meanwhile. Without fibers, `compute()` blocks.

> **Changed in implementation (round 49).** As described, with `leaseTimeout: 0` meaning "never wait: refuse at once". A waiting fiber
> that is cancelled (the waiter throws) leaves the queue. Dynamic batching: the calls of one graph that queue while its run waits for its
> turn become one run when the turn comes (one lease, as above); slot pools are state, so they are never moved off (rule 6 is step 7).
> The refusal names the device and every holder: *"'late' (background) waited 0.001 s for its turn on ggml-cuda:0 (the project's lease
> timeout is 0.001 s). On ggml-cuda:0: 'busy' (background, running: weights 1.84 GB, state 48 MB, working memory 126 MB). To run it
> sooner: give it a higher rank, give the project more memory there, or a longer lease timeout."*

## 3. Placing all graphs of a project together

> **Changed in implementation (round 50), a first version.** Built for the graphs that are placed over several devices
> (a project of several devices, or the backend `'auto'` with the option `devices`): the project arranges them before each is placed. Models are ordered by how often they
> run: runs per round where `Project::setRunsPerRound($name, $n)` gives it, else their leases in the last 30 s; a model keeps its place
> until another runs half as often again (no flapping), then the higher rank, then the one attached first. In that order each model gets
> what is left of each fast device's budget (or of 96% of its memory without one): a model that fits takes what it needs, the first that
> does not fit gets the rest and its slower devices the remainder, the ones after it none of that device. The result is the placement cap
> per model and device (`project_caps`), so a change compiles new plans; the arrangement is kept while the members, the budgets and the
> order stay the same.
>
> **Round 51: the cost model.** A model that does not fit next to the ones before it is placed one of two ways, whichever costs less per
> round: on the slower devices (and what is left of the fast one), its runs take longer: its runs per round times the difference between a
> run placed that way and a run with the fast device's whole budget, both by the placement's own estimate (planned, not compiled; its
> transfers between stages included); or swapping: it gets the fast device's whole budget, and the eviction moves it and the models in its
> way on and off: its bytes and what it pushes off, over the measured restore rate (else the device's link from the profile), times how
> often it follows another model's run per round. A round is the hinted one (`setRunsPerRound()`: each model swaps at most once per
> round), else the last 30 seconds, counted. Measured where possible: once a model has run eight times under an arrangement, its measured
> seconds per run replace the estimate of that arrangement, and the other is scaled by the estimates' ratio (a ratio holds better than the
> estimates themselves, which a default profile makes far off). A counted model that has run is moved only by its measurements, never by
> the estimates alone. `explain()` gives the numbers per model ("On ggml-cpu:0: about 1.6 s more per 30 s (16 runs at 107 ms instead of
> 3.9 ms). Swapping: about 4.5 s per 30 s (3 swaps of 2.61 GB …). Chose ggml-cpu:0"). Models pinned to one device are arranged too when
> the user allows it: `Project::load(..., devices: 'any')` per model, or `new Project(movable: true)`; skein-std's Generator then places
> them over their device, the project's other devices and the CPU. Without it they keep their device, swap when they must, and
> `explain()` says that allowing it would avoid that.

Round 41's planner splits one graph across devices: a minimum cut, store devices for tables that are only looked up, stages in program
order. A project adds one level above it: which graphs get which devices, given how often each one runs.

### The idea in one example

A text-to-image workflow, per image: the text encoder runs once, the UNet runs 30 times, the VAE decoder runs once, the upscaler runs once.
The UNet is 94% of the work. So:

- the 3090 should hold the UNet, always, and nothing should ever evict it during a batch of images;
- the text encoder, the VAE and the upscaler go to the old 8 GB card if they fit there, so they never displace the UNet;
- if the old card cannot hold all three at once, they take turns on it. Swapping a 170 MB VAE in once per image costs about 20 ms over
  PCIe, nothing next to 30 UNet steps.

The cost the planner minimises is the expected time of one round of the workflow:

```
sum over graphs:  runs_per_round(graph) * run_time(graph on its devices)
                + transfers between graphs (the text embedding into the UNet: kilobytes; the latent into the VAE: megabytes)
                + expected restores (a graph that cannot stay resident pays its load time every round)
```

subject to each device's budget at every moment (graphs that never run at the same time may share memory: the project knows the order of
a round from the runs it has seen).

### Where `runs_per_round` comes from

- **Observed.** The project counts runs per graph. After the first image it knows the UNet ran 30 times per text-encoder run. Plans are made
  again when the counts change much.
- **Declared.** A hint (`add($recipe, 'unet', runsPerRound: 30)`, `setRunsPerRound()`) for the first round, before anything was observed.

### What stays as it is

Each graph's own placement still uses the existing planner. The project gives each graph its set of devices and its budget on each, and the
graph places itself within them: the UNet may still pipeline over the 3090 and the old card if it alone does not fit the 3090. The project
plan is a layer above, not a replacement.

### Rules of thumb the planner should reproduce

- The fastest device gets the graph that runs most often per round (the UNet, a decode loop).
- A slower device gets what runs once per round or rarely (encoders, decoders, upscalers, a safety classifier), or what barely changes the
  time of a round.
- An old card is worth adding for its memory even if it is slow: everything it holds is something the fast card never has to swap.

## 4. The default Project: simple code needs no Project code

```php
$model = Skein\models\load($dir);
$gen = new Skein\models\Generator($model, maxLen: 512);
foreach ($gen->generate($prompt, 64) as $t) echo $tok->decode([$t]);
$y = $graph->compute(['x' => $x]);          // Project::default()->compute($graph, ['x' => $x])
```

Every recipe that is not run in a project of its own runs in the **default project**: `Skein\Project::default()`, made on first use with
every device Skein finds and the default settings. `Graph::compute()`, `computeInto()` and `Expression::compute()` are exactly
`Project::default()->compute($this, ...)`. With one model this behaves as a program without projects would. `explain()` shows its devices
and settings ("devices: every device found (autodetected)", "prefer: not set (the default: speed)").

Nothing changes the default project: it has no setters (devices, settings, budgets, lease timeout, hold window, spill, cache directory,
movable all refuse, naming why). A program that wants other devices or settings makes a Project of its own and runs its recipes there;
`Project::default()->add($recipe, ...)` gives one recipe settings of its own in the default, as in any project.

> **Changed in implementation (round 48).** The default project has **no budgets**: it only counts its graphs. Today's budget (free memory
> minus the workspace) is what the backend and placement already enforce, and a second check of the same thing could only refuse runs that
> work today. It schedules nothing (no turns, no arrangement); its listing (`Project::default()->memory()`) is what it adds. The rank of a
> graph is called **rank** (`'background' | 'normal' | 'interactive'`).
>
> **Postponed (round 60).** Configuring the default project from outside (environment variables, php.ini) waits until the API surface is
> complete.

## 5. Where it lives

### In the C core

The project lives in libskein, next to the planner and the plan cache, so Python and Node bindings get the same behaviour and two bindings in
one process share one project. A sketch of the ABI, in the style of the existing `sk_context_*` calls:

```c
typedef struct sk_project sk_project;

sk_status sk_project_create(sk_project **out);
sk_status sk_project_default(sk_project **out);                     /* the implicit one (retained) */
void      sk_project_retain(sk_project *p);
void      sk_project_release(sk_project *p);

sk_status sk_project_set_device(sk_project *p, const char *target,  /* "ggml:ggml-cuda:0", "cpu" */
                                uint64_t budget_bytes, uint64_t reserve_bytes, int role /* SK_ROLE_COMPUTE | SK_ROLE_OVERFLOW */);
sk_status sk_project_set_spill(sk_project *p, const char *dir);
sk_status sk_project_set_lease_timeout(sk_project *p, double seconds);

sk_status sk_project_attach(sk_project *p, sk_graph *g, int rank /* SK_RANK_INTERACTIVE | _NORMAL | _BACKGROUND */,
                            double runs_per_round /* 0: unknown */);
sk_status sk_project_detach(sk_project *p, sk_graph *g);

/* leases are taken and returned inside sk_graph_run(); these exist for bindings that run several graphs as one unit (a pipeline stage) */
sk_status sk_project_lease_begin(sk_project *p, sk_graph *g, double timeout_s, sk_lease **out);
void      sk_project_lease_end(sk_lease *l);

sk_status sk_project_plan(sk_project *p);                             /* the joint placement, made again on demand */
sk_status sk_project_explain(sk_project *p, char **json_out);         /* where everything is, what was evicted, why */
sk_status sk_project_on_event(sk_project *p, void (*cb)(const sk_project_event *, void *), void *user);   /* evict, restore, wait */
```

A plugin needs one new capability: to move a resident weight buffer to another place and back (today a plan's weights are uploaded once at
compile time). ggml has what it needs (buffers per backend, `ggml_backend_tensor_copy`). A plugin without the capability can still be part
of a project; its weights are just never evicted (they count as hard claims).

> **As built (round 48).** The ABI is smaller than the sketch above, which stays the target: `sk_project_create/default/retain/release`,
> `sk_project_set_device(p, target, budget, fraction, reserve, role)` (bytes and a fraction, the smaller wins, never the last `reserve`
> bytes), `sk_project_attach(p, g, name, rank, &out)` (a new graph, as the other `sk_graph_with_*` calls make; there is no detach: release
> the graph; round 60 replaced it by `sk_project_add` and `sk_project_graph`, section 1, "The C API"), `sk_project_json()`, plus `sk_graph_memory(g)` (the last run's memory per device by kind) and `sk_graph_reside(g, where)`.
> Leases are taken inside `sk_run()`; there is no public lease call yet. Two plugin entries were added to `sk_backend`:
> `plan_memory_kinds` (weights and working memory, the weight buffers by id, whether they are on the device) and `plan_reside`
> (`SK_RESIDE_DEVICE | HOST | DROP`). In ggml a plan's own weight buffer is freed and its tensors placed again on the way back; every
> tensor of another plan that points into it (shared weights, views) is pointed at the new memory. `DROP` keeps in host memory only the
> weights that were transformed on upload (dequantised, transposed); those uploaded as they are from a mapped file are read from it again.
> On ggml-cpu `HOST` changes nothing (the weights are in host memory already). On Apple's Metal the copy and free do happen, but unified
> memory means the total RAM in use stays the same: `HOST` is not a way to free memory there, only `DROP` of file-backed weights is.

### Two processes on one GPU

Out of scope. A project shares resources between graphs of **one process**. Two Skein processes on one card each see only what the driver
reports free, as today, and the `reserve` setting is how a user leaves room for the other one. Sharing across processes needs a daemon that
owns the device and serves runs to clients. That is skein-node's job, and the project's lease protocol is designed so it can later be
spoken over a socket (a lease is a request for bytes on a device with a rank and a timeout, nothing process-local).

## 6. How it relates to what exists

- **Settings** *(round 60)*. The project is the one place for them (section 1, "Settings"), with where a recipe runs (backend, devices,
  placement): its constructor and `add()`. Recipes carry none.
- **Graph and Expression.** Recipes. `$p->compute($recipe)` attaches one by itself; `$p->add($recipe, ...)` names, ranks or configures it;
  `$p->load($dir)` loads a model with every graph it makes in the project. Recipes not run in a project of their own use the default project.
- **placement().** `$p->placement($recipe)`: unchanged for one graph, with one difference: it plans within the budgets the project gives
  the graph, not the device's free memory. `$p->explain()` is the new project-level report (section 8).
  > **Not yet (round 48).** Placement does not read the project's budgets; a placed graph's lease is checked against them after it is
  > placed. `memory()` (on a Graph and on a Project) is the report for now; `explain()` comes with joint placement (step 8).
- **Generator.** Each token is a run, so each token is a lease. Its states (KV caches, slot pools) are hard claims. A Generator made from a
  model in a project runs in the same project.
- **Trainer.** Each step is a run. Optimizer moments and Float32 master weights are state. A Trainer takes `project:` (and `settings:`
  for its training graph) next to `devices:`. Training a model while serving another from the same project is the two-LLM example below with a Trainer in place of
  the batch job.
- **Device profile and autoTune.** Read and written through the project (section 1). `autoTune()` tunes for the devices the project gives
  the model, which is what the user wants (tuning for a card the model will never get is wasted).

## 7. Optional: a Project folder

A project can be saved as a folder, and opened again or shared:

```
my-workflow/
  project.json        devices (by physical id and name), budgets, reserve, spill, the settings, the models and their ranks and hints
  models/             model files, or a models.json of paths and hashes when the files live elsewhere
  tune.json           autoTune results for these devices
  checkpoints/        what Trainer::save() writes when the project has a folder
  runs/               one line per round: what ran where, time, evictions (explain() output, appended)
```

```php
$p = Skein\Project::open('my-workflow');   // devices that are not here are left out, and explain() says so
$p->save();
```

That is all. No experiment tracking, no metrics database, no UI: the folder is plain files a person can read and commit. A shared folder
opened on another machine re-plans for that machine's devices; its `tune.json` entries for devices that are not there are kept but unused.

## 8. The PHP API, worked through

### A text-to-image pipeline on a 3090 plus an old 8 GB card

*Pseudocode*: Skein has no CLIP, UNet or VAE models yet. The shape of the code is the point. Model sizes are typical of SDXL in Float16.

```php
use Skein\Project;

$p = new Project(devices: [
    'ggml:ggml-cuda:0'   => ['budget' => '22G', 'reserve' => '2G'],   // RTX 3090 (24 GB)
    'ggml:ggml-vulkan:1' => ['budget' => '7G'],                       // GTX 1080 (8 GB)
    'cpu'                => ['budget' => '24G', 'role' => 'overflow'],
]);

$clip    = $p->load('models/clip-l+bigg', rank: 'normal', runsPerRound: 1);     // text encoders, 1.6 GB
$unet    = $p->load('models/sdxl-unet',   rank: 'normal', runsPerRound: 30);    // 5.1 GB
$vae     = $p->load('models/sdxl-vae',    rank: 'normal', runsPerRound: 1);     // 0.17 GB, but 3.4 GB of activations at 1024x1024
$upscale = $p->load('models/4x-esrgan',   rank: 'normal', runsPerRound: 1);     // 0.07 GB, 2.8 GB of activations at 2048x2048

foreach ($prompts as $i => $prompt) {
    $cond   = $clip->encode($prompt);                       // one run
    $latent = new Skein\RandomNormal([1, 4, 128, 128], seed: $i);
    foreach ($scheduler->steps(30) as $t) {                 // 30 runs, a safe point between each
        $latent = $scheduler->step($unet($latent, $t, $cond), $t, $latent);
    }
    $image = $vae->decode($latent);                         // one run
    if ($upscaleWanted) $image = $upscale($image);          // one run
    save_png($image, "out/$i.png");
}

echo $p->explain();
```

What `explain()` prints after the second image (the first image was planned from the hints; the second from observed runs):

```
Project: 3 devices, 4 graphs, 2 rounds observed (1 text encode, 30 UNet steps, 1 VAE decode, 1 upscale per round).

Where everything is
  RTX 3090 (ggml-cuda:0)       budget 22.0 GB, 2.0 GB reserved for the desktop
    sdxl-unet      5.1 GB weights, 6.1 GB working memory per step     runs 30 times a round: kept here, never evicted in a round
    free           10.8 GB
  GTX 1080 (ggml-vulkan:1)     budget 7.0 GB
    clip-l+bigg    1.6 GB weights                                     runs once a round
    sdxl-vae       0.2 GB weights, 3.4 GB working memory              runs once a round
    4x-esrgan      0.1 GB weights, 2.8 GB working memory              runs once a round
    (the three never run at the same time: their working memory is the same 3.4 GB, used in turn)
  host RAM (overflow)          budget 24.0 GB
    nothing

Why
  The UNet is 94% of a round's work (30 of 33 runs, each the largest), so it has the fastest device to itself.
  The encoders, the VAE and the upscaler fit the old card together (5.2 GB of 7.0 GB at the largest moment); on the 3090 they would
  cost 0.4 s a round less compute but would share memory with the UNet's working memory.
  Hand-overs: the text embedding to the 3090 (0.6 MB, once), the latent to the GTX 1080 (0.5 MB, once).

Time per round (estimated / last measured)
  text encode 0.21 s / 0.19 s    UNet 30 x 0.29 s / 30 x 0.31 s    VAE decode 0.62 s / 0.66 s    upscale 0.80 s / 0.85 s
  round 10.1 s / 10.9 s

Events
  round 1   loaded clip-l+bigg on ggml-vulkan:1 (0.9 s from disk)
  round 1   loaded sdxl-unet on ggml-cuda:0 (2.6 s from disk)
  round 1   loaded sdxl-vae, 4x-esrgan on ggml-vulkan:1 (0.2 s)
  round 2   nothing moved
```

And the same workflow with a 12 GB upscaler that does not fit the old card next to the others (for example a diffusion-based upscaler):

```
Events
  round 1   loaded sd-upscaler on ggml-cuda:0 (it does not fit ggml-vulkan:1; next to the UNet on the 3090: 17.6 GB of 22.0 GB)
  round 2   nothing moved
Why
  The upscaler runs once a round but needs 12.0 GB; only the 3090 has room. It and the UNet never run at the same time, so their working
  memory is shared: the 3090's peak is 17.6 GB, not 23.7 GB.
```

And when the user lowers the 3090's budget to 12 GB:

```
Events
  round 1   evicted sd-upscaler from ggml-cuda:0 to host RAM (normal rank, idle, 0.4 s to restore) to run sdxl-unet
  round 1   evicted sdxl-unet from ggml-cuda:0 to host RAM (idle until the next round, 0.5 s to restore) to run sd-upscaler
  round 2   the same two moves: 0.9 s a round of moving weights (8% of a round). More budget on ggml-cuda:0 (17.6 GB) would remove them.
```

### Two language models: a chat model and a background batch job

Real today: these models load in Skein now. Only the project calls are new.

```php
use Skein\Project;
use Skein\models\{Generator, load};

$p = new Project(devices: ['ggml:ggml-cuda:0' => ['budget' => '22G'], 'cpu' => ['budget' => '48G', 'role' => 'overflow']]);

$chatModel  = $p->load('/models/qwen3.5-9b-Q4_K_M.gguf', rank: 'interactive');      // 5.6 GB of weights
$batchModel = $p->load('/models/qwen3-14b-Q4_K_M.gguf', rank: 'background', options: ['slots' => 8]);   // 8.4 GB of weights

$chat  = new Generator($chatModel, maxLen: 8192);
$batch = new Generator($batchModel, maxLen: 4096);

// a fiber per batch document; the chat request comes in from a socket in another fiber
foreach ($documents as $doc) Fiber::run(fn() => summarise($batch, $doc));
Fiber::run(fn() => serve_chat($chat, $socket));
```

What happens:

- Both models fit the 3090 with room for both KV caches: they run side by side. Each token of either is a lease; the chat model's leases
  go first whenever both wait, so the batch job slows down while someone chats and speeds up again when they stop.
- If the chat model's KV cache grows past what is free (a long conversation), the project evicts the batch model's **weights** at the
  batch job's next safe point (between two of its tokens), to host RAM. The batch job's 8 slots of KV cache stay on the card if there is
  room, or move to host RAM too (rule 6). The batch job then waits until the chat is idle, and its next token brings its weights back
  (about 4 s at the 2.2 GB/s host link this 3090 measures; dropping file-backed weights and reading them again from the page cache costs the same).
- `explain()`:

```
  ggml-cuda:0   qwen3.5-9b (interactive) 5.6 GB weights, 9.8 GB KV cache (a 120k-token conversation), running
                qwen3-14b (background) weights dropped at 14:02:11 (the chat needed 6.2 GB more KV cache; they are re-read from the
                file, 4 s), its 8 slots of KV cache (2.4 GB) kept on the card
```

## 9. Open questions for Frode

| Question | Options | Recommendation |
|---|---|---|
| How is a graph attached? | (a) a method of the graph, (b) a method of the project, (c) `$p->load($dir)` for models | Decided (round 60): the project's first `compute()` attaches a recipe by itself; `add()` names, ranks or configures it; (c) for models. Recipes have no project methods |
| Where do the settings live? | a Context bundle / the project | Decided (round 60): the project, the one place for devices and settings; the default project has no setters |
| Rank levels | three names / an integer | Decided: three names (`interactive`, `normal`, `background`) |
| Granularity of eviction | whole model per device / per layer | Whole model per device. Per-layer residency is what pipelines and stores already give inside one graph |
| Does a lease wait or fail by default? | wait with a timeout / fail at once | Wait, 30 s default, configurable per project (0: fail at once). Waiting is what a user of a busy machine expects |
| Can a running background graph be stopped mid-run? | only at the end of a run / at sub-run checkpoints | Only at the end of a run for now. Sub-run checkpoints are the resumable-jobs idea, a later step |
| Budgets as bytes or fractions? | `'20G'` / `0.85` / both | Both: a fraction of the device's total is what people copy between machines, bytes are what they mean on their own machine |
| Where `runs_per_round` comes from | observed / declared / both | Both; observed wins once one round has been seen |
| Should the default project use all devices? | all / the fastest only | All, with the CPU as overflow only. A user who adds an old card expects it to be used; one who doesn't want it lists devices |
| Name of the class | Project / Workspace / Session / Pool | Project (Frode's word); "Workspace" suggests files, "Session" suggests a connection, "Pool" suggests only memory |
| Project folders: in or out of the first version? | in / later | Later. The in-memory project is the core; the folder is a save format for it |

## 10. Implementation plan

Ordered; each step depends on the ones before it unless noted. No step changes behaviour for code that does not use a project, except
step 3, which is the point.

Status after round 60: the Project is the runtime (section 1, "Settings"). Expressions and Graphs are recipes with no backend, context or
settings of their own; `$project->compute($recipe, $inputs, ...$names)` and `computeInto()` run them, attaching each by itself on its first
compute; `add()` names, ranks and configures a recipe; `placement()`, `memory()`, `reside()`, `stats()`, `settings()` and `explain()` take
the recipe first. `Graph::compute()` and `Expression::compute()` are `Project::default()->compute()`, and the default project has no
setters. The setting `priority` ('fastest' | 'balanced' | 'accurate') is now `prefer` ('speed' | 'balance' | 'accuracy'), because in a
project "priority" reads as scheduling order, which is the rank. Models take their settings when attached (`load(project:, settings:)`); a
Checkpoint records the training graph's resolved settings and `Trainer::resume()` applies them through `add()`. The core has the calls
(`sk_project_set_setting`, `_set_devices`, `_add`, `_graph`, `_settings`, `_explain`); ext-skein is a thin layer over them. Configuring
the default from the environment or php.ini is postponed until the API surface is complete. Found while porting: a weightless graph alone
in a project got caps of 1 byte from the arrangement (now: one model alone is not arranged, and a model's size is at least 1 byte); a Graph
made per call in a project compiled every time (the plan-cache trim of section 10, item 9, is now for named models only); a coalesced run that waited for its turn was polled by nobody (its calls poll it now: two fibers on Stable Diffusion's graphs in a
project waited for ever); a recipe's graph is made again only when what it is made of changes (its own settings, the project's settings, the
devices it runs on), not when another recipe is added or a budget set (its batching queue, counters and moved-off memory stay with it).

Status after round 57: skein-std rebuilt on docs/glossary.md (Frode's v3, approved 2026-11-15). Everything computed is an Expression; a
`Skein\Parameter` is an Input that keeps its numbers; a layer is an Expression built with its own Parameters, on its input (or a hole of its
own), and there is no `Layer` class (Frode's amendment); its `name:` names its Parameters (PyTorch's state_dict names); `Skein\train\Model`, `Sequential`
and the callable layer objects are gone. The Trainer takes an Expression, a Graph or a CausalLM and finds the Parameters by walking. The
families (MLP, CNN, ViT, BERT, LSTM+GRU, UNet, VAE) are one style now and give the same losses as before to the bit on every target. Before
that, the 27B's decode was back at r55's speed: the index guard of round 56 is skipped where the program shows an index's range, shared
between readers of one index and cheaper, and `TopkValues` of NaN on ggml is a flag (an error after the run) instead of two selects over the
vocabulary. Nothing in the project API changed.

Status after round 56: no input may crash the process. tools/fuzz/misuse.sh (README-PHP.md, "Misuse and untrusted input") runs about
16,000 seeded wrong calls, corrupt files and edge values on every target in child processes; the fast set is in the suites, the full set in
the gates. What it found was fixed, each with a regression test (bindings/php/tests/r56_misuse.phpt, tests/ggml/r56_misuse.phpt,
take_out_of_range.phpt, skein-std's FunctionsTest and GgufMisuseTest). Indices computed in the graph are clamped and flagged on ggml (an
exception after the run, no host round trip per step), and the loaders treat files as untrusted input (checked under AddressSanitizer).
Nothing in the project API changed.

Status after round 55: the text-to-image model runs on every device there is: ggml-cuda, ggml-vulkan, ggml-cpu and pjrt (XLA's CUDA plugin)
here, ggml-metal and ggml-cpu on the Mac Mini, each giving diffusers' apple (README-PHP.md, "Text to image", has the table of times and
differences). Nothing had to change for it. skein-std's StableDiffusionTest generates a 128 x 128, 4-step image on every ggml device
against stored diffusers output (mean difference < 0.03, largest < 0.5), and the gates run it (runs/r55/gates.sh). README-PHP.md now
starts with an Install section, checked from zero in a fresh Debian 13 container and in a fresh directory on the Mac.

Status after round 54: explain() says what happened, and the estimates are upper bounds again. A model arranged to be swapped onto a
device now says what came of it ("So far nothing was moved for it: each time it ran, ggml-cuda:0 had room for it next to the others (it held
4.81 GB there; the estimates are an upper bound)", or how many times models were moved off for it), and the decision is worded as the
estimates' ("by the estimates it does not fit ... (it needs up to 6.50 GB there, 4.88 GB is left)"). ggml's plans of one device share one
working-memory buffer (the largest plan's), and the arrangement now counts it so: a model after the first needs only the working memory it
has beyond what was given before. ProjectTest checks on every explain() it reads that the count of moves, each swapped model's outcome and
each "all of it" agree with Events and with what the models hold. The SD VAE (by its estimate 7.2 GB, held 4.8 GB) still is the one swapped
under an 8 GB budget, and its line now says nothing was moved for it.

The checkpointing shortfall (SmolLM2-135M, 4096 tokens: 6.73 GB estimated, 7.52 GB held) was the backward loop's decomposition: a loop's
iterations keep their named operations whole, and ggml decomposes the attention's gradient (causal) in each recomputed layer, whose scores
[heads, T, T] were not counted. decomposition_stats() now adds, for each named operation in a loop that the device's backend does not claim
(under the program's policy), its own decomposition's peak at the point it runs, with ggml's in-place reuse of an elementwise step's operand
inside it. Now 9.23 GB estimated against 7.52 GB held; automatic checkpointing under a 10 GB cap still turns on. The memory gate
(runs/r54/memory.sh) has four checkpointing rows (SmolLM2 at 1024 and 4096 tokens, Qwen3-0.6B at 512 and 2048).

Status after round 53: step 11 with a real model. `Skein\models\StableDiffusion` loads nota-ai/bk-sdm-tiny (an SD 1.x distillation,
CreativeML OpenRAIL-M; text encoder 492 MB, UNet 1.29 GB, VAE 335 MB as Float32 safetensors) as three graphs and generates on the 3090:
tokens as diffusers', and with diffusers' starting latents, DDIM 25 steps and guidance 7.5, an image of mean difference 0.016 of diffusers'
(on the CPU each part alone: 1e-5). As a Project with the old-card scenario simulated (an 8 GB budget on the 3090, and the CPU):

```
ggml-cuda:0: budget 8.00 GB of 23.55 GB; held now 6.48 GB (weights 1.85 GB, state 4 MB, working memory 4.63 GB), free 1.52 GB
  'unet' (interactive, 25 runs per round (given)): all of it (2.61 GB) on ggml-cuda:0
  'text' (normal, 1 run per round (given)): all of it (481 MB) on ggml-cuda:0
  'vae' (normal, 1 run per round (given)): it does not fit next to the models before it on ggml-cuda:0. On ggml-cpu:0: about 52.1 s more
   per round (1 run at 52.7 s instead of 587 ms). Swapping: about 1.4 s per round (1 swap of 1.85 GB ...). Chose swapping
```

The memory estimates are tight now (runs/r53/memory.sh, in the gates): the placement's activations are the most alive while one operation
runs, plus the largest value, five times the largest value of a weight's size and 24 bytes per operation; on every model family, the UNet
pipeline and the language models, on the card and the CPU, what ggml holds is 0.52 to 0.99 of the estimate (before: 0.17 to 0.99; the
pipeline's UNet 145 MB held against 361 MB estimated, now 220 MB). The old margin was three times the largest value, which in a convolution
graph is the im2col buffer the execution peak already counts. One configuration outside the gate's rows is short: a training step of
SmolLM2-135M at 4096 tokens with activation checkpointing is estimated at 6.73 GB against 7.52 GB held (it was 8.24 GB); the placement
measures the difference when it compiles (829 MB, `beyond_estimate`) and plans with it from then on, as it did before for any shortfall. The workspace (the backend's own memory, 544 MB by default on CUDA; measured:
the CUDA context about 260 MB, and 50 MB more once graphs run) is paid once per device in a project: every model paid it before (the
text encoder above was 1.00 GB, now 481 MB).

Status after round 52: step 10 (section 7) and step 11's groundwork; the order of turns in tests made deterministic (section 2's round 52
note). The folder: `Project::open($dir)` / `save(?$dir, copyModels: false)` (C: `sk_project_open` / `sk_project_save`). `project.json` holds
the devices (target, physical id, kind: cpu, gpu or unified, memory; budget in bytes or a fraction, reserve, role), lease timeout, hold
window, spill directory, the models by path (relative inside the folder; `copyModels` copies them into `models/`), their ranks, runs per
round and movable models, and the drivers' fingerprint. The folder is the project's cache directory (device profile, learned speeds,
`tune.json`); a project with no cache directory keeps its measurements there once saved. `load('name')` loads a model the project refers to.
Opened on other drivers, or with a device in use that the fingerprint does not have, the measurements are moved to `stale/` and made
again; a device that is not here is replaced by one of its family (ggml-cuda), else of its kind, else left out; a byte budget larger than
the device is cut to it; `explain()` lists all of it under "Opened from". Checkpoints and runs stay with the Trainer; no experiment tracking.

Step 11's groundwork, a pipeline test (`ProjectTest`): the families' text encoder (BERT), UNet (with a DDIM update) and VAE decoder, synthetic
weights, a 256 x 256 latent, text once, the UNet six times, decode once, in one project over the 3090 and the CPU and on the Mac; it matches
each model run alone, with no budget and with a card budget that holds the UNet and part of the rest. It found three things, fixed:
the arrangement sized a model by what it was measured to hold while the placement fits its caps with its own estimate (for this UNet about
1 GB of activations and workspace against 145 MB held), so the card was given to a model whose placement then did not use it; the
arrangement now asks the placement what it would put on each device given the room ("its placement does not use it even with the whole
budget"). The swap cost counted all of a model's memory; a swap moves its weights and state (and those of the models it pushes off), and
working memory is let go and taken again. `explain()` now says when a placement put a model elsewhere than the room it was given, and on
unified memory (Apple) that there is nothing to arrange. Not fixed, a finding: the placement's memory estimate for convolutions on ggml-cuda
is several times what the backend allocates (memory gate: estimate an upper bound, by far here).

Status after round 51: step 8 with its cost model (section 3's note) and step 9 (item 9 of the plan). Tests: `project_arrange.phpt` (a
simulated workflow; a fast link swaps the rarely-run model onto the card, a slow one runs it on the CPU, with the numbers); `ProjectTest`:
two models placed over the 3090 and the CPU are arranged with the CPU chosen by measured costs, as in round 50; a model that runs once per
round with a 512-token prompt is swapped onto the card instead ("Chose swapping"); pinned models arranged with `devices: 'any'` and
`movable: true`; a project's own cache; models loaded and released in a loop in a project with flat device memory.

Status after round 50: steps 7 and a first version of 8 are built (section 2's rule 6; section 3's note), and a model's runs in a project
no longer block other fibers while they write their inputs. Tests in `ProjectTest`: a long interactive conversation (qwen3-0.6B, 8192
positions) pushes an idle background job's KV cache (qwen2.5-0.5B) to host memory after its weights, and the job's next tokens are the
ones it gives alone; two models placed over the 3090 and the CPU under a 3.2 GB budget are arranged (the interactive one on the card, the
background one on the CPU), with no model moved between turns and the tokens they give alone; `project_arrange.phpt`: a simulated
three-graph workflow on a 64 MB card, rearranged by runs per round. Also fixed: a compile of a plan whose weights another plan had moved
off took a lock that bringing them back takes too, and the process hung (r49).

Status after round 49: steps 5 and 6 are built, the part of step 2 that round 48 left out (placement plans within the project's
budgets: a placed graph's targets are capped by the budget of their physical device, and a budget change compiles a new plan), and a
first `Project::explain()` (step 8's): per device the budget and what is held, per model where its weights are, what moved, the measured
restore rate, and the events. Steps 5 and 6 are tested in `ProjectTest` with tiny models on every ggml device and with real models on the
3090 (two models over a budget taking turns with the tokens they give alone; a background model's weights going before a normal one's;
an interactive chat and a background job in fibers: the job's 179 tokens/s fall to 9 while the chat runs and recover to 169). A placed
graph's first plan can still exceed the budget when the backend needs more than the placement estimated (a warning says so); the
placement learns the difference and its next plan fits.

Status after round 48: steps 1–4 are built (`Graph::memory()`, `Skein\Project`, `DoesNotFitException` with the holders,
`Graph::reside()` in ggml), with the differences marked above. Tested in skein-std's `ProjectTest`: the kinds add up to the backend's
`plan_memory` on every device (a placed graph's per-device numbers also next to its placement's estimate), two real models over a 3090
budget, and bit-identical results after host and drop round trips on every ggml device, Apple's Metal included.

1. **Memory accounting per graph.** Each plan reports its weights, state and working memory per device as three numbers (the estimate
   exists; the split into the three kinds does not). Tests: the split adds up to today's estimate on every model test.
2. **Project object with budgets, no eviction.** `sk_project` in the core, `Skein\Project` in PHP, the default project, attaching graphs.
   Placement plans within the project's budgets. A lease is taken and returned around each run, but only counted, never waited for.
   Depends on 1.
3. **Two graphs, one card: refuse clearly.** When a lease does not fit, `DoesNotFitException` lists every graph holding memory there.
   This alone changes the two-model case from a CUDA out-of-memory error to a readable one. Depends on 2.
4. **Weight residency in the plugins.** Move a plan's weight buffers to host memory and back, and drop file-backed weights (re-read them
   from the mapping). ggml first; pjrt keeps its weights resident (hard claims). Independent of 2–3; needed by 5.
5. **Eviction at safe points.** The rules of section 2 (soft claims, the cost order, the overflow device, the spill directory). Tests: two
   models that do not fit together both run, alternating, with the same results as alone; a background graph's weights move before a
   normal one's. Depends on 3 and 4.
6. **Ranks and waiting.** Leases granted in rank order per device; the wait with a timeout; the waiter (fibers). Tests: the
   two-LLM example's ordering with tiny models. Depends on 5.
7. **Moving idle state (rule 6).** KV caches and slot pools of idle, lower-ranked graphs to host RAM and back. Depends on 6.
8. **Joint placement.** Run counts per graph; the project plan of section 3; `explain()`. Tests: a simulated three-graph workflow
   (simulate: devices you don't have, as placement has today) puts the most-run graph on the fastest device. Depends on 5; easier after 6.
9. **Shared caches through the project.** *(Round 51: built as follows. `new Project(cache: $dir)`: the device profile is read there first,
   the placement's learned measurements (device speeds) are read and written there, skein-std keeps the model's tuning in its
   `tune.json` (`CausalLM::tuneFile()`; `autoTune()` writes there by default). Plans: a placed graph's plan is keyed by its project's caps
   and cache, so two projects with other budgets keep plans of their own for one graph; the memory corrections a placement learns live in
   its plan, so they are per project too. When a named model's graph of an explicit project goes, the cached plans no graph uses go with it, so
   models loaded and released in a loop leave device memory flat. (Round 60: only a named one's; since every recipe runs in a project, a
   Graph made per call in a project of its own otherwise compiled every time.))* Profile, learned measurements, tune.json, plan cache read and written through it. Independent;
   can be done any time after 2.
10. **Project folder.** `Project::open()` / `save()`. Depends on 8 and 9. *(Round 52: built; see the status notes.)*
11. **A real multi-model pipeline as the test.** The first image model Skein gets (a small UNet and VAE, or the existing 'unet' family
    test model grown into a pipeline) run as section 8 does, on the 3090 and the Mac. Depends on 8. *(Round 52: the families' models as a
    pipeline with synthetic weights; a real image model is still to come.)*
