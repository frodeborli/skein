# SkeinLang (draft)

The language is described in [LANGUAGE.md](LANGUAGE.md) (version 1, a draft).

## What is here

- `skein.cpeg`: the grammar, for [charm/parsing](https://github.com/charm-php/parsing) 0.3.0. It is written so that the portable targets
  build the same tree as PHP.
- `examples/`: example scripts.
- `test.php`: the parser gate.
  - Every example must parse.
  - Four parsers must give identical trees: PHP's compiled parser and the C, JavaScript and Python parsers generated from `skein.cpeg`.
  - They must also give identical errors for three broken inputs.
- `generate.php`: the generated parsers.
  - With an output directory, it writes `skein.c`/`skein.h`, `skein.cjs` and `skein.py`. These are build products.
  - `--core` writes libskein's copy, `core/src/lang/skl.c` and `skl.h` (prefix `skl_`). This copy is committed, so building libskein needs
    neither PHP nor charm/parsing.
  - `--check-core` fails when the committed copy is stale. It is a gate: regenerate after every change to `skein.cpeg`.
- `sexpr.php`: prints a parse tree compactly.
- `conformance/`: the conformance suite of the reference interpreter (below).

charm/parsing's output exception says its generated parsers may be used under any terms.

    CHARM_PARSING=<checkout of charm/parsing 0.3.0 with composer install done> php skeinlang/test.php     # needs gcc, node, python3
    CHARM_PARSING=... php skeinlang/generate.php <out dir> | --core | --check-core

## The reference interpreter (libskein, `core/src/lang/`)

The interpreter is slow and plain, meant to be obviously correct: it is the oracle the lowering is compared against.

**What it does**

- It parses with the committed C parser.
- It loads the files a script `use`s.
- It checks every function, used or not, for the load-phase errors of LANGUAGE.md.
- It walks the tree over host tensors.
- Primitive computations go to libskein's reference backend, one operation at a time: arithmetic, comparisons, exp, matmul, reductions,
  casts and so on.
- The language itself is interpreted directly: foreach, yields, reductions (into variables and into positions, `x[k] += v`), `&`
  write-back through views, `sequential`, `merge`, broadcasting, `zip`, records, function values, and `if` expressions.
- The checker desugars every `foreach` into its index form (round 75: `let #s = src; foreach (0 to length(#s) - 1 as k) { let v = #s[k];
  body }`, LANGUAGE.md "foreach"), and the interpreter runs that form: the element is `#s[k]` for the integer `k`.
- Unused values (round 75): the checker marks lets and expression statements whose value nothing uses; the interpreter computes them
  but drops their run errors (a name an unused value failed to compute is a run error only for other unused values).
- Reading part of a foreach's result (round 75): a `let` of a pure loop holds it unbuilt; a reading form builds the loop over the rows it
  reads (below, "Pushdown"); a filter's `first(k)` runs its elements in order until the k-th match.
- Errors carry the phase (parse, load, build, run), the file, the line, the column and one sentence.

**Merge check.** With `merge_check=true`:

- Every parallel `foreach` with a `merge` rule also runs split into chunks. The splits are every element alone, halves, 1 + the rest,
  the rest + 1, chunks of 2 and chunks of 3.
- The chunks' states are combined by the rule, and reductions by their operators. The result is compared with the in-order result,
  within the tolerance LANGUAGE.md gives.
- The check also tests that the initial state is the rule's identity: `merge(initial, s)`, `merge(s, initial)` and
  `merge(initial, initial)`.

## The lowering (`core/src/lang/interp.cpp`, `lower=<target>`)

The same walk over the checked tree, building one graph of libskein expressions (`sk_expr`) instead of computing. The graph then runs
as one program on a target: `reference`, `pjrt`, or a ggml device (`ggml-cpu:0`, `ggml-cuda:0`, `ggml-vulkan:0`, `ggml-metal:0`).
Sharing the walk means the lowering reports the interpreter's load and build errors, with the same positions and messages.

- **Parallel `foreach`** is batched (vmap): its body is built once. Every value that depends on the element carries the loop's axis in
  front (one axis per enclosing parallel loop, size 1 where a value is the same for every element). Nested loops nest the axes.
- **Reductions** (in a parallel loop, recognised by shape: `s op= e`, `s = s op e`, `s = maximum(s, e)`, `if (e > s) { s = e; }`) are the body's contributions reduced over the loop axis: `sum`, `prod`, `max`, a
  max of negations for `min`. For `&`, `|` and `^`: on Bools, max, min and a sum mod 2; on integers, a fold over the axis (libskein has
  no bitwise reduction).
- **`foreach sequential`, and loops with a `merge` rule**, are `sk_scan`.
  - Merge loops run in order, which is correct by definition; splitting by the merge rule is an optimisation for later.
  - The first iteration is built as the interpreter runs it, which fixes the types of the state (weak numbers included).
  - The rest is one scan over the remaining rows. Its carries are the variables the body assigns.
- **Reductions into positions** (`x[k] op= v` in a parallel loop, `std.scatter`; keyed yields were removed in round 77): every
  iteration's positions and values, under their conditions, are one scatter after the loop: `+` a `scatter_add`, `max`/`min` (and `|`/`&`
  on Bools) `scatter_max` / `scatter_min` (core primitives since round 72), `x[k] = v` a `set_rows` with a run check that no position is
  written twice.
- **`&` write-back** is a functional update (`set_rows` at the view's positions); the variable holds the new tensor.
- **Bracket assignment**:
  - `=` is `set_rows`.
  - `+=` and `-=` are `scatter_add`, so duplicates combine.
  - `x[i] = maximum(x[i], v)` and `minimum` are `scatter_max` / `scatter_min`, combined with the old values, so duplicates combine too.
  - Other `op=` are a gather, the operator and `set_rows`, for positions known at build time and distinct.
- **`if` on data** builds both branches and selects (`where`), field by field. A branch that always fails (a run error) becomes a check
  that its condition never holds when the program runs: `if (i < n) { x[i] }` is safe.
- **Conditional yields** carry a mask. `sum`, `max`, `min` and `mean` consume them: masked-out elements are the reduction's identity,
  and nothing is compacted.
  - A **filter as a result** (round 77; before, an error): its rows and its mask are outputs of the graph, and the rows where the mask
    holds are compacted in order on the host after the run. `compress` by a mask from the data is the same masked value. A filter
    whose length the rest of the graph needs (indexing it, a filter inside a loop's yields) is still not lowered.
- **Function values, lambdas, records, arrays, strings** are build-time values; calls are inlined. Loops over arrays are unrolled at
  build time.
- **The standard library's named operations** (below): a call of `silu`, `softmax`, `rmsNorm`, `rope` or `attention` from `std.skein`
  lowers to libskein's named operation (`silu`, `softmax`, `rms_norm`, `rope`, `attention`) when its arguments are ones the operation
  takes: Float32 or Float64 tensors, and for `attention` no loop axes. Otherwise the definition is inlined like any function.
- **`x[i]` and `take(x, i, axis:)`** (positions known or from the data) are a `take` along that axis. In a batched loop, an index
  that is an affine function `a * i + b` (a > 0) of the loop's position is a strided slice instead (round 74; `explain` counts both);
  other indices in batched loops gather the flattened tensor at element offsets.
- **`a to b step c`** (round 75) is libskein's `arange`, never a constant list; as an index with `c > 0` it is a strided slice. A loop over
  it is batched, the element an affine function of the loop's position.
- **Bracket reductions** (round 75): `x[k] op= v` in a parallel loop on a variable from outside it keeps each contribution (key, value,
  the condition of the ifs around it) and scatters them all into `x` once the outermost parallel loop of the reduction is built
  (`scatter_add`, `scatter_max`, `scatter_min`, the masked contributions into a spare row).
- **Pushdown** (round 75): reading part of a foreach's result builds only that part. A `let` of a pure foreach (no state, no `&`, one
  unkeyed yield per element), of a block ending in a scan whose state is the block's, or of an element-wise call of such values is kept
  unbuilt; `first`, `last`, `from`, `slice`, `x[i]`, `x[a to b]`, `x[ids]`, `firstElement` and `lastElement` of it build the loop over
  the source's rows they read (a slice or a gather of the source), through chains; a scan its first k steps. `explain` lists each
  ("first at 5:5 built 2 of 67108864 rows of the foreach at 4:14"); `pushdown=false` (`skl run --no-pushdown`) builds everything.
  Measured (round 75, `runs/r75/pushdown/`): `exp(sin(x)) * sqrt(abs(x)) + tanh(x)` over 67108864 Float32, `first(2)`: a whole
  `skl run` (load, build, run) takes about 1.0 s with pushdown and 1.9 s without on ggml-cuda, 0.9 to 1.2 s and 1.8 to 2.0 s on pjrt.
- **Unused values** (round 75) are not outputs, so the graph does not compute them; their run checks are dropped, and an input only they
  read is left out of the graph (it was a build failure).
- **Run checks**: positions from the data, keys, `.put`'s duplicates and missing keys, and integer `%` by zero. These are extra outputs
  of the graph, read after the run; the first element that fails gives the interpreter's error, at its position.
- **ggml placement**: a ggml device that can't run a step runs the graph placed over the device and the host (`reference:cpu`), with a
  warning in the diagnostics. ggml holds no Float64 and no integer bit operations.
- The merge check stays the interpreter's (checked mode): the lowering doesn't use the merge rule.
- **Not lowered**, each a build error that starts `not lowered yet:`. Round 72 decided each case:

  | Case | Decision | Why |
  |---|---|---|
  | indexing a conditional yield, a filter yielded by a loop | an error, by design | the length depends on the data, and shapes are static (a filter or `compress` as a result is lowered since round 77: compacted after the run) |
  | sizes, counts, slice bounds and `from` from the data, `zeros` of a data size | an error, by design | the same: a shape from the data |
  | an `if` on data choosing between functions, strings or records of different fields | an error, by design | a graph value has one type; build-time values can't be selected by run-time data |
  | `&` over a view chosen by the data | an error, by design | the view's shape would depend on the data |
  | `bitcast` | **lowered** (round 78) | the core primitive `bitcast` (a pure reinterpretation): `stablehlo.bitcast_convert` on pjrt; ggml has no view that changes a tensor's type, so on a ggml device placement runs it on reference:cpu; ONNX has none (the writer refuses it). A Bool's bytes stay a host step |
  | `fma` | **a host step** (round 77) | still no core primitive (no ONNX operator; `a * b + c` rounds twice, and Float32 through Float64 rounds twice too): an `sk_callback` computing `fmaf`/`fma` |
  | conditional yields in loops over arrays | waits | loops over arrays are unrolled; a mask per unrolled element is possible but no case needs it yet |
  | `zip` of an array and a tensor | waits | the same unrolling question |
  | a filter yielded by a loop (`foreach (xs as x) => foreach (ys as y) { if (…) { yield … } }`) | waits | interpreted, it is a tensor only when every inner filter has the same length (else a build error); lowered, the lengths are known only after the run. It fits as rows and a mask per outer element compacted after the run with a run check of equal lengths, but that is a mask along the second axis, which every consumer of masks would have to know |
  | `x[i] op= v` with an `op` other than `+`, `-`, `max`, `min`, positions from the data or repeating | waits | needs a scatter per operator (`*=`: `scatter_mul`), not in core |
  | `x[i] = maximum(x[i], v)` / `minimum` | **lowered** (round 72) | `scatter_max` / `scatter_min`: core primitives that meet the bar (ONNX `ScatterElements` max/min, `stablehlo.scatter` with max/min) |

| Construct | Lowered to |
|---|---|
| operators, broadcasting, `@`, `transpose()`, casts, math functions, `maximum`/`minimum` | primitives (`floor`, `ceil`, `round`, `trunc` from `floor_divide`) |
| reductions `sum`/`max`/`min`/`mean` (axis, keepdims) | `sum`, `max` (and negation for `min`) |
| views: `first`, `last`, `from`, `slice`, `reverse`, `step`, `unsqueeze`, `rows`, `columns`, `tiles`, `firstElement`/`lastElement` | `take`/`reshape`/`permute` at positions known at build time |
| `x[i]`, `take(x, i, axis:)` (`i` a number or integer tensor, known or from data) | `take` along the axis; run checks |
| `x[a * i + b]` in a batched loop over `i` | a strided `slice` |
| brackets in batched loops otherwise | `take` of flat positions; run checks |
| parallel `foreach` (map, expand, zip, keys, destructuring, nested) | batched (an axis per loop) |
| reductions in loops (`+= *= &= \|= ^=`, `s = s op e`, `maximum`/`minimum`, `if (e > s) { s = e; }`) | reduce over the loop axis |
| `foreach sequential`, `merge` loops | `sk_scan` (first iteration peeled) |
| `x[k] += v`, `x[k] = v` in a parallel loop | `scatter_add`, `set_rows` (+ a check: no position twice) after the loop |
| `&` write-back, `x[i] = v`, `x[i] += v`, `x[i] = maximum(x[i], v)` / `minimum` | `set_rows`, `scatter_add`, `scatter_max` / `scatter_min` |
| `if` and `?:` on data | both branches, `where` |
| `if` on a loop's position (`i < k`, `j <= i`: an affine position against a value known when building) | only the positions that take it built (the rows sliced out and put back); a `merge` or sequential loop with such an `if` in its body runs element by element when lowering on ggml and reference, its position known, so a tile it skips is not computed (FlashAttention's tiles past the query: a triangular loop) (round 78); on pjrt it stays one scan, both branches selected, which XLA runs faster (round 79); at most 4096 elements; `--explain` says which (`--no-prune` builds both branches everywhere, to compare) |
| conditional yields consumed by `sum`/`max`/`min`/`mean` | masks |
| a filter (conditional yields) or `compress(mask from data)` as a result | the rows and the mask as outputs; the rows where it holds compacted on the host after the run (round 77) |
| `bitcast` | the core primitive `bitcast` (round 78) |
| `fma` | a host step in the graph (`sk_callback`: the graph runs in parts around it; exact: no backend has a one-rounding fma) (round 77) |
| functions, lambdas, records, arrays, loops over arrays | inlined / unrolled at build time |
| a loop over a tensor that yields records (not inside another loop, not conditionally) | each field stacked over the loop, then an array of records by row, as interpreted (round 79) |
| `std.skein`'s `silu`, `softmax`, `rmsNorm`, `rope`, `attention`, `attentionKv` | named operations `silu`, `softmax`, `rms_norm`, `rope`, `attention`, `attention_kv` |
| `reshape` (and `flatten`, `unflatten`), `permute`, `concat`, `transpose(x)` | `reshape`, `permute_dims`, `concat` |
| `argmax`, `intdiv` | skein-std's argmax pattern (ggml's `argmax`), `floor_divide` of `a - fmod(a, b)` |
| a statement `foreach`'s yields | stacked and passed to the enclosing loop |
| `x[i] = rows` along the first axis | `update_slice` (one position known when building), `set_rows` (positions from the data) |

On the conformance suite (round 73), every target gives the same picture, the Mac's ggml-metal included:

- 163 of 177 cases lowered and agreeing with the interpreter;
- 12 not lowered (the decisions above);
- 2 interpreter only, because their error is the merge check's.

How the 163 cases ran differs by target:

- reference and pjrt: entirely on the target;
- ggml-cpu, ggml-cuda, ggml-vulkan and ggml-metal: 46 placed partly on `reference:cpu`, mostly Float64 inputs; FlashAttention
  (Float32) runs wholly on the device. Round 73 moved two more: `fe19_reduction` (a sum of an Int64 input) and the new
  `l44_int_f32_boundary`, whose integer results past 2^24 ggml can't prove exact (it computes integers in Float32), so they run on the
  host; its `at` (up to 2^24 exactly) stays on the device.

**Exposure**

- Experimental C entry points in `core/include/skein.h`: `sk_lang_check()` and `sk_lang_run()`, and (round 73) `sk_lang_compile()`,
  `sk_lang_program_run()`, `sk_lang_program_free()`: a script checked, lowered and its graph made once for inputs of given names, dtypes and
  shapes, then run any number of times with new values of the same inputs (no new lowering; the first run places and plans, later runs
  reuse that plan). They take named host tensors in and out, and the options:
  - `merge_check=true`;
  - `lower=<target>`;
  - `bind.<input>=<path>` (round 72): a file bound to a script input. A `.json` file becomes a record of its values (null is left
    out). Anything else is a tensor file or checkpoint read by `sk_load` (safetensors, sharded or not, `.npz`, ...): a record keyed by
    each tensor's literal name, the dots meaning nothing (round 80; round 72 nested it at the dots): `w["model.layers.3.mlp.up_proj.weight"]`,
    or a key built when building with a template literal, `` w[`model.layers.${i}.mlp.up_proj.weight`] ``. Lowered, the tensors are graph constants that are views of the mapped file (no copy).
    Interpreted, they are read once. The names stay the checkpoint's: there are no names in the language and no table of them;
  - `policy.<key>=<value>` (round 72): the lowered graph's policy after `prefer=accuracy`, `matmul_precision=highest`
    (`policy.deterministic=true`);
  - `explain=true` (round 72): an `info` diagnostic naming the standard-library calls that became named operations, and each stage of
    the placement with its operations.
- A CLI: `tools/skl/skl.cpp`, built as `tests/skl`, with the commands `check`, `run [--merge-check] [--lower <target>] [--bind
  <input>=<file>] [--policy <key>=<value>] [--explain]`, `generate` (greedy decoding: the script gives the next token's id from
  `tokens`; `--tokens <ids> --steps <n>`; with `--state <name>=<dtype>[<dims>]` and `--position <input>` (round 73): compiled twice with
  `sk_lang_compile()`, for the prompt and for one token, each state an input of zeros at first and then the previous run's output of that
  name, the position input the number of tokens before the run's; the loop stays in the host) and `test [--lower <target>]`.
- There is no PHP API yet.

## Generated kernels (`core/src/kernel.cpp`, `kernels=true`; compiler track, round 1)

The kernel level of LANGUAGE.md ("How it compiles", "Loops compiled to kernels") compiled to code: graph → fusion groups → kernel-level
SkeinLang → Slang → CUDA (PTX) now; Vulkan (SPIR-V), Metal and the CPU through the same generator later. One generator for a kernel the
compiler forms and one written by hand in SkeinLang.

- **What becomes a kernel** (round 1): with `kernels=true` (`skl run --kernels`, `sk_lang_run`/`sk_lang_build` option), each parallel
  `foreach` that is not inside another loop, whose value is its yields (no state, no `&`, no run checks), over a tensor of known sizes:
  the part of the graph its lowering made is one kernel. Inside it: element-wise operations and casts (Float32, Float16, BFloat16, Int32,
  Int64, Bool), broadcasts, reshapes, permutations, static slices, flips, pads, concatenations, gathers, reductions (`sum`, `max`, `prod`
  over any axes of the row: a whole row or tile, or per tile row), the standard library's named operations (decomposed into the kernel),
  and an inner `foreach sequential` whose state is one number per row. Not (the loop keeps its graph, `explain` says why): products
  (they keep their kernels), Float64, sizes known only when running, positions from the data (their run checks read the loop's values),
  a reduction or scan inside a scan, a scan whose state per row is more than a number.
- **The node.** An external node `skein.kernel` (core/include/skein_plugin.h, "generated kernels"): its attributes are the kernel's Slang
  source and launch shape, its decomposition the loop as lowered. A backend that claims it runs the kernel; every other backend (the
  reference backend, ggml-cpu, ggml-vulkan and ggml-metal in round 1, a device where it does not compile) runs the decomposition: the
  program is today's.
- **The code.** One group of threads per row (a power of two from 32 to 256, about four elements of the widest loop each; autotune is
  round 5). Every value is computed element by element from the elements of its operands it needs (index arithmetic), where it is
  read; a reduction is computed once per row into shared memory (a tree over the group, or a thread per result element), a scan by one
  thread per row (its carries in registers, its stacked values in shared memory). No contraction into fused multiply-adds (NVRTC's
  `--fmad=false`): expressions are evaluated as written; sums regroup (as any backend's), within the operations' contracts.
- **Slang is bundled** (from 2026-12-14): a pinned release (2026.23.1, `core/slang.cmake`: version, URL and sha256 per platform) is fetched
  when CMake configures and installed beside libskein as `<libdir>/slang/libslang-compiler.so` (36 MB) with Slang's licences; for the PHP
  extension, `<extension_dir>/skein/slang/`. It is on wherever the ggml plugin builds its CUDA kernels; `-DSKEIN_SLANG=OFF`
  (`--disable-skein-slang`) leaves it out, `-DSKEIN_SLANG_DIR=<an unpacked release>` (`--with-skein-slang-dir`) builds without network
  (docs/install.md). The library is opened when first needed: `SKEIN_SLANG_LIB` if set (an override: a path that does not load is
  reported, not replaced by the bundled copy), else `<the directory libskein is in>/slang/libslang-compiler.so`, else the loader's path.
  A build tree has the same layout (`<build>/core/slang/`, links to the downloaded release). Where Slang is not found, does not load, or
  was left out, the nodes are still formed and every backend runs their decomposition (`explain` says that generated kernels are off and
  why). Compiling for CUDA also needs NVRTC at run time (the CUDA toolkit's `libnvrtc`). Compiled kernels are kept in
  `SKEIN_CACHE_DIR/kernels`, keyed by the source, the dtypes the backend holds the values in, the device, its architecture and Slang's version.
- **On ggml-cuda** the plugin claims the node, compiles it (`sk_kernel_compile`), loads the PTX with the driver API and launches it on
  ggml-cuda's stream as one of its own nodes, between ggml's parts (and inside a run's CUDA graph when the run is captured).
- **Tests**: the conformance cases `gk01` .. `gk12` (`//! kernels <n>`: the kernels the lowering forms); `skl test --lower <target>
  --kernels` lowers with kernels, `--generated` also requires every kernel formed to run as generated code on the target.
- **Fusion of a model's graph** (round 2, on by default; `SKEIN_FUSE=0` turns it off, a switch for tracing a difference): `kgen::fuse`
  groups the element-wise operations, casts, views and row reductions (sum, max, the standard library's norms, softmax and activations and
  their gradients) of any graph into generated kernels, when it is placed for a backend (`for_backend`) and when a stage is decomposed
  (`decompose_stage`). General rules, never a model's: a group is formed in the graph's order, without cycles, only where it saves a
  kernel (two operations that each cost one); not the weight side of a product, not a GLU that ggml-cuda computes inside its product, not
  a widened block-quantised weight, not a row of more than 2^14 elements (one group of threads for a row the backend spreads over the
  device); a group the generator declines is split in two and tried again. The rows may be known only when it runs (the decode's
  tokens, T * k of a reshape): the node carries each result's elements per row and the plugin checks the run's sizes against them,
  refusing (the decomposition runs) where an operand turned out broadcast. A node the backend does not claim (more operands than a ggml
  node takes, results of two element sizes) runs as its decomposition. Reductions accumulate in Float32 whatever the dtype; the named
  operations' decompositions compute in Float32 and round their results once (silu, gelu and softplus too since round 2). It is always
  used, also where it is slower than ggml's own kernels today (decode, a training step: runs/compiler/round2.md and the gap ledger
  runs/compiler/gaps.md): those gaps are the compiler's work.
- **Loops over tiles with a running state** (compiler round 3): what FlashAttention needs. Inside a kernel's row, a `foreach` with state
  (`sequential`, or a `merge` rule) whose state is tensors (the online softmax's `m`, `l`, `acc` of a tile of queries) is run by the whole
  group of threads, step after step: the state lives in the group's memory, each step computes its reductions and products there and
  every thread its share of the new state. A product inside such a loop (`qt @ kt.transpose()`, `p @ vt`: a tile's worth) is computed by
  the kernel's threads, an element each (plain arithmetic for now; the matrix units of a target are the product's to pick later); a
  product of whole rows outside such a loop keeps its own kernel as before. A value that costs a transcendental and is read more than
  once per element (the weights `p` read by `sum` and by the product, the rescaling `c`) is computed once and kept. A loop stays a loop:
  `gk04`/`gk05`'s scans were being unrolled into one copy of their body per step. The standard library has `flashAttention(q, k, v,
  causal:, qtile:, ktile:)` (heads, grouped heads, causal) and `flashDecoding(q, k, v, chunks:, ktile:)` (one query a head over a long
  context: a group per part of the keys, the parts' states combined as `flashMerge` combines them, a max and two sums), written as LANGUAGE.md's FlashAttention; lowered
  with `kernels`, the loops of each are one generated kernel on ggml-cuda and ggml-vulkan (`gk15` .. `gk17`, `std_flash_attention`,
  `std_flash_decoding`). The code says how it runs: tile sizes are its parameters, not hints, and nothing recognises its shape. What the
  lowering needed for it: `x.tiles(t)` of a graph value is a view (a reshape), not a gather through an offset per element; a tensor of
  one value made when building is `full()`; a loop position divided by a built-time integer (`(i \ perHead) \ group`: the head of a
  tile) is known for every element, so indexing with it needs no check when it runs; the scalar constants of a kernel with a loop are
  written into it (ggml takes 9 operands a node). Partial tiles (decision 42, 2026-12-22): `x.tiles(t)` of any length, the last
  tile shorter; a loop over them is built once per tile shape and, since 2026-12-23, is ONE generated kernel (the code of each shape's tiles one
  after another, a group of threads running the shape its number falls in, each storing its rows where they lie in the joined
  value; the tiles are read through their views from the tensor itself, the positions of a shape's tiles written into the code:
  `pt17`; a backend that does not take the joined kernel runs a kernel per shape, as before), a
  tile's key its position among them all (a table of positions known when building where the tiles of one shape are not consecutive:
  indexing with it is one take), and `foreach (…) concat { … }` joins the yields. flashAttention and flashDecoding take any length
  (`pt01` .. `pt16`, `std_flash_attention_partial`, `std_flash_decoding_partial`), and attention's measured choice covers them. For
  sizes known when building: a graph built once for a length known only when it runs is not covered. Not yet: the `merge` rule used by the
  compiler to split a loop by itself (flashDecoding writes the split), causal tiles skipped (they are computed and masked), tensor-core
  and cooperative-matrix products, tiles staged in the group's memory. `Skein\lang\build(..., options: ['kernels' => true])` from PHP.
  Measured (RTX 3090, Float32, against the attention operation = ggml's flash attention; 2026-12-21): prefill 9 heads 64 x 64 keys
  1.1x its time on CUDA (0.8x on Vulkan), 256 x 256 2.1x (1.4x), 512 x 512 causal 3.3x (3.5x), 16 heads 1024 x 1024 causal 6.3x (5.6x);
  decode (24 heads over 4, dimension 256) 2.7x at 256 keys, 2.3x at 2k, 1.3x at 8k in 32 parts (Vulkan 2.1x, 1.6x, 1.0x). Correct
  everywhere; the distance at the large sizes is the scalar products' memory access and the causal tiles computed and masked.
  Those figures include the copy of the whole result to the host, which hides most of the distance at prefill sizes: measured with
  one element fetched (2026-12-23, 16 heads over 8 of dimension 128) a causal prompt of 1000 tokens is 478 us in ggml's attention
  and 8565 us here on CUDA; one query over 4001 keys is 279 us against 187 us here (`docs/design/performance.md`).
- **Shared subexpressions** (round 2, on by default; `SKEIN_NO_CSE=1` off): when a graph is bound, equal primitive operations of equal
  operands are one node (hash-consing in creation order: a recipe's per-layer `cast(positions)` is one cast). Only values: not the
  graph's inputs, constants, callbacks, external nodes, named operations (random bits, slot pools, loops), scatters and slice updates (a
  backend may write those in place), labelled nodes, nor a result the graph names (equal results under two names stay two).

## The standard library (`std.skein`)

`skeinlang/std.skein` is part of every program, compiled into libskein. Its functions are written in SkeinLang, and that definition is
what the interpreter runs:

- `silu(x)`, `softmax(x, axis)` (the last axis by default: `axis = length(x.shape) - 1`), `rmsNorm(x, weight, eps)`, `linear(x, w)` (`x @ w.transpose()`), `swiGlu(x, wGate, wUp, wDown)`;
- `rope(x: [..., t, d], positions: [t], theta)`: rotation by halves, as Llama and Qwen have it;
- `attention(q: [hq, t, d], k: [hk, s, d], v: [hk, s, dv], causal)`: grouped heads (`hq` a multiple of `hk`), causal from the end
  (the queries are the last `t` of `s` positions);
- `attentionKv(q: [hq, t, d], k: [hk, t, d], v: [hk, t, dv], kCache: [cap, hk, d], vCache: [cap, hk, dv], pos)` (round 73): `t` new
  tokens at the positions `pos .. pos + t - 1` over caches of a fixed capacity. The new keys and values are written first, one row a
  position (`kc[pos + range(t)] = permute(k, [1, 0, 2])`), then query `i` sees the positions `m <= pos + i` and the others are masked, so
  the shapes stay static whatever `pos` is. It gives `{ out: [hq, t, dv], k, v }`, the new caches. Lowered: libskein's `attention_kv`
  (the positions layout, `cache_layout` 1);
- `zerosLike(t)` (round 74): zeros of `t`'s shape and dtype.
- `range(n) => 0 to n - 1;` (round 75: no longer built in), `linspace(a, b, count, dtype)`, `all(x, axis:)` and `any(x, axis:)` of Bool
  tensors (all axes by default; all of nothing is true, any of nothing false).
- Round 76: `full(shape, value, dtype)`, `ones(shape, dtype)`, `sort(x)` (over the built-in `topk`), and `flatten(x)`,
  `unflatten(v, shape)` and the rank-generic `reshape(x, shape)` (at most one size `?`) by build-time recursion. Lowered, `flatten`,
  `unflatten` and `reshape` are libskein's reshape (a fast path the conformance case `std_flatten_unflatten` runs against the
  definitions).
- Built in (C++, not definitions): `transpose(x)`, `length(x)`, `take`, `put`, `scatter`, `slice`, `argmax`, `argmin` (1-axis),
  `prod` (round 75), `intdiv` (`a \ b`), `equals`, `assert`, `topk`, `keys` (round 76), and the operators' canonical forms (`add`,
  `subtract`, … : LANGUAGE.md, "Syntax and its canonical forms"). `permute(x, [axes])` and `concat([xs], axis)` (round 73) lower to
  libskein's permute_dims and concat.

A program's own declaration of the same name shadows it (no warning); `std.name` still reaches it. When lowered, the six that are named operations become those
operations (above), so a backend's kernels apply. The conformance cases `std_*.skein` check both ways against NumPy: interpreted
they run the definitions, lowered they run the named operations, and both agree with the same expectation (on reference, ggml and pjrt
in the round-72 gates).

## A model recipe (`models/qwen3.skein`)

`models/qwen3.skein` is Qwen3 (dense) in SkeinLang: `t` tokens at the positions `pos .. pos + t - 1` in, the next token's id (greedy)
and the key/value caches `kc`, `vc` (Float32 `[layers, capacity, key heads, head dim]`) out, from the Hugging Face checkpoint and
`qwen3(cfg)` a library function of the config, used by a per-model file next to the config (`models/qwen3-0.6b/model.skein`:
`use "../qwen3.skein" qwen3; use "config.json" as cfg; qwen3(cfg)`, round 76); the checkpoint is bound as `w` when running. It computes in Float32, as skein-std's Generator does by default. Decoding (round 73): the prompt
once (prefill, `pos` 0), then one token a run, the caches carried by the host between runs:

    skl generate --lower ggml-cuda:0 --policy deterministic=true --explain --bind w=$HOME/models/qwen3-0.6b \
        --state 'kc=f32[28,128,8,128]' --state 'vc=f32[28,128,8,128]' --position pos \
        --tokens 151644,872,198,3838,374,279,6722,315,9625,30 --steps 64 skeinlang/models/qwen3-0.6b/model.skein

`models/generator.php` runs skein-std's Generator the same way (prefer 'accuracy', deterministic, Float32). The round-73 gate
(`runs/r73/recipe.sh`) generates 64 tokens on ggml-cuda, ggml-vulkan and pjrt and compares them with the Generator's: identical on all
three. Per token after the first (round 73, RTX 3090): ggml-cuda 0.19 s (the Generator 0.10 s), ggml-vulkan 0.081 s (0.025 s), pjrt
0.12 s (0.34 s). Slower than the Generator on ggml because:

- the caches are host tensors in and out of every run: 29 MB uploaded and 29 MB read back a token, and copied again through the C entry
  points and the interpreter's host tensors (about half of the time a token on ggml-cuda is outside the graph's run). The Generator keeps
  its cache on the device. Keeping a state on the device between runs (an output handed back as the next run's input where it is) is
  the next step;
- the graph is the recipe's operations as written (3439 steps: 652 reshapes, 421 permutes, 311 casts of the weights to Float32, the
  position and mask arithmetic) where the Generator's graph is built for ggml (fused norms, its own cache writes).

- **Llama** shares everything but the queries' and keys' norms and Llama 3's rope scaling (frequency factors). It isn't written yet:
  the recipe can now test for a tensor (`has(w, layerKey(i, "self_attn.q_norm.weight"))`, round 80); it isn't written yet.
- **Head split and merge** (round 73) are `permute(reshape(x, [t, h, d]), [1, 0, 2])` and its inverse; they were gathers
  (`x.T[range(h).unsqueeze(-1) * d + range(d)].T`). The speed is the same (decode 0.2007 s a token with gathers, 0.2011 s with
  reshape and permute on ggml-cuda): ggml makes both views or copies of the same size.

## The conformance suite (`conformance/`)

Each case is a `.skein` file whose `//!` comment lines give its expectation:

- `//! error <phase> <line>:<column> <text>`: the error the case must report.
- `//! input` / `//! expect` with NumPy expressions: the inputs and the expected outputs.
- `//! run <file>`: run an example instead of the case itself.
- `//! tol`: the tolerance for floats.

Expected values come from NumPy or plain math, never from the interpreter. `make.py` computes them into `<case>.expect`, and
`make.py --check` fails when an `.expect` file is stale.

Coverage:

- every foreach variation of `examples/foreach_all.skein`;
- every error the draft names, in each phase;
- indexing as the draft has it, including the clamping rule;
- operators, functions, records and imports;
- every example, which either runs (`flash.skein` and `softmax_rows.skein` against NumPy) or fails with its right first error.

The other four examples call functions or read files that do not exist yet.

    build/tests/skl test skeinlang/conformance                    # ctest: skeinlang_conformance; tools/asan.sh runs it under ASan/UBSan
    build/tests/skl test --lower <target> skeinlang/conformance   # the lowering against the interpreter (ctest: skeinlang_lowered, reference)
    python3 skeinlang/conformance/make.py [--check]

## Decisions (2026-11-19)

The questions of the first interpreter were decided; LANGUAGE.md now says each:

- `skein 1;` is required.
- Ranges: `x[a..b]` was `x.from(a).first(b - a)`; superseded the same day by one-index brackets and `slice()` (below).
- One view family: `first`, `last`, `from` (clamping). `head` and `tail` are gone.
- `max`, `min` and `sum` reduce; the element-wise forms are `maximum(a, b)` and `minimum(a, b)`.
- Shadowing in inner scopes is allowed; the same scope twice is an error.
- FlashAttention uses `keepdims: true`, and `unpack4` converts to `i8` before `- 8`.
- Parenthesised comparisons are kept in the tree, so `(a < b) < c` is not a chain.
- Spec text was written for the rest:
  - weak scalars and default dtypes;
  - `.put` with a missing key is a run error;
  - empty results;
  - an `if` without `else` as a value is a load error;
  - `rows`, `columns` and `tiles`;
  - what named functions and `use` see;
  - capture by value;
  - annotations on numbers;
  - the `&` rules;
  - the merge-check tolerance;
  - truncated `%`;
  - error positions.

Later the same day (round 74), Frode decided names and scope (`let` reassignable, named functions as immutable bindings at their
declaration, no hoisting or recursion, capture of values, shadowing across scopes, reserved words, every syntax a `std.` call),
indexing (one integer index along the first axis; `take`, `slice`, `.length`, `axis:`), reductions recognised by shape (no `max=`),
yields passed on by statement loops, `argmax` and `intdiv`, no negative positions or axes, and creation functions with an explicit
dtype. LANGUAGE.md has each.

Round 75 (Frode, 2026-11-19): `a to b [step c]` as a primitive (an iota, never listed; `range` and `linspace` defined with it), `a \ b`
for `intdiv`, no `for` (reserved) and every `foreach` desugared to iteration over `0 to n - 1` plus indexing, bracket assignment outside
a parallel loop by its canonical form and inside one as a reduction into the position, `all`, `any`, `prod` and `argmin`, no `any` dtype
word, the cost guarantee "reading part of a parallel foreach's result computes only that part", and unused values not computed.

Round 76 (Frode, 2026-11-19, `kitchen_sink.skein`: the whole language by example, with status tags; its sections run as the
conformance cases `ks01` .. `ks16`): explicit imports as declarations and wildcard imports shadowable, `.shape` and `.dtype` the only
properties, kinds that don't mix and weak numbers that must fit, list literals as tensors, `to` a weak int, one-integer or 1-axis
brackets with positions known when building checked then, 1-axis `argmax`/`argmin`, `equals`, `assert`, `?`, `linspace` with its
dtype, JSON imported as source (`use "config.json" as cfg;`: a record checked when loading, weak numbers, `has`, null keys present
but unusable), `x is T`, strings indexed as their UTF-8 bytes, `&&`/`||` short-circuiting on known Bools, a recipe as a function of its
config with a per-model file, one error format with the operand
underlined, `foreach (…) => e`, the yield's shape from building the body, no
truth value for a tensor, build-time structural recursion, and the standard library in SkeinLang wherever it can be.

Round 102 (Frode, 2026-12-01): braceless bodies. An expression never owns a `;`, a statement ends with one, a block ends with `}`,
and a construct whose grammar ends with a body owns no terminator (the body's `;` or `}` ends it, and whatever ends with it: a let,
an assignment, a yield, a function); a `;` after a `}` is an empty statement and a doubled `;` is never needed. `if`, `else` and `foreach` take
a block or one statement; a dangling `else` binds to the nearest `if`; a foreach with a bare statement body is a whole value or a
statement, never an operand; an if used as a value needs blocks and an else, or `?:`; the parse errors write the fixes out
(LANGUAGE.md, conformance `p03` .. `p11`, `ks10`).

Open questions, with the conservative choice made:

1. (Ranges among other indices, and the range desugaring under shadowing: gone with ranges.)
2. **Reserved words with a meaning as `let` names** (decided, round 75): a load error naming the word ("'if' is a reserved word"), as for
   the other reserved words, wherever a name is declared.
3. **Decode with a key/value cache** (decided, round 73): `sk_lang_compile()` keeps a lowered, planned program; the token loop stays in
   the host; the caches are an input and an output of a fixed capacity, the position a scalar input; attention over the cache masks by
   position (`attentionKv`), so shapes stay static. Lowered, `x[i] = v` of rows along the first axis is `update_slice` (one position known
   when building) or `set_rows` (positions from the data), not a set of the flattened tensor.
4. **Weight names** (decided, round 80): a checkpoint binds as a flat record keyed by each tensor's literal name; the dots mean nothing.
   Keys computed when building (template literals, `` `model.layers.${i}.${rest}` ``, round 82; `concat`) are checked like literal ones (did you mean); `qwen3.skein` builds them with
   `layerKey(i, rest)` in a layer loop over `0 to cfg.num_hidden_layers - 1`, which runs element by element when building, so the
   lowered graph is the same as round 79's. One recipe per naming: a GGUF recipe uses GGUF's own names (`blk.3.attn_q.weight`), no table.
5. **Reshape, permute and concat** (decided, round 73): built in, as above; the names are provisional.
6. **An optional record field** (solved, round 80): `has(w, key)` on bound weights is a Bool known when building, so one recipe covers
   an optional tensor such as Llama's missing `q_norm`.
