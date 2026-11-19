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
- The language itself is interpreted directly: foreach, yields, keyed yields and their `.sum/.max/.min/.put(n)`, reductions, `&`
  write-back through views, `sequential`, `merge`, broadcasting, `zip`, records, function values, and `if` expressions.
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
- **Reductions** (`s op= e` in a parallel loop) are the body's contributions reduced over the loop axis: `sum`, `prod`, `max`, a
  max of negations for `min`. For `&`, `|` and `^`: on Bools, max, min and a sum mod 2; on integers, a fold over the axis (libskein has
  no bitwise reduction).
- **`foreach sequential`, and loops with a `merge` rule**, are `sk_scan`.
  - Merge loops run in order, which is correct by definition; splitting by the merge rule is an optimisation for later.
  - The first iteration is built as the interpreter runs it, which fixes the types of the state (weak numbers included).
  - The rest is one scan over the remaining rows. Its carries are the variables the body assigns.
- **Keyed yields**:
  - `.sum(n)` is a `scatter_add`.
  - `.put(n)` is `set_rows`, checked for duplicate and missing keys.
  - `.max(n)` and `.min(n)` are `scatter_max` / `scatter_min` (core primitives since round 72) into the identity: ±inf for floats, the
    type's limits for integers, `false`/`true` for Bools.
- **`&` write-back** is a functional update (`set_rows` at the view's positions); the variable holds the new tensor.
- **Bracket assignment**:
  - `=` is `set_rows`.
  - `+=` and `-=` are `scatter_add`, so duplicates combine.
  - `max=` and `min=` are `scatter_max` / `scatter_min`, combined with the old values, so duplicates combine too.
  - Other `op=` are a gather, the operator and `set_rows`, for positions known at build time and distinct.
  - `x[v => ...] = e` is a `where` over the predicate.
- **`if` on data** builds both branches and selects (`where`), field by field. A branch that always fails (a run error) becomes a check
  that its condition never holds when the program runs: `if (i < n) { x[i] }` is safe.
- **Conditional yields** carry a mask. `sum`, `max`, `min` and `mean` consume them: masked-out elements are the reduction's identity,
  and nothing is compacted.
  - A **standalone filter**, whose length depends on the data, is not lowered. That was the choice between a host round-trip and an
    error; the error is clear (`not lowered yet: a conditional yield as a result ...`).
  - The same holds for a predicate in brackets, and for `compress` by a mask computed from the data.
- **Function values, lambdas, records, arrays, strings** are build-time values; calls are inlined. Loops over arrays are unrolled at
  build time.
- **The standard library's named operations** (below): a call of `silu`, `softmax`, `rmsNorm`, `rope` or `attention` from `std.skein`
  lowers to libskein's named operation (`silu`, `softmax`, `rms_norm`, `rope`, `attention`) when its arguments are ones the operation
  takes: Float32 or Float64 tensors, and for `attention` no loop axes. Otherwise the definition is inlined like any function.
- **`x[i]` along the first axis** (positions known or from the data) is a `take` along that axis. Other bracket forms gather the
  flattened tensor at element offsets.
- **Run checks**: positions from the data, keys, `.put`'s duplicates and missing keys, and integer `%` by zero. These are extra outputs
  of the graph, read after the run; the first element that fails gives the interpreter's error, at its position.
- **ggml placement**: a ggml device that can't run a step runs the graph placed over the device and the host (`reference:cpu`), with a
  warning in the diagnostics. ggml holds no Float64 and no integer bit operations.
- The merge check stays the interpreter's (checked mode): the lowering doesn't use the merge rule.
- **Not lowered**, each a build error that starts `not lowered yet:`. Round 72 decided each case:

  | Case | Decision | Why |
  |---|---|---|
  | standalone filters, a predicate in brackets, `compress` by a mask from the data, indexing a conditional yield | an error, by design | the length depends on the data, and shapes are static |
  | sizes, counts, range ends and `from` from the data, `zeros` of a data size | an error, by design | the same: a shape from the data |
  | an `if` on data choosing between functions, strings or records of different fields | an error, by design | a graph value has one type; build-time values can't be selected by run-time data |
  | `&` over a view chosen by the data | an error, by design | the view's shape would depend on the data |
  | `bitcast` | stays in the interpreter | it doesn't meet the feature ledger's bar for a primitive: ONNX has no bitcast (a byte-level `Cast` doesn't exist), and no composition is exact |
  | `fma` | stays in the interpreter | no ONNX operator; `a * b + c` rounds twice, so a composition would give other values than the definition |
  | conditional yields in loops over arrays | waits | loops over arrays are unrolled; a mask per unrolled element is possible but no case needs it yet |
  | `zip` of an array and a tensor | waits | the same unrolling question |
  | `x[i] op= v` with an `op` other than `+`, `-`, `max`, `min`, positions from the data or repeating | waits | needs a scatter per operator (`*=`: `scatter_mul`), not in core |
  | keyed `.max(n)` / `.min(n)`, `x[i] max=` / `min=` | **lowered** (round 72) | `scatter_max` / `scatter_min`: core primitives that meet the bar (ONNX `ScatterElements` max/min, `stablehlo.scatter` with max/min) |

| Construct | Lowered to |
|---|---|
| operators, broadcasting, `@`, `.T`, casts, math functions, `maximum`/`minimum` | primitives (`floor`, `ceil`, `round`, `trunc` from `floor_divide`) |
| reductions `sum`/`max`/`min`/`mean` (axis, keepdims) | `sum`, `max` (and negation for `min`) |
| views: `first`, `last`, `from`, ranges, `reverse`, `step`, `unsqueeze`, `rows`, `columns`, `tiles`, `firstElement`/`lastElement` | `take`/`reshape`/`permute` at positions known at build time |
| `x[i]` along the first axis (`i` a number or integer tensor, known or from data) | `take` along the axis; run checks |
| brackets: positions, `LAST`, `...`, outer, `zip` paired; positions from data | `take` of flat positions; run checks |
| parallel `foreach` (map, expand, zip, keys, destructuring, nested) | batched (an axis per loop) |
| reductions in loops `+= *= max= min= &= \|= ^=` | reduce over the loop axis |
| `foreach sequential`, `merge` loops | `sk_scan` (first iteration peeled) |
| keyed `.sum(n)` / `.put(n)` | `scatter_add` / `set_rows` (+ checks) |
| keyed `.max(n)` / `.min(n)` | `scatter_max` / `scatter_min` into the identity |
| `&` write-back, `x[...] = v`, `x[...] += v`, `x[...] max= v` / `min= v` | `set_rows`, `scatter_add`, `scatter_max` / `scatter_min` |
| `x[v => ...] = e` | `where` |
| `if` and `?:` on data | both branches, `where` |
| conditional yields consumed by `sum`/`max`/`min`/`mean` | masks |
| standalone filters, predicates in brackets, `compress(mask from data)` | not lowered (length depends on the data) |
| `bitcast`, `fma` | not lowered (interpreter only, by decision) |
| functions, lambdas, records, arrays, loops over arrays | inlined / unrolled at build time |
| `std.skein`'s `silu`, `softmax`, `rmsNorm`, `rope`, `attention` | named operations `silu`, `softmax`, `rms_norm`, `rope`, `attention` |

On the conformance suite (round 72), every target gives the same picture, the Mac's ggml-metal included:

- 159 of 173 cases lowered and agreeing with the interpreter;
- 12 not lowered (the decisions above);
- 2 interpreter only, because their error is the merge check's.

How the 159 cases ran differs by target:

- reference and pjrt: entirely on the target;
- ggml-cpu, ggml-cuda, ggml-vulkan and ggml-metal: 44 placed partly on `reference:cpu`, mostly Float64 inputs; FlashAttention
  (Float32) runs wholly on the device.

**Exposure**

- Experimental C entry points in `core/include/skein.h`: `sk_lang_check()` and `sk_lang_run()`. They take named host tensors in and out,
  and the options:
  - `merge_check=true`;
  - `lower=<target>`;
  - `bind.<input>=<path>` (round 72): a file bound to a script input. A `.json` file becomes a record of its values (null is left
    out). Anything else is a tensor file or checkpoint read by `sk_load` (safetensors, sharded or not, `.npz`, ...): a record of its
    tensors by their dotted names, where numeric parts make arrays, so `model.layers.3.mlp.up_proj.weight` is
    `w.model.layers[3].mlp.up_proj.weight`. Lowered, the tensors are graph constants that are views of the mapped file (no copy).
    Interpreted, they are read once. The names stay the checkpoint's: there are no names in the language and no table of them;
  - `policy.<key>=<value>` (round 72): the lowered graph's policy after `prefer=accuracy`, `matmul_precision=highest`
    (`policy.deterministic=true`);
  - `explain=true` (round 72): an `info` diagnostic naming the standard-library calls that became named operations, and each stage of
    the placement with its operations.
- A CLI: `tools/skl/skl.cpp`, built as `tests/skl`, with the commands `check`, `run [--merge-check] [--lower <target>] [--bind
  <input>=<file>] [--policy <key>=<value>] [--explain]`, `generate` (greedy decoding: the script gives the next token's id from
  `tokens`; `--tokens <ids> --steps <n>`) and `test [--lower <target>]`.
- There is no PHP API yet.

## The standard library (`std.skein`)

`skeinlang/std.skein` is part of every program, compiled into libskein. Its functions are written in SkeinLang, and that definition is
what the interpreter runs:

- `silu(x)`, `softmax(x, axis)`, `rmsNorm(x, weight, eps)`, `linear(x, w)` (`x @ w.T`), `swiGlu(x, wGate, wUp, wDown)`;
- `rope(x: [..., t, d], positions: [t], theta)`: rotation by halves, as Llama and Qwen have it;
- `attention(q: [hq, t, d], k: [hk, s, d], v: [hk, s, dv], causal)`: grouped heads (`hq` a multiple of `hk`), causal from the end
  (the queries are the last `t` of `s` positions).

A script's own function of the same name shadows it, with a warning. When lowered, the five that are named operations become those
operations (above), so a backend's kernels apply. The conformance cases `std_*.skein` check both ways against NumPy: interpreted
they run the definitions, lowered they run the named operations, and both agree with the same expectation (on reference, ggml and pjrt
in the round-72 gates).

## A model recipe (`models/qwen3.skein`)

`models/qwen3.skein` is Qwen3 (dense) in SkeinLang: the next token's id after `tokens`, greedy, from the Hugging Face checkpoint and
`config.json` bound as `w` and `cfg`. It computes in Float32, as skein-std's Generator does by default.

    skl generate --lower ggml-cuda:0 --policy deterministic=true --explain --bind w=$HOME/models/qwen3-0.6b \
        --bind cfg=$HOME/models/qwen3-0.6b/config.json --tokens 151644,872,198,3838,374,279,6722,315,9625,30 --steps 8 skeinlang/models/qwen3.skein

`models/generator.php` runs skein-std's Generator the same way (prefer 'accuracy', deterministic, Float32). The round-72 gate
(`runs/r72/recipe.sh`) compares the two on ggml-cuda, ggml-vulkan and pjrt.

- **Prefill only.** Each step runs the whole sequence again, lowered and planned again. A key/value cache needs things the language
  and the C entry points don't have yet (questions for Frode, below).
- **Llama** shares everything but the queries' and keys' norms and Llama 3's rope scaling (frequency factors). It isn't written yet:
  the recipe would need an optional record field (`if (w has q_norm)`) or two recipes, which is a language question.
- **Head split and merge without reshape.** The language has no reshape, permute or concat. `heads()` and `merged()` are gathers
  (`x.T[range(h).unsqueeze(-1) * d + range(d)].T`), which lower to `take`.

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
- Ranges: `x[a..b]` is `x.from(a).first(b - a)` (half-open, clamped). The grammar's `a:b` slices are gone; open-ended ranges may come
  later.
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

Open questions, with the conservative choice made:

1. **A range among other indices** (`x[1..3, 0]`) is a load error: the desugaring is defined for the first axis. Select first, then
   take the range.
2. **The range desugaring ignores shadowing**: `x[a..b]` means the standard library's `from` and `first` even where a file defines its
   own.
3. **Decode with a key/value cache** (round 72) is not written: prefill only. Two things are missing, and neither is a small step:
   - a compiled program that stays: `sk_lang_run()` checks, lowers, places and compiles on every call (8 to 10 s a step for
     qwen3-0.6b on ggml), so carrying a cache between calls would not make a step cheaper;
   - the cache's shape in the language: a record per layer of `[h, max, d]` tensors as an input and an output, written with
     `cache.k[pos] = k` at a position from the data. The bracket write lowers (`set_rows`), but the attention over the first `pos + 1`
     rows needs a mask or a length from the data, which shapes can't carry.
   The choice so far: wait for Frode's call on a persistent `sk_lang_compile()` and on masks versus lengths for caches.
4. **Weight names** (round 72): a checkpoint binds as a record by its own dotted names, with no table. Hugging Face names fit the
   recipe as they are; a GGUF file's (`blk.3.attn_q.weight`) don't. A per-family table (C++ or a companion file next to the recipe)
   would map them; none exists yet.
5. **Reshape, permute and concat** aren't in the language. The recipe splits and merges heads with gathers. Should the language get
   `reshape` (or `split(axis, n)` / `merge(axes)`) so recipes read like the math?
6. **An optional record field** (Llama has no `q_norm`): no way to test for a field, so one recipe can't cover both families yet.
