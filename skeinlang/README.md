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
  - `.max(n)` and `.min(n)` are not lowered: libskein's core has no scatter-max or scatter-min.
- **`&` write-back** is a functional update (`set_rows` at the view's positions); the variable holds the new tensor.
- **Bracket assignment**:
  - `=` is `set_rows`.
  - `+=` and `-=` are `scatter_add`, so duplicates combine.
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
- **Run checks**: positions from the data, keys, `.put`'s duplicates and missing keys, and integer `%` by zero. These are extra outputs
  of the graph, read after the run; the first element that fails gives the interpreter's error, at its position.
- **ggml placement**: a ggml device that can't run a step runs the graph placed over the device and the host (`reference:cpu`), with a
  warning in the diagnostics. ggml holds no Float64 and no integer bit operations.
- The merge check stays the interpreter's (checked mode): the lowering doesn't use the merge rule.
- **Not lowered yet**, each a build error that starts `not lowered yet:`:
  - standalone filters (above);
  - keyed `.max(n)` and `.min(n)`;
  - `bitcast` (no core operation);
  - `fma` (no fused multiply-add in core);
  - sizes, counts and range ends that depend on the data (shapes are static);
  - conditional yields in loops over arrays;
  - an `if` on data that chooses between functions, strings or records of different fields;
  - `x[i] op= v` with an `op` other than `+` and `-`, when positions come from the data or repeat;
  - `&` over a view chosen by the data;
  - `zip` of an array and a tensor.

| Construct | Lowered to |
|---|---|
| operators, broadcasting, `@`, `.T`, casts, math functions, `maximum`/`minimum` | primitives (`floor`, `ceil`, `round`, `trunc` from `floor_divide`) |
| reductions `sum`/`max`/`min`/`mean` (axis, keepdims) | `sum`, `max` (and negation for `min`) |
| views: `first`, `last`, `from`, ranges, `reverse`, `step`, `unsqueeze`, `rows`, `columns`, `tiles`, `firstElement`/`lastElement` | `take`/`reshape`/`permute` at positions known at build time |
| brackets: positions, `LAST`, `...`, outer, `zip` paired; positions from data | `take` of flat positions; run checks |
| parallel `foreach` (map, expand, zip, keys, destructuring, nested) | batched (an axis per loop) |
| reductions in loops `+= *= max= min= &= \|= ^=` | reduce over the loop axis |
| `foreach sequential`, `merge` loops | `sk_scan` (first iteration peeled) |
| keyed `.sum(n)` / `.put(n)` | `scatter_add` / `set_rows` (+ checks) |
| keyed `.max(n)` / `.min(n)` | not lowered (no scatter-max/min in core) |
| `&` write-back, `x[...] = v`, `x[...] += v` | `set_rows`, `scatter_add` |
| `x[v => ...] = e` | `where` |
| `if` and `?:` on data | both branches, `where` |
| conditional yields consumed by `sum`/`max`/`min`/`mean` | masks |
| standalone filters, predicates in brackets, `compress(mask from data)` | not lowered (length depends on the data) |
| `bitcast`, `fma` | not lowered (no core operation) |
| functions, lambdas, records, arrays, loops over arrays | inlined / unrolled at build time |

On the conformance suite, every target gives the same picture:

- 150 of 165 cases lowered and agreeing with the interpreter;
- 13 not lowered yet;
- 2 interpreter only, because their error is the merge check's.

How the 150 cases ran differs by target:

- reference and pjrt: entirely on the target;
- ggml-cpu, ggml-cuda and ggml-vulkan: 42 placed partly on `reference:cpu`, mostly Float64 inputs; FlashAttention (Float32) runs
  wholly on the device.

**Exposure**

- Experimental C entry points in `core/include/skein.h`: `sk_lang_check()` and `sk_lang_run()`. They take named host tensors in and out,
  and the options `merge_check=true` and `lower=<target>`.
- A CLI: `tools/skl/skl.cpp`, built as `tests/skl`, with the commands `check`, `run [--merge-check] [--lower <target>]` and
  `test [--lower <target>]`.
- There is no PHP API yet.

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
