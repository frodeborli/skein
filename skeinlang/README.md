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

The interpreter is slow and plain, meant to be obviously correct: it is the oracle that the later lowering will be compared against.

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

**What it does not do yet**

- There is no lowering to ggml or XLA (the next round).
- It has no gradients and no kernel-level code generation.
- Several standard-library functions are missing: `softmax`, `attention`, `rmsNorm`, `linear`, `silu`, `sort`, `topk`, Philox random
  numbers, convolution, `reshape`.
- It cannot read `model.skein` + `config.json` + weights.
- It has no `skein verify`.
- Checked mode is always on: there is no fast mode.
- The cap on generic versions is not checked: the interpreter compiles nothing, so there are no versions to count.

**Exposure**

- Experimental C entry points in `core/include/skein.h`: `sk_lang_check()` and `sk_lang_run()` (named host tensors in and out, with option
  `merge_check=true`).
- A CLI: `tools/skl/skl.cpp`, built as `tests/skl`, with the commands `check`, `run` and `test`.
- There is no PHP API yet.

**Merge check.** With `merge_check=true`:

- Every parallel `foreach` with a `merge` rule also runs split into chunks. The splits are every element alone, halves, 1 + the rest,
  the rest + 1, chunks of 2 and chunks of 3.
- The chunks' states are combined by the rule, and reductions by their operators. The result is compared with the in-order result,
  within a tolerance relative to the dtype.
- The check also tests that the initial state is the rule's identity: `merge(initial, s)`, `merge(s, initial)` and
  `merge(initial, initial)`.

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

    build/tests/skl test skeinlang/conformance      # ctest: skeinlang_conformance; tools/asan.sh runs it under ASan/UBSan
    python3 skeinlang/conformance/make.py [--check]

## Questions about the draft

Where the draft is silent or ambiguous, the interpreter picks the most conservative behaviour, usually an error. Each question below
says what was chosen.

1. **The version line.** LANGUAGE.md says a file *may* start with `skein 1;`.
   - Chosen: a missing version is a load error.
   - The examples now start with `skein 1;`.
2. **Bracket ranges cannot be written.** The draft's ranges (`x[1..3]`, `x[2..]`, `x[.., 0]`) are not in the grammar. The grammar's
   `a:b:c` slices are not in the draft, although the `&` section names `x[a:b]` as a view.
   - Chosen: slices are a load error.
   - What works: positions, `LAST`, `...`, integer tensors (outer), `zip(...)` (paired), predicates, and the named views.
3. **Two families of named views.** The bracket section has `head`, `tail`, `reverse`, `step`, `unsqueeze` and `compress`, and "nothing is
   clamped". Frode's preference has `first`, `last`, `from`, `firstElement` and `lastElement`, with clamping.
   - Chosen: both. `head(n)`/`tail(n)` past the end is a run error; `first(n)`/`last(n)` clamp; `from(i)` past the end is empty.
   - Which family stays?
4. **FlashAttention does not broadcast as written.** `max(scores, axis: -1)` is `[64]`.
   - `s.acc * c` (`[64, d] * [64]`) is an error under NumPy's rule.
   - `exp(scores - m)` subtracts along the wrong axis, silently, because the tile is square.
   - `keepdims: true` fixes both. `examples/flash.skein` and `foreach_all.skein` #27 now use it; LANGUAGE.md is unchanged.
5. **Shadowing.** The draft's FlashAttention declares `let m` inside a function whose annotation names the dimension `m`.
   - Chosen: an inner scope may shadow an outer variable.
   - Declaring a name twice in one scope is an error.
   - A variable may not take the name of one of your functions.
   - Standard-library names may be shadowed, with a warning.
6. **Default dtypes.** Numbers are weak scalars. Alone, they become Int64, Float64 or Bool (libskein's rule).
   - Chosen: `zeros(shape)` is Float32 unless `dtype:` is given; `range(n)` is Int64.
7. **unpack4 does not give signed nibbles.** In `(b & 15) - 8` with `b: u8`, the 8 takes the dtype u8 and the result wraps.
   - `conformance/fe08` pins what the rules give, and `fe08b` shows the conversion that gives signed nibbles.
8. **`max`, `min` and `sum` are overloaded.** Each is three functions: a reduction (`max(x, axis: ...)`), an element-wise function
   (`max(a, b)` in FlashAttention's merge rule) and a keyed reduction (`.max(n)`). This conflicts with "one name, one function".
   - Chosen: decided by the arguments.
9. **`.put(n)` with a position no key reaches** is not specified.
   - Chosen: a run error.
   - `.max(n)` and `.min(n)` leave such positions at their identity (∓inf, or the integer limits).
10. **An empty unkeyed result** has no known element shape.
    - Chosen: shape `[0]` with the source's dtype.
11. **An `if` without `else` used as a value.**
    - Chosen: a load error.
12. **`rows()`, `columns()` and `tiles()`.**
    - `rows()` and `columns()` are defined for 2-d tensors only.
    - `tiles(t)` of a length that is not a multiple of `t` is a build error (partial tiles are not specified).
    - `tiles(a, b)` is a collection of tiles in row-major order, keyed by the tile's position in that order.
13. **What named functions and `use` see.**
    - Chosen: named functions do not see the script's top-level `let`s.
    - `use` imports functions only, and imports are not transitive.
14. **When lambdas read outer variables.**
    - Chosen: their values when the lambda is made.
15. **Comparison chains.** The tree does not keep parentheses, so `(a < b) < c` is rejected like `a < b < c`.
16. **Annotations on numbers.** `scale: f32` accepts a number, `i8` an integer number.
17. **Other `&` cases.**
    - `&` with a destructuring list (`as &[a, b]`) is a load error.
    - `&` over a view that holds one position twice is a run error.
    - Assignment does not add record fields.
18. **"Within rounding" for the merge check.**
    - Chosen: relative 1e-4 (f32), 1e-9 (f64) and 1e-2 (16-bit), of the larger value plus the tensor's largest magnitude.
19. **`%`.** Chosen: C's `fmod` (PHP's and php-skein's `%`), not Python's floor modulo.
20. **Positions of `yield`.** The tree places a `yield` at its value (or key), not at the keyword, so its errors point there.
