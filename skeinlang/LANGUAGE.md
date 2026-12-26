# SkeinLang

> **Draft, version 1.** This describes language version 1 (`skein 1;`) as a draft: it may still change. libskein has a reference
> interpreter (the oracle) and a first lowering onto its expression graphs, both experimental (README.md).

SkeinLang is Skein's small language for two jobs:

- **model recipes** (`model.skein`): how a model family is wired, read by each binding's interpreter to build native objects (real
  layers, properties, weight names). A new architecture is a new `.skein` file next to the weights: no libskein or binding release.
- **computations**: tensor expressions that compile together with the rest of a recipe (fusion, gradients, every backend), and, at the
  kernel level, loops over rows and tiles that compile to GPU code.

It reads like PHP and C: `let`, `foreach`, `yield`, `if`, `=>`, `[k => v]`-style keys. Underneath it is pure: values, never references.

## Values and variables

- Every value is a value: tensors, numbers, strings, lists, records (`{ m: 1, l: 0 }`) and functions. There are no pointers and
  no aliasing: assigning to one variable never changes another (PHP's copy-on-write arrays, Swift's value types).
- A record is a fixed-shape anonymous struct: its fields come from its literal and are read with a dot (`s.m`), or with a literal
  string in brackets for a key that is not a name (`cfg["rope-type"]`: the same field access, the same check). A field the checker can
  see is missing (of a literal, of a `let` of one, of such a record's field, of an imported JSON document) is a load error, read or
  assigned, with the closest field ("did you mean …") or a few of them; otherwise a build error. Assignment never adds a field. A
  computed string in brackets reads no field (an error). `has(r, "k")` is a Bool, known when loading for a record the checker sees.
  **A record literal takes keys that are not names** as literal strings (round 77): `{ "rope-type": "linear", dim: 128 }`, read with
  the same literal string (`r["rope-type"]`) under the same load-time checks as imported JSON. A string key that is a name is that
  field (`{ "dim": 1 }.dim` is 1); one field declared twice (`{ dim: 1, "dim": 2 }`) is a load error (`j19`, `j20`, `j21`). A field
  read error points at the field's name, underlined.
- **A JSON file is source** (Frode, 2026-11-19, replacing the maps and boxes of earlier that day): `use "config.json" as cfg;` makes
  the document a record named `cfg`, as if written as a record literal at the `use` (TypeScript's `resolveJsonModule`). Numbers are
  weak literals, an int or a float as written (`28`, `28.0`, `1e-6`); strings, `true`/`false` and nested objects are strings, Bools
  and records; an array is a list literal (one shape: a tensor, otherwise a list). A JSON file is imported only this way, named.
  **JSON `null`**: the key is there (`has` is true), and every use of its value (reading, comparing, storing, passing, `is`) is a load
  error, "<key> is null in <file>; Skein has no null value" (an array holding a null: reading the array). There is no null test yet,
  so that a null value can come later without changing what a program means. The file is one of the build's inputs, as a used
  `.skein` file is. A recipe is a function of its config, used by a per-model file next to the checkpoint
  (`use "../qwen3.skein" qwen3; use "config.json" as cfg; qwen3(cfg)`); the weights stay run-time inputs.
- **Strings are bytes**: a string is a `u8` tensor of its UTF-8 bytes when indexed (`"linear"[0]` is 108; positions are byte
  offsets). `x[e]` always parses as one index; its meaning comes from the types when building (`"linear"["factor"]` is an error: a
  string's index is an integer).
- **Template literals** build strings (round 82, Frode's decision: JS-style). `` `text ${e} text` `` is a string, a `u8` tensor of its
  UTF-8 bytes. `${e}` takes a string (a `u8` tensor of one axis) or an integer known when building, written as its decimal digits (`0`,
  `-305`, past 2^32); anything else is a build error, "${} takes a string or an integer known when building, not …": a float (no number
  formatting yet), a run-time value, a tensor of more than one element that is not a string, a record, a Bool (`tl06`–`tl09`). Escapes as
  in JS: `` \` `` `\$` `\\` `\n` `\t` `\u{...}` (a code point as UTF-8, U+FFFD past U+10FFFF or for a surrogate; `\u{...}` works in `"..."` strings too); `\${` is text. A `$` not
  followed by `{` is text. `${ }` holds any expression, a `}` inside it belongs to the expression (a record, a block, a nested template:
  `tl05`). A literal without `${}` is a plain string (`tl01`). An unterminated literal is a parse error at the end of the input, "expected
  the closing ` of the template literal" (`tl10`). The loader desugars it to `concat(["text", std.__text(e), " text"])`; `__text` is
  internal (`std.skein`). `concat` (a list of 1-axis tensors joined; strings join as their bytes) stays public.
- `let x = …;` declares a variable, and a `let` variable may be reassigned (`x = …`, `x += …`, `x = y = 2`); assignment is an expression
  whose value is the assigned value. There is no `var`, and no `++` or `--` (Frode, 2026-11-19).
- A block `{ …; e }` is an expression: its value is its last expression. A script's value is its last expression.
- **Functions.** `f(a) => e;` and `f(a) { block }` declare a named function. It is sugar for an immutable binding
  `let f = (a) => …;` made at the declaration: it is bound only from there on and it is not hoisted (a call of a function declared
  further down is a load error). The one difference: a named function sees its own name, for build-time recursion only (see
  "Termination"). Named functions are declared
  at the top level of a file only; inside a block, write `let g = (a) => …;`. Assigning to a function's name is a load error.
  `f(a) => { … }` with statements in the braces is a load error with a hint (write `f(a) { … }`); `f(a) => { m: a }` is a record and
  stays legal. Lambdas keep `=>` in both forms: `x => e`, `(a, b) => e`, `(a) => { …; e }`.
- **Capture.** Every function and lambda captures the values of the outer names it uses at the moment it is made: a later
  reassignment of such a name does not change what the function sees, and is not an error. There is no capture list. A function or
  lambda may not assign an outer variable (a load error).
- Parameter defaults may read the parameters before them: `softmax(x, axis = length(x.shape) - 1)`.
- **Scopes.** The file, a block, a function body and a `foreach` body are scopes.
  - Declaring a name twice in one scope is a load error naming the first declaration (functions, `let`s and `use`d names alike).
  - Using a name above a later declaration of it in the same scope is a load error naming both positions: a name has one meaning in
    a scope.
  - A name may be declared in an inner scope that an outer scope already has: it shadows it until the scope ends, with no warning,
    standard-library names included (`let max = 3;` is fine; `std.max(x)` still reduces). New standard-library functions therefore
    never break existing recipes.
  - **A function is a variable** (Frode, round 77: "A variable can hide a variable in an enclosing scope, and a function is a
    variable"). Calling a name that a non-function hides is an error naming the hiding declaration, in the one format: "rows is not a
    function here: the variable declared at 6:1 hides it", at load time when the declaration is obviously not a function (a number, a
    string, an array, a record, a loop's value), otherwise when building. `x.f(a)` looks `f` up the same way: a local `let rows = …`
    makes `x.rows()` in its scope that error, and `std.rows(x)` still calls the standard library's (`l67`, `l68`, `l69`; this settles
    the r75 `step` question the same way).
- Calls always have parentheses. `x.f(a)` means `f(x, a)` for whatever `f` is in scope (built-in, standard library or yours), named
  arguments included: `scores.max(axis: 1)` is `max(scores, axis: 1)`. A dot without parentheses is a record field or one of the two
  tensor properties, `x.shape` (the sizes, a weak integer tensor as the literal `[5, 4, 3]` is) and `x.dtype` (round 76: there is no
  `.length` and no `.T`; write `length(x)`, which is `x.shape[0]`, and `x.transpose()`; both are errors with that hint). `r.step(x)` is
  always the function `step` called with `r` first; to call a function stored in a record field, write `(r.step)(x)`.
- **What ends what** (Frode, round 102). An expression never owns a `;`, a statement ends with one, and a block ends with `}`. A
  construct whose grammar ends with a body (a block, or a braceless single statement) owns no terminator: the body's own `;` or `}`
  ends it, and so, transitively, whatever ends with that construct: a `let`, an assignment, a `yield`, a function `f(x) => …`, a
  lambda. `let z = foreach (x as y) { … }` needs no `;`; one written after the `}` is accepted as an empty statement, and a doubled `;` is
  never needed. `let a = foreach (xs as x) yield x * 2;` ends at the yield's `;`. A let whose value doesn't end with a body owns its
  `;` (`p11`). Only a `}` continues an expression (`foreach (…) { … }.sum(n)`, `{ … } * s`), never a braceless body's `;`: the next
  line starts a new statement.
- **Braceless bodies.** `if`, `else` and `foreach` take a block or exactly one statement: a `yield`, an assignment, an expression
  statement, or another `if` or `foreach` (not a `let` or `use`: a parse error that writes the block out). `=> value` stays a
  foreach's one-value body. `foreach (xs as x) if (x > 0) yield x;`, `if (c) s += 1; else s -= 1;`, `if (c) { … } else t = 2;`. A
  dangling `else` binds to the nearest `if`: in `if (a) if (b) x = 1; else x = 2;` the `else` is `b`'s (`p04`). A foreach with a bare
  statement body is a whole value (a let's, an assignment's, an argument's, an item's, a yield's, a lambda's or function's body) or a
  statement, never an operand: `f(foreach (x as y) yield y;)` is fine, `1 + foreach (x as y) yield y;` is a parse error that writes
  `foreach (x as y) { yield y; }` and `foreach (x as y) => y` (`p10`). A statement `foreach` inside an expression `foreach` passes
  its yields out, so `let z = foreach (x as y) foreach (y as w) yield w;` is flat, `[4]` for `x = [[4]]` (`p06`, `p03`, `p05`). An
  `if` used as a value still needs blocks with an `else`, or `c ? a : b`: that rule is about having a value, not about terminators
  (`p07`). A bare expression as a body without its `;` (`foreach (y as w) w }`) gets `foreach (y as w) { yield w; }` or
  `foreach (y as w) => w` (`p09`).
- One name, one function: no overloading.
- **A file starts with the language version it was written for: `skein 1;`.** It is required: a file without it, or with a version the
  compiler doesn't know, is a load error. The compiler keeps that version's behaviour for the file.
- `if (c) { … } else { … }` is an expression; `c ? a : b` too. An `if` without `else` is a statement: using it as a value is a load
  error (it has no value when the condition is false). An `if` known at build time chooses structure: only the branch it takes is
  built (`s62`). One decided by the data has **both branches in the build** (round 77): a position known at build time is checked in
  either branch, taken or not, and the interpreter reports the same build error as the lowered build (`b44`); at run time only the
  taken branch counts (the other's run errors never happen). A Bool tensor as the condition is a build error: "a tensor has no truth
  value: use all(), any() or ?:" (a 0-d one from the data is a run-time condition). The compiler may compute both branches and select (when that is invisible:
  reads inside a branch are guarded, so `if (i < n) { x[i] }` never reads out of bounds) or branch for real; it never assumes it may,
  for operations that depend on how neighbouring invocations execute (see "Room for graphics"). `explain()` shows which it chose.
  A condition on a loop's position alone (the position, an affine function of it, against a value known when building: `j <= i` in
  FlashAttention) is not data: the positions that take the branch are known when building, and only those are computed; a branch a
  position skips costs nothing (round 78, `fl01`, `fl02`).
- **`&&` and `||` short-circuit** on a Bool known when building: the other side is not built (`has(cfg, "rope_scaling") &&
  cfg.rope_scaling.factor > 1` never reads a missing field). On Bool tensors they are element-wise and both sides are built.
- An assignment is not allowed as a condition (`if (x = y)`) unless wrapped in extra parentheses: `if ((x = y))`. The grammar
  generalises this: an assignment stands alone as a statement, as a `let`'s value or as the value of another assignment (`x = y = 2`);
  inside any larger expression it needs parentheses (`f((x = 2))`, `(a = a + 1) > 2`).
- A closing brace followed by `.`, `[`, `(`, `?` or an operator continues the expression (`foreach (…) { … }.sum(n)`), as in
  JavaScript. So a statement right after a block statement can't start with `(` or `[`.
- Strings exist for configuration (`kind == "full_attention"`) and names; they are build-time values.
- `inf`, `nan`, `pi` and `e` are standard-library constants (shadowable like other standard-library names), not reserved words.
  Run settings such as `deterministic`, `prefer` and `requireKernels` belong to the Project (the runtime), never to a recipe.
- **Reserved words:** `let`, `true`, `false`, `foreach`, `yield`, `if`, `else`, `use`, `std`, which have a meaning, and `this`,
  `interface`, `is`, `return`, `match`, `enum`, `const`, `null`, `extends`, `class`, `struct`, `new`, `break`, `continue`, `for`, kept
  for later (there is no `for` loop: `foreach (0 to n - 1 as i)` is the counting loop). Declaring one as a name (a `let`, a parameter, a
  `foreach` binding, a function, a `use` list) is a load error that names it: "'if' is a reserved word: choose another name" (round 75:
  the keywords were a syntax error there). Reserved words stay usable as field names after `.` and as record-literal keys
  (`{ new: 1 }.new`). `as`, `sequential`, `concat`, `merge` and `skein` are contextual: keywords only in a `foreach` head and in the version
  line; `to` and `step` only after an operand (`a to b step c`), so a variable `step` and the method `x.step(2)` keep working.
- **Nothing is negative where a position or an axis is meant** (Frode, 2026-11-19): positions start at 0 and axes run 0 .. rank - 1;
  nothing counts from the end. A position or an axis outside its range is one error kind, "out of bounds" ("position 7 is out of
  bounds for length 5", "axis 3 is out of bounds for a tensor of rank 3 (axes 0..2)"). The last axis is `length(x.shape) - 1`, the
  last position `length(x) - 1`.

## Syntax and its canonical forms

Every piece of syntax is sugar for a call of the standard library through `std.` (Frode, 2026-11-19). The checker desugars first, so
what a program means is always a call, and shadowing a name never changes an operator: a program that declares its own `add` still
gets the standard library's addition from `+`. `std` is reserved: `std.name` is always the standard library's `name`, whatever the
program declares (`std.max(x)` beside a `let max`).

| Syntax | Canonical form |
|---|---|
| `a + b`, `a - b`, `a * b`, `a / b`, `a % b`, `a ** b`, `a @ b` | `std.add(a, b)`, `std.subtract`, `std.multiply`, `std.divide`, `std.fmod`, `std.pow`, `std.matmul` |
| `a == b`, `a != b`, `a < b`, `a <= b`, `a > b`, `a >= b` | `std.equal(a, b)`, `std.notEqual`, `std.less`, `std.lessEqual`, `std.greater`, `std.greaterEqual` |
| `a & b`, `a \| b`, `a ^ b`, `a << b`, `a >> b` | `std.bitwiseAnd(a, b)`, `std.bitwiseOr`, `std.bitwiseXor`, `std.leftShift`, `std.rightShift` |
| `a && b`, `a \|\| b` | `std.logicalAnd(a, b)`, `std.logicalOr(a, b)` (short-circuit on Bools known when building) |
| `x is f32[?, 128]` | a type test, annotation syntax on its right, a Bool decided when loading or building; no narrowing (yet) |
| `-a`, `!a`, `~a` | `std.negative(a)`, `std.logicalNot(a)`, `std.bitwiseNot(a)` |
| `c ? a : b` (a tensor condition) | `std.where(c, a, b)` |
| `a \ b` | `std.intdiv(a, b)` (on the level of `*` and `/`) |
| `a to b`, `a to b step c` | none: a primitive of the language, the integers from `a` (see "Ranges"); no function stands behind it |
| `x[i]` | `std.take(x, i)` |
| `x[i] = v` | `x = std.put(x, i, v)` (`x[i][j] = v` is `x = std.put(x, i, std.put(x[i], j, v))`) |
| `x[i] op= v` | `x = std.put(x, i, std.op(x[i], v))`: a position twice in `i` is `put`'s run error; nothing is combined |
| `x[k] op= v`, `x[k] = x[k] op v`, `x[k] = maximum(x[k], v)` (either order), `x[k] = v` in a parallel `foreach`, `x` from outside it | `x = std.scatter(x, ks, vs, "op")` once after the loop, `ks` and `vs` every iteration's `k` and `v` (see "Assigning through brackets"): repeated positions combine by `op` (`"+"`, `"*"`, `"&"`, `"\|"`, `"^"`, `"max"`, `"min"`); `"="` sets, a position written twice is a run error |
| `foreach (src as k => v) body` | `{ let s = src; foreach (0 to length(s) - 1 as k) { let v = s[k]; body } }` (see "foreach") |
| `foreach (…) => e` | `foreach (…) { yield e; }` |
| `s op= e` | `s = std.op(s, e)` (`+=` is `s = std.add(s, e)`) |
| `x.f(a)` | `f(x, a)`: the `f` in scope |
| `x.shape`, `x.dtype` | `x`'s sizes (a weak integer tensor), `x`'s dtype: the only properties |
| `?` | `std.?`, the constant -1: meaningful only as the one free size of a `reshape` |
| `f32(x)` (a dtype name called) | the conversion to that dtype |

The conformance suite has a case per form against its canonical form (`s34`, `s35`, `s36`, `s49` for `\`, `s51` for `foreach`).

## Types

- **Numbers are weak, of a kind** (round 76): a number literal is a weak int, a weak float or (`true`, `false`) a weak Bool. It has no
  dtype of its own: it takes the dtype of the tensor it meets (`x * 2.5` stays `f32` for an `f32` x; `b + 100` with `b: i8` is `i8`
  arithmetic and wraps). **Kinds don't mix**: a weak int meets integer and float tensors, a weak float only float tensors, a weak Bool
  only Bools: `0.5 * i64(x)` and `true + 1` are build errors (convert: `f64(i64(x))`). Weak numbers of int and float kind mix with each
  other (`2 + 0.5`). **A weak number must fit**: a weak int must be exactly a value of the dtype it meets (`300 * u8(x)`, `-1 * u32(x)`,
  `16777217 * f32(x)` are build errors); a weak float may round but not overflow (`0.1 * f16(x)` is fine, `1e10 * f16(x)` an error). An
  integer literal above i64 works until it meets its dtype: only `u64` holds it. Where nothing gives a dtype: `i64`, `f64`, `bool`.
- **Two typed tensors of different dtypes never mix**: `f32(a) + f64(b)` is a build error; convert one.
- **List literals** (round 76): `[a, b, …]` whose elements have one shape is a tensor: plain numbers unify as a weak int or a weak float
  (`[0, 1.0, 2]` is a weak float tensor), Bools as a weak Bool, typed tensors of one dtype stack (`[f32(a), f32(b)]`); a weak tensor
  takes the dtype of the typed one it meets and each of its numbers must fit it. Anything else (records, strings, different shapes,
  dtypes or kinds) is a list. The empty literal `[]` takes its dtype from its use (`all([])` is true). `a to b` is a weak int too.
- **Creation functions say their dtype**, by position or by name: `zeros(shape, f32)`, `zeros(shape, dtype: f32)`, `ones(shape, i64)`,
  `full(shape, 7.5, f32)`, `linspace(a, b, count, f32)`; there is no default (`zeros([3, 4, 5])` is a load error naming the missing
  dtype), and `zerosLike(t)` takes `t`'s shape and dtype. A foreach's positions are `i64` (convert them to mix with a float:
  `x + f32(i)`).
- **`a \ b`** (`intdiv(a, b)`) divides integers, truncated toward zero (PHP's `intdiv`); by zero it is a run error.
- **`%` is truncated** (C's `fmod`, PHP's `%`): the result has the sign of the left operand (`-7 % 3` is `-1`). Integer `%` by zero
  is a run error.

Annotations are optional and **only check**; they never convert and never select an overload.

| Annotation | Meaning |
|---|---|
| `[n, d]` | any type; two dimensions named n and d |
| `[..., d]` | any number of leading dimensions, the last named d; `...` may appear once, anywhere (`[b, ..., d]`) |
| `[8, ?, 16]` | fixed sizes and `?` (any size, unnamed) |
| `f32` | type only, any shape |
| `f32[n, d]` | both |
| `T[n, d], w: T[d]` | type variable: any type, the same for both |

A number meets an annotation as it meets a tensor: `scale: f32` accepts a number, `i8` an integer number, `bool` `true` or `false`.

- Equal dimension names must be equal sizes, within one parameter (`x: [n, n]`) or across parameters (`a: [m, k], b: [k, n]`); the
  check runs when building when sizes are known, otherwise once per run, and the error names the dimension and both sizes.
- A dimension name is an integer value in the body (`sqrt(d)`, `zeros([64, d], dtype: f32)`). When the size is known at build time it is a constant;
  when it is only known at run time (a sequence length) it is a symbolic size, a run-time integer.
- Lowercase in the type position must be a known type or family (`f32`, `f16`, `bf16`, `i8`, `u8`, `float`, `int`, `bool`); no dtype at
  all means any (`any` is not a dtype word: round 75);
  Capitalised is a type variable; lowercase names inside `[...]` are sizes. Sizes are integers usable in the body.
- Functions are generic: one compiled version per dtype and rank combination met. Sizes stay symbolic, so `f32[16, 64]` and
  `f32[32, 64]` share a version; the compiler may additionally specialise on a size when measuring shows it pays (an optimisation that
  never changes results). Compile-time values are parameters with defaults (`eps = 1e-6`, `tile = 64`); each distinct value is a version.
- **Conversion is explicit**: type names are conversion functions: `f32(x)`, `x.f32()`, `i8(round(x * s))`. The rules are ext-buffers':
  - float to integer: truncate toward zero, as PHP's `(int)`; NaN and infinities become 0; values out of range wrap modulo 2^bits.
    Rounding is a separate, explicit function: `round` (half to even), `floor`, `ceil`, `trunc`.
  - integer to float: rounded once, to nearest, ties to even.
  - float to a narrower float (`f32` to `bf16`, `f16`, an 8-bit format): rounded to nearest, ties to even; overflow gives infinity, or
    the largest value in formats without infinity; NaN into a format without NaN gives zero of the same sign.
  - `bitcast(x, u32)` reinterprets bits. An annotation such as `as [x: f32, y: f32]` checks; it is an error if the data is
  another type, and the message suggests the conversion.

- **Operators broadcast** by NumPy's rule (the rule of ext-buffers and Skein): shapes are compared from the last axis; two sizes fit
  when equal or when one is 1 (repeated to match); a missing leading axis counts as 1. `[n, d] + [d]` is `[n, d]`; `[n, 1] * [1, m]` is
  `[n, m]`; `[n, d] + [k]` is an error naming both shapes. A repeated axis costs nothing (a stride of 0). Watch for `[n] + [n, 1]`,
  which gives `[n, n]`: named dimensions in annotations catch it.

- `c ? a : b` with a Bool tensor condition is element-wise (NumPy's `where`): `a` and `b` are broadcast against `c`.

## Ranges: a to b [step c]

`a to b step c` is a primitive of the language (Frode, 2026-11-19), not sugar: no standard-library function stands behind it.

- Its value is the weak integer tensor `a + k * c` for k = 0, 1, … while not past `b` (weak as the literal `[0, 1, 2]`: it takes the
  dtype it meets; a foreach's own positions are `i64`): `b` is included only when it is exactly on the grid
  (`1 to 10 step 3` is `[1, 4, 7, 10]`, `0 to 9 step 4` is `[0, 4, 8]`). The step is 1 by default.
- **The sign of the step alone gives the direction**: there is no automatic -1. An end behind the start is empty (`5 to 4`, and
  `0 to n - 1` for n = 0); `10 to 1 step -3` is `[10, 7, 4, 1]`.
- `a`, `b` and `c` are integers known when the program is built. A float literal is a load error pointing to
  `linspace(a, b, count, dtype)`; `step 0` is a load error when written, a build error when computed; an end that depends on the data
  is not lowered yet. `a to b to c` is a load error ("ranges do not chain").
- **Precedence**: below arithmetic and shifts, above the bitwise operators and comparison: `0 to n - 1` is `0 to (n - 1)` and
  `0 to 3 < 2` is `(0 to 3) < 2`. `to` and `step` are contextual (above, "Reserved words").
- Lowered, it is recognised symbolically as an iota (`arange`): it is never listed, so `(0 to 1000000000)[5]` builds no list. As an
  index, `x[a to b step c]` with `c > 0` is a view of `x` (a strided slice), not a gather; a negative step gathers. A loop over it
  (`foreach (0 to n - 1 as i) { yield x[2 * i + 1]; }`) is batched, and an affine index of its element is a strided slice (round 74).
- The standard library builds on it: `range(n) => 0 to n - 1;` and `linspace(a, b, count, dtype)` (evenly spaced, both ends included,
  computed in `f64` and converted to the dtype, which is required).

## Indexing

Brackets **select** along the first axis; they never compute new elements (Frode, 2026-11-19, superseding ranges, `...`, comma
indexing, predicates in brackets and `LAST`). A bracket takes a single integer (a number or a 0-d integer tensor) or a 1-axis integer
tensor (round 76): a 2-axis index tensor is a build error with the hint `foreach (idx as row) => x[row]`. An index never broadcasts: it
gathers. A literal string in brackets reads a record's field (see Values); a string indexed is its bytes.

| Form | Meaning |
|---|---|
| `x[3]` | position 3 of the first axis (`x[3][4]`: then position 4 of what that gives) |
| `x[length(x) - 1]` | the last position; `length(x)` is the size of the first axis |
| `x[2 to 8 step 3]` | the positions of a range: a view (`x[8 to 2 step -2]`, a negative step, gathers) |
| `x[rows]` | a 1-axis integer tensor: those positions, in order, repeats allowed (`x[[4, 0, 0]]`): a gather |
| `take(x, i, axis: 1)` | the same along another axis; `x[i]` is `take(x, i)` |
| `x.slice(start, count, axis: 0)` | `count` elements from `start`: `x.from(start).first(count)` |
| `foreach (zip(rows, cols) as [r, c]) { yield x[r][c]; }` | paired positions, one element each |
| `x.compress(mask)`, `foreach (x as v) { if (v > 2) { yield v; } }` | the elements where a condition holds |

- **Positions are checked**: a negative position, or one past the end, is an error, "position 7 is out of bounds for length 5". A
  position known when the program is built (a number, a literal, a range of known ends, what is computed from them only: not a
  foreach's position) is checked when building, a build error whether its value is used or not; a position from the data is checked
  when the program runs (lowered: the bad positions are read as 0 and the check reports them).
- **Views clamp** (Frode, 2026-11-16): `x.first(n)` and `x.last(n)` give `min(n, length)` elements and `x.from(i)` past the end is
  empty, so a slice past the end is shorter (`x.slice(8, 12)` of ten elements is two). A negative count is a run error, and a negative
  start is out of bounds. `x.firstElement()` and `x.lastElement()` of an empty axis are run errors (there is no element to return).
  Views compose (a view of a view is one view): `x.from(50).first(10)` is `x.slice(50, 10)`.
- `take`, `first`, `last`, `from`, `step`, `slice`, `reverse`, `firstElement` and `lastElement` take `axis:` (default 0, the first;
  `firstElement` and `lastElement` remove that axis). Other named forms: `x.unsqueeze(axis)`, `y.compress(mask)`, `x.rows()`,
  `x.columns()`, `x.tiles(t)`.
- A Bool inside brackets is an error suggesting `y.compress(mask)` or a filtering `foreach`; a predicate in brackets is a load error.
- **Assigning through brackets** produces the updated value (in place when the old one is dead, like `&`): `cache[pos] = row;`,
  `x[2 + range(2)] = 0;`. Two rules (Frode, 2026-11-19):
  - **Outside a parallel `foreach`**, a bracket assignment follows its canonical form: `x[i] op= v` is `x = std.put(x, i, std.op(x[i], v))`,
    so a position twice in `i` is a run error, as with `put` and plain `x[i] = v`; nothing is combined (`r16`).
  - **Inside a parallel `foreach`**, `x[k] op= v` on a variable declared outside the loop, with `op` one of `+ * & | ^`, and the
    reduction shapes `x[k] = x[k] op v`, `x[k] = maximum(x[k], v)`, `x[k] = minimum(v, x[k])` (either order), is **a reduction into
    position `k`**: contributions to one position combine (a histogram: `foreach (tokens as t) { counts[t] += 1; }`
    counts a token seen twice twice, NumPy's `np.add.at`). Conditions and nested parallel loops take part; nothing else in the loop
    may read `x`. Lowered, the contributions of all iterations are one scatter after the loop (`s50`, `i08`, `i15`). In a
    `foreach sequential`, `x[k] op= v` is ordinary state, in order. Its canonical form is `std.scatter` (round 77, replacing keyed
    yields: Frode, "there are more direct ways to do things"): `x = std.scatter(x, ks, vs, "op")` after the loop. Lowered, `+` is a
    `scatter_add`, `max`/`min` (and `|`/`&` on Bools) `scatter_max`/`scatter_min`, `=` a `set_rows` with a run check that no position
    is written twice.
  - **`x[k] = v` inside a parallel `foreach`** (round 77) writes position `k`: every iteration's write lands, and a position written
    twice (by two iterations, or twice in one) is a run error (`r03`). The inverse of a permutation: `foreach (perm as i => p) { inv[p] = i; }`.
  Assignment never adds record fields.
- Lowering: an index that is an affine function `a * i + b` of a batched loop's position (`foreach (0 to n - 1 as i) { yield x[2 * i + 1]; }`)
  becomes a strided slice of `x`, not a gather (round 74); other indices are gathers.

## foreach

```
foreach (source as x) { … }
foreach (source as k => x) { … }          // k: the element's position in the collection
foreach (source as [a, b]) { … }          // destructuring the element
foreach (source as &x) { … }              // x is written back into source (a variable, or a view of one)
foreach (zip(a, b, c) as i => [x, y, z]) { … }
foreach sequential (source as x) { … }   // in order, element after element
```

There is no `for` (it is reserved): every `foreach` is iteration over an index range plus indexing (Frode, 2026-11-19). The checker
rewrites each one, hygienically, into the one loop form the interpreter and the lowering see:

```
foreach (src as k => v) body     is     { let #s = src; foreach (0 to length(#s) - 1 as k) { let v = #s[k]; body } }
```

- `#s` and, without a key, `k` are names a program cannot write: they never collide with the program's names. `src` is evaluated once.
- A `zip(a, b, …)` source is one collection whose element is the array of its parts' elements (`let [x, y] = #s[k]`); its lengths
  were checked by `zip`. An array source indexes the array (the loop is then unrolled when lowered). A 0-d tensor source is an error.
- With `&`, `v` is written back to `#s`'s place in the source variable at position `k` after the body.
- An empty source gives an empty result that keeps the yield's shape (below).
- The conformance case `s51` puts each form (map, key, zip, rows, `&`, a reduction, nesting) beside its desugared form, written with
  ordinary names.

A `foreach` always has a body: a block, or `=> e`, which is sugar for `{ yield e; }` (round 76: `foreach (xs as x) => x * 2`; nested,
`foreach (foreach (range(5) as n) => n as n) => n * 2` is `[0, 2, 4, 6, 8]`). A `foreach` produces exactly what it yields:

| Body | Result |
|---|---|
| `yield v;` | an ordered sequence: 0, 1 or more values per element (map, filter, expand) |
| no `yield` | a statement: it changes `&` variables and outer variables; using it as a value is a load error naming what it changes |

- `zip(a, b, …)` walks its sources in lockstep and never broadcasts: lengths must be equal, and the error names both lengths and
  suggests `.broadcastTo()` when stretching is meant. Every pair (an outer product) is two nested loops.
- `yield` copies the value at that moment (never a view of the source), so `yield w; w = limit;` yields the old value.
- There are no keyed yields (removed in round 77: `yield k => v;` is a parse error pointing to brackets, `x[k] += v`). The compiler
  counts a static bound on yields per element; an unbounded count is an error.
- **Two forms** (Frode, 2026-11-19). An **expression foreach** is one whose value is used: `let s = foreach …`, `yield foreach …`, an
  argument or an operand (`foreach (…) { … }.sum(n)`), a function's or block's value. A **statement foreach** is one whose value is not
  used.
  - Every yield must reach an expression foreach. A statement foreach nested inside an expression foreach passes its yields outward to
    it, flattened: two statement levels of 2 and 3 elements with `yield x[i][j].last(2);` inside give shape `(6, 2)` at the expression
    foreach. An expression foreach with its statement loops inside is one **nest**; an expression foreach inside another starts a nest of
    its own.
  - **One yield shape per expression foreach.** Every yield that reaches it, from its own body or passed up by statement loops at any
    depth, gives a value of one shape and dtype (records: the same fields, each of one shape and dtype). Plain numbers count as shape `[]`
    and take their dtype from the other yields, as weak numbers do elsewhere. A mismatch is an error naming two of the yields, with
    their positions and shapes.
  - The result is in **program order**: yields from different levels interleave as they run, as a generator's do. For a `(2, 2, 5)`
    tensor, `let s = foreach (t as l1) { yield l1.lastElement(); foreach (l1 as l2) { yield l2; } };` is `(6, 5)`: per `l1`, its last row,
    then its rows. Lowered, each outer element's yields are concatenated in program order, then reshaped.
  - An expression foreach whose nest yields nothing is a load error ("this foreach is used as a value but yields nothing").
  - A statement foreach with no expression foreach around it must not yield, directly or through statement loops inside it: a load
    error ("these yields go nowhere: … use it as a value (let s = foreach …) or remove the yields").
- `&x` writes back: elements not assigned keep their value; the source variable holds the updated collection afterwards. Other variables
  holding the old collection still see the old values. Assigning to a loop variable without `&` is an error that explains `&`.
- With `&`, the source must be a variable or a **view** of one: `x`, `x.rows()`, `x.columns()`, `x.tiles(…)`, `x.slice(a, n)`,
  `x.first(n)`, brackets, a field `s.m`, or a chain of these; writes go to the underlying variable. Any other expression (`f(x)`,
  `x * 2`) is a load error: there is nothing to write back to. Inside the loop the source variable is read-only. `&` binds one name
  (`as &x`, not a destructuring list: a load error), and a view that holds one position twice (`x[i64([1, 1])]`) is a run error: the
  write-backs would collide.
- `x.rows()` and `x.columns()` are the rows and columns of a 2-d tensor (an error for other ranks). `x.tiles(t)` cuts the first axis
  into tiles of `t`, `x.tiles(a, b)` the first two into `a × b` tiles, in row-major order (the key of a tile is its position in that
  order). **A length that is no multiple of the tile gives a shorter last tile** (decision 42, as PHP's `array_chunk`): 10 in tiles of
  4 are tiles of 4, 4 and 2; `x.tiles(a, b)` is partial along each axis at its edge. There is never an empty tile, no fill value and
  no mask: a sum or a maximum over a tile is right as written, and a `&` loop writes the short tile like the others. Tiles of two
  shapes are no one tensor, so they can only be looped over (`foreach (x.tiles(t) as …)`, also inside `zip(…)` when the tilings line
  up; `sum(x.tiles(4))` is a build error). **The loop's body is built once per tile shape** (two for one tiled axis, at most four for
  two), a `merge` or `sequential` loop running the tiles in order with its state carried into the short one. Shapes are known when
  building, so a body may size its values by its tile: `length(tile)`, `tile.shape[1]`.
- **`foreach (…) concat { … }` joins the yields along their first axis** where a plain foreach stacks them: over `x.tiles(4)` of a
  `[10]`, `concat { yield t * 2; }` is `[10]`, not `[tiles, 4]`. Yields of the tiles' own shapes cannot be stacked when the last tile
  is shorter (a build error that names `concat`); joined, they need only agree on the other axes. `concat` works over any source (a
  list of tensors of different lengths too); a 0-d yield has no first axis (a build error), and a statement foreach takes no `concat`
  (its yields go to the enclosing loop). The word is contextual: `concat` between the head and the body (or `merge`, or `=>`), the
  function `concat([...])` everywhere else. A concat's result is never read in part (row k is not element k's yield).
- **The yield's shape comes from building the body once** (round 76, replacing round 70's "an empty result is `[0]`"): a loop over no
  elements keeps its trailing sizes, `foreach (0 to -1 as i) => zeros([3], f32)` is `(0, 3)`. Round 77: so does a filter that keeps
  nothing, of the yield's dtype: the body is built symbolically (both branches of an `if` on the data yield), the result is
  `[0, ...the yielded element's shape]`: a scalar yield gives `[0]`, a `[d]` yield `[0, d]`, nested empty results keep every trailing
  size (`[2, 0, 3]`, `[0, 3, 3]`) (`s63`, `s64`, `s65`).
- A body may both `yield` and update reductions (count what a filter dropped while yielding what it kept).
- **Reading part of a parallel foreach's result computes only that part.** A cost guarantee (Frode, 2026-11-19): `xs.first(2)` of
  `let ys = foreach (xs as x) { yield f(x); };` computes `f` of two elements, whatever the length of `xs`. It holds for every reading
  form: views (`first`, `last`, `from`, `slice`, `x[i]`, `x[a to b]`, `firstElement`, `lastElement`) and gathers (`x[ids]`), through
  chains of stateless loops (`foreach` over such a result) and element-wise operations with scalars (`ys * 3`); a scan (`foreach
  sequential` whose state is a block's own: `{ let s = 0; foreach sequential (…) { s = …; yield s; } }`, or whose state is `let`s of
  the block nothing reads after the loop: round 76, `s60`) computes its first k steps;
  a filter's `first(k)` computes the condition only up to the k-th match (interpreted; lowered, a filter's length depends on the data
  and its `first` is not lowered yet). The rows not read are not computed, so their run errors do not occur (`s53`, `s54`). A loop
  that reads its element's position (`as i =>`) is pushed down for a prefix only; anything else (a loop with state, a reduction of the
  whole, a second use) computes the whole result once. `explain()` lists each part read ("first at 5:5 built 2 of 67108864 rows of
  the foreach at 4:14").
- **`foreach` is parallel.** Its elements may run in any order, at the same time. **State** is a variable declared before the loop and
  assigned in the body; three kinds:
  - **a reduction**, allowed in a parallel loop, recognised from its shape alone (Frode, 2026-11-19; there is no `max=` or `min=`):
    `s op= e` for `+ * & | ^`; `s = s op e` and `s = e op s`; `s = maximum(s, e)` and `s = minimum(s, e)` in either order; and
    `if (e > s) { s = e; }` with `> >= < <=` (either side), which keeps its own NaN meaning: a NaN compares false and is never taken,
    where `maximum` propagates it. In each, `s` appears once as a direct operand, `e` does not read `s`, and nothing else in the loop
    reads `s`. The operator is its own merge rule: chunks are reduced separately and combined. Floating-point results may differ in the
    last bits between runs; `deterministic` forces the order.
  - **mergeable state**, allowed in a parallel loop with an annotation: `merge (s: (a, b) => …)` says how two partial states combine
    (FlashAttention's online-softmax state, FlashDecoding). Checked mode verifies on sample data that merging gives the in-order result
    within rounding (relative to the larger value plus the largest magnitude in the tensor: 1e-4 for `f32`, 1e-9 for `f64`, 1e-2 for
    16-bit floats; integers exactly), splitting the loop into every element alone, halves, 1 + the rest, the rest + 1 and chunks of 2
    and 3; a wrong merge rule that passes is the author's responsibility.
  - **anything else that reads its own previous value** (`h = h + block(h, layer);`, `s += x; yield s;`): each element depends on the
    one before, so it is an error in a parallel loop, naming the variable: mark the loop `foreach sequential (…)`, make the variable a
    reduction, or add a `merge`. A variable written but never read is a "last value wins": also sequential only.
- A foreach's yields are ordered by source order (the elements' positions, then program order within an iteration); how iterations
  execute is the compiler's choice and never changes the result; `sequential` is only about state. Yields, including those passed up
  by nested statement loops, are never state.
- `foreach sequential (…)` guarantees **the result of running element after element, in the collection's order, bit for bit**; any
  state is allowed. A `sequential` that certainly has no effect is an error: a loop without state, such as one that only yields (load), one with a `merge` rule
  (load), or one whose only state is reductions of integers or Bools, which are exact in any order (build, once the dtypes are known).
  Floating-point reductions may keep it. It fixes the meaning, not the schedule: the compiler may still run it in parallel when that is provably bit-identical
  (integer `+`, `max`/`min`, bit operations, elements that turn out independent), but never regroups floating-point operations. That is
  what algorithms relying on exact rounding need, such as compensated (Kahan) summation:
  ```
  let s = 0; let c = 0;
  foreach sequential (xs as x) { let y = x - c; let t = s + y; c = (t - s) - y; s = t; }
  ```
- Three levels of exactness for reductions: plain `foreach` may regroup them (last-bit differences between runs); `deterministic` fixes
  the grouping (the same result every run, still parallel); `sequential` gives exactly the in-order result.
- Outside reductions in parallel loops, floating-point expressions are evaluated as written: no fast-math regrouping and no fused
  multiply-add contraction unless the code says `fma(a, b, c)` (the ext-buffers rule).
- The compiler finds and classifies state from the source text (no aliasing, so this is exact). `explain()` lists each loop's state and
  how it runs. Where a variable is declared matters: state declared inside an outer loop's body belongs to one outer element; declared
  outside, it would chain all outer elements together (and the outer loop would then need `sequential`).

```
let doubled = foreach (xs as x) { yield x * 2; };
let large   = foreach (xs as x) { if (x > 5) { yield x; } };
let nibbles = foreach (packed as b) { yield i8(b & 15) - 8; yield i8(b >> 4) - 8; };   // i8 first: u8 - 8 would wrap
let pos     = sum(foreach (xs as x) { if (x > 0) { yield x; } });            // fused: nothing compacted
let hist    = zeros([vocab], i64);
foreach (tokens as t) { hist[t] += 1; }                                 // a reduction into positions: a scatter-add
let out     = zeros([n, d], f32);
foreach (zip(tokens, experts, weights) as [tok, e, w]) { out[tok] += w * expert(e, x[tok]); }
let moe     = foreach (zip(choice.indices, choice.values) as tok => [es, ws]) {   // token-major: no scatter
    yield sum(foreach (zip(es, ws) as [e, w]) { yield w * expert(e, x[tok]); });
};

foreach (weights as &w) { if (w > limit) { w = limit; } }            // masked update, in place
foreach (params as i => &p) { p -= lr * grads[i]; }                  // the optimizer step, in place

let total = 0;
foreach (xs as x) { total += x; }                                    // a reduction: parallel, no marker

let h = embed(tokens);
foreach sequential (w.layers as layer) { h = h + block(h, layer); }  // a layer stack: in order

let s = 0;
let running = foreach sequential (xs as x) { s += x; yield s; };     // a scan: s is read, so in order

foreach (x.rows() as &row) { let e = exp(row - max(row)); row = e / sum(e); }   // row-wise softmax in place
```

FlashAttention: query tiles in parallel, key tiles sequentially with a running state, `merge` for splitting a long context:

```
// exp(old - cur), but 0 when both are -inf: (-inf) - (-inf) is NaN in IEEE arithmetic, and an empty (all-masked) state must merge
// as the identity, not poison the result
rescale(old, cur) => cur == -inf ? 0 : exp(old - cur);

flash(q: [n, d], k: [m, d], v: [m, d]) => foreach (q.tiles(64) as i => qt) {
    let s = { m: -inf, l: 0, acc: zeros([64, d], dtype: f32) };
    foreach (zip(k.tiles(64), v.tiles(64)) as j => [kt, vt]) merge (s: (a, b) => {
        let m = maximum(a.m, b.m);
        let ca = rescale(a.m, m);
        let cb = rescale(b.m, m);
        { m: m, l: a.l * ca + b.l * cb, acc: a.acc * ca + b.acc * cb }
    }) {
        if (j <= i) {
            let scores = causal(qt @ kt.transpose() / sqrt(d), i, j);     // -inf above the diagonal inside the diagonal tile
            let m = maximum(s.m, max(scores, axis: 1, keepdims: true));
            let p = exp(scores - m);                            // where m is -inf, every score is -inf: p is 0 (below)
            let c = rescale(s.m, m);
            s = { m: m, l: s.l * c + sum(p, axis: 1, keepdims: true), acc: s.acc * c + p @ vt };
        }
    }
    yield s.acc / s.l;
};
```

The standard library has this as `flashAttention(q, k, v, causal:, qtile:, ktile:)` over heads, and `flashDecoding(q, k, v, chunks:, ktile:)`
for one query a head over a long context (skeinlang/std.skein); lowered with kernels each is one generated kernel (README.md, "Generated
kernels").

A `merge` rule must treat the initial state as an identity: merging it with any state, including another initial state, must give that
state back. Checked mode tests this alongside the split-versus-in-order comparison. (`exp(scores - m)` needs the same care: the standard
library's `softmax` and `attention` define it so that a row with only `-inf` scores gives zeros, not NaN.)

## Termination, purity, privacy and errors

These rules come from Markini (`~/dev/markini/docs/SEMANTICS.md`), adapted to a language that has call syntax.

- **Every recipe terminates.** `foreach` is the only loop and walks a finite collection; there is no `while`, and recursion is
  structural and happens when the program is built.
  - **Build-time structural recursion** (round 76). A named function sees its own name (not the names declared after it: no mutual
    recursion). Every recursive call must shrink a measure known when building, one that shrinks at every call of the chain: an
    argument's rank, a list's (or a 1-axis literal's) length, or a non-negative integer known when building. It is checked as each
    call is built ("f calls itself (…) without shrinking a measure known when building"), and the recursion unrolls in the compiler:
    kernels never recurse.
    ```
    flatten(x) {
        if (length(x.shape) == 0) { [x] } else if (length(x.shape) == 1) { x }
        else { foreach (x as sub) { foreach (flatten(sub) as v) { yield v; } } }
    }
    ```
  - Function values (lambdas, functions passed as arguments, `(r.step)(x)`) could build recursion without naming it
    (`g(self, x) => self(self, x)`). Function values are always build-time values, never tensor data, so the builder checks exactly:
    a lambda that is entered while it is already active is a build error naming the path, and a named function entered again
    follows the measure rule above (`b04`). The source has finitely many definitions, so call depth is bounded by their number. The rule rejects a few programs
    that would terminate (`twice(twice(inc))` enters `twice`'s lambda inside itself); the error says so.
  - `use` cycles are load errors, detected over the import graph before anything is evaluated.
  - Work that genuinely needs an open-ended loop (generation until an end token, iteration until convergence) belongs to the host:
    the binding loops and calls the recipe, or uses a `Callback`. A recipe can iterate a bounded number of times
    (`foreach sequential (0 to maxSteps - 1 as step)`).
- **Everything is pure.** An expression's value depends only on its inputs: no I/O, no clock, no hidden state. Random numbers take an
  explicit key (Philox), so they are pure too. The compiler may therefore merge equal subexpressions, cache built graphs and reorder
  independent work freely. The only impure nodes are the binding's `Callback`s: each node records whether it calls one, and those are
  never merged, cached or reordered relative to each other.
- **Names starting with `_` are private** to their file: `use` doesn't import them (naming one in `use "f.skein" _x;` is an error)
  and bindings don't expose them. Helpers stay out of a recipe's interface.
- **One error format** (round 76), produced by one function: the location, the source line, the failing operation's operand
  underlined (spans nest: `a.x[0]` underlines its whole left side), and "operation needs X, got Y" with a short preview of the value:
  ```
  build error: model.skein:6:13: [] needs an integer position, got "eps": a field is written, r.name or r["name"] with a literal string; a computed string reads no field
    k(s) => cfg[s];
                ^
  ```
  No per-case message composition and no provenance tracing. Errors move to it as they are touched (round 76: indexing, field reads
  of a value that is not a record with that field, `has`, operands that don't mix; round 77: load-time field reads, a name a variable
  hides, a field declared twice, warnings).
- **A built program is valid only for the exact bytes of its sources and imports**, JSON included: a build cache's key is their
  hash; other bytes mean a new build (or an error when only the built program is available). (No SkeinLang build cache exists yet:
  every load reads the files.)
- **Warnings** (round 77) are diagnostics in the same format (location, source line, the construct underlined) that never fail a
  build: `load warning: f.skein:8:5: this foreach has no effect: …`. The first: a statement `foreach` with no effect at all (it yields
  nothing, changes no variable declared outside it, writes nothing back and asserts nothing) (`w01`, `w02`).
- **Errors come in four phases**, each with file, line and column (of the construct that fails: a call's or method's name, an
  operator, a bracket, a loop's `foreach`; a `yield`'s value or key), and a later phase never starts while an earlier one has errors:
  1. **Parse:** syntax the grammar doesn't accept.
  2. **Load:** everything decidable from the source text: unreadable or circular `use`, a name used above its declaration or declared
     twice in a scope, unknown names, reserved words as names, fields an imported JSON document or a visible record literal lacks, a JSON
     null's value used, `zeros()` without a dtype, a `sequential` without effect, private names imported, `&` on something that isn't a view, state in a
     parallel loop that is neither a reduction nor merged, a loop without `yield` used as a value. A bad file never half-builds.
  3. **Build:** what needs the actual dtypes, shapes and config (when a Project builds the recipe): shape and dimension-name
     mismatches, annotation types, kinds and dtypes that don't mix, weak numbers that don't fit, 
     positions known when building, `assert`s known when building, recursion that does not shrink a measure, the cap on generic
     versions. An error inside the standard library is reported at the program's call into it.
  4. **Run:** what depends on the data: symbolic sizes that disagree, positions out of bounds, `assert`s of data, `.put` duplicates
     and the `merge` identity and split-versus-in-order checks.

  Markini reports evaluation errors only when the faulty part is read; SkeinLang checks every function at load, used or not, so a
  recipe that loads has no syntax or structure errors waiting in an unused corner.
- **Unused values are not computed, and their run errors do not occur** (Frode, 2026-11-19); load and build errors are always reported.
  A `let` none of whose names is read by something used (the block's value, or a statement that is used, through any chain of such
  lets) and an expression statement without an effect are unused. Statements with an effect (an assignment, a `yield`, a `&` loop, a
  bracket reduction) are used. `let bad = x[10];` beside `x.sum()` is no error (`s52`); `let bad = nowhere;` still is (`l64`), and so
  is a shape mismatch (`b26`). Lowered, an unused value is not an output, so the graph does not compute it, and an input that only
  unused values read is not one of the graph's inputs.

## Behaviour to know

- **In-place versus training.** `&`, reassignment and in-place reuse write over old values; when gradients need an old value, the compiler
  keeps a copy instead (correct, but more memory). The memory planner counts it and `explain()` names the variable.
- **Sizes that depend on data.** A conditional `yield` gives a result of at most n elements: its type is `[≤n]`, sized for the bound and
  carrying a length. Backends that need static shapes get padding plus a mask.
- **`x[k] = v` duplicates in a parallel loop** are detected in checked mode; in fast mode two writes to one position are undefined.
- **Generics** compile one version per type/shape combination met; the number of versions is capped with a clear error rather than
  slowing down silently.

## How it compiles

- One `foreach` body is one fused kernel by construction. Nesting maps onto the GPU's hierarchy (outer: thread blocks, inner: threads).
- Conditional yields are a per-element mask: one prefix-sum compaction when materialised (order kept), none when a reduction consumes them.
- A reduction into positions (`x[k] += v` in a parallel loop) is one fused scatter (atomics or per-block partials).
- `&` and reassignment reuse memory in place whenever the old value is dead.
- State is rewritten into loop-carried versions (SSA); reductions become tree reductions; `merge` allows split-and-merge of sequential
  loops.
- Code generation for the kernel level: **one generator, Slang, for every backend** (Frode, 2026-12-08): graph → fusion groups →
  kernel-level SkeinLang (loops over rows and tiles) → Slang → CUDA (PTX), Vulkan (SPIR-V), Metal, CPU. A kernel the compiler forms
  from a fusion group and a kernel written by hand in SkeinLang take the same path. Matrix units where present (tensor cores,
  cooperative matrices, simdgroup matrices), plain arithmetic elsewhere; tile sizes and launch shapes measured per device (autotune) and
  kept on disk with the compiled kernels, never hard-coded. Slang is an optional dependency: without it the lowering is today's graph.
  Generated kernels are launched by the backend that owns the device (on ggml-cuda as a part of a split ggml graph), and each is checked
  against the graph it replaces on the reference backend (the decomposition: the backends that do not run it run that). Products keep
  their existing kernels (cuBLAS, ggml's quantised products, the plugin's) until a generated one measures faster. Round 1 (compiler
  track): a parallel `foreach` over rows or tiles, its reductions and an inner `foreach sequential` whose state is a number per row, on
  CUDA (README.md, "Generated kernels").
- Gradients: derived from definitions; gather and scatter are each other's transposes.
  - A sequential loop's backward pass needs the state entering each step (for a layer stack: the `h` entering each layer). By default it
    keeps those (one state per step: what ordinary training keeps per layer) and recomputes what happens inside a step. With activation
    checkpointing it keeps every k-th state and recomputes the steps in between: less memory, more compute; `explain()` shows the choice.
  - A loop with `merge` differentiates chunk by chunk and combines the chunks' gradients through the derivative of the `merge` rule,
    derived like any other definition.

## Room for graphics (not part of version 1)

SkeinLang may later describe graphics shaders, compiled through Slang's vertex and fragment entry points. Nothing is added for it now;
these rules keep the way open:

- **Functions don't know where they run.** An ordinary function can be called from a tensor computation, a kernel loop, or later a shader
  stage. Running somewhere is metadata on an entry point (a later `vertex`/`fragment` marker), never a different kind of function.
- **`foreach` is not the only entry point.** A fragment shader is one invocation handed over by the rasterizer: in SkeinLang terms, the
  body of a `foreach` whose source is the pipeline, not a tensor. Discarding a fragment is not yielding.
- **The type system leaves room for opaque resources** (textures, samplers, buffers bound by the pipeline): values you can pass and call
  functions on, never index as tensors.
- **The kernel compiler keeps control flow.** Its representation keeps branches and loops as regions, not only element-wise selects, and
  records per operation what it needs from its surroundings (a stage; uniform control flow, as WGSL requires for screen-space derivatives,
  implicit-level texture sampling and barriers). Such operations are never moved into a select.
- First graphics targets would be Vulkan (SPIR-V), Metal and WebGPU; WebGL's GLSL ES is not a Slang target and would need its own work.

## Primitives and the standard library

Reductions keep their names: `sum(x)`, `max(x, axis: 1)`, `min(x)`, `mean(x)` reduce. The element-wise maximum and minimum of two values are `maximum(a, b)` and `minimum(a, b)` (NumPy's names; NaN
propagates); `max(a, b)` of two values is a build error pointing at `maximum`. `sum` has no element-wise form (`+` is one).
`argmax(x)` is the first position of the largest of a 1-axis tensor, `i64`; a NaN counts as the largest (NumPy's). `argmin(x)` is the
first position of the smallest (a NaN first too). They take no `axis:` (round 76): per row is `foreach (m as row) => row.argmax()`.
`prod(x, axis:)` multiplies. `all(x, axis:)` and `any(x, axis:)` of a Bool tensor are standard-library definitions, over all axes by
default (`axis: 0 to length(x.shape) - 1`; a reduction's `axis:` takes a list of axes or such an integer range): all of nothing is true,
any of nothing false (`s48`). Value reductions (`sum`, `max`, `min`, `mean`, `prod`, `all`, `any`) keep `axis:`.

- `equals(a, b)` is one Bool: the same shape and the same values (a NaN is never equal).
- `assert(cond, msg)`: a build error with `msg` when `cond` is known when building, a run error otherwise; never unused.
- `topk(x, k, largest: true)` of a 1-axis tensor is `{ values, indices }`, best first; `sort(x)` (ascending, NaN last) is defined over it.
- `?` is the constant -1, meaningful only as the one free size of `reshape(x, [?, 3])`.
- **The standard library is written in SkeinLang wherever the language can express it** (Frode, 2026-11-19); C keeps primitives and
  verified fast paths. `ones`, `full`, `sort`, `linspace`, `all`, `any`, `flatten`, `unflatten` and the rank-generic `reshape` are
  `std.skein` definitions; lowered, `flatten`, `unflatten` and `reshape` are the C reshape, and the conformance suite runs that fast
  path against the definition, which is its oracle (`std_flatten_unflatten`).

- **Round 94: the standard library for model recipes.** Each is a `std.skein` definition that lowers to libskein's named operation when
  its arguments fit (the conformance suite checks the two agree, `std_*`):
  - `rmsNorm(x, weight, eps, offset: false)` computes in at least Float32 and rounds once to x's dtype. `offset: true` multiplies by
    1 + weight (Gemma and Qwen3.5 checkpoints). The weight may be of another float dtype (a Float32 norm in a half-precision model).
  - `softplus(x)`.
  - `rope(x, positions, theta, rotaryDim: d)`: partial rotary embeddings; positions may have leading axes that broadcast against x's.
  - `causalConv1d(x, state, weight, silu: false)` gives `{ y, state }`: the short convolution of Mamba and gated delta rule layers.
  - `gatedDeltaRule(q, k, v, g, beta, state, scale, l2: true)` gives `{ y, state }`. The definition goes token by token; the operation is
    chunked over several tokens. A Float16 state is computed in Float32.
  - `l2Normalize(x)`.
  - `attentionSlots(q, k, v, kPool, vPool, positions, slots)` gives `{ out, k, v }`: attention over key/value caches in pools of slots,
    one row per sequence (continuous batching). Lowered, it is `attention_kv` with its slots operand.
  - Compiler 4: the flat token batch (vLLM's, FlashAttention's varlen). Every sequence's tokens sit in one row `[1, n, ...]`, and
    `starts` `[s + 1]` says where each sequence's tokens begin (sequence r is `starts[r] .. starts[r + 1] - 1`; one of no tokens keeps
    its state). `attentionFlat(q, k, v, kPool, vPool, positions, slots, starts)` gives `{ out, k, v }`; `causalConv1dFlat(x, state, weight,
    starts, silu: false)` and `gatedDeltaRuleFlat(q, k, v, g, beta, state, starts, scale, l2: true)` give `{ y, state }`, one state per
    sequence. The definitions go token by token; lowered, they are `attention_kv` (varlen), `causal_conv1d` and `gated_delta_rule` with
    their starts operand (`std_flat_batch`).
- Round 94: views in arithmetic progression (`first`, `last`, `from`, `slice`, `step`) are lowered as strided slices, not gathers.
  Values known when building stay known through a loop over an array (`sum(foreach (cfg.layer_types as ty) => ty == "linear_attention" ?
  1 : 0)` can size a tensor), and through `i64(...)` of a number, which a size or a named operation's attribute accepts.
- Round 95: `linear4(x, q, scales, zeros)` is the product of a weight of 4-bit integers in groups (compressed-tensors' AWQ and GPTQ
  layouts): `q` [n, k], `scales` and `zeros` [n, g], the weight `(q - zeros) * scales` per group of k / g features. The definition
  dequantises; with UInt4 `q` and `zeros` (a host's views of the packed checkpoint) it lowers to `matmul_nbits`, and under numerics
  'auto' / 'mixed' the activation goes through Q8_1 (libskein's, from the graph's setting `numerics`). `{}` as a value is the empty record, and `r[key] = v` adds a
  field a record lacks, so a recipe builds a record of computed keys from nothing (a state per layer: `` s[`conv.${l}`] = ... ``).
  `slice(x, start, n)` is one slice (it was `from` then `first`). Values known when building stay known through `from`, `last`, `slice`
  and the other selections (`zeros(x.shape.from(1), f32)`).

The core hand-writes only what has nothing simpler underneath: element-wise arithmetic, comparisons and select, bit operations, casts and
bitcast, `sqrt` and `exp2`/`log2`, gather (computed indexing), scatter with a combine rule, ranges (`a to b`), constants, and sorting (`sort`,
`topk`). Everything else is a SkeinLang definition in the standard library (always available, no import): reductions, scans, matmul,
convolution, pooling, norms, softmax, attention (flash included), rope, losses, quantisation formats, random numbers (Philox),
`exp`/`tanh`/`erf`.

- A definition is the meaning, the test oracle and the fallback; backends keep fast kernels by name (matmul, convolution, attention,
  Marlin) and use them when present. `requireKernels: true` makes a missing fast kernel an error.
- Mathematical functions carry an accuracy bound in ULPs (a backend's own instruction may be used when it meets it) and a declared
  derivative (`exp' = exp`), not one derived from their polynomial.

## Files, imports and model recipes

- `use "layers.skein";` or `use "layers.skein" swiGlu, myNorm;`, relative to the using file, at any scope level (a `use` inside a
  function is seen only there). An explicitly imported name is a declaration in the scope of the use: declaring it again there is a
  duplicate (`l65`). Names from a wildcard import sit in a scope just outside: a local declaration shadows them, so a library that
  grows a new name never breaks a file that already uses that name (`s55`; round 76). A `use` imports the file's named functions (not its
  private ones, not its `let`s, and not what that file uses itself). There is no `use name;`. libskein caches each file's parsed, checked
  form by path and modification time.
- A model is `model.skein` + `config.json` + weights + `tokenizer.json`. **Weights** are a run-time input bound by the host (`--bind
  w=<checkpoint>`): a record keyed by each tensor's literal name in the file, the dots meaning nothing (`w["model.layers.3.mlp.up_proj.weight"]`;
  round 80, Frode's decision: round 72's records nested at the dots are gone, and `w.model` is an error that says so, `wt07`). Names and
  shapes are known when building, so **a key computed from build-time values** is allowed on any record, bound weights and imported JSON
  alike, and checked like a literal one: a missing name is a build error with "did you mean" (`wt02`, `wt03`, `j06`); a key from run-time
  data is an error (`wt04`). Keys are built with template literals (round 82; round 80's provisional `digits(i)` is gone):
  `` layerKey(i, rest) => `model.layers.${i}.${rest}`; `` (`wt02`, `tl11`). A loop whose body uses its position (or anything computed
  from it) where a value known when building is required (a template's `${}`, `has`'s key, a size), directly or through the functions and lambdas it
  calls (a lambda given beside the position counts as receiving it, `l73`), runs element by element with its positions known when building (the layer loop); every other loop is a scan or batched. The
  compiler decides it from the program's text, before building (round 81). `has(w, key)` is a Bool known when building, so one recipe covers an optional tensor
  such as Llama's missing `q_norm` (`wt05`). One recipe file per naming: Hugging Face (safetensors) names here; a GGUF recipe uses GGUF's
  own names (`blk.3.attn_q.weight`).
  Tokenizers (`tokenizer.json`) and chat templates are not part of SkeinLang either: the first is a standard file, the second
  belongs to userspace.
- Recipes are safe to download: no files, network or code execution; loops are bounded; memory is limited by the Project's budgets.
  A recipe may ship a test (input and expected logits) for `skein verify`.
- Escape hatch for what a recipe can't say (host decisions on data, external libraries): the binding's `Callback`, outside the recipe.
- Every binding's interpreter passes one conformance suite: recipes with the graph they must build (operations, weight names, shapes),
  the errors they must report (with line and column), and `skein verify` results. A binding is correct when it passes the suite.

## Recipes inside a host's graph: training (round 94)

A recipe can be run on its own (`sk_lang_run`, `sk_lang_compile`: libskein places and runs the lowered graph), or **built into the host's
graph** (`sk_lang_build`; PHP `Skein\lang\build($path, $args, $source)`): the script's value is called with the host's expressions as its
arguments and its result comes back as expressions of the host's context. Nothing runs and nothing is placed; the host computes,
differentiates and trains them as its own. This is the one mechanism for training, so the language needs nothing for it:

- **The weights are the host's.** `w` is a record argument whose fields the host gives one by one (PHP: `'w' => ['fc1.weight' => $p, ...]`).
  A field may be a fixed tensor, a trainable `Parameter`, or any expression. The recipe reads `w["fc1.weight"]` as always; it cannot tell
  which it got.
- **Training from scratch**: the fields are Parameters with starting values. The host's trainer finds them by walking the result (they
  are the host's own objects: the built expressions keep them as operands) and updates them; `grad()` differentiates by them. The
  standard library's calls that become named operations (`rmsNorm`, `attention`, `rope`, `softmax` ...) carry their gradients.
- **Fine-tuning**: the same, the Parameters made from a checkpoint's tensors by name (read-only mapped tensors are copied: training
  writes in place).
- **LoRA and other adapters**: a field given as an expression, `W + B A * alpha / r` with W the frozen tensor and A, B Parameters. The
  recipe is unchanged; only A and B train.
- **Lazy fields.** A record argument's field may be given lazily: in PHP, as a Closure that is called the first time the recipe reads the
  field (C: `sk_lang_arg.resolve`). A checkpoint's tensors are given this way, so only the tensors a model reads are converted or mapped.
- **Run checks** (a position out of bounds, a key written twice) cannot stop the host's graph: `sk_lang_build` returns each as a Bool
  expression that must be false everywhere, the value its message names, and the message with `{value}` in its place, for the host to
  compute with its outputs or to leave out where its own inputs are already checked (a Generator's token ids).
- **Options for a host's decode loop** (`sk_lang_build` only): `checks=false` uses positions read from data (token ids, slots) as they
  are, with no run checks and no clamped copy of the index, so a backend sees the program's own reads and writes of a slot pool (an
  out-of-bounds position is then undefined: the host vouches for them). (Cleanup round 1: the option `numerics` is gone; a product whose
  weight is block-quantised reads its activation quantised to Q8_1 where the graph's setting `numerics` says so, written by libskein when
  the graph is bound, for every graph.) `explain=true` returns,
  among the notes, the standard-library calls that became named operations and the loops run element by element.
- **Records are values, replaced field by field**: `r[key] = v` (a key known when building, a computed one too) gives `r` a new value of
  the field it already has; it never adds one. A loop over layers writes its states this way (``st[`conv.${i}`] = ...``), and a record
  result comes back as one output per field, `out.conv.0`.
- What the lowering keeps recognisable to a backend (round 94): a conversion to the dtype a value already has is the value (no cast), a
  reshape to the shape it has is the value, a product without loop axes takes its operands as they are (a weight read through its
  transpose stays a view), `x[a to b step c]` is a strided slice, `argmax` reads `arange(0, n)` as skein-std's `Argmax` does.
- Measured: a two-layer perceptron and a transformer block (rmsNorm, causal attention, SwiGLU) in SkeinLang train with the same losses
  step by step as their twins built in PHP, from scratch, fine-tuned from a saved checkpoint, and with LoRA adapters
  (`bindings/php/skein-std/tests/LangTest.php`).

## Run-time sizes (round 95)

A host's graph has dimensions bound when it is computed: a Graph's Inputs name them (`new Input('tokens', Int64, ['batch', 'seq'])`) and
`withDimensions()` bounds them. A recipe built for such arguments (`sk_lang_build`) is **one graph for every size**: a Generator runs the
same decoder for prompts of any chunk length and any number of rows, as it runs skein-std's own model classes.

- **In the language nothing changes.** A shape name in a parameter's annotation (`tokens: i64[b, t]`) is bound to the argument's
  dimension as always; when that dimension is symbolic, the name stands for a size known only when the graph runs. Arithmetic on sizes
  (`b * t`, `t - 1`), `zeros([b, t], f32)`, `range(t)`, `x.slice(t - 1, 1, axis: 1)`, `reshape(x, [b, t, h, d])` and a row's lookup
  (`foreach (tokens as row) => take(embed, row, axis: 0)`) all work, and become expressions of the dimensions (`dim(tokens, 1) - 1`).
- **The contract** (the language's, whatever the implementation): a program built for run-time sizes is one graph whose structure does
  not depend on them. A size may flow into shapes, reshapes, ranges, slices' starts and lengths and integer arithmetic on tensors; it
  may not decide the program: a choice made when building (`if (t > 1)` choosing a prefill path, `t == 1 ? a : b`), a loop run
  element by element over a size, an integer attribute (an axis, top-k's k, a scan's length), a floating point value made from a size,
  a tensor computed when building from a size (an index list made on the host). Each is a build error at its line ("this condition
  depends on a run-time size ('batch', 'seq')"). To choose by size, choose with data (`where`), or build one program per case.
- **The implementation** (round 95, `core/src/lang/dims.cpp`; it may change without changing the contract): the interpreter computes
  with known sizes, so the recipe is built three times, its run-time dimensions set to probe sizes (distinct primes from 1009 to 2357,
  per probe and per dimension), and the three graphs are walked together. Nodes that are the same object in every build are kept; where
  they differ the operation, its operand count, rank and dtype must agree, and a value that differs must be of the form `c * m + o`,
  `m` one dimension or a product of two, `c` and `o` integers: two probes give `c` and `o`, the third checks. It becomes that expression
  of the arguments' dimensions where libskein takes one (a dimension of a reshape, full, broadcast or slice, a scalar operand such as
  arange's ends); a slice at a run-time start keeps its known length (a take of `start + 0 .. n - 1`). Zeros of a run-time shape are
  `full`, a range is `arange`. The interpreter records every choice made when building (an if or `?:` decided then, a loop run element
  by element and its length) with its place; the probes' records must be equal, and a fourth build with every run-time size 1 must make
  the same choices (the probes are large, so `t > 1` decides alike at all three). What this does not prove: a threshold above the
  largest probe (`if (t > 4096)`) decides alike in all four builds and is not caught. A checker that carries sizes as symbols (each
  size-derived number marked, a condition reading one refused) would prove the contract in one build; it is the intended replacement.
  An error raised at a probe size says so and gives the probe sizes.
- The batch axis stays the batch: a run-time `b` is read only as itself (a reshape's leading dimension, a broadcast along it), so
  libskein's dynamic batching coalesces concurrent calls of the recipe's graph as it does the model classes' (`b * t` flattens rows and
  tokens together, which a batch cannot be split from: write a row's lookup as a `foreach` over the rows).
- Measured (round 95): skein-std's Generator runs `Skein\Llm\Qwen3_5` (`CausalLM::withRecipe()`): prefill chunks, decoding with slots,
  dynamic batching through fibers, from 1 to 16 rows, with the class's tokens (STATUS round 95).

## Future directions (not part of version 1)

Version 1 describes computations and model graphs, nothing else. Skein is a programming language, never a configuration language
grafted onto one: nothing enters the syntax because one domain needs it (no `tokenizer`, `chat`, `names` or `config` keywords).
What a domain needs is a library module built from general features. Ideas kept for later:

- **Map and JSON literals** (from Markini): maps exist (read from files, round 76); a literal for them
  (`{ "blk.0.attn_q": 1, rope_theta: 1e6 }`), so that any JSON document is a valid Skein expression, does not yet. With them come `null`, `??` as an
  ordinary operator (a missing field read through `??` counts as null; read anywhere else it stays an error) and spread
  (`{ ...base, rope_theta: 1e6 }`, `[...a, ...b]`).
- **`match` as an expression** (from Charm lang and PHP 8): `match (kind) { "full_attention" => …, _ => error(…) }`. Literal patterns
  and `_` first; destructuring patterns and guards later. Unmatched without `_` is an error naming the value. Element-wise choice on
  tensors stays `c ? a : b`.
- **String interpolation**: done in round 82 as template literals (see Values). Taking strings apart (matching `"blk.12.attn_q"` against
  `"blk.{i}.attn_q"`) is a library function, not syntax. Formatting floats in `${}` is open.
- **Native functions.** A standard-library function may have its body in C while the language can't yet express it, provided it is
  written so that it could one day be written in Skein itself: declared in Skein with a full signature and specified semantics;
  pure, total and deterministic, with no hidden state; taking and returning only Skein values. The conformance suite tests the
  declaration, so the C body can later be replaced by Skein without any recipe noticing.
- **Format mapping as a library**, replacing special syntax: with the features above, a `gguf` module could map GGUF names and
  config keys onto canonical ones in an ordinary recipe:
  ```
  use "gguf";
  names = gguf.names({
      "blk.{i}.attn_q": "model.layers.{i}.self_attn.q_proj",
      "blk.{i}.attn_qkv": h => `model.layers.${h.i - 1}.self_attn.q_proj`,
  });
  config = gguf.config({
      "{arch}.attention.key_length": cfg => cfg.head_dim ?? cfg.hidden_size / cfg.num_attention_heads,
  });
  ```
  Library functions return values (recipes are pure); a binding reads what the recipe exposes.
- **Slots: one model for call frames and objects** (Frode, 2026-11-17). A call frame is a record made per call; an object is a record
  made per `new`. Both live in a pool of slots per function or per type, stored as a structure of arrays, so a pool's fields are
  tensors (`User`'s `userId` field is a column `userId[n]`) and `foreach` over a pool is an ordinary parallel kernel.
  - **Call slots.** Each function has a pool of frames. Without recursion, a function called from slot k of its caller can use its
    own slot k: no allocator, a deterministic layout, one slot for sequential code, the loop's concurrency inside a parallel loop. A
    frame kept after the call returns is what the backward pass needs; activation checkpointing is a policy over which frames to keep.
  - **Bounded recursion.** With a fixed number of call slots per function, recursion becomes safe: depth is limited per function,
    and exceeding it is a deterministic error naming the function, the same in every binding (a "hairy" stack: finite like any
    stack, but the limit is part of the language). Allowed when a recipe is evaluated to build its graph (tree-structured
    networks); kernels stay recursion-free, and recursion of a depth known at build time is unrolled before it reaches one.
  - **Objects with identity**, if they ever come (records stay values): a reference is a slot id. The type is not stored, because the
    compiler knows it; a tag is added only where the static type allows several classes (an interface). A pool starts at a
    capacity (e.g. 512) and doubles, moving its data: references are numbers, not addresses, so nothing else changes. On a CPU,
    reserved address space avoids even the move; on a GPU, pools grow between runs, never during a kernel. With reference
    counting, a live reference keeps its slot, so ids never point to a reused slot (weak references would add a generation number).
  - **Cycles are known statically.** In the graph of types (an edge from A to B when A holds a reference to a B), only types in a
    cycle of that graph can form cycles at run time; reference counting frees everything else exactly, and the compiler knows which
    fields close each loop. (Bacon and Rajan's cycle collector, 2001, skipped classes proven acyclic; here the whole structure is known.)
  - The sum of the pools is the program's maximum memory, known before it runs, which fits the Project's budgets.
- **Loops compiled to kernels** (Frode, 2026-11-20; started 2026-12-08, the compiler track). A tiled `foreach` whose sizes are known
  when building compiles to one GPU kernel: the outer parallel `foreach` becomes the thread blocks; the inner `merge` or sequential loop
  a loop inside the kernel, its state in registers or shared memory; products of tiles (`qt @ kt.transpose()`) of Float16 values use the tensor cores on CUDA and cooperative matrices on Vulkan. The
  code is generated in Slang (above, "How it compiles": one generator for every backend, Slang decided over CUDA C through NVRTC),
  launched as a part of a split ggml-cuda graph (later through pjrt's custom call too). Until it covers tiles with products and `merge`
  state, `flash.skein` (fl01) is correct but not FlashAttention-fast: it is lowered onto libskein's graph operations (on
  pjrt one scan over the key tiles, the skipped ones selected away; on ggml and reference the key loop unrolled with the skipped tiles
  not computed), and models use libskein's named `attention` operation, which backends run as their own fused kernels.
- Graphics shaders: see "Room for graphics".

## Parsing

`skein.cpeg` (charm/parsing) is the grammar. It uses only portable snippets, so charm/parsing generates identical parsers in PHP, C,
JavaScript and Python. Every tree node is a map with `kind`, its parts, `line` and `col` (1-based). Bindings parse and interpret recipes
themselves; libskein keeps the kernel-level compiler.
