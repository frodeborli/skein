# Semantics of PHP interactions with Skein objects

Every way PHP code can touch a Skein object has one defined meaning. This document is the specification; `bindings/php/tests/semantics.phpt`
and `bindings/php/tests/operators.phpt` test it.

## Principles

1. **Open classes, closed behaviour.** You extend `Expression` to *build* recipes, never to change what an Expression *is*. Every public
   method of `Expression` is final; subclasses only provide a constructor that calls `parent::__construct($start, ...$then)`.
2. **Identity is explicit.** `===` and `==` are both identity. Holes are objects, so identity matters, and value comparison of recipes is
   ambiguous, so it is never implied. Element-wise comparison is an operation: `new Equal($a, $b)`, `new Less($a, $b)`.
3. **Nothing computes implicitly.** Printing, dumping, comparing and converting never compute. Computing is always `compute()` or
   `getTensor()`.
4. **Immutable values.** An Expression never changes after construction. To "change" one, call a `with…()` method; it returns a new one.
5. **Fail loudly where the meaning is ambiguous.** Where PHP allows an operation on any object but it has no single meaning for a recipe,
   the operation throws, and the message names the right tool.

## Expression

This covers every subclass: the operations, `Input`, `Parameter`, `Skein\Tensor`, `Callback` and your own classes.

| PHP interaction | Meaning |
|---|---|
| `new` | per class. `Expression` is abstract; `Operation` has no public constructor |
| Subclassing | `Expression` is open. `Operation`, `Input`, `Parameter`, `Callback`, `Quantized` and `Skein\Tensor` are final. Every public method of `Expression` is final, including `offsetGet/Set/Exists/Unset` |
| `$e->op`, `operands`, `dtype`, `shape`, `ndim`, `name`, `attributes` | read-only virtual properties |
| Writing those properties, dynamic properties | throws |
| `$e[0]` | a lazy slice (a `Take`) |
| `$e[0] = …`, `unset($e[0])` | throws, because an Expression is immutable; use `UpdateSlice` |
| `$a + $b`, `- * / **` | build the operation |
| `$a % $b` | `Fmod`: the truncated remainder, which has the sign of the dividend, like PHP's `%` and C's `fmod`. `Remainder` is the floor remainder, which has the sign of the divisor |
| `& \| ^ ~ << >>` | build the bitwise and shift operations. They take integer dtypes; `& \| ^ ~` also take Bool |
| `-$x` | `Neg`. Unsigned dtypes throw a `ValueError` |
| Operand dtypes | promoted by `buffers_dtype_promote()`, exactly as ext-buffers promotes them (`tests/promotion.tsv`) |
| Bool in arithmetic | `TypeError` |
| Unsigned tensor with a negative PHP integer | `ValueError`: "Operand N does not fit the dtype D of the other operand" |
| Integer `%` by zero, `**` with a negative exponent, shift by a negative count | an error at compute, with ext-buffers' class and wording: `DivisionByZeroError` "Modulo by zero", `ValueError` "Negative exponent in an integer power; convert() to a float dtype first", `ArithmeticError` "Bit shift by negative number" |
| Integer `/` | gives a float dtype, as in ext-buffers, so it never fails: `x / 0` is INF or NaN |
| Mixed with `Buffers\Tensor`, PHP scalars or a userland `TensorAggregate` | Skein builds the operation, in either operand position. PHP limit: for `% << >> & \| ^`, PHP converts a left operand that has no arithmetic of its own to an integer first, so `$userAggregate % $expr` is PHP's own `TypeError`. Only `+ - * / **` reach Skein from the right |
| A PHP array as an operand | `TypeError`: "a PHP array is not a tensor; use Tensor::fromArray()" |
| `$a === $b`, `$a == $b`, `!=` | identity. An Expression equals only itself, also against Tensors and non-objects: plain `false`, no notice, no cast. So `in_array`, `array_search`, `switch` and `== null` guards work |
| `$a < $b`, `<=`, `>`, `>=`, `<=>` | uncomparable, like PHP enum cases: false in both orders, `<=>` gives 1, never throws. Sorting a list of Expressions leaves the order undefined but does not fail |
| `if ($e)`, `!$e`, `(bool)$e` | truthy, like every PHP object, so `if ($this->bias)` on a `?Parameter` works. Element-wise choice is `new Where(...)` |
| `(string)$e`, `echo $e` | a readable description of the recipe; never computes |
| `var_dump`, `print_r`, `var_export` | debug info: op, operands, dtype, shape; never computes |
| `json_encode($e)` | throws: "an Expression is a recipe; use json_encode($e->getTensor()->toArray()) for its numbers, or Skein\save() for the recipe" |
| `serialize`, `unserialize` | throws; save recipes to a file with `Skein\save()` |
| `clone $e` | throws, because cloning an `Input` would silently make a second, different hole. Use constructors or `withInputs()` |
| `foreach ($e as …)` | throws; iterate `$e->getTensor()` |
| `count($e)` | not Countable (PHP's `TypeError`); use `$e->shape[0]` |
| `$e(…)` | not callable |
| `spl_object_id`, `SplObjectStorage`, `WeakMap` | work: they are the identity-keyed way to track holes and Parameters |
| `instanceof` | the class hierarchy. Every Expression is a `Buffers\TensorAggregate` |
| `getDType()`, `getShape()` | the dtype and shape, symbolic dimensions included; never computes |
| `getTensor()` | computes on the default Project; each call computes again, with no hidden value cache. `Skein\Tensor` returns what it holds |
| `compute()` | `Project::default()->compute($this, …)` |

## Holes and the start of a chain

- A hole name is an identifier (`[A-Za-z_][A-Za-z0-9_]*`) or a dotted path that starts with one: each later segment is letters, digits
  and `_` (`layers.0.weight`), or `*` (`model.layers.*.weight`: one stacked parameter for every layer). Anything else is a `ValueError`,
  for example `"5"`, `""`, `"my input"`, `"x-y"`, `"#1"`, `"*"`, `"a.*x"`, `"a..b"` or `"a."`.
- `new Input()` without a name, and a `null` start of a chain, make an unnamed hole. It must be filled before compute: in a chain, or with
  `withInputs()` by the Input itself.
- A string start is a hole of that name. A PHP scalar start is a constant. A `TensorAggregate` start is used as given.
- In coercive mode, a parameter typed `TensorAggregate|string|null` that is given `5` receives the string `"5"`, which is not an identifier,
  so it is a `ValueError`.

## `Expression::operands()`

`final protected static function operands(mixed &...$args): void` normalises the parameters of a subclass constructor in place. Pass the
constructor's parameters themselves (`self::operands($a, $b)`); they are matched to the caller's parameters by slot, so it works with
defaults and named arguments. Each one becomes:

| Given | Becomes |
|---|---|
| `null` | an `Input` named after the parameter |
| a string | a hole of that name |
| a PHP scalar | a constant |
| a `TensorAggregate` | itself |
| a PHP array | `TypeError`: "a PHP array is not a tensor; use Tensor::fromArray()" |
| anything else | a `TypeError` naming the parameter |

A value that is not a parameter of the caller is an `Error`. A variadic parameter must be passed element by element, not as a whole.

PHP checks a parameter's declared type before the constructor's body runs, so a parameter typed `TensorAggregate|string|null` that is
given an array gets PHP's own `TypeError` (`must be of type ..., array given`), not the array message: declare the parameter `mixed`
when the array message matters.

A subclass constructor may pass a hole to `parent::__construct()` (an `Input`, a `Parameter`): the object then becomes an identity
node (`Contiguous`) over it, a node of its own, and the hole keeps its object (a hole is the Input object).

## Skein\Tensor: fixed numbers

`final class Skein\Tensor extends Expression`. Of the three leaf kinds, `Input` is a hole, `Parameter` is learnable and `Skein\Tensor`
is fixed.

- It holds a snapshot of a `Buffers\Tensor`. Writable host memory is copied at construction. Read-only buffers (a mapped file,
  `Buffer::fromString($s, false)`: ext-buffers' constants) and device memory are held as they are, without a copy.
- **Known gap:** a `readOnly()` alias of writable memory is read-only too, so it is held as it is, and a later write through the writable
  original changes what the expression computes. ext-buffers cannot tell such an alias from memory nobody can write; to fix numbers that
  may still change, pass the writable Tensor (it is copied) or `copy()` it first.
- Later writes to the original do not change it. Writing through it throws.
- `getTensor()` returns the held numbers without computing. The result is read-only.
- Loaders (`Skein\load()`) return `Skein\Tensor` objects as the Graph's outputs.
- A plain `Buffers\Tensor` used as an operand follows the same rule: the expression sees the numbers it had when the expression was
  built.
- Using the same unchanged Tensor again reuses its snapshot, so `$t * $t` has one leaf, and `grad()` with respect to that Tensor finds
  it.

## Multi-result operations

One node with several results is one object.

- The object itself is the main result. The other results are read-only properties that return the same object on every read.
- `$topk = new Topk($x, $k)`: `$topk->values === $topk`, and `$topk->indices` holds the Int64 positions. Every backend computes them with
  one sort. Gradients flow through the values.
- `LSTM`: `->output` (the object), `->hidden`, `->cell`.
- `GRU`: `->output` (the object), `->hidden`.
- `BatchNorm2d`: `->output` (the object, y), `->mean` and `->var` (the new running statistics).
- `Scan`: `->carries` (the last carries, under the keys of `$init`) and `->values` (the values stacked over the iterations, under the keys
  the body gave them). The object is the first stacked value when the body gives values, else the first carry.
- `$node->results` lists the results by name.

## Userland TensorAggregate

This covers your own sources of numbers: a sensor, a database column, a file format.

- `getTensor()` is the single source of truth for the numbers. Skein never reads them through any other interface (not `ArrayAccess`,
  not iteration).
- Skein calls `getDType()` and `getShape()` when it builds the expression, and `getTensor()` at every compute.

## Graph and Project

| PHP interaction | Meaning |
|---|---|
| Subclassing | final |
| Properties | read-only |
| `==`, `===` | identity |
| `<`, `<=`, `>`, `>=`, `<=>` | uncomparable, as for Expression |
| `(bool)` | truthy |
| `json_encode` | throws. Graph: "a Graph is a recipe; use $graph->compute() for its numbers, or Skein\save() for the recipe". Project: "a Project is the runtime, not data; explain() describes it" |
| `clone`, `serialize`, `foreach` | throw. A Graph's results by name are `->outputs`; a Project is described by `explain()` |
| `(string)` | Graph: its signature (`Skein\Graph(x: Int32 [2] -> y: Int32 [2])`). Project: `explain()`. Neither computes |
| `var_dump` | a readable description; never computes |
| Graph outputs | must be `TensorAggregate`s; a PHP array is the array `TypeError` above |

## Arithmetic on every backend

The reference backend, ggml and pjrt compute the same answers, tested by `tests/backend_rules.inc` on each of them:

- **Cast from a float to an integer** follows PHP's `(int)`: the value is truncated toward zero; NaN and ±INF give 0; a value outside the 64-bit
  range wraps modulo 2^64; the result is then wrapped to the dtype's width.
- **Cast from an integer to a float** rounds once, to nearest even, also where the value has more bits than a double: Int64 → BFloat16 rounds
  `(1 << 62) + (1 << 54) + 1` up, as its exact value does.
- **Float64 to a narrower float** rounds once, to nearest even, on every backend: Float64 → BFloat16 gives `1 + 2^-8 + 2^-30` as
  `1 + 2^-7` (through the nearest Float32 it would round to 1). Constants of Float16 or BFloat16 (`Full`, a PHP float beside such a
  tensor) round once from the PHP float too. (The reference backend rounds to odd at Float32 first, which the second rounding keeps
  exact; XLA's convert rounds once itself.)
- **`%`** is the truncated remainder and **`Remainder`** the floor remainder, on floats and integers. The reference backend computes floats
  exactly (`tests/arith_exact.phpt`: ext-buffers' bit-exact oracle).
- **Integer errors** are raised after compute, with ext-buffers' class and wording: `%` by zero, a negative exponent of `**`, a shift by a
  negative count.
- **Inputs and operands** may be stride-0 views (`broadcastTo()`), read-only buffers and transposed views; backends read them through their
  DLPack strides, without a copy.

Limits of ggml:

- ggml holds integers as Int32, so a cast to Int64, UInt32 or UInt64 whose value needs more than 32 bits is an error after the run.
- ggml holds Float64 as Float32, so a Float64 input is accepted only where it is cast to Float32.
- ggml has no integer `**`, bitwise operations or shifts; with several devices listed, those parts run on a device that has them.
