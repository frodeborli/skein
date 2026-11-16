# Skein: what we have landed (2026-11-15, final)

A summary of the design discussion, for checking. "Landed" means agreed; "Open" means still yours to decide. Code shapes are
illustrative; exact names may still change.

---

## 1. The core idea

**Everything you compute with is an Expression.** An Expression is a recipe: an operation applied to inputs, where each input is
numbers (a Tensor), a hole (an Input) or another Expression. Combining Expressions gives an Expression. Nothing is computed while
you build; numbers appear only when you compute.

- **Tensor**: numbers that exist.
- **Expression**: a recipe with zero or more holes and one output. Usable wherever a Tensor is accepted while building; computable
  once its holes are filled.
- **Graph**: several named outputs computed together.
- **Project**: where and how things run.

---

## 2. The class hierarchy

```
abstract Expression                 protected __construct(Closure|Expression|TensorAggregate|Tensor|string|null $start, Closure|Expression ...$then)
                                    static of(…same parameters…): Expression
├── Operation   (sealed)            no public constructor; one class per operation builds its node
│   └── MatMul, Add, Sum, Clamp, …  generated from the operation table (Skein's own; sealed: userland can't extend Operation)
├── Input       (sealed)            a hole: public __construct(?string $name = null, ?DType $dtype = null, ?array $shape = null)
├── Callback    (sealed)            runs your language's code: __construct(Closure $compute, ?Closure $gradient = null, ?DType $dtype = null, ?array $shape = null)
├── Parameter                       learnable numbers (see section 8: still open)
└── your classes                    Linear, Conv2d, Despeckle, …: recipes you build, optionally with callbacks
```

- **Expression is abstract.** You never get a bare one; always an Operation, an Input, a Parameter or a class of yours.
- **Operation is sealed.** One node. Only Skein defines its subclasses, and it has no public constructor (round 61): you build a node with
  the class of its operation. The nodes of what has no class (an imported model's opaque operators) are objects of Operation itself.
- **Input is sealed.** A hole has nothing to customise.
- **There is no Layer class and no Network class.** "Layer" is a word in the docs (section 7).

---

## 3. Operations

- One class per operation, directly in `Skein\`: `Skein\MatMul`, `Skein\Add`, `Skein\Sum`, `Skein\Clamp`, …, generated from the
  operation table so nobody maintains them by hand. Each has its own docblock from the table.
- **One class = one node.** `MatMul` has exactly the table's operands (`a`, `b`) and settings (`precision`). No bias: bias is an
  `Add`, and backends fuse the two anyway.
- Parameter types come from the table (MatMul takes no plain numbers; Add does). Settings with fixed values are PHP enums
  (`Precision::High`).
- `$e->op` and `$e->operands` are readable on every Expression: nothing hidden.
- Every node Skein creates (gradients, ONNX imports, decompositions) is an object of its operation's class, so `instanceof MatMul` is
  reliable. That includes the gradient operations (`SoftmaxGrad`, `AttentionGrad`, ...), the operations of several results and the
  control-flow ones.
- There are no function shortcuts (round 61; round 58 had `Skein\matmul($a, $b)` returning `new MatMul($a, $b)`): whatever builds a recipe is a
  class, and a function remains only where it builds none (`grad()`, `tap()`, `op_schema()`, `load()`, `seed()`, ...). The
  composites (below) are classes too, and PyTorch's `torch.nn.functional` is the namespace `Skein\nn\functional`.
- A tool that rewrites a recipe uses `$e->withOperands([...])`: the same operation and settings over other operands, in the same class.
- An operation of several results is its first result, and has a property for each: `$kv = new AttentionKv(...); $kv->y, $kv->kCache,
  $kv->vCache`. `$e->results` has them all by name. `Scan` has `->carries` and `->values`, `WhileLoop` `->carries`, `Cond` and `CustomVjp` `->results`.
- **Composites** are classes extending Expression that build a chain of operation classes in their constructor: `Relu` is `Maximum(null, 0.0)`,
  `LogSoftmax` is `s - log(sum(exp(s)))` with `s = x - max(x)`, written with `Max`, `Exp`, `Sum`, `Log`. They are short on purpose: they are the teaching material for what an
  operation means, and a user's own composite looks the same.

```php
new MatMul($a, $b, Precision::High);
new Relu($x);                       // a composite: Expression, built from Maximum
$qr = new Qr($a); $qr->q; $qr->r;   // a composite of several results: the properties name them
```

---

## 4. Holes

| You pass as an operand | You get |
|---|---|
| `null` | a hole named after the operand (`new MatMul(null, null)`: holes `a` and `b`) |
| a string | a hole with that name (`new MatMul('x', null)`: holes `x` and `b`) |
| `new Input('x', DType::Float32, [null, 8])` | a hole with that name, plus a declared type and shape (checked) |
| `new Input()` (no name) | an unnamed hole, for sharing one value in several places; filled by a chain or `withInputs` (by object) |
| a Tensor, Expression or other TensorAggregate | a filled operand |

- **Holes are objects.** Separately created holes are separate, even with the same name.
- **Sharing a hole is explicit**: create one Input and pass the same object to several places (a residual: `$x` used twice).
- **Two different holes with the same name** in one Expression is an error at compute, telling you how to name or share them.
- **Holes carry through** every operation: an Expression built on something with holes has those holes.
- **Filling and renaming**: `$e->withInputs(['x' => $data])` fills; `$e->withInputs(['a' => 'x'])` renames a hole.
- An unnamed hole still open at compute is an error: "give the Input a name".
- A hole without declared type/shape is fine; mistakes are then reported at compute rather than at build.

---

## 5. Building and running

- **Building is symbolic and happens once.** Calling a function or constructor records the recipe; nothing is computed.
- **Computing happens every time you ask:**
  - `Expression::compute(array $inputs = []): Tensor`
  - `Graph::compute(array $inputs, string ...$names): array`: a list of Tensors, in the order you named them
  - `Expression::getTensor(): Tensor`: compute with no inputs; throws, naming the holes, if any are open. Final: cannot be overridden.
  - `Project::compute(Graph|Expression $recipe, array $inputs = [], string ...$names)`: the same in a project of your own (its devices and
    settings); the two above are `Project::default()->compute()` (section 11).
- Compute returns a **Tensor** (real numbers), not an aggregate.
- Compiled plans are cached by the recipe's structure, never by the values.
- Computing an Expression **while building** works only if it has no open holes, and the result is a constant frozen into the
  recipe. That is correct for precomputing something fixed; for anything that must happen on every run, use a callback (section 6).
  The common mistake (computing something with open holes while building) throws and names the holes.

---

## 6. Your own Expressions: the chain

Extend Expression and hand the parent constructor a **chain**: where it starts, then what happens next, in order.
`Expression::of()` takes the same parameters, for use outside a class.

```php
protected function __construct(
    Closure|Expression|TensorAggregate|Tensor|string|null $start,
    Closure|Expression ...$then,
);
```

**The start**
| You pass | Meaning |
|---|---|
| an Expression, Tensor or TensorAggregate | start from it (its holes stay open: `new Linear(8, 16)` works as a start) |
| `null` or a string | a hole with that name |
| a Closure with parameters | a callback whose parameters are holes, named after the parameters: `fn(Tensor $img, Tensor $mask): Tensor` gives holes `img`, `mask` |
| a Closure without parameters | a data source, called on every compute: `fn(): Tensor => $camera->frame()` |

**Each later item**
| You pass | Meaning |
|---|---|
| a Closure `fn(Tensor ...): Tensor\|TensorAggregate` | a **callback**: shorthand for `new Callback($closure)`; gets the previous result as real numbers, on every compute |
| an Expression with exactly one open hole | a **fixed stage**: the hole is filled with the previous result; compiled once, fused, placed on devices, trained |

```php
final class Despeckle extends Expression
{
    public function __construct(Tensor|TensorAggregate|string|null $img = null)
    {
        parent::__construct($img ?? 'img', $this->despeckle(...), new Clamp(null, 0.0, 1.0));
    }

    private function despeckle(Tensor $img): Tensor          // only the PHP work
    {
        /* PHP on the numbers */
        return $doneData;
    }
}

// a stack of layers needs no extra class:
parent::__construct(new Linear(8, 16), new Relu(null), $this->despeckle(...), new Linear(16, 4));
```

**Rules**
- What a callback **returns** is a per-run result: a Tensor, or a recipe that Skein computes right away (on the GPU if it can; its plan
  is reused when the structure repeats). It can't have open holes, and weights inside it are not trained (Skein warns).
- What is the **same every run** belongs in the chain as a fixed stage, so it is compiled once and fused with what follows.
- `$this->f(...)` is a callback (runs on every compute); `$this->f()` is a builder (runs once, now). Same numbers; the builder is faster and
  trainable. If a callback returns the same structure several runs in a row, Skein warns once and suggests `()`.
- A fixed stage with zero or several open holes is an error when you build, naming the holes.
- A Closure that takes Expressions is rejected when you build: "call it directly instead".
- **`Callback` is language-neutral** (the same node from PHP, Python, Node, Rust; `skein_callback` in the core).
- **Gradients stop at a callback** unless it has `gradient: fn(Tensor $outputGradient, Tensor ...$inputs): Tensor|array`
  (in the signature from round 58; implemented when needed, until then it throws "not yet supported").
- Shared value in a stage: `$x = new Input(); new Mul($x, new Sigmoid($x))` is one hole used twice (SiLU).
- A fixed Tensor never needs a Closure: pass it directly, so Skein can precompute and copy it to the GPU once.
- A callback's output type and shape default to its first input's; override with `new Callback($fn, dtype: …, shape: …)`. A Closure start
  has no input to copy from: they are learned at the first compute unless declared.
- Two extension points for PHP developers:
  - **to supply data** (a sensor, a database column, a file format): implement `TensorAggregate` (section 10), or a Closure start;
  - **to supply computation**: extend Expression.
- A `forward()` convenience (PyTorch's shape) can be added later without breaking anything; not now.

---

## 7. Layers

- A layer is **an Expression built with its own Parameters**. `Linear`, `Conv2d`, `BatchNorm2d`, `LSTM`, `MultiheadAttention`, …
  extend Expression directly.
- Constructing one creates its Parameters and, unless you give it an input, its own hole.
- `Linear` has the bias (MatMul doesn't): `new Linear(int $in, int $out, $input = null, bool $bias = true, ...)`.
- Written with the chain:
  ```php
  final class Linear extends Expression
  {
      public readonly Parameter $weight;
      public readonly ?Parameter $bias;

      public function __construct(int $in, int $out,
          Expression|TensorAggregate|Tensor|string|null $input = null, bool $bias = true)
      {
          $this->weight = new Parameter(init\kaiming([$out, $in]));
          $this->bias   = $bias ? new Parameter(init\zeros([$out])) : null;
          $chain = [new MatMul(null, new Transpose($this->weight))];
          if ($this->bias) {
              $chain[] = new Add(null, $this->bias);
          }
          parent::__construct($input ?? 'x', ...$chain);
      }
  }
  ```
- `bias:` decides whether there is one; its numbers come from the starting values, training, a loaded file, or `$fc->bias->assign($t)`.
- Composing layers is just building: `new Linear(16, 4, new Relu(new Linear(8, 16)))` is an Expression.
- Reusing the same weights on another input: `$layer->withInputs(['x' => $other])`; same Parameter objects, so training updates
  one shared set.
- A model is usually your own class extending Expression that keeps its layers as properties (the CNN example).
- **To fix in round 58**: Parameter names come from the property holding the layer (`$this->conv1` → `conv1.weight`), like
  PyTorch; `name:` stays as an override. Today, unnamed layers get `weight`, `weight#2`, which is ugly.

---

## 8. Parameter (Open)

- What it is: **a named Tensor that training is allowed to change.** It carries its current numbers, so computing needs no filling.
  Training finds all Parameters in a recipe and updates them. Its name (`fc1.weight`) is how it is saved and loaded,
  PyTorch-compatible.
- Today (round 57) it is implemented as `Parameter extends Input`. My suggestion: its own sealed class, since it is not a hole you
  must fill. Still yours to decide.

---

## 8b. Training

- The Trainer walks the recipe and collects every Parameter; shared weights (`withInputs`) accumulate gradients into one set.
- Forward, backward and optimizer update are derived once and compiled together; each step only computes.
- Training mode becomes an ordinary named Input the Trainer fills (round 58).
- **Gradients stop at callbacks.** Put callbacks at the edges (data in, results out). Skein warns when building a Trainer if a
  Parameter can only reach the loss through a callback, since it would silently never learn.

---

## 9. Graph

- A description with several named outputs: `new Graph(['logits' => $y, 'loss' => $loss])`.
- Inputs are found by walking the outputs (by object identity).
- Shared work between outputs is computed once; asking for one output computes only what it needs.
- Immutable: every `with…()` returns a new Graph.
- Graph does not own Parameters.

---

## 10. TensorAggregate (for the ext-buffers session; not done in Skein)

- Replace `TensorInterface` with `TensorAggregate`, implementable in plain PHP like `IteratorAggregate`:
  ```php
  interface TensorAggregate {
      public function getTensor(): Tensor;     // the numbers (may compute or load)
      public function getDType(): ?DType;      // known now, cheaply; null if not yet known
      public function getShape(): array;       // known now, cheaply; null per dimension not yet known
  }
  ```
- Expression implements it. Operands become `Tensor|TensorAggregate|int|float`.
- Skein's own Expressions contribute their **recipe** (fusion, gradients). Other aggregates are data: Skein calls `getTensor()` at
  **every compute** (planning with `getDType()`/`getShape()` at build time). No gradient flows into them.
- Order: the ext-buffers session adds the interface → pin bump → Skein switches its types. No temporary Skein-only interface.

---

## 11. Project (landed, round 60)

- Expressions and Graphs are **pure recipes**; the Project is the **runtime** and the one place for devices **and** settings: budgets,
  compiled plans, ranks, eviction, `prefer`, matmul precision, batching, explain.
- The shape:
  ```php
  $p = new Skein\Project('cuda:0=20G', prefer: 'speed');          // its devices and the settings of everything it runs
  [$logits] = $p->compute($graph, ['tokens' => $t], 'logits');     // the first compute attaches the recipe
  $p->add($graph, name: 'chat', rank: 'interactive', maxBatch: 4); // only to name, rank or configure it
  $p->explain($graph); $p->settings($graph); $p->memory($graph); $p->reside($graph, 'host'); $p->placement($graph); $p->stats($graph);
  ```
- Where a setting comes from: an operation's own > `add()` > the Project > what `prefer` implies.
- `$expression->compute()` / `$graph->compute()` are `Project::default()->compute()`: the default project (every device found, default
  settings, no setters), so beginners need no Project.
- docs/design/project.md has the rest (settings, the devices string, the C API).

---

## 12. Defaults from round 57 (Open: flagged for you)

- The three "linear"s: `nn\functional\Affine` (the operation, torch's `F.linear`), `Linear` (the layer), `init\linear_weights()` (starting values).
- A layer with several outputs (LSTM, GRU, BatchNorm2d) is its first output; `outputs()` gives all as an array.
- Training mode is currently a global switch `Skein\nn\training()`; I'd rather make it an ordinary named Input the Trainer fills.

## 13. Still open

1. Parameter: subclass of Input, or its own sealed class (section 8). Round 58 default: its own sealed class.
2. ~~Project method shapes (section 11)~~: landed in round 60.
3. The round-57 defaults (section 12).
4. ~~PHP 8.5 as the minimum~~: decided in round 61 the other way: PHP 8.3 is skein-std's minimum (no property hooks, no asymmetric visibility, no
   `new C()->m()`); ext-buffers currently needs 8.4.
5. A `forward()` convenience: later, if wanted.
6. `Graph::compute()` returns a positional list today; a name-keyed array is the alternative.
