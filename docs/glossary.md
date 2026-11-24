# Skein glossary

Status: approved by Frode 2026-11-15 (the design is in [design/expressions.md](design/expressions.md)). The section "As built" at the end says what the implementation chose where the design left a choice open.

## The one idea

**Everything you compute is an Expression.** An operation is an Expression; a hole is an Expression; a layer is a class of yours
extending Expression, built with its own Parameters; layers composed are an Expression; a Graph is several Expressions computed together.
The other words below are names for those cases.

## Core concepts

| Term | Meaning | Example |
|---|---|---|
| **Buffer** | Bytes in memory. | 64 bytes from a file |
| **Tensor** | Numbers: a Buffer seen with a type and a shape. | a 16×8 Float32 array |
| **Expression** | A computation not yet run (abstract): an operation applied to operands, each a Tensor, an Input or another Expression. A `Buffers\Tensor` used as an operand is held as a snapshot (copied unless it is a read-only mapped file). Combining Expressions gives an Expression. With no open holes it is a constant; with holes it is a function of them. | `new MatMul($a, $b)` |
| **Operation** | One node, one class per operation (`Skein\MatMul`, `Skein\Add`, ... including the gradient, multi-result and control-flow ones), generated from the operation table. `Operation` is their sealed parent and has no public constructor: you build a node with its class. Every node Skein makes is an object of its class, so `instanceof` says what a node is. `$e->withOperands([...])` gives the same operation over other operands. | `new MatMul($a, $b)` |
| **Input** | A hole in an Expression, optionally named and with a type and a shape. Filled by name at compute, by a chain, or with `withInputs`. | `new Input('x', DType::Float32, [null, 8])` |
| **Skein\Tensor** | Fixed numbers in a recipe (a final class). The three leaves: Input = hole, Parameter = learnable, Skein\Tensor = fixed. Loaders (`Skein\load()`) return Skein\Tensor objects as Graph outputs. | a loaded weight |
| **Parameter** | A Tensor that training may change. It carries its numbers, so computing needs no filling. Named by the property holding it (`conv1.weight`), or by `name:`. | `new Parameter($start)` |
| **Callback** | A node that runs your language's code on the real numbers, on every compute. Gradients stop at it. | `new Callback(fn(Tensor $x): Tensor => ...)` |
| **Graph** | Several named outputs computed together, compiled for devices, holding their plans. Does not own Parameters. | `new Graph(['logits' => $y, 'loss' => $loss])` |
| **Recipe** | An Expression or a Graph seen as what it is to the runtime: what to compute, with no devices or settings of its own. | `$graph` given to `$p->compute($graph, ...)` |
| **Project** | The runtime: it runs recipes on its devices under its settings, the one place for both, and shares the devices between its recipes (budgets, ranks, eviction). | `new Project('cuda:0=20G, vulkan:1, cpu:overflow', prefer: 'speed')` |
| **Default project** | The project `Graph::compute()` and `Expression::compute()` run in (`Project::default()`): made on first use with every device found and the default settings; it has no setters. | `$y->compute(['x' => $x])` |

Every Expression implements `\Buffers\TensorAggregate`, so it can be passed wherever a Tensor is.

## Words for common shapes of Expression

| Term | Meaning | Example |
|---|---|---|
| **Composite** | A class that extends Expression and chains other classes in its constructor: `Relu`, `LogSoftmax`, `Qr`, `Skein\nn\functional\Affine`. Has no numbers of its own, and is short enough to read: composites are the teaching material for what an operation means. PyTorch's `torch.nn.functional` is the namespace `Skein\nn\functional`. | `new Affine($x, $w, $b)` = `MatMul`, `Permute`, `Add` |
| **Multi-result class** | An operation or composite with several results. The object is its first result, and read-only properties name every result, the first included. `$results` of an Operation has them all by name. | `$kv = new AttentionKv(...); $kv->y, $kv->kCache, $kv->vCache`; `$qr = new Qr($a); $qr->r`; `Scan`: `->carries`, `->values` |
| **Function that remains** | A function that builds no recipe: `grad()` (transforms one; the nodes it makes have classes), `tap()`, `eager()`, `op_schema()`, `load()`, `save()`, `seed()`, the `init\` starting values, the loaders. Everything that builds a recipe is a class. | `grad($loss, ['w' => $w])` |
| **Layer** | Not a class: a word for an Expression built with its own Parameters. A layer class (`Linear`, `Conv2d`, `LSTM`, ...) extends Expression directly; constructing one creates its Parameters and, unless you give it an input, its own hole. | `new Linear(8, 16)`: hole `x`, Parameters `weight`, `bias` |
| **Model** | Everyday word: an Expression's structure plus trained Parameter values. Usually your own class extending Expression that keeps its layers as properties. A `.safetensors` file is only the Parameter values; the structure is code. | "my trained classifier" |

## The four verbs (create, build, compile, compute)

| Verb | Done to | Gives | When |
|---|---|---|---|
| **create** | Parameters (or a layer that makes them) | the numbers exist | once |
| **build** | operations and layers, on inputs | an Expression: the recipe is recorded, nothing is computed | once |
| **compile** | an Expression | plans for the devices (automatic, cached by the recipe's structure) | once per shape |
| **compute** | a recipe (Graph or Expression), in a Project | real numbers (a Tensor) | every step / request |

PyTorch merges build and compute: calling a layer does the arithmetic at once, every step. Skein keeps them apart: your PHP code builds the
recipe once, and the training loop or the server only computes. That separation is what lets Skein compile, place across GPUs and batch.

## Your own Expressions: the chain

A class extending Expression hands its parent constructor a chain: where it starts, then each stage in order (`Expression::of()` takes the
same, outside a class).

- The start: an Expression or Tensor; `null` or a string (a hole of that name); a Closure with parameters (a callback whose parameters
  are holes); a Closure without parameters (a data source, called on every compute).
- Each later item: a Closure (a callback, given the previous result as numbers on every compute), or an Expression with exactly one open
  hole (a fixed stage: compiled once, fused, placed, trained).

```php
final class Despeckle extends Expression
{
    public function __construct(Tensor|string|null $img = null)
    {
        parent::__construct($img ?? 'img', $this->despeckle(...), new Clamp(null, 0.0, 1.0));
    }

    private function despeckle(Tensor $img): Tensor { /* PHP on the numbers */ }
}
```

## Example: an MLP

```php
$y = new Linear(16, 4, new Relu(new Linear(8, 16)));   // the only hole is 'x'
$y->compute(['x' => $data]);
$train = new Trainer($y, loss: fn($out, $batch) => new MseLoss($out, $batch['y']), optimizer: new AdamW(lr: 0.01));
```

The same, written out with Parameters and an explicit Input:
```php
$w1 = new Parameter(init\kaiming_uniform([16, 8]), 'fc1.weight');   $b1 = new Parameter(init\constant([16], 0.0), 'fc1.bias');
$w2 = new Parameter(init\kaiming_uniform([4, 16]), 'fc2.weight');   $b2 = new Parameter(init\constant([4], 0.0), 'fc2.bias');
$x   = new Input('x', DType::Float32, [null, 8]);
$mlp = new Affine(new Relu(new Affine($x, $w1, $b1)), $w2, $b2);
```

Rules:
- Holes are objects: separately created holes are separate, even with the same name. Two different holes with one name in one Expression is
  an error at compute, saying how to name or share them. Sharing is explicit: pass the same Input object twice.
- An unnamed hole still open at compute is an error ("give the Input a name").
- Reusing the same weights on another input: `$layer->withInputs(['x' => $other])` (same Parameter objects).
- A plain Tensor passed to an operation is a constant (a snapshot); learned numbers must be Parameters.
- An Expression is truthy like every object; `==` is identity and never throws.

## The runtime: Project and settings

| Term | Meaning | Example |
|---|---|---|
| **Setting** | How a project computes a recipe: `prefer`, `matmulPrecision`, `deterministic`, `fusedKernels`, `requireKernels`, `numerics`, `batching`, `maxBatch`, `maxBatchTokens`; and where: `devices`, `backend`, `options`, `placement`. Given to `new Project()` for all its recipes, to `add()` for one. | `new Project(maxBatch: 8)` |
| **prefer** | The setting that chooses among defined meanings: `'speed'` (the default), `'balance'` or `'accuracy'`. It implies the matmul precision (medium / high / highest), fused kernels (on, on, off) and determinism (off, off, on) unless they are set. | `new Project(prefer: 'accuracy')` |
| **Source of a setting** | Where a value came from, in the order that decides it: an operation's own > `add()` > the Project > "what prefer implies". `settings()` and `explain()` name it. | `'max_batch' => ['value' => 4, 'source' => 'add()']` |
| **Rank** | A recipe's place in the queue for a device: `'interactive'`, `'normal'` (the default), `'background'`. | `$p->add($g, 'chat', 'interactive')` |
| **Attach** | A recipe becomes one of a project's: by itself on its first `compute()` there, or by `add()` (to name, rank or configure it), or by `$p->load()` for a model. | `$p->add($g, name: 'encoder')` |
| **Devices string** | A project's devices in one string: entries `target[=budget][:role]`, comma-separated; `''` is every device found. | `'cuda:0=20G, rpc://host:50052, cpu:overflow'` |

## As built

The implementation, and the defaults it chose where the design left a choice (each one is easy to change):

- *(default)* **Parameter** is its own final class extending Expression (not an Input): `new Parameter(Tensor $value, ?string $name = null,
  bool $trainable = true)`, with `value`, `trainable`, `update` (a Parameter that is not trained: its next value, which a Trainer writes after
  each step) and `assign($tensor)` (checks the shape, converts the type).
- **Names of Parameters.** `Skein\nn\parameters($expressionOrGraph)` names them by property paths, as PyTorch does: `$this->conv1` →
  `conv1.weight`, an array `$this->blocks[0]->fc` → `blocks.0.fc.weight`. A Parameter given a `name` keeps it (a layer's `name:` prefixes its
  Parameters'). A Parameter no property holds is `parameter.<n>`. Two Parameters of one name are an error. `state_dict($e)` and
  `load_state_dict($e, $valuesOrFile)` use these names, so PyTorch's state_dict files load.
- **Operations** are generated (`tools/gen-ops.php`, with a freshness check) from the operation table: one final class each, with its
  docblock, typed operands and enums for fixed settings. Every node is an object of its class (`instanceof MatMul` holds for nodes from
  gradients and imports). `Operation` cannot be extended by user code.
- **Data sources.** A Closure without parameters is never called while building: it fills a hole of its own at every compute, and its type
  and shape are learned there (until then unknown, as an undeclared Input's).
  `$project->stats($expression)` reports how often an Expression was computed and how many calls a run coalesced.
- **Batching.** `Expression::compute()` from several fibers coalesces calls on the same Expression, or on Expressions built alike, into one
  run along a dimension named `batch` (the same rules as a Graph's dynamic batching).
- *(default)* **Several outputs:** a layer is its main output; the others are read-only properties: `LSTM` ->output (the object), ->hidden,
  ->cell; `GRU` ->output, ->hidden. `BatchNorm2d` ->output, ->mean, ->var (the new running statistics).
- *(default)* **Training or not:** one shared Bool Input named `training`, false unless given (an Input may have a default value);
  Dropout and BatchNorm2d read it. A Trainer's step fills it with true. Scalars (`true`, `1`, `0.5`) are accepted as inputs.
- *(default)* **"linear":** the operation is `Skein\nn\functional\Affine`, the layer `Linear`, the starting values `init\linear_weights()`.
- **The Trainer** takes an Expression, a Graph or a `CausalLM`. A batch fills the model's holes by name; its other entries are Inputs of the
  loss. It warns when a Parameter reaches the output only through a callback (it would never learn).

## Classes only

- **No operation functions.** `Skein\matmul()`, `add()`, `take()`, and the composites `relu()`, `mean()`, `log_softmax()`, the losses, the norms, `scan()`,
  `while_loop()`, `cond()`, `checkpoint()`, `custom_vjp()`, `random_*()` and the rest are classes: `new MatMul($a, $b)`, `new Relu($x)`,
  `new LogSoftmax($x, axis: -1)`, `new CrossEntropy($logits, $labels)`, `new Scan(...)`. A class's constructor takes the arguments the
  corresponding PyTorch or NumPy function takes. There are no aliases.
- **`Operation` has no public constructor.** `new Operation('matmul', ...)` is gone. Every real operation has its class, the gradient nodes
  (`SoftmaxGrad`, `AttentionGrad`, ...), the multi-result ones (`AttentionKv`, `GatedDeltaRule`, `CausalConv1d`, `Adamw`) and the control-flow ones
  (`Scan`, `WhileLoop`, `Cond`, `CustomVjp`) included. Every node Skein creates (a gradient, an ONNX import, a decomposition) is an object of its class.
  A node of an imported operator that has no class is an object of `Operation` itself. Tools that rewrite a recipe use `withOperands(array)`.
- **Results are properties.** A multi-result class is its first result and names all of them: `Qr` (`q`, `r`; mode `'r'` is `R`), `Svd` (`u`, `s`, `vh`),
  `Eigh` (`eigenvalues`, `eigenvectors`), `Lu` (`p`, `l`, `u`), `LuFactor` (`l`, `u`, `perm`, `sign`), `Sort` (`values`, `indices`), `BatchNorm` (`y`,
  `mean`, `var`), `Lstm` (`y`, `h`, `c`), `Gru` (`y`, `h`), `LstmCell` (`h`, `c`), `Fft` and the others (`real`, `imag`), `AddRmsNorm` (`norm`, `sum`),
  `RopeCosSin` (`cos`, `sin`), `Scan` (`carries`, `values`), `WhileLoop` and `Checkpoint` (`carries`), `Cond` and `CustomVjp` (`results`). Multi-result
  code reads `$qr = new Qr($a); $qr->r`, not destructuring.
- **Topk** is one class, `new Topk($x, $k, $axis = -1, $largest = true)`: the object is the values (`$topk->values === $topk`) and `$topk->indices` gives the Int64 positions; one node of two results, computed with one sort; `quantize($x)` is `new Cast($x, 'q8_1')`; `quantized(...)` is `new Quantized(...)`, which is also the
  class of every block-quantised tensor leaf Skein makes.
- **The functions that remain** build no recipe: in the extension `setup_async`, `reset_async` (and the deprecated `set_waiter`), `waiter`, `backends`, `devices`, `devices_fingerprint`, `eager`, `tap`,
  `op_schema`, `grad`, `load`, `save`, `tensors_info`, `copy_into`, `quantize_blocks`, `dequantize_blocks`, `onnx\load`, `onnx\save`; in skein-std `seed`, `random_blocks`,
  `rope_inv_freq`, `repack_zero_points`, everything in `init\`, `data\`, `text\`, `train\`, `models\`, `gguf\`, `safetensors\`, `tokenizers\`, and
  `nn\parameters`, `state_dict`, `load_state_dict`, `load_into`. `grad()` transforms a recipe, as `withInputs()` does.
  Helpers that build recipes but are not API live in `...\internal` namespaces.
- **`Skein\nn\functional`** is `torch.nn.functional`: `new functional\Conv2d($x, $w, $b, stride: 2)`. The layers (`Skein\nn\Conv2d`) own Parameters and stay.
- **Composites are classes extending Expression** and are short and readable on purpose.
- **PHP 8.3** is the minimum for skein-std (no property hooks, no asymmetric visibility, no `new C()->m()`); the extension builds and passes on 8.3.
  ext-buffers currently needs 8.4; skein-std declares `ext-mbstring`.
