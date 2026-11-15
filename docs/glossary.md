# Skein glossary

Status: approved by Frode 2026-11-15 (v3), built in round 57 (skein-std, php-skein); amended by Frode during round 57: there is no `Layer`
class, a layer is an Expression built with its own Parameters. The section "As built" at the end says what the implementation chose where
this text left a choice open, and the names it gave.

## The one idea

**Everything you compute is an Expression.** An operation is an Expression with all its holes open; a layer is one built with its own Parameters;
layers composed are an Expression; a Graph is an Expression compiled for devices. The other words below are names for those cases.

## Core concepts

| Term | Meaning | Example |
|---|---|---|
| **Buffer** | Bytes in memory. | 64 bytes from a file |
| **Tensor** | Numbers: a Buffer seen with a type and a shape. | a 16×8 Float32 array |
| **Expression** | A computation not yet run: an operation applied to inputs, each a Tensor, an Input or another Expression. Combining Expressions gives an Expression. With no Inputs it is a constant; with Inputs it is a function of them. | `matmul($a, $b)` |
| **Input** | A named hole in an Expression, with a type and a shape. Filled by name: with numbers at compute time, or with another Expression (`withInputs`). | `new Input('x', DType::Float32, [null, 8])` |
| **Parameter** | An Input that keeps its current numbers. Training finds the Parameters in an Expression and updates their numbers after each step. | `new Parameter('fc1.weight', $start)` |
| **Graph** | A recipe with several named outputs, prepared to run: compiled for devices, attached to a Project, holding its plans. Shaped like a layer with many outputs, but its role is running, not building. Does not own Parameters. Compiled once, computed many times. | `new Graph(['logits' => $y, 'loss' => $loss])` |
| **Project** | Where you decide which resources a set of Graphs may use, and how they share them: budgets, priorities (ranks), eviction. | 20 GB of the 3090 + the old card + RAM as overflow |

`Expression`, `Input` and `Parameter` all implement `\Buffers\TensorInterface`, so any of them can be passed wherever a Tensor is.

## Words for common shapes of Expression

| Term | Meaning | Example |
|---|---|---|
| **Primitive operation** | What a backend actually executes. | `matmul`, `add`, `permute_dims` |
| **Composed operation** | A function that combines primitives into an Expression. Has no numbers of its own. | `affine($x, $w, $b)` = matmul + transpose + add |
| **Parameter** | see above: the learned numbers. "Weights" in everyday speech. | `fc1.weight`, `fc1.bias` |
| **Layer** | Not a class: a word for an Expression built with its own Parameters. A layer class (`Linear`, `Conv2d`, `LSTM`, ...) extends Expression directly; constructing one creates its Parameters (named with `name:`, `fc1` → `fc1.weight`, `fc1.bias`) and, unless you give it an input, its own Input. Usually one data input (Linear, Conv2d, ReLU); some take several, each named (attention: queries, keys, values, mask; LSTM: sequence and starting state). An Expression can be `matmul` with two holes, one or none: a layer is no different. | `new Linear(8, 16)`: an Expression with hole `x` [any, 8] and Parameters W, b |
| **Model** | Everyday word: an Expression's structure plus trained Parameter values. What you download, save and share. A `.safetensors` file is only the Parameter values; the structure is code. | "my trained classifier" |

## The four verbs (create, build, compile, compute)

| Verb | Done to | Gives | When |
|---|---|---|---|
| **create** | Parameters (or a layer helper that makes them) | the numbers exist | once |
| **build** | operations and layers, on inputs (constructing a layer builds it on its input or a fresh hole) | an Expression: the recipe is recorded, nothing is computed | once |
| **compile** | an Expression | a Graph for the devices (usually automatic, cached) | once per shape |
| **compute** | a Graph or Expression | real numbers (a Tensor) | every step / request |

PyTorch merges build and compute: calling a layer does the arithmetic at once, every step. Skein keeps them apart: your PHP code builds the
recipe once, and the training loop or the server only computes. That separation is what lets Skein compile, place across GPUs and batch.

## Example: an MLP

Main design (Frode's): layers are Expressions. Holes carry through every operation; no `new Input()` needed.
```php
$h = new Linear(8, 16);          // Expression: hole 'x' [any, 8], Parameters W, b
$h = relu($h);                   // same hole
$y = new Linear(16, 4, $h);      // built on $h (the optional input argument); the only hole is still 'x'
$y->compute(['x' => $data]);     // fill the hole with numbers
$train = new Trainer($y, loss: fn($out, $batch) => mse_loss($out, $batch['y']), optimizer: new AdamW(lr: 0.01));
```
Rules:
- A layer's constructor takes an optional input (an Expression or an input name); without one it makes a fresh Input.
- Holes are objects: separately constructed layers have separate holes, even if both are called 'x'. Names only address holes when filling
  them; two different holes with one name in the same Expression is an error at compute ("name them: new Linear(8, 4, input: 'left')").
- Sharing an input is explicit: pass the same Input object, e.g. a residual `$x = new Input('x', ...); add(new Linear(8, 8, $x), $x)`.
- Using the same weights on another input: `$layer->withInputs(['x' => $other])` gives a new Expression with the same Parameter objects.
- A plain Tensor passed to an operation is a constant; learned numbers must be Parameters (layers make theirs; by hand: `new Parameter('proj.weight', $start)`).

Lowest level, with Parameters and an explicit Input: the same Expression, written out.
```php
$w1 = new Parameter('fc1.weight', init\kaiming_uniform([16, 8]));   $b1 = new Parameter('fc1.bias', init\constant([16], 0.0));
$w2 = new Parameter('fc2.weight', init\kaiming_uniform([4, 16]));   $b2 = new Parameter('fc2.bias', init\constant([4], 0.0));
$x   = new Input('x', DType::Float32, [null, 8]);
$mlp = affine(relu(affine($x, $w1, $b1)), $w2, $b2);
$train = new Trainer($mlp, loss: fn($out, $batch) => mse_loss($out, $batch['y']), optimizer: new AdamW(lr: 0.01));
```

Before round 57, for comparison (layer objects that were not Expressions, applied by calling them; removed):
```php
$mlp = new Sequential(new Linear(8, 16), new ReLU(), new Linear(16, 4));
```

## Naming changes this implied (done in round 57)

1. One concept for "a computation": Expression. A layer class extends Expression (there is no `Layer` class); constructing a layer gives an
   Expression with its own Parameters and hole(s).
2. Add `Parameter extends Input`.
3. No `Network` class. A composition of layers is just an Expression. A reusable block is a PHP function returning an Expression, or a class extending Expression that builds one (an MLP block qualifies).
4. Three things are called "linear" today: the operation `linear()`, the layer `Linear`, the start values `init\linear()`. Keep `Linear` for the
   layer helper (every tutorial says so); make the other two say what they are.
5. "Apply" disappears as a separate step: a layer is built on its input at construction (or gets a fresh hole); reuse is `withInputs`.
6. `Skein\train\Model` (weights + a function) is replaced by "an Expression with Parameters"; the word "model" stays everyday language.

## Open points (the defaults chosen: As built)

- Several outputs (LSTM gives output and state; batch norm gives output and new running averages): Expressions with several outputs, or
  arrays of Expressions.
- Training vs evaluation (dropout on/off): a `training` Input, or two Expressions built from the same Parameters.
- Build-time choices (12 blocks, a config): stay as PHP code that builds the Expression; that code is not part of the model's recipe.

## As built (round 57)

The implementation, and the defaults it chose where the text above left a choice (each one is easy to change):

- **Classes.** `Skein\Expression` (php-skein) can be extended by a user class: its constructor builds an Expression and passes it to
  `parent::__construct()`, and the object *becomes* that Expression (the same node; walking a graph through `$e->operands` finds the layer
  object). `Skein\Input` is open, `Skein\Parameter` (final) extends it: `new Parameter($name, $tensor, trainable: true)`, with `value`,
  `trainable` and `update` (a Parameter that is not trained: its next value, which a Trainer writes after each step). There is no layer base
  class: `Skein\nn\Linear` and the other layers (skein-std) extend Expression. Its constructor also takes an operation and its operands,
  `parent::__construct('matmul', ['a' => $a, 'b' => $b], $attributes)`: built by the function of that name in `Skein\` (round 58 is to
  generate a class per operation from the schema). An Expression keeps what it is built from alive: a layer dropped after it was built on
  keeps its Parameters.
- **Holes.** Two Inputs of one name in one Expression: `ValueError: Two different inputs are named 'x': name them apart (new Input('left', ...),
  a layer's input: new Linear(8, 4, input: 'left')), or pass one Input to both to share it`. Parameters fill their own holes, so Parameters
  of one name are no error (their inputs in a graph are named "<name>#<n>"); compute(['<name>' => ...]) and withInputs() still replace one by
  its name when it is the only Parameter of that name.
- **One Expression class:** `$e->op` (a `Skein\Op`) and `$e->operands` (renamed from `inputs`: `Graph::$inputs` are the holes). `getTensor()`
  computes an Expression without holes, else names them. `Graph::$parameters` lists the Parameters a Graph reads; `Graph::$inputs` no longer
  includes them. `TensorAggregate` waits for ext-buffers.
- **Names of Parameters.** `Skein\nn\parameters($expressionOrGraph)` finds them by walking the Expression (its operands, a Parameter's
  update, and the public properties of a class extending Expression: batch norm's `num_batches_tracked`, which only updates itself) and names
  them by their own names: a layer's `name:` prefixes its Parameters' (`new Conv2d(..., name: 'conv1')`: `conv1.weight`; a composite layer
  passes its name on, `TransformerBlock(..., name: 'blocks.0')`: `blocks.0.ln1.weight`), which is how PyTorch's state_dict names load. A
  second Parameter of a name is "<name>#2". Training works with those; `save()` and `load_state_dict()` refuse them and say to name the
  layers apart. `state_dict($e)` and `load_state_dict($e, $valuesOrFile)` are PyTorch's (without an
  Rng's seed and counter, which `Trainer::save()` keeps). The order: a model class's layers as it declares them, then the walk's.
- *(default)* **Several outputs:** a layer is its first output; `outputs()` gives all of them as an array of Expressions: `LSTM` [outputs, h,
  c], `GRU` [outputs, h], `BatchNorm2d` [y, new running mean, new running variance]. Batch norm's running statistics are Parameters that are not
  trained, their updates the new values.
- *(default)* **Training or not:** `Skein\nn\training()`, one Bool Parameter for the process, false; Dropout and BatchNorm2d read it (both
  branches built, one chosen by `where`). A Trainer's step computes with it true (`withInputs(['training' => true])`); `compute(['training' =>
  true])` does too.
- *(default)* **"linear":** the operation is `Skein\nn\affine($x, $w, $b)`, the layer `Linear`, the starting values `init\linear_weights()`
  (and likewise `init\conv2d_weights()`, `init\batch_norm_weights()`).
- **Removed** (pre-release, no aliases): `Skein\train\Model`, `Skein\nn\Layer` (and with it naming by a block's properties, `stateDict()`,
  `load()`), `Sequential`, layers as callables (`__invoke`), `train()`/`eval()` and `Layer::with()`. A layer's constructor takes its input: `new Linear($in, $out, $input = null, ...)`, `new Conv2d($in, $out, $kernel,
  $input, ...)` (convolutions, pooling, normalisation over a known shape and the recurrent layers need an input whose shape they can read).
- **The Trainer** takes an Expression, a Graph (several outputs: the loss gets them by name) or a `CausalLM`. A batch fills the model's holes
  by name; its other entries are Inputs of the loss.
