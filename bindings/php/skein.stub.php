<?php // SPDX-License-Identifier: MIT OR Apache-2.0

/**
 * @generate-function-entries
 * @generate-legacy-arginfo 80300
 */

namespace Skein;

/*
 * Errors, everywhere in this extension (libskein's status, skein.c ps_throw_status()): ValueError for a value, shape or dtype that does not
 * fit (an input missing, unknown, or not as declared; a destination of another dtype or shape; an invalid argument), and
 * Skein\DoesNotFitException (a ValueError) when a plan does not fit a device's budget; TypeError for an operand an operation does not take;
 * RuntimeException when a backend, a device, a file or memory fails at run time (the message names it); Error for a state that forbids the
 * call (a read-only destination) and for internal errors (a bug: please report it). A PHP closure that throws (a Callback, a waiter) passes
 * its exception on.
 * The docblocks name further cases where they matter.
 */

/**
 * The primitive operations of an Expression, plus Input (a named placeholder), Constant (a scalar) and Dim (the extraction of
 * one dimension of a tensor, for symbolic shapes). Case order is stable.
 */
enum Op: string
{
    case Reshape = 'reshape';
    case Permute = 'permute';
    case BroadcastTo = 'broadcast_to';
    case Slice = 'slice';
    case Pad = 'pad';
    case Flip = 'flip';
    case UpdateSlice = 'update_slice';
    case Neg = 'neg';
    case Exp = 'exp';
    case Log = 'log';
    case Sqrt = 'sqrt';
    case Sin = 'sin';
    case Reciprocal = 'reciprocal';
    case Add = 'add';
    case Sub = 'sub';
    case Mul = 'mul';
    case Div = 'div';
    case Pow = 'pow';
    case Maximum = 'maximum';
    case Less = 'less';
    case Equal = 'equal';
    case FloorDivide = 'floor_divide';
    case Remainder = 'remainder';
    case BitwiseAnd = 'bitwise_and';
    case BitwiseOr = 'bitwise_or';
    case BitwiseXor = 'bitwise_xor';
    case BitwiseLeftShift = 'bitwise_left_shift';
    case BitwiseRightShift = 'bitwise_right_shift';
    case Where = 'where';
    case Cast = 'cast';
    case Sum = 'sum';
    case Max = 'max';
    case Prod = 'prod';
    case Matmul = 'matmul';
    case Take = 'take';
    case Full = 'full';
    case Arange = 'arange';
    case Contiguous = 'contiguous';
    case ScatterAdd = 'scatter_add';
    case ShapeOf = 'shape_of';
    case Concat = 'concat';
    case Cos = 'cos';
    case Tanh = 'tanh';
    case Erf = 'erf';
    case Sigmoid = 'sigmoid';
    case External = 'external';
    case Result = 'result';
    case Input = 'input';
    case Constant = 'constant';
    case Dim = 'dim';
    case TopkValues = 'topk_values';
    case TopkIndices = 'topk_indices';
    case ScatterMax = 'scatter_max';
    case ScatterMin = 'scatter_min';
    case Bitcast = 'bitcast';
    case Real = 'real';
    case Imag = 'imag';
    case Complex = 'complex';
    case RmsNorm = 'rms_norm';
    case LayerNorm = 'layer_norm';
    case Softmax = 'softmax';
    case Silu = 'silu';
    case Gelu = 'gelu';
    case Softplus = 'softplus';
    case Rope = 'rope';
    case RopeTables = 'rope_tables';
    case Attention = 'attention';
    case AttentionKv = 'attention_kv';
    case GatedDeltaRule = 'gated_delta_rule';
    case CausalConv1d = 'causal_conv1d';
    case MatmulNbits = 'matmul_nbits';
    case AttentionGrad = 'attention_grad';
    case RmsNormGrad = 'rms_norm_grad';
    case SoftmaxGrad = 'softmax_grad';
    case SiluGrad = 'silu_grad';
    case RopeGrad = 'rope_grad';
    case CrossEntropy = 'cross_entropy';
    case CrossEntropyGrad = 'cross_entropy_grad';
    case Adamw = 'adamw';
    case Shard = 'shard';
    case Philox = 'philox';
    case SetRows = 'set_rows';
    case Scan = 'scan';
    case WhileLoop = 'while_loop';
    case Cond = 'cond';
    case CustomVjp = 'custom_vjp';
    /** x limited to [min, max] (NaN stays NaN) */
    case Clamp = 'clamp';
    /** your code on real numbers between the compiled parts (Skein\Callback) */
    case Callback = 'callback';
    /** a captured tensor: fixed numbers (Skein\Tensor), or a block-quantised one (Skein\Quantized) */
    case Tensor = 'tensor';
}

/**
 * One lazy tensor-valued computation: an operation, its operands and the dtype and shape inferred for the result (docs/glossary.md: everything
 * you compute is an Expression). Immutable; built by the classes of the operations (new MatMul($a, $b), new Scan(...): one per operation, see
 * Operation), by operators (+ - * / % ** and unary - on a Tensor or an Expression), by indexing, by `new Input()` and `new Parameter()`, and by
 * classes that extend it (layers such as Skein\nn\Linear: an Expression built with its own
 * Parameters), whose constructor builds an Expression and passes it to parent::__construct(). Nothing runs until compute(). Its properties are
 * read-only and computed when read. Every public method is final: a class of yours adds methods, it does not change what an Expression is
 * (docs/design/semantics.md).
 *
 * @property-read Op $op
 * @property-read list<Expression|Tensor> $operands (a scalar operand is a Constant expression)
 * @property-read array<string, mixed> $attributes the non-tensor arguments of the primitive ("shape", "axes", "keepdims" ...)
 * @property-read ?\Buffers\DType $dtype null if it depends on an input whose dtype is not declared
 * @property-read \Buffers\Shape $shape each dimension an int, or a 0-d Int64 Expression when it is symbolic;
 *     Error if the rank is unknown
 * @property-read int $ndim Error if the rank is unknown
 * @property-read ?string $name set for Input
 *
 * @implements \ArrayAccess<int, Expression>
 */
abstract class Expression implements \Buffers\TensorAggregate, \ArrayAccess, \JsonSerializable
{
    /**
     * A class of yours becomes what its chain builds (docs/design/expressions.md, section 6): where it starts, then what happens next.
     * $start: an Expression, a Tensor or another TensorAggregate (its holes stay open); an int, a float or a bool, a constant; null or a
     * string, a hole (null: an unnamed one; a string: a hole of that name, an identifier: [A-Za-z_][A-Za-z0-9_]*); a Closure with parameters, a Callback whose parameters are holes named after them; a Closure without parameters, a
     * data source called on every compute (never while building: its type and shape are learned at the first compute). Each of $then: a Closure, a Callback of the result before it (real numbers, on every compute);
     * or an Expression with exactly one open hole, a fixed stage: the hole is filled with the result before it. A stage with no or several
     * open holes is a ValueError naming them; a Closure that takes Expressions is one too ("call it directly instead").
     */
    protected function __construct(\Closure|\Buffers\TensorAggregate|int|float|bool|string|null $start, \Closure|Expression ...$then) {}
    /**
     * Turns parameters of the calling method into operands, in place: pass them by name (static::operands($a, $b), in any order). Each must be a
     * parameter of the method that calls it (an Error otherwise; a variadic one too). null becomes an Input named after the parameter; a string a
     * hole of that name (an identifier); an int, a float or a bool a constant; a TensorAggregate (an Expression, a Tensor, a class of yours) stays
     * as given. A PHP array, or anything else, is a TypeError that names your parameter.
     */
    final protected static function operands(mixed &...$args): void {}
    /** The same chain outside a class: the Expression it builds (a Closure start with parameters: a Callback; without: a hole it fills at every compute). */
    final public static function of(\Closure|\Buffers\TensorAggregate|int|float|bool|string|null $start, \Closure|Expression ...$then): Expression {}
    /**
     * Its numbers: compute() with no inputs given. An Expression with open holes (Inputs that are not Parameters) throws a ValueError naming them.
     */
    final public function getTensor(): \Buffers\Tensor {}
    /** Its dtype, as $dtype: null if it depends on an input whose dtype is not declared. Never computes. */
    final public function getDType(): ?\Buffers\DType {}
    /** Its shape, as $shape. Never computes. */
    final public function getShape(): \Buffers\Shape {}
    /**
     * Always throws: an Expression is a recipe, not numbers. json_encode($e->getTensor()->toArray()) gives its numbers, Skein\save() keeps the
     * recipe.
     */
    final public function jsonSerialize(): never {}
    /** Its value in the default project: exactly Project::default()->compute($this, $inputs). */
    final public function compute(array $inputs = []): \Buffers\Tensor {}
    /** Project::default()->computeInto($this, $out, $inputs): the result written into $out (see Project::computeInto()). */
    final public function computeInto(\Buffers\Tensor $out, array $inputs = []): void {}
    /** its value now (Skein\eager()'s backend, else the reference backend), a host Tensor; null while an input has no value (Skein\eager() binds them) */
    final public function value(): ?\Buffers\Tensor {}
    /** the values, when they can be computed (json), else what the expression is */
    final public function __toString(): string {}
    /**
     * A new Expression with holes filled by Expressions, Tensors or scalars: keyed by the hole's name (an array), or by the hole itself (an
     * SplObjectStorage of Input => value: unnamed holes). A string as the value renames the hole (['a' => 'x']: a new Input named x).
     */
    final public function withInputs(array|\SplObjectStorage $bindings): Expression {}
    /** Whether $offset is an int (it is not checked against the shape). */
    final public function offsetExists(mixed $offset): bool {}
    /**
     * A lazy slice along the first axis, like Tensor indexing: the axis is dropped. $offset must be an int in range, like Tensor indexing. A Bool
     * Tensor or Expression as $offset (x[mask]) is new Skein\MaskedSelect($this, $offset): the selected elements, 1-d (skein-std; exact size when
     * the mask is known now, else a ValueError that asks for MaskedSelect's size:).
     */
    final public function offsetGet(mixed $offset): mixed {}
    /** Always throws: an Expression is immutable; use Skein\UpdateSlice (x[mask] = v: Skein\MaskedScatter, or Skein\Where for a scalar). */
    final public function offsetSet(mixed $offset, mixed $value): void {}
    /** Always throws: an Expression is immutable. */
    final public function offsetUnset(mixed $offset): void {}
    /**
     * The same operation with the same settings over other operands (for tools that rewrite recipes): $operands as $this->operands lists them, as
     * many, each an Expression, a Tensor or a scalar; their types are inferred again. The result is an object of the operation's class (for a
     * class of yours that extends Expression: of the class of the operation its chain ends with, as $this->op says). An operation of several
     * results gives the result of the same name. A leaf (an Input, a Parameter, a Quantized tensor: no operands) is returned itself.
     */
    final public function withOperands(array $operands): Expression {}
}

/**
 * One operation of Skein's: one node, and the type every operation's class extends (sealed: only Skein's classes extend it, and it has no
 * public constructor). Each operation has its class (Skein\MatMul, Skein\Add, ... Skein\Scan: ops.stub.php, generated from the operation
 * table), whose constructor builds it; every node Skein makes (gradients, ONNX imports, decompositions) is an object of its operation's class,
 * so instanceof tells the operation wherever the node was made ($e->op says it too). The nodes of what no class stands for (an imported
 * model's opaque operators) are objects of Operation itself.
 *
 * An operation of several results (AttentionKv, Adamw, AttentionGrad ...) is its first result: the object is that Expression, and its
 * properties name every result (->y, ->kCache, ->vCache), each an object of the same class; $results has them all.
 *
 * @property-read array<string|int, Expression> $results the results by name (the operation table's output names, camelCase: ['y' => $this] for an
 *     operation of one); by position for the operations whose number of results varies (Scan, WhileLoop, Callback's), and for Cond and
 *     CustomVjp keyed as their callables returned them
 */
class Operation extends Expression
{
    private function __construct() {}
}

/**
 * Fixed numbers (docs/design/semantics.md): an Input is a hole, a Parameter numbers training may change, a Tensor numbers that never change. It
 * holds a snapshot of $value: host memory that PHP code could write later is copied when it is made, so a later write to $value does not change
 * it (a read-only mapped file is held as it is: nothing is copied). getTensor() returns its numbers without computing, as a read-only Tensor. Skein's
 * loaders give objects of it (load()'s outputs, the captured tensors of imported models), and a Buffers\Tensor used as an operand is held the same
 * way. $op is Op::Tensor.
 */
final class Tensor extends Expression
{
    /** $value's numbers, held (copied when host memory PHP could write; a read-only or device tensor as it is) */
    public function __construct(\Buffers\Tensor $value) {}
}

/**
 * $x with two axes swapped (PyTorch's transpose(); default: the last two). The object is the Permute it builds ($op is Op::Permute). $x must have a
 * known rank; an axis outside it is a ValueError.
 */
final class Transpose extends Expression
{
    /** $dim0 and $dim1: axes of $x, negative from the end (ValueError outside its rank) */
    public function __construct(\Buffers\TensorAggregate $x, int $dim0 = -2, int $dim1 = -1) {}
}

/** $x without the axis $axis, which must have length 1 (PyTorch's squeeze() with its dim; a ValueError otherwise). A Reshape. */
final class Squeeze extends Expression
{
    /** $axis: negative from the end; ValueError when it is outside the rank or its length is not 1 */
    public function __construct(\Buffers\TensorAggregate $x, int $axis) {}
}

/** $x with a new axis of length 1 at $axis (-ndim - 1 .. ndim, PyTorch's unsqueeze()). A Reshape. */
final class Unsqueeze extends Expression
{
    /** $axis: -ndim - 1 .. ndim (negative from the end); ValueError outside */
    public function __construct(\Buffers\TensorAggregate $x, int $axis) {}
}

/**
 * A hole in an Expression: a placeholder for a Tensor that is supplied to compute() (or an Expression: withInputs()), by its name. Holes are
 * objects: two Input objects with the same name are different holes, and two of them in one Expression are an error when it is computed;
 * sharing a hole means passing the same Input. An unnamed Input is filled by a chain or by withInputs() with the Input itself; one still
 * open at compute is an error that asks to give it a name.
 */
final class Input extends Expression
{
    /**
     * $shape: a list of ints, nulls and strings; a null dimension is unknown (symbolic), a string too, and its name is kept (it shows in
     * Expression::$attributes["dims"]); a null $shape is an unknown rank. $default: the value that fills the Input when compute() is not
     * given one (a scalar becomes a 0-d Tensor of $dtype); an Input with a default is not an open hole (getTensor() computes, a chain's
     * stage does not count it), and it is still filled by its name when given (skein-std's 'training': false unless a Trainer fills true).
     */
    public function __construct(?string $name = null, ?\Buffers\DType $dtype = null, ?array $shape = null, \Buffers\Tensor|bool|int|float|null $default = null) {}
}

/**
 * Numbers training may change (docs/glossary.md): a weight. Not a hole: computing reads its current value. A Trainer finds the Parameters
 * of an Expression by walking it and updates the trainable ones after each step. Its name, for people and files, is optional: skein-std's
 * parameters() names it by the property path that holds it (conv1.weight, like PyTorch); $name overrides that. In the graph its input is
 * named "<name>#<n>" (or "parameter#<n>"); compute(['<name>' => $t]) and withInputs(['<name>' => ...]) replace a named one. Training writes its
 * numbers in place: numbers that are read-only (a mapped checkpoint's tensors) are copied, here and by assign().
 */
final class Parameter extends Expression
{
    /** its numbers now (the dtype and shape of the first ones: assign() checks the shape) */
    public \Buffers\Tensor $value;
    /** false: not trained by gradients (batch norm's running statistics, an Rng's counter) */
    public bool $trainable = true;
    /** a Parameter that is not trained: its next value, computed with each training step and written into it after it (batch norm's running statistics) */
    public ?Expression $update = null;

    /** $value: its first numbers (any dtype and shape; a read-only tensor is copied, training writes in place); $name: see the class; $trainable false: not trained by gradients */
    public function __construct(\Buffers\Tensor $value, ?string $name = null, bool $trainable = true) {}
    /** new numbers of its shape (a ValueError otherwise), converted to its dtype */
    public function assign(\Buffers\Tensor $value): void {}
}

/**
 * A block-quantised tensor (GGUF's formats, bit for bit: "q4_0", "q4_1", "q5_0", "q8_0", "q4_k", "q5_k", "q6_k"; and ggml's "mxfp4", "nvfp4", "q2_0", "q1_0", "iq4_nl", "iq4_xs", "iq3_s") over
 * $bytes, a contiguous UInt8 Tensor of its blocks (a view of a mapped GGUF file stays one: nothing is copied). $shape: the logical shape, the last
 * dimension a whole number of blocks (32; 256 for q4_k). Only a Cast reads it: the dequantisation, whose values are llama.cpp's (Float32, then
 * rounded to the target). Its dtype is not one of Buffers\DType: $dtype is null. Every block-quantised tensor Skein makes (a GGUF model's
 * weights, a converted safetensors checkpoint's) is an object of this class; $op is Op::Tensor.
 */
final class Quantized extends Expression
{
    /** $bytes: UInt8, contiguous, exactly the blocks of $shape's elements; $format: one of the class's; ValueError for another format, a last dimension not a whole number of blocks, or a byte count that does not match */
    public function __construct(\Buffers\Tensor $bytes, string $format, array $shape) {}
}

/**
 * Your code on real numbers between the compiled parts (skein_callback in the core): on every compute, $compute gets its operands as
 * Tensors (on the host) and returns a Tensor, or an Expression without holes that is computed at once (its plan cached by its structure;
 * Parameters in it are not trained: a warning). Its holes are named after the Closure's parameters. Its result's dtype and shape default to
 * the first operand's. Gradients stop at a callback ($gradient: not yet supported). A recipe that cannot be saved (save() refuses it).
 */
final class Callback extends Expression
{
    /** $compute(Tensor ...$operands): Tensor|Expression, called on each compute; $dtype and $shape: its result's (default: the first operand's). A result of another dtype or shape than declared is a ValueError at run time; what $compute throws propagates */
    public function __construct(\Closure $compute, ?\Closure $gradient = null, ?\Buffers\DType $dtype = null, ?array $shape = null) {}
}

/**
 * Named outputs (Expressions or Tensors) and the Inputs they depend on. Immutable. A Graph is the runnable form of Expressions (several named
 * outputs, compiled for devices); it does not own the Parameters, it reads them.
 *
 * @property-read array<string, Input> $inputs its holes (the Inputs that are not Parameters), in discovery order
 * @property-read list<Parameter> $parameters the Parameters it reads, in discovery order
 * @property-read array<string, Expression|Tensor> $outputs in declared order
 * @property-read array<string, array{min: int, opt: int, max: int}> $dimensions the bounds declared with withDimensions()
 */
final class Graph implements \JsonSerializable
{
    /**
     * The inputs are found by walking the outputs (every node once, by object identity; deterministic order: first reached, outputs in the
     * given order, operands left to right). With $inputs (a list of Input objects) the order is fixed and the list must match exactly.
     * Two different Input objects with the same name are an error.
     */
    public function __construct(array $outputs, ?array $inputs = null) {}
    /** Its outputs in the default project: exactly Project::default()->compute($this, $inputs, ...$names). */
    public function compute(array $inputs, string ...$names): array {}
    /** Project::default()->computeInto($this, $outputs, $inputs) (see Project::computeInto()). */
    public function computeInto(array $outputs, array $inputs): void {}
    /**
     * A new Graph with inputs substituted by Expressions, Tensors or scalars; its inputs are found again by walking.
     */
    public function withInputs(array $bindings): Graph {}
    /** a copy with metadata (name => value strings): what describes it, e.g. a model's numerics; shown by Project::stats() and placement(), not part of plans */
    public function withMetadata(array $metadata): Graph {}
    /**
     * Debugging: every value computed in turn, one operation at a time, on $backend (default the reference: the definition), the outputs returned by
     * name; $each(?string $label, string $op, Tensor $value) sees each operation's value (true: stop). The same meaning as compute().
     */
    public function eager(array $inputs, ?callable $each = null, ?string $backend = null, array $options = []): array {}
    /** the labels of the graph's values (Skein\tap()), in topological order */
    public function labels(): array {}
    /** the graph with the values labelled so (Skein\tap()) as further outputs, named by their labels: the same results, and those */
    public function withTaps(array $labels): Graph {}
    /**
     * The NaN/Inf finder: computes the graph eagerly on $backend (default the reference) and stops at the first operation whose value is not finite
     * while its operands are: ['found' => bool, 'op', 'name' (a named operation's), 'label', 'module' (the nearest label downstream: the model's
     * name of the place), 'operands' => [['op', 'label', 'dtype', 'shape', 'min', 'max', 'nonfinite', ...]], 'value' => [...], 'operations' => n]
     */
    public function findNonFinite(array $inputs, ?string $backend = null, array $options = []): array {}
    /**
     * A new Graph with bounds on its symbolic dimensions: `['batch' => 8, 'seq' => [1, 256, 4096]]`. The keys are the names given to unknown dimensions of Inputs
     * (`new Input('x', DType::Float32, ['batch', 64])`; imported models keep their dim_param names); an unknown name is a ValueError. A value is the largest size, or [min, opt, max] (the
     * typical size is `opt`; compilers can compile for the range, placement plans memory for `max`). compute() throws when an input is outside its bounds. The bounds reach the
     * backends as the option "dimensions" of compile(); a graph without symbolic dimensions ignores them, and without bounds backends plan from the shapes they see.
     */
    public function withDimensions(array $bounds): Graph {}
    /** A readable description: its inputs and outputs by name, with their dtypes and shapes. Never computes. */
    public function __toString(): string {}
    /** Always throws: a Graph is a recipe; compute() gives its numbers, Skein\save() keeps it. */
    public function jsonSerialize(): never {}
}

/**
 * The runtime of recipes (docs/design/project.md): Expressions and Graphs are recipes, a Project runs them on its devices under its settings, and is
 * the one place for both. compute() runs a recipe (the first compute attaches it: its own name, rank 'normal'); add() names it, ranks it or gives it
 * settings of its own. Where a setting comes from, in order: an operation's own (a MatMul's precision) > add() > new Project() > what `prefer`
 * implies. Every run of a recipe in a project takes a lease on the devices of its plan:
 * - its turn: one run per device at a time, granted by rank ('interactive' before 'normal' before 'background'), then first come. A waiting run
 *   inside a Fiber with a waiter (Skein\setup_async()) suspends that fiber; the others go on;
 * - its memory, checked against the project's budget there next to what the project's other recipes hold. When it is short, idle models' weights are
 *   moved off the device, a whole model at a time: the lowest rank first, then the cheapest to bring back, then the least recently used. Weights read
 *   from a model file are dropped (read again when needed), others kept in host memory, or written to the spill directory when host memory is full
 *   (an 'overflow' device's budget) or the device shares host memory (Apple). The model's next run brings them back.
 * A run waits up to $leaseTimeout seconds (0: not at all) for its turn or for memory a running recipe holds, then throws Skein\DoesNotFitException
 * with every recipe that holds memory there, in plain words (its $breakdown: 'device', 'budget', 'needs', 'held' => [['name', 'rank', 'running',
 * 'weights', 'state', 'working'], ...]).
 *
 * The default project (default(); Graph::compute() and Expression::compute() run there) is made on first use with every device found and the
 * default settings, and nothing changes it (its setters refuse; add() gives a recipe settings there). explain() shows its devices and settings.
 * A program that wants other devices or settings makes a Project of its own.
 */
final class Project implements \JsonSerializable
{
    /**
     * $devices: the devices string ("cuda:0=20G, vulkan:1, rpc://host:port, cpu:overflow": target[=budget][:role], budget a size, a share "90%"
     * or "-2G" (all but that), role 'compute' or 'overflow'), or an array: target ("ggml:ggml-cuda:0", "cuda:0", "cpu") => ['budget' => '20G',
     * 'fraction' => 0.9, 'reserve' => '2G', 'role' => 'compute' | 'overflow'] (all optional), or a target alone. With compute devices listed, its
     * recipes run there (one: pinned to it; several: placed over them, see placement()); without, where the backends choose.
     * A budget (like the memory cap of placement()'s 'devices') is guidance for what STAYS on the device: weights, and state that stays between runs. A run's
     * temporary memory (activations) may exceed it while the run lasts, and what a backend keeps allocated for it afterwards is given back when that would
     * leave the device over the budget. Placement prefers plans where the temporary memory fits too (checkpointing, smaller chunks), but never refuses a
     * run for it: only weights and state over the budget are refused (Skein\DoesNotFitException).
     * The settings of everything it runs (null: not set): $prefer 'speed' (the default) | 'balance' | 'accuracy' (a soft choice among defined
     * meanings, resolved per backend and device: docs/design/project.md "What prefer means"); $matmulPrecision 'medium' | 'high' | 'highest';
     * $deterministic; $fusedKernels; $requireKernels; $numerics 'exact' | 'llama.cpp' | 'mixed' | 'auto'; dynamic batching: $batching 'dynamic' |
     * 'off', $maxBatch (rows per coalesced run), $maxBatchTokens (tokens per run; 0: no cap); $backend (a backend's name: its recipes run there);
     * $options (that backend's options, e.g. async_min_ns); $placement ('auto' | 'pipeline' | 'single' | 'replicate', over several devices).
     * $leaseTimeout: seconds a run waits for its turn or memory (0: refused at once). $spill: a directory for weights that have nowhere else to go.
     * $movable: every model's Generators made for one device may be placed over the project's devices (the CPU last), so that the project can
     * arrange them (load(..., devices: 'any') does it for one model). $cache: the project's own cache directory (cacheDir()). $holdWindow: see holdWindow().
     * $replan: a deterministic recipe whose plan cannot stay as it was (a device of it failing at run time, or a recorded plan that cannot be
     * replayed: replay()) gets a warning and a new plan instead of an error.
     */
    public function __construct(array|string $devices = [], ?string $prefer = null, ?string $matmulPrecision = null, ?bool $deterministic = null,
        ?bool $fusedKernels = null, ?bool $requireKernels = null, ?string $numerics = null, ?string $batching = null, ?int $maxBatch = null,
        ?int $maxBatchTokens = null, ?string $backend = null, array $options = [], ?string $placement = null, float $leaseTimeout = 30.0,
        ?string $spill = null, bool $movable = false, ?string $cache = null, ?float $holdWindow = null, ?bool $replan = null) {}
    /**
     * A recipe in this project under a $name (in messages and explain(); default: its metadata 'model', else 'graph'), a $rank ('background',
     * 'normal' (the first time's default), 'interactive') and settings of its own over the project's (null: as before): where it runs ($devices: names, a list or "a, b";
     * budgets are the project's; $backend, $options, $placement) and how ($prefer ... $maxBatchTokens as new Project()'s; $stages: a pipeline
     * stage (its index or its device) => ['max_batch' => n, 'max_batch_tokens' => n, 'numerics' => ...]; $runsPerRound: setRunsPerRound() for its
     * name). Only needed for those: compute() attaches a recipe by itself. A second add() changes what it gives (a string setting of '' and a
     * stage setting of null remove its own value: the project's applies again); the recipe's next run uses it, as a graph of its own (planned
     * again where the settings differ; stats() counts from there). Project::default() takes add() too: a recipe's settings there.
     */
    public function add(Graph|Expression $recipe, ?string $name = null, ?string $rank = null, array|string|null $devices = null, ?string $backend = null,
        ?array $options = null, ?string $placement = null, ?string $prefer = null, ?string $matmulPrecision = null, ?bool $deterministic = null,
        ?bool $fusedKernels = null, ?bool $requireKernels = null, ?string $numerics = null, ?string $batching = null, ?int $maxBatch = null,
        ?int $maxBatchTokens = null, ?array $stages = null, ?float $runsPerRound = null, ?bool $replan = null): void {}
    /**
     * Runs a recipe here. A Graph: its named outputs (all of them, in declared order, if none are named) in one plan, a list of Tensors. An
     * Expression: its value, one Tensor (no names). $inputs maps input names to Tensors. The plan is cached by the structure of the recipe, never by
     * the values of captured Tensors; calls of several fibers on one recipe coalesce into batched runs (dynamic batching). An output that is an
     * Input or a Tensor operand is that Tensor, otherwise a fresh Tensor (see the aliasing rule in the README). Results may be in device memory
     * (Buffers\Tensor::to() moves them). Errors: an input missing, unknown, or of another shape or dtype than declared (ValueError, the message
     * names it); a plan that does not fit (Skein\DoesNotFitException); the backend failing (RuntimeException).
     */
    public function compute(Graph|Expression $recipe, array $inputs = [], string ...$names): array|\Buffers\Tensor {}
    /**
     * Writes the results instead of returning new tensors: a Graph's $into maps output names to existing Tensors of the outputs' dtype and shape (the
     * other outputs are not computed); an Expression's $into is one Tensor. Writable, strided views allowed; a destination may alias an input (the
     * update of a parameter or a KV cache in place): the results are those of a computation that finished before anything was written.
     * Errors as compute()'s; a destination of another dtype or shape (ValueError), or read-only (Error: "cannot be written").
     */
    public function computeInto(Graph|Expression $recipe, array|\Buffers\Tensor $into, array $inputs = []): void {}
    /**
     * (ternary round 9) A computeInto() of a Graph made once, to run again and again: `$call = $project->prepare($graph, $into, $inputs);` then
     * `$call->run()` at each step. The call keeps what each computeInto() makes again (the inputs and destinations handed to the runtime, the
     * outputs looked up by name): for a model's decode step of 130 states that is most of the host time of a call. The tensors are the call's:
     * write new values into them in place (a token, a position) and run() reads them; run($inputs) puts other Tensors in the place of inputs
     * it was prepared with (then it hands every tensor over again, as computeInto() does). A call runs as computeInto() would, in this project
     * (its settings when it runs), fibers' calls coalesce alike. Errors as computeInto()'s, at prepare() for what it checks then.
     */
    public function prepare(Graph $recipe, array $into, array $inputs = []): Call {}
    /**
     * Where the recipe runs here: the stages (backend, device, the program steps, the memory of weights, state and activations, the bytes passed on),
     * the estimated time, per input the stage that reads it ('inputs' => [name => ['stage', 'backend', 'device']]: keep a state there and it is updated
     * in place, never moved), the hand-overs of the runs so far, and a readable report. Placed over several devices with the backend 'auto' and the
     * options 'devices' (a list of targets, or target => memory cap: guidance for what stays, see new Project()), 'placement', 'dimensions', 'pins' (operation => target), 'profile', 'workload',
     * 'simulate' (target => ['kind' => 'cuda', 'memory' => '24G', 'backend' => ...]: devices that do not exist, planning only), given to add() or
     * new Project(). $inputs give the sizes of unknown dimensions when there are no bounds. $into (output name => Tensor, as computeInto()'s): the
     * plan of a run that writes those outputs into those tensors, a destination that is an input's tensor counted as that input's memory (a
     * training step's new weights), before any run has shown it. A plan that does not fit throws Skein\DoesNotFitException.
     * Each stage's memory is also split into what stays between runs and what only a run holds: 'stable' (its captured weights plus 'stable_state':
     * the slot pools and the inputs a run writes new values into, such as a training step's weights and moments; exact from shapes and dtypes) and
     * 'temporary' (the rest of its state and its activations). Temporary memory is a guess until the stage has run ('temporary_source' 'guess';
     * 'temporary_guess' always has the guess: the values alive across the layers and the largest operation's working memory, at least a fifth of the
     * stable memory for a step of little work that updates persistent state) and what its backend measured after ('measured': its graph memory, kernel scratch and
     * small inputs as its allocator reports them, kept per device and size and used by every later plan; not what the device's pools grow by). A guess does not refuse a run, whether or not the device has a cap or budget (a limit is guidance: temporary memory may go over it
     * while a run lasts, what stays may not): when no plan fits the guess the plan counts only the stable memory ('relaxed' true) and the backend's
     * recovery from running out of memory applies; only a stage whose stable memory does not fit is refused. After a run on a capped device that holds more than
     * the cap between runs, the backend's kept working memory is given back. A stage's 'ran' entry has what its backend holds as weights
     * ('weights_uploaded' on the device, 'weights_shared' with the device's other plans).
     */
    public function placement(Graph|Expression $recipe, array $inputs = [], ?array $into = null): array {}
    /**
     * (compiler round 4, item 0) Compiles the plan a run of these inputs would use, and computes nothing: the run's own preparation (a computeInto()
     * of the same input shapes and outputs then compiles nothing; stats() lists the plan with no runs). $inputs give the shapes (their values are
     * not read); $outputs the output names the run will ask for, in its order (computeInto()'s $into keys; a plan is per set of outputs), null: all.
     * Blocking: it compiles on the calling thread, as a run's first call does (a fiber does not yield meanwhile). A recipe placed over a pipeline of
     * several stages compiles its stages at their runs. Errors as computeInto()'s before it runs (Skein\DoesNotFitException, ValueError for an
     * unknown output or input, RuntimeException for the backend).
     */
    public function compile(Graph|Expression $recipe, array $inputs = [], ?array $outputs = null): void {}
    /**
     * (compiler 4, item ii) compile() on libskein's compile thread: the calling thread goes on at once. The compile thread runs its compiles one
     * at a time, in the order they were asked for. The inputs are held (their shapes are read, not their values) until it has ended. A run of the
     * same input shapes and outputs that comes before the plan is there waits for it (or compiles it itself, outside a fiber).
     */
    public function compileInBackground(Graph|Expression $recipe, array $inputs = [], ?array $outputs = null): Compiling {}
    /**
     * (compiler 4) compileInBackground(), then runs of these inputs and destinations made as fast from the first as the ones after: what the
     * backend needs for their sizes (the plan of a bounded graph's count; on ggml-cuda the runs that capture its CUDA graph). To do that it may
     * run the graph with these inputs and destinations ($into: output names to Buffers\Tensor objects, as computeInto()'s), so give ones whose
     * runs change nothing that is read (a flat batch's padding rows). On libskein's compile thread; the inputs and
     * destinations are held until it has ended. Its hints are given at done() or wait(). $runs false: the backend's preparation without its
     * runs (the plan of the count, no CUDA graph), at once: for sizes whose graphs would hold memory their runs never need.
     */
    public function readyInBackground(Graph $recipe, array $into, array $inputs = [], bool $runs = true): Compiling {}
    /**
     * The plans the recipe has compiled and run here: `['plans' => [['backend', 'outputs', 'operations', 'compile_ms', 'plan_cache_hits', 'runs',
     * 'ms_per_run', 'policy' (the resolved settings), 'backend_info'], ...], 'batching' => [...]]`.
     */
    public function stats(Graph|Expression $recipe): array {}
    /**
     * (round 104) The caller (a fiber) makes no more calls of the recipe: its sequence ended. Dynamic batching on one device waits for the
     * callers of a pass to come back with their next calls (decode) and gives up one that does not only far past its due time (about 10 to
     * 60 ms), so a caller that leaves without saying so holds the others that long, once. Generator calls it when a sequence ends.
     */
    public function leave(Graph|Expression $recipe): void {}
    /**
     * (round 99) The recipe's plans as recorded, once it has run here: what runs where with which kernels, fixed for good when the recipe is
     * deterministic (`deterministic: true`, or prefer 'accuracy'): no plan is made again for it (a project's budgets that change, a device that
     * fails: an error unless $replan), and its default device is chosen by what does not change between processes (the GPU with the most memory).
     * `['fingerprint' => hex (the same plan on the same hardware and builds: the same fingerprint, in any process), 'deterministic', 'skein' =>
     * ['version', 'build'], 'plugins' => [name => build], 'batching' => [the batcher's policy], 'plans' => [['key', 'backend', 'device', 'policy',
     * 'options' (autoTune's kernel choices among them), 'caps', 'placement' => ['stages' => [['target', 'steps']], 'devices'], 'info' (the kernels in
     * effect), 'profile']]]` (sk_graph_plan_json in skein.h). Save it (json_encode) and give it to replay() to run the same plan again.
     */
    public function plan(Graph|Expression $recipe): array {}
    /**
     * (round 99) Makes the recipe deterministic and replays a recorded plan ($plan: plan()'s array, its JSON, or a file of it): each program's
     * plan is made from what the record holds (the policy, the options with autoTune's kernel choices, the budgets, the device profile the
     * placement used, the batcher's policy), not from what this process would choose, and checked against it. A record of another build of
     * Skein or of a plugin, one without this program (another graph, other input shapes), one whose devices are not all here, or one that does
     * not come out the same is an error; with $replan a warning, and a new plan.
     */
    public function replay(Graph|Expression $recipe, array|string $plan, bool $replan = false): void {}
    /**
     * The project's memory (no recipe): 'devices' (per device its budget, what is 'allowed' and what its recipes hold: 'weights', 'state', 'working',
     * 'total', and 'fixed': the device's fixed part, once, shared by all its plans; null: not known), 'graphs' (per recipe its name, rank, whether it is running, its runs and its memory per device, without the fixed part), 'leases', 'refused'. With a recipe:
     * the memory of its last run here per device ("<backend>:<device>" => 'weights', 'state', 'working', 'total', 'source' ('plan' | 'estimate'),
     * 'plan_memory', 'resident', 'kept_in_host', 'temporaries' and 'fixed' (what the device holds besides the plans' buffers, as the backend says: its
     * temporaries, shared by its plans, and its fixed part, once a device; null: not known), and for a placed recipe 'estimate').
     */
    public function memory(Graph|Expression|null $recipe = null): array {}
    /**
     * Where the weights of the recipe's plans here are: 'host' (copied to host memory, the device memory freed), 'drop' (the device memory freed;
     * weights that are a mapped model file's tensors are read from it again; the others are kept in host memory), 'spill' (as 'drop', and what would
     * stay in host memory written to the spill directory) or 'device' (back; the next run does this itself). The project does this by itself to make
     * room; this is the same by hand. Plans that share the weights follow; weights of another recipe's plan of which this one reads less than half stay (ternary round 9: they are not what it is charged for). Results are bit-identical after a round trip.
     */
    public function reside(Graph|Expression $recipe, string $where): void {}
    /**
     * The settings and where each came from: key => ['value' => ..., 'source' => 'new Project()' | 'add()' | ...];
     * 'devices' => ['value' => the devices string, 'source', 'targets' => its compute devices]. With a recipe also its add() settings (source
     * 'add()') and what the rest resolve to for it (source 'what prefer implies'): the settings a Checkpoint records.
     */
    public function settings(Graph|Expression|null $recipe = null): array {}
    /**
     * The project in plain words: its settings and where each came from ("devices: ggml:ggml-cuda:0=20G (from new Project())"), per device its budget and
     * what each model holds there or where its weights went, the runs waiting now, measured rates of bringing weights back, and the events (what
     * moved off which device, when, why and at what cost, long waits, refusals). With a recipe, then its name, rank and settings with their sources.
     */
    public function explain(Graph|Expression|null $recipe = null): string {}
    /** explain(): its devices, settings, budgets and attached recipes. Never computes. */
    public function __toString(): string {}
    /** Always throws: a Project is the runtime, not data; explain() describes it. */
    public function jsonSerialize(): never {}
    /** the hold window (the constructor's $holdWindow): seconds the device is kept for a model after one of its runs, for its next run, against models of its rank or lower; null: automatic (for a model of a higher rank that runs again and again, twice its usual gap, at most 50 ms) */
    public function holdWindow(): ?float {}
    /** sets the hold window (null: automatic). The device is kept for the model that ran there last; the others wait out its window after its last run. Not on the default project */
    public function setHoldWindow(?float $seconds): void {}
    /**
     * A project from a folder that save() wrote (docs/design/project.md §7): its devices and budgets, settings, lease timeout, hold window, spill
     * directory, the models it refers to (load() them by name), their ranks, runs per round and devices ('any'). Its cache directory is the folder
     * (device profile, learned speeds, tune.json). On other drivers or devices than it was saved with, those measurements are moved to stale/ and
     * made again; a device that is not here is replaced by one of its family (ggml-cuda), else of its kind (a GPU, the CPU), else left out;
     * explain() says what opening it found.
     */
    public static function open(string $dir): Project {}
    /**
     * The project into a folder ($dir; null: the one it was opened from or saved to): project.json (plain JSON a person can read and commit) and,
     * when the project's cache is elsewhere, its measurements. Models are referred to by path (relative inside the folder); $copyModels: copied
     * into the folder's models/ first. Checkpoints and runs stay with the Trainer.
     */
    public function save(?string $dir = null, bool $copyModels = false): void {}
    /** the folder it was opened from or saved to; null: none */
    public function folder(): ?string {}
    /** the models the project refers to (loaded by path, or from its folder): name => ['path' => ..., 'rank' => ..., 'devices' => 'any' (when movable), 'runs_per_round' => ... (when given)] */
    public function models(): array {}
    /** whether the project may place every model's Generators over its devices (the constructor's $movable) */
    public function movable(): bool {}
    /** the project's own cache directory (the constructor's $cache): the device profile, the placement's learned memory corrections and skein-std's tune.json are read and written there; null: the context's */
    public function cacheDir(): ?string {}
    /** the default project (made on first use: every device found, the default settings; see the class) */
    public static function default(): Project {}
    /**
     * What the project's recipes may hold on a device together: at most $budget ('20G', '512M', bytes), at most $fraction of its memory, and never its
     * last $reserve; the smallest of those that are given (none: no limit). Two names of one physical device share one budget. $role: 'compute' or
     * 'overflow' (host memory for weights moved off a device: its budget bounds what eviction keeps there; beyond it they go to the spill directory).
     * A budget is guidance for what stays (weights and state): a run's temporary memory may go over it while it lasts. Not on the default project.
     */
    public function setBudget(string $device, ?string $budget = null, ?float $fraction = null, ?string $reserve = null, string $role = 'compute'): void {}
    /**
     * How often the recipes of the model $name run per round of the workflow (30 for a UNet's denoising steps, 1 for the VAE and the text encoder);
     * 0 unsets it. A hint: without one, the project counts the model's runs among its last 256. The recipes placed over several devices are arranged
     * together: the model that runs most gets the fast devices' budgets first, the next what is left, and one that does not fit runs on the slower
     * devices (the CPU) instead of moving models on and off between turns. explain() gives the reason per model.
     */
    public function setRunsPerRound(string $name, float $runs): void {}
    /**
     * Skein\models\load($path, ...$options, project: $this, name: $name, rank: $rank, devices: $devices): the model attached to this project, every
     * graph it makes runs here. $name: default the last part of $path; $rank null: 'normal'. $options: the loader's other named arguments (dtype,
     * numerics, slots, settings: CausalLM::__construct()). $devices 'any': its Generators made for one device may be placed over the project's
     * devices, so that the project can arrange the model; null keeps them on the device they are made for. The project refers to the model from
     * then on (models(), save()); $path may be the name of a model it refers to (an opened folder's): its path, rank and devices then.
     */
    public function load(string $path, ?string $name = null, ?string $rank = null, array $options = [], ?string $devices = null): \Skein\models\CausalLM {}
}

/** (compiler 4, item ii) A compile on libskein's compile thread: Project::compileInBackground(). */
final class Compiling
{
    /** @internal Project::compileInBackground() makes them */
    public function __construct() {}
    /** Whether it has ended: true when the plan is there. A compile that failed throws its error here (Skein\DoesNotFitException ...). */
    public function done(): bool {}
    /** Waits until it has ended (in a fiber with a waiter, the fiber waits there; else the thread), then as done(), without the result. */
    public function wait(): void {}
    /** Drops it if the compile thread has not begun it (done() then throws that it was cancelled); one that has begun ends first. */
    public function cancel(): void {}
}

/** (ternary round 9) A computeInto() made once: Project::prepare(). */
final class Call
{
    /** @internal Project::prepare() makes calls */
    public function __construct() {}
    /**
     * Runs the call: its graph's outputs into its destinations, from its inputs as they are now (written in place since the last run). $inputs:
     * Tensors in the place of inputs the call was prepared with (an input it was not prepared with is a ValueError).
     */
    public function run(array $inputs = []): void {}
}

/**
 * Transparent async (round 97). Inside a Fiber, a compute() or computeInto() (Graph or Expression) on a backend that can run asynchronously starts
 * the work as a job and calls $readableSuspendFn($stream), a PHP stream that becomes readable when the job wants attention; the closure suspends
 * the fiber until then (phasync: `fn($s) => phasync::readable($s)`; a plain scheduler: `fn($s) => Fiber::suspend($s)` and stream_select() over
 * the suspended fibers' streams). Then the results are collected and compute() returns normally, while other fibers ran. Skein
eady() and a
 * Generator waiting for a free slot wait the same way.
 *
 * $gatherSuspendFn (optional) is called, with no arguments, once before a call would start a partial run on an idle device: the call's graph
 * batches its rows (dynamic batching), the device runs nothing of it, and the call alone takes fewer rows than a run may. Meanwhile the device
 * is held: the calls other fibers make queue behind it, and when the closure returns they all run as one (`fn() => phasync::sleep(0.001)`: a
 * millisecond for the others to come). Without it, the first call starts at once and the others coalesce into the next run.
 *
 * Outside a fiber, for runs too small to be worth it (the backend option async_min_ns: new Project(options: ...), add(options: ...); default
 * 200000 ns, the run timed synchronously the first time) and inside either closure, compute() blocks as before. If a closure throws, the job is
 * cancelled (its native state lives until the work has ended) and the exception propagates. A second call replaces the setup; reset_async()
 * removes it; it is reset at the end of the request.
 */
function setup_async(\Closure $readableSuspendFn, ?\Closure $gatherSuspendFn = null): void {}
/** Removes setup_async()'s closures: compute() blocks again, in fibers too. */
function reset_async(): void {}
/**
 * The waiter of setup_async() alone (no gather closure); null removes the setup (reset_async()). Deprecated since 0.1.0-beta1: use
 * setup_async() and reset_async().
 * @deprecated
 */
function set_waiter(?callable $waiter): void {}
/** the waiter (setup_async()'s first closure) a compute() here would call (null: none, or inside the waiter itself): for code that waits for its own stream the same way (Generator: a free slot) */
function waiter(): ?callable {}
/**
 * Deferred runs (round 96): with $on, a compute() or computeInto() that runs synchronously (outside a fiber with a waiter) and whose results all stay
 * on a device (destinations there, no host memory written) returns once the device has the run's work queued, on a backend that can (ggml-cuda);
 * a later read or write of those tensors from the host, or a copy, waits for that run, and the device's next runs are queued behind it. A loop
 * that feeds a result to its next run on the device (a decode step's token) then has the next run queued while this one computes. Returns the
 * previous setting; off again at the end of the request.
 */
function defer_runs(bool $on): bool {}
/**
 * Returns when the deferred runs (defer_runs()) that write $t are done, so that reading it does not wait. In a fiber with a waiter the fiber waits
 * (the waiter gets a stream that becomes readable then) and the thread runs the other fibers meanwhile. Nothing to wait for: returns at once.
 */
function ready(\Buffers\Tensor $t): void {}
/** Whether the deferred runs (defer_runs()) that write $t are done: never waits. */
function is_ready(\Buffers\Tensor $t): bool {}

/**
 * Whether libskein made $t resident on a device (it reads a plan's memory there from now on; the Tensor still reports the device its owner put it on, and
 * every operation on it works). Residency is transparent: this is for tests and tools that want to know.
 */
function resident(\Buffers\Tensor $t): bool {}

/** Registered backends: name => list of the devices it computes on. */
function backends(): array {}

/** The devices of all loaded backends: list of ['backend' => string, 'name' => string, 'physical_id' => string ("" if unknown; equal for two
 *  names on one physical device), 'memory_bytes' => int (0 if unknown), 'host_accessible' => bool, 'kind' => 'gpu' | 'cpu' | '' (not known),
 *  'free_memory' => int (bytes free on the device now, read at each call; 0 if unknown), 'default' => bool (the device libskein picks for its backend's
 *  work: a GPU, the one with the most free memory, else the backend's CPU device), 'preferred' => bool (the one device libskein picks where no backend or device is named: the default of the default project; at most one), 'deferred_runs' => bool (its backend defers runs there: a
 *  run whose results stay on the device returns once queued)]. A placement target is "backend:name". */
function devices(): array {}

/** The numerics ('exact', 'llama.cpp' or 'mixed') a graph whose setting numerics is $numerics ('exact', 'llama.cpp', 'mixed', 'auto') runs with
 *  on $target ("backend:device"), under $prefer (null: the default, 'speed'): libskein's resolution for that device. */
function numerics(string $numerics, string $target, ?string $prefer = null): string {}

/** The identity of the devices of all loaded backends: a device profile (bin/skein-profile) carries it and is stale when it differs. */
function devices_fingerprint(): string {}

/** $x labelled $label (a name for debugging: Graph::withTaps(), Graph::eager()'s callback, findNonFinite()'s module names); returns $x, the same value */
function tap(\Buffers\Tensor|Expression $x, string $label): Expression {}
/**
 * Eager mode (debugging): Graph::compute() and computeInto() run one operation at a time on $backend (default 'reference'; false: off) with the same
 * meaning, and an expression whose inputs have values ($inputs: name => Tensor; without inputs, any) is computed as it is made: echo it, or take
 * ->value(). Returns the previous mode (a backend name, or false). The same code runs compiled when it is off.
 */
function eager(string|bool|null $backend = 'reference', array $inputs = [], array $options = []): string|false {}
/**
 * The blocks of $x (a Float32 Tensor, contiguous, its last dimension whole blocks; one on a device is read through host memory: 32 for "q8_0" and "q5_0", 256 for "q4_k") in a GGUF format: the bytes
 * llama.cpp's quantize_row_q8_0_ref, quantize_row_q5_0_ref and quantize_row_q4_K_ref write (llama-quantize without an importance matrix), bit for bit. A UInt8 Tensor
 * [..., the bytes of a row]; new Quantized($blocks, $format, $x->shape) reads it back.
 */
function quantize_blocks(\Buffers\Tensor $x, string $format): \Buffers\Tensor {}
/**
 * The blocks of a GGUF format ($blocks: a UInt8 Tensor, contiguous, the bytes of $shape's elements; one on a device is read through host memory) as a host Float32 Tensor of $shape: the values
 * new Cast(new Quantized($blocks, $format, $shape), DType::Float32) has, without a graph (an embedding table's rows looked up on the host, one token a step).
 */
function dequantize_blocks(\Buffers\Tensor $blocks, string $format, array $shape): \Buffers\Tensor {}
/**
 * An operation's schema: ["name", "doc", "operands" => [["name", "dtype", "optional"]...], "attributes" => [["name", "kind", "doc", "required"]...], "outputs",
 * "contract" (the numerical contract: "exact", or the tolerance a backend's kernel must keep against the decomposition), "gradient" (its rule for grad()), "named" (true: defined by its
 * decomposition), "onnx", "stablehlo" (what it maps to)]. ValueError for a name that is not an operation.
 */
function op_schema(string $name): array {}
/**
 * Reverse-mode gradients: for each value of $wrt (inputs, tensors or expressions), the gradient of $y (floating point) with respect to it, an Expression
 * over the same inputs and tensors (keys kept). $seed: the gradient of $y itself (default: ones; for a scalar loss, d loss / d x). The named operations
 * differentiate through their decompositions; integer and Bool values, indices and frozen block-quantised weights pass none, and a value $y does
 * not depend on gets zeros. Each operation's rule: op_schema($name)['gradient'].
 */
function grad(\Buffers\Tensor|Expression $y, array $wrt, \Buffers\Tensor|Expression|null $seed = null): array {}
/**
 * Tensors and models from files (libskein reads them; no other library): an .npy file, an .npz archive (stored or deflated), a .safetensors file, a
 * model.safetensors.index.json or a directory of safetensors; the result is a Graph without inputs whose outputs are the tensors (views of the mapped
 * file where no conversion is needed). The quantised layouts of safetensors checkpoints (AWQ, GPTQ, compressed-tensors, FP8 with scales, MXFP4,
 * NVFP4, MLX) give one tensor under the dense name ("<layer>.weight"): converted to a block format (q4_0, q4_1, q8_0, mxfp4, nvfp4) where that holds
 * the values, else the dequantisation as an Expression. A directory that save() wrote a model into gives that model's Graph back (inputs, outputs,
 * settings). $options: 'names' => [...] (only these tensors), 'convert' => false (dequantisation Expressions only), 'graph' => false (a model
 * directory's weights only).
 */
function load(string $path, array $options = []): Graph {}
/**
 * Writes tensors or a model. $path ending .npy (one tensor), .npz ('compress' => true: deflated), .safetensors ('metadata' => [key => string],
 * 'max_shard_size' => '5GB': shards and an index): the values of $values (a Graph without inputs, or [name => Tensor|Expression]). Any other $path is
 * a model directory: model.safetensors (the captured tensors, under the names they have in the checkpoints they were loaded from) and config.json,
 * with the Hugging Face fields of 'config' => [...] and the section "skein" that load() rebuilds the Graph from (its nodes, settings, metadata).
 */
function save(Graph|array $values, string $path, array $options = []): void {}
/**
 * The tensors of a file or checkpoint without reading them: ['format', 'path', 'metadata' => [file => [key => value]], 'tensors' => [name => ['layout',
 * 'shape', 'dtype', 'file', 'offset', 'length', 'mapped' ...]]]: what load() gives (a quantised layout: its 'parts', 'bits' and 'group_size').
 */
function tensors_info(string $path): array {}
/**
 * Copies the elements of $src into $dst (the same shape and dtype; either in host or device memory: an upload, a download or a copy on the device
 * into memory that already exists, as fixed inputs want). $dst must be writable.
 */
function copy_into(\Buffers\Tensor $dst, \Buffers\Tensor $src): void {}
