<?php

/** @generate-function-entries */

namespace Skein;


/**
 * The primitive operations of an Expression, plus Input (a named placeholder), Constant (a scalar) and Dim (the extraction of
 * one dimension of a tensor, for symbolic shapes). Case order is stable.
 */
enum Op: string
{
    case Reshape = 'reshape';
    case PermuteDims = 'permute_dims';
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
    /** a captured tensor that is not a Buffers\Tensor: a block-quantised one (quantized()) */
    case Tensor = 'tensor';
}

/**
 * One lazy tensor-valued computation: an operation, its operands and the dtype and shape inferred for the result (docs/glossary.md: everything
 * you compute is an Expression). Immutable; built by the functions of this namespace, by operators (+ - * / % ** and unary - on a Tensor or an
 * Expression), by indexing, by `new Input()` and `new Parameter()`, and by classes that extend it (layers such as Skein\nn\Linear: an Expression built with its own
 * Parameters), whose constructor builds an Expression and passes it to parent::__construct(). Nothing runs until compute(). Its properties are read-only and computed when
 * read (the three of TensorInterface, and these):
 *
 * @property-read Op $op
 * @property-read list<Expression|Tensor> $operands (a scalar operand is a Constant expression)
 * @property-read array<string, mixed> $attributes the non-tensor arguments of the primitive ("shape", "axes", "keepdims" ...)
 * @property-read ?DType $dtype (from TensorInterface) null if it depends on an input whose dtype is not declared
 * @property-read Shape $shape (from TensorInterface) each dimension an int, or a 0-d Int64 Expression when it is symbolic;
 *     Error if the rank is unknown
 * @property-read int $ndim (from TensorInterface) Error if the rank is unknown
 * @property-read ?string $name set for Input
 *
 * @implements \ArrayAccess<int, Expression>
 */
abstract class Expression implements \Buffers\TensorInterface, \ArrayAccess
{
    /**
     * A class of yours becomes what its chain builds (docs/design/expressions.md, section 6): where it starts, then what happens next.
     * $start: an Expression, a Tensor or another TensorInterface (its holes stay open); null or a string, a hole of that name (null: an
     * unnamed one); a Closure with parameters, a Callback whose parameters are holes named after them; a Closure without parameters, a
     * data source called on every compute (never while building: its type and shape are learned at the first compute). Each of $then: a Closure, a Callback of the result before it (real numbers, on every compute);
     * or an Expression with exactly one open hole, a fixed stage: the hole is filled with the result before it. A stage with no or several
     * open holes is a ValueError naming them; a Closure that takes Expressions is one too ("call it directly instead"). (The TensorInterface
     * of ext-buffers stands for the design's TensorAggregate until ext-buffers has that interface.)
     */
    protected function __construct(\Closure|Expression|\Buffers\TensorInterface|\Buffers\Tensor|string|null $start, \Closure|Expression ...$then) {}
    /** The same chain outside a class: the Expression it builds (a Closure start with parameters: a Callback; without: a hole it fills at every compute). */
    public static function of(\Closure|Expression|\Buffers\TensorInterface|\Buffers\Tensor|string|null $start, \Closure|Expression ...$then): Expression {}
    /**
     * Its numbers: compute() with no inputs given. An Expression with open holes (Inputs that are not Parameters) throws a ValueError naming them.
     */
    final public function getTensor(): \Buffers\Tensor {}
    /**
     * Computes the value. $inputs maps input names to Tensors. The plan is cached by the structure of the expression (ops, attributes,
     * dtypes, shapes), never by the values of captured Tensors. If the expression is itself an Input or a Tensor operand
     * it returns that Tensor, otherwise a fresh Tensor (see the aliasing rule in the README).
     */
    public function compute(array $inputs = []): \Buffers\Tensor {}
    /**
     * Writes the result into $out, an existing Tensor of the same dtype and shape (writable; a strided view is fine). $out may be one of the inputs or a tensor the expression
     * captured: the result is the same as if it did not alias them (an in-place update).
     */
    public function computeInto(\Buffers\Tensor $out, array $inputs = []): void {}
    /**
     * The counters of the graph compute() runs (Graph::stats()'s: its plans, and with an input dimension named batch the coalesced runs and
     * calls). compute() runs one graph per recipe in a request: fibers computing this Expression, or one built alike on the same Parameters
     * and tensors, share its plan and its queue, and their calls coalesce as Graph::compute()'s do.
     */
    public function stats(): array {}
    /** its value now (Skein\eager()'s backend, else the reference backend), a host Tensor; null while an input has no value (Skein\eager() binds them) */
    public function value(): ?\Buffers\Tensor {}
    /** the values, when they can be computed (json), else what the expression is */
    public function __toString(): string {}
    /**
     * A new Expression with holes filled by Expressions, Tensors or scalars: keyed by the hole's name (an array), or by the hole itself (an
     * SplObjectStorage of Input => value: unnamed holes). A string as the value renames the hole (['a' => 'x']: a new Input named x).
     */
    public function withInputs(array|\SplObjectStorage $bindings): Expression {}
    /** Whether $offset is an int (it is not checked against the shape). */
    public function offsetExists(mixed $offset): bool {}
    /** A lazy slice along the first axis, like Tensor indexing: the axis is dropped. $offset must be an int in range, like Tensor indexing. */
    public function offsetGet(mixed $offset): mixed {}
    /** Always throws: an Expression is immutable; use update_slice(). */
    public function offsetSet(mixed $offset, mixed $value): void {}
    /** Always throws: an Expression is immutable. */
    public function offsetUnset(mixed $offset): void {}
}

/**
 * One operation of Skein's: one node (sealed: only Skein's classes extend it). The operations of the table have classes of their own
 * (Skein\MatMul, Skein\Add, ...: ops.stub.php, generated); new Operation('name', ...) builds any operation by the function of that name in
 * Skein\, its operands and settings as that function's arguments, by position or by parameter name. An operand given as null or a string is
 * a hole (an Input of that name; null: the operand's name). Every node Skein makes (gradients, ONNX imports) is an object of its operation's class.
 * new Operation('matmul', ...) itself is an object of class Operation, not MatMul (PHP's new cannot give another class): new MatMul(...) or
 * Skein\matmul() give the class; $e->op is Op::MatMul either way.
 */
class Operation extends Expression
{
    public function __construct(string $op, array $operands = [], array $settings = []) {}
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
 * named "<name>#<n>" (or "parameter#<n>"); compute(['<name>' => $t]) and withInputs(['<name>' => ...]) replace a named one.
 */
final class Parameter extends Expression
{
    /** its numbers now (the dtype and shape of the first ones: assign() checks the shape) */
    public \Buffers\Tensor $value;
    /** false: not trained by gradients (batch norm's running statistics, an Rng's counter) */
    public bool $trainable = true;
    /** a Parameter that is not trained: its next value, computed with each training step and written into it after it (batch norm's running statistics) */
    public ?Expression $update = null;

    public function __construct(\Buffers\Tensor $value, ?string $name = null, bool $trainable = true) {}
    /** new numbers of its shape (a ValueError otherwise), converted to its dtype */
    public function assign(\Buffers\Tensor $value): void {}
}

/**
 * Your code on real numbers between the compiled parts (skein_callback in the core): on every compute, $compute gets its operands as
 * Tensors (on the host) and returns a Tensor, or an Expression without holes that is computed at once (its plan cached by its structure;
 * Parameters in it are not trained: a warning). Its holes are named after the Closure's parameters. Its result's dtype and shape default to
 * the first operand's. Gradients stop at a callback ($gradient: not yet supported). A recipe that cannot be saved (save() refuses it).
 */
final class Callback extends Expression
{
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
final class Graph
{
    /**
     * The inputs are found by walking the outputs (every node once, by object identity; deterministic order: first reached, outputs in the
     * given order, operands left to right). With $inputs (a list of Input objects) the order is fixed and the list must match exactly.
     * Two different Input objects with the same name are an error.
     */
    public function __construct(array $outputs, ?array $inputs = null) {}
    /**
     * Computes the named outputs (all of them, in declared order, if none are named) in one plan: shared nodes run once. A call carries only
     * what belongs to the request (its inputs); the engine's settings are the graph's (config()).
     */
    public function compute(array $inputs, string ...$names): array {}
    /**
     * Writes the named outputs ($outputs: name => existing Tensor of the dtype and shape of the output, writable, strided views allowed) instead of returning new tensors; the other outputs
     * are not computed. A destination may alias an input (the update of a parameter or a KV cache in place): the results are those of a computation that finished before anything was written.
     */
    public function computeInto(array $outputs, array $inputs): void {}
    /**
     * A new Graph with inputs substituted by Expressions, Tensors or scalars; its inputs are found again by walking.
     */
    public function withInputs(array $bindings): Graph {}
    /**
     * A new Graph that computes on the named backend, with backend specific options. With the option 'devices' (a list of targets, or target => memory cap: `['ggml:ggml-cuda:0' => '20G',
     * 'ggml:ggml-vulkan:0', 'reference:cpu']`; a target is "<backend>:<device>", or a device of the named backend; '' or 'auto' names none) the graph runs as stages on those targets: see placement().
     * A cap is the device memory the placement may take in total, the backend's own memory included (the profile's workspace_mb, else a default per device kind: 544 MB for CUDA, 480 MB for Vulkan).
     */
    public function withBackend(string $name, array $options = []): Graph {}
    /**
     * Where a graph with the option 'devices' would run: the stages (backend, device, the program steps, the memory of weights, state and activations, the bytes passed on), the estimated time,
     * per input the stage that reads it ('inputs' => [name => ['stage', 'backend', 'device']]: keep a state there and it is updated in place, never moved), the hand-overs of the
     * runs so far (with the bytes between host and device per run), and a readable report. Options of withBackend(): 'placement' (auto | pipeline | single | replicate), 'dimensions' (bounds, default withDimensions()),
     * 'pins' (operation => target), 'profile' (else the profile file), 'workload' (a list of ['<dimension>' => size, ..., 'weight' => w]), 'simulate' (target => ['kind' => 'cuda', 'memory' => '24G',
     * 'backend' => ...]: devices that do not exist, planning only). $inputs give the sizes of unknown dimensions when there are no bounds. A plan that does not fit throws Skein\DoesNotFitException
     * with the breakdown (per device and per stage).
     */
    public function placement(array $inputs = []): array {}
    /**
     * The plans this graph has compiled and run: `['plans' => [['backend', 'outputs' (the names computed), 'operations', 'compile_ms' (the backend's compile),
     * 'plan_cache_hits' (later builds that found the compiled plan), 'runs', 'ms_per_run' (synchronous runs), 'backend_info' (the backend's own: pjrt says whether
     * the executable came from its disk cache)], ...]]`: one plan per set of outputs, and per input shape signature for backends that compile static shapes.
     */
    public function stats(): array {}
    /**
     * The graph's shared settings, changed in place (the one method that changes a Graph): whoever holds the graph configures it, and every call on it,
     * from any fiber, runs under them. $settings: an array, or a Context (its settings of these keys; a reusable bundle): 'batching' ('dynamic' |
     * 'off'), 'max_batch' (rows per coalesced run), 'max_batch_tokens' (tokens per run; 0: no cap), 'priority', 'matmul_precision', 'deterministic',
     * 'fused_kernels', and 'stages' => [stage index or device => ['max_batch' => n, 'max_batch_tokens' => n]] (a pipeline stage's own limits; the
     * plain keys apply to every stage). A null value unsets a key. A change applies from the next batch: calls in flight finish under the old
     * settings; one that needs another plan (a matmul precision) compiles it at its next run. Graphs derived from this one (withBackend(),
     * withInputs() ...) start with a copy of its settings. Returns the resolved settings (with no argument: only that), which config() takes back
     * (record them, pin them later).
     */
    public function config(array|Context|null $settings = null): array {}
    /** this graph under a context: its backend, options, devices and placement (where it sets them), its policy, its waiter */
    public function withContext(Context $context): Graph {}
    /** a copy with metadata (name => value strings): what describes it, e.g. a model's numerics; shown by stats() and placement(), not part of plans */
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
    /**
     * This graph attached to a project (a new Graph; graphs derived from it stay attached): each run takes a lease there, checked against the project's
     * budgets (a run that does not fit throws Skein\DoesNotFitException, which lists every graph that holds memory on that device). $name names it in
     * messages (default: its metadata 'model', else 'graph'); $rank: 'background', 'normal' or 'interactive'. The same as Project::attach().
     */
    public function withProject(Project $project, ?string $name = null, string $rank = 'normal'): Graph {}
    /**
     * The memory of the graph's last run per device ("<backend>:<device>" => [...]): 'weights' (its plans' weights there), 'state' (the tensors bound to
     * the run that live there: KV caches, slot pools), 'working' (activations and the backend's scratch; the plans of a device share it), 'total',
     * 'source' ('plan': what the backend reports for its compiled plans; 'estimate': a placed stage not compiled yet), 'plan_memory' (what the backend
     * reports for its plans there, as placement() and today's estimate count it), 'resident' (false: its weights are not on the device: reside()),
     * 'kept_in_host' (bytes of its weights kept in host memory while they are off the device: not those read again from a file or spilled), and for
     * a placed graph 'estimate' (the placement's own weights, state and activations of its stages there).
     */
    public function memory(): array {}
    /**
     * Where the weights of the graph's compiled plans are: 'host' (copied to host memory, the device memory freed), 'drop' (the device memory freed;
     * weights that are a mapped model file's tensors as they are, are read from it again; the others are kept in host memory), 'spill' (as 'drop', and
     * what would stay in host memory written to the project's spill directory, else the temporary directory) or 'device' (back; the next run does
     * this itself). A project does this by itself to make room (eviction); this is the same by hand. Plans that share the weights (a model's other graphs) follow. Results are bit-identical after a round trip. On the
     * CPU, and on Apple's unified memory where 'host' and device memory are the same RAM, the weights move but the total memory in use does not shrink.
     * A backend that cannot move its weights keeps them (memory() says 'resident').
     */
    public function reside(string $where): void {}
}

/**
 * The devices and memory a set of graphs may use (docs/design/project.md). Graphs are attached with Graph::withProject() or attach(), models with
 * load(). Every run of an attached graph takes a lease on the devices of its plan:
 * - its turn: one run per device at a time, granted by rank ('interactive' before 'normal' before 'background'), then first come. A waiting run
 *   inside a Fiber with a waiter (Skein\set_waiter()) suspends that fiber; the others go on;
 * - its memory, checked against the project's budget there next to what the project's other graphs hold. When it is short, idle models' weights are
 *   moved off the device, a whole model at a time: the lowest rank first, then the cheapest to bring back, then the least recently used. Weights read
 *   from a model file are dropped (read again when needed), others kept in host memory, or written to the spill directory when host memory is full
 *   (an 'overflow' device's budget) or the device shares host memory (Apple). The model's next run brings them back.
 * A run waits up to $leaseTimeout seconds (0: not at all) for its turn or for memory a running graph holds, then throws Skein\DoesNotFitException
 * with every graph that holds memory there, in plain words (its $breakdown: 'device', 'budget', 'needs', 'held' => [['name', 'rank', 'running',
 * 'weights', 'state', 'working'], ...]). A placed graph (withBackend() option 'devices') is placed within the budgets. Graphs that are not attached
 * belong to the default project, which only counts until budgets are set: code without a Project runs as before.
 */
final class Project
{
    /**
     * $devices: target ("ggml:ggml-cuda:0", "cuda:0", "cpu") => ['budget' => '20G', 'fraction' => 0.9, 'reserve' => '2G', 'role' => 'compute' | 'overflow']
     * (all optional): setBudget() for each. $leaseTimeout: seconds a run waits for its turn or memory (0: refused at once). $spill: a directory for
     * weights that have nowhere else to go. $movable: every model's Generators made for one device may be placed over the project's devices (the
     * CPU last), so that the project can arrange them (load(..., devices: 'any') does it for one model); false keeps them where they were made for.
     * $cache: the project's own cache directory (see cacheDir()).
     */
    public function __construct(array $devices = [], float $leaseTimeout = 30.0, ?string $spill = null, bool $movable = false, ?string $cache = null, ?float $holdWindow = null) {}
    /** the hold window (the constructor's $holdWindow): seconds the device is kept for a model after one of its runs, for its next run, against models of its rank or lower; null: automatic (for a model of a higher rank that runs again and again, twice its usual gap, at most 50 ms) */
    public function holdWindow(): ?float {}
    /** sets the hold window (null: automatic). The device is kept for the model that ran there last; the others wait out its window after its last run */
    public function setHoldWindow(?float $seconds): void {}
    /**
     * A project from a folder that save() wrote (docs/design/project.md §7): its devices and budgets, lease timeout, hold window, spill directory,
     * the models it refers to (load() them by name), their ranks, runs per round and devices ('any'). Its cache directory is the folder (device
     * profile, learned speeds, tune.json). On other drivers or devices than it was saved with, those measurements are moved to stale/ and made
     * again; a device that is not here is replaced by one of its family (ggml-cuda), else of its kind (a GPU, the CPU), else left out; explain()
     * says what opening it found.
     */
    public static function open(string $dir): Project {}
    /**
     * The project into a folder ($dir; null: the one it was opened from or saved to): project.json (plain JSON a person can read and commit) and,
     * when the project's cache is elsewhere, its measurements. Models are referred to by path (relative inside the folder); $copyModels: copied
     * into the folder's models/ first. Checkpoints and runs stay with the Trainer. A project with no cache directory keeps its measurements in the
     * folder from then on.
     */
    public function save(?string $dir = null, bool $copyModels = false): void {}
    /** the folder it was opened from or saved to; null: none */
    public function folder(): ?string {}
    /** the models the project refers to (loaded by path, or from its folder): name => ['path' => ..., 'rank' => ..., 'devices' => 'any' (when movable), 'runs_per_round' => ... (when given)] */
    public function models(): array {}
    /** whether the project may place every model's Generators over its devices (the constructor's $movable): models pinned to one device can then be arranged */
    public function movable(): bool {}
    /** the project's own cache directory (the constructor's $cache): the device profile, the placement's learned memory corrections and skein-std's tune.json are read and written there; null: the context's */
    public function cacheDir(): ?string {}
    /** the default project: the one graphs that are not attached belong to */
    public static function default(): Project {}
    /**
     * What the project's graphs may hold on a device together: at most $budget ('20G', '512M', bytes), at most $fraction of its memory, and never its
     * last $reserve; the smallest of those that are given (none: no limit). Two names of one physical device share one budget. $role: 'compute' or
     * 'overflow' (host memory for weights moved off a device: its budget bounds what eviction keeps there; beyond it they go to the spill directory).
     */
    public function setBudget(string $device, ?string $budget = null, ?float $fraction = null, ?string $reserve = null, string $role = 'compute'): void {}
    /**
     * How often the graphs of the model $name run per round of the workflow (30 for a UNet's denoising steps, 1 for the VAE and the text
     * encoder); 0 unsets it. A hint: without one, the project counts the runs of the last 30 seconds. The graphs of the project that are placed
     * over several devices (withBackend('auto', ['devices' => ...])) are arranged together: the model that runs most gets the fast devices'
     * budgets first, the next what is left, and one that does not fit runs on the slower devices (the CPU) instead of moving models on and off
     * between turns. explain() gives the reason per model.
     */
    public function setRunsPerRound(string $name, float $runs): void {}
    /** $graph attached to this project: Graph::withProject() */
    public function attach(Graph $graph, ?string $name = null, string $rank = 'normal'): Graph {}
    /**
     * Skein\models\load($path, ...$options) with the model attached to this project (its config() 'project', 'name' (default: the last part of $path)
     * and 'rank'): every graph it makes runs here. $devices 'any': its Generators made for one device may be placed over the project's devices, so
     * that the project can arrange the model (config() 'devices'); null keeps them on the device they are made for. $rank null: 'normal'. The project
     * refers to the model from then on (models(), save()); $path may be the name of a model it refers to (an opened folder's): its path, rank and
     * devices then.
     */
    public function load(string $path, ?string $name = null, ?string $rank = null, array $options = [], ?string $devices = null): \Skein\models\CausalLM {}
    /**
     * The project as it is: 'devices' (per device its budget, what is 'allowed' and what its graphs hold: 'weights', 'state', 'working', 'total'),
     * 'graphs' (per graph its name, rank, whether it is running, its runs and its memory per device as Graph::memory() gives it), 'leases', 'refused'.
     */
    public function memory(): array {}
    /**
     * The project in plain words: per device its budget and what each model holds there, or where its weights went; the runs waiting now; measured
     * rates of bringing weights back; and the events: what moved off which device, when, why and what bringing it back costs, long waits, refusals.
     */
    public function explain(): string {}
}

/**
 * Transparent async: with a waiter set, a compute() or computeInto() (Graph or Expression) that runs inside a Fiber on a backend that can run asynchronously starts the work as a job and calls
 * $waiter($job->stream); the waiter returns when the stream is readable (it suspends the fiber), then the results are collected and compute() returns normally. Outside a fiber, without a
 * waiter, for runs that are too small to be worth it (withBackend() option async_min_ns, default 200000: the run is timed synchronously the first time) and inside the waiter itself, compute() blocks as it always did.
 * If the waiter throws, the job is cancelled, its native state lives until the work has ended, and the exception propagates. null removes the waiter; it is reset at the end of the request.
 */
function set_waiter(?callable $waiter): void {}
/** the waiter a compute() here would call (null: none, or inside the waiter itself): for code that waits for its own stream the same way (Generator: a free slot) */
function waiter(): ?callable {}

/** Registered backends: name => list of the devices it computes on. */
function backends(): array {}

/** The devices of all loaded backends: list of ['backend' => string, 'name' => string, 'physical_id' => string ("" if unknown; equal for two
 *  names on one physical device), 'memory_bytes' => int (0 if unknown), 'host_accessible' => bool]. A placement target is "backend:name". */
function devices(): array {}

/** The identity of the devices of all loaded backends: a device profile (bin/skein-profile) carries it and is stale when it differs. */
function devices_fingerprint(): string {}

/** Shapes ($shape of reshape(), broadcast_to(), full()) may contain 0-d integer Tensors or Expressions (for example $x->shape[0]): resolved when computing. */
function reshape(\Buffers\Tensor|Expression|int|float|bool $x, array $shape): Expression {}
function permute_dims(\Buffers\Tensor|Expression|int|float|bool $x, array $axes): Expression {}
function broadcast_to(\Buffers\Tensor|Expression|int|float|bool $x, array $shape): Expression {}
function slice(\Buffers\Tensor|Expression|int|float|bool $x, array $ranges): Expression {}
function pad(\Buffers\Tensor|Expression|int|float|bool $x, array $widths, int|float|bool $value = 0): Expression {}
function flip(\Buffers\Tensor|Expression|int|float|bool $x, int|array|null $axis = null): Expression {}
/** $start: the position of the region, one int or 0-d integer Tensor/Expression per axis */
function update_slice(\Buffers\Tensor|Expression|int|float|bool $x, \Buffers\Tensor|Expression|int|float|bool $values, array $start): Expression {}

function neg(\Buffers\Tensor|Expression|int|float|bool $x): Expression {}
function exp(\Buffers\Tensor|Expression|int|float|bool $x): Expression {}
function log(\Buffers\Tensor|Expression|int|float|bool $x): Expression {}
function sqrt(\Buffers\Tensor|Expression|int|float|bool $x): Expression {}
function sin(\Buffers\Tensor|Expression|int|float|bool $x): Expression {}
function reciprocal(\Buffers\Tensor|Expression|int|float|bool $x): Expression {}
/** cos, tanh, erf and sigmoid (1 / (1 + exp(-x))) are defined for real floating point types only. */
function cos(\Buffers\Tensor|Expression|int|float|bool $x): Expression {}
function tanh(\Buffers\Tensor|Expression|int|float|bool $x): Expression {}
function erf(\Buffers\Tensor|Expression|int|float|bool $x): Expression {}
function sigmoid(\Buffers\Tensor|Expression|int|float|bool $x): Expression {}
/** Joins tensors along an existing axis. The dtype is the promotion of all operands; the other dimensions must agree. At least one tensor (no scalars). */
function concat(array $tensors, int $axis = 0): Expression {}

function add(\Buffers\Tensor|Expression|int|float|bool $a, \Buffers\Tensor|Expression|int|float|bool $b): Expression {}
function sub(\Buffers\Tensor|Expression|int|float|bool $a, \Buffers\Tensor|Expression|int|float|bool $b): Expression {}
function mul(\Buffers\Tensor|Expression|int|float|bool $a, \Buffers\Tensor|Expression|int|float|bool $b): Expression {}
/** True division: the result is always floating point (or complex). */
function div(\Buffers\Tensor|Expression|int|float|bool $a, \Buffers\Tensor|Expression|int|float|bool $b): Expression {}
function pow(\Buffers\Tensor|Expression|int|float|bool $a, \Buffers\Tensor|Expression|int|float|bool $b): Expression {}
function maximum(\Buffers\Tensor|Expression|int|float|bool $a, \Buffers\Tensor|Expression|int|float|bool $b): Expression {}
function less(\Buffers\Tensor|Expression|int|float|bool $a, \Buffers\Tensor|Expression|int|float|bool $b): Expression {}
function equal(\Buffers\Tensor|Expression|int|float|bool $a, \Buffers\Tensor|Expression|int|float|bool $b): Expression {}
function floor_divide(\Buffers\Tensor|Expression|int|float|bool $a, \Buffers\Tensor|Expression|int|float|bool $b): Expression {}
/** The result has the sign of the divisor. */
function remainder(\Buffers\Tensor|Expression|int|float|bool $a, \Buffers\Tensor|Expression|int|float|bool $b): Expression {}
function bitwise_and(\Buffers\Tensor|Expression|int|float|bool $a, \Buffers\Tensor|Expression|int|float|bool $b): Expression {}
function bitwise_or(\Buffers\Tensor|Expression|int|float|bool $a, \Buffers\Tensor|Expression|int|float|bool $b): Expression {}
function bitwise_xor(\Buffers\Tensor|Expression|int|float|bool $a, \Buffers\Tensor|Expression|int|float|bool $b): Expression {}
function bitwise_left_shift(\Buffers\Tensor|Expression|int|float|bool $a, \Buffers\Tensor|Expression|int|float|bool $b): Expression {}
function bitwise_right_shift(\Buffers\Tensor|Expression|int|float|bool $a, \Buffers\Tensor|Expression|int|float|bool $b): Expression {}
function where(\Buffers\Tensor|Expression|int|float|bool $cond, \Buffers\Tensor|Expression|int|float|bool $a, \Buffers\Tensor|Expression|int|float|bool $b): Expression {}
function cast(\Buffers\Tensor|Expression|int|float|bool $x, \Buffers\DType $dtype): Expression {}

/** $axis: an int, a list of ints, or null for all axes. Integer and Bool sums accumulate in Int64 (UInt64 for unsigned types). */
function sum(\Buffers\Tensor|Expression|int|float|bool $x, int|array|null $axis = null, bool $keepdims = false): Expression {}
function max(\Buffers\Tensor|Expression|int|float|bool $x, int|array|null $axis = null, bool $keepdims = false): Expression {}
function prod(\Buffers\Tensor|Expression|int|float|bool $x, int|array|null $axis = null, bool $keepdims = false): Expression {}
/**
 * The matrix product (NumPy's matmul: batch axes broadcast, vectors as one row or column). $precision: of a Float32 x Float32 product, PyTorch's
 * levels: 'highest' (Float32), 'high' (TF32 or BFloat16x3: at least TF32's accuracy), 'medium' (BFloat16 inputs, Float32 accumulation); null: the
 * graph's (withBackend option matmul_precision), the context's (set_matmul_precision()), else the default ('medium'). The tolerances: op_schema('matmul').
 */
function matmul(\Buffers\Tensor|Expression|int|float|bool $a, \Buffers\Tensor|Expression|int|float|bool $b, ?string $precision = null): Expression {}
/** The precision of Float32 products for this request's graphs ('medium', 'high', 'highest'; null: the default, 'medium'); see matmul() */
function set_matmul_precision(?string $precision): void {}
function take(\Buffers\Tensor|Expression|int|float|bool $x, \Buffers\Tensor|Expression|int|float|bool $indices, int $axis = 0): Expression {}
function full(array $shape, int|float|bool $value, ?\Buffers\DType $dtype = null): Expression {}
function arange(int|float|\Buffers\Tensor|Expression $start, int|float|\Buffers\Tensor|Expression|null $stop = null, int|float|\Buffers\Tensor|Expression $step = 1, ?\Buffers\DType $dtype = null): Expression {}
function contiguous(\Buffers\Tensor|Expression|int|float|bool $x): Expression {}
/**
 * The $k largest ($largest = false: smallest) elements along $axis, in order, and their positions: [values, indices] (indices Int64). Ties are broken by the lower index, as a stable sort does; a NaN
 * counts as greater than every number (the largest are NaNs first, the smallest end with them). Defined for integer and real floating point tensors; $k must not exceed the size of the axis.
 * Two operations over the same operand: a backend that computes both together (ONNX TopK) shares the work.
 */
function topk(\Buffers\Tensor|Expression|int|float|bool $x, int $k, int $axis = -1, bool $largest = true): array {}

/** $x with $updates added at the positions $indices along $axis (functional; duplicate indices accumulate; negative indices count from the end). $updates has the shape of take($x, $indices, $axis). The gradient of take(). */
function scatter_add(\Buffers\Tensor|Expression|int|float|bool $x, \Buffers\Tensor|Expression|int|float|bool $indices, \Buffers\Tensor|Expression|int|float|bool $updates, int $axis = 0): Expression {}
/** The dimensions of $x as a 1-D Int64 Expression (the rank must be known). */
function shape_of(\Buffers\Tensor|Expression|int|float|bool $x): Expression {}

/*
 * The named operations: each is defined by its decomposition into the primitives above (which the reference backend runs, and every backend
 * that does not claim the operation); a backend that claims one runs a kernel of its own within the operation's numerical contract
 * (Skein\op_schema()). Graph::placement() and the "decomposed" entries of a backend's plan say which ran how; withBackend(..., ['require_kernels' => true])
 * makes a decomposition an error.
 */
/** x * rsqrt(mean(x^2 over the last axis) + eps) * w (offset: 1 + w): statistics in Float32, the result in the dtype of x; castBeforeScale: rounded to that dtype before the weight (Llama) */
function rms_norm(\Buffers\Tensor|Expression $x, \Buffers\Tensor|Expression|null $weight = null, float $eps = 1e-6, bool $offset = false, bool $castBeforeScale = false): Expression {}
/** layer normalisation over the last axis, statistics in Float32 */
function layer_norm(\Buffers\Tensor|Expression $x, \Buffers\Tensor|Expression|null $weight = null, \Buffers\Tensor|Expression|null $bias = null, float $eps = 1e-5): Expression {}
/** softmax along $axis, in Float32 (Float64 for Float64), the result in the dtype of x */
function softmax(\Buffers\Tensor|Expression $x, int $axis = -1): Expression {}
/**
 * the cross-entropy of the logits $input [..., V] against the class indices $target [...] (torch.nn.functional.cross_entropy(input, target)): -log_softmax(input)[target], stable, in
 * Float32 (Float64 for Float64); $reduction 'mean' (a scalar), 'sum' (a scalar) or 'none' (the shape of $target); a target equal to $ignoreIndex (padding)
 * counts 0 and is left out of the mean. A named operation (a backend's kernel: ggml's, for 'mean' of [N, V] without ignoreIndex) whose gradient is cross_entropy_grad
 */
function cross_entropy(\Buffers\Tensor|Expression $input, \Buffers\Tensor|Expression $target, string $reduction = 'mean', ?int $ignoreIndex = null): Expression {}
/** x * sigmoid(x) */
function silu(\Buffers\Tensor|Expression $x): Expression {}
/** 0.5 x (1 + erf(x / sqrt 2)); $approximate: the tanh form */
function gelu(\Buffers\Tensor|Expression $x, bool $approximate = false): Expression {}
/** log(1 + exp(x)) */
function softplus(\Buffers\Tensor|Expression $x): Expression {}
/**
 * $x limited to [$min, $max] (torch.clamp; a null limit: none on that side). NaN stays NaN; an integer $x takes the limits rounded inwards;
 * $min above $max is a ValueError. For limits that are tensors: maximum() and minimum()
 */
function clamp(\Buffers\Tensor|Expression|int|float $x, int|float|null $min = null, int|float|null $max = null): Expression {}
/**
 * rotary position embedding of the first $rotaryDim features (0: all) of x [.., T, D] at integer $positions (broadcastable against x without its last axis, e.g. [T]):
 * frequencies 1 / $theta^(2i / rotaryDim) (Float32), divided by $scaling['freq_factors'] (Float32 [rotaryDim / 2]: Llama 3's rope_freqs, LongRoPE's short or long
 * factors), angles position * frequency, cos and sin times $scaling['attn_factor'] (LongRoPE's magnitude scale, default 1), then rope_tables(): the halves rotated, or
 * the pairs ($interleaved). Kernels may compute the angles themselves within the contract (Skein\op_schema('rope'))
 */
function rope(\Buffers\Tensor|Expression $x, \Buffers\Tensor|Expression $positions, float $theta, int $rotaryDim = 0, bool $interleaved = false, array $scaling = []): Expression {}
/** rotary position embedding with given tables (custom position schemes): x cos + rotate(x) sin over the first $rotaryDim features (0: all), rotate = [-x2, x1] of the halves (or of the pairs, $interleaved); $cos, $sin: $rotaryDim features, broadcastable */
function rope_tables(\Buffers\Tensor|Expression $x, \Buffers\Tensor|Expression $cos, \Buffers\Tensor|Expression $sin, int $rotaryDim = 0, bool $interleaved = false): Expression {}
/** softmax(q k^T * scale, masked) v: q [B, Hq, Tq, D], k [B, Hk, S, D], v [B, Hk, S, Dv] (grouped heads); $masked Bool [Tq, S] or [B, 1, Tq, S], true where a query may NOT look at a key (PyTorch's boolean attn_mask; a padding key: true); scale default 1 / sqrt(D); $causal: query i sees only the keys j <= i + S - Tq (with $masked too: either masks) */
function attention(\Buffers\Tensor|Expression $q, \Buffers\Tensor|Expression $k, \Buffers\Tensor|Expression $v, \Buffers\Tensor|Expression|null $masked = null, ?float $scale = null, bool $causal = false): Expression {}
/**
 * causal attention over a key/value cache [B, Hk, MAX, D] with the new keys and values (q, k, v [B, T, H*D]) written at $position (Int64 [1]): [output [B, T, Hq*D], key cache, value cache];
 * $window > 0: the token at p sees the keys p - $window + 1 .. p only; $cacheLayout "heads" ([B, Hk, MAX, D]) or "positions" ([B, MAX, Hk, D]: a position's keys of all heads together,
 * llama.cpp's): a layout of the state, the same meaning. With $slots (Int64 [B]): the caches are slot pools [S, Hk, MAX, D] (or [S, MAX, Hk, D]), $position is per row (Int64 [B]),
 * and row b reads and writes the cache in slot $slots[b] (distinct slots); the results are the pools
 */
function attention_kv(\Buffers\Tensor|Expression $q, \Buffers\Tensor|Expression $k, \Buffers\Tensor|Expression $v, \Buffers\Tensor|Expression $kCache, \Buffers\Tensor|Expression $vCache, \Buffers\Tensor|Expression $position, int $heads, int $kvHeads, ?float $scale = null, int $window = 0, string $cacheLayout = 'heads', \Buffers\Tensor|Expression|null $slots = null): array {}
/** $pool [S, ...] with row $indices[b] replaced by $rows[b] ([B, ...]) for every b: the state of B sequences written into their slots of a pool (indices distinct, in 0 .. S-1) */
function set_rows(\Buffers\Tensor|Expression $pool, \Buffers\Tensor|Expression $indices, \Buffers\Tensor|Expression $rows): Expression {}
/** the gated delta rule over T tokens: q, k [B, T, Hk, dk], v [B, T, Hv, dv], g (log decay) and beta [B, T, Hv], the state [B, Hv, dk, dv]: [o [B, T, Hv, dv], the new state], Float32 (Float64 when q is); $l2: q and k l2-normalised; scale default 1 / sqrt(dk) */
function gated_delta_rule(\Buffers\Tensor|Expression $q, \Buffers\Tensor|Expression $k, \Buffers\Tensor|Expression $v, \Buffers\Tensor|Expression $g, \Buffers\Tensor|Expression $beta, \Buffers\Tensor|Expression $state, ?float $scale = null, bool $l2 = true): array {}
/**
 * $x itself, laid out over a device mesh for SPMD partitioning: $axes lists, per dimension, the mesh axis it is split along (0, 1, ...) or null (whole on every
 * device). On an input: how the input is split over the devices; inside a graph: a sharding constraint; on an output: how it comes back. The mesh is the
 * backend's (pjrt: the option 'mesh', e.g. '4' or '2x2'); other backends compute $x
 */
function shard(\Buffers\Tensor|Expression $x, array $axes): Expression {}
/**
 * A loop (JAX's lax.scan) as one operation: $outputs is one iteration as expressions of the Inputs $carryParams and $rowParams; its first
 * count($carryParams) values are the next carries, the rest are stacked over the iterations. $init: the first carries; $xs: tensors of
 * [$length, ...] whose row i is the value of the matching row parameter at iteration i. Returns the final carries, then the stacked values
 * ([$length, ...]). The meaning is the unrolled loop; a backend that claims it (pjrt: stablehlo.while) compiles the iteration once. grad()
 * of it is a reverse scan; $checkpoint: activation checkpointing (only the carries kept per iteration, the rest computed again in the backward
 * loop). skein-std's Skein\scan() builds the Inputs from a callable.
 */
function scan_loop(array $outputs, array $carryParams, array $rowParams, array $init, array $xs, int $length, bool $reverse = false, bool $checkpoint = false): array {}
/**
 * A loop while a predicate holds (JAX's lax.while_loop) as one operation: $cond (a 0-d Bool) and $next (the next carries) are expressions of the
 * Inputs $carryParams and of values from outside; $init: the first carries. Returns the final carries. $maxTrips > 0: it also stops after that many
 * iterations, and grad() of it runs the iterations backwards (the loop keeps its carries per iteration, $maxTrips x their size, only for the
 * gradient); -1: unbounded, no gradient. The pjrt backend compiles it (stablehlo.while); elsewhere libskein drives the loop, reading the predicate
 * after each iteration. skein-std's Skein\while_loop() builds the Inputs from callables.
 */
function while_loop_op(Expression $cond, array $next, array $carryParams, array $init, int $maxTrips = -1): array {}
/**
 * One of two branches (JAX's lax.cond): $pred a 0-d Bool; $trueOutputs and $falseOutputs (as many, of the same types) expressions of the Inputs
 * $params and of values from outside; $operands the values of $params. Only the chosen branch runs. Returns the chosen branch's values. grad() of
 * it is a cond of the branches' gradients. skein-std's Skein\cond() builds the Inputs from callables.
 */
function cond_op(Expression $pred, array $trueOutputs, array $falseOutputs, array $params = [], array $operands = []): array {}
/**
 * A function with a gradient of its own (JAX's custom_vjp, torch.autograd.Function): $outputs are expressions of the Inputs $params (and of values
 * from outside, which get no gradient through it); its value at $operands is theirs. $cotangents: one Input per output standing for its gradient;
 * $grads: per parameter its gradient (null: none) as an expression of $params, $outputs and $cotangents. Returns the outputs at $operands; grad()
 * uses $grads instead of differentiating $outputs. skein-std's Skein\custom_vjp() builds the Inputs from callables.
 */
function custom_vjp_op(array $outputs, array $params, array $cotangents, array $grads, array $operands): array {}
/**
 * Random bits: Philox4x32-10 (Random123) of $seed and the counter $offset (ints or 0-d integer Tensors/Expressions: graph inputs, so a
 * training loop moves them without a new plan), UInt32 of $shape; element 4j+i is word i of block $offset+j. The same bits on every
 * backend that runs integer arithmetic (reference, pjrt; not ggml). skein-std's Skein\random_uniform/random_normal and Skein\train\Rng build on it
 */
function philox(\Buffers\Tensor|Expression|int $seed, \Buffers\Tensor|Expression|int $offset, array $shape): Expression {}
/** $x labelled $label (a name for debugging: Graph::withTaps(), Graph::eager()'s callback, findNonFinite()'s module names); returns $x, the same value */
function tap(\Buffers\Tensor|Expression $x, string $label): Expression {}
/**
 * Eager mode (debugging): Graph::compute() and computeInto() run one operation at a time on $backend (default 'reference'; false: off) with the same
 * meaning, and an expression whose inputs have values ($inputs: name => Tensor; without inputs, any) is computed as it is made: echo it, or take
 * ->value(). Returns the previous mode (a backend name, or false). The same code runs compiled when it is off.
 */
function eager(string|bool|null $backend = 'reference', array $inputs = [], array $options = []): string|false {}
/** one AdamW update (torch.optim.AdamW's, no amsgrad) of the parameter $p with the gradient $g and the moments $m, $v at step $t (1, 2, ...): [p, m, v]; a named operation (ggml: its optimizer step kernel). The hyperparameters: floats (attributes: part of the compiled plan) or, all five, 0-d Tensors/Expressions (values of the run: a schedule changes them without a new plan) */
function adamw(\Buffers\Tensor|Expression $p, \Buffers\Tensor|Expression $g, \Buffers\Tensor|Expression $m, \Buffers\Tensor|Expression $v, \Buffers\Tensor|Expression $t, float|\Buffers\Tensor|Expression $lr = 1e-3, float|\Buffers\Tensor|Expression $beta1 = 0.9, float|\Buffers\Tensor|Expression $beta2 = 0.999, float|\Buffers\Tensor|Expression $eps = 1e-8, float|\Buffers\Tensor|Expression $weightDecay = 1e-2): array {}
/** a short causal depthwise convolution over T tokens: x [B, T, C], the state [B, C, K-1], the taps [C, K]: [y [B, T, C] (through silu with $silu), the new state] */
function causal_conv1d(\Buffers\Tensor|Expression $x, \Buffers\Tensor|Expression $state, \Buffers\Tensor|Expression $weight, bool $silu = false): array {}
/**
 * A block-quantised tensor (GGUF's formats, bit for bit: "q4_0", "q4_1", "q5_0", "q8_0", "q4_k", "q5_k", "q6_k"; and ggml's "mxfp4", "nvfp4") over $bytes, a contiguous UInt8 Tensor of its blocks (a view of a
 * mapped GGUF file stays one: nothing is copied). $shape: the logical shape, the last dimension a whole number of blocks (32; 256 for q4_k). Only cast()
 * reads it: the dequantisation, whose values are llama.cpp's (Float32, then rounded to the target). Its dtype is not one of Buffers\DType: $dtype is null.
 */
function quantized(\Buffers\Tensor $bytes, string $format, array $shape): Expression {}
/**
 * The blocks of $x (a host Float32 Tensor, contiguous, its last dimension whole blocks: 32 for "q8_0" and "q5_0", 256 for "q4_k") in a GGUF format: the bytes
 * llama.cpp's quantize_row_q8_0_ref, quantize_row_q5_0_ref and quantize_row_q4_K_ref write (llama-quantize without an importance matrix), bit for bit. A UInt8 Tensor
 * [..., the bytes of a row]; quantized($blocks, $format, $x->shape) reads it back.
 */
function quantize_blocks(\Buffers\Tensor $x, string $format): \Buffers\Tensor {}
/**
 * The blocks of a GGUF format ($blocks: a host UInt8 Tensor, contiguous, the bytes of $shape's elements) as a host Float32 Tensor of $shape: the values
 * cast(quantized($blocks, $format, $shape), DType::Float32) has, without a graph (an embedding table's rows looked up on the host, one token a step).
 */
function dequantize_blocks(\Buffers\Tensor $blocks, string $format, array $shape): \Buffers\Tensor {}
/**
 * x quantised as llama.cpp quantises the activation of its integer products: "q8_1", blocks of 32 along the last axis (whole blocks), d = max|x| / 127
 * (Float16), q = round(x * (1 / d)) half away from zero (quantize_row_q8_1_ref, bit for bit, of x as Float32). Like a quantized() tensor, the result is
 * read by cast() only: cast(quantize($x), DType::Float32) is q * d. Kernels that multiply it by a block-quantised weight with integer dot products
 * (ggml-cuda's MMVQ, ggml-cpu's vec_dot; on ggml the quantisation itself is the device's quantiser) may round a q the other way where x / d is within a few ulps of a half-integer (their division or
 * reciprocal rounds differently), and sum in their own order: relative 1e-3 of the largest result.
 */
function quantize(\Buffers\Tensor|Expression $x, string $format = 'q8_1'): Expression {}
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
/** x [.., K] times the transpose of a 4-bit block-quantised weight: B UInt4 [N, K], scales [N, K/block], zero points UInt4 [N, K/block] or null (8) */
function matmul_nbits(\Buffers\Tensor|Expression $x, \Buffers\Tensor|Expression $b, \Buffers\Tensor|Expression $scales, \Buffers\Tensor|Expression|null $zeros, int $n, int $k, int $blockSize = 32): Expression {}

/**
 * The settings of graphs and runs as one immutable value: with*() return a copy; nothing is ambient or scoped. A graph carries one
 * (Graph::withContext()), Graph::config() takes one as a bundle of settings, and setDefault() sets what the others fall back to. A call
 * (compute()) carries no settings: they are the graph's, shared by every caller.
 * Resolution: a product's own precision > the graph's configured settings > its own (withContext(), withBackend() options) > the default > what the priority implies.
 *
 * priority: 'fastest' (the default), 'balanced', 'accurate': a soft choice among defined meanings, resolved per backend and device, which may change
 * in later versions as faster methods with stated contracts appear. Today: matmul precision 'medium' / 'high' / 'highest'; fused kernels with a
 * tolerance contract (cuDNN's and ggml's fused attention) allowed under fastest and balanced; deterministic only under accurate.
 * The RESOLVED settings are in Graph::stats() ("policy" of each plan); Context::fromResolved() pins them exactly.
 */
final class Context
{
    public function __construct(?string $priority = null, ?string $matmulPrecision = null, ?bool $deterministic = null, ?bool $fusedKernels = null,
        ?bool $requireKernels = null, ?string $backend = null, array $options = [], ?array $devices = null, ?string $placement = null, ?callable $waiter = null) {}
    public function withPriority(?string $priority): Context {}
    public function withMatmulPrecision(?string $precision): Context {}
    public function withDeterministic(?bool $value): Context {}
    public function withFusedKernels(?bool $value): Context {}
    public function withRequireKernels(?bool $value): Context {}
    public function withBackend(?string $name, array $options = []): Context {}
    public function withDevices(?array $devices, ?string $placement = null): Context {}
    public function withWaiter(?callable $waiter): Context {}
    /** dynamic batching: 'dynamic' (the default) or 'off'; rows per coalesced run (max_batch, default 8); tokens per coalesced run (max_batch_tokens: the rows times
     *  their sequence length, 0 no cap; a Generator with slots sets it from the device's free memory) */
    public function withBatching(?string $batching = null, ?int $maxBatch = null, ?int $maxBatchTokens = null): Context {}
    /** the settings that are set (keys priority, matmul_precision, deterministic, fused_kernels, require_kernels, backend, options, devices, placement) */
    public function toArray(): array {}
    public static function default(): Context {}
    /** the default (null: none); the policy keys become the libskein context's options, the waiter the default waiter, the backend the default backend */
    public static function setDefault(?Context $context): void {}
    /** a context that pins resolved settings exactly: a plan's "policy" from Graph::stats(), or what a Checkpoint recorded */
    public static function fromResolved(array $resolved): Context {}
}
