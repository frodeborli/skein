<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\models;

use Buffers\{Buffer, DType, Tensor};
use Skein\{Cast, Contiguous, Full, Graph, Input, Reshape, SetRows};

/**
 * Runs a model over one graph, CausalLM::decoder(): the prompt goes through it a chunk at a time, then one token at a time. It owns the state tensors (key/value caches,
 * recurrent states) and the fixed input tensors, and writes every run's new state over the old one with computeInto() (no allocation per token). On a device (ggml) the
 * states and the small inputs live in its memory, and only the next token id (or the K candidates, or the logits) comes back.
 *
 * Options: backend ('ggml' by default when the plugin is there, else 'reference'; 'pjrt'), device ('ggml-cuda:0', 'ggml-vulkan:0': by default the one libskein picks, default_device(): a GPU, the one with the most free memory), embedInGraph (deprecated since round 68:
 * false makes the Generator look the embedding rows up itself and give the graph `embeds`; libskein's lookup-table rule keeps every table the graph only looks
 * rows up in, block-quantised ones too, in host memory without it, with the same tokens. It still works, with an E_USER_DEPRECATED notice), sampleK (K > 0: the graph also picks the K highest logits on the device, and greedy and sampled decoding both use them: only K numbers
 * and K token ids come back per token; sampling is then limited to the K most likely tokens), prefillChunk (the tokens of the prompt per run, default 512 (slot pools of a model with a padded form: 1,024), at most maxLen and
 * what the placement says a run's activations may take next to the weights and the cache: memory(); 1 feeds the prompt token by token, which is never the default), pauseMs (slot pools: the longest, in ms, that
 * a prompt's piece may hold the sequences that decode: the piece's size is the largest whose measured pass is within it; default 0, no limit: the chunk always. A
 * target trades throughput for the decoding streams' inter-token gaps: on Qwen3.8-27B AWQ at 16 requests 300 ms cost 28% of the tokens a second, issue #7), prewarm (slot pools: false
 * turns prewarm() off), threads, and
 * any other backend option (Project::add()'s options).
 * Chunks and steps run the same graph, so its weights are on the device once. A backend that compiles per shape (pjrt) sees few sizes:
 * the chunk, then the rest of the prompt in powers of two, then 1.
 *
 * Slot pools (the model's setting slots: N, or 'auto': as many as fit in the device's memory next to the weights: CausalLM::__construct()): the generator serves N sequences at once. The states
 * are pools of N slots (CausalLM::decoder()'s batch form); each generate() takes a free slot before its first run and holds it until its last token, first
 * come first served: when every slot is taken, the generate() waits (inside a Fiber, through the waiter, Skein\waiter()) until one is free. The runs of
 * concurrent generate() calls in fibers coalesce into batches (dynamic batching, up to the model's maxBatch rows a run: CausalLM::__construct()). A generator without fibers
 * runs its sequences one after another. step(), feed() and reset() are for the one sequence of a generator without slots.
 * (compiler round 4, item 0) Slot pools of a model with a padded form (CausalLM::padded(): Llama, Qwen3.5, Qwen4Exp) on one device: the prompt in chunks
 * of 1,024 tokens by default (prefillChunk; at most max_batch_tokens), its last piece padded to the smallest compiled size at or above it (padTo()).
 * The chunk's size is compiled when the Generator is made, prewarm() compiles its halves down to 2 in idle time, and a prompt of a new length then
 * compiles nothing. stats()['pieces']: the sizes compiled, the list kept, the time compiling them, their measured passes, their plans and dynamic batching.
 *
 * @property-read int $position the tokens of the one sequence so far (step(), feed())
 * @property-read int $chunk the prompt's tokens per run
 * @property-read int $rounds rounds after the prompt (drafts: acceptance = accepted / (rounds * k))
 * @property-read int $accepted the drafts those rounds accepted
 * @property-read int $slots slot pools: the number of slots (0: none)
 * @property-read int $admitted slot pools: the sequences that took a slot
 * @property-read int $prepared (ternary round 10) slot pools: the decode steps' prepared calls made (Project::prepare()); a sequence's steps reuse them
 * @property-read int $deviceSteps (round 96) slot pools: the decode steps queued on the device by a sequence generating alone (the device-resident loop)
 * @property-read int $maxBatchTokens slot pools: the tokens of a coalesced run at most (0: no cap)
 * @property-read int $prewarmPlans (issue #7) the plans prewarm() has prepared
 * @property-read float $pauseMs (issue #7) slot pools: the pause target of a prompt's piece while others decode, in ms (option pauseMs; 0: no limit)
 * @property-read float $pieceCompileMs (compiler round 4, item 0) the time compileSize() took, in ms: the sizes of prompt pieces compiled ahead
 */
final class Generator
{
    /** the counters above, read-only outside the class (the properties are private: written only here) */
    private const READABLE = ['position', 'chunk', 'rounds', 'accepted', 'slots', 'admitted', 'maxBatchTokens', 'deviceSteps', 'prepared', 'prewarmPlans', 'pauseMs', 'pieceCompileMs'];

    public function __get(string $name): int|float
    {
        return in_array($name, self::READABLE, true) ? $this->$name : throw new \Error('Undefined property: ' . self::class . '::$' . $name);
    }

    public function __isset(string $name): bool
    {
        return in_array($name, self::READABLE, true);
    }

    private int $position = 0;
    private Graph $graph;
    private ?array $state = null;
    /** the states a run writes to (null: over the ones it reads); a second set whose roles swap every step */
    private ?array $spare = null;
    private Tensor $tokenT;
    private Tensor $positionT;
    private ?Tensor $embedsT = null;
    private Tensor $nextT;
    private ?Tensor $logitsT = null;
    private int $sampleK = 0;
    private ?Tensor $topV = null;
    private ?Tensor $topI = null;
    private ?object $device = null;
    /** the device of the small inputs and outputs (token, position, next token, the top candidates): host memory (null). The run uploads them
     * and writes its small results there with the run's one wait (round 84: on the device, each was a copy of its own that waited for the device,
     * and the position read back to build the attention mask: ten copies a decode step, each with a synchronize). A model in a project: also so
     * that a write does not wait, blocking every fiber, for the run in flight there */
    private ?object $io = null;
    private ?Graph $zeroGraph = null;
    /** runs after which a placement's plan is checked for the devices of the states */
    private int $settle = 0;
    private bool $embedInGraph;
    private ?Graph $embedGraph = null;
    /** the prompt goes through decoder() this many tokens at a time (the remainder in runs of piece()'s sizes) */
    private int $chunk = 512;
    /**
     * (ternary round 12, issue #7) a prompt's remainder after its whole chunks runs as a multiple of this many tokens and the rest (fewer than
     * PIECE): a run's length is one of at most chunk / PIECE + PIECE - 1 sizes, each compiled once, not one plan per prompt length (a server sees
     * a new length almost every request: 200 requests of 50 to 2000 tokens at 16 sequences made 168 plans of the 27B by their exact lengths, 64
     * so; runs/ternary/round12.md). One run more at most (powers of two: up to ten runs a prompt, each a decode step's turn while others decode)
     */
    private const PIECE = 64;
    /**
     * (compiler round 4, item 0) A model with a padded form (CausalLM::padded()) in slot pools on one device runs a prompt's pieces through that graph:
     * a prompt goes in chunks of C tokens (the chunk: 1,024 by default, at most max_batch_tokens), and its last piece of n tokens is padded to the
     * smallest compiled size at or above n (pieceSize()). C is compiled when the Generator is made; C/2, C/4 ... 2 are then queued on libskein's
     * compile thread (Project::compileInBackground(), compiler 4 item ii), largest first, each used as soon as it is there (a piece of 1 token is
     * the decode step's): no fiber or loop of the application's is needed, and the thread serves requests meanwhile. prewarm() waits for them. So a prompt of a new length compiles nothing, and
     * the plans are about log2(C) of them, not one per length. Decode steps keep decoder()'s graph: no mask in them.
     * Optionally pruned by real passes: a size whose pass alone measures no faster than the next larger one's is dropped, with every size below it
     * (prunedSizes()); the list kept is saved per program, device and build in skein-std's cache dir, and a later Generator compiles that list.
     */
    private ?Graph $pgraph = null;
    /** (issue #31) skein-std's cache directory when the Generator was made: the list of piece sizes is read from it then and written to it later
     * (prunedSizes() after timed passes), also when the environment changed since (a server that sets SKEIN_STD_CACHE_DIR around a model's load) */
    private string $cacheDir;
    /** the step graph the padded graph was made beside (made again with it); the padded graph initSlots() made for its model and slots (used once) */
    private ?Graph $pgraphOf = null;
    private ?array $padMade = null;
    /** the sizes of the list, largest first (pieceOrder(), or the list saved); the chunk they were planned for */
    private array $pieceList = [];
    private int $pieceListFor = 0;
    /** the sizes compiled (padded pieces run only on these and the chunk) */
    private array $pieceSizes = [];
    /** per size: its passes alone (no other sequence active), the least time of those after its first, and that time once three were timed, in ms */
    private array $pieceRuns = [];
    private array $pieceBest = [];
    private array $pieceMs = [];
    private float $pieceCompileMs = 0.0;
    /** (compiler 4, item ii) size => Skein\Compiling: the sizes queued on the compile thread and not landed yet (landSizes()); freed (so cancelled) with the Generator */
    private array $pieceQueued = [];
    private int $cacheLen;   /* the positions the caches hold: maxLen, on ggml from 256 on rounded up to a multiple of 256 */
    /** the backend compiles per shape (pjrt): T only from a few sizes (the chunk, powers of two, 1) */
    private bool $bucketed = false;
    /** per T > 1: the tokens (or embeds) tensor of that size at a fixed address */
    private array $tokensBy = [];
    private array $embedsBy = [];

    public readonly CausalLM $model;

    /** the model as it was given: its settings (CausalLM::__construct(): its runtime) are the generator's */
    private CausalLM $source;
    /** the version of the model's settings last applied, the graph settings applied then, the generator's own defaults (max_batch_tokens with slots) */
    private int $seen = -1;
    private array $applied = [];
    private array $defaults = [];
    /** its devices for the tuning of the model (CausalLM::tuned()): target ("backend:name") => the stage selector of settings() */
    private array $tuneAt = [];
    /** (round 99) a deterministic Generator's tuning conclusions, fixed at its first batch (null: not deterministic, or not yet) */
    private ?array $tunedFrozen = null;
    /** the numerics the step graph was made with (exact: without activation quantisations; otherwise with them, the graph's setting resolving them per device) */
    private string $builtNumerics = '';
    /** makes the step graph of a model (for numerics the tuning changes), and where it runs (Project::add()'s backend and options) */
    private ?\Closure $build = null;   // (round 100) static, given the Generator: a closure holding $this was a reference cycle that kept the model's device memory until PHP's collector ran
    private array $where = [];

    /** the project the model runs in (its runtime: CausalLM::project()) */
    private \Skein\Project $project;

    /**
     * the step graph of $model made by $make, added to the model's project on $backend with $opts under the model's settings (kept to make it again
     * when the numerics change)
     */
    private function made(\Closure $make, string $backend, array $opts): Graph
    {
        $this->build = $make;
        $this->where = ['backend' => $backend, 'options' => $backend === 'reference' ? [] : $opts];
        $this->builtNumerics = $this->model->numerics;
        $this->seen = -1;
        $this->applied = [];
        return $this->model->addTo($make($this->model, $this), $this->where);
    }

    /** Project::add()'s named arguments of settings as libskein names them (max_batch => maxBatch ...) */
    private static function addArgs(array $set): array
    {
        $r = [];
        foreach ($set as $k => $v) if ($v !== null) $r[lcfirst(str_replace('_', '', ucwords($k, '_')))] = $v;
        return $r;
    }

    /** the model's graph settings (Project::add()'s names) as libskein names them */
    private static function snake(array $set): array
    {
        $r = [];
        foreach ($set as $k => $v) $r[strtolower(preg_replace('/[A-Z]/', '_$0', $k))] = $v;
        return $r;
    }

    /** the model's settings applied to the step graph when they changed (from the next batch): graph settings, numerics, slots */
    private function sync(): void
    {
        if ($this->source->settingsVersion() === $this->seen) return;
        $this->seen = $this->source->settingsVersion();
        $num = $this->source->numerics;
        if (($num === 'exact') !== ($this->builtNumerics === 'exact') && $this->build !== null) {   // to or from exact: another step graph (the states stay)
            $m = $this->source->withNumerics($num);
            $this->model = $m->withStateDtype($this->model->stateDtype());   // (the states stay: their dtype too)
            $this->graph = $this->made($this->build, $this->where['backend'], $this->where['options']); $this->frontless = null;
            $this->seen = $this->source->settingsVersion();
        }
        $user = self::snake($this->source->graphSettings());
        $tuned = [];   // the tuning's conclusions per device, under what the model sets: a device's numerics when the model's are 'auto', its max_batch
        // (round 99) deterministic: the conclusions as they were at the first batch, never switched by a later autoTune() (a recorded plan holds them)
        if ($this->tunedFrozen !== null) $tuned = $this->tunedFrozen;
        else foreach ($this->tuneAt as $t => $sel) {
            $c = $this->source->tuned()[$t] ?? null;
            if (!$c) continue;
            if ($num === 'auto' && $c['kernel'] !== 'mixed' && $this->source->setting('numerics') === null && !isset($user['stages'][$sel]['numerics'])) $tuned['stages'][$sel]['numerics'] = $c['kernel'];   // ('mixed': what 'auto' is under prefer 'speed')
            if (!isset($user['max_batch']) && !isset($user['stages'][$sel]['max_batch'])) $tuned['stages'][$sel]['max_batch'] = $c['max_batch'];
        }
        if ($this->tunedFrozen === null && ($this->project->settings($this->graph)['deterministic']['value'] ?? false) === true) $this->tunedFrozen = $tuned;
        $want = array_replace_recursive($this->defaults, $tuned, $user, ['numerics' => $num]);
        $set = $want;
        foreach ($this->applied as $k => $v) {   // what is no longer set is unset
            if ($k === 'stages') {
                foreach ($v as $sel => $st) foreach ($st as $sk => $_) if (!isset($want['stages'][$sel][$sk])) $set['stages'][$sel][$sk] = null;
            } elseif (!array_key_exists($k, $want)) {
                $set[$k] = null;
            }
        }
        if ($set && ($args = self::addArgs($set))) {
            $this->project->add($this->graph, ...$args);
            foreach ([$this->mgraph, $this->ograph, $this->pgraph, $this->fgraph] as $side) if ($side) $this->project->add($side, ...$args);   // (widen round 3: the graphs of image prompts too; compiler round 4: of padded pieces)
        }
        $this->applied = $want;
        if ($this->slots > 0) $this->syncChunk();
    }

    /**
     * The model's runtime is the generator's: its project runs the step graph, under the model's settings (CausalLM::__construct(): name, rank,
     * slots, batching, max_batch, prefer, matmul precision ...). A GGUF model's numerics "auto" resolve per device, each pipeline stage for its own
     * (settings()['stages']).
     */
    public function __construct(CausalLM $model, public readonly int $maxLen = 2048, array $options = [])
    {
        if (isset($options['slots'])) {
            throw new \InvalidArgumentException("slots is a setting of the model: Skein\\models\\load(..., slots: n), Project::load(..., options: ['slots' => n])");
        }
        $this->cacheDir = \Skein\safetensors\Weights::cacheDir();
        $this->source = $model;
        $this->project = $model->project();
        if (!isset($options['_trial'])) $options = $this->measuredPlacement($model, $maxLen, $options);
        // (cleanup 9) where the caller named no backend (and device): the one libskein picks (Skein\devices() 'preferred': the default project's), so that the
        // states live on the device the core picked; the reference backend where it picks none
        $pref = null;
        if (!isset($options['backend'])) foreach (\Skein\devices() as $d) if ($d['preferred']) { $pref = $d; break; }
        $backend = $options['backend'] ?? ($pref['backend'] ?? 'reference');
        $dev0 = $options['device'] ?? (($pref['backend'] ?? null) === $backend ? $pref['name'] : default_device($backend));   // (cleanup 8b: the device libskein picks for the backend, not the plugin's first)
        // (round 89) on ggml a context of 256 positions or more is held in caches of a multiple of 256 (maxLen still bounds the sequence): ggml's
        // flash attention takes its fast paths only for a key length that is a multiple of its 256-key stride (llama.cpp pads its context the same
        // way). Qwen3.5-0.8B at 32 sequences, maxLen 264: 2,671 tok/s; caches of 512: 2,802; of 256: 2,871. Shorter contexts stay as asked (their
        // caches would grow by more than their size)
        $this->cacheLen = $maxLen >= 256 && ($backend === 'ggml' || ($backend === 'auto' && isset(\Skein\backends()['ggml']))) ? intdiv($maxLen + 255, 256) * 256 : $maxLen;
        if ($backend === 'ggml' && !isset($options['devices']) && ($p = $model->setting('project')) !== null && ($model->setting('devices') === 'any' || $p->movable())) {
            // a model the project may move: placed over its device and the project's other devices (the CPU last), so that the project can arrange it
            $one = 'ggml:' . ($dev0 ?? 'ggml-cpu:0');
            $devs = [$one];
            foreach ($p->memory()['devices'] as $d) if (str_starts_with($d['target'], 'ggml:') && !in_array($d['target'], $devs, true) && $d['target'] !== 'ggml:ggml-cpu:0') $devs[] = $d['target'];
            if (in_array('ggml-cpu:0', \Skein\backends()['ggml'] ?? [], true) && $one !== 'ggml:ggml-cpu:0') $devs[] = 'ggml:ggml-cpu:0';
            if (count($devs) > 1) {
                unset($options['device']);
                $options['devices'] = $devs;
                $options['backend'] = $backend = 'auto';
            }
        }
        if (isset($options['devices'])) foreach (array_keys($options['devices']) as $t) $this->tuneAt[$t] = explode(':', $t, 2)[1] ?? $t;
        else $this->tuneAt[$backend . ':' . ($dev0 ?? (\Skein\backends()[$backend][0] ?? 'cpu'))] = $options['device'] ?? '0';
        // (round 93; cleanup 8d) the recurrent states in Float16 where the model's numerics resolve to other than 'exact' on the device they live on
        // (read into Float32, advanced in Float32, stored rounded: vLLM's choice; half the state's memory traffic, about 0.8 ms of a 27B step at 8
        // rows): CausalLM::stateDtypeFor(). It was Float16 for slot pools on ggml-cuda only, and the option gdn_state chose
        if (isset($options['gdn_state'])) throw new \ValueError("The Generator option gdn_state is gone: the recurrent states' dtype follows the model's numerics (CausalLM::stateDtypeFor(); 'exact' keeps Float32)");
        $stateAt = isset($options['devices']) ? (is_int(array_key_first($options['devices'])) ? $options['devices'][0] : array_key_first($options['devices'])) : ($dev0 !== null ? "$backend:$dev0" : null);
        // One sequence without slots stays Float32: ggml's path casts its state at every step there (measured, cleanup 8d, Qwen3.5-0.8B BF16 on black,
        // one sequence, 128 tokens, median of 5: ggml-cuda 366.7 tok/s Float32 against 339.1 Float16, ggml-cpu 19.0 against 17.9; with 2 slots
        // 325.3 against 324.4 and 18.6 against 18.5)
        // An explicit withStateDtype() is kept, Float32 too: the user's choice beats the default, as PyTorch keeps a dtype it is given
        if ($stateAt !== null && $model->setting('slots') !== null && !$model->stateDtypeChosen()) $model = $model->withStateDtype($model->stateDtypeFor($stateAt));
        $this->model = $model;
        $this->embedInGraph = $options['embedInGraph'] ?? true;
        if (!$this->embedInGraph) {
            trigger_error("The Generator option embedInGraph is deprecated: a table the step graph only looks rows up in stays in host memory without it (libskein's lookup-table rule, block-quantised tables included); leave it out", E_USER_DEPRECATED);
        }
        if ($backend === 'ggml' || $backend === 'pjrt') {   // the states live on its device (round 84, pjrt: in host memory, about 22 MB went up and down at every step of Qwen3.5-0.8B)
            $this->device = self::deviceOf($backend, $dev0 ?? (\Skein\backends()[$backend][0] ?? throw new \RuntimeException("The $backend plugin has no device")));
        }
        $opts = array_diff_key($options, ['backend' => 1, 'embedInGraph' => 1, 'prefillChunk' => 1, 'sampleK' => 1, 'mtp' => 1, 'mtpDraft' => 1, 'pauseMs' => 1, 'prewarm' => 1, '_trial' => 1, '_trial_rates' => 1]);
        if (($backend === 'ggml' || $backend === 'pjrt') && !isset($opts['devices'])) $opts['device'] = $this->device->name;   // (the device the states are on: the graph's too)
        if ($backend === 'ggml' && !isset($opts['mmq_from']) && ($mf = $model->tuned()[array_key_first($this->tuneAt)]['mmq_from'] ?? [])) {   // (the tuning's kernel choice: plan options)
            $opts['mmq_from'] = implode(',', array_map(fn($t, $b) => Tune::ggmlType($t) . ":$b", array_keys($mf), $mf));
        }
        if ($backend === 'ggml' && !isset($opts['q4k_mma_rows']) && ($mr = $model->tuned()[array_key_first($this->tuneAt)]['q4k_mma_rows'] ?? null)) $opts['q4k_mma_rows'] = $mr;
        $this->sampleK = (int)($options['sampleK'] ?? 0);
        $this->chunkAsked = (int)($options['prefillChunk'] ?? 512);
        $this->pauseMs = (float)($options['pauseMs'] ?? $this->pauseMs);
        $this->prewarmOn = (bool)($options['prewarm'] ?? true);
        $this->chunk = max(1, min($maxLen, $this->chunkAsked));
        if (($k = (int)($options['mtp'] ?? 0)) > 0) {
            $d = $options['mtpDraft'] ?? 'q4_k';
            if (!in_array($d, ['q4_k', 'q8_0', 'dense'], true)) throw new \ValueError("The option mtpDraft is 'q4_k', 'q8_0' or 'dense', not '$d'");
            $this->mtpDraft = $d === 'dense' ? null : $d;
            $this->initSpeculative($k, $backend, $opts);
            return;
        }
        if (($slots = $model->setting('slots')) !== null) {
            $this->slotsMade($slots, $backend, $opts, isset($options['prefillChunk']));
            return;
        }
        $stateDev = [];   // per state: the device it lives on (null: host memory)
        if (isset($opts['devices'])) {
            // placement: every state lives on the device of the stage that reads it and is updated in place there (no state crosses between host and device per step)
            $this->graph = $this->made(static fn(CausalLM $m, self $g) => $m->decoder($g->cacheLen, $g->embedInGraph, $g->sampleK), $options['backend'] ?? 'auto', $opts);
            // the plan for the tensors the runs will take (only their sizes count: views of one buffer as large as the largest state)
            $spec = $model->stateSpec($this->cacheLen);
            $buf = new Buffer(max(array_map(fn(array $s) => max(1, (int)array_product($s[1])) * $s[0]->byteSize(), $spec)));
            $planInputs = ['position' => self::scalar(0)] + array_map(fn(array $s) => $buf->view($s[0], $s[1]), $spec) + ($this->embedInGraph ? ['tokens' => self::scalar(0)] : []);
            unset($buf);
            $plan = $this->project->placement($this->graph, $planInputs);
            $at = fn(array $i) => self::deviceOf($i['backend'], $i['device']);
            foreach (array_keys($model->newState(1)) as $k) {
                $stateDev[$k] = isset($plan['inputs'][$k]) ? $at($plan['inputs'][$k]) : null;
            }
            $one = count($plan['stages']) === 1 ? $at($plan['stages'][0]) : null;
            $this->device = $one;   // the small inputs and outputs: on the device of a one-stage plan, else in host memory
        } else {
            // (compiler round 4) its tokens bounded by the prompt's chunk: libskein plans it once for every count up to that (a plan at the bound), not per length
            $this->seqBound = max(1, min($maxLen, (int)($options['prefillChunk'] ?? 512)));
            $this->graph = $this->made(static fn(CausalLM $m, self $g) => $m->decoder($g->cacheLen, $g->embedInGraph, $g->sampleK)->withDimensions(['seq' => $g->seqBound]), $backend, $opts);
        }
        foreach (array_keys($model->stateSpec($this->cacheLen)) as $k) {
            $stateDev[$k] = array_key_exists($k, $stateDev) ? $stateDev[$k] : $this->device;
        }
        $this->state = $model->newState($this->cacheLen, null, $stateDev);   // (each made where it lives: CausalLM::newState())
        $this->io = null;
        $dev = fn(Tensor $t) => $this->io ? $t->to($this->io) : $t;
        $this->tokenT = self::scalar(0);   // (host memory: a table only looked up in stays there, and libskein looks the rows up on the host before the run; a table on the device gets the 8 bytes uploaded with the run)
        $this->positionT = $dev(self::scalar(0));
        $this->nextT = $dev(self::scalar(0));
        if ($this->sampleK > 0) {
            $this->topV = $dev((new Buffer(4 * $this->sampleK))->view(DType::Float32, [1, $this->sampleK]));
            $this->topI = $dev((new Buffer(8 * $this->sampleK))->view(DType::Int64, [1, $this->sampleK]));
        }
        if (!$this->embedInGraph) {
            $h = $model->hiddenSize();
            $this->embedsT = $dev((new Buffer($h * $model->dtype->byteSize()))->view($model->dtype, [1, 1, $h]));
        }
        // (cleanup 5) a prompt's chunk at most what the devices hold of a run's activations next to the weights and the cache (sizing(): the placement's
        // figures, at the plan; before, a chunk that did not fit was halved when its run failed)
        $this->sizing = $this->sizing(null, $backend, $opts);
        $this->chunk = max(1, min($maxLen, (int)($options['prefillChunk'] ?? 512), $this->sizing['max_batch_tokens']));
        $this->bucketed = $backend === 'pjrt';
        $this->settle = isset($opts['devices']) ? 3 : 0;
    }

    /** the Buffers\Device of a placement target's device (null: host memory) */
    private static function deviceOf(string $backend, string $device): ?object
    {
        if ($backend === 'ggml') {
            return new \Skein\ggml\Device($device);
        }
        if ($backend === 'pjrt') {
            return new \Skein\pjrt\Device($device);
        }
        if ($backend === 'node') {   // (archs round 6) another machine's device: its states stay there (a null here shipped them to the node and back every step: 0.1 tok/s)
            return new \Skein\node\Device($device);
        }
        return null;
    }

    /** speculative decoding with the model's multi-token-prediction head: the round graph of Qwen3_5::speculative() and its tensors (greedy only) */
    private int $mtpK = 0;
    /** the option mtpDraft: the block format of the MTP layer's weights ('q4_k', the default; 'q8_0'; 'dense': as the checkpoint has them) */
    private ?string $mtpDraft = 'q4_k';
    private ?Tensor $fixedT = null;
    private ?Tensor $pmT = null;
    private ?int $fixedNow = null;
    private ?Tensor $nextTokensT = null;
    private ?Tensor $nextPositionT = null;
    /** rounds after the prompt, and the drafts they accepted (acceptance = accepted / (rounds * k)) */
    private int $rounds = 0;
    private int $accepted = 0;

    private function initSpeculative(int $k, string $backend, array $opts): void
    {
        if (!$this->model instanceof Qwen3_5 || !$this->model->hasMtp()) {
            throw new \InvalidArgumentException('The option mtp needs a model with a multi-token-prediction head (Qwen3.5 checkpoints with mtp.*)');
        }
        $this->mtpK = $k;
        $this->embedInGraph = true;
        $this->graph = $this->made(static fn(CausalLM $m, self $g) => $m->speculative($g->cacheLen, $k, $g->mtpDraft), $backend, $opts);
        $spec = $this->model->speculativeStateSpec($this->cacheLen);
        $dev = fn(Tensor $t) => $this->device ? $t->to($this->device) : $t;
        $this->state = $this->model->newState($this->cacheLen, $spec, array_fill_keys(array_keys($spec), $this->device));
        $this->tokenT = $dev(self::scalar(0, $k + 1));
        $this->positionT = $dev(self::scalar(0));
        $this->fixedT = $dev(self::scalar(0));
        $this->pmT = $dev(self::scalar(0, $k + 2));
        $this->nextTokensT = $dev(self::scalar(0, $k + 1));
        $this->nextPositionT = $dev(self::scalar(0));
        $this->nextT = $this->nextPositionT;
    }

    /** one round: $tokens (k + 1 ids) or the next.tokens of the last round, $fixed as in Qwen3_5::speculative(). @return array{list<int>, int} p and m */
    private function round(?array $tokens, int $fixed): array
    {
        $this->sync();
        $k = $this->mtpK;
        if ($this->position + $k + 1 > $this->maxLen) {
            throw new \OverflowException("The context of {$this->maxLen} tokens is full: reset() the Generator, or make it with a larger maxLen (its second argument)");
        }
        if ($tokens !== null) {
            $this->put($this->tokenT, Buffer::fromString(pack('q*', ...$tokens))->view(DType::Int64, [$k + 1]));
            $this->put($this->positionT, self::scalar($this->position));
        } else {   // the tokens and the position of this round are what the last one computed: device to device, no upload
            \Skein\copy_into($this->tokenT, $this->nextTokensT);
            \Skein\copy_into($this->positionT, $this->nextPositionT);
        }
        if ($this->fixedNow !== $fixed) {
            $this->put($this->fixedT, self::scalar($fixed));
            $this->fixedNow = $fixed;
        }
        $into = ['pm' => $this->pmT, 'next.tokens' => $this->nextTokensT, 'next.position' => $this->nextPositionT];
        foreach (($this->spare ?? $this->state) as $name => $t) {
            $into["out.$name"] = $t;
        }
        $this->project->computeInto($this->graph, $into, ['tokens' => $this->tokenT, 'position' => $this->positionT, 'fixed' => $this->fixedT] + $this->state);
        if ($this->spare !== null) {
            [$this->state, $this->spare] = [$this->spare, $this->state];
        }
        $host = fn(Tensor $t) => $this->device ? $t->to(\Buffers\CpuDevice::get()) : $t;
        $pm = array_map('intval', $host($this->pmT)->jsonSerialize());   // one read: p_0..p_k and m
        $m = array_pop($pm);
        $p = $pm;
        $this->position += $m + 1;
        return [$p, $m];
    }

    /** greedy generation by speculative rounds: the prompt k + 1 tokens at a time, then p_0..p_m of every round */
    private function generateSpeculative(array $prompt, int $maxNew, array $stop): \Generator
    {
        $k = $this->mtpK;
        $p = [];
        $m = 0;
        for ($i = 0; $i < count($prompt); $i += $k + 1) {
            $chunk = array_slice($prompt, $i, $k + 1);
            [$p, $m] = $this->round(array_pad($chunk, $k + 1, 0), count($chunk) - 1);
        }
        $new = [$p[$m]];
        $n = 0;
        while (true) {
            foreach ($new as $tok) {
                yield $tok;
                if (in_array($tok, $stop, true) || ++$n === $maxNew) {
                    return;
                }
            }
            [$p, $m] = $this->round(null, -1);
            $this->rounds++;
            $this->accepted += $m;
            $new = array_slice($p, 0, $m + 1);
        }
    }

    /** slot pools: the number of slots (0: none), the free ones (lowest first), the generate() calls waiting for one (first come first served) */
    private int $slots = 0;
    /** (compiler 4, item 1+4) the pools' rows: the slots, and with the flat token batch one more, the spare row its padding points at */
    private int $poolRows = 0;
    /**
     * (compiler 4, item 1+4) the flat token batch (CausalLM::flatDecoder(), vLLM's flat batch): the sequences' runs of the pools waiting (runFlat()), and
     * one of them drives: each pass takes every sequence's next token that decodes, then prompt tokens up to the chunk, all in one row of one graph
     * with one plan for every count (its tokens bounded: flatBound). Null: the model or setup has none (the step graph and padded pieces, as before)
     */
    private ?Graph $fgraph = null;
    private ?Graph $fgraphOf = null;
    private bool $flatMade = false;
    private int $flatBound = 0;
    /** @var list<object> */
    private array $flatQueue = [];
    private bool $flatDriving = false;
    /** @var array<int, true> (compiler 4, item 1+4) the sequences the last pass gave a result, by spl_object_id(), until they queue again (flatGather()) */
    private array $flatBack = [];
    /** @var array<int, float> (compiler 4, item 1+4) a flat pass's time in ms by its prompt tokens, measured with sequences decoding (the pause target's) */
    private array $flatPassMs = [];
    /** @var array<int, true> (compiler 4) the counts whose passes are ready (Project::readyInBackground()), ascending; a pass pads to the smallest
     *  of them at or above its tokens, else to its count of the ladder (flatCount()) */
    private array $flatReady = [];
    /** @var list<array{int, \Skein\Compiling}> the counts being made ready, in the order asked (the compile thread's) */
    private array $flatReadying = [];
    /** @var array<int, string> counts whose preparation failed, and why (stats(); their passes make their plan at their first run) */
    private array $flatReadyFailed = [];
    /** passes run and their tokens (stats()) */
    private int $flatPasses = 0;
    private int $flatTokens = 0;
    /** the sequences' rows the passes ran, and the passes of more than one sequence */
    private int $flatRows = 0;
    private int $flatCoalesced = 0;
    private array $freeSlots = [];
    /** @var list<array{resource, resource}> */
    private array $slotWaiters = [];
    /** slot pools: the sequences that took a slot, in the order they took it (Generator::$admitted: tests and statistics) */
    private int $admitted = 0;
    /** (round 96) the sequences generating in slots now: alone, one runs its steps queued on the device (generateInSlot()) */
    private int $active = 0;
    private int $deviceSteps = 0;
    private int $prepared = 0;

    /** the step graph it runs (Graph::memory(), Graph::reside(): its weights are the model's, shared with its other graphs) */
    public function graph(): Graph
    {
        return $this->graph;
    }

    /** the statistics of the graph it runs (Project::stats(): its plans, dynamic batching), and 'placement_trial' when the devices were chosen by timing */
    public function stats(): array
    {
        $st = $this->project->stats($this->graph);
        if ($this->fgraph) $st['plans'] = array_merge($st['plans'] ?? [], $this->project->stats($this->fgraph)['plans'] ?? []);   // (compiler 4, item 1+4: the flat batch's plans with the step graph's)
        return $st + ($this->trial ? ['placement_trial' => $this->trial] : [])
            + ($this->pgraph ? ['pieces' => ['sizes' => $this->pieceSizes, 'queued' => array_keys($this->pieceQueued), 'list' => $this->pieceList, 'compile_ms' => $this->pieceCompileMs, 'pass_ms' => $this->pieceMs]
                + array_intersect_key($this->project->stats($this->pgraph), ['plans' => 1, 'batching' => 1]) + ['plans' => []]] : [])
            + ($this->fgraph ? ['flat' => ['passes' => $this->flatPasses, 'tokens' => $this->flatTokens, 'rows' => $this->flatRows, 'coalesced_passes' => $this->flatCoalesced, 'bound' => $this->flatBound, 'ready' => array_keys($this->flatReady), 'readying' => array_column($this->flatReadying, 0), 'ready_failed' => $this->flatReadyFailed] + array_intersect_key($this->project->stats($this->fgraph), ['plans' => 1])] : []);
    }

    /** (round 103) the measured choice of devices: per candidate its tokens a second ('placed': the placement's own plan), the one taken, cached or not */
    private ?array $trial = null;

    /**
     * (round 103) A model with slots placed over several devices (the option devices, placement 'auto'): the placement's own plan and each device
     * alone (where it holds the model) are timed once, a few warm decode steps of as many sequences as the model has slots (at most 32), and the
     * fastest is taken. The placement's estimate cannot see everything a device costs (a ggml-rpc device's per-pass overhead, kernels a remote
     * device runs without), and a device added must never make the generator slower than it was without it. The result is kept in the tuning
     * cache (Tune::defaultFile(); none: measured per process) by model, devices, slots and context; the option measure => false skips it.
     */
    private function measuredPlacement(CausalLM $model, int $maxLen, array $options): array
    {
        $devs = $options['devices'] ?? null;
        $slots = $model->setting('slots');
        if (!is_array($devs) || count($devs) < 2 || !is_int($slots) || $slots < 1 || ($options['placement'] ?? 'auto') !== 'auto' || ($options['measure'] ?? true) === false || isset($options['pins'])) {
            unset($options['measure']);
            return $options;
        }
        $given = $options['_trial_rates'] ?? [];   // (tests: the rates of these candidates given, not timed; the others timed)
        unset($options['measure'], $options['_trial_rates']);
        $targets = array_is_list($devs) ? $devs : array_keys($devs);
        $key = $model->tuneKey() . '|' . implode(',', $targets) . "|slots $slots|maxLen $maxLen|trial 3";   // (trial n: how it was timed)
        $file = Tune::defaultFile();
        $cands = ['placed' => $options];
        foreach ($targets as $t) {   // (a device alone: as a generator made for that device, not a placement of one stage)
            [$be, $dn] = str_contains($t, ':') ? explode(':', $t, 2) : ['ggml', $t];
            $o = array_diff_key($options, ['devices' => 1, 'placement' => 1, 'stage_options' => 1]) + (($options['stage_options'][$be] ?? []) + ['backend' => $be, 'device' => $dn]);
            $o['backend'] = $be;
            $cands[$t] = $o;
        }
        $known = $file ? (Tune::read($file)['placements'][$key] ?? null) : null;
        if (is_array($known) && isset($cands[$known['taken'] ?? ''])) {
            $this->trial = $known + ['cached' => true];
            return $cands[$known['taken']];
        }
        $n = min($slots, 32);
        $prompts = [];
        for ($k = 0; $k < $n; $k++) $prompts[] = array_map(fn($i) => 1 + ($k * 7 + $i) % 100, range(0, 7));
        $rate = $why = [];
        $seen = [];
        foreach ($cands as $name => $o) {
            if (isset($given[$name])) { $rate[$name] = (float)$given[$name]; continue; }
            try {
                $g = new self($model, $maxLen, $o + ['_trial' => true]);
                $where = isset($o['devices']) ? array_map(fn($st) => $st['target'] ?? $st['device'], $g->project->placement($g->graph, (fn() => $this->slotPlanInputs(1))->call($g))['stages'] ?? []) : [$name];
                $sig = implode(',', array_unique($where));
                if (isset($seen[$sig])) { $rate[$name] = $rate[$seen[$sig]]; continue; }   // (the same devices as a candidate already timed)
                $seen[$sig] = $name;
                $times = [];
                foreach ($g->generateBatch($prompts, 6) as $_) $times[] = hrtime(true);
                $steps = array_slice($times, -4);   // (the first steps: the prompts and the compiles)
                $rate[$name] = count($steps) > 1 ? round($n * (count($steps) - 1) / ((end($steps) - $steps[0]) / 1e9), 1) : 0.0;
                unset($g);
            } catch (\Skein\DoesNotFitException | \RuntimeException | \Error $e) {
                // (a candidate that does not hold the model or cannot run it is not a choice; any other failure is a bug and surfaces)
                if (!$e instanceof \Skein\DoesNotFitException && !in_array($e->getCode(), [\Skein\E_UNSUPPORTED, \Skein\E_OUT_OF_MEMORY], true)) throw $e;
                $rate[$name] = 0.0;   // (it does not hold the model, or cannot run it: not a choice)
                $why[$name] = substr($e->getMessage(), 0, 300);
            }
        }
        arsort($rate);
        $taken = (string)array_key_first($rate);
        if (($rate[$taken] ?? 0) <= 0) $taken = 'placed';
        $this->trial = ['tokens_per_second' => $rate, 'taken' => $taken, 'cached' => false] + ($why ? ['not_run' => $why] : []);
        if ($file) Tune::update($file, function (array $d) use ($key, $rate, $taken) { $d['placements'][$key] = ['tokens_per_second' => $rate, 'taken' => $taken]; return $d; });
        return $cands[$taken];
    }

    /**
     * The settings this generator runs under, resolved: the model's as its step graph has them in the project (Project::settings(): batching,
     * max_batch, max_batch_tokens, prefer, matmul_precision, deterministic, fused_kernels), with each pipeline stage's own under 'stages' (index or
     * device => max_batch, max_batch_tokens, numerics: given, or tuned once the first batch has run), and the model's slots and numerics.
     */
    public function settings(): array
    {
        $this->sync();
        $r = [];
        $stages = [];
        foreach ($this->project->settings($this->graph) as $k => $e) {
            if (preg_match('/^stage\.(.+)\.([a-z_]+)$/', $k, $m)) $stages[$m[1]][$m[2]] = $e['value'];   /* (a stage's own: 'stage.<index or device>.<key>') */
            else $r[$k] = $e['value'] ?? null;
        }
        unset($r['devices'], $r['options'], $r['backend']);
        return $r + ['stages' => $stages, 'slots' => $this->source->setting('slots'), 'numerics' => $this->source->numerics];
    }

    /**
     * (cleanup 5) What the generator's memory is, as libskein's placement and its plans say it: 'sizing', what the pools and a run were sized by
     * (per device the room the placement gave, the weights, the activations and the state of a one-token plan; the bytes a slot and a token take;
     * the slots and max_batch_tokens chosen), and 'project', the rows of its project's Project::memory() (what the plans of its graphs hold now:
     * weights, state, working memory, the device's temporaries and fixed part). A server reads this in place of a count of its own.
     */
    public function memory(): array
    {
        $rows = [];
        foreach ($this->project->memory()['graphs'] ?? [] as $g) foreach ($g['memory'] ?? [] as $r) $rows[] = $r;
        return ['sizing' => $this->sizing, 'project' => $rows];
    }

    /** slot pools: the tokens of a coalesced run at most (max_batch_tokens: the model's setting, else what the placement says the devices hold; 0: no cap), and the most of a prompt per run */
    private int $maxBatchTokens = 0;

    /** (cleanup 5) the sizing of the pools as the placement gave it (memory()): per device its room, and the bytes a slot and a token take */
    private array $sizing = [];

    /**
     * (cleanup 5) The sizing of the pools and of a run, one path for one device and a pipeline (placement over several devices): the step graph's
     * placement for one row, at one token and at a few, as the step graph will be planned (the project's devices and budgets, the model's numerics
     * and graph settings: without them a GGUF model's quantised weights were counted dequantised to Float32, 100 GB for a 27B Q4_K_M). Each
     * device's room is what the placement says is available there (the device's memory less its backend's fixed part and temporaries and what the
     * project's other graphs hold: libskein's room, cleanup 4) less the weights and the activations it puts there; the slots fit within the caps
     * and budgets, a run's tokens within the devices without them (memory limits are guidance: a run's activations are given back); a slot takes the stages' state
     * (each stage holds the pools of its own layers; a sequence takes a slot in every stage), a token the activations between the two plans.
     * Before: one device was sized by nine tenths of its memory less the weights' bytes and a rule of 4 x (8 hidden + 4 intermediate) bytes a
     * token, measured again after the first prompt piece, and halved at a run that did not fit; a pipeline by the placement. $setting: the slots
     * asked ('auto': as many as fit, at most 64; null: no pools, one sequence). Without a device to plan for (the reference backend): one slot,
     * 4096 tokens. @return array{slots: int, max_batch_tokens: int, stages: int, room?: int, slot_bytes?: int, token_bytes?: int, devices?: array, devices_at_tokens?: array}
     * (devices: per device the one-token plan's figures; devices_at_tokens: the last plan probed, of max_batch_tokens or of the tokens it was halved from)
     */
    private function sizing(int|string|null $setting, string $backend, array $opts, int $chunk = 512): array
    {
        if (!isset($opts['devices']) && $this->device === null) return ['slots' => $setting === null || $setting === 'auto' ? 1 : (int)$setting, 'max_batch_tokens' => 4096, 'stages' => 1];
        // (one device: placed on it alone, as the step graph's own plan is; the host, then the reference backend, join only where the device cannot
        // place it (an integer hash's product, which a run gives the lookup front). A placement, so that the project's budget on the device is its
        // cap. Any other target listed from the start takes the whole one-token probe wherever a run there is cheaper, the device has no figures and
        // max_batch_tokens falls to its floor of 64: reference:cpu under a ggml-cpu run cost learned under load (6.7 ms; cleanup 5 fix), and on
        // black ggml-cpu itself, whose run costs 4.3 us against ggml-cuda's 10 us (cleanup 5 fix 2)
        $place = $opts;
        $only = null;
        $wider = [];
        if (!isset($place['devices'])) {
            $only = $backend . ':' . $this->device->name;
            $host = in_array('ggml-cpu:0', \Skein\backends()['ggml'] ?? [], true) ? 'ggml:ggml-cpu:0' : 'reference:cpu';
            $place['devices'] = [$only];
            $wider = array_values(array_diff(array_unique([$host, 'reference:cpu']), [$only]));
            unset($place['device']);
        }
        // (the project's own settings too: its prefer and precisions decide the numerics and the decompositions, so what each device runs)
        $set = $this->project->settings();
        $own = fn(string $k) => ($set[$k]['source'] ?? '') === 'new Project()' ? $set[$k]['value'] : null;
        $mk = fn($devices, array $place) => new \Skein\Project($devices, prefer: $own('prefer'), matmulPrecision: $own('matmul_precision'), numerics: $own('numerics'),
            deterministic: $own('deterministic'), fusedKernels: $own('fused_kernels'), backend: $backend, options: $place);
        $made = function (array $place) use ($mk, $set) {
            $tmp = $mk($set['devices']['value'] ?? [], $place);
            // (memory limits are guidance: a cap or a budget is for what stays, the weights and the pools; a run's activations are given back after it,
            // PlacementMemoryTest) the room for a run's tokens is the devices' without the caps
            $free = $place;
            if (isset($free['devices'])) $free['devices'] = array_map(fn($k, $v) => is_int($k) ? $v : $k, array_keys($free['devices']), $free['devices']);
            return [$tmp, $mk(is_string($set['devices']['value'] ?? null) ? preg_replace('/=[^,]*/', '', $set['devices']['value']) : [], $free)];
        };
        [$tmp, $tmpFree] = $made($place);
        // (tp round 2) bounded to that one row: unbounded, its sequence was planned at the cache's length, and every stage was charged a whole-cache
        // prompt's activations (1.53 GB each for Llama-3.1-8B over three L4s: no slots fitted 3 x 6 GB)
        $probe = function (int $seq, ?\Skein\Project $in = null) use (&$tmp) {
            $in ??= $tmp;
            $one = $this->model->decoder($this->cacheLen, $this->embedInGraph, $this->sampleK, 1)->withDimensions(['batch' => 1, 'seq' => $seq]);
            $in->add($one, ...['numerics' => $this->model->numerics] + $this->model->graphSettings());
            $inputs = $this->slotPlanInputs(1, $seq);
            return $in->placement($one, $inputs, $this->slotPlanInto($inputs));   // (the pools written in place, as a run writes them: (c) below)
        };
        $per = function (array $plan) use ($only) {   // per device: its room, the weights, the largest of its stages' activations and temporaries, and its stages' state
            $dev = [];
            foreach ($plan['stages'] as $st) {
                if (!empty($st['host_in_place']) || ($only !== null && $st['target'] !== $only)) continue;   // (a gather on the host: part of the pipeline stage after it)
                $d = &$dev[$st['target']];
                // (what a run's plan made now has there: the report's "available" is the device's memory, whatever other processes hold on it; the
                // 35B on the 3090 sized its chunk by the whole card and its compile at load found no memory for the weights)
                $d ??= ['available' => (int)($st['available_now'] ?? $st['available']), 'weights' => 0, 'activations' => 0, 'temporaries' => 0, 'state' => 0, 'stages' => 0, 'operations' => 0];
                $d['operations'] += (int)$st['operations'];
                $d['weights'] += (int)$st['weights'];
                $d['activations'] = max($d['activations'], (int)$st['activations']);
                $d['temporaries'] = max($d['temporaries'], (int)($st['temporaries'] ?? 0));   // (the device's, shared by its plans: at least this plan's bound)
                $d['state'] += (int)$st['state'];
                $d['stages']++;
                unset($d);
            }
            return $dev;
        };
        for (;;) {
            try {
                $one = $per($probe(1));
                break;
            } catch (\Error $e) {
                // (what the targets so far do not run: no target runs a step, or a value of it is too large for the device: the next target joins)
                $tooLarge = $e instanceof \Skein\DoesNotFitException && ($e->breakdown['too_large'] ?? false);
                if ($only === null || !$wider || !($e->getCode() === \Skein\E_UNSUPPORTED || $tooLarge)) throw $e;
                $place['devices'][] = array_shift($wider);
                [$tmp, $tmpFree] = $made($place);
            }
        }
        $freeOf = array_map(fn($d) => $d['available'], $per($probe(1, $tmpFree)));   // (per device: what it has for a plan without the caps)
        $n = max(2, min(64, $this->cacheLen));
        $many = $per($probe($n));
        // (tp round 2) the room of the devices together, then shared evenly: this one-token plan packs the weights up to each device's limit (a device
        // was left no room at all, and a run was capped at 64 tokens), and the step graph is placed again with its own activations
        // A token takes the activations and the temporaries between the two plans (the ggml plugin's temporaries of a run grow with its tokens: the
        // exact numerics' gathered and dequantised experts of a mixture, 23 GB at 255 tokens of ExpertBlocksTest's model; the device's temporaries
        // now are out of "available" already)
        $grow = fn(array $at, string $t, array $d) => ($at[$t]['activations'] ?? $d['activations']) + ($at[$t]['temporaries'] ?? $d['temporaries']) - $d['activations'] - $d['temporaries'];
        $room = 0; $roomFree = 0; $slot = 0; $growN = 0; $nst = 0;
        foreach ($one as $t => $d) {
            $room += $d['available'] - $d['weights'] - $d['activations'];
            $roomFree += max($freeOf[$t] ?? 0, $d['available']) - $d['weights'] - $d['activations'];
            $slot += $d['state'];
            $growN += max(0, $grow($many, $t, $d));
            $nst += $d['stages'];
        }
        $slot = max(1, $slot);
        $token = max(1, intdiv($growN, $n - 1));
        // (cleanup, decision Q1) 'auto' keeps room for a run before it counts slots: one slot first, then the chunk a prompt is asked in (1,024 for
        // a model with a padded form, else prefillChunk) halved until one slot and that chunk fit, down to the floor of 64 tokens, then the rest to
        // slots. Workload: a server whose prompts arrive while its slots are held: slots that leave no room for a run are slots nobody can fill (the
        // 35B on a 24 GB card took 8 slots of 214 MB of 1,713 MB and left the floor of 64 tokens, unprobed)
        $reserve = 0;
        if ($setting === 'auto') {
            $c = max(64, min($chunk, $this->cacheLen, $this->maxLen));
            while ($c > 64 && $slot + $c * $token > $roomFree) $c = intdiv($c, 2);
            $reserve = $c * $token;
        }
        $slots = $setting === null ? 1 : ($setting === 'auto' ? (int)min(64, intdiv(max(0, $room), $slot), intdiv(max(0, $roomFree - $reserve), $slot)) : (int)$setting);
        if ($slots < 1) {
            throw new \Skein\DoesNotFitException(sprintf('Not one slot of %d tokens (%.1f MB of states) fits next to the weights (%.1f MB of room on the devices)%s', $this->maxLen, $slot / 1e6, max(0, $room) / 1e6,
                $reserve ? sprintf(' and a run of %d tokens (%.1f MB)', intdiv($reserve, $token), $reserve / 1e6) : ''));
        }
        // (cleanup) a number of slots asked that the devices do not hold beside the weights: refused here, with the figures, not at the compile of
        // the first program (Qwen4-35B-A3B at 16 slots of 4096 tokens on a 24 GB card: 3.4 GB of states, 1.7 GB of room; "no memory for the weights")
        if (is_int($setting) && $slots * $slot > $room) {
            throw new \Skein\DoesNotFitException(sprintf('%d slots of %d tokens (%.1f MB of states) do not fit next to the weights (%.1f MB of room on the devices): %d do', $slots, $this->maxLen, $slots * $slot / 1e6, max(0, $room) / 1e6, intdiv(max(0, $room), $slot)));
        }
        $growStep = $growN; $manyStep = $many; $tokenStep = $token;
        for (;;) {
            // (cleanup, the 35B on the 3090) the tokens of a run are those of the program a prompt's piece runs: in slot pools with a padded form, the
            // padded piece (Generator::paddedGraph(): batch 1, seq = the piece's tokens), whose activations grow with its tokens faster than the
            // one-row step graph's (the 35B's piece of 128 tokens asked 0.37 GB, and its compile at load found no memory for the weights). The pools and the room stay the step graph's: the
            // padded piece's growth is counted from the step graph's one-token figures, which the room has taken out already
            $pad = $setting !== null && !isset($opts['devices']) && $backend !== 'pjrt' && $this->embedInGraph ? $this->model->padded($this->cacheLen, true, $this->sampleK, $slots) : null;
            $token = $tokenStep;
            $many = $manyStep;
            $base = $one;
            if ($pad !== null) {
                $probe = function (int $seq, ?\Skein\Project $in = null) use (&$tmp, $pad) {
                    $in ??= $tmp;
                    $g = $pad->withDimensions(['batch' => 1, 'seq' => $seq]);   // (a piece is one sequence's: batch 1, as the piece is compiled (paddedGraph()))
                    $in->add($g, ...['numerics' => $this->model->numerics] + $this->model->graphSettings());
                    // (pools of one slot: the piece's activations do not depend on the pools' rows (the same figures with 4 slots' pools or 1), and pools of
                    // $slots slots were host memory of their size touched by the placement: 750 MB for 32 slots of 32768, issue #24)
                    $inputs = $this->slotPlanInputs(1);
                    unset($inputs['embeds']);
                    $inputs['tokens'] = (new Buffer(8 * $seq))->view(DType::Int64, [1, $seq]);
                    $inputs['valid'] = self::scalar($seq);
                    // (cleanup) with the destinations the piece is compiled with (pieceInto()): its pools written in place. Without them a pool's set_rows
                    // was laid out with a copy of the pool (qwen3_5-tiny at 16 slots: +0.5 MB on the 5.4 MB of a piece of 64 tokens)
                    return $in->placement($g, $inputs, $this->slotPlanInto($inputs));
                };
                try {
                    $base = $per($probe(1));   // (its operations per device: those of its piece of one token)
                    $many = $per($probe($n));
                    $growN = 0;
                    foreach ($one as $t => $d) $growN += max(0, $grow($many, $t, $d));
                    $token = max(1, intdiv($growN, $n - 1));
                } catch (\Skein\DoesNotFitException $e) {   // (the piece of this many slots does not fit beside the weights: 'auto' takes fewer)
                    if ($setting !== 'auto' || $slots <= 1) throw $e;
                    $slots = max(1, $slots - max(1, intdiv($slots, 4)));
                    continue;
                }
            }
            $tokens = (int)max(64, min(8192, intdiv(max(0, $roomFree - $slots * $slot), $token)));
            // (issue #27, at the plan and not at a run) a run of that many tokens is planned where the one-token one is (every device runs as many of its
            // operations): a step it makes too large for a device (the ggml plugin refuses a value of 2^31 elements or more: a mixture's chosen experts
            // gathered for every token) moves to another device or fits none, and the tokens are halved until it does not. Before, the run failed and the prompt's chunk was halved then
            // The same probe says whether that many tokens fit: their activations and temporaries beside the slots (they need not grow in step with the
            // tokens), else halved too
            $at = $many;
            $fits = true;
            $short = 0;
            for ($t = min($tokens, $this->cacheLen); ; $t = $tokens = intdiv($t, 2)) {
                try {
                    $at = $per($probe($t));
                    $need = 0;
                    foreach ($one as $k => $d) $need += max(0, $grow($at, $k, $d));
                    if (array_map(fn($d) => $d['operations'], $at) === array_map(fn($d) => $d['operations'], $base) && $need <= $roomFree - $slots * $slot) break;
                    $short = $need - ($roomFree - $slots * $slot);
                } catch (\Skein\DoesNotFitException $e) {   // (that many tokens do not fit: halved; a value too large for the device is this too)
                }
                if ($t <= 64) { $fits = false; break; }
            }
            $tokens = max(64, $tokens);
            $tokens -= $tokens % 16;   // (compiler 4: a count of the flat batch's ladder, down: a pass of its tokens pads nothing)
            // ('auto': even the floor of 64 tokens did not fit beside this many slots: fewer, by what was short)
            if ($fits || $setting !== 'auto' || $slots <= 1) break;
            $slots = max(1, $slots - max(1, (int)ceil($short / $slot)));
        }
        return ['slots' => $slots, 'max_batch_tokens' => $tokens, 'stages' => $nst, 'room' => $room, 'token_room' => $roomFree, 'slot_bytes' => $slot, 'token_bytes' => $token, 'devices' => $one, 'devices_at_tokens' => $at];
    }

    /** the setting slots the pools were made for, and the backend and options to make them again (the settings are the model's from its start) */
    private int|string|null $slotsSetting = null;
    private array $slotArgs = [];
    /** the prompt tokens per run asked for (option prefillChunk) */
    private int $chunkAsked = 512;
    /** the step graph's bound of a row's tokens (its dimension seq): the prompt's chunk at most */
    private int $seqBound = 512;

    /**
     * (cleanup, decision Q2) The pools sized and the chunk's program compiled. A compile that does not fit its device although the sizing said it
     * would (the driver counts memory it does not hand out: the ggml plugin learns that from the allocation that failed, a reserve its free_now
     * subtracts from then on) is sized again, once, with what is known now; a second failure propagates
     */
    private function slotsMade(int|string $setting, string $backend, array $opts, bool $chunkGiven, bool $synced = true): void
    {
        for ($again = false;; $again = true) {
            try {
                $this->initSlots($setting, $backend, $opts, $chunkGiven);
                if ($synced) $this->sync();
                $this->compileChunk();
                return;
            } catch (\Skein\DoesNotFitException $e) {
                if ($again) throw $e;
                // (the pools of the attempt that failed are given back before the next sizing reads what is free: they sat on the card and were
                // counted against it: the 35B on the 3090 sized 5 slots instead of 8 minus what the first attempt's 8 held)
                $this->state = null;
                gc_collect_cycles();
            }
        }
    }

    private function initSlots(int|string $setting, string $backend, array $opts, bool $chunkGiven = true): void
    {
        $stateDev = [];
        $padded = !$chunkGiven && !isset($opts['devices']) && $backend !== 'pjrt' && $this->embedInGraph && $this->model->padded($this->cacheLen, true, $this->sampleK, 1) !== null;
        $this->sizing = $z = $this->sizing($setting, $backend, $opts, $padded ? 1024 : $this->chunkAsked);
        [$slots, $tokens, $nst] = [$z['slots'], $z['max_batch_tokens'], $z['stages']];
        // (compiler round 4, item 0) a model with a padded form on one device: prompts in chunks of 1,024 by default (pieces padded to a few compiled
        // sizes: a larger chunk costs no plans per length; max_batch_tokens, the sizing's, still bounds it); the padded graph is made with the step
        // graph (paddedGraph())
        // (compiler 4, item 1+4) the flat token batch where the model has one, on one device or the default placement: its pools have a spare row
        $this->flatMade = !isset($opts['devices']) && $backend !== 'pjrt' && $this->embedInGraph && $this->mtpK === 0 && method_exists($this->model, 'flatDecoder');
        $this->poolRows = $slots + ($this->flatMade ? 1 : 0);
        $this->padMade = !isset($opts['devices']) && $backend !== 'pjrt' && $this->embedInGraph ? [$this->model, $this->poolRows, $this->model->padded($this->cacheLen, true, $this->sampleK, $this->poolRows)] : null;
        if (!$chunkGiven && ($this->padMade[2] ?? null) !== null) $this->chunkAsked = 1024;
        if ($this->flatMade) $this->padMade = null;   // (prompts go through the flat batch: no padded pieces)
        $this->slotsSetting = $setting;
        $this->slotArgs = [$backend, $opts];
        $this->slots = $slots;
        $this->freeSlots = range(0, $slots - 1);
        // the tokens of a coalesced run (max_batch_tokens): the model's setting, or what the devices hold of activations next to the weights and the pools
        // (the generator's default; per stage the same); a prompt goes in chunks of at most that many tokens, so a run of several prompts is bounded too
        unset($this->defaults['max_batch_tokens'], $this->defaults['stages']);
        if ($this->source->setting('maxBatchTokens') === null && !isset($opts['max_batch_tokens'])) {
            if (isset($opts['devices'])) for ($i = 0; $i < $nst; $i++) $this->defaults['stages'][$i]['max_batch_tokens'] = $tokens;
            $this->defaults['max_batch_tokens'] = $tokens;
        }
        $tokensFor = isset($opts['devices']) ? array_fill(0, $nst, $tokens) : null;
        // (round 103) its sizes bounded as its runs have them: at most a row per slot, and a prompt's chunk at most (the placement plans memory for
        // the bounds; unbounded, it took 64 x 64 tokens a run, 2 GB of activations for Qwen3.8-27B)
        // (tp round 2) a pipeline: a row's tokens bounded so that a run of every slot stays within max_batch_tokens, and a prompt's chunk with them. Each
        // stage holds a run's activations of its own; bounded at slots x the chunk (2048 tokens) they took 3 x 1 GB of three 6 GB L4s
        $this->seqBound = max(1, min($this->chunkAsked, $this->cacheLen));
        if ($tokensFor !== null) {
            $mbt = (int)($this->source->setting('maxBatchTokens') ?? $opts['max_batch_tokens'] ?? $this->defaults['max_batch_tokens'] ?? 0);
            if ($mbt > 0) $this->seqBound = max(1, min($this->seqBound, intdiv($mbt, $slots)));
        }
        $this->graph = $this->made(static fn(CausalLM $m, self $g) => $m->decoder($g->cacheLen, $g->embedInGraph, $g->sampleK, $g->poolRows)->withDimensions(['batch' => $g->slots, 'seq' => $g->seqBound]), $backend, $opts); $this->frontless = null;
        $spec = [];
        foreach ($this->model->stateSpec($this->cacheLen) as $name => [$dt, $shape]) {
            $shape[0] = $this->poolRows;
            $spec[$name] = [$dt, $shape];
        }
        $this->state = null;
        if (isset($opts['devices'])) {   // every pool on the device of the stage that reads it (written in place there)
            $inputs = $this->slotPlanInputs($this->poolRows);
            $plan = $this->project->placement($this->graph, $inputs, $this->slotPlanInto($inputs));
            foreach (array_keys($spec) as $k) $stateDev[$k] = isset($plan['inputs'][$k]) ? self::deviceOf($plan['inputs'][$k]['backend'], $plan['inputs'][$k]['device']) : null;
        }
        foreach (array_keys($spec) as $k) $stateDev[$k] = array_key_exists($k, $stateDev) ? $stateDev[$k] : $this->device;
        $this->state = $this->model->newState($this->cacheLen, $spec, $stateDev);   // (each pool made where it lives: CausalLM::newState())
        $this->bucketed = $backend === 'pjrt';
        $this->fgraph = $this->fgraphOf = null;
        $this->flatBound = $this->flatBoundOf();
        $this->flatGraph();
    }

    /** the inputs a pipeline of the batch form is planned for: one row of one token, pools of $slots slots (zero-filled host tensors: only their sizes count) */
    private function slotPlanInputs(int $slots, int $seq = 1): array
    {
        // (the tokens of the row at the sizes asked: a report of one target is planned specialised to its inputs, so a probe at $seq tokens gives them)
        $in = ['positions' => self::scalar(0), 'slots' => self::scalar(0)];
        if ($this->embedInGraph) $in['tokens'] = (new Buffer(8 * $seq))->view(DType::Int64, [1, $seq]);
        else $in['embeds'] = (new Buffer($seq * $this->model->hiddenSize() * $this->model->dtype->byteSize()))->view($this->model->dtype, [1, $seq, $this->model->hiddenSize()]);
        $spec = $this->model->stateSpec($this->cacheLen);
        $big = 1;
        foreach ($spec as [$dt, $shape]) { $shape[0] = $slots; $big = max($big, (int)array_product($shape) * $dt->byteSize()); }
        // (one buffer, viewed: only the sizes count; each pool's view at its own offset, so that a destination given for it is that pool's
        // tensor: slotPlanInto())
        $buf = new Buffer($big + 256 * count($spec));
        $at = 0;
        foreach ($spec as $name => [$dt, $shape]) {
            $shape[0] = $slots;
            $in[$name] = $buf->view($dt, $shape, null, $at);
            $at += 256;
        }
        return $in;
    }

    /** (cleanup) the destinations of a plan of slotPlanInputs(): every pool written in place (out.<pool> into its own tensor), as the runs write them */
    private function slotPlanInto(array $inputs): array
    {
        // (the outputs a piece is compiled for (pieceInto()): the pools in place, the next token, the logits (and the top-k). A placement of a run that
        // writes only some outputs plans only those: asked for the pools alone the final layer's experts, the final norm and lm_head had no consumer, and
        // the sizing's weights were 766 MiB short of what the compile uploads (Qwen4-35B-A3B))
        $into = [];
        foreach (array_keys($this->model->stateSpec($this->cacheLen)) as $k) $into["out.$k"] = $inputs[$k];
        $into['next'] = self::scalar(0);
        $into['logits'] = (new Buffer(4 * $this->model->vocabSize()))->view(DType::Float32, [1, $this->model->vocabSize()]);
        if ($this->sampleK > 0) {
            $into['top.values'] = (new Buffer(4 * $this->sampleK))->view(DType::Float32, [1, $this->sampleK]);
            $into['top.indices'] = (new Buffer(8 * $this->sampleK))->view(DType::Int64, [1, $this->sampleK]);
        }
        return $into;
    }

    /** slot pools: the tokens of a run (max_batch_tokens as the graph has it) bound the prompt's chunks */
    private function syncChunk(): void
    {
        $this->maxBatchTokens = (int)($this->project->settings($this->graph)['max_batch_tokens']['value'] ?? 0);
        $this->chunk = max(1, min($this->chunkAsked, $this->seqBound, $this->maxLen, $this->maxBatchTokens > 0 ? $this->maxBatchTokens : PHP_INT_MAX));
        // (compiler 4) the flat batch's tokens bounded by the same figure: its plan is made for flatBound tokens, so a bound from the chunk asked
        // alone (1040 tokens) planned a gather of every token's experts past 2^31 elements where max_batch_tokens was planned under it (issue #27)
        if ($this->flatMade && ($b = $this->flatBoundOf()) !== $this->flatBound) {
            $this->flatBound = $b;
            $this->fgraphOf = null;
            $this->flatGraph();
        }
    }

    /** (compiler 4) the flat batch's token bound: a prompt's chunk and a row per slot, a multiple of 16, at most max_batch_tokens where that is set */
    private function flatBoundOf(): int
    {
        if (!$this->flatMade) return 0;
        $want = min($this->chunkAsked, $this->chunk) + $this->poolRows;
        $cap = $this->maxBatchTokens > 0 ? intdiv($this->maxBatchTokens, 16) * 16 : PHP_INT_MAX;
        return max((int)(ceil(($this->poolRows + 1) / 16) * 16), min((int)(ceil($want / 16) * 16), $cap));
    }

    /**
     * Takes $n free slots, first come first served: waits through the waiter (in a fiber) while the slots are taken. A request for more slots than the
     * pools have fails at once (Skein\DoesNotFitException). @return list<int> the slots
     */
    private function acquireSlots(int $n = 1): array
    {
        $want = $this->source->setting('slots');
        if ($want !== null && $want !== $this->slotsSetting && count($this->freeSlots) === $this->slots && !$this->slotWaiters) {   // a new number of slots: the pools again (none is held)
            $this->slotsMade($want, ...$this->slotArgs, chunkGiven: true, synced: false);
        }
        $this->sync();
        if ($n > $this->slots) {
            throw new \Skein\DoesNotFitException("$n slots asked of a pool of {$this->slots}: ask for fewer, or load the model with more (slots: $n)");
        }
        if (count($this->freeSlots) < $n || $this->slotWaiters) {
            $waiter = \Skein\waiter();
            if ($waiter === null || \Fiber::getCurrent() === null) {
                throw new \LogicException("Every slot is taken: a generate() waits for one only inside a Fiber with a waiter (Skein\\setup_async())");
            }
            $pair = stream_socket_pair(STREAM_PF_UNIX, STREAM_SOCK_STREAM, STREAM_IPPROTO_IP);
            stream_set_blocking($pair[0], false);
            $this->slotWaiters[] = [$pair, $n];
            try {
                do {
                    $waiter($pair[0]);
                    while (($r = fread($pair[0], 64)) !== false && $r !== '') {}   // (drained)
                } while ($this->slotWaiters[0][0] !== $pair || count($this->freeSlots) < $n);
            } finally {
                foreach ($this->slotWaiters as $i => [$pr]) if ($pr === $pair) array_splice($this->slotWaiters, $i, 1);
                fclose($pair[0]);
                fclose($pair[1]);
            }
        }
        $this->admitted++;
        $got = array_splice($this->freeSlots, 0, $n);
        $this->wakeSlotWaiter();
        return $got;
    }

    private ?Graph $clearGraph = null;

    /**
     * The states of slots zeroed again, for those of a sequence that failed (a run whose results were not valid, a NaN: issue #28). The recurrent states start from
     * nothing at position 0 whatever they held (Qwen3_5::stateOf()), but the key and value caches keep every row the sequence wrote: a row past the next
     * sequence's length is masked, and a masked NaN is still NaN times zero in the product with the scores, so the next sequence in the slot would fail as well.
     */
    private function clearSlots(array $slots): void
    {
        if (!$slots || !$this->state) return;
        try {
            if ($this->clearGraph === null) {
                $slot = new Input('slots', DType::Int64, [1]);
                $out = [];
                foreach ($this->state as $k => $t) {
                    $shape = $t->shape->toArray();
                    $row = $shape;
                    $row[0] = 1;
                    $out["out.$k"] = new SetRows(new Input($k, $t->dtype, $shape), $slot, new Full($row, 0, $t->dtype));
                }
                $this->clearGraph = $this->model->addTo(new Graph($out), $this->where);
            }
            $into = [];
            foreach ($this->state as $k => $t) $into["out.$k"] = $t;
            foreach ($slots as $n) $this->project->computeInto($this->clearGraph, $into, ['slots' => self::scalar($n)] + $this->state);
        } catch (\Throwable $e) {   // (the failure that brought us here is the one to report)
            trigger_error('Generator: the states of slot ' . implode(', ', $slots) . ' could not be cleared after a failed sequence: ' . $e->getMessage(), E_USER_WARNING);
        }
    }

    private function releaseSlots(array $slots): void
    {
        $this->freeSlots = array_merge($this->freeSlots, $slots);
        sort($this->freeSlots);
        $this->wakeSlotWaiter();
        if ($this->active === 0) foreach ($this->idleWaiters as $pair) fwrite($pair[1], 'x');   // (prewarm() goes on)
    }

    /** the first waiting generate() goes on when its slots are free */
    private function wakeSlotWaiter(): void
    {
        if ($this->slotWaiters && count($this->freeSlots) >= $this->slotWaiters[0][1]) fwrite($this->slotWaiters[0][0][1], 'x');
    }

    /** generate() over a slot of the pools */
    private function generateInSlot(array $prompt, int $maxNew, ?Sampler $sampler, array $stop): \Generator
    {
        $n = count($prompt);
        if ($n > $this->maxLen) {
            throw new \OverflowException("A prompt of $n tokens in a context of {$this->maxLen}: make the Generator with a larger maxLen (its second argument), or shorten the prompt");
        }
        // (round 96) counted from its arrival (before its slot and its prompt): a sequence alone runs the device loop, another one waiting for a slot
        // or in its prompt already makes them coalesce
        $this->active++;
        try {
            [$slot] = $this->acquireSlots(1);
        } catch (\Throwable $e) {
            $this->active--;
            throw $e;
        }
        try {
            // a sequence's own inputs and outputs are small and stay in host memory: reading a device tensor would wait for the run in flight (another
            // sequence's), and the sequences would take turns instead of coalescing
            $seq = (object)['position' => 0, 'slotT' => self::scalar($slot), 'posT' => self::scalar(0), 'nextT' => self::scalar(0), 'topV' => null, 'topI' => null, 'logitsT' => null, 'into' => []];
            if ($this->sampleK > 0) {
                $seq->topV = (new Buffer(4 * $this->sampleK))->view(DType::Float32, [1, $this->sampleK]);
                $seq->topI = (new Buffer(8 * $this->sampleK))->view(DType::Int64, [1, $this->sampleK]);
            }
            // (round 101) the prompt's last chunk gives the first token (its last row's logits): no run of the last token alone, a step's work less
            // before the first token. The chunks as the whole prompt's from its start; a backend compiling per shape (bucketed): the last token alone
            // (ternary round 12) each piece's size chosen when it runs (piece(): while others decode, by the measured pass times): the last is
            // the one that reaches the prompt's end
            $nt = count($prompt);
            if ($this->flatGraph() !== null) {   // (compiler 4, item 1+4) the whole prompt to the flat batch, which takes it a chunk at a pass
                if ($maxNew <= 0) { $this->runInSlot($seq, $prompt, 'none'); return; }
                $end = 0;
            } else
            $end = $maxNew > 0 && $this->bucketed ? $nt - 1 : $nt;   // (bucketed: the last token alone)
            for ($i = 0; $i < $end;) {   // the prompt a piece at a time (no answer wanted)
                $t = $this->piece($end - $i);
                if ($maxNew > 0 && !$this->bucketed && $i + $t >= $nt) break;
                $this->runInSlot($seq, array_slice($prompt, $i, $t), 'none');
                $i += $t;
            }
            if ($maxNew <= 0) return;
            $feed = $this->nextInSlot($seq, array_slice($prompt, $i), $sampler);   // the token the next step reads (host memory)
            $this->leavePieces($seq);
            $this->decoding++;
            $decoding = true;
            yield $feed;
            if (in_array($feed, $stop, true)) return;
            for ($i = 1; $i < $maxNew;) {
                if ($this->active === 1 && $this->devicePipelined($sampler) && (\Fiber::getCurrent() === null || $this->noHostLookups())) {
                    // (round 96) alone: the token stays on the device and feeds the next step, queued while this one computes; the host reads each
                    // token one step behind (a stop token costs the step queued after it). When another sequence arrives, back to the steps below
                    // at the next token (they coalesce with its steps); here again when it is alone
                    // (ternary round 10) the sequence's two device tokens, their [1, 1] views and a host token are made once: each step's
                    // prepared call (queueInSlot()) is the one of its pair of tensors
                    // (compiler 4, item 1+4) with the flat batch, its pass of one token: the next token is row 0 of the pass's [R] tokens, which the
                    // next pass reads as its [1, 1] tokens (the first 8 bytes)
                    $flat = $this->flatGraph() !== null;
                    $seq->tk ??= $flat ? [$this->deviceToken($this->poolRows), $this->deviceToken($this->poolRows)] : [$this->deviceToken(), $this->deviceToken()];
                    $seq->tkIn ??= [$seq->tk[0]->buffer->view(DType::Int64, [1, 1]), $seq->tk[1]->buffer->view(DType::Int64, [1, 1])];
                    if (!isset($seq->tokH)) { $seq->tokHFlat = self::scalar(0); $seq->tokH = $seq->tokHFlat->buffer->view(DType::Int64, [1, 1]); }
                    $tk = $seq->tk;
                    $seq->tokHFlat[0] = $feed;
                    $flat ? $this->queueFlat($seq, $seq->tokH, $tk[0], $sampler) : $this->queueInSlot($seq, $seq->tokH, $tk[0], $sampler);
                    for ($a = 0;; $a = 1 - $a) {
                        $more = $i + 1 < $maxNew && $this->active === 1;
                        if ($more) $flat ? $this->queueFlat($seq, $seq->tkIn[$a], $tk[1 - $a], $sampler) : $this->queueInSlot($seq, $seq->tkIn[$a], $tk[1 - $a], $sampler);
                        \Skein\ready($tk[$a]);   // (in a fiber with a waiter: the fiber waits, the thread runs the others)
                        $next = (int)$tk[$a]->to(\Buffers\CpuDevice::get())[0];
                        yield $next;
                        $i++;
                        if (in_array($next, $stop, true) || $i === $maxNew) return;
                        if (!$more) break;
                    }
                    $feed = $next;
                    continue;
                }
                $next = $this->nextInSlot($seq, $feed, $sampler);
                yield $next;
                $i++;
                if (in_array($next, $stop, true)) return;
                $feed = $next;
            }
        } catch (\Throwable $e) {
            $failed = true;
            throw $e;
        } finally {
            $this->active--;
            if ($decoding ?? false) $this->decoding--;
            // (round 104) the batcher stops expecting this sequence's caller back at once: unsaid, the others waited for it until its guard
            // (10 to 60 ms) each time a sequence ended
            if (isset($seq) && ($seq->batched ?? false)) $this->project->leave($this->graph);
            // (compiler 4, item 1+4) nor does the flat batch's gather: a sequence that ended is not back for the next pass. Expected, the first
            // fiber back ran its pass alone whenever others ended at that step (16 streams: the last tokens of three waited 14 ms, an N = 1 pass
            // and then theirs)
            if (isset($seq)) unset($this->flatBack[spl_object_id($seq)]);
            if (isset($seq)) $this->leavePieces($seq);
            if ($failed ?? false) $this->clearSlots([$slot]);
            $this->releaseSlots([$slot]);
        }
    }

    /** (round 96) a sequence decoded on a device that defers runs (defersRuns(); greedy, or sampled by the device: samplesOnDevice()) runs its steps queued there, the token
     *  staying on the device, while it is the only one generating (generateInSlot()) */
    private function devicePipelined(?Sampler $sampler): bool
    {
        return $this->sampleK === 0 && $this->embedInGraph && $this->defersRuns() && ($sampler === null || $this->samplesOnDevice($sampler)) && !getenv('SKEIN_NO_PIPELINE');
    }

    /** (round 96) whether the step plans gather the token's row on the device: a table kept on the host (libskein's lookup front: a block-quantised
     *  table, one too small to map, or a device that cannot map host memory) is read there by the token id, and with the token on the device each
     *  queued step would read it back and finish before Skein\ready(): in a fiber it would never wait, and the others would not run until it is done
     *  (outside a fiber nothing else runs, and the loop is still the faster one). Known once a step plan has run (until then: no) */
    private ?bool $frontless = null;

    private function noHostLookups(): bool
    {
        if ($this->frontless !== null) return $this->frontless;
        $plans = $this->project->stats($this->flatGraph() ?? $this->graph)['plans'] ?? [];   // (compiler 4, item 1+4: with the flat batch, its plans: the step graph's never run)
        if (!$plans) return false;
        foreach ($plans as $pl) foreach ($pl['lookups'] ?? [] as $lk) if (($lk['where'] ?? 'host') === 'host') return $this->frontless = false;
        return $this->frontless = true;
    }

    /** (cleanup 8c) whether the device's backend defers runs there (Skein\devices()' deferred_runs: a step whose token stays on the device returns
     *  once queued, the next reads it there); it was the device's name, ggml-cuda */
    private ?bool $deferred = null;

    private function defersRuns(): bool
    {
        if ($this->deferred !== null) return $this->deferred;
        if (!$this->device instanceof \Skein\ggml\Device) return $this->deferred = false;
        foreach (\Skein\devices() as $d) if ($d['backend'] === 'ggml' && $d['name'] === $this->device->name) return $this->deferred = (bool)($d['deferred_runs'] ?? false);
        return $this->deferred = false;
    }

    /** (round 96) temperature, top-k, top-p and min-p on the device (samplerGraph()), its random numbers Philox of the sampler's seed and the position */
    private function samplesOnDevice(Sampler $sampler): bool
    {
        return $this->sampleK === 0 && $this->defersRuns();
    }

    /** a token id on the device (Int64 [1]); $n: [n] (a flat pass's tokens, one a pool row) */
    private function deviceToken(int $n = 1): Tensor
    {
        return self::scalar(0, $n)->to($this->device);
    }

    /**
     * (compiler 4, item 1+4) queueInSlot() through the flat batch: a pass of one token, $seq's, its token read from $tok ([1, 1], host or device),
     * the pool rows' next tokens written into $next ([R] there; row 0 the sequence's). Its inputs are made once a sequence and its position written
     * in place, a prepared call per pair of token tensors. Main's slot step queued this way had the GPU busy from one token to the next; the flat
     * pass, the token read by the host before the next pass was launched, left it idle about 0.15 ms a token (the 8B: 4.2 ms against 4.1)
     */
    private function queueFlat(object $seq, Tensor $tok, Tensor $next, ?Sampler $sampler = null): void
    {
        $seq->batched = false;
        $this->sync();
        if ($seq->position + 1 > $this->maxLen) {
            throw new \OverflowException("The context of {$this->maxLen} tokens is full: reset() the Generator, or make it with a larger maxLen (its second argument)");
        }
        $R = $this->poolRows;
        if (($seq->fqOf ?? null) !== $this->fgraph) {   // (row 0 the sequence's, the others the spare row's with no tokens, as flatIo() pads)
            $I = fn(array $v) => Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [count($v)]);
            $sl = array_fill(0, $R, $this->slots); $sl[0] = (int)$seq->slotT[0];
            $seq->fqPos = $I(array_fill(0, $R, 0));
            $seq->fqTpos = $I([0]);
            $seq->fqIn = ['tpos' => $seq->fqTpos->buffer->view(DType::Int64, [1, 1]), 'positions' => $seq->fqPos, 'slots' => $I($sl), 'starts' => $I(array_merge([0], array_fill(0, $R, 1))),
                'last' => $I(array_fill(0, $R, 0))];
            $seq->fqCalls = [];
            $seq->fqOf = $this->fgraph;
        }
        $seq->fqPos[0] = $seq->position;
        $seq->fqTpos[0] = $seq->position;
        $key = spl_object_id($tok) . ($sampler === null ? '>' . spl_object_id($next) : '>logits');
        $call = $seq->fqCalls[$key] ?? null;
        $was = \Skein\defer_runs(true);
        try {
            if ($call === null) {
                $into = [];
                foreach ($this->state as $k => $t) $into["out.$k"] = $t;
                $into['next'] = $next;
                if ($sampler !== null) {   // (the pass's logits [R, V]; the sampler reads row 0's)
                    $V = $this->model->vocabSize();
                    $seq->logitsFlat ??= (new Buffer(4 * $R * $V))->view(DType::Float32, [$R, $V])->to($this->device);
                    $into['logits'] = $seq->logitsFlat;
                    $seq->logitsDev = $seq->logitsFlat->buffer->view(DType::Float32, [1, $V]);
                }
                $in = array_intersect_key(['tokens' => $tok] + $seq->fqIn, $this->fgraph->inputs) + $this->state;
                $call = $seq->fqCalls[$key] = $this->project->prepare($this->fgraph, $into, $in);
                $this->prepared++;
            }
            $call->run();
            $this->flatPasses++; $this->flatTokens++; $this->flatRows++;   // (a pass of the flat batch, one row: in its stats as the batcher's passes are, a run and a lease each)
            if ($sampler !== null) $this->sampleOnDevice($seq, $sampler, $next->buffer->view(DType::Int64, [1]), $seq->position);   // (the sampled token: row 0 of the pass's [R] tokens, which the next pass reads)
        } finally {
            \Skein\defer_runs($was);
        }
        $seq->position++;
        $this->deviceSteps++;
    }

    /** (round 96) the device's samplers (Sampler::deviceGraph(), sorting or not) in the model's project, where the model runs */
    private array $samplerGs = [];

    private function samplerGraph(bool $sorted): Graph
    {
        return $this->samplerGs[(int)$sorted] ??= $this->model->addTo(Sampler::deviceGraph($this->model->vocabSize(), $sorted), $this->where);
    }

    /** (round 96) the device sampler's run: the logits of $seq's last step on the device into token $next (host or device memory); its uniform number Sampler::uniform(seed, $counter) */
    private function sampleOnDevice(object $seq, Sampler $sampler, Tensor $next, int $counter, ?Tensor $logits = null): void
    {
        $seq->sampling ??= Buffer::fromString(pack('g*', ...$sampler->params($this->model->vocabSize())))->view(DType::Float32, [4]);
        $u = Buffer::fromString(pack('g', Sampler::uniform($sampler->seed, $counter)))->view(DType::Float32, [1, 1]);
        $this->project->computeInto($this->samplerGraph($sampler->sorts()), ['next' => $next], ['logits' => $logits ?? $seq->logitsDev, 'sampling' => $seq->sampling, 'u' => $u]);
    }

    /** (round 96) one decode step of the sequence queued on the device: its token read from $tok there ([1, 1]), the next one written into $next there ([1]) */
    private function queueInSlot(object $seq, Tensor $tok, Tensor $next, ?Sampler $sampler = null): void
    {
        $seq->batched = false;   // (the device loop: its steps are not the batcher's)
        $this->sync();
        if ($seq->position + 1 > $this->maxLen) {
            throw new \OverflowException("The context of {$this->maxLen} tokens is full: reset() the Generator, or make it with a larger maxLen (its second argument)");
        }
        $seq->posT[0] = $seq->position;
        // (ternary round 10) a prepared call per pair of token tensors (the host token, the two device tokens: generateInSlot() keeps them), made
        // once and run with the position written in place (a computeInto() handed over the 27B's 131 inputs and 129 destinations each step)
        if (($seq->qcallsOf ?? null) !== $this->graph) { $seq->qcalls = []; $seq->qcallsOf = $this->graph; }
        $key = spl_object_id($tok) . ($sampler === null ? '>' . spl_object_id($next) : '>logits');
        $call = $seq->qcalls[$key] ?? null;
        $was = \Skein\defer_runs(true);
        try {
            if ($call === null) {
                $into = [];
                foreach ($this->state as $k => $t) $into["out.$k"] = $t;
                if ($sampler === null) $into['next'] = $next;
                else $into['logits'] = $seq->logitsDev ??= (new Buffer(4 * $this->model->vocabSize()))->view(DType::Float32, [1, $this->model->vocabSize()])->to($this->device);
                $call = $seq->qcalls[$key] = $this->project->prepare($this->graph, $into, ['positions' => $seq->posT, 'slots' => $seq->slotT, 'tokens' => $tok] + $this->state);
                $this->prepared++;
            }
            $call->run();
            if ($sampler !== null) $this->sampleOnDevice($seq, $sampler, $next, $seq->position);
        } finally {
            \Skein\defer_runs($was);
        }
        $seq->position++;
        $this->deviceSteps++;
    }

    /**
     * (round 98) Greedy generation of several sequences in step: every prompt is known at the start (an offline batch), and each step is one run
     * of all the rows that are still generating. Yields per step [index of the prompt => its new token]; a sequence that gave one of
     * $sampling['stop'], or $maxNew tokens, is done. Needs slot pools (a model loaded with slots: at least as many as prompts).
     *
     * On ggml-cuda the tokens stay on the device and feed the next step, which is queued while this one computes (as generate() does for one
     * sequence alone: the host reads each step one behind, and a stop token costs the step queued after it). generate() in fibers coalesces
     * calls that arrive on their own; this is for when they all start together, without a fiber or a wake-up per sequence and step.
     *
     * @param list<list<int>> $prompts
     * @return \Generator<int, array<int, int>>
     */
    public function generateBatch(array $prompts, int $maxNew, array $sampling = []): \Generator
    {
        if ($this->slots <= 0) {
            throw new \LogicException('generateBatch() runs the sequences in slot pools: load the model with slots (slots: ' . max(1, count($prompts)) . ')');
        }
        if ((float)($sampling['temperature'] ?? 0.0) > 0) {
            throw new \LogicException('generateBatch() is greedy: sample with generate(), one sequence a call');
        }
        $stop = $sampling['stop'] ?? [];
        $prompts = array_values($prompts);
        foreach ($prompts as $k => $p) {
            if (!$p) throw new \InvalidArgumentException("generateBatch(): prompt $k is empty: give at least one token");
            if (count($p) > $this->maxLen) throw new \OverflowException("Prompt $k of " . count($p) . " tokens in a context of {$this->maxLen}: make the Generator with a larger maxLen (its second argument), or shorten the prompt");
        }
        if (!$prompts || $maxNew < 1) return;
        $this->active += count($prompts);
        try {
            $slots = $this->acquireSlots(count($prompts));
        } catch (\Throwable $e) {
            $this->active -= count($prompts);
            throw $e;
        }
        try {
            $pos = $feed = [];
            foreach ($prompts as $k => $p) {   // the prompts through their slots, a chunk at a time (no answer wanted), all but the last token
                $seq = (object)['position' => 0, 'slotT' => self::scalar($slots[$k]), 'posT' => self::scalar(0), 'nextT' => self::scalar(0), 'topV' => null, 'topI' => null, 'logitsT' => null, 'into' => []];
                $feed[$k] = array_pop($p);
                for ($i = 0; $i < count($p);) {
                    $t = $this->piece(count($p) - $i);
                    $this->runInSlot($seq, array_slice($p, $i, $t), 'none');
                    $i += $t;
                }
                $this->leavePieces($seq);
                $pos[$k] = $seq->position;
            }
            $pipe = $this->devicePipelined(null);
            $given = 0;
            while ($feed && $given < $maxNew) {   // the rows still generating: one composition until one of them stops
                $live = array_keys($feed);
                $r = count($live);
                $ints = fn(array $v) => Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [count($v)]);
                $slotT = $ints(array_map(fn($k) => $slots[$k], $live));
                $posT = $ints(array_map(fn($k) => $pos[$k], $live));
                $tk = [$ints(array_fill(0, $r, 0)), $ints(array_fill(0, $r, 0))];
                if ($pipe) $tk = [$tk[0]->to($this->device), $tk[1]->to($this->device)];
                $into = [];
                foreach ($this->state as $name => $t) $into["out.$name"] = $t;
                $tkIn = [$tk[0]->buffer->view(DType::Int64, [$r, 1]), $tk[1]->buffer->view(DType::Int64, [$r, 1])];
                $calls = [];   // (ternary round 10) the composition's prepared calls, one per pair of token tensors: the position written in place
                $queue = function (Tensor $tokens, Tensor $next) use (&$pos, &$calls, $live, $posT, $slotT, $into, $pipe) {
                    $this->sync();
                    foreach ($live as $j => $k) {
                        if ($pos[$k] + 1 > $this->maxLen) throw new \OverflowException("The context of {$this->maxLen} tokens is full: make the Generator with a larger maxLen (its second argument)");
                        $posT[$j] = $pos[$k]++;
                    }
                    $was = \Skein\defer_runs($pipe);
                    try {
                        $key = spl_object_id($tokens) . '>' . spl_object_id($next);
                        if (!isset($calls[$key])) { $calls[$key] = $this->project->prepare($this->graph, $into + ['next' => $next], ['positions' => $posT, 'slots' => $slotT, 'tokens' => $tokens] + $this->state); $this->prepared++; }
                        $calls[$key]->run();
                    } finally {
                        \Skein\defer_runs($was);
                    }
                    if ($pipe) $this->deviceSteps++;
                };
                $queue($ints(array_map(fn($k) => $feed[$k], $live))->buffer->view(DType::Int64, [$r, 1]), $tk[0]);
                for ($a = 0;; $a = 1 - $a) {
                    $more = $pipe && $given + 1 < $maxNew;
                    if ($more) $queue($tkIn[$a], $tk[1 - $a]);
                    if ($pipe) \Skein\ready($tk[$a]);
                    $got = ($pipe ? $tk[$a]->to(\Buffers\CpuDevice::get()) : $tk[$a])->jsonSerialize();
                    $out = [];
                    $stopped = false;
                    foreach ($live as $j => $k) {
                        if (!isset($feed[$k])) continue;   // (stopped at the step before: this one was queued with its row)
                        $out[$k] = $feed[$k] = (int)$got[$j];
                        if (in_array($out[$k], $stop, true)) { unset($feed[$k]); $stopped = true; }
                    }
                    yield $out;
                    $given++;
                    if ($given >= $maxNew || !$feed) return;
                    if (!$more) {
                        if ($stopped || !$pipe) break;   // (nothing queued: the rows that go on as a composition of their own; without the device loop every step so)
                        continue;
                    }
                    if ($stopped) {   // the step queued with the stopped rows gives the others' next tokens; then the rows that go on
                        \Skein\ready($tk[1 - $a]);
                        $got = $tk[1 - $a]->to(\Buffers\CpuDevice::get())->jsonSerialize();
                        $out = [];
                        foreach ($live as $j => $k) {
                            if (!isset($feed[$k])) continue;
                            $out[$k] = $feed[$k] = (int)$got[$j];
                            if (in_array($out[$k], $stop, true)) unset($feed[$k]);
                        }
                        yield $out;
                        $given++;
                        break;
                    }
                }
            }
        } catch (\Throwable $e) {
            $failed = true;
            throw $e;
        } finally {
            $this->active -= count($prompts);
            if ($failed ?? false) $this->clearSlots($slots);
            $this->releaseSlots($slots);
        }
    }

    private function nextInSlot(object $seq, int|array $token, ?Sampler $sampler): int
    {
        $token = (array)$token;   // (the last chunk of a prompt, or one token)
        if ($sampler === null && $this->sampleK === 0) {
            return $this->runInSlot($seq, $token, 'next');
        }
        if ($this->sampleK > 0) {
            $this->runInSlot($seq, $token, 'top');
            [$v, $ix] = [$seq->topV->jsonSerialize()[0], $seq->topI->jsonSerialize()[0]];
            return $sampler === null ? (int)$ix[0] : $sampler->sampleCandidates($v, $ix);
        }
        if ($this->samplesOnDevice($sampler)) {   // (round 96) the same sampler as the device loop's: the same tokens for a seed
            if ($this->fgraph === null) {
                $this->runInSlot($seq, $token, 'logitsDev');
                $this->sampleOnDevice($seq, $sampler, $seq->nextT, $seq->position - 1);
                return (int)$seq->nextT[0];
            }
            // (compiler 4) the flat batch: its logits on the host, sampled by the device sampler's graph and uniform number all the same (the host
            // sampler's draws differ: a seed's tokens were not the device loop's, DeviceLoopTest)
            $this->runInSlot($seq, $token, 'logits');
            $this->sampleOnDevice($seq, $sampler, $seq->nextT, $seq->position - 1, $seq->logitsT);
            return (int)$seq->nextT[0];
        }
        $this->runInSlot($seq, $token, 'logits');
        return $sampler->sample($seq->logitsT);
    }

    /** $tokens through the batch form for the sequence $seq (one row): its slot's states advance; $want: 'next' (returned), 'top', 'logits' or 'none' */
    private function runInSlot(object $seq, array $tokens, string $want): int
    {
        $this->sync();
        $n = count($tokens);
        if ($seq->position + $n > $this->maxLen) {
            throw new \OverflowException("The context of {$this->maxLen} tokens is full: reset() the Generator, or make it with a larger maxLen (its second argument)");
        }
        if ($this->flatGraph() !== null) return $this->runFlat($seq, $tokens, $want);   // (compiler 4, item 1+4)
        // (round 88) a sequence's inputs and destinations are made once and its scalars written in place: per call only what a row needs (a batched decode
        // built two arrays of about 50 states and three tensors per token)
        $seq->posT[0] = $seq->position;
        if ($n > 1 && $n <= $this->chunk && $this->embedInGraph && $this->paddedGraph() !== null) {
            // (compiler round 4, item 0) a prompt's piece padded to a compiled size (padTo()): one plan for its outputs, whatever the piece wants
            $this->landSizes();
            $sz = self::padTo($n, $this->pieceSizes, $this->chunk, $this->cacheLen - $seq->position);
            $alone = $this->active === 1 && $this->decoding === 0;
            $t0 = hrtime(true);
            $this->project->computeInto($this->pgraph, $this->pieceInto($seq), $this->pieceInputs($seq, $tokens, $sz));
            $ms = (hrtime(true) - $t0) / 1e6;
            $seq->batchedP = true;   // (leavePieces() when its prompt is done)
            if (in_array($sz, $this->pieceList, true)) {   // (not a piece near the end of the context, run at its own length)
                if (!in_array($sz, $this->pieceSizes, true)) $this->pieceSizes[] = $sz;   // (the run compiled it: the chunk, after the graph was made again)
                if ($alone) $this->pieceTimed($sz, $ms);
            }
            if ($want === 'logits') $seq->logitsT = $seq->logitsDev->buffer->device->hostAccessible ? $seq->logitsDev : $seq->logitsDev->to(\Buffers\CpuDevice::get());
            $seq->position += $n;
            return $want === 'next' ? (int)$seq->nextT[0] : 0;
        }
        if ($this->embedInGraph && $n === 1) {
            if (!isset($seq->ins)) {
                $tok = new Buffer(8);
                $seq->tokFlat = $tok->view(DType::Int64, [1]);
                $seq->ins = ['positions' => $seq->posT, 'slots' => $seq->slotT, 'tokens' => $tok->view(DType::Int64, [1, 1])] + $this->state;
            }
            $seq->tokFlat[0] = $tokens[0];
            $inputs = $seq->ins;
        } else {
            $inputs = ['positions' => $seq->posT, 'slots' => $seq->slotT] + $this->state;
            if ($this->embedInGraph) {
                $inputs['tokens'] = Buffer::fromString(pack('q*', ...$tokens))->view(DType::Int64, [1, $n]);
            } else {
                $rows = $this->model->weights->rows($this->model->embeddingTable(), $tokens, [1, $n, $this->model->hiddenSize()]);
                if ($rows->dtype !== $this->model->dtype) $rows = \Skein\internal\reference()->compute(new Graph(['e' => new Cast($rows, $this->model->dtype)]))[0];
                $inputs['embeds'] = $rows;
            }
        }
        if (!isset($seq->into[$want])) {
            $into = [];
            foreach ($this->state as $k => $t) {
                $into["out.$k"] = $t;   // (the pools are written in place: every sequence's runs write into the same tensors)
            }
            if ($want === 'top') {
                $into['top.values'] = $seq->topV;
                $into['top.indices'] = $seq->topI;
            } elseif ($want === 'logitsDev') {
                $into['logits'] = $seq->logitsDev ??= (new Buffer(4 * $this->model->vocabSize()))->view(DType::Float32, [1, $this->model->vocabSize()])->to($this->device);
            } elseif ($want === 'logits') {
                $seq->logitsT ??= (new Buffer(4 * $this->model->vocabSize()))->view(DType::Float32, [1, $this->model->vocabSize()]);
                $into['logits'] = $seq->logitsT;
            } else {
                $into['next'] = $seq->nextT;
            }
            $seq->into[$want] = $into;
        }
        $into = $seq->into[$want];
        if ($this->embedInGraph && $n === 1) {
            // (ternary round 9) a decode step: the sequence's prepared call (Project::prepare()), its inputs and destinations handed over once, the
            // token and position written in place (a computeInto() handed over the 27B's 131 inputs and 129 destinations each step)
            if (($seq->callsOf ?? null) !== $this->graph) { $seq->calls = []; $seq->callsOf = $this->graph; }
            if (!isset($seq->calls[$want])) { $seq->calls[$want] = $this->project->prepare($this->graph, $into, $inputs); $this->prepared++; }
            $seq->calls[$want]->run();
        } else {
            $this->project->computeInto($this->graph, $into, $inputs);
        }
        $seq->batched = true;   // (its caller is expected back with its next call: leave() when it ends)
        $seq->position += $n;
        return $want === 'next' ? (int)$seq->nextT[0] : 0;
    }

    /** (compiler 4, item 1+4) the flat token batch's graph beside the step graph (made again with it), or null */
    private function flatGraph(): ?Graph
    {
        if (!$this->flatMade || $this->graph === null) return null;
        if ($this->fgraphOf !== $this->graph) {
            $this->fgraphOf = $this->graph;
            $this->flatReady = $this->flatReadying = $this->flatReadyFailed = [];
            try {
                $this->fgraph = $this->side($this->model->flatDecoder($this->cacheLen, $this->poolRows, $this->poolRows, $this->sampleK)->withDimensions(['tokens' => $this->flatBound]));
            } catch (\LogicException) {   // (a recipe or another form without it: the step graph's runs, the spare row unused)
                $this->fgraph = null;
                $this->flatMade = false;
            }
        }
        return $this->fgraph;
    }

    /**
     * (compiler 4, item 1+4) $tokens of $seq through the flat token batch: queued, and run by the sequence that drives the passes (this one, when none
     * does; else it waits, in its fiber, until its tokens have run or the driving is handed to it). Returns as runInSlot()
     */
    private function runFlat(object $seq, array $tokens, string $want): int
    {
        $req = (object)['seq' => $seq, 'tokens' => $tokens, 'want' => $want, 'done' => 0, 'finished' => false, 'drive' => false, 'pair' => null, 'error' => null, 'result' => 0];
        $this->flatQueue[] = $req;
        unset($this->flatBack[spl_object_id($seq)]);
        if ($this->flatDriving) {
            $waiter = \Skein\waiter();
            if ($waiter === null || \Fiber::getCurrent() === null) throw new \LogicException('Generator: a sequence joins the flat batch of others only inside a Fiber with a waiter (Skein\setup_async())');
            $req->pair = stream_socket_pair(STREAM_PF_UNIX, STREAM_SOCK_STREAM, STREAM_IPPROTO_IP);
            stream_set_blocking($req->pair[0], false);
            try {
                while (!$req->finished && !$req->drive) {
                    $waiter($req->pair[0]);
                    while (($r = fread($req->pair[0], 64)) !== false && $r !== '') {}   // (drained)
                }
            } finally {
                fclose($req->pair[0]);
                fclose($req->pair[1]);
                $req->pair = null;
            }
        }
        if (!$req->finished) {   // (it drives: until its own tokens have run, then the driving goes to the first still waiting)
            $this->flatDriving = true;
            try {
                while (!$req->finished) { $this->flatGather(); $this->flatPass(); }
            } finally {
                $this->flatDriving = false;
                foreach ($this->flatQueue as $r) if ($r !== $req && !$r->finished) { $this->flatDriving = true; $r->drive = true; if ($r->pair) fwrite($r->pair[1], 'x'); break; }
            }
        }
        if ($req->error !== null) throw $req->error;
        return $req->result;
    }

    /**
     * (compiler 4, item 1+4) the inputs and destinations of a pass: $rows the sequences' (slot, position, tokens, logits wanted), then rows of no tokens
     * at the spare row up to the pools' rows; the first of them takes $pad tokens (the count bucketed: fewer counts, each made once). @return array{array, array}
     */
    private function flatIo(array $rows, int $pad = 0): array
    {
        $spare = $this->poolRows - count($rows);
        $R = $this->poolRows;
        $toks = $tpos = $pos = $sl = $last = []; $st = [0];
        $logits = false;
        foreach ($rows as $r) {
            foreach ($r->tokens as $i => $t) { $toks[] = $t; $tpos[] = $r->pos + $i; }
            $pos[] = $r->pos; $sl[] = $r->slot; $st[] = count($toks); $last[] = count($toks) - 1;
            $logits = $logits || $r->logits;
        }
        // (padding: rows at the spare row from position 0, its writes land there; one token a row, the rest in the last row. A pass of decoding rows
        // padded so is one of single tokens, as an unpadded one: the attention of a prompt's tokens is cut from it (LenView::prompts), and its CUDA
        // graph is the one Project::readyInBackground() made for that count)
        for ($k = 0; $k < $spare; $k++) {
            $take = $k < $spare - 1 ? min(1, $pad) : $pad;
            for ($i = 0; $i < $take; $i++) { $toks[] = 0; $tpos[] = $i; }
            $pad -= $take;
            $pos[] = 0; $sl[] = $this->slots; $st[] = count($toks); $last[] = 0;
        }
        $N = count($toks);
        $I = fn(array $v, ?array $sh = null) => Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, $sh ?? [count($v)]);
        $in = array_intersect_key(['tokens' => $I($toks, [1, $N]), 'tpos' => $I($tpos, [1, $N]), 'positions' => $I($pos), 'slots' => $I($sl), 'starts' => $I($st), 'last' => $I($last)], $this->fgraph->inputs) + $this->state;   // (tpos: only a model whose layers rotate reads it)
        $into = [];
        foreach ($this->state as $k => $t) $into["out.$k"] = $t;   // (the pools written in place)
        $into['next'] = (new Buffer(8 * $R))->view(DType::Int64, [$R]);
        if ($this->sampleK > 0) {
            $into['top.values'] = (new Buffer(4 * $R * $this->sampleK))->view(DType::Float32, [$R, $this->sampleK]);
            $into['top.indices'] = (new Buffer(8 * $R * $this->sampleK))->view(DType::Int64, [$R, $this->sampleK]);
        }
        if ($logits) $into['logits'] = (new Buffer(4 * $R * $this->model->vocabSize()))->view(DType::Float32, [$R, $this->model->vocabSize()]);
        return [$in, $into];
    }

    /**
     * (compiler 4) The count a pass of $n tokens runs at: the ladder 1, 2, 4, 8, 16, then multiples of 16, at most $bound (the flat graph's, a
     * multiple of 16). Few counts, each with its plan made (and on ggml-cuda its CUDA graph captured) once, before its first pass where possible
     * (flatReadyAll()); the padding a pass runs is at most its tokens up to 16, and 15 tokens above
     */
    public static function flatCount(int $n, int $bound): int
    {
        if ($n > 16) return min($bound, (int)(ceil($n / 16) * 16));
        for ($c = 1; $c < $n; $c *= 2);
        return min($bound, $c);
    }

    /**
     * (compiler 4) The counts of the ladder made ready in the background (Project::readyInBackground(), with passes of padding only: the spare row's,
     * whose writes nothing reads), ascending: a decode step's counts first, the most likely. Those up to the slots' count are waited for (a decode
     * pass of any number of streams fast from its first; small passes, a few ms each); the others land later (flatLanded()), libskein running their
     * preparations when its device is quiet. Inside libskein the backend does what makes a count fast from its first pass (its plan made; on
     * ggml-cuda its CUDA graph captured)
     */
    private function flatReadyAll(): void
    {
        $this->flatReady = $this->flatReadying = $this->flatReadyFailed = [];
        for ($c = 1, $sizes = []; $c <= $this->flatBound; $c = $c < 16 ? $c * 2 : $c + 16) $sizes[] = $c;
        // (the decode counts, up to the slots', with their runs: their CUDA graphs captured. The counts above them only come with prompt tokens, and
        // their passes are long enough that a graph saves little: their plans only. With runs at every count, Qwen4-35B-A3B's Generator held 2.4 GB
        // more than serving ever needed)
        $decode = self::flatCount($this->slots, $this->flatBound);
        if (!$this->prewarmOn) $sizes = array_values(array_filter($sizes, fn($c) => $c <= $decode));   // (the option prewarm => false: the decode counts only)
        foreach ($sizes as $c) {
            [$in, $into] = $this->flatIo([], $c);
            $this->flatReadying[] = [$c, $this->project->readyInBackground($this->fgraph, $into, $in, $c <= $decode)];
        }
        foreach ($this->flatReadying as [$c, $job]) if ($c <= $decode) try { $job->wait(); } catch (\Throwable) {}   // (its error: flatLanded())
        $this->flatLanded();
    }

    /** (compiler 4) the counts made ready since the last look, in the order asked (the compile thread's) */
    private function flatLanded(): void
    {
        while ($this->flatReadying) {
            [$c, $job] = $this->flatReadying[0];
            try {
                if (!$job->done()) break;
                $this->flatReady[$c] = true;
            } catch (\Throwable $e) {   // (not ready: its first pass makes its plan, as without the preparation)
                $this->flatReadyFailed[$c] = $e->getMessage();
            }
            array_shift($this->flatReadying);
        }
        ksort($this->flatReady);
    }

    /**
     * (compiler 4, item 1+4) Before a pass: the sequences the last pass gave a result are woken, and each queues its next token when its fiber runs.
     * The driver yields to them (its waiter on a stream readable at once) while they come back, and stops at the first yield that brings none: a
     * pass then holds every sequence that is ready, not only the first fiber back (8 decoding streams ran 2 passes a step without it)
     */
    private function flatGather(): void
    {
        $waiter = \Skein\waiter();
        if ($waiter === null || \Fiber::getCurrent() === null) { $this->flatBack = []; return; }
        // (two yields in a row that bring none: the event loop may resume this fiber first in the round that wakes the others, and its first
        // yield then returns before they ran: the pass after it held its driver alone, the others a pass later; with 8 streams ending at
        // different steps, 37 passes for 30 steps)
        for ($empty = 0; $this->flatBack && $empty < 2;) {
            $before = count($this->flatBack);
            $pair = stream_socket_pair(STREAM_PF_UNIX, STREAM_SOCK_STREAM, STREAM_IPPROTO_IP);
            fwrite($pair[1], 'x');
            try { $waiter($pair[0]); } finally { fclose($pair[0]); fclose($pair[1]); }
            $empty = count($this->flatBack) >= $before ? $empty + 1 : 0;
        }
        $this->flatBack = [];   // (one not back yet joins a later pass)
    }

    /** (compiler 4, item 1+4) one pass of the flat token batch: the queued sequences' decoding tokens first, then prompt tokens up to the chunk; with
     *  a pause target (pauseMs) and sequences decoding, the prompt tokens whose measured pass is within it (pieceForPause() of the flat passes' times) */
    private function flatPass(): void
    {
        $budget = max(1, min($this->chunk, $this->flatBound - $this->poolRows));
        $members = []; $n = 0;
        foreach ($this->flatQueue as $q) if (!$q->finished && count($q->tokens) - $q->done === 1) { $members[] = [$q, 1]; $n++; }
        $decode = $n;
        if ($this->pauseMs > 0 && $decode > 0 && $budget - $decode > self::PIECE) {
            $budget = $decode + self::pieceForPause($this->flatPassMs, $budget - $decode, $this->pauseMs);
            $this->passAt = hrtime(true);   // (the pass times are read only with a target)
        }
        foreach ($this->flatQueue as $q) {
            $left = count($q->tokens) - $q->done;
            if ($q->finished || $left === 1 || $n >= $budget) continue;
            $take = min($left, $budget - $n);
            $members[] = [$q, $take]; $n += $take;
        }
        $rows = [];
        foreach ($members as [$q, $take]) $rows[] = (object)['slot' => (int)$q->seq->slotT[0], 'pos' => $q->seq->position, 'tokens' => array_slice($q->tokens, $q->done, $take),
            'logits' => $q->want === 'logits' && $q->done + $take === count($q->tokens)];
        $this->flatLanded();
        $N = self::flatCount($n, $this->flatBound);
        if (!isset($this->flatReady[$N])) foreach ($this->flatReady as $c => $_) if ($c >= $n) { $N = $c; break; }   // (one being made ready: a larger ready one meanwhile)
        try {
            [$in, $into] = $this->flatIo($rows, $N - $n);
            $t0 = hrtime(true);
            $this->project->computeInto($this->fgraph, $into, $in);
            if ($this->pauseMs > 0 && $decode > 0 && $n > $decode) $this->flatPassMs[$n - $decode] = (hrtime(true) - $t0) / 1e6;
            $this->flatPasses++;
            $this->flatTokens += $n;
            $this->flatRows += count($members);
            if (count($members) > 1) $this->flatCoalesced++;
            $next = $into['next']->jsonSerialize();
            $tv = isset($into['top.values']) ? $into['top.values']->jsonSerialize() : null;
            $ti = isset($into['top.indices']) ? $into['top.indices']->jsonSerialize() : null;
            $lb = isset($into['logits']) ? $into['logits']->buffer->toString() : null;   // (each sequence's row a buffer of its own: a sampler reads its tensor's whole buffer)
            foreach ($members as $j => [$q, $take]) {
                $q->done += $take;
                $q->seq->position += $take;
                if ($q->done < count($q->tokens)) continue;
                $q->finished = true;
                $this->flatBack[spl_object_id($q->seq)] = true;
                if ($q->want === 'next') $q->result = (int)$next[$j];
                elseif ($q->want === 'top') {
                    $q->seq->topV = Buffer::fromString(pack('g*', ...$tv[$j]))->view(DType::Float32, [1, $this->sampleK]);
                    $q->seq->topI = Buffer::fromString(pack('q*', ...$ti[$j]))->view(DType::Int64, [1, $this->sampleK]);
                } elseif ($q->want === 'logits') {
                    $V = $this->model->vocabSize();
                    $q->seq->logitsT = Buffer::fromString(substr($lb, 4 * $V * $j, 4 * $V))->view(DType::Float32, [1, $V]);
                }
            }
        } catch (\Throwable $e) {   // (the pass's members fail with it; nothing of theirs is counted as run)
            foreach ($members as [$q]) { $q->finished = true; $q->error = $e; }
        }
        foreach ($this->flatQueue as $i => $q) if ($q->finished) { unset($this->flatQueue[$i]); if ($q->pair) fwrite($q->pair[1], 'x'); }
        $this->flatQueue = array_values($this->flatQueue);
    }

    /** (compiler round 4, item 0) the sequence makes no more padded pieces (its prompt is done): it leaves their graph's dynamic batching */
    private function leavePieces(object $seq): void
    {
        if (($seq->batchedP ?? false) && $this->pgraph !== null) {
            $seq->batchedP = false;
            $this->project->leave($this->pgraph);
        }
    }

    private static function scalar(int $v, int $n = 1): Tensor
    {
        return Buffer::fromString(pack('q', $v) . str_repeat("\0", 8 * ($n - 1)))->view(DType::Int64, [$n]);
    }

    /** $dst (host or device memory, fixed address) gets the elements of $src */
    private function put(Tensor $dst, Tensor $src): void
    {
        \Skein\copy_into($dst, $src);
    }

    /** the zeroed state again: a new sequence */
    public function reset(): void
    {
        $this->position = 0;
        $this->ropeOffset = 0;
        if ($this->slots > 0) return;   // (slot pools: every generate() is a sequence of its own from position 0 in a free slot; none is held between them)
        if ($this->device && $this->io === null && $this->mtpK === 0 && $this->slots === 0) {
            // the states are zeroed by a run of the model's project, in its turn (a copy to the device would wait, blocking every fiber, for
            // the run in flight there). (ternary round 2) Every model on a device, not only one in a project of its own: a copy per state
            // (128 on the 27B: two per layer) was a synchronous upload each, 128 of a prefill's 230 stream synchronisations
            $this->zeroGraph ??= $this->model->addTo(new Graph(array_map(fn(Tensor $t) => new Full($t->shape->toArray(), 0, $t->dtype), $this->state)),
                ['backend' => $this->device instanceof \Skein\pjrt\Device ? 'pjrt' : ($this->device instanceof \Skein\node\Device ? 'node' : 'ggml'), 'options' => ['device' => $this->device->name]]);
            $this->project->computeInto($this->zeroGraph, $this->state, []);
            return;
        }
        foreach ($this->model->newState($this->cacheLen) as $k => $fresh) {
            \Skein\copy_into($this->state[$k], $fresh);
        }
    }

    /** the embedding row of a token on the host: the row is read from the file (nothing else of the table is touched) and converted to the compute dtype */
    private function embedRow(int $token): Tensor
    {
        $row = $this->model->weights->row($this->model->embeddingTable(), $token);
        $h = $this->model->hiddenSize();
        $dt = $this->model->dtype;
        if ($row->dtype === $dt) {
            return (new Reshape($row, [1, 1, $h]))->compute();
        }
        $this->embedGraph ??= (function () use ($row, $h, $dt) {
            $x = new \Skein\Input('row', $row->dtype, [$h]);
            return new Graph(['e' => new Cast(new Reshape($x, [1, 1, $h]), $dt)]);   // computed by the reference backend: a row is 10 KB
        })();
        return \Skein\internal\reference()->compute($this->embedGraph, ['row' => $row])[0];
    }

    /**
     * Feeds one token at the next position. Returns the greedy next token, or null when $logits is true (the logits are then in logits()).
     */
    public function step(int $token, bool $logits = false): ?int
    {
        return $this->run([$token], $logits);
    }

    /** a host tensor of $n elements at a fixed address for runs of $n tokens */
    private function tokensOf(int $n): Tensor
    {
        if ($n === 1) return $this->tokenT;
        return $this->tokensBy[$n] ??= self::scalar(0, $n);
    }

    private function embedsOf(int $n): Tensor
    {
        if ($n === 1) return $this->embedsT;
        $h = $this->model->hiddenSize();
        $t = (new Buffer($n * $h * $this->model->dtype->byteSize()))->view($this->model->dtype, [1, $n, $h]);
        return $this->embedsBy[$n] ??= ($this->io ? $t->to($this->io) : $t);
    }

    /** (widen round 3) a graph run beside the step graph (an image prompt's): placed as it is, with the settings sync() gave the step graph
     * (numerics, the tuning's kernels; without them its numerics were the defaults', and a near-tie could give another token) */
    private function side(Graph $g): Graph
    {
        $g = $this->model->addTo($g, $this->where);
        if ($this->applied && ($args = self::addArgs($this->applied))) $this->project->add($g, ...$args);
        return $g;
    }

    /** (widen round 1) the graph of prompts with images (Qwen3_5::mropeDecoder()), made at the first MultimodalPrompt */
    private ?Graph $mgraph = null;
    /** (widen round 3) the sequence's rotary position minus its cache position (the gaps of its images: MultimodalPrompt::shift()), and the
     * decoder that takes it (Qwen3_5::decoderWithRopeOffset()), run while it is not 0 */
    private int $ropeOffset = 0;
    private ?Graph $ograph = null;

    /**
     * The head of a MultimodalPrompt (its tokens up to the end of its last image) through mropeDecoder(), a chunk at a time: the tokens' embedding rows
     * with the images' embeddings in place of their placeholders, and the M-RoPE positions from the sequence's position plus its offset; then the
     * offset is lowered by shift(), and the tokens after the head run through decoderWithRopeOffset() where transformers puts them (MultimodalPrompt).
     */
    private function feedMultimodal(MultimodalPrompt $p): void
    {
        if (!$this->model instanceof Qwen3_5) throw new \LogicException('A prompt with images needs a model with M-RoPE (Qwen3_5), not ' . get_class($this->model));
        if ($this->slots > 0 || $this->mtpK > 0) throw new \LogicException('Prompts with images are not implemented for slot pools (the model\'s setting slots) or speculative decoding (the option mtp) yet: make the Generator of a model loaded without them');
        $this->sync();
        $this->mgraph ??= $this->side($this->model->mropeDecoder($this->cacheLen));
        $n = $p->headLength();
        $s = $this->position + $this->ropeOffset;
        $h = $this->model->hiddenSize();
        $ref = \Skein\internal\reference();
        $f32 = fn(Tensor $t) => $t->dtype === DType::Float32 ? $t : $ref->compute(new Graph(['e' => new Cast($t, DType::Float32)]))[0];
        for ($i = 0; $i < $n; $i += $len) {
            $len = min($this->chunk, $n - $i);
            $bytes = (new Contiguous($f32($this->model->weights->rows($this->model->embeddingTable(), array_slice($p->ids, $i, $len), [1, $len, $h]))))->compute()->buffer->toString();
            foreach ($p->images as [$at, $e]) {   // the image rows that fall in this chunk
                [$a, $b] = [max($at, $i), min($at + $e->shape[0], $i + $len)];
                if ($a >= $b) continue;
                $img = (new Contiguous($f32($e)))->compute()->buffer->toString();
                $bytes = substr_replace($bytes, substr($img, 4 * $h * ($a - $at), 4 * $h * ($b - $a)), 4 * $h * ($a - $i), 4 * $h * ($b - $a));
            }
            $embeds = Buffer::fromString($bytes)->view(DType::Float32, [1, $len, $h]);
            if ($this->model->dtype !== DType::Float32) $embeds = $ref->compute(new Graph(['e' => new Cast($embeds, $this->model->dtype)]))[0];
            $pos = '';
            foreach ($p->positions as $c) $pos .= pack('q*', ...array_map(fn($v) => $v + $s, array_slice($c, $i, $len)));
            $this->run([], false, [$embeds, Buffer::fromString($pos)->view(DType::Int64, [3, $len])]);
        }
        // the tokens after the head, and every later one, at their cache position plus the offset: where transformers' get_rope_index puts
        // them over the whole sequence
        $this->ropeOffset -= $p->shift();
    }

    /** $tokens through decoder() at the next position: the states advance by count($tokens); the outputs of the last token (see step()). $mm: the embeddings and M-RoPE positions of a MultimodalPrompt's chunk instead (mropeDecoder()) */
    private function run(array $tokens, bool $logits = false, ?array $mm = null): ?int
    {
        if ($this->slots > 0) {
            throw new \LogicException("step() and feed() drive one sequence, and this Generator serves a pool of {$this->slots} slots (the model's setting slots): use generate(), or make the Generator of a model loaded without slots");
        }
        $this->sync();
        $n = $mm ? $mm[0]->shape[1] : count($tokens);
        if ($this->position + $n > $this->maxLen) {
            throw new \OverflowException("The context of {$this->maxLen} tokens is full: reset() the Generator, or make it with a larger maxLen (its second argument)");
        }
        $this->put($this->positionT, self::scalar($this->position));
        $inputs = ['position' => $this->positionT] + $this->state;
        if ($mm) {
            $inputs['embeds'] = $mm[0];
            $inputs['rope_positions'] = $mm[1];
        } elseif ($this->embedInGraph) {
            $this->put($this->tokensOf($n), Buffer::fromString(pack('q*', ...$tokens))->view(DType::Int64, [$n]));
            $inputs['tokens'] = $this->tokensOf($n);
        } else {
            $rows = $n === 1 ? $this->embedRow($tokens[0])
                : $this->model->weights->rows($this->model->embeddingTable(), $tokens, [1, $n, $this->model->hiddenSize()]);   // (read and dequantised in one go)
            if ($n > 1 && $rows->dtype !== $this->model->dtype) $rows = \Skein\internal\reference()->compute(new Graph(['e' => new Cast($rows, $this->model->dtype)]))[0];
            $this->put($this->embedsOf($n), $rows);
            $inputs['embeds'] = $this->embedsOf($n);
        }
        $into = [];
        foreach (($this->spare ?? $this->state) as $k => $t) {
            $into["out.$k"] = $t;
        }
        if ($this->sampleK > 0) {
            if ($logits) {
                throw new \LogicException('The full logits are not computed with the sampleK option: use candidates()');
            }
            $into['top.values'] = $this->topV;
            $into['top.indices'] = $this->topI;
        } elseif ($logits) {
            $this->logitsT ??= (function () {
                $t = (new Buffer(4 * $this->model->vocabSize()))->view(DType::Float32, [1, $this->model->vocabSize()]);
                return $t;
            })();
            $into['logits'] = $this->logitsT;
        } else {
            $into['next'] = $this->nextT;
        }
        $graph = $this->graph;
        if ($mm) $graph = $this->mgraph;
        elseif ($this->ropeOffset !== 0) {
            $this->ograph ??= $this->side($this->model->decoderWithRopeOffset($this->cacheLen, $this->embedInGraph, $this->sampleK));
            $inputs['rope_offset'] = Buffer::fromString(pack('q', $this->ropeOffset))->view(DType::Int64, [1]);
            $graph = $this->ograph;
        }
        $this->project->computeInto($graph, $into, $inputs);
        if ($this->settle > 0 && $graph === $this->graph) {
            // the plan the placement runs for states already in device memory can put a stage boundary a layer away from the plan made for the
            // fresh states (the memory and the moves it counts differ): the states follow it, else one would cross between devices at every step
            $this->settle--;
            $plan = $this->project->placement($this->graph);
            $moved = false;
            foreach ($this->state as $k => $t) {
                $want = isset($plan['inputs'][$k]) ? self::deviceOf($plan['inputs'][$k]['backend'], $plan['inputs'][$k]['device']) : null;
                if (($want?->name ?? 'cpu') !== ($t->buffer->device->hostAccessible ? 'cpu' : $t->buffer->device->name)) {
                    $inPlace = $this->spare !== null && $this->spare[$k] === $t;
                    $this->state[$k] = $t->to($want ?? \Buffers\CpuDevice::get());
                    if ($this->spare !== null) {
                        $this->spare[$k] = $inPlace ? $this->state[$k] : $this->spare[$k]->to($want ?? \Buffers\CpuDevice::get());
                    }
                    $moved = true;
                }
            }
            if (!$moved) {
                $this->settle = 0;
            }
        }
        if ($this->spare !== null) {
            [$this->state, $this->spare] = [$this->spare, $this->state];
        }
        $this->position += $n;
        if ($this->sampleK > 0) {
            return (int)$this->candidates()[1][0];
        }
        if ($logits) {
            return null;
        }
        return (int)($this->io ? $this->nextT->to(\Buffers\CpuDevice::get()) : $this->nextT)[0];
    }

    /** with the sampleK option: the K highest logits of the last step, best first, and their token ids (the only things that left the device). @return array{list<float>, list<int>} */
    public function candidates(): array
    {
        $h = fn(Tensor $t) => $this->io ? $t->to(\Buffers\CpuDevice::get()) : $t;
        return [$h($this->topV)->jsonSerialize()[0], $h($this->topI)->jsonSerialize()[0]];
    }

    /** the logits of the last step(…, true): a host Float32 tensor [1, vocab] */
    public function logits(): Tensor
    {
        $l = $this->logitsT ?? throw new \LogicException('No logits: call step() with $logits = true');
        return $l;
    }

    /**
     * The tokens of the next run of a prompt with $left tokens to go: a whole chunk, else the most of them in multiples of PIECE, else all of them
     * (bucketed, a backend compiling per shape: the largest power of two). While other sequences of the pools decode, at most turnPiece()'s.
     */
    private function piece(int $left): int
    {
        $t = min($this->chunk, $left);
        if ($this->paddedGraph() !== null) {   // (compiler round 4, item 0) any number of tokens: the run pads them (pieceSize())
            return $this->pauseMs > 0 && $this->decoding > 0 && $t > self::PIECE ? min($t, $this->turnPiece()) : $t;
        }
        if ($this->bucketed) {
            $p = 1;
            while ($p * 2 <= $t) $p *= 2;
            return $p;
        }
        if ($this->pauseMs > 0 && $this->decoding > 0 && $t > self::PIECE) $t = min($t, $this->turnPiece());   // (no target: the stats are not read)
        // (compiler round 4) the step graph is planned once for every count up to its bound: the fewest runs of at most a chunk, the tokens spread
        // evenly over them (1,300 at a chunk of 1,024: 650 and 650)
        if ($t < min($this->chunk, $left)) return $t;   // (turnPiece()'s)
        $runs = intdiv($left + $this->chunk - 1, $this->chunk);
        return intdiv($left + $runs - 1, $runs);
    }

    /**
     * (compiler round 4, item 0) The size a piece of $n tokens runs as: the smallest of the compiled $sizes and the chunk that is at least $n and
     * at most $room (the positions left in the sequence's cache: a padded token writes its key there); $n itself when none is (near the end of the
     * context: a plan of that length). The one place the size is chosen.
     */
    public static function padTo(int $n, array $sizes, int $chunk, int $room): int
    {
        $best = null;
        foreach ([$chunk, ...$sizes] as $s) {
            if ($s >= $n && $s <= $chunk && $s <= $room && ($best === null || $s < $best)) $best = $s;
        }
        return $best ?? $n;
    }

    /** (compiler round 4, item 0) the sizes of padded pieces for a chunk of $chunk tokens in the order they are compiled: $chunk, $chunk/2 ... 2 (a piece of 1 token is the decode step's) */
    public static function pieceOrder(int $chunk): array
    {
        $o = [];
        for ($s = $chunk; $s >= 2; $s = intdiv($s, 2)) $o[] = $s;
        return $o;
    }

    /**
     * (compiler round 4, item 0) The list $sizes (largest first) less the sizes that are not worth their plan: the first size whose measured pass
     * is no faster than the next larger one's ($ms: size => ms, measured passes only) is dropped, and every size below it (a smaller piece would pad
     * to it and take as long). The device is then busy with the weights, not the tokens; the larger size is as fast.
     */
    public static function prunedSizes(array $sizes, array $ms): array
    {
        for ($i = 1; $i < count($sizes); $i++) {
            if (isset($ms[$sizes[$i]], $ms[$sizes[$i - 1]]) && $ms[$sizes[$i]] >= $ms[$sizes[$i - 1]]) return array_slice($sizes, 0, $i);
        }
        return $sizes;
    }

    /** (compiler round 4, item 0) the padded step graph of prompt pieces (made again with the step graph), null: none (no padded form, a pipeline, pjrt, embeddings given) */
    private function paddedGraph(): ?Graph
    {
        if ($this->pgraphOf !== $this->graph) {
            $this->pgraphOf = $this->graph;
            $this->pgraph = null;
            foreach ($this->pieceQueued as $c) $c->cancel();   // (the step graph made again: the sizes of the old one are not wanted)
            $this->pieceSizes = $this->pieceList = $this->pieceRuns = $this->pieceBest = $this->pieceMs = $this->pieceQueued = [];
            $this->pieceListFor = 0;
            $made = $this->padMade;
            $this->padMade = null;
            if ($this->slots > 0 && !$this->flatMade && $this->graph !== null && $this->embedInGraph && !$this->bucketed && !isset($this->where['options']['devices'])
                && ($g = ($made[0] ?? null) === $this->model && $made[1] === $this->slots ? $made[2] : $this->model->padded($this->cacheLen, true, $this->sampleK, $this->slots)) !== null) {
                // (a piece is one sequence's [1, s] tokens: batch 1. The plan sizes each value at its dimensions' maximum, so a bound of the slots
                // planned a piece's values for slots x s tokens: 83 MB against 19.7 MB at 256 tokens with 4 slots of qwen3_5-tiny, and C = 64 on the
                // 35B with 16 slots. The state pools are inputs as before; pieces of two prompts no longer coalesce into one pass)
                $this->pgraph = $this->side($g->withDimensions(['batch' => 1, 'seq' => $this->seqBound]));
            }
        }
        if ($this->pgraph !== null && $this->pieceListFor !== $this->chunk) {   // (the chunk changed: the list of its sizes; the compiled ones stay)
            $this->pieceListFor = $this->chunk;
            $saved = ($f = $this->piecesFile()) && is_file($f) ? json_decode((string)file_get_contents($f), true) : null;
            $this->pieceList = is_array($saved['sizes'] ?? null) && ($saved['sizes'][0] ?? null) === $this->chunk ? array_map('intval', $saved['sizes']) : self::pieceOrder($this->chunk);
        }
        return $this->pgraph;
    }

    /** (compiler round 4, item 0) the file of the list kept for this program (the model, its numerics, the step graph's form), device and build */
    private function piecesFile(): ?string
    {
        if ($this->pgraph === null) return null;
        $key = implode('|', [$this->model->tuneKey(), $this->model->numerics, $this->where['backend'], json_encode($this->where['options']), "slots {$this->slots}",
            "cache {$this->cacheLen}", "sampleK {$this->sampleK}", "chunk {$this->chunk}", phpversion('skein'), \Skein\devices_fingerprint()]);
        return $this->cacheDir . '/pieces/' . sha1($key) . '.json';
    }

    /** the inputs of a padded piece of $s tokens ($n valid) of the sequence $seq (its slot and position) */
    private function pieceInputs(object $seq, array $tokens, int $s): array
    {
        $n = count($tokens);
        return ['positions' => $seq->posT, 'slots' => $seq->slotT, 'tokens' => Buffer::fromString(pack('q*', ...array_pad($tokens, $s, 0)))->view(DType::Int64, [1, $s]),
            'valid' => self::scalar($n)] + $this->state;
    }

    /** the outputs of every padded piece (one plan per size: the states in place, the next token, the logits on the device, the top K) */
    private function pieceInto(object $seq): array
    {
        if (!isset($seq->pinto)) {
            $into = [];
            foreach ($this->state as $k => $t) $into["out.$k"] = $t;
            $into['next'] = $seq->nextT;
            $v = $this->model->vocabSize();
            $l = (new Buffer(4 * $v))->view(DType::Float32, [1, $v]);
            $into['logits'] = $seq->logitsDev ??= ($this->device && !$this->device->hostAccessible ? $l->to($this->device) : $l);
            if ($this->sampleK > 0) {
                $into['top.values'] = $seq->topV ??= (new Buffer(4 * $this->sampleK))->view(DType::Float32, [1, $this->sampleK]);
                $into['top.indices'] = $seq->topI ??= (new Buffer(8 * $this->sampleK))->view(DType::Int64, [1, $this->sampleK]);
            }
            $seq->pinto = $into;
        }
        return $seq->pinto;
    }

    /** (compiler round 4, item 0) the padded piece of $s tokens compiled (Project::compile(): nothing runs), blocking */
    private function compileSize(int $s): void
    {
        $seq = (object)['position' => 0, 'slotT' => self::scalar(0), 'posT' => self::scalar(0), 'nextT' => self::scalar(0)];
        $t0 = hrtime(true);
        $this->project->compile($this->pgraph, $this->pieceInputs($seq, [0], $s), array_keys($this->pieceInto($seq)));
        $this->pieceCompileMs += (hrtime(true) - $t0) / 1e6;
        if (!in_array($s, $this->pieceSizes, true)) $this->pieceSizes[] = $s;
    }

    /**
     * (compiler 4, item ii) The sizes of the list not compiled yet (largest first, at most maxLen) queued on libskein's compile thread
     * (Project::compileInBackground()): each lands in pieceSizes when it is there (landSizes()). The calling thread goes on.
     */
    private function queueSizes(): void
    {
        if ($this->paddedGraph() === null || !$this->prewarmOn) return;   // (the option prewarm => false: no sizes but the chunk)
        $seq = (object)['position' => 0, 'slotT' => self::scalar(0), 'posT' => self::scalar(0), 'nextT' => self::scalar(0)];
        $outs = array_keys($this->pieceInto($seq));
        foreach ($this->pieceList as $sz) {
            if ($sz > $this->maxLen || in_array($sz, $this->pieceSizes, true) || isset($this->pieceQueued[$sz])) continue;
            $this->pieceQueued[$sz] = $this->project->compileInBackground($this->pgraph, $this->pieceInputs($seq, [0], $sz), $outs);
        }
    }

    /**
     * (compiler 4, item ii) The queued sizes whose compile has ended, in pieceSizes. A size the device cannot hold ends the queue quietly, as
     * prewarm() did (the sizes after it are dropped); any other failure goes to the caller. $wait: wait for each (prewarm()). @return int the sizes landed
     */
    private function landSizes(bool $wait = false): int
    {
        $n = 0;
        foreach ($this->pieceQueued as $sz => $c) {
            try {
                if ($wait) $c->wait();
                if (!$c->done()) continue;
            } catch (\Throwable $e) {
                if (!$e instanceof \Skein\DoesNotFitException) { unset($this->pieceQueued[$sz]); throw $e; }
                foreach ($this->pieceQueued as $q) $q->cancel();
                $this->pieceQueued = [];
                return $n;
            }
            unset($this->pieceQueued[$sz]);
            if (in_array($sz, $this->pieceList, true) && !in_array($sz, $this->pieceSizes, true)) { $this->pieceSizes[] = $sz; $n++; $this->prewarmPlans++; }
        }
        return $n;
    }

    /**
     * (compiler round 4, item 0) When the Generator is made (and its pools again): the chunk's padded piece compiled, so a prompt's tail pads to it
     * until smaller sizes are compiled. The chunk is at most max_batch_tokens, the sizing's (sizing(): the placement's figures for that many tokens
     * a run, issue #27 at the plan), so it is not measured again or halved here: a chunk that does not fit is refused at its plan
     */
    private function compileChunk(): void
    {
        if ($this->flatGraph() !== null) {   // (compiler 4, item 1+4) the flat batch's one plan, for every count up to its bound
            $t0 = hrtime(true);
            [$in, $into] = $this->flatIo([(object)['slot' => $this->slots, 'pos' => 0, 'tokens' => array_fill(0, 8, 0), 'logits' => false]]);
            $this->project->compile($this->fgraph, $in, array_keys($into));
            $this->flatReadyAll();
            $this->pieceCompileMs += (hrtime(true) - $t0) / 1e6;
            return;
        }
        if ($this->paddedGraph() === null) return;
        $this->compileSize($this->chunk);
        $this->queueSizes();
    }

    /**
     * (compiler round 4, item 0) a padded piece's pass alone took $ms: its time is the least of its passes after its first, once three are timed; the
     * list pruned by those times, and saved when it changes
     */
    private function pieceTimed(int $s, float $ms): void
    {
        $this->pieceRuns[$s] = ($this->pieceRuns[$s] ?? 0) + 1;
        if ($this->pieceRuns[$s] < 2) return;   // (its first pass: weights and buffers moved in, not the plan's time)
        $this->pieceBest[$s] = min($this->pieceBest[$s] ?? INF, $ms);
        if ($this->pieceRuns[$s] < 4) return;   // (one pass of a busy device decided nothing: ggml-cpu under load ran a pass of 32 tokens in 20 ms, of 64 in 15)
        $this->pieceMs[$s] = $this->pieceBest[$s];
        $kept = self::prunedSizes($this->pieceList, $this->pieceMs);
        if ($kept === $this->pieceList) return;
        $this->pieceList = $kept;
        $this->pieceSizes = array_values(array_intersect($this->pieceSizes, $kept));
        if ($f = $this->piecesFile()) {
            @mkdir(dirname($f), 0777, true);
            @file_put_contents("$f.tmp", json_encode(['sizes' => $kept, 'pass_ms' => $this->pieceMs]));
            @rename("$f.tmp", $f);
        }
    }

    /** (ternary round 12) the sequences of the pools past their prompt (decoding), and the batcher's pass times by tokens as last read */
    private int $decoding = 0;
    private array $passMs = [];
    /** the longest a prompt's piece may hold the sequences that decode (option pauseMs, ms; 0: no limit, the default: a target of 300 ms made small
     * pieces under load and cost throughput and time to first token, 28% of the tokens a second at 16 requests on the 27B, issue #7) */
    private float $pauseMs = 0.0;
    private int $passAt = 0;

    /**
     * (issue #7) The most tokens of a prompt's piece while sequences decode. A decode step and a prompt's pass take turns on the device (libskein's
     * batcher), so a decoding sequence's next token comes one prompt pass later: that pass is its pause. The piece is the largest size whose measured pass
     * (the batcher's pass_ms by tokens, never a constant of a device or a model) is within the pause target (option pauseMs); with no stream decoding
     * the chunk is used. See pieceForPause(). The times are read at most four times a second (the stats are a document of every plan).
     */
    private function turnPiece(): int
    {
        $now = hrtime(true);
        if ($now - $this->passAt > 250_000_000) {
            $this->passMs = [];
            foreach ($this->project->stats($this->pgraph ?? $this->graph)['batching']['pass_ms'] ?? [] as $k => $ms) $this->passMs[(int)$k] = (float)$ms;   // (the pieces' graph: their passes)
            $this->passAt = $now;
        }
        return self::pieceForPause($this->passMs, $this->chunk, $this->pauseMs);
    }

    /**
     * (issue #7) The piece of a prompt that runs between two tokens of the sequences that decode: the largest of PIECE, 2 PIECE, 4 PIECE ... up to
     * $chunk (the sizes the batcher measures, its buckets of tokens) whose pass time is within $pauseMs, at least PIECE. $passMs maps a size to the
     * measured time of a pass of that many tokens, in ms (the batcher's stats, 'pass_ms'). A size not measured yet is run once (the smallest first, and
     * the next only when the one before is within the target), and so measured; $chunk when $pauseMs is 0 or less (no limit).
     *
     * @param array<int, float> $passMs measured pass times by tokens
     */
    public static function pieceForPause(array $passMs, int $chunk, float $pauseMs): int
    {
        if ($pauseMs <= 0 || $chunk <= self::PIECE) return $chunk;
        $take = self::PIECE;
        for ($s = self::PIECE; $s <= $chunk; $s *= 2) {
            $ms = $passMs[$s] ?? 0;
            if ($ms <= 0) return $s;   // (not measured: taken once)
            if ($ms > $pauseMs) break;
            $take = $s;
        }
        return $take;
    }

    private bool $prewarmOn = true;
    private bool $prewarmed = false;
    /** the plans prewarm() has prepared */
    private int $prewarmPlans = 0;
    /** @var list<array{resource, resource}> socket pairs of prewarm() waiting for the Generator to be idle (written by releaseSlots() when no sequence is left) */
    private array $idleWaiters = [];

    /**
     * (issue #7) Prepares in idle time the plans a prompt's pieces will need, so that a prompt of a length not seen before does not compile (the 27B:
     * about 70 plans of 0.3 s each; a new length took 1 s on the first request). Call it once after the model is loaded, in a Fiber of the application's
     * loop (Skein\setup_async()): `$loop->spawn(fn() => $gen->prewarm())`. The Generator has no loop of its own to run it in.
     *
     * The plans are the bounded set the pieces come in: the chunk and the multiples of 64 up to it, and the lengths 2 to 63 of a prompt's last piece, plus the decode
     * step. Each is made by running a piece of dummy tokens through a free
     * slot (the pools are written, as any sequence's run does; a slot starts a sequence from its first position), one plan at a time, and only while no
     * sequence is running or waiting: a request that arrives waits for the plan being prepared (a compile on the calling thread, about 0.3 s, then the
     * run) and for nothing more, and the next plan waits until the Generator is idle again (the fiber suspends). A plan that is made holds what any
     * plan holds and nothing else: the dummy pieces' inputs are freed after each. The sizes of the coalesced passes of several prompts and of decode
     * rows (2, 4, 8, 16) are not prepared.
     *
     * Once for the Generator; turned off by the option prewarm => false. Without a fiber with a waiter it
     * cannot yield and does nothing. @return int the plans prepared by this call
     *
     * (compiler 4, item ii) A model with a padded form (slot pools on one device): its piece sizes are compiled on libskein's compile thread from
     * when the Generator is made, with no fiber or loop of the application's; prewarm() waits for them (in a fiber with a waiter, the fiber waits)
     * and returns the sizes that landed. The option prewarm => false: no sizes but the chunk are compiled.
     */
    public function prewarm(): int
    {
        if ($this->fgraph !== null) {   // (compiler 4) a flat batch: its counts are made ready on their own (flatReadyAll()); it waits for them
            $before = count($this->flatReady);
            foreach ($this->flatReadying as [, $job]) {
                try {
                    $job->wait();
                } catch (\Throwable $e) {   // (the count's own error: flatLanded(); anything else, a cancellation of the waiting fiber (issue #25), passes on)
                    $ended = true;
                    try { $ended = $job->done(); } catch (\Throwable) {}
                    if (!$ended) throw $e;
                }
            }
            $this->flatLanded();
            $this->prewarmPlans += $n = count($this->flatReady) - $before;
            return $n;
        }
        if ($this->slots > 0 && $this->paddedGraph() !== null) return $this->landSizes(true);   // (compiler 4, item ii: the sizes compile on their own: it waits for them)
        if ($this->slots < 1 || $this->bucketed || !$this->prewarmOn || $this->prewarmed || \Skein\waiter() === null || \Fiber::getCurrent() === null) return 0;
        $this->prewarmed = true;
        $made = 0;
        try {
            $this->sync();
            $sizes = [];
            for ($t = intdiv($this->chunk, self::PIECE) * self::PIECE; $t >= self::PIECE; $t -= self::PIECE) $sizes[] = $t;
            if ($this->chunk % self::PIECE !== 0) array_unshift($sizes, $this->chunk);
            $todo = [1, ...$sizes];   // (a piece that does not end a prompt runs the same plan as one that does: both write the next token)
            for ($t = min(self::PIECE - 1, $this->chunk); $t >= 2; $t--) if (!in_array($t, $sizes, true)) $todo[] = $t;
            foreach ($todo as $t) {
                if ($t > $this->maxLen) continue;
                if (!$this->prewarmRun($t)) return $made;
                $made++;
                $this->prewarmPlans++;
            }
        } catch (\Throwable $e) {
            // (cleanup round 1, issue #25) a plan the device cannot hold ends prewarm: the request that needs it reports it. Anything else goes on to
            // the caller, a cancellation of the fiber (thrown at the waiter) first: prewarmRun() has released the slot. It returned as if done, and a
            // server that stopped prewarm to unload the model went on as if it had ended
            if (!$e instanceof \Skein\DoesNotFitException) throw $e;
        }
        return $made;
    }

    /** one plan of prewarm(): when idle, a piece of $t dummy tokens through a free slot. false: no fiber to wait in */
    private function prewarmRun(int $t): bool
    {
        while ($this->active > 0 || $this->slotWaiters || !$this->freeSlots) {   // (a request is here: wait until the Generator is idle)
            if (!$this->waitOnPair($this->idleWaiters, false)) return false;
        }
        $slot = array_shift($this->freeSlots);
        $seq = (object)['position' => 0, 'slotT' => self::scalar($slot), 'posT' => self::scalar(0), 'nextT' => self::scalar(0), 'topV' => null, 'topI' => null, 'logitsT' => null, 'into' => []];
        try {
            $this->runInSlot($seq, array_fill(0, $t, 0), 'none');
        } finally {
            if ($seq->batched ?? false) $this->project->leave($this->graph);
            $this->releaseSlots([$slot]);
        }
        $tmp = [];
        return $this->waitOnPair($tmp, true);   // (a turn for the fibers that run now: a request that came meanwhile starts, and prewarm() sees it)
    }

    /** the fiber waits through the waiter on a socket pair kept in $list (written to wake it), or at once ($now) for the loop's turn; false: no fiber to wait in */
    private function waitOnPair(array &$list, bool $now): bool
    {
        $waiter = \Skein\waiter();
        if ($waiter === null || \Fiber::getCurrent() === null) return false;
        $pair = stream_socket_pair(STREAM_PF_UNIX, STREAM_SOCK_STREAM, STREAM_IPPROTO_IP);
        stream_set_blocking($pair[0], false);
        $list[] = $pair;
        if ($now) fwrite($pair[1], 'x');
        try {
            $waiter($pair[0]);
        } finally {
            foreach ($list as $i => $p) if ($p === $pair) array_splice($list, $i, 1);
            fclose($pair[0]);
            fclose($pair[1]);
        }
        return true;
    }

    /** the tokens of the last run of a prompt of $n tokens (piece() from its start) */
    private function lastPiece(int $n): int
    {
        for ($t = $this->piece($n); $n > $t; $t = $this->piece($n)) $n -= $t;
        return $t;
    }

    /**
     * Feeds tokens without wanting an answer: through decoder() a chunk at a time, the rest in runs of piece()'s sizes (a multiple of PIECE, then the
     * rest; a backend that compiles per shape: powers of two). The chunk is what the placement said fits (sizing()), not halved at a run.
     */
    public function feed(array $tokens): void
    {
        $i = 0;
        $n = count($tokens);
        while ($i < $n) {
            $t = $this->piece($n - $i);
            $this->run(array_slice($tokens, $i, $t));
            $i += $t;
        }
    }

    /**
     * Generates up to $maxNew tokens after $prompt (a list of token ids).
     *
     * @param list<int>|MultimodalPrompt $prompt token ids, or a prompt with images (QwenVision::prompt(); its tokens up to the last image are prefilled through
     *     Qwen3_5::mropeDecoder(), not yet for slot pools or the option mtp)
     * @param array{temperature?: float, top_p?: float, top_k?: int, min_p?: float, seed?: int, stop?: list<int>} $sampling temperature 0 (default) is greedy
     *     and stays on the device; otherwise the token is sampled (temperature, then top_k, top_p, min_p; Sampler) on a ggml-cuda device (round 96),
     *     in PHP from the logits elsewhere. A seed gives the same tokens on every run (the random number is the
     *     position's: Sampler::uniform()). Generation stops after a token of `stop` (it is yielded) or after $maxNew tokens
     * @return \Generator<int, int> the new token ids
     */
    public function generate(array|MultimodalPrompt $prompt, int $maxNew, array $sampling = []): \Generator
    {
        if ($prompt instanceof MultimodalPrompt) {   // the head with its images through mropeDecoder(), the rest as tokens
            $mm = $prompt;
            $prompt = array_slice($mm->ids, $mm->headLength());
            if (!$prompt) throw new \InvalidArgumentException('generate(): the prompt ends with an image: give at least one token after it (<|vision_end|>, as the chat template writes)');
            $this->feedMultimodal($mm);
        }
        $temp = (float)($sampling['temperature'] ?? 0.0);
        $stop = $sampling['stop'] ?? [];
        $sampler = $temp > 0 ? new Sampler($temp, (float)($sampling['top_p'] ?? 1.0), (int)($sampling['top_k'] ?? 0), $sampling['seed'] ?? null, (float)($sampling['min_p'] ?? 0.0)) : null;
        if (!$prompt) {
            throw new \InvalidArgumentException('generate(): the prompt is empty: give at least one token (the BOS token, to start from nothing)');
        }
        if ($this->slots > 0) {
            yield from $this->generateInSlot($prompt, $maxNew, $sampler, $stop);
            return;
        }
        if ($this->mtpK > 0) {
            if ($sampler !== null) {
                throw new \LogicException('Speculative decoding (the option mtp) is greedy: sample with temperature 0, or make the Generator without the option mtp');
            }
            yield from $this->generateSpeculative($prompt, $maxNew, $stop);
            return;
        }
        if ($maxNew < 1) { $this->feed($prompt); return; }
        // (round 101) the prompt's last chunk gives the first token: no run of the last token alone (the chunks as the whole prompt's from its start)
        $n = count($prompt);
        $tail = array_splice($prompt, $this->bucketed ? $n - 1 : $n - $this->lastPiece($n));
        $this->feed($prompt);
        $next = $this->nextFrom($tail, $sampler);
        for ($i = 0; $i < $maxNew; $i++) {
            yield $next;
            if (in_array($next, $stop, true) || $i + 1 === $maxNew) {
                return;
            }
            $next = $this->nextFrom($next, $sampler);
        }
    }

    private function nextFrom(int|array $token, ?Sampler $sampler): int
    {
        $token = (array)$token;   // (the last chunk of a prompt, or one token)
        if ($sampler === null) {
            return $this->run($token);
        }
        if ($this->sampleK > 0) {
            $this->run($token);
            return $sampler->sampleCandidates(...$this->candidates());
        }
        $this->run($token, true);
        return $sampler->sample((new Contiguous($this->logits()))->compute());
    }
}
