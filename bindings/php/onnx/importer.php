<?php
// The ONNX importer: Skein\onnx\load() runs this. It is compiled into the extension (importer_php.h, made by tools/embed-importer.sh) and evaluated
// on first use. Skein\onnx\_parse() reads the file into arrays; this turns the nodes into Expressions of libskein:
// one primitive per operator where the primitives can say it, a composite (the original ONNX node plus a decomposition into primitives, in class
// Composites) for the operators that are better run whole, and an opaque external node (onnxruntime only) for the rest.

namespace Skein\onnx;

use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Graph, Input};
use function Skein\{add, sub, mul, div, pow, neg, exp, log, sqrt, sin, cos, tanh, erf, sigmoid, reciprocal, maximum, less, equal, where, cast, sum, max, matmul,
    reshape, permute_dims, broadcast_to, slice, pad, concat, take, full, arange, shape_of, floor_divide, remainder, bitwise_and, bitwise_or, bitwise_xor, flip};

/** An integer vector (or scalar) whose items are ints or 0-d Int64 Expressions: shapes and indices that the model computes. They fold while they are known. */
final class SV
{
    /** @param list<int|Expression> $items */
    public function __construct(public array $items, public bool $scalar = false, public ?DType $dtype = null) {}

    public function known(): bool
    {
        foreach ($this->items as $i) {
            if (!is_int($i)) {
                return false;
            }
        }
        return true;
    }
}

final class Importer
{
    private const ONNX_DTYPE = [1 => 'Float32', 2 => 'UInt8', 3 => 'Int8', 4 => 'UInt16', 5 => 'Int16', 6 => 'Int32', 7 => 'Int64', 9 => 'Bool', 10 => 'Float16',
        11 => 'Float64', 12 => 'UInt32', 13 => 'UInt64', 16 => 'BFloat16'];
    private const PACK = ['Int8' => 'c', 'UInt8' => 'C', 'Int16' => 's', 'UInt16' => 'S', 'Int32' => 'l', 'UInt32' => 'L', 'Int64' => 'q', 'UInt64' => 'Q', 'Bool' => 'C'];

    /** operators with no primitive whose single result has the type and shape of the first operand */
    private const SAME_TYPE = ['Floor', 'Ceil', 'Round', 'Trilu', 'CumSum', 'Softplus', 'Elu', 'Selu', 'Celu', 'HardSigmoid', 'HardSwish', 'Mish', 'Asin', 'Acos', 'Atan', 'Sinh', 'Cosh', 'Asinh', 'Acosh', 'Atanh', 'Tan', 'Softsign', 'ThresholdedRelu', 'PRelu', 'Hardmax'];

    /** @var array<string, Expression|Tensor|SV> */
    private array $vals = [];
    /** @var array<string, array> value_info of the model: name => [DType, shape] */
    private array $vinfo = [];
    /** @var array<string,int> */
    private array $opsets = [];
    /** @var array<string,int> operators that became opaque nodes, with how often */
    public array $opaque = [];
    public int $folded = 0;
    private bool $fold = true;
    private bool $sharedKv = false;

    /** @return Graph */
    public static function load(string $path, array $providers, array $options): Graph
    {
        foreach ($providers as $p) {
            if (!is_string($p) || !preg_match('/^(cpu|cuda(:\d+)?)$/i', $p)) {
                throw new \ValueError("Unknown provider '" . (is_string($p) ? $p : get_debug_type($p)) . "' (this version knows 'cpu' and 'cuda')");
            }
        }
        $imp = new self();
        $imp->fold = $options['fold'] ?? true;
        $imp->sharedKv = ($options['kv_cache'] ?? 'concat') === 'shared';
        $options = array_diff_key($options, ['kv_cache' => 1]);
        $g = $imp->run(_parse($path));
        $explicit = $providers !== ['cpu'] || array_diff_key($options, ['import' => 1, 'fold' => 1]);
        if ($explicit) {
            $g = $g->withBackend('onnxruntime', ['providers' => $providers] + array_diff_key($options, ['import' => 1, 'fold' => 1]));
        }
        return $g;
    }

    private function run(array $model): Graph
    {
        $this->opsets = $model['opsets'];
        $graph = $model['graph'];
        $this->vinfo = $graph['value_info'];
        foreach ($graph['outputs'] as $o) {
            $this->vinfo[$o['name']] = $o;
        }
        foreach ($graph['initializers'] as $name => $d) {
            $this->vals[$name] = $this->constant($d);
        }
        foreach ($graph['inputs'] as $i) {
            if (isset($this->vals[$i['name']])) {
                continue;   // an initializer with a default: a constant here
            }
            if ($i['dtype'] === null) {
                throw new \RuntimeException("The input '{$i['name']}' has an element type that Buffers does not know (ONNX type {$i['onnx_type']})");
            }
            $this->vals[$i['name']] = new Input($i['name'], $i['dtype'], $i['shape']);
        }
        foreach ($this->sorted($graph['nodes']) as $n) {
            $this->node($n);
        }
        $outs = [];
        foreach ($graph['outputs'] as $o) {
            $outs[$o['name']] = $this->tensor($this->value($o['name']));
        }
        return new Graph($outs);
    }

    /** the nodes in an order where every node comes after the producers of its inputs (ONNX requires it, converters that append nodes do not keep it) */
    private function sorted(array $nodes): array
    {
        $producer = [];
        foreach ($nodes as $i => $n) {
            foreach ($n['outputs'] as $o) {
                if ($o !== '') {
                    $producer[$o] = $i;
                }
            }
        }
        $state = [];
        $out = [];
        foreach (array_keys($nodes) as $root) {
            if (isset($state[$root])) {
                continue;
            }
            $stack = [[$root, 0]];
            $state[$root] = 1;
            while ($stack) {
                [$i, $k] = $stack[count($stack) - 1];
                $in = $nodes[$i]['inputs'];
                if ($k < count($in)) {
                    $stack[count($stack) - 1][1]++;
                    $p = $in[$k] !== '' ? ($producer[$in[$k]] ?? null) : null;
                    if ($p !== null && !isset($state[$p])) {
                        $state[$p] = 1;
                        $stack[] = [$p, 0];
                    }
                    continue;
                }
                $out[] = $nodes[$i];
                array_pop($stack);
            }
        }
        return $out;
    }

    // ---- values ------------------------------------------------------------------------------------------------

    private function value(string $name): Expression|Tensor|SV
    {
        return $this->vals[$name] ?? throw new \RuntimeException("The ONNX graph uses '$name' before it is defined");
    }

    /** the operands of a node: null for an absent optional input */
    private function inputs(array $n): array
    {
        return array_map(fn($name) => $name === '' ? null : $this->value($name), $n['inputs']);
    }

    private function constant(array $d): Tensor|SV
    {
        if ($d['dtype'] === null) {
            throw new \RuntimeException("The tensor '{$d['name']}' has an element type that Buffers does not know (ONNX type {$d['onnx_type']})");
        }
        $dt = $d['dtype'];
        $dims = $d['dims'];
        $count = (int)array_product($dims);
        $size = $dt->byteSize();
        if (isset($d['file'])) {
            $len = $d['length'] >= 0 ? $d['length'] : $count * $size;
            // mapped (it counts for nothing against memory_limit, and the page cache is shared); a file that does not align its tensors to the element size
            // gives views that are not aligned: x86 and arm64 read them as they are
            $buf = $len >= 4096
                ? Buffer::fromFile($d['file'], $d['offset'], $len)
                : Buffer::fromString((string)file_get_contents($d['file'], false, null, $d['offset'], $len));
        } else {
            $data = $d['data'];
            if ($data === '' && $count > 0) {
                $data = str_repeat("\0", $count * $size);
            }
            $buf = Buffer::fromString($data === '' ? "\0" : $data);
        }
        // a constant of the model never changes: read-only, so that a plan bakes it into its session instead of passing it in at every run
        $t = \Skein\onnx\_freeze($buf->view($dt, $dims));
        // a small integer tensor may be a shape, an index or an axis: it stays a vector of known ints
        return $this->smallInts($t) ?? $t;
    }

    private function smallInts(Tensor $t): ?SV
    {
        $dt = $t->dtype;
        if (!in_array($dt->name, ['Int32', 'Int64', 'Int8', 'Int16', 'UInt8', 'UInt16', 'UInt32'], true) || $t->ndim > 1) {
            return null;
        }
        $n = $t->ndim === 0 ? 1 : $t->shape[0];
        if ($n > 64) {
            return null;
        }
        $flat = $t->ndim === 0 ? [$t->value] : $t->jsonSerialize();
        return new SV(array_map('intval', $flat), $t->ndim === 0, $dt);
    }

    private function dtype(int $onnx): DType
    {
        $name = self::ONNX_DTYPE[$onnx] ?? throw new \RuntimeException("The ONNX element type $onnx is not supported");
        return constant("Buffers\\DType::$name");
    }

    /** an SV, a Tensor or an Expression as something the primitives accept */
    private function tensor(Expression|Tensor|SV $v): Expression|Tensor
    {
        if (!$v instanceof SV) {
            return $v;
        }
        $dt = $v->dtype ?? DType::Int64;
        if ($v->known()) {
            $fmt = self::PACK[$dt->name] ?? null;
            if ($fmt === null) {
                return cast($this->makeInts(array_map('intval', $v->items), $v->scalar), $dt);
            }
            $data = pack($fmt . '*', ...$v->items);
            return \Skein\onnx\_freeze(Buffer::fromString($data === '' ? "\0" : $data)->view($dt, $v->scalar ? [] : [count($v->items)]));
        }
        if ($v->scalar) {
            return $this->asInt64($v->items[0], $dt);
        }
        $parts = [];
        foreach ($v->items as $i) {
            $parts[] = is_int($i) ? $this->makeInts([$i], false) : reshape($i, [1]);
        }
        return $this->castTo(concat($parts), $dt);
    }

    private function makeInts(array $v, bool $scalar): Tensor
    {
        return \Skein\onnx\_freeze(Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, $scalar ? [] : [count($v)]));
    }

    private function asInt64(int|Expression $i, DType $dt): Expression|Tensor
    {
        return is_int($i) ? cast($this->makeInts([$i], true), $dt) : $this->castTo($i, $dt);
    }

    private function castTo(Expression|Tensor $x, DType $dt): Expression|Tensor
    {
        return $x->dtype === $dt ? $x : cast($x, $dt);
    }

    /** @return ?SV  the value as known/dynamic ints if it is one (or small and constant) */
    private function sv(Expression|Tensor|SV $v): ?SV
    {
        if ($v instanceof SV) {
            return $v;
        }
        if ($v instanceof Tensor) {
            return $this->smallInts($v);
        }
        return null;
    }

    /** dimensions of a tensor or expression: ints and 0-d Int64 Expressions */
    /** a 0-d Int64 zero */
    public static function zero(): Tensor
    {
        return \Skein\onnx\_freeze(Buffer::fromString(pack('q', 0))->view(DType::Int64, []));
    }

    private function dims(Expression|Tensor $x): array
    {
        return $x->shape->toArray();
    }

    // ---- the nodes ----------------------------------------------------------------------------------------------

    private function node(array $n): void
    {
        $in = $this->inputs($n);
        $a = $n['attrs'];
        $op = $n['op'];
        $domain = $n['domain'];
        $out = null;
        if ($domain === '' || $domain === 'ai.onnx') {
            $out = $this->standard($op, $in, $a, $n);
        } elseif ($domain === 'com.microsoft') {
            $out = $this->microsoft($op, $in, $a, $n);
        }
        if ($out === null) {
            $out = $this->opaque($n, $in);
        } elseif (!is_array($out) || !array_is_list($out)) {
            $out = [$out];
        }
        foreach ($n['outputs'] as $k => $name) {
            if ($name !== '' && isset($out[$k])) {
                $this->vals[$name] = $this->maybeFold($out[$k], $in);
            }
        }
    }

    /** a node whose operands are all constants is computed now, once (weights that are transposed or reshaped in the model are not redone at every run) */
    private function maybeFold(Expression|Tensor|SV $v, array $in): Expression|Tensor|SV
    {
        if (!$this->fold || !$v instanceof Expression) {
            return $v;
        }
        foreach ($in as $i) {
            if ($i instanceof Expression || ($i instanceof SV && !$i->known())) {
                return $v;
            }
        }
        if ($v->ndim === 0 || $v->op->value === 'external_output') {
            return $v;
        }
        $n = 1;
        foreach ($v->shape->toArray() as $d) {
            if (!is_int($d)) {
                return $v;
            }
            $n *= $d;
        }
        if ($n > (1 << 27) || $n < 64) {
            return $v;   // small results stay expressions (shape arithmetic); huge ones are not worth keeping
        }
        $this->folded++;
        // one thread: the session of a fold is made once and not used again, and ONNX Runtime pins every thread of a pool to a core
        $g = new Graph(['v' => $v]);
        // read-only: a plan bakes read-only captured tensors into its session (a writable one is uploaded again at every run on a GPU)
        return \Skein\onnx\_freeze((isset(\Skein\backends()['onnxruntime']) ? $g->withBackend('onnxruntime', ['threads' => 1]) : $g)->compute([])[0]);
    }

    private function standard(string $op, array $in, array $a, array $n): mixed
    {
        $opset = $this->opsets[''] ?? ($this->opsets['ai.onnx'] ?? 13);
        switch ($op) {
            case 'Identity': case 'Dropout':
                return [$in[0], null];
            case 'Constant':
                return $this->constantNode($a);
            case 'Add': case 'Sub': case 'Mul':
                return $this->arith($op, $in[0], $in[1]);
            case 'Div':
                return $this->divide($in[0], $in[1]);
            case 'Pow':
                return pow($this->tensor($in[0]), $this->tensor($in[1]));
            case 'Neg': return $this->unary($in[0], fn($x) => neg($x), fn($v) => -$v);
            case 'Exp': return exp($this->tensor($in[0]));
            case 'Log': return log($this->tensor($in[0]));
            case 'Sqrt': return sqrt($this->tensor($in[0]));
            case 'Sin': return sin($this->tensor($in[0]));
            case 'Cos': return cos($this->tensor($in[0]));
            case 'Tanh': return tanh($this->tensor($in[0]));
            case 'Erf': return erf($this->tensor($in[0]));
            case 'Sigmoid': return sigmoid($this->tensor($in[0]));
            case 'Reciprocal': return reciprocal($this->tensor($in[0]));
            case 'Abs': $x = $this->tensor($in[0]); return $x->dtype?->isInteger() && str_starts_with($x->dtype->name, 'UInt') ? $x : where(less($x, 0), neg($x), $x);
            case 'Relu': return maximum($this->tensor($in[0]), 0);
            case 'LeakyRelu': $x = $this->tensor($in[0]); return where(less($x, 0), mul($x, (float)($a['alpha'] ?? 0.01)), $x);
            case 'Gelu': return $this->gelu($this->tensor($in[0]), ($a['approximate'] ?? 'none') === 'tanh');
            case 'Clip': return $this->clip($in, $a, $opset);
            case 'Not': return equal($this->tensor($in[0]), false);
            case 'And': return bitwise_and($this->tensor($in[0]), $this->tensor($in[1]));
            case 'Or': return bitwise_or($this->tensor($in[0]), $this->tensor($in[1]));
            case 'Xor': return bitwise_xor($this->tensor($in[0]), $this->tensor($in[1]));
            case 'Equal': return equal($this->tensor($in[0]), $this->tensor($in[1]));
            case 'Less': return less($this->tensor($in[0]), $this->tensor($in[1]));
            case 'Greater': return less($this->tensor($in[1]), $this->tensor($in[0]));
            case 'LessOrEqual': return equal(less($this->tensor($in[1]), $this->tensor($in[0])), false);
            case 'GreaterOrEqual': return equal(less($this->tensor($in[0]), $this->tensor($in[1])), false);
            case 'Where': return where($this->tensor($in[0]), $this->tensor($in[1]), $this->tensor($in[2]));
            case 'Max': return $this->variadic($in, fn($x, $y) => maximum($x, $y));
            case 'Min': return $this->variadic($in, fn($x, $y) => where(less($y, $x), $y, $x));
            case 'Sum': return $this->variadic($in, fn($x, $y) => add($x, $y));
            case 'Mean': $s = $this->variadic($in, fn($x, $y) => add($x, $y)); return div($s, count($in));
            case 'Mod': return $this->mod($in[0], $in[1], (int)($a['fmod'] ?? 0));
            case 'MatMul': return matmul($this->tensor($in[0]), $this->tensor($in[1]));
            case 'Gemm': return $this->gemm($in, $a);
            case 'Cast': return $this->cast($in[0], $this->dtype($a['to']));
            case 'CastLike': return $this->cast($in[0], $this->tensor($in[1])->dtype);
            case 'Shape': return $this->shapeOp($in[0], $a, $opset);
            case 'Size': return $this->sizeOp($in[0]);
            case 'ConstantOfShape': return $this->constantOfShape($in[0], $a);
            case 'Range': return $this->range($in);
            case 'Reshape': return $this->reshapeOp($in[0], $in[1], (int)($a['allowzero'] ?? 0));
            case 'Transpose': $x = $this->tensor($in[0]); return permute_dims($x, $a['perm'] ?? array_reverse(range(0, $x->ndim - 1)));
            case 'Unsqueeze': return $this->unsqueeze($in[0], $this->axesArg($in, $a, 1, $opset >= 13));
            case 'Squeeze': return $this->squeeze($in[0], $this->axesArg($in, $a, 1, $opset >= 13));
            case 'Flatten': return $this->flatten($this->tensor($in[0]), (int)($a['axis'] ?? 1));
            case 'Expand': return $this->expand($in[0], $in[1]);
            case 'Gather': return $this->gather($in[0], $in[1], (int)($a['axis'] ?? 0));
            case 'Slice': return $this->sliceOp($in, $a, $opset);
            case 'Concat': return $this->concatOp($in, (int)$a['axis']);
            case 'Split': return $this->split($in, $a, $n, $opset);
            case 'Tile': return $this->tile($this->tensor($in[0]), $in[1]);
            case 'Pad': return $this->padOp($in, $a, $opset);
            case 'ReduceSum': case 'ReduceMean': case 'ReduceMax': case 'ReduceMin': case 'ReduceProd': case 'ReduceL1': case 'ReduceL2': case 'ReduceSumSquare': case 'ReduceLogSumExp':
                return $this->reduce($op, $in, $a, $opset);
            case 'ArgMax': case 'ArgMin':
                return $this->argmax($this->tensor($in[0]), (int)($a['axis'] ?? 0), (bool)($a['keepdims'] ?? 1), $op === 'ArgMin');
            case 'Softmax': case 'LogSoftmax':
                return $this->softmaxOp($this->tensor($in[0]), (int)($a['axis'] ?? ($opset >= 13 ? -1 : 1)), $op === 'LogSoftmax', $opset);
            case 'LayerNormalization':
                return $opset >= 17 ? $this->composite($n, $in, 'LayerNormalization', $this->layerNormOutputs($in, $a), $opset) : null;
            case 'SimplifiedLayerNormalization':
                return $this->composite($n, $in, 'SimplifiedLayerNormalization', $this->sameAsFirst($in, count($n['outputs'])), $opset);
            case 'IsNaN': $x = $this->tensor($in[0]); return equal(equal($x, $x), false);
            case 'Sign': $x = $this->tensor($in[0]); return where(less(0, $x), 1, where(less($x, 0), -1, 0));
            case 'BitShift': $x = $this->tensor($in[0]); $y = $this->tensor($in[1]); return ($a['direction'] ?? 'LEFT') === 'LEFT' ? \Skein\bitwise_left_shift($x, $y) : \Skein\bitwise_right_shift($x, $y);
            case 'BitwiseAnd': return bitwise_and($this->tensor($in[0]), $this->tensor($in[1]));
            case 'BitwiseOr': return bitwise_or($this->tensor($in[0]), $this->tensor($in[1]));
            case 'BitwiseXor': return bitwise_xor($this->tensor($in[0]), $this->tensor($in[1]));
            default:
                return null;
        }
    }

    private function microsoft(string $op, array $in, array $a, array $n): mixed
    {
        $opset = $this->opsets['com.microsoft'] ?? 1;
        switch ($op) {
            case 'SimplifiedLayerNormalization':
                return $this->composite($n, $in, 'SimplifiedLayerNormalization', $this->sameAsFirst($in, count($n['outputs'])), $opset);
            case 'SkipSimplifiedLayerNormalization': case 'SkipLayerNormalization':
                $x = $in[0];
                $outs = [[$x->dtype, $x->shape->toArray()], null, null, [$x->dtype, $x->shape->toArray()]];
                return $this->composite($n, $in, $op, $outs, $opset);
            case 'RotaryEmbedding':
                $x = $in[0];
                return $this->composite($n, $in, 'RotaryEmbedding', [[$x->dtype, $x->shape->toArray()]], $opset);
            case 'GroupQueryAttention':
                return $this->composite($n, $in, $this->sharedKv ? 'GroupQueryAttentionShared' : 'GroupQueryAttention', $this->gqaOutputs($in, $a, count($n['outputs'])), $opset);
        }
        return null;
    }

    // ---- composites and opaque nodes ----------------------------------------------------------------------------

    /** the node as an external node of the graph, with a decomposition in primitives */
    private function composite(array $n, array $in, string $name, array $outputs, int $opset): array
    {
        $present = array_map(fn($v) => $v !== null, $in);
        $operands = array_map(fn($v) => $this->tensor($v), array_values(array_filter($in, fn($v) => $v !== null)));
        $outs = [];
        foreach ($n['outputs'] as $k => $oname) {
            $outs[] = $oname === '' ? null : ($outputs[$k] ?? null);
        }
        return _external($n['raw'], $n['op'], $n['domain'], $opset, $present, $operands, $outs, Composites::class . '::' . $name);
    }

    /** a node that has no mapping: onnxruntime runs it as it is */
    private function opaque(array $n, array $in): array
    {
        $present = array_map(fn($v) => $v !== null, $in);
        $operands = array_map(fn($v) => $this->tensor($v), array_values(array_filter($in, fn($v) => $v !== null)));
        $outs = [];
        foreach ($n['outputs'] as $oname) {
            if ($oname === '') {
                $outs[] = null;
                continue;
            }
            $vi = $this->vinfo[$oname] ?? null;
            if ($vi === null && $n['domain'] === '' && in_array($n['op'], self::SAME_TYPE, true) && ($in[0] ?? null) !== null) {   // elementwise: the type of the operand
                $x = $this->tensor($in[0]);
                $outs[] = [$x->dtype, array_map(fn($d) => is_int($d) ? $d : null, $x->shape->toArray())];
                $this->opaque[$n['op']] = ($this->opaque[$n['op']] ?? 0) + 1;
                continue;
            }
            if ($vi === null || $vi['dtype'] === null) {
                throw new \RuntimeException("The operator {$n['domain']}::{$n['op']} (node '{$n['name']}') has no mapping to primitives, and the model does not say the type of its result '$oname', which an opaque node needs. Run onnx.shape_inference.infer_shapes() on the model first.");
            }
            $outs[] = [$vi['dtype'], $vi['shape'] === null ? null : array_map(fn($d) => is_int($d) ? $d : null, $vi['shape'])];
        }
        $key = ($n['domain'] === '' ? '' : $n['domain'] . '::') . $n['op'];
        $this->opaque[$key] = ($this->opaque[$key] ?? 0) + 1;
        $dom = $n['domain'] === '' ? '' : $n['domain'];
        return _external($n['raw'], $n['op'], $dom, $this->opsets[$dom] ?? ($this->opsets[''] ?? 13), $present, $operands, $outs, null);
    }

    private function sameAsFirst(array $in, int $nout): array
    {
        $x = $in[0];
        $o = [[$x->dtype, $x->shape->toArray()]];
        for ($k = 1; $k < $nout; $k++) {
            $o[] = null;
        }
        return $o;
    }

    private function layerNormOutputs(array $in, array $a): array
    {
        $x = $in[0];
        $dims = array_map(fn($d) => is_int($d) ? $d : null, $x->shape->toArray());
        $axis = (int)($a['axis'] ?? -1);
        $axis = $axis < 0 ? $axis + count($dims) : $axis;
        $stat = $dims;
        for ($i = $axis; $i < count($stat); $i++) {
            $stat[$i] = 1;
        }
        $f = DType::Float32;
        return [[$x->dtype, $dims], [$f, $stat], [$f, $stat]];
    }

    private function gqaOutputs(array $in, array $a, int $nout): array
    {
        $q = $in[0];
        $qd = array_map(fn($d) => is_int($d) ? $d : null, $q->shape->toArray());
        $o = [[$q->dtype, $qd]];
        $pk = $in[3] ?? null;
        $kvh = (int)$a['kv_num_heads'];
        $hs = $pk !== null && is_int($pk->shape[3]) ? $pk->shape[3] : ((int)$qd[2] / (int)$a['num_heads']);
        $present = [$q->dtype, [$qd[0], $kvh, $this->sharedKv && $pk !== null && is_int($pk->shape[2]) ? $pk->shape[2] : null, (int)$hs]];
        $o[] = $present;
        $o[] = $present;
        for ($k = 3; $k < $nout; $k++) {
            $o[] = null;
        }
        return $o;
    }

    // ---- operator mappings -------------------------------------------------------------------------------------

    private function constantNode(array $a): Tensor|SV
    {
        if (isset($a['value'])) {
            return $this->constant($a['value']);
        }
        foreach (['value_float' => [1, DType::Float32], 'value_int' => [7, DType::Int64]] as $key => [$onnx, $dt]) {
            if (isset($a[$key])) {
                $data = $dt === DType::Int64 ? pack('q', $a[$key]) : pack('f', $a[$key]);
                return $this->constant(['name' => '', 'dims' => [], 'dtype' => $dt, 'onnx_type' => $onnx, 'data' => $data]);
            }
        }
        foreach (['value_floats' => [1, DType::Float32, 'f'], 'value_ints' => [7, DType::Int64, 'q']] as $key => [$onnx, $dt, $fmt]) {
            if (isset($a[$key])) {
                return $this->constant(['name' => '', 'dims' => [count($a[$key])], 'dtype' => $dt, 'onnx_type' => $onnx, 'data' => pack($fmt . '*', ...$a[$key])]);
            }
        }
        throw new \RuntimeException('Unsupported Constant node');
    }

    private function unary(Expression|Tensor|SV $v, callable $f, callable $fi): Expression|Tensor|SV
    {
        if ($v instanceof SV && $v->known()) {
            return new SV(array_map($fi, $v->items), $v->scalar, $v->dtype);
        }
        return $f($this->tensor($v));
    }

    /** Add, Sub, Mul: on known ints and 0-d Int64 expressions they stay integer vectors (shape arithmetic) */
    private function arith(string $op, Expression|Tensor|SV $x, Expression|Tensor|SV $y): Expression|Tensor|SV
    {
        $sx = $this->sv($x);
        $sy = $this->sv($y);
        if ($sx !== null && $sy !== null && ($sx->scalar || $sy->scalar || count($sx->items) === count($sy->items))) {
            $len = $sx->scalar ? count($sy->items) : count($sx->items);
            $items = [];
            for ($i = 0; $i < $len; $i++) {
                $p = $sx->scalar ? $sx->items[0] : $sx->items[$i];
                $q = $sy->scalar ? $sy->items[0] : $sy->items[$i];
                $items[] = is_int($p) && is_int($q)
                    ? match ($op) { 'Add' => $p + $q, 'Sub' => $p - $q, 'Mul' => $p * $q }
                    : match ($op) { 'Add' => add($p, $q), 'Sub' => sub($p, $q), 'Mul' => mul($p, $q) };
            }
            return new SV($items, $sx->scalar && $sy->scalar, $sx->dtype ?? $sy->dtype);
        }
        $a = $this->tensor($x);
        $b = $this->tensor($y);
        return match ($op) { 'Add' => add($a, $b), 'Sub' => sub($a, $b), 'Mul' => mul($a, $b) };
    }

    /** ONNX Div: floating point division, and for integers a division that rounds toward zero */
    private function divide(Expression|Tensor|SV $x, Expression|Tensor|SV $y): Expression|Tensor|SV
    {
        $sx = $this->sv($x);
        $sy = $this->sv($y);
        if ($sx !== null && $sy !== null && $sx->known() && $sy->known() && ($sx->scalar || $sy->scalar || count($sx->items) === count($sy->items))) {
            $len = $sx->scalar ? count($sy->items) : count($sx->items);
            $items = [];
            for ($i = 0; $i < $len; $i++) {
                $items[] = intdiv($sx->scalar ? $sx->items[0] : $sx->items[$i], $sy->scalar ? $sy->items[0] : $sy->items[$i]);
            }
            return new SV($items, $sx->scalar && $sy->scalar, $sx->dtype);
        }
        $a = $this->tensor($x);
        $b = $this->tensor($y);
        $dt = $a->dtype ?? $b->dtype;
        if ($dt !== null && !$dt->isFloatingPoint() && !$dt->isComplex()) {
            $q = floor_divide($a, $b);
            $r = remainder($a, $b);
            $adjust = bitwise_and(equal(equal($r, 0), false), equal(less($a, 0), equal(less($b, 0), false)));
            return where($adjust, add($q, 1), $q);
        }
        return div($a, $b);
    }

    private function mod(Expression|Tensor|SV $x, Expression|Tensor|SV $y, int $fmod): Expression|Tensor
    {
        $a = $this->tensor($x);
        $b = $this->tensor($y);
        $r = remainder($a, $b);
        if (!$fmod) {
            return $r;
        }
        $adjust = bitwise_and(equal(equal($r, 0), false), equal(less($r, 0), equal(less($a, 0), false)));
        return where($adjust, sub($r, $b), $r);
    }

    private function variadic(array $in, callable $f): Expression|Tensor
    {
        $acc = $this->tensor($in[0]);
        for ($i = 1; $i < count($in); $i++) {
            $acc = $f($acc, $this->tensor($in[$i]));
        }
        return $acc;
    }

    private function clip(array $in, array $a, int $opset): Expression|Tensor
    {
        $x = $this->tensor($in[0]);
        $lo = $opset >= 11 ? ($in[1] ?? null) : (isset($a['min']) ? (float)$a['min'] : null);
        $hi = $opset >= 11 ? ($in[2] ?? null) : (isset($a['max']) ? (float)$a['max'] : null);
        if ($lo !== null) {
            $x = maximum($x, is_float($lo) ? $lo : $this->tensor($lo));
        }
        if ($hi !== null) {
            $h = is_float($hi) ? $hi : $this->tensor($hi);
            $x = where(less($h, $x), $h, $x);
        }
        return $x;
    }

    private function gelu(Expression|Tensor $x, bool $tanhApprox): Expression
    {
        if ($tanhApprox) {
            $inner = mul(add($x, mul(pow($x, 3), 0.044715)), 0.7978845608028654);
            return mul(mul($x, 0.5), add(tanh($inner), 1.0));
        }
        return mul(mul($x, 0.5), add(erf(mul($x, 0.7071067811865476)), 1.0));
    }

    private function gemm(array $in, array $a): Expression
    {
        $x = $this->tensor($in[0]);
        $y = $this->tensor($in[1]);
        if (($a['transA'] ?? 0)) {
            $x = permute_dims($x, [1, 0]);
        }
        if (($a['transB'] ?? 0)) {
            $y = permute_dims($y, [1, 0]);
        }
        $r = matmul($x, $y);
        $alpha = (float)($a['alpha'] ?? 1.0);
        if ($alpha !== 1.0) {
            $r = mul($r, $alpha);
        }
        if (($in[2] ?? null) !== null) {
            $c = $this->tensor($in[2]);
            $beta = (float)($a['beta'] ?? 1.0);
            $r = add($r, $beta !== 1.0 ? mul($c, $beta) : $c);
        }
        return $r;
    }

    private function cast(Expression|Tensor|SV $x, DType $dt): Expression|Tensor|SV
    {
        if ($x instanceof SV) {
            if ($x->known() && in_array($dt->name, ['Int8', 'Int16', 'Int32', 'Int64', 'UInt8', 'UInt16', 'UInt32'], true)) {
                return new SV($x->items, $x->scalar, $dt);
            }
            if (!$x->known() && in_array($dt->name, ['Int32', 'Int64'], true)) {
                return new SV($x->items, $x->scalar, $dt);
            }
        }
        return $this->castTo($this->tensor($x), $dt);
    }

    private function shapeOp(Expression|Tensor|SV $x, array $a, int $opset): SV
    {
        $dims = $x instanceof SV ? [count($x->items)] : $this->dims($x);
        $start = (int)($a['start'] ?? 0);
        $end = $a['end'] ?? count($dims);
        $start = $start < 0 ? \max(0, $start + count($dims)) : min($start, count($dims));
        $end = $end < 0 ? \max(0, $end + count($dims)) : min($end, count($dims));
        return new SV(array_slice($dims, $start, \max(0, $end - $start)), false, DType::Int64);
    }

    private function sizeOp(Expression|Tensor|SV $x): SV
    {
        $p = 1;
        foreach ($x instanceof SV ? [count($x->items)] : $this->dims($x) as $d) {
            $p = is_int($p) && is_int($d) ? $p * $d : mul($p, $d);
        }
        return new SV([$p], true, DType::Int64);
    }

    private function constantOfShape(Expression|Tensor|SV $shape, array $a): Expression
    {
        $dims = $this->dimList($shape);
        $dt = DType::Float32;
        $value = 0;
        if (isset($a['value'])) {
            $t = $a['value'];
            $dt = $t['dtype'];
            $v = $t['data'] !== '' ? $this->scalarFrom($t) : 0;
            $value = $v;
        }
        return full($dims, $dt->isFloatingPoint() ? (float)$value : ($dt === DType::Bool ? (bool)$value : (int)$value), $dt);
    }

    private function scalarFrom(array $t): int|float|bool
    {
        $dt = $t['dtype'];
        $buf = Buffer::fromString($t['data'])->view($dt, [1]);
        $v = $buf[0];
        return is_object($v) ? $v->value : $v;
    }

    private function range(array $in): Expression
    {
        $arg = function ($v) {
            if ($v instanceof SV) {
                return $v->known() ? $v->items[0] : $this->tensor($v);
            }
            return $v;
        };
        $s = $arg($in[0]);
        $l = $arg($in[1]);
        $d = $arg($in[2]);
        $dt = ($in[0] instanceof SV ? $in[0]->dtype : $in[0]->dtype) ?? DType::Int64;
        return arange($s, $l, $d, $dt);
    }

    /** a list of dims (ints and 0-d Expressions) from a shape tensor value */
    private function dimList(Expression|Tensor|SV $shape): array
    {
        $sv = $this->sv($shape);
        if ($sv !== null) {
            return $sv->items;
        }
        $t = $shape;
        $n = $t->shape[0];
        if (!is_int($n)) {
            throw new \RuntimeException('A shape tensor of unknown length cannot be used');
        }
        $items = [];
        for ($i = 0; $i < $n; $i++) {
            $items[] = $t[$i];
        }
        return $items;
    }

    private function reshapeOp(Expression|Tensor|SV $xv, Expression|Tensor|SV $shape, int $allowzero): Expression|SV
    {
        if ($xv instanceof SV && $xv->known()) {
            return $xv;
        }
        $x = $this->tensor($xv);
        $dims = $this->dimList($shape);
        if (!$allowzero) {
            $xd = $this->dims($x);
            foreach ($dims as $i => $d) {
                if ($d === 0) {
                    $dims[$i] = $xd[$i];
                }
            }
        }
        return reshape($x, $dims);
    }

    private function axesArg(array $in, array $a, int $inputIndex, bool $asInput): ?array
    {
        if ($asInput) {
            $v = $in[$inputIndex] ?? null;
            if ($v === null) {
                return null;
            }
            $sv = $this->sv($v);
            if ($sv === null || !$sv->known()) {
                throw new \RuntimeException('The axes of an operator must be constants');
            }
            return $sv->items;
        }
        return $a['axes'] ?? null;
    }

    private function unsqueeze(Expression|Tensor|SV $xv, ?array $axes): Expression|Tensor|SV
    {
        if ($xv instanceof SV) {
            if ($xv->scalar && $axes === [0]) {
                return new SV($xv->items, false, $xv->dtype);
            }
            throw new \RuntimeException('Unsqueeze of a shape value other than a scalar');
        }
        $x = $xv;
        $dims = $this->dims($x);
        $rank = count($dims) + count($axes);
        $axes = array_map(fn($ax) => $ax < 0 ? $ax + $rank : $ax, $axes);
        $out = [];
        $j = 0;
        for ($i = 0; $i < $rank; $i++) {
            $out[] = in_array($i, $axes, true) ? 1 : $dims[$j++];
        }
        return reshape($x, $out);
    }

    private function squeeze(Expression|Tensor|SV $xv, ?array $axes): Expression|Tensor|SV
    {
        if ($xv instanceof SV) {
            return new SV($xv->items, true, $xv->dtype);
        }
        $dims = $this->dims($xv);
        $rank = count($dims);
        if ($axes === null) {
            $axes = [];
            foreach ($dims as $i => $d) {
                if ($d === 1) {
                    $axes[] = $i;
                }
            }
        } else {
            $axes = array_map(fn($ax) => $ax < 0 ? $ax + $rank : $ax, $axes);
        }
        $out = [];
        foreach ($dims as $i => $d) {
            if (!in_array($i, $axes, true)) {
                $out[] = $d;
            }
        }
        return reshape($xv, $out);
    }

    private function flatten(Expression|Tensor $x, int $axis): Expression
    {
        $dims = $this->dims($x);
        $axis = $axis < 0 ? $axis + count($dims) : $axis;
        $p = fn(array $l) => array_reduce($l, fn($c, $d) => is_int($c) && is_int($d) ? $c * $d : mul($c, $d), 1);
        return reshape($x, [$p(array_slice($dims, 0, $axis)), $p(array_slice($dims, $axis))]);
    }

    private function expand(Expression|Tensor|SV $xv, Expression|Tensor|SV $shape): Expression|Tensor
    {
        $x = $this->tensor($xv);
        $target = $this->dimList($shape);
        $xd = $this->dims($x);
        $rank = \max(count($xd), count($target));
        $xd = array_merge(array_fill(0, $rank - count($xd), 1), $xd);
        $target = array_merge(array_fill(0, $rank - count($target), 1), $target);
        $out = [];
        foreach ($target as $i => $t) {
            // a dimension that is 1 on one side takes the other side; dynamic ones are resolved with maximum() (equal dimensions, or one of them 1)
            if (is_int($t) && is_int($xd[$i])) {
                $out[] = $t === 1 ? $xd[$i] : $t;
            } elseif ($t === 1) {
                $out[] = $xd[$i];
            } elseif ($xd[$i] === 1) {
                $out[] = $t;
            } else {
                $out[] = maximum($this->asExpr($t), $this->asExpr($xd[$i]));
            }
        }
        return broadcast_to($x, $out);
    }

    private function asExpr(int|Expression $d): Expression|Tensor
    {
        return is_int($d) ? $this->makeInts([$d], true) : $d;
    }

    private function gather(Expression|Tensor|SV $xv, Expression|Tensor|SV $idx, int $axis): Expression|Tensor|SV
    {
        $si = $this->sv($idx);
        if ($xv instanceof SV && $si !== null && $si->known()) {
            $items = [];
            foreach ($si->items as $i) {
                $items[] = $xv->items[$i < 0 ? $i + count($xv->items) : $i];
            }
            return $si->scalar ? new SV([$items[0]], true, $xv->dtype) : new SV($items, false, $xv->dtype);
        }
        $x = $this->tensor($xv);
        $i = $si !== null && $si->known() ? $this->tensor($si) : $this->tensor($idx);
        return take($x, $i, $axis);
    }

    private function sliceOp(array $in, array $a, int $opset): Expression|Tensor|SV
    {
        if ($opset >= 10) {
            $starts = $this->sv($in[1]);
            $ends = $this->sv($in[2]);
            $axes = ($in[3] ?? null) !== null ? $this->sv($in[3])->items : null;
            $steps = ($in[4] ?? null) !== null ? $this->sv($in[4])->items : null;
            $starts = $starts->items;
            $ends = $ends->items;
        } else {
            $starts = $a['starts'];
            $ends = $a['ends'];
            $axes = $a['axes'] ?? null;
            $steps = null;
        }
        $axes ??= range(0, count($starts) - 1);
        $steps ??= array_fill(0, count($starts), 1);
        $x = $in[0];
        if ($x instanceof SV) {
            $n = count($x->items);
            $s = $starts[0];
            $e = $ends[0];
            $st = $steps[0];
            if (!is_int($s) || !is_int($e)) {
                throw new \RuntimeException('Slice of a shape value with dynamic bounds');
            }
            $idx = $this->pyRange($n, $s, $e, $st);
            return new SV(array_map(fn($i) => $x->items[$i], $idx), false, $x->dtype);
        }
        $x = $this->tensor($x);
        $rank = $x->ndim;
        $ranges = array_fill(0, $rank, [null, null]);
        foreach ($axes as $k => $ax) {
            $ax = $ax < 0 ? $ax + $rank : $ax;
            $st = $steps[$k];
            if (!is_int($st)) {
                throw new \RuntimeException('Slice with a step that is not constant');
            }
            $s = $starts[$k];
            $e = $ends[$k];
            $dim = $x->shape[$ax];
            if (is_int($dim)) {
                // ONNX clamps its bounds into the tensor before it counts: start into [0, dim] (dim - 1 when stepping down), end into [0, dim] ([-1, dim - 1] down)
                if (is_int($s)) {
                    $s = $s < 0 ? $s + $dim : $s;
                    $s = $st > 0 ? \min(\max($s, 0), $dim) : \min(\max($s, 0), $dim - 1);
                }
                if (is_int($e)) {
                    $e = $e < 0 ? $e + $dim : $e;
                    $e = $st > 0 ? \min(\max($e, 0), $dim) : \min(\max($e, -1), $dim - 1);
                    if ($e === -1) {
                        $e = null;   // down to and including the first element
                    }
                }
            } else {
                $big = 1 << 31;   // a dynamic dimension: limits like INT64_MAX mean "to the end"
                if (is_int($e) && ($e >= $big || $e <= -$big)) {
                    $e = $st > 0 ? ($e > 0 ? null : 0) : ($e < 0 ? null : $big);
                }
                if (is_int($s) && ($s >= $big || $s <= -$big)) {
                    $s = $st > 0 ? ($s > 0 ? $big : 0) : ($s > 0 ? null : -$big);
                }
            }
            $ranges[$ax] = $st === 1 ? [$s, $e] : [$s, $e, $st];
        }
        return slice($x, $ranges);
    }

    /** the indices that Python's range(start, stop, step) selects from n items */
    private function pyRange(int $n, int $start, int $stop, int $step): array
    {
        $start = $start < 0 ? \max($step < 0 ? -1 : 0, $start + $n) : min($start, $step < 0 ? $n - 1 : $n);
        $stop = $stop < 0 ? \max($step < 0 ? -1 : 0, $stop + $n) : min($stop, $step < 0 ? $n - 1 : $n);
        return $step > 0 ? ($start < $stop ? range($start, $stop - 1, $step) : []) : ($start > $stop ? range($start, $stop + 1, $step) : []);
    }

    private function concatOp(array $in, int $axis): Expression|Tensor|SV
    {
        $allSv = true;
        foreach ($in as $v) {
            if (!($v instanceof SV || ($v instanceof Tensor && $this->smallInts($v) !== null))) {
                $allSv = false;
            }
        }
        if ($allSv && $axis === 0) {
            $items = [];
            $dt = null;
            foreach ($in as $v) {
                $sv = $this->sv($v);
                $items = array_merge($items, $sv->items);
                $dt ??= $sv->dtype;
            }
            return new SV($items, false, $dt);
        }
        return concat(array_map(fn($v) => $this->tensor($v), $in), $axis);
    }

    private function split(array $in, array $a, array $n, int $opset): array
    {
        $x = $this->tensor($in[0]);
        $axis = (int)($a['axis'] ?? 0);
        $rank = $x->ndim;
        $axis = $axis < 0 ? $axis + $rank : $axis;
        $nout = count($n['outputs']);
        $sizes = $opset >= 13 ? (($in[1] ?? null) !== null ? $this->sv($in[1])->items : null) : ($a['split'] ?? null);
        if ($sizes === null) {
            $dim = $x->shape[$axis];
            if (!is_int($dim)) {
                throw new \RuntimeException('Split of a dynamic dimension into equal parts');
            }
            $parts = (int)($a['num_outputs'] ?? $nout);
            $each = intdiv($dim + $parts - 1, $parts);
            $sizes = [];
            for ($i = 0; $i < $parts; $i++) {
                $sizes[] = min($each, $dim - $i * $each);
            }
        }
        $outs = [];
        $at = 0;
        foreach ($sizes as $s) {
            $ranges = array_fill(0, $rank, [null, null]);
            $ranges[$axis] = [$at, $at + $s];
            $outs[] = slice($x, $ranges);
            $at += $s;
        }
        return $outs;
    }

    private function tile(Expression|Tensor $x, Expression|Tensor|SV $repeats): Expression|Tensor
    {
        $r = $this->sv($repeats);
        if ($r === null || !$r->known()) {
            throw new \RuntimeException('Tile with repeats that are not constant');
        }
        foreach ($r->items as $axis => $times) {
            if ($times > 1) {
                $x = concat(array_fill(0, $times, $x), $axis);
            }
        }
        return $x;
    }

    private function padOp(array $in, array $a, int $opset): Expression|Tensor
    {
        $x = $this->tensor($in[0]);
        if (($a['mode'] ?? 'constant') !== 'constant') {
            throw new \RuntimeException('Pad: only the constant mode is supported');
        }
        $pads = $opset >= 11 ? $this->sv($in[1])->items : $a['pads'];
        $value = 0;
        if ($opset >= 11 && ($in[2] ?? null) !== null) {
            $cv = $in[2];
            $value = $cv instanceof SV ? $cv->items[0] : $cv->value;
        } elseif (isset($a['value'])) {
            $value = $a['value'];
        }
        $rank = $x->ndim;
        $widths = [];
        for ($i = 0; $i < $rank; $i++) {
            $widths[] = [$pads[$i], $pads[$i + $rank]];
            if ($pads[$i] < 0 || $pads[$i + $rank] < 0) {
                throw new \RuntimeException('Pad with negative widths');
            }
        }
        return pad($x, $widths, $value);
    }

    private function reduce(string $op, array $in, array $a, int $opset): Expression|Tensor
    {
        $x = $this->tensor($in[0]);
        $keep = (bool)($a['keepdims'] ?? 1);
        $asInput = $op === 'ReduceSum' ? $opset >= 13 : $opset >= 18;
        $axes = $this->axesArg($in, $a, 1, $asInput);
        if ($axes === null && ($a['noop_with_empty_axes'] ?? 0)) {
            return $x;
        }
        $rank = $x->ndim;
        if ($axes !== null) {
            $axes = array_map(fn($ax) => $ax < 0 ? $ax + $rank : $ax, $axes);
        }
        $count = function () use ($x, $axes, $rank) {
            $c = 1;
            foreach ($axes ?? range(0, $rank - 1) as $ax) {
                $d = $x->shape[$ax];
                $c = is_int($c) && is_int($d) ? $c * $d : mul($c, $d);
            }
            return $c;
        };
        switch ($op) {
            case 'ReduceSum': return sum($x, $axes, $keep);
            case 'ReduceMean': return div(sum($x, $axes, $keep), $count());
            case 'ReduceMax': return max($x, $axes, $keep);
            case 'ReduceMin': return neg(max(neg($x), $axes, $keep));
            case 'ReduceProd': return \Skein\prod($x, $axes, $keep);
            case 'ReduceL1': return sum(where(less($x, 0), neg($x), $x), $axes, $keep);
            case 'ReduceL2': return sqrt(sum(mul($x, $x), $axes, $keep));
            case 'ReduceSumSquare': return sum(mul($x, $x), $axes, $keep);
            case 'ReduceLogSumExp':
                $m = max($x, $axes, true);
                $r = add(log(sum(exp(sub($x, $m)), $axes, true)), $m);
                return $keep ? $r : $this->dropAxes($r, $axes ?? range(0, $rank - 1));
        }
        throw new \LogicException($op);
    }

    private function dropAxes(Expression|Tensor $x, array $axes): Expression
    {
        $out = [];
        foreach ($this->dims($x) as $i => $d) {
            if (!in_array($i, $axes, true)) {
                $out[] = $d;
            }
        }
        return reshape($x, $out);
    }

    /** before opset 13 the operand was flattened to 2-D at the axis, and the softmax taken over the second dimension */
    private function softmaxOp(Expression|Tensor $x, int $axis, bool $log, int $opset): Expression
    {
        $rank = $x->ndim;
        $axis = $axis < 0 ? $axis + $rank : $axis;
        if ($opset >= 13 || $axis === $rank - 1) {
            return $this->softmax($x, $axis, $log);
        }
        return reshape($this->softmax($this->flatten($x, $axis), 1, $log), $this->dims($x));
    }

    private function softmax(Expression|Tensor $x, int $axis, bool $log): Expression
    {
        $m = max($x, $axis, true);
        $z = sub($x, $m);
        $e = exp($z);
        $s = sum($e, $axis, true);
        return $log ? sub($z, log($s)) : div($e, $s);
    }

    /** the first index of the largest (smallest) value along an axis */
    private function argmax(Expression|Tensor $x, int $axis, bool $keep, bool $min): Expression
    {
        $rank = $x->ndim;
        $axis = $axis < 0 ? $axis + $rank : $axis;
        $n = $x->shape[$axis];
        $v = $min ? neg($x) : $x;
        $shape = array_fill(0, $rank, 1);
        $shape[$axis] = $n;
        $idx = reshape(flip(arange(0, $n, 1, DType::Int32)), $shape);   // n-1-i (Int32: the maximum of Int64 values is not exact on every backend)
        $score = where(equal($v, max($v, $axis, true)), $idx, -1);
        return cast(sub(is_int($n) ? $n - 1 : sub($n, 1), max($score, $axis, $keep)), DType::Int64);
    }
}

/** Decompositions of composite nodes into primitives: what the reference backend (and any other that does not run the ONNX node) computes. */
final class Composites
{
    private static function mean(Expression|Tensor $x, array $axes): Expression
    {
        $count = 1;
        foreach ($axes as $ax) {
            $d = $x->shape[$ax];
            $count = is_int($count) && is_int($d) ? $count * $d : mul($count, $d);
        }
        return div(sum($x, $axes, true), $count);
    }

    private static function normAxes(Expression|Tensor $x, int $axis): array
    {
        $rank = $x->ndim;
        $axis = $axis < 0 ? $axis + $rank : $axis;
        return range($axis, $rank - 1);
    }

    private static function rms(Expression|Tensor $x, array $axes, float $eps): Expression
    {
        return mul($x, reciprocal(sqrt(add(self::mean(mul($x, $x), $axes), $eps))));
    }

    public static function SimplifiedLayerNormalization(array $in, array $a, int $opset): array
    {
        $x = $in[0];
        $y = mul(self::rms($x, self::normAxes($x, (int)($a['axis'] ?? -1)), (float)($a['epsilon'] ?? 1e-5)), $in[1]);
        return [$y, null];
    }

    public static function LayerNormalization(array $in, array $a, int $opset): array
    {
        $x = $in[0];
        $axes = self::normAxes($x, (int)($a['axis'] ?? -1));
        $mean = self::mean($x, $axes);
        $d = sub($x, $mean);
        $inv = reciprocal(sqrt(add(self::mean(mul($d, $d), $axes), (float)($a['epsilon'] ?? 1e-5))));
        $y = mul(mul($d, $inv), $in[1]);
        if (($in[2] ?? null) !== null) {
            $y = add($y, $in[2]);
        }
        return [$y, $mean, $inv];
    }

    public static function SkipSimplifiedLayerNormalization(array $in, array $a, int $opset): array
    {
        $s = add($in[0], $in[1]);
        if (($in[3] ?? null) !== null) {
            $s = add($s, $in[3]);
        }
        $x = $s;
        $y = mul(self::rms($x, [$x->ndim - 1], (float)($a['epsilon'] ?? 1e-5)), $in[2]);
        return [$y, null, null, $s];
    }

    public static function SkipLayerNormalization(array $in, array $a, int $opset): array
    {
        $s = add($in[0], $in[1]);
        if (($in[4] ?? null) !== null) {
            $s = add($s, $in[4]);
        }
        $axes = [$s->ndim - 1];
        $mean = self::mean($s, $axes);
        $d = sub($s, $mean);
        $inv = reciprocal(sqrt(add(self::mean(mul($d, $d), $axes), (float)($a['epsilon'] ?? 1e-12))));
        $y = mul(mul($d, $inv), $in[2]);
        if (($in[3] ?? null) !== null) {
            $y = add($y, $in[3]);
        }
        return [$y, $mean, $inv, $s];
    }

    /** com.microsoft.RotaryEmbedding: input [B,S,hidden] or [B,heads,S,head], position_ids [B,S] (or [1]: the first position), cos/sin caches [positions, rotary_dim/2] */
    public static function RotaryEmbedding(array $in, array $a, int $opset): array
    {
        [$x, $pos, $cosCache, $sinCache] = $in;
        if (($a['is_packed_batching'] ?? 0) || (float)($a['scale'] ?? 1.0) !== 1.0) {
            throw new \RuntimeException('RotaryEmbedding with is_packed_batching or scale is not supported by the decomposition');
        }
        $interleaved = (bool)($a['interleaved'] ?? 0);
        $half = $cosCache->shape[1];
        $rot = (int)($a['rotary_embedding_dim'] ?? 0) ?: $half * 2;
        $heads = (int)($a['num_heads'] ?? 0);
        $three = $x->ndim === 3;
        $dims = $x->shape->toArray();
        if ($three) {
            [$b, $s, $hidden] = $dims;
            $heads = $heads ?: intdiv($hidden, $rot);
            $head = intdiv($hidden, $heads);
            $x4 = reshape($x, [$b, $s, $heads, $head]);
        } else {
            [$b, $heads, $s, $head] = $dims;
            $x4 = permute_dims($x, [0, 2, 1, 3]);   // [B, S, heads, head]
        }
        if ($pos->ndim === 1 && $pos->shape[0] === 1) {   // one start position for the whole batch
            $pos = add(arange(0, $s, 1, DType::Int64), cast($pos, DType::Int64));
        }
        $cos = reshape(take($cosCache, $pos, 0), [$b, $s, 1, $half]);
        $sin = reshape(take($sinCache, $pos, 0), [$b, $s, 1, $half]);
        $full = [[null, null], [null, null], [null, null]];
        if ($interleaved) {
            $part = slice($x4, array_merge($full, [[0, $rot]]));
            $pairs = reshape($part, [$b, $s, $heads, $half, 2]);
            $e = reshape(slice($pairs, [[null, null], [null, null], [null, null], [null, null], [0, 1]]), [$b, $s, $heads, $half]);
            $o = reshape(slice($pairs, [[null, null], [null, null], [null, null], [null, null], [1, 2]]), [$b, $s, $heads, $half]);
            $e2 = sub(mul($e, $cos), mul($o, $sin));
            $o2 = add(mul($e, $sin), mul($o, $cos));
            $rotated = reshape(concat([reshape($e2, [$b, $s, $heads, $half, 1]), reshape($o2, [$b, $s, $heads, $half, 1])], 4), [$b, $s, $heads, $rot]);
        } else {
            $x1 = slice($x4, array_merge($full, [[0, $half]]));
            $x2 = slice($x4, array_merge($full, [[$half, $rot]]));
            $rotated = concat([sub(mul($x1, $cos), mul($x2, $sin)), add(mul($x1, $sin), mul($x2, $cos))], 3);
        }
        $y4 = $rot < $head ? concat([$rotated, slice($x4, array_merge($full, [[$rot, null]]))], 3) : $rotated;
        return [$three ? reshape($y4, [$b, $s, $heads * $head]) : permute_dims($y4, [0, 2, 1, 3])];
    }

    /** com.microsoft.GroupQueryAttention without rotary embedding inside and without a local window: causal attention over past + new keys */
    public static function GroupQueryAttention(array $in, array $a, int $opset): array
    {
        return self::gqa($in, $a, false);
    }

    /**
     * The same with the key/value buffer shared between past and present, as ONNX Runtime GenAI uses it: past_key and past_value are buffers of the maximum length, the new keys and values are
     * written at position seqlens_k + 1 - sequence_length (the position of the first batch entry for all of them), present_key and present_value are the buffers again. Run with
     * computeInto() and the present outputs over the past inputs it is an update in place, on onnxruntime too.
     */
    public static function GroupQueryAttentionShared(array $in, array $a, int $opset): array
    {
        return self::gqa($in, $a, true);
    }

    private static function gqa(array $in, array $a, bool $shared): array
    {
        [$q, $k, $v, $pastK, $pastV, $seqlensK] = $in;
        if ($k === null || $v === null) {
            throw new \RuntimeException('GroupQueryAttention with packed query/key/value is not supported by the decomposition');
        }
        if (($a['do_rotary'] ?? 0) || (int)($a['local_window_size'] ?? -1) !== -1 || ($in[10] ?? null) !== null || ($a['smooth_softmax'] ?? 0) || ($in[11] ?? null) !== null) {
            throw new \RuntimeException('GroupQueryAttention with do_rotary, local_window_size, attention_bias or smooth_softmax is not supported by the decomposition');
        }
        $heads = (int)$a['num_heads'];
        $kvHeads = (int)$a['kv_num_heads'];
        $group = intdiv($heads, $kvHeads);
        [$b, $s, $hidden] = $q->shape->toArray();
        $d = intdiv(is_int($hidden) ? $hidden : throw new \RuntimeException('The hidden size of the query must be known'), $heads);
        $scale = (float)($a['scale'] ?? 0.0) ?: 1.0 / \sqrt($d);
        $q4 = permute_dims(reshape($q, [$b, $s, $heads, $d]), [0, 2, 1, 3]);
        $k4 = permute_dims(reshape($k, [$b, $s, $kvHeads, $d]), [0, 2, 1, 3]);
        $v4 = permute_dims(reshape($v, [$b, $s, $kvHeads, $d]), [0, 2, 1, 3]);
        if ($shared) {
            $pos = reshape(sub(add(take(reshape(cast($seqlensK, DType::Int64), [-1]), Importer::zero(), 0), 1), $s), []);   // the first batch entry's position, 0-d
            $presentK = \Skein\update_slice($pastK, $k4, [0, 0, $pos, 0]);
            $presentV = \Skein\update_slice($pastV, $v4, [0, 0, $pos, 0]);
        } else {
            $presentK = $pastK === null ? $k4 : concat([$pastK, $k4], 2);
            $presentV = $pastV === null ? $v4 : concat([$pastV, $v4], 2);
        }
        $total = $presentK->shape[2];
        $expand = function ($t) use ($b, $kvHeads, $group, $total, $d, $heads) {
            if ($group === 1) {
                return $t;
            }
            return reshape(broadcast_to(reshape($t, [$b, $kvHeads, 1, $total, $d]), [$b, $kvHeads, $group, $total, $d]), [$b, $heads, $total, $d]);
        };
        $kk = $expand($presentK);
        $vv = $expand($presentV);
        $scores = mul(matmul($q4, permute_dims($kk, [0, 1, 3, 2])), $scale);
        $softcap = (float)($a['softcap'] ?? 0.0);
        if ($softcap > 0.0) {
            $scores = mul(tanh(div($scores, $softcap)), $softcap);
        }
        // query i of batch b is at position seqlens_k[b] + 1 - s + i: it sees the keys at positions up to its own
        $qpos = add(reshape(cast($seqlensK, DType::Int64), [$b, 1, 1, 1]), sub(reshape(arange(0, $s, 1, DType::Int64), [1, 1, $s, 1]), sub($s, 1)));
        $kpos = reshape(arange(0, $total, 1, DType::Int64), [1, 1, 1, $total]);
        $scores = where(less($kpos, add($qpos, 1)), $scores, -INF);
        $m = max($scores, 3, true);
        $e = exp(sub($scores, $m));
        $p = div($e, sum($e, 3, true));
        $out = matmul($p, $vv);
        return [reshape(permute_dims($out, [0, 2, 1, 3]), [$b, $s, $hidden]), $presentK, $presentV];
    }
}
