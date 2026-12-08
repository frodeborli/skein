<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* The cases of the differential op tests: diffops_build() makes an operation's results from Inputs (oracle.py computes the same in torch, by the
 * same key), diffops_cases() lists the cases (dtypes, shapes from rank 0 to 6, size-0 and size-1 axes, broadcasting, strided inputs). */
use Buffers\DType;
use Skein\{Arange, Argmax, Bitcast, Argmin, Argsort, Attention, BroadcastTo, Cast, Clamp, Concat, Contiguous, CrossEntropy, Div, Einsum, Flip, Full, Gelu, L2Normalize, LayerNorm, LogSoftmax, MatMul, Minimum, Norm, OneHot, Pad, Permute, RepeatInterleave, Reshape, RmsNorm, Rope, ScatterAdd, ScatterMax, ScatterMin, SetRows, Slice, Softmax, Sort, Sum, Take, TakeAlongAxis, UpdateSlice, Where};
use Skein\nn\functional\{BinaryCrossEntropyWithLogits, Conv1d, Conv2d, Embedding, HuberLoss, KlDiv, NllLoss};
use Skein\linalg\{Cholesky, Eigh, Eye, Lu, MatrixTranspose, Pinv, Qr, Slogdet, Svd, TriangularSolve};
use Skein\fft\{Irfft, Irfftn, Rfft, Rfftn};

const DIFFOPS_UNARY = ['neg', 'exp', 'log', 'sqrt', 'sin', 'cos', 'tanh', 'erf', 'sigmoid', 'reciprocal'];
const DIFFOPS_BINARY = ['add', 'sub', 'mul', 'div', 'pow', 'maximum', 'less', 'equal', 'floor_divide', 'remainder', 'fmod'];
const DIFFOPS_BITWISE = ['bitwise_and', 'bitwise_or', 'bitwise_xor', 'bitwise_left_shift', 'bitwise_right_shift'];
const DIFFOPS_STD = ['abs', 'rsqrt', 'log1p', 'minimum', 'min', 'mean', 'argmax', 'log_softmax', 'l2_normalize'];

function diffops_build(string $op, array $I, array $a): array
{
    if (in_array($op, DIFFOPS_UNARY, true) || in_array($op, ['silu', 'softplus', 'relu', 'elu', 'leaky_relu'], true)) return [diffops_new('', $op, $I['x'])];
    if (in_array($op, DIFFOPS_BINARY, true) || in_array($op, DIFFOPS_BITWISE, true)) return [diffops_new('', $op, $I['a'], $I['b'])];
    return match ($op) {
        'abs', 'rsqrt', 'log1p' => [diffops_new('', $op, $I['x'])],
        'minimum' => [new Minimum($I['a'], $I['b'])],
        'gelu' => [new Gelu($I['x'], $a['approximate'])],
        'where' => [new Where($I['c'], $I['a'], $I['b'])],
        'cast' => [new Cast($I['x'], constant(DType::class . '::' . $a['to']))],
        'bitcast' => [new Bitcast($I['x'], constant(DType::class . '::' . $a['to']))],
        'sum', 'max', 'prod' => [diffops_new('', $op, $I['x'], $a['axis'], $a['keepdims'])],
        'min', 'mean' => [diffops_new('', $op, $I['x'], $a['axis'], $a['keepdims'])],
        'argmax' => [new Argmax($I['x'], $a['axis'])],
        'matmul' => [new MatMul($I['a'], $I['b'])],
        'reshape' => [new Reshape($I['x'], $a['shape'])],
        'permute' => [new Permute($I['x'], $a['axes'])],
        'broadcast_to' => [new BroadcastTo($I['x'], $a['shape'])],
        'slice' => [new Slice($I['x'], $a['ranges'])],
        'pad' => [new Pad($I['x'], $a['widths'], $a['value'])],
        'flip' => [new Flip($I['x'], $a['axes'])],
        'update_slice' => [new UpdateSlice($I['x'], $I['u'], $a['start'])],
        'concat' => [new Concat(array_values(array_filter($I, fn($k) => $k[0] === 'x', ARRAY_FILTER_USE_KEY)), $a['axis'])],
        'contiguous' => [new Contiguous($I['x'])],
        'take' => [new Take($I['x'], $I['i'], $a['axis'])],
        'scatter_add' => [new ScatterAdd($I['x'], $I['i'], $I['u'], $a['axis'])],
        'scatter_max' => [new ScatterMax($I['x'], $I['i'], $I['u'], $a['axis'])],
        'scatter_min' => [new ScatterMin($I['x'], $I['i'], $I['u'], $a['axis'])],
        'topk' => (fn($t) => [$t, $t->indices])(new Skein\Topk($I['x'], $a['k'], $a['axis'], $a['largest'])),
        'set_rows' => [new SetRows($I['x'], $I['i'], $I['u'])],
        'full' => [new Full($a['shape'], $a['value'], constant(DType::class . '::' . $a['dtype']))],
        'arange' => [new Arange($a['start'], $a['stop'], $a['step'], constant(DType::class . '::' . $a['dtype']))],
        'softmax' => [new Softmax($I['x'], $a['axis'])],
        'log_softmax' => [new LogSoftmax($I['x'], $a['axis'])],
        'l2_normalize' => [new L2Normalize($I['x'], $a['axis'])],
        'rms_norm' => [new RmsNorm($I['x'], $I['w'] ?? null, 1e-6)],
        'layer_norm' => [new LayerNorm($I['x'], $I['w'] ?? null, $I['b'] ?? null, 1e-5)],
        'cross_entropy' => [new CrossEntropy($I['x'], $I['t'], Skein\Reduction::from($a['reduction']), $a['ignore'])],
        'attention' => [new Attention($I['q'], $I['k'], $I['v'], null, null, $a['causal'])],
        'rope' => [new Rope($I['x'], $I['p'], $a['theta'], $a['rd'], $a['il'])],
        'conv1d' => [new Conv1d($I['x'], $I['w'], $I['b'] ?? null, $a['stride'], $a['padding'], $a['dilation'])],
        'conv2d' => [new Conv2d($I['x'], $I['w'], $I['b'] ?? null, $a['stride'], $a['padding'], $a['dilation'], $a['groups'] ?? 1)],
        'group_norm' => [new \Skein\GroupNorm($I['x'], $a['groups'], $I['w'] ?? null, $I['b'] ?? null, $a['eps'])],
        'embedding' => [new Embedding($I['i'], $I['x'])],
        'repeat_interleave' => [new RepeatInterleave($I['x'], $a['times'], $a['axis'])],
        'greater', 'less_equal', 'greater_equal', 'not_equal', 'logical_and', 'logical_or' => [diffops_new('', $op, $I['a'], $I['b'])],
        'logical_not', 'floor', 'ceil', 'trunc', 'round', 'sign' => [diffops_new('', $op, $I['x'])],
        'isnan', 'isinf', 'isfinite' => [diffops_new('', $op, new Div($I['a'], $I['b']))],   /* (0/0, 1/0: NaN and infinities) */
        'clamp' => [new Clamp($I['x'], $a['min'], $a['max'])],
        'any', 'all', 'logsumexp' => [diffops_new('', $op, $I['x'], $a['axis'], $a['keepdims'])],
        'argmin' => [new Argmin($I['x'], $a['axis'])],
        'variance', 'std' => [diffops_new('', $op, $I['x'], $a['axis'], $a['keepdims'], $a['correction'])],
        'norm' => [new Norm($I['x'], match ($a['ord']) { 'inf' => INF, '-inf' => -INF, default => $a['ord'] }, $a['axis'], $a['keepdims'])],
        'cumsum', 'cumprod', 'cummax', 'cummin' => [diffops_new('', $op, $I['x'], $a['axis'])],
        'sort' => diffops_results(new Sort($I['x'], $a['axis'], $a['descending']), 'values', 'indices'),
        'argsort' => [new Argsort($I['x'], $a['axis'], $a['descending'])],
        'take_along_axis' => [new TakeAlongAxis($I['x'], $I['i'], $a['axis'])],
        'triu', 'tril' => [diffops_new('', $op, $I['x'], $a['diagonal'])],
        'one_hot' => [new OneHot($I['i'], $a['n'], constant(DType::class . '::' . $a['dtype']))],
        'einsum' => [new Einsum($a['spec'], ...array_values(array_filter($I, fn($k) => $k[0] === 'x', ARRAY_FILTER_USE_KEY)))],
        'max_pool2d', 'avg_pool2d' => [diffops_new("nn\\functional\\", $op, $I['x'], $a['kernel'], $a['stride'], $a['padding'])],
        /* losses (round 40) */
        'mse_loss', 'l1_loss' => [diffops_new("nn\\functional\\", $op, $I['x'], $I['y'], $a['reduction'])],
        'huber_loss' => [new HuberLoss($I['x'], $I['y'], $a['reduction'], $a['delta'])],
        'binary_cross_entropy_with_logits' => [new BinaryCrossEntropyWithLogits($I['x'], $I['y'], $a['reduction'])],
        'nll_loss' => [new NllLoss(new LogSoftmax($I['x'], 1), $I['i'], $a['reduction'])],
        'kl_div' => [new KlDiv(new LogSoftmax($I['x'], 1), $I['y'] / new Sum($I['y'], 1, true), $a['reduction'])],
        /* linear algebra (cholesky of x x^T + n I, a triangle with n added to its diagonal: well conditioned) */
        'cholesky' => [new Cholesky(diffops_spd($I['x']), $a['upper'])],
        'triangular_solve' => [new TriangularSolve(diffops_diag_up($I['a']), $I['b'], $a['lower'], $a['left'], $a['transpose'], $a['unit'])],
        'lu' => diffops_results(new Lu($I['a']), 'p', 'l', 'u'),
        'det', 'inv', 'eigvalsh', 'svdvals' => [diffops_new("linalg\\", $op, $I['a'])],
        'slogdet' => diffops_results(new Slogdet($I['a']), 'sign', 'logabsdet'),
        'eigh' => diffops_results(new Eigh($I['a']), 'eigenvalues', 'eigenvectors'),
        'solve', 'lstsq' => [diffops_new("linalg\\", $op, $I['a'], $I['b'])],
        'qr' => $a['mode'] === 'r' ? [new Qr($I['a'], 'r')] : diffops_results(new Qr($I['a'], $a['mode']), 'q', 'r'),
        'svd' => diffops_results(new Svd($I['a'], false), 'u', 's', 'vh'),
        'pinv' => [new Pinv($I['a'])],
        /* Fourier transforms: complex values as [re, im] (inputs x and y) */
        'fft', 'ifft' => diffops_results(diffops_new("fft\\", $op, $I['x'], $I['y'] ?? null, $a['n'], $a['axis'], $a['norm']), 'real', 'imag'),
        'rfft' => diffops_results(new Rfft($I['x'], $a['n'], $a['axis'], $a['norm']), 'real', 'imag'),
        'irfft' => [new Irfft($I['x'], $I['y'], $a['n'], $a['axis'], $a['norm'])],
        'fftn', 'ifftn' => diffops_results(diffops_new("fft\\", $op, $I['x'], $I['y'] ?? null, $a['s'], $a['axes'], $a['norm']), 'real', 'imag'),
        'rfftn' => diffops_results(new Rfftn($I['x'], $a['s'], $a['axes'], $a['norm']), 'real', 'imag'),
        'irfftn' => [new Irfftn($I['x'], $I['y'], $a['s'], $a['axes'], $a['norm'])],
        /* round 66 */
        'tan', 'atan', 'asin', 'acos', 'sinh', 'cosh', 'expm1', 'log2', 'log10', 'hardsigmoid', 'hardswish', 'mish', 'selu', 'logsigmoid', 'softsign' => [diffops_new('', $op, $I['x'])],
        'atan2' => [new Skein\Atan2($I['a'], $I['b'])],
        'hardtanh' => [new Skein\Hardtanh($I['x'], $a['min'], $a['max'])],
        'glu' => [new Skein\Glu($I['x'], $a['axis'])],
        'stack' => [new Skein\Stack(array_values(array_filter($I, fn($k) => $k[0] === 'x', ARRAY_FILTER_USE_KEY)), $a['axis'])],
        'roll' => [new Skein\Roll($I['x'], $a['shifts'], $a['axis'])],
        'tile' => [new Skein\Tile($I['x'], $a['reps'])],
        'conv_transpose2d' => [new Skein\nn\functional\ConvTranspose2d($I['x'], $I['w'], $I['b'] ?? null, $a['stride'], $a['padding'], $a['output_padding'], $a['dilation'])],
        'binary_cross_entropy' => [new Skein\nn\functional\BinaryCrossEntropy($I['x'], $I['y'], $a['reduction'])],
        'smooth_l1_loss' => [new Skein\nn\functional\SmoothL1Loss($I['x'], $I['y'], $a['reduction'], $a['beta'])],
        'cosine_similarity' => [new Skein\nn\functional\CosineSimilarity($I['a'], $I['b'], $a['axis'])],
        /* widen round 15: results whose size depends on the values, in their bounded form (size:, ->count) */
        /* widen round 15: complex dtypes */
        'complex' => [new Skein\Complex($I['a'], $I['b'])],
        'real', 'imag', 'conj', 'angle', 'view_as_real', 'view_as_complex' => [diffops_new('', $op, $I['x'])],
        'nonzero' => diffops_results(new Skein\Nonzero($I['x'], $a['size'], $a['fill']), 'indices', 'count'),
        'masked_select' => diffops_results(new Skein\MaskedSelect($I['x'], $I['m'], $a['size'], $a['fill']), 'values', 'count'),
        'masked_scatter' => [new Skein\MaskedScatter($I['x'], $I['m'], $I['u'])],
        'unique' => diffops_results(new Skein\Unique($I['x'], $a['size'], $a['fill']), 'values', 'inverse', 'counts', 'count'),
        default => throw new LogicException("no case builder for $op"),
    };
}

/** an operation of a case by its function's name ($op in snake case under the namespace $ns of Skein: floor_divide is Skein\FloorDivide) */
function diffops_new(string $ns, string $op, mixed ...$args): Skein\Expression
{
    $name = ['isnan' => 'IsNan', 'isinf' => 'IsInf', 'isfinite' => 'IsFinite', 'logsumexp' => 'LogSumExp', 'logsigmoid' => 'LogSigmoid'][$op] ?? str_replace('_', '', ucwords($op, '_'));
    $class = "Skein\\$ns$name";
    return new $class(...$args);
}

/** the results of an operation of several, by name, in the order the oracle has them */
function diffops_results(Skein\Expression $e, string ...$names): array
{
    return array_map(fn($n) => $e->$n, $names);
}

/** x x^T + n I (symmetric positive definite, its condition at most about 1 + |x|^2 / n) */
function diffops_spd($x): Skein\Expression
{
    $n = $x->shape[$x->ndim - 1];
    return new MatMul($x, new MatrixTranspose($x), Skein\Precision::Highest) + new Eye($n, $x->dtype) * $n;
}

/** a with n added to its diagonal */
function diffops_diag_up($a): Skein\Expression
{
    $n = $a->shape[$a->ndim - 1];
    return $a + new Eye($n, $a->dtype) * $n;
}

function diffops_cases(): array
{
    $c = [];
    $add = function (string $op, array $inputs, array $attrs = [], ?string $label = null, bool $grad = true) use (&$c) {
        $c[] = ['op' => $op, 'inputs' => $inputs, 'attrs' => $attrs, 'grad' => $grad,
            'label' => $label ?? $op . ' ' . implode(' ', array_map(fn($k, $s) => "$k:" . $s['dtype'] . '[' . implode(',', $s['shape']) . ']' . (($s['layout'] ?? 'c') !== 'c' ? '/' . $s['layout'] : ''), array_keys($inputs), $inputs))
                . ($attrs ? ' ' . json_encode($attrs) : '')];
    };
    $in = fn(string $dt, array $shape, string $kind = 'n', string $layout = 'c') => ['dtype' => $dt, 'shape' => $shape, 'kind' => $kind, 'layout' => $layout];
    $shapes = [[], [1], [7], [0, 3], [3, 1, 5], [2, 3, 1, 2, 3, 2]];
    $kinds = ['log' => 'pos', 'sqrt' => 'pos', 'reciprocal' => 'nz', 'rsqrt' => 'pos', 'log1p' => 'pos'];

    /* elementwise unary */
    foreach ([...DIFFOPS_UNARY, 'abs', 'rsqrt', 'log1p', 'silu', 'softplus', 'relu', 'elu', 'leaky_relu', 'gelu', 'gelu_tanh'] as $op) {
        $k = $kinds[$op] ?? 'n';
        $o = $op === 'gelu_tanh' ? 'gelu' : $op;
        $at = $o === 'gelu' ? ['approximate' => $op === 'gelu_tanh'] : [];
        foreach ($shapes as $s) $add($o, ['x' => $in('Float32', $s, $k)], $at);
        $add($o, ['x' => $in('Float32', [4, 6], $k, 't')], $at);
        $add($o, ['x' => $in('Float32', [3, 5], $k, 's')], $at);
        foreach (['Float16', 'BFloat16'] as $dt) $add($o, ['x' => $in($dt, [5, 7], $k)], $at);
    }
    foreach (['neg', 'abs'] as $op) foreach (['Int32', 'Int64', 'Int8'] as $dt) $add($op, ['x' => $in($dt, [3, 4], 'int')]);

    /* elementwise binary, broadcasting */
    $pairs = [[[3, 4], [3, 4]], [[3, 1], [1, 4]], [[2, 1, 3], [3]], [[], [2, 3]], [[0, 3], [1, 3]], [[2, 3, 1, 4, 1, 2], [1, 3, 5, 1, 2, 1]]];
    foreach ([...DIFFOPS_BINARY, 'minimum'] as $op) {
        $ka = $op === 'pow' ? 'pos' : ($op === 'equal' ? 'small' : 'n');
        $kb = in_array($op, ['div', 'floor_divide', 'remainder', 'fmod'], true) ? 'nz' : ($op === 'equal' ? 'small' : 'n');
        foreach ($pairs as [$sa, $sb]) $add($op, ['a' => $in('Float32', $sa, $ka), 'b' => $in('Float32', $sb, $kb)]);
        $add($op, ['a' => $in('Float32', [4, 5], $ka, 't'), 'b' => $in('Float32', [4, 5], $kb, 's')]);
        foreach (['Float16', 'BFloat16'] as $dt) $add($op, ['a' => $in($dt, [3, 5], $ka), 'b' => $in($dt, [1, 5], $kb)]);
        $add($op, ['a' => $in('Float32', [2, 3], $ka), 'b' => $in('Float16', [3], $kb)], [], null);   /* (promotion) */
        if ($op !== 'pow' && $op !== 'div') foreach (['Int32', 'Int64'] as $dt) $add($op, ['a' => $in($dt, [3, 4], 'int'), 'b' => $in($dt, [1, 4], in_array($op, ['floor_divide', 'remainder', 'fmod'], true) ? 'nzint' : 'int')]);
    }
    $add('div', ['a' => $in('Int32', [3, 4], 'int'), 'b' => $in('Int32', [3, 4], 'nzint')], [], null);
    /* integers next to ggml's bounds (round 73: it computes integers in Float32, exact within 2^24, and takes an integer input within the largest bound that proves it, 2^22 for a sum):
     * a sum at the bound runs there; an input past 2^22 is an error when uploaded; a product with it needs both within 2^12, an error; exact elsewhere */
    $add('add', ['a' => $in('Int32', [3, 4], 'b22'), 'b' => $in('Int32', [1, 4], 'int')], [], 'add a:Int32[3,4] b:Int32[1,4] (a at 2^22)');
    $add('add', ['a' => $in('Int64', [3, 4], 'b24'), 'b' => $in('Int64', [1, 4], 'int')], [], 'add a:Int64[3,4] b:Int64[1,4] (a next to 2^24)');
    $add('mul', ['a' => $in('Int32', [3, 4], 'b22'), 'b' => $in('Int32', [1, 4], 'nzint')], [], 'mul a:Int32[3,4] b:Int32[1,4] (a at 2^22)');
    foreach (DIFFOPS_BITWISE as $op) foreach (['Int32', 'Int64', 'UInt8'] as $dt)
        $add($op, ['a' => $in($dt, [3, 4], $dt === 'UInt8' ? 'uint' : 'int'), 'b' => $in($dt, [1, 4], str_contains($op, 'shift') ? 'shift' : ($dt === 'UInt8' ? 'uint' : 'int'))]);
    foreach (['bitwise_and', 'bitwise_or', 'bitwise_xor'] as $op) $add($op, ['a' => $in('Bool', [3, 4], 'bool'), 'b' => $in('Bool', [3, 4], 'bool')]);
    foreach ([[[3, 4], [3, 4], [3, 4]], [[3, 1], [1, 4], [3, 4]], [[], [2, 3], [1]], [[0, 2], [0, 2], [1, 2]]] as [$sc, $sa, $sb])
        $add('where', ['c' => $in('Bool', $sc, 'bool'), 'a' => $in('Float32', $sa), 'b' => $in('Float32', $sb)]);
    $add('where', ['c' => $in('Bool', [3, 4], 'bool'), 'a' => $in('Int32', [3, 4], 'int'), 'b' => $in('Int32', [3, 4], 'int')]);

    /* casts */
    foreach ([['Float32', 'Float16'], ['Float32', 'BFloat16'], ['Float16', 'Float32'], ['BFloat16', 'Float32'], ['Float32', 'Int32'], ['Float32', 'Int64'],
        ['Int64', 'Float32'], ['Int32', 'Float16'], ['Bool', 'Float32'], ['Float32', 'Bool'], ['Int64', 'Int32'], ['Int32', 'Int8'], ['Int32', 'UInt8'], ['Float32', 'Float64']] as [$f, $t]) {
        $k = $f === 'Bool' ? 'bool' : (str_starts_with($f, 'Int') ? 'int' : 'n');
        $add('cast', ['x' => $in($f, [3, 5], $k === 'n' && $t === 'Bool' ? 'small' : $k)], ['to' => $t]);
    }
    $add('cast', ['x' => $in('Float32', [4, 3], 'n', 't')], ['to' => 'Float16']);

    /* reductions */
    foreach (['sum', 'max', 'prod', 'min', 'mean'] as $op) {
        $k = $op === 'max' || $op === 'min' ? 'distinct' : 'n';
        foreach ([[[3, 4, 5], null, false], [[3, 4, 5], 1, false], [[3, 4, 5], -1, true], [[3, 4, 5], [0, 2], false], [[2, 1, 3, 1, 2, 2], [1, 3, 5], true], [[7], 0, false], [[], null, false]] as [$s, $ax, $kd])
            $add($op, ['x' => $in('Float32', $s, $k)], ['axis' => $ax, 'keepdims' => $kd]);
        $add($op, ['x' => $in('Float32', [5, 6], $k, 't')], ['axis' => 0, 'keepdims' => false]);
        $add($op, ['x' => $in('Float16', [4, 9], $k)], ['axis' => 1, 'keepdims' => false]);
        if ($op !== 'max' && $op !== 'min') $add($op, ['x' => $in('Float32', [0, 3])], ['axis' => 0, 'keepdims' => false]);
        if ($op === 'sum' || $op === 'max' || $op === 'prod') $add($op, ['x' => $in('Int32', [3, 4], 'int')], ['axis' => 1, 'keepdims' => false]);
    }
    foreach ([[[4, 7], -1], [[3, 4, 5], 1], [[6], 0]] as [$s, $ax]) $add('argmax', ['x' => $in('Float32', $s, 'distinct')], ['axis' => $ax]);

    /* products */
    foreach ([[[3, 4], [4, 5]], [[2, 3, 4], [4, 5]], [[2, 1, 3, 4], [3, 4, 2]], [[4], [4, 5]], [[3, 4], [4]], [[1, 1], [1, 1]], [[3, 0], [0, 2]], [[17, 33], [33, 9]]] as [$sa, $sb])
        $add('matmul', ['a' => $in('Float32', $sa), 'b' => $in('Float32', $sb)]);
    $add('matmul', ['a' => $in('Float32', [5, 4], 'n', 't'), 'b' => $in('Float32', [4, 3], 'n', 's')]);
    foreach (['Float16', 'BFloat16'] as $dt) $add('matmul', ['a' => $in($dt, [3, 16]), 'b' => $in($dt, [16, 5])]);
    $add('matmul', ['a' => $in('Int32', [3, 4], 'int'), 'b' => $in('Int32', [4, 2], 'int')]);

    /* movement */
    foreach ([[[2, 3, 4], [6, 4]], [[2, 3, 4], [4, -1]], [[], [1, 1]], [[6], [1, 2, 1, 3, 1, 1]], [[0, 4], [2, 0]]] as [$s, $to]) $add('reshape', ['x' => $in('Float32', $s)], ['shape' => $to]);
    $add('reshape', ['x' => $in('Float32', [3, 4], 'n', 't')], ['shape' => [12]]);
    foreach ([[[2, 3, 4], [2, 0, 1]], [[2, 3, 4, 5, 1, 2], [5, 3, 1, 0, 4, 2]], [[3], [0]], [[0, 2], [1, 0]]] as [$s, $ax]) $add('permute', ['x' => $in('Float32', $s)], ['axes' => $ax]);
    foreach ([[[3, 1], [3, 4]], [[], [2, 3]], [[1, 4], [2, 3, 4]], [[2, 1, 3], [2, 0, 3]]] as [$s, $to]) $add('broadcast_to', ['x' => $in('Float32', $s)], ['shape' => $to]);
    foreach ([[[5, 6], [[1, 4], [0, 6, 2]]], [[5, 6], [[4, 0, -1], [-2, null]]], [[7], [[null, null, -3]]], [[3, 4], [[2, 2], [0, 4]]], [[2, 3, 4, 5], [[1, 2], [0, 3, 2], [3, 0, -2], [null, null]]]] as [$s, $r])
        $add('slice', ['x' => $in('Float32', $s)], ['ranges' => $r]);
    foreach ([[[3, 4], [[1, 2], [0, 3]], 0.5], [[2, 3, 4], [[0, 0], [2, 1], [1, 1]], 0], [[5], [[-1, 2]], 0], [[0, 2], [[1, 1], [0, 0]], 2]] as [$s, $w, $v]) $add('pad', ['x' => $in('Float32', $s)], ['widths' => $w, 'value' => $v]);
    $add('pad', ['x' => $in('Int32', [2, 3], 'int')], ['widths' => [[1, 0], [0, 2]], 'value' => 7]);
    foreach ([[[3, 4], null], [[3, 4, 5], [0, 2]], [[6], 0], [[2, 3, 2, 3, 2, 3], [1, 5]]] as [$s, $ax]) $add('flip', ['x' => $in('Float32', $s)], ['axes' => $ax]);
    foreach ([[[5, 6], [2, 3], [1, 2]], [[4], [0], [0]], [[3, 4, 5], [1, 4, 2], [2, 0, 3]], [[3, 4], [0, 4], [1, 0]]] as [$s, $us, $st]) $add('update_slice', ['x' => $in('Float32', $s), 'u' => $in('Float32', $us)], ['start' => $st]);
    foreach ([[[[2, 3], [4, 3]], 0], [[[2, 3], [2, 1], [2, 4]], 1], [[[2, 0], [2, 3]], -1], [[[3]], 0], [[[1, 2, 1, 2, 1, 2], [1, 2, 1, 2, 1, 1]], 5]] as [$ss, $ax]) {
        $ins = []; foreach ($ss as $j => $s) $ins["x$j"] = $in('Float32', $s);
        $add('concat', $ins, ['axis' => $ax]);
    }
    $add('concat', ['x0' => $in('Float32', [2, 3]), 'x1' => $in('Float16', [1, 3])], ['axis' => 0]);
    $add('contiguous', ['x' => $in('Float32', [4, 5], 'n', 't')]);
    $add('contiguous', ['x' => $in('Float32', [3, 5], 'n', 's')]);

    /* indexing */
    foreach ([[[6, 4], [5], 0, 'idx:6'], [[6, 4], [2, 3], 0, 'idx:6'], [[3, 7], [4], 1, 'idx:7'], [[3, 4, 5], [6], -1, 'idx:5'], [[5], [], 0, 'idx:5'], [[4, 3], [0], 0, 'idx:4']] as [$s, $is, $ax, $k])
        $add('take', ['x' => $in('Float32', $s), 'i' => $in('Int64', $is, $k)], ['axis' => $ax]);
    $add('take', ['x' => $in('Float32', [6, 4]), 'i' => $in('Int32', [5], 'idx:6')], ['axis' => 0]);
    $add('take', ['x' => $in('Float16', [6, 4]), 'i' => $in('Int64', [5], 'idx+:6')], ['axis' => 0]);
    $add('take', ['x' => $in('Int32', [6, 4], 'int'), 'i' => $in('Int64', [5], 'idx+:6')], ['axis' => 0]);
    foreach ([[[5, 3], [7], 0, 'idx:5'], [[4, 6], [3], 1, 'idx+:6'], [[3, 4, 2], [2, 2], 1, 'idx+:4']] as [$s, $is, $ax, $k]) {
        $us = $s; array_splice($us, $ax < 0 ? count($s) + $ax : $ax, 1, $is);
        $add('scatter_add', ['x' => $in('Float32', $s), 'i' => $in('Int64', $is, $k), 'u' => $in('Float32', $us)], ['axis' => $ax]);
    }
    /* scatter_max, scatter_min (torch's index_reduce amax/amin, include_self=False: the positions no index reaches keep x; distinct random values,
     * so that no update ties with x, where torch's gradient counts x among the maxima although it does not take part) */
    foreach (['scatter_max', 'scatter_min'] as $op) {
        foreach ([[[5, 3], [7], 0, 'idx:5'], [[4, 6], [3], 1, 'idx+:6'], [[3, 4, 2], [2, 2], 1, 'idx+:4']] as [$s, $is, $ax, $k]) {
            $us = $s; array_splice($us, $ax < 0 ? count($s) + $ax : $ax, 1, $is);
            $add($op, ['x' => $in('Float32', $s), 'i' => $in('Int64', $is, $k), 'u' => $in('Float32', $us)], ['axis' => $ax]);
        }
        $add($op, ['x' => $in('Float16', [6, 4]), 'i' => $in('Int64', [9], 'idx:6'), 'u' => $in('Float16', [9, 4])], ['axis' => 0]);
        $add($op, ['x' => $in('Int32', [6, 4], 'int'), 'i' => $in('Int64', [9], 'idx:6'), 'u' => $in('Int32', [9, 4], 'int')], ['axis' => 0]);
    }
    foreach ([[[4, 9], 3, -1, true], [[4, 9], 9, -1, false], [[6, 3], 2, 0, true], [[17], 5, 0, true], [[2, 3, 33], 4, -1, false]] as [$s, $k, $ax, $lg])
        $add('topk', ['x' => $in('Float32', $s, 'distinct')], ['k' => $k, 'axis' => $ax, 'largest' => $lg]);
    $add('topk', ['x' => $in('Int32', [3, 8], 'int')], ['k' => 3, 'axis' => -1, 'largest' => true]);
    $add('topk', ['x' => $in('Float32', [3, 8], 'small')], ['k' => 4, 'axis' => -1, 'largest' => true], 'topk ties', false);   /* (equal values: the gradient goes where the backend's indices say) */
    $add('set_rows', ['x' => $in('Float32', [6, 4]), 'i' => ['dtype' => 'Int64', 'shape' => [2], 'values' => [4, 1]], 'u' => $in('Float32', [2, 4])], [], null);
    $add('embedding', ['x' => $in('Float32', [10, 4]), 'i' => $in('Int64', [2, 3], 'idx+:10')]);

    /* creation */
    foreach ([[[2, 3], 1.5, 'Float32'], [[], 7, 'Int64'], [[0, 4], 1, 'Float32'], [[2, 2], true, 'Bool']] as [$s, $v, $dt]) $add('full', [], ['shape' => $s, 'value' => $v, 'dtype' => $dt]);
    foreach ([[0, 7, 1, 'Int64'], [2, 11, 3, 'Int32'], [0.5, 3.0, 0.25, 'Float32'], [5, 0, -2, 'Int64'], [3, 3, 1, 'Float32']] as [$a0, $a1, $st, $dt]) $add('arange', [], ['start' => $a0, 'stop' => $a1, 'step' => $st, 'dtype' => $dt]);

    /* named operations and nn */
    foreach ([[[4, 9], -1], [[3, 4, 5], 1], [[1], 0], [[2, 3, 1, 2, 3, 7], -1]] as [$s, $ax]) { $add('softmax', ['x' => $in('Float32', $s)], ['axis' => $ax]); $add('log_softmax', ['x' => $in('Float32', $s)], ['axis' => $ax]); }
    foreach (['Float16', 'BFloat16'] as $dt) $add('softmax', ['x' => $in($dt, [3, 17])], ['axis' => -1]);
    $add('l2_normalize', ['x' => $in('Float32', [3, 8])], ['axis' => -1]);
    foreach ([[[3, 16], true], [[2, 3, 7], true], [[4, 32], false]] as [$s, $w]) {
        $add('rms_norm', ['x' => $in('Float32', $s)] + ($w ? ['w' => $in('Float32', [end($s)])] : []));
        $add('layer_norm', ['x' => $in('Float32', $s)] + ($w ? ['w' => $in('Float32', [end($s)]), 'b' => $in('Float32', [end($s)])] : []));
    }
    $add('rms_norm', ['x' => $in('Float16', [3, 16]), 'w' => $in('Float32', [16])]);
    foreach ([['mean', null], ['sum', null], ['none', null], ['mean', 2]] as [$red, $ig])
        $add('cross_entropy', ['x' => $in('Float32', [5, 7]), 't' => $in('Int64', [5], 'idx+:7')], ['reduction' => $red, 'ignore' => $ig]);
    $add('cross_entropy', ['x' => $in('Float32', [2, 3, 11]), 't' => $in('Int64', [2, 3], 'idx+:11')], ['reduction' => 'mean', 'ignore' => null]);
    foreach ([[[1, 2, 4, 8], [1, 2, 6, 8], false], [[2, 4, 5, 16], [2, 2, 5, 16], true], [[1, 1, 1, 8], [1, 1, 3, 8], false]] as [$sq, $sk, $causal]) {
        $sv = $sk;
        $add('attention', ['q' => $in('Float32', $sq), 'k' => $in('Float32', $sk), 'v' => $in('Float32', $sv)], ['causal' => $causal]);
    }
    $add('attention', ['q' => $in('Float16', [1, 2, 4, 16]), 'k' => $in('Float16', [1, 2, 4, 16]), 'v' => $in('Float16', [1, 2, 4, 16])], ['causal' => true]);
    foreach ([[0, false], [0, true], [8, false]] as [$rd, $il])
        $add('rope', ['x' => $in('Float32', [1, 2, 5, 16]), 'p' => $in('Int64', [5], 'idx+:100')], ['theta' => 10000.0, 'rd' => $rd, 'il' => $il]);
    foreach ([[[2, 3, 10], [4, 3, 3], 1, 0, 1, true], [[1, 2, 9], [3, 2, 2], 2, 1, 1, false], [[1, 2, 9], [2, 2, 3], 1, 2, 2, true]] as [$sx, $sw, $st, $p, $d, $b])
        $add('conv1d', ['x' => $in('Float32', $sx), 'w' => $in('Float32', $sw)] + ($b ? ['b' => $in('Float32', [$sw[0]])] : []), ['stride' => $st, 'padding' => $p, 'dilation' => $d]);
    foreach ([[[1, 2, 6, 7], [3, 2, 3, 3], 1, 1, 1, true], [[2, 1, 5, 5], [2, 1, 2, 2], 2, 0, 1, false], [[1, 2, 7, 6], [2, 2, 3, 2], [1, 2], [1, 0], [2, 1], true]] as [$sx, $sw, $st, $p, $d, $b])
        $add('conv2d', ['x' => $in('Float32', $sx), 'w' => $in('Float32', $sw)] + ($b ? ['b' => $in('Float32', [$sw[0]])] : []), ['stride' => $st, 'padding' => $p, 'dilation' => $d]);
    foreach ([[[3, 4], 2, 0], [[2, 3, 2], 3, 1], [[5], 2, -1]] as [$s, $t, $ax]) $add('repeat_interleave', ['x' => $in('Float32', $s)], ['times' => $t, 'axis' => $ax]);

    /* compositions of skein-std (round 38: the gaps against torch and jax) */
    foreach (['greater', 'less_equal', 'greater_equal', 'not_equal'] as $op) {
        foreach ([[[3, 4], [3, 4]], [[3, 1], [1, 4]], [[0, 3], [1, 3]]] as [$sa, $sb]) $add($op, ['a' => $in('Float32', $sa, 'small'), 'b' => $in('Float32', $sb, 'small')]);
        $add($op, ['a' => $in('Int32', [3, 4], 'int'), 'b' => $in('Int32', [1, 4], 'int')]);
    }
    foreach (['logical_and', 'logical_or'] as $op) {
        $add($op, ['a' => $in('Bool', [3, 4], 'bool'), 'b' => $in('Bool', [3, 1], 'bool')]);
        $add($op, ['a' => $in('Float32', [3, 4], 'small'), 'b' => $in('Int32', [3, 4], 'int')]);
    }
    foreach ([['Bool', 'bool'], ['Float32', 'small'], ['Int32', 'int']] as [$dt, $k]) $add('logical_not', ['x' => $in($dt, [3, 4], $k)]);
    $nanin = ['a' => ['dtype' => 'Float32', 'shape' => [2, 4], 'values' => [0, 1, -1, 0, 2, 0, -3, 0.5]], 'b' => ['dtype' => 'Float32', 'shape' => [2, 4], 'values' => [0, 0, 0, 1, 0, 3, 2, 0]]];
    foreach (['isnan', 'isinf', 'isfinite'] as $op) $add($op, $nanin, [], null, false);
    $halves = ['dtype' => 'Float32', 'shape' => [2, 6], 'values' => [0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 0.49, -0.51, 3.7, -3.7, 0, 1e7 + 0.5]];
    foreach (['floor', 'ceil', 'trunc', 'round', 'sign'] as $op) {
        $add($op, ['x' => $halves]);
        $add($op, ['x' => $in('Float32', [3, 1, 5])]);
        $add($op, ['x' => $in('Float16', [4, 5], 'n', 't')]);
        $add($op, ['x' => $in('Int32', [3, 4], 'int')]);
    }
    foreach ([[-0.3137, 0.4519], [null, 0.2113], [-0.1171, null]] as [$lo, $hi]) $add('clamp', ['x' => $in('Float32', [3, 5])], ['min' => $lo, 'max' => $hi]);
    $add('clamp', ['x' => $in('Int32', [3, 4], 'int')], ['min' => -2, 'max' => 3]);
    foreach (['any', 'all'] as $op) {
        foreach ([[[3, 4], null, false], [[3, 4], 1, true], [[0, 3], 0, false], [[2, 3, 1, 2, 3, 2], [1, 4], false]] as [$s, $ax, $kd]) $add($op, ['x' => $in('Bool', $s, 'bool')], ['axis' => $ax, 'keepdims' => $kd]);
        $add($op, ['x' => $in('Float32', [3, 4], 'small')], ['axis' => 0, 'keepdims' => false]);
    }
    foreach ([[[4, 7], -1], [[3, 4, 5], 1], [[6], 0]] as [$s, $ax]) $add('argmin', ['x' => $in('Float32', $s, 'distinct')], ['axis' => $ax]);
    foreach (['variance', 'std'] as $op) {
        foreach ([[[3, 4, 5], null, false, 0], [[3, 4, 5], 1, true, 1], [[2, 1, 3, 1, 2, 2], [0, 5], false, 0], [[7], 0, false, 1]] as [$s, $ax, $kd, $cr])
            $add($op, ['x' => $in('Float32', $s)], ['axis' => $ax, 'keepdims' => $kd, 'correction' => $cr]);
        $add($op, ['x' => $in('Float16', [4, 9])], ['axis' => -1, 'keepdims' => false, 'correction' => 0]);
    }
    foreach ([[[3, 4, 5], null, false], [[3, 4, 5], 1, true], [[4, 7], -1, false], [[0, 3], 1, false]] as [$s, $ax, $kd]) $add('logsumexp', ['x' => $in('Float32', $s)], ['axis' => $ax, 'keepdims' => $kd]);
    $add('logsumexp', ['x' => $in('Float16', [3, 17])], ['axis' => -1, 'keepdims' => false]);
    foreach ([[2, null, false], [2, -1, true], [1, 0, false], ['inf', -1, false], ['-inf', 1, false], [3, -1, false]] as [$ord, $ax, $kd])
        $add('norm', ['x' => $in('Float32', [4, 6], 'nz')], ['ord' => $ord, 'axis' => $ax, 'keepdims' => $kd]);   /* (the infinite orders as strings: JSON has no infinity) */
    foreach (['cumsum', 'cumprod', 'cummax', 'cummin'] as $op) {
        foreach ([[[7], 0], [[3, 9], 1], [[3, 9], 0], [[2, 3, 1, 2, 3, 5], -1], [[1], 0], [[0, 4], 1], [[2, 17], -1]] as [$s, $ax])
            $add($op, ['x' => $in('Float32', $s, $op === 'cumprod' ? 'small' : ($op === 'cumsum' ? 'n' : 'distinct'))], ['axis' => $ax]);
        $add($op, ['x' => $in('Float32', [4, 5], $op === 'cumprod' ? 'small' : 'distinct', 't')], ['axis' => 0]);
        $add($op, ['x' => $in('Int32', [3, 6], 'int')], ['axis' => 1]);
    }
    foreach ([[[4, 9], -1, false], [[4, 9], 0, true], [[2, 3, 17], 1, false], [[1], 0, true]] as [$s, $ax, $de]) {
        $add('sort', ['x' => $in('Float32', $s, 'distinct')], ['axis' => $ax, 'descending' => $de]);
        $add('argsort', ['x' => $in('Float32', $s, 'distinct')], ['axis' => $ax, 'descending' => $de]);
    }
    foreach ([[[4, 6], [4, 3], 1, 'idx:6'], [[5, 3], [2, 3], 0, 'idx:5'], [[2, 3, 4], [2, 5, 4], 1, 'idx:3'], [[2, 3, 4], [2, 3, 1], -1, 'idx+:4'], [[3, 4], [1, 4], 0, 'idx+:3'], [[4], [6], 0, 'idx:4']] as [$s, $is, $ax, $k])
        $add('take_along_axis', ['x' => $in('Float32', $s), 'i' => $in('Int64', $is, $k)], ['axis' => $ax]);
    foreach (['triu', 'tril'] as $op) foreach ([[[4, 5], 0], [[2, 3, 4], 1], [[5, 3], -2], [[2, 4, 4], 0]] as [$s, $d]) $add($op, ['x' => $in('Float32', $s)], ['diagonal' => $d]);
    foreach ([[[5], 4, 'Int64'], [[2, 3], 7, 'Float32'], [[], 3, 'Int32']] as [$s, $n, $dt]) $add('one_hot', ['i' => $in('Int64', $s, "idx+:$n")], ['n' => $n, 'dtype' => $dt]);
    foreach ([['ij,jk->ik', [[3, 4], [4, 5]]], ['bij,bjk->bik', [[2, 3, 4], [2, 4, 5]]], ['bhqd,bhkd->bhqk', [[1, 2, 3, 4], [1, 2, 5, 4]]], ['ij->ji', [[3, 4]]], ['ij->', [[3, 4]]],
        ['i,i->', [[5], [5]]], ['i,j->ij', [[3], [4]]], ['ijk,ikl,lm->jm', [[2, 3, 4], [2, 4, 5], [5, 3]]], ['abc,cd', [[2, 3, 4], [4, 2]]], ['ij,kj->ik', [[3, 4], [2, 4]]]] as [$spec, $ss]) {
        $ins = []; foreach ($ss as $j => $s) $ins["x$j"] = $in('Float32', $s);
        $add('einsum', $ins, ['spec' => $spec]);
    }
    foreach (['max_pool2d', 'avg_pool2d'] as $op) foreach ([[[1, 2, 6, 6], 2, null, 0], [[2, 1, 7, 5], 3, 2, 1], [[1, 2, 5, 7], [2, 3], [1, 2], [1, 0]]] as [$s, $k, $st, $p])
        $add($op, ['x' => $in('Float32', $s, 'distinct')], ['kernel' => $k, 'stride' => $st, 'padding' => $p]);
    /* round 40: the losses of torch.nn.functional */
    foreach (['mean', 'sum', 'none'] as $r) {
        foreach (['mse_loss', 'l1_loss'] as $op) $add($op, ['x' => $in('Float32', [4, 5]), 'y' => $in('Float32', [4, 5])], ['reduction' => $r]);
        $add('huber_loss', ['x' => $in('Float32', [4, 5]), 'y' => $in('Float32', [4, 5])], ['reduction' => $r, 'delta' => 0.5]);
        $add('binary_cross_entropy_with_logits', ['x' => ['dtype' => 'Float32', 'shape' => [2, 5], 'values' => [-30, -2, -0.5, 0, 0.75, 1.5, 3, 30, -1, 2]], 'y' => $in('Float32', [2, 5], 'bool')], ['reduction' => $r]);
        $add('nll_loss', ['x' => $in('Float32', [6, 5]), 'i' => $in('Int64', [6], 'idx+:5')], ['reduction' => $r]);
    }
    foreach (['batchmean', 'sum', 'none'] as $r) $add('kl_div', ['x' => $in('Float32', [3, 6]), 'y' => $in('Float32', [3, 6], 'pos')], ['reduction' => $r]);
    /* round 66: the elementwise functions, activations, shape functions, a layer and losses torch has and Skein lacked */
    foreach (['tan' => 'unit', 'atan' => 'n', 'asin' => 'unit', 'acos' => 'unit', 'sinh' => 'n', 'cosh' => 'n', 'expm1' => 'n', 'log2' => 'pos', 'log10' => 'pos',
        'hardsigmoid' => 'n', 'hardswish' => 'n', 'mish' => 'n', 'selu' => 'n', 'logsigmoid' => 'n', 'softsign' => 'n'] as $op => $k) {
        foreach ([[3, 5], [], [0, 2]] as $s) $add($op, ['x' => $in('Float32', $s, $k)]);
        $add($op, ['x' => $in('Float32', [4, 6], $k, 't')]);
        foreach (['Float16', 'BFloat16'] as $dt) $add($op, ['x' => $in($dt, [5, 7], $k)]);
    }
    foreach (['atan' => [-1e30, -40, -2.5, -1, -0.3, -1e-6, 0, 1e-6, 0.3, 1, 2.5, 40, 1e30], 'expm1' => [-80, -1, -0.5, -0.49, -1e-3, -1e-7, 0, 1e-7, 1e-3, 0.49, 0.5, 1, 20],
        'sinh' => [-80, -1, -0.5, -0.49, -1e-3, -1e-7, 0, 1e-7, 1e-3, 0.49, 0.5, 1, 20]] as $op => $v)
        $add($op, ['x' => ['dtype' => 'Float32', 'shape' => [count($v)], 'values' => $v]], [], "$op at the edges of its ranges");
    foreach ([[[3, 4], [3, 4]], [[3, 1], [1, 4]], [[2, 3], []]] as [$sa, $sb]) $add('atan2', ['a' => $in('Float32', $sa), 'b' => $in('Float32', $sb, 'nz')]);
    $add('atan2', ['a' => ['dtype' => 'Float32', 'shape' => [8], 'values' => [1, 1, -1, -1, 0, 2, -2, 0]], 'b' => ['dtype' => 'Float32', 'shape' => [8], 'values' => [1, -1, 1, -1, -1, 0, 0, 1]]], [], 'atan2 in every quadrant and on the axes', false);   /* (on an axis the angle's gradient is a limit) */
    foreach ([[-1.0, 1.0], [-0.5, 2.0]] as [$lo, $hi]) $add('hardtanh', ['x' => $in('Float32', [4, 5])], ['min' => $lo, 'max' => $hi]);
    foreach ([[[4, 6], -1], [[6, 3], 0], [[2, 4, 3], 1]] as [$s, $ax]) $add('glu', ['x' => $in('Float32', $s)], ['axis' => $ax]);
    foreach ([[[[2, 3], [2, 3]], 0], [[[2, 3], [2, 3], [2, 3]], -1], [[[4], [4]], 1], [[[]], 0]] as [$ss, $ax]) {
        $ins = []; foreach ($ss as $j => $sh) $ins["x$j"] = $in('Float32', $sh);
        $add('stack', $ins, ['axis' => $ax]);
    }
    foreach ([[[5], 2, 0], [[3, 4], [1, -1], [0, 1]], [[2, 3, 4], 7, null], [[3, 4], -2, 1], [[4, 3], 0, 0]] as [$s, $sh, $ax]) $add('roll', ['x' => $in('Float32', $s)], ['shifts' => $sh, 'axis' => $ax]);
    foreach ([[[2, 3], [2, 1]], [[3], [2, 2]], [[2, 1, 3], [3]], [[2, 3], [1, 1]]] as [$s, $r]) $add('tile', ['x' => $in('Float32', $s)], ['reps' => $r]);
    foreach ([[[1, 2, 4, 5], [2, 3, 3, 3], 1, 0, 0, 1, true], [[2, 3, 3, 4], [3, 2, 3, 2], 2, 1, 1, 1, false], [[1, 2, 5, 4], [2, 2, 2, 3], [2, 1], [0, 1], [1, 0], [1, 2], true],
        [[1, 1, 3, 3], [1, 2, 3, 3], 3, 2, 2, 1, true]] as [$sx, $sw, $st, $p, $op_, $d, $b])
        $add('conv_transpose2d', ['x' => $in('Float32', $sx), 'w' => $in('Float32', $sw)] + ($b ? ['b' => $in('Float32', [$sw[1]])] : []), ['stride' => $st, 'padding' => $p, 'output_padding' => $op_, 'dilation' => $d]);
    foreach (['mean', 'sum', 'none'] as $r) {
        $add('binary_cross_entropy', ['x' => $in('Float32', [3, 5], 'prob'), 'y' => $in('Float32', [3, 5], 'prob')], ['reduction' => $r]);
        $add('smooth_l1_loss', ['x' => $in('Float32', [4, 5]), 'y' => $in('Float32', [4, 5])], ['reduction' => $r, 'beta' => 0.5]);
    }
    $add('binary_cross_entropy', ['x' => ['dtype' => 'Float32', 'shape' => [4], 'values' => [0, 1, 0, 1]], 'y' => ['dtype' => 'Float32', 'shape' => [4], 'values' => [0, 1, 1, 0]]], ['reduction' => 'none'], 'binary_cross_entropy at 0 and 1: its logs at least -100', false);   /* (the gradient there: PyTorch's own formula, not the clamped logs') */
    $add('smooth_l1_loss', ['x' => $in('Float32', [4, 5]), 'y' => $in('Float32', [4, 5])], ['reduction' => 'mean', 'beta' => 0.0]);
    foreach ([[[3, 4], [3, 4], 1], [[2, 3, 4], [1, 3, 4], 1], [[4, 5], [4, 5], 0]] as [$sa, $sb, $ax]) $add('cosine_similarity', ['a' => $in('Float32', $sa), 'b' => $in('Float32', $sb)], ['axis' => $ax]);

    /* round 39: prod with zeros (its gradient), einsum's diagonals and "..." */
    $add('prod', ['x' => ['dtype' => 'Float32', 'shape' => [4, 3], 'values' => [1.5, 0, 2, -1, 0.5, 3, 0, 0, 2, 1.25, -2, 0.5]]], ['axis' => 1, 'keepdims' => false], 'prod with zeros (none, one, two in a row)');
    $add('prod', ['x' => ['dtype' => 'Float32', 'shape' => [2, 3], 'values' => [0, 2, 3, 1, 0, 0]]], ['axis' => null, 'keepdims' => false], 'prod with zeros, all axes');
    foreach ([['ii->i', [[4, 4]]], ['ii', [[3, 3]]], ['bii,bi->b', [[2, 3, 3], [2, 3]]], ['iij->j', [[3, 3, 2]]], ['...ij,...jk->...ik', [[2, 3, 4], [4, 5]]],
        ['...i,...i', [[2, 1, 3], [4, 3]]], ['ij...->...', [[2, 3, 4]]], ['b...,b...->...', [[2, 3, 1], [2, 1, 4]]]] as [$spec, $ss]) {
        $ins = []; foreach ($ss as $j => $sh) $ins["x$j"] = $in('Float32', $sh);
        $add('einsum', $ins, ['spec' => $spec]);
    }

    /* linear algebra: random matrices (well conditioned for these sizes), batches (of 0 included), 1 x 1, singular and ill-conditioned ones;
     * 'tol' scales the tolerance by the condition (an error bound of these algorithms is about eps * cond) */
    $hilbert = fn(int $n) => ['dtype' => 'Float32', 'shape' => [$n, $n], 'values' => array_merge(...array_map(fn($i) => array_map(fn($j) => 1 / ($i + $j + 1), range(0, $n - 1)), range(0, $n - 1)))];
    $singular = ['dtype' => 'Float32', 'shape' => [3, 3], 'values' => [1, 2, 3, 2, 4, 6, 1, 0, 1]];
    foreach ([[[3, 3], false], [[2, 4, 4], true], [[1, 1], false], [[0, 3, 3], false], [[5, 5], false]] as [$sh, $up]) $add('cholesky', ['x' => $in('Float32', $sh)], ['upper' => $up, 'tol' => 16]);
    foreach ([[true, true, false, false], [false, true, false, false], [true, false, false, false], [true, true, true, false], [false, true, false, true]] as [$lo, $le, $tr, $un])
        $add('triangular_solve', ['a' => $in('Float32', [2, 4, 4]), 'b' => $in('Float32', $le ? [2, 4, 3] : [2, 3, 4])], ['lower' => $lo, 'left' => $le, 'transpose' => $tr, 'unit' => $un, 'tol' => 16]);
    foreach ([[3, 3], [2, 4, 4], [1, 1], [0, 2, 2]] as $sh) {
        $add('lu', ['a' => $in('Float32', $sh, 'distinct')], ['tol' => 64]);
        $add('det', ['a' => $in('Float32', $sh)], ['tol' => 64]);
        $add('slogdet', ['a' => $in('Float32', $sh)], ['tol' => 64]);
        $add('inv', ['a' => $in('Float32', $sh)], ['tol' => 256]);
        $add('solve', ['a' => $in('Float32', $sh), 'b' => $in('Float32', [...array_slice($sh, 0, -1), 2])], ['tol' => 256]);
    }
    $add('solve', ['a' => $in('Float32', [2, 3, 3]), 'b' => $in('Float32', [2, 3])], ['tol' => 256], 'solve a:Float32[2,3,3] b:Float32[2,3] (vectors)');
    $zerocol = ['dtype' => 'Float32', 'shape' => [3, 3], 'values' => [1, 0, 2, 3, 0, 1, 2, 0, 5]];   /* (singular in any arithmetic: a zero column) */
    $add('det', ['a' => $zerocol], ['tol' => 64], 'det of a singular matrix (a zero column)');
    $add('slogdet', ['a' => $zerocol], ['tol' => 64], 'slogdet of a singular matrix (a zero column)', false);
    $add('det', ['a' => $hilbert(4)], ['tol' => 3e4], 'det of the 4 x 4 Hilbert matrix (condition 1.6e4)');
    $add('solve', ['a' => $hilbert(4), 'b' => $in('Float32', [4, 2])], ['tol' => 3e4], 'solve with the 4 x 4 Hilbert matrix (condition 1.6e4)');
    foreach ([[[4, 3], 'reduced'], [[3, 5], 'reduced'], [[2, 4, 4], 'complete'], [[5, 2], 'r'], [[1, 1], 'reduced'], [[0, 3, 2], 'reduced']] as [$sh, $mode])
        $add('qr', ['a' => $in('Float32', $sh)], ['mode' => $mode, 'tol' => 64]);
    foreach ([[4, 4], [2, 5, 5], [1, 1], [3, 3]] as $sh) { $add('eigh', ['a' => $in('Float32', $sh, 'distinct')], ['tol' => 256]); $add('eigvalsh', ['a' => $in('Float32', $sh)], ['tol' => 64]); }
    $add('eigvalsh', ['a' => ['dtype' => 'Float32', 'shape' => [3, 3], 'values' => [2, 0, 0, 0, 2, 0, 0, 0, 5]]], ['tol' => 64], 'eigvalsh of a matrix with a double eigenvalue', false);
    foreach ([[4, 3], [3, 5], [2, 4, 4], [1, 1], [6, 2]] as $sh) {
        $add('svd', ['a' => $in('Float32', $sh, 'distinct')], ['tol' => 256]);
        $add('svdvals', ['a' => $in('Float32', $sh)], ['tol' => 64]);
        $add('pinv', ['a' => $in('Float32', $sh)], ['tol' => 256]);
    }
    $add('svdvals', ['a' => $singular], ['tol' => 64], 'svdvals of a singular matrix', false);   /* (a zero singular value has no derivative) */
    $add('pinv', ['a' => $singular], ['tol' => 256], 'pinv of a singular matrix (rank 2)');
    $add('lstsq', ['a' => $in('Float32', [5, 3]), 'b' => $in('Float32', [5, 2])], ['tol' => 256]);
    $add('lstsq', ['a' => $in('Float32', [2, 4, 3]), 'b' => $in('Float32', [2, 4])], ['tol' => 256]);
    $add('lstsq', ['a' => $singular, 'b' => $in('Float32', [3, 2])], ['tol' => 256], 'lstsq with a singular matrix (the minimum-norm solution)');

    /* Fourier transforms: prime, composite and power-of-two lengths, padding and cutting, every norm, axes */
    foreach ([[[16], -1, null, 'backward'], [[7], -1, null, 'ortho'], [[3, 12], -1, null, 'forward'], [[30, 2], 0, null, 'backward'], [[2, 9], -1, 12, 'backward'], [[2, 9], -1, 5, 'ortho'], [[1], -1, null, 'backward']] as [$sh, $ax, $n, $norm]) {
        $add('fft', ['x' => $in('Float32', $sh), 'y' => $in('Float32', $sh)], ['n' => $n, 'axis' => $ax, 'norm' => $norm, 'tol' => 4]);
        $add('ifft', ['x' => $in('Float32', $sh), 'y' => $in('Float32', $sh)], ['n' => $n, 'axis' => $ax, 'norm' => $norm, 'tol' => 4]);
        $add('rfft', ['x' => $in('Float32', $sh)], ['n' => $n, 'axis' => $ax, 'norm' => $norm, 'tol' => 4]);
    }
    $add('fft', ['x' => $in('Float32', [4, 10])], ['n' => null, 'axis' => -1, 'norm' => 'backward', 'tol' => 4], 'fft of a real input');
    foreach ([[[9], null], [[9], 16], [[9], 15], [[3, 5], null], [[2, 1], 1]] as [$sh, $n])
        $add('irfft', ['x' => $in('Float32', $sh), 'y' => $in('Float32', $sh)], ['n' => $n, 'axis' => -1, 'norm' => 'backward', 'tol' => 4]);
    foreach ([[[4, 6], null, null], [[2, 3, 8], null, [1, 2]], [[5, 4], [6, 3], [0, 1]]] as [$sh, $sz, $axes]) {
        $add('fftn', ['x' => $in('Float32', $sh), 'y' => $in('Float32', $sh)], ['s' => $sz, 'axes' => $axes, 'norm' => 'backward', 'tol' => 4]);
        $add('ifftn', ['x' => $in('Float32', $sh), 'y' => $in('Float32', $sh)], ['s' => $sz, 'axes' => $axes, 'norm' => 'ortho', 'tol' => 4]);
        $add('rfftn', ['x' => $in('Float32', $sh)], ['s' => $sz, 'axes' => $axes, 'norm' => 'backward', 'tol' => 4]);
    }
    foreach ([[[4, 5], [4, 8], null], [[3, 2, 4], null, [1, 2]]] as [$sh, $sz, $axes])
        $add('irfftn', ['x' => $in('Float32', $sh), 'y' => $in('Float32', $sh)], ['s' => $sz, 'axes' => $axes, 'norm' => 'backward', 'tol' => 4]);

    /* bitcast (round 78): the bytes read as a dtype of the same size (torch's Tensor.view(dtype)); integers read as floating point are small,
     * subnormal, so that every target keeps them (no flush to zero in a bitcast). Last, so that the cases before keep their inputs */
    foreach ([['Float32', 'Int32', 'n'], ['Int32', 'Float32', 'int'], ['Float16', 'BFloat16', 'n'], ['BFloat16', 'Float16', 'n'], ['Float16', 'Int16', 'n'],
        ['Float64', 'Int64', 'n'], ['Int64', 'Float64', 'int'], ['UInt8', 'Int8', 'int']] as [$f, $t, $k])
        $add('bitcast', ['x' => $in($f, [3, 5], $k)], ['to' => $t]);
    foreach ([[0, 3], [1, 1], []] as $sh) $add('bitcast', ['x' => $in('Float32', $sh)], ['to' => 'Int32']);   /* (round 79: empty, size-1, 0-d) */

    /* conv2d as the named operation (groups, a depthwise convolution, 1x1, a stride that leaves a remainder) and group_norm. After the cases
     * before, which keep their numbers and so their inputs (the inputs are seeded by the case's number: placed among them, these moved lu's
     * [2,4,4] onto a matrix with two pivot candidates of the same magnitude, where the devices that emulate Float32 products chose the other) */
    foreach ([[[2, 4, 6, 5], [6, 2, 3, 3], 1, 1, 1, 2, true], [[1, 6, 7, 7], [6, 1, 3, 3], 2, 1, 1, 6, false], [[2, 8, 4, 4], [5, 8, 1, 1], 1, 0, 1, 1, true], [[1, 3, 8, 9], [4, 3, 3, 3], 3, 0, 1, 1, true]] as [$sx, $sw, $st, $p, $d, $gr, $b])
        $add('conv2d', ['x' => $in('Float32', $sx), 'w' => $in('Float32', $sw)] + ($b ? ['b' => $in('Float32', [$sw[0]])] : []), ['stride' => $st, 'padding' => $p, 'dilation' => $d, 'groups' => $gr]);
    foreach ([[[2, 6, 4, 5], 3, true, 1e-5], [[1, 8, 3, 3], 8, true, 1e-6], [[3, 4, 7], 1, false, 1e-5], [[2, 6], 2, true, 1e-5]] as [$s, $gr, $w, $eps])
        $add('group_norm', ['x' => $in('Float32', $s)] + ($w ? ['w' => $in('Float32', [$s[1]]), 'b' => $in('Float32', [$s[1]])] : []), ['groups' => $gr, 'eps' => $eps]);
    /* widen round 15: nonzero, masked_select, masked_scatter, unique in their bounded form: a size that holds every result, and one that cuts them */
    foreach ([[], [7], [3, 1, 5], [0, 3], [2, 3, 1, 2]] as $s) $add('nonzero', ['x' => $in('Float32', $s, 'sparse')], ['size' => (int)array_product($s), 'fill' => 0], null, false);
    $add('nonzero', ['x' => $in('Float32', [4, 5], 'sparse')], ['size' => 3, 'fill' => -1], null, false);
    $add('nonzero', ['x' => $in('Bool', [3, 4], 'bool')], ['size' => 12, 'fill' => 0], null, false);
    $add('nonzero', ['x' => $in('Int32', [3, 4], 'sparse')], ['size' => 12, 'fill' => 0], null, false);
    foreach ([[[3, 4], [3, 4], 12, 0], [[3, 1], [3, 4], 12, 0], [[3, 4], [4], 12, -1], [[3, 4], [3, 4], 2, 0], [[0, 4], [0, 4], 3, 5]] as [$sx, $sm, $n, $f])
        $add('masked_select', ['x' => $in('Float32', $sx), 'm' => $in('Bool', $sm, 'bool')], ['size' => $n, 'fill' => $f]);
    $add('masked_select', ['x' => $in('Int32', [3, 4], 'int'), 'm' => $in('Bool', [3, 4], 'bool')], ['size' => 12, 'fill' => 0]);
    foreach ([[[3, 4], [3, 4], [12]], [[3, 4], [4], [3, 4]], [[2, 3, 2], [2, 3, 2], [20]]] as [$sx, $sm, $su])
        $add('masked_scatter', ['x' => $in('Float32', $sx), 'm' => $in('Bool', $sm, 'bool'), 'u' => $in('Float32', $su)]);
    foreach ([['Float32', [3, 4], 'small', 12], ['Float32', [3, 4], 'small', 2], ['Int32', [20], 'int', 20], ['Float32', [2, 3, 2], 'n', 12], ['Float32', [0], 'n', 3], ['Float32', [], 'n', 1]] as [$dt, $s, $k, $n])
        $add('unique', ['x' => $in($dt, $s, $k)], ['size' => $n, 'fill' => 0], null, false);   /* (torch has no gradient of unique) */

    /* widen round 15: complex dtypes (Complex64 and Complex128): the parts, arithmetic, the functions of complex values, products, sums and
     * transforms; the gradients torch's (conjugate Wirtinger) */
    foreach ([[[3, 4], [3, 4]], [[3, 1], [1, 4]], [[], [2, 3]]] as [$sa, $sb]) $add('complex', ['a' => $in('Float32', $sa), 'b' => $in('Float32', $sb)]);
    $add('complex', ['a' => $in('Float64', [5]), 'b' => $in('Float64', [5])]);
    foreach (['Complex64', 'Complex128'] as $dt) {
        foreach (['real', 'imag', 'conj', 'angle', 'abs', 'view_as_real', 'neg', 'exp', 'log', 'sqrt', 'sin', 'cos', 'reciprocal'] as $op) $add($op, ['x' => $in($dt, [3, 4], 'nz')]);
        foreach (['add', 'sub', 'mul', 'div'] as $op) {
            $add($op, ['a' => $in($dt, [3, 4]), 'b' => $in($dt, [3, 4], 'nz')]);
            $add($op, ['a' => $in($dt, [2, 1, 3]), 'b' => $in($dt, [3], 'nz')]);
        }
        $add('matmul', ['a' => $in($dt, [3, 5]), 'b' => $in($dt, [5, 4])]);
        $add('matmul', ['a' => $in($dt, [2, 3, 5]), 'b' => $in($dt, [5, 2])]);
        $add('sum', ['x' => $in($dt, [3, 4, 5])], ['axis' => 1, 'keepdims' => false]);
        $add('fft', ['x' => $in($dt, [3, 8])], ['n' => null, 'axis' => -1, 'norm' => 'backward']);
        $add('ifft', ['x' => $in($dt, [6, 2])], ['n' => null, 'axis' => 0, 'norm' => 'ortho']);
        $add('fftn', ['x' => $in($dt, [4, 6])], ['s' => null, 'axes' => null, 'norm' => 'backward']);
    }
    $add('add', ['a' => $in('Complex64', [3, 4]), 'b' => $in('Float32', [3, 4])], [], 'add of a complex and a real tensor');
    $add('mul', ['a' => $in('Float32', [3, 4]), 'b' => $in('Complex64', [4])], [], 'mul of a real and a complex tensor');
    $add('angle', ['x' => $in('Float32', [3, 4], 'n')], [], 'angle of a real tensor', false);
    $add('view_as_complex', ['x' => $in('Float32', [3, 4, 2])]);

    return $c;
}
