<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{DType, Tensor};
use Skein\{Graph, Greater, Input, MaskedScatter, MaskedSelect, Nonzero, Parameter, Sum, Unique};

/* (widen round 15) results whose size depends on the values: README-PHP.md, "Results whose size depends on the values". The expected values are
 * torch 2.x's (torch.nonzero, torch.unique(sorted=True, return_inverse=True, return_counts=True), torch.masked_select, Tensor.masked_scatter) */

/** the projects the cases run on: the reference backend, and each ggml device */
function dd_projects(): array
{
    $p = ['reference' => new Skein\Project(backend: 'reference')];
    foreach (Skein\backends()['ggml'] ?? [] as $d) if (!str_starts_with($d, 'ggml-rpc')) $p[$d] = new Skein\Project(backend: 'ggml', options: ['device' => $d], prefer: 'accuracy');
    return $p;
}

function dd_run(Skein\Project $p, array $outs, array $in = []): array
{
    return array_combine(array_keys($outs), array_map(fn($t) => $t->toArray(), $p->compute(new Graph($outs), $in)));   /* (compute() lists the results in the outputs' order) */
}

t('data-dependent sizes (widen round 15): Nonzero, MaskedSelect, Unique of values known when built have exactly torch\'s size and values on every backend', function () {
    $x = Tensor::fromArray([[0, 1.5, 0, -2], [3, 0, NAN, 0], [0, 0, 0, 4]], DType::Float32);
    $nz = new Nonzero($x);
    check($nz->shape->toArray() === [5, 2], 'nonzero shape ' . json_encode($nz->shape->toArray()));
    $ms = new MaskedSelect($x, new Greater($x, 0.0));
    check($ms->shape->toArray() === [3], 'masked_select shape ' . json_encode($ms->shape->toArray()));
    $u = new Unique(Tensor::fromArray([[3, 1, 2], [3, 1, 1], [7, -1, 2]], DType::Float32));
    check($u->shape->toArray() === [5], 'unique shape ' . json_encode($u->shape->toArray()));
    $ub = new Unique(Tensor::fromArray([true, false, true], DType::Bool));
    $n0 = new Nonzero(Tensor::fromArray([0, 0, 0], DType::Int32));
    check($n0->shape->toArray() === [0, 1], 'nonzero of zeros ' . json_encode($n0->shape->toArray()));
    foreach (dd_projects() as $where => $p) {
        $r = dd_run($p, ['nz' => $nz, 'c' => $nz->count, 'ms' => $ms, 'u' => $u, 'inv' => $u->inverse, 'cnt' => $u->counts, 'ub' => $ub, 'ubc' => $ub->counts]);
        check($r['nz'] === [[0, 1], [0, 3], [1, 0], [1, 2], [2, 3]] && $r['c'] === 5, "$where nonzero " . json_encode($r['nz']));
        check($r['ms'] == [1.5, 3, 4], "$where masked_select " . json_encode($r['ms']));
        check($r['u'] == [-1, 1, 2, 3, 7] && $r['inv'] === [[3, 1, 2], [3, 1, 1], [4, 0, 2]] && $r['cnt'] === [1, 3, 2, 2, 1], "$where unique " . json_encode([$r['u'], $r['inv'], $r['cnt']]));
        check($r['ub'] === [false, true] && $r['ubc'] === [1, 2], "$where unique of Bool " . json_encode([$r['ub'], $r['ubc']]));
    }
});

t('data-dependent sizes (widen round 15): a size that depends on an Input or a Parameter is never guessed: without size: a ValueError; with size: n rows, ->count the true count (also past n), the rows after it the fill', function () {
    $in = new Input('x', DType::Float32, [6]);
    foreach (['Nonzero' => fn() => new Nonzero($in), 'Unique' => fn() => new Unique($in), 'MaskedSelect' => fn() => new MaskedSelect($in, new Greater($in, 0.0)),
              'a Parameter' => fn() => new Nonzero(new Parameter(Tensor::fromArray([1, 0, 1], DType::Float32)))] as $what => $f) {
        try { $f(); check(false, "$what: no error"); } catch (ValueError $e) { check(str_contains($e->getMessage(), 'size:'), "$what: " . $e->getMessage()); }
    }
    $nz = new Nonzero($in, size: 4, fill: -1);
    $nzs = new Nonzero($in, size: 2);
    $u = new Unique($in, size: 3, fill: -9);
    $ms = new MaskedSelect($in, new Greater($in, 0.0), size: 4, fill: 99);
    $xs = [[0, 2, 0, 5, 1, 0], [3, 3, 3, 3, 3, 3]];
    foreach (dd_projects() as $where => $p) foreach ($xs as $k => $v) {
        $r = dd_run($p, ['nz' => $nz, 'c' => $nz->count, 'nzs' => $nzs, 'u' => $u, 'uc' => $u->count, 'cnt' => $u->counts, 'inv' => $u->inverse, 'ms' => $ms, 'mc' => $ms->count], ['x' => Tensor::fromArray($v, DType::Float32)]);
        if ($k === 0) {
            check($r['nz'] === [[1], [3], [4], [-1]] && $r['c'] === 3 && $r['nzs'] === [[1], [3]], "$where nonzero " . json_encode([$r['nz'], $r['c'], $r['nzs']]));
            check($r['u'] == [0, 1, 2] && $r['uc'] === 4 && $r['cnt'] === [3, 1, 1] && $r['inv'] === [0, 2, 0, 3, 1, 0], "$where unique past its size " . json_encode([$r['u'], $r['uc'], $r['cnt'], $r['inv']]));
            check($r['ms'] == [2, 5, 1, 99] && $r['mc'] === 3, "$where masked_select " . json_encode([$r['ms'], $r['mc']]));
        } else {
            check($r['nz'] === [[0], [1], [2], [3]] && $r['c'] === 6, "$where nonzero past its size " . json_encode([$r['nz'], $r['c']]));
            check($r['u'] == [3, -9, -9] && $r['uc'] === 1 && $r['cnt'] === [6, 0, 0], "$where unique " . json_encode([$r['u'], $r['uc'], $r['cnt']]));
        }
    }
});

t('data-dependent sizes (widen round 15): x[mask] is a MaskedSelect, x[mask] = v a MaskedScatter; their gradients are torch\'s (to the selected elements; to x where not written and to the source\'s written elements)', function () {
    $x = new Input('x', DType::Float32, [2, 3]);
    $v = new Input('v', DType::Float32, [4]);
    $mask = Tensor::fromArray([[true, false, true], [false, false, true]], DType::Bool);
    $sel = $x[$mask];
    check($sel instanceof MaskedSelect && $sel->shape->toArray() === [3], 'x[mask]: ' . get_class($sel));
    $sc = new MaskedScatter($x, $mask, $v);
    $w = Tensor::fromArray([[1, 2, 3], [4, 5, 6]], DType::Float32);
    $loss = new Sum($sel * Tensor::fromArray([1, 2, 3], DType::Float32)) + new Sum($sc * $w);
    $gr = Skein\grad($loss, ['x' => $x, 'v' => $v]);
    $in = ['x' => Tensor::fromArray([[1, 2, 3], [4, 5, 6]], DType::Float32), 'v' => Tensor::fromArray([10, 20, 30, 40], DType::Float32)];
    foreach (dd_projects() as $where => $p) {
        $r = dd_run($p, ['sel' => $sel, 'sc' => $sc, 'dx' => $gr['x'], 'dv' => $gr['v']], $in);
        check($r['sel'] == [1, 3, 6] && $r['sc'] == [[10, 2, 20], [4, 5, 30]], "$where values " . json_encode([$r['sel'], $r['sc']]));
        // torch: dx = [1, 0, 2; 0, 0, 3] (select) + [0, 2, 0; 4, 5, 0] (scatter keeps x there); dv = [1, 3, 6, 0]
        check($r['dx'] == [[1, 2, 2], [4, 5, 3]] && $r['dv'] == [1, 3, 6, 0], "$where gradients " . json_encode([$r['dx'], $r['dv']]));
    }
    try { new MaskedScatter($x, $mask, Tensor::fromArray([1, 2], DType::Float32)); check(false, 'a short source'); } catch (ValueError $e) { check(str_contains($e->getMessage(), 'selects 3'), $e->getMessage()); }
    try { $x[Tensor::fromArray([1, 0], DType::Int64)]; check(false, 'an Int64 mask'); } catch (TypeError $e) { check(str_contains($e->getMessage(), 'Bool'), $e->getMessage()); }
});
