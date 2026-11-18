<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use function Skein\safetensors\{open, load, save};
use Skein\Sum;

t('safetensors: save and load round trip, metadata, sharded index', function () {
    $dir = sys_get_temp_dir() . '/bst' . getmypid();
    mkdir($dir);
    save(['x' => F([1, 2, 3, 4], [2, 2]), 'y' => I([7, 8, 9])], "$dir/a.safetensors", ['format' => 'pt']);
    save(['z' => F([0.5], [1])], "$dir/b.safetensors");
    file_put_contents("$dir/model.safetensors.index.json", json_encode(['weight_map' => ['x' => 'a.safetensors', 'y' => 'a.safetensors', 'z' => 'b.safetensors']]));
    $w = open($dir);
    check($w->names() === ['x', 'y', 'z']);
    check($w->dtype('y') === DType::Int64 && $w->shape('x') === [2, 2]);
    close(flat($w->get('x')), [1, 2, 3, 4]);
    check(flat($w->get('y')) === [7, 8, 9]);
    check($w->get('x') === $w->get('x'));
    check(array_values($w->metadata)[0] === ['format' => 'pt']);
    $g = load($dir, ['z']);
    close(flat($g->outputs['z']), [0.5]);
    check($g->outputs['z'] instanceof Skein\Tensor && !$g->outputs['z']->getTensor()->buffer->isWritable(), 'mapped weights are read-only fixed numbers');
    // rows, converted (read-only) copies
    save(['m' => F([1, 2, 3, 4, 5, 6], [3, 2]), 'v' => F([0.5, 1.5])], "$dir/c.safetensors");
    $w2 = open("$dir/c.safetensors");
    close(flat($w2->row('m', 2)), [5, 6]);
    $c = $w2->converted('m', DType::Float64);
    check($c->dtype === DType::Float64 && !$c->buffer->isWritable(), 'converted copies are read-only');
    close(flat($c), [1, 2, 3, 4, 5, 6]);
    check($w2->converted('m', DType::Float64) === $c, 'converted once');
    check($w2->converted('m', DType::Float32) === $w2->get('m'), 'same dtype: the mapped tensor itself');
    array_map('unlink', glob("$dir/*"));
    rmdir($dir);
});

t('safetensors: a real model (SmolLM2-135M)', function () {
    $dir = getenv('SMOL_DIR') ?: '';
    if (!is_file("$dir/model.safetensors")) { echo "     (skipped: set SMOL_DIR)\n"; return; }
    $w = open($dir);
    check($w->has('model.embed_tokens.weight') && $w->shape('model.embed_tokens.weight') === [49152, 576]);
    check(is_finite(flat(new Sum($w->get('model.norm.weight')))[0]));
});
