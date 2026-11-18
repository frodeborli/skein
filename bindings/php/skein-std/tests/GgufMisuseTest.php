<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* GgufFile on untrusted files (round 56, tools/fuzz/misuse.php): truncated files, counts and sizes beyond the file, deep arrays, more than 4
 * dimensions, an alignment that is not a power of two: an exception, not a PHP fatal error or a read past the file */
t('GgufFile: corrupt and truncated files are refused with an exception', function () {
    $kv = fn(string $k, int $type, string $v) => pack('P', strlen($k)) . $k . pack('V', $type) . $v;
    $tensor = fn(string $name, array $dims, int $type = 0, int $off = 0) => pack('P', strlen($name)) . $name . pack('V', count($dims)) . pack('P*', ...$dims) . pack('V', $type) . pack('P', $off);
    $file = fn(int $nt, int $nkv, string $rest) => 'GGUF' . pack('V', 3) . pack('PP', $nt, $nkv) . $rest;
    $good = $file(1, 0, $tensor("a", [8]));
    $good .= str_repeat("\0", (32 - strlen($good) % 32) % 32) . pack('g*', ...range(1, 8));
    $cases = [
        'empty' => '',
        'the magic only' => 'GGUF',
        'cut in the header' => substr($good, 0, 20),
        'cut in the data' => substr($good, 0, -4),
        '2^62 tensors' => $file(1 << 62, 0, ''),
        '2^62 key-value pairs' => $file(0, 1 << 62, ''),
        'a key of 2^62 bytes' => $file(0, 1, pack('P', 1 << 62) . 'abc'),
        'an array of 2^62 elements' => $file(0, 1, $kv('k', 9, pack('V', 4) . pack('P', 1 << 62))),
        'arrays nested 100 deep' => $file(0, 1, $kv('k', 9, str_repeat(pack('V', 9) . pack('P', 1), 100) . pack('V', 4) . pack('P', 0))),
        'a tensor of 5 dimensions' => $file(1, 0, $tensor('a', [2, 2, 2, 2, 2])),
        'a tensor of 2^62 elements' => $file(1, 0, $tensor('a', [1 << 31, 1 << 31])),
        'a tensor past the file' => $file(1, 0, $tensor('a', [8], 0, 1 << 20)),
        'an alignment of 3' => $file(1, 1, $kv('general.alignment', 4, pack('V', 3)) . $tensor('a', [8])),
        'an alignment of 0' => $file(1, 1, $kv('general.alignment', 4, pack('V', 0)) . $tensor('a', [8])),
        'two tensors of one name' => $file(2, 0, $tensor('a', [8]) . $tensor('a', [8])),
        'an unknown tensor type' => $file(1, 0, $tensor('a', [8], 999)),
    ];
    $p = sys_get_temp_dir() . '/skein-gguf-misuse-' . getmypid() . '.gguf';
    try {
        file_put_contents($p, $good);
        $f = new Skein\gguf\GgufFile($p);
        check(count($f->tensors) === 1, 'the valid file: one tensor');
        foreach ($cases as $what => $bytes) {
            file_put_contents($p, $bytes);
            try { new Skein\gguf\GgufFile($p); check(false, "GgufFile of $what: no exception"); }
            catch (RuntimeException $e) { if (str_starts_with($e->getMessage(), 'GgufFile of')) throw $e; }
            catch (Throwable) {}
        }
    } finally { @unlink($p); }
});
