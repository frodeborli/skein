<?php
/* ParquetFile against pyarrow (tests/tools/parquet_fixtures.py: every codec, dictionary or plain, data pages v1 and v2, nulls, every type) */

t('parquet: ParquetFile reads what pyarrow wrote (uncompressed, Snappy, gzip; dictionary and plain; data pages v1 and v2; nulls; strings, int32, int64, float, double, bool): every value; ZSTD is refused with a message', function () {
    $dir = __DIR__ . '/data/parquet';
    $want = json_decode(file_get_contents("$dir/table.json"), true);
    $files = glob("$dir/*-v[12].parquet");
    check(count($files) === 12, 'fixtures');
    foreach ($files as $path) {
        $f = new Skein\data\ParquetFile($path);
        check($f->columns === array_keys($want) && $f->numRows === 3000, basename($path) . ' schema');
        $bad = 0; $n = 0;
        foreach ($f->rows() as $i => $row) {
            $n++;
            foreach ($want as $c => $vals) if ($row[$c] !== $vals[$i]) $bad++;
        }
        check($n === 3000 && $bad === 0, basename($path) . ": $n rows, $bad values differ");
        check(iterator_to_array((new Skein\data\ParquetFile($path))->rows(['f64', 'label']), false)[2999] === ['f64' => $want['f64'][2999], 'label' => $want['label'][2999]], basename($path) . ' some columns');
    }
    try { iterator_to_array((new Skein\data\ParquetFile("$dir/zstd.parquet"))->rows()); check(false, 'zstd read'); }
    catch (RuntimeException $e) { check(str_contains($e->getMessage(), 'ZSTD'), $e->getMessage()); }
});
