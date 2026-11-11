<?php
namespace Skein\data;

/*
 * Sources: documents as a list of strings, in a fixed order (their index is a document's identity: the Loader's order, its resumable position and the
 * train/validation split refer to it). Everything is read into memory: a corpus that fits (text is smaller than its tokens).
 */

/**
 * plain text files: each file one document ($by 'file'), or split into documents at blank lines ('paragraph') or at every line ('line'); empty
 * documents are left out. $paths: files or glob patterns, read in sorted order.
 *
 * @return list<string>
 */
function text_files(string|array $paths, string $by = 'file'): array
{
    $out = [];
    foreach (expand($paths) as $f) {
        $s = file_get_contents($f);
        $parts = match ($by) {
            'file' => [$s],
            'paragraph' => preg_split('/\R\s*\R/u', $s),
            'line' => preg_split('/\R/u', $s),
            default => throw new \ValueError("text_files(): \$by must be 'file', 'paragraph' or 'line', not '$by'"),
        };
        foreach ($parts as $p) if (trim($p) !== '') $out[] = $p;
    }
    return $out;
}

/**
 * JSON Lines: one document per line, the field $field of each object, or $field($row) for a document made of several fields (a prompt template).
 * Lines that are empty are skipped; a row without the field is an error.
 *
 * @return list<string>
 */
function jsonl(string|array $paths, string|\Closure $field = 'text'): array
{
    $out = [];
    foreach (expand($paths) as $f) {
        $fh = fopen($f, 'rb') ?: throw new \RuntimeException("Cannot open $f");
        $n = 0;
        while (($line = fgets($fh)) !== false) {
            $n++;
            if (trim($line) === '') continue;
            $row = json_decode($line, true, 512, JSON_THROW_ON_ERROR);
            $out[] = is_string($field) ? (string)($row[$field] ?? throw new \RuntimeException("$f:$n has no field '$field'")) : $field($row);
        }
        fclose($fh);
    }
    return $out;
}

/**
 * Parquet files (ParquetFile: flat schemas, uncompressed, Snappy or gzip pages): the column $column of each row, or $column($row) with every column.
 *
 * @return list<string>
 */
function parquet(string|array $paths, string|\Closure $column = 'text'): array
{
    $out = [];
    foreach (expand($paths) as $f) {
        $pf = new ParquetFile($f);
        foreach ($pf->rows(is_string($column) ? [$column] : null) as $row) $out[] = is_string($column) ? (string)$row[$column] : $column($row);
    }
    return $out;
}

/**
 * a seeded split by documents: [train, validation], $fraction of the documents (at least one) in the validation set, chosen by the seed; both keep
 * the documents' original order
 *
 * @param list<string> $docs
 * @return array{list<string>, list<string>}
 */
function split(array $docs, float $fraction, int $seed = 0): array
{
    $n = count($docs);
    $nv = max(1, (int)round($n * $fraction));
    $order = (new \Random\Randomizer(new \Random\Engine\PcgOneseq128XslRr64($seed)))->shuffleArray(range(0, $n - 1));
    $val = array_flip(array_slice($order, 0, $nv));
    $a = $b = [];
    foreach ($docs as $i => $d) if (isset($val[$i])) $b[] = $d; else $a[] = $d;
    return [$a, $b];
}

/** @internal files of paths and glob patterns, sorted */
function expand(string|array $paths): array
{
    $out = [];
    foreach ((array)$paths as $p) {
        $g = strpbrk($p, '*?[') !== false ? glob($p) : [$p];
        sort($g);
        foreach ($g as $f) { if (!is_file($f)) throw new \RuntimeException("No file $f"); $out[] = $f; }
    }
    if (!$out) throw new \RuntimeException('No files: ' . implode(', ', (array)$paths));
    return $out;
}
