<?php
namespace Skein\data;

/**
 * A small Parquet reader (Apache Parquet, the subset datasets use): flat schemas of required or optional columns (no repeated fields), the types
 * BYTE_ARRAY (strings), INT32, INT64, FLOAT, DOUBLE, BOOLEAN; data pages v1 and v2; PLAIN and dictionary encodings (PLAIN_DICTIONARY,
 * RLE_DICTIONARY), RLE booleans; pages uncompressed, Snappy (decoded here, in PHP) or gzip (zlib). ZSTD, Brotli and LZ4 pages are an error that says so: re-save
 * the file with snappy. The footer (Thrift's compact protocol) is read once; columns are read per row group, on demand.
 *
 *   $f = new ParquetFile('train-0000.parquet');
 *   foreach ($f->rows(['instruction', 'response']) as $row) ...   // ['instruction' => string|null, 'response' => ...]
 */
final class ParquetFile
{
    /** @var list<string> */
    public readonly array $columns;
    public readonly int $numRows;
    /** @var array<string, array{type: int, optional: bool}> */
    private array $schema = [];
    private array $rowGroups;
    private string $data = '';
    private int $pos = 0;

    private const TYPES = [0 => 'BOOLEAN', 1 => 'INT32', 2 => 'INT64', 3 => 'INT96', 4 => 'FLOAT', 5 => 'DOUBLE', 6 => 'BYTE_ARRAY', 7 => 'FIXED_LEN_BYTE_ARRAY'];
    private const CODECS = [0 => 'UNCOMPRESSED', 1 => 'SNAPPY', 2 => 'GZIP', 3 => 'LZO', 4 => 'BROTLI', 5 => 'LZ4', 6 => 'ZSTD', 7 => 'LZ4_RAW'];

    public function __construct(public readonly string $path)
    {
        $fh = fopen($path, 'rb') ?: throw new \RuntimeException("Cannot open $path");
        try {
            fseek($fh, -8, SEEK_END);
            $tail = fread($fh, 8);
            if (substr($tail, 4) !== 'PAR1') throw new \RuntimeException("$path is not a Parquet file");
            $len = unpack('V', $tail)[1];
            fseek($fh, -8 - $len, SEEK_END);
            $this->data = fread($fh, $len);
        } finally {
            fclose($fh);
        }
        $this->pos = 0;
        $meta = $this->struct();
        $names = [];
        foreach ($meta[2] as $i => $el) {   /* SchemaElement: 1 type, 3 repetition, 4 name, 5 num_children */
            if ($i === 0) continue;
            if (isset($el[5]) && $el[5] > 0) throw new \RuntimeException("$path: nested column '{$el[4]}': this reader reads flat schemas");
            if (($el[3] ?? 0) === 2) throw new \RuntimeException("$path: repeated column '{$el[4]}': this reader reads flat schemas");
            $this->schema[$el[4]] = ['type' => $el[1] ?? -1, 'optional' => ($el[3] ?? 0) === 1];
            $names[] = $el[4];
        }
        $this->columns = $names;
        $this->numRows = (int)$meta[3];
        $this->rowGroups = $meta[4] ?? [];
        $this->data = '';
    }

    /**
     * The rows, row group by row group: name => value (null where a value is missing) for $columns (default: all).
     *
     * @param list<string>|null $columns
     * @return \Generator<int, array<string, string|int|float|bool|null>>
     */
    public function rows(?array $columns = null): \Generator
    {
        $columns ??= $this->columns;
        foreach ($columns as $c) if (!isset($this->schema[$c])) throw new \OutOfBoundsException("{$this->path} has no column '$c' (" . implode(', ', $this->columns) . ')');
        $fh = fopen($this->path, 'rb');
        try {
            foreach ($this->rowGroups as $rg) {
                $cols = [];
                foreach ($rg[1] as $chunk) {
                    $md = $chunk[3];
                    $name = implode('.', $md[3]);
                    if (in_array($name, $columns, true)) $cols[$name] = $this->readChunk($fh, $md, $name);
                }
                $n = (int)$rg[3];
                for ($r = 0; $r < $n; $r++) {
                    $row = [];
                    foreach ($columns as $c) $row[$c] = $cols[$c][$r];
                    yield $row;
                }
            }
        } finally {
            fclose($fh);
        }
    }

    /** one column of a row group: its values, null where missing */
    private function readChunk($fh, array $md, string $name): array
    {
        $type = $md[1];
        $codec = $md[4];
        if (!in_array($codec, [0, 1, 2], true)) throw new \RuntimeException("{$this->path}: column '$name' is compressed with " . (self::CODECS[$codec] ?? $codec) . ' (this reader: uncompressed, Snappy, gzip)');
        $start = isset($md[11]) && $md[11] > 0 ? min($md[11], $md[9]) : $md[9];
        fseek($fh, $start);
        $this->data = fread($fh, (int)$md[7]);
        $this->pos = 0;
        $optional = $this->schema[$name]['optional'];
        $dict = null;
        $out = [];
        $total = (int)$md[5];
        while (count($out) < $total && $this->pos < strlen($this->data)) {
            $h = $this->struct();   /* PageHeader */
            $body = substr($this->data, $this->pos, $h[3]);
            $this->pos += $h[3];
            if ($h[1] === 2) {   /* dictionary page: PLAIN values */
                $raw = $this->decompress($body, $codec, $h[2]);
                $p = 0;
                $dict = $this->plain($raw, $p, $type, $h[7][1], $name);
                continue;
            }
            if ($h[1] === 0) {   /* data page v1: levels and values compressed together */
                $raw = $this->decompress($body, $codec, $h[2]);
                $dh = $h[5];
                $nv = $dh[1]; $enc = $dh[2];
                $p = 0;
                $defs = null;
                if ($optional) { $len = unpack('V', substr($raw, $p, 4))[1]; $q = $p + 4; $defs = self::hybrid($raw, $q, $p + 4 + $len, 1, $nv); $p += 4 + $len; }
            } elseif ($h[1] === 3) {   /* data page v2: levels uncompressed in front */
                $dh = $h[8];
                $nv = $dh[1]; $enc = $dh[4];
                $dl = $dh[5] ?? 0; $rl = $dh[6] ?? 0;
                $levels = substr($body, 0, $rl + $dl);
                $rest = substr($body, $rl + $dl);
                $raw = $levels . (($dh[7] ?? true) ? $this->decompress($rest, $codec, $h[2] - $rl - $dl) : $rest);
                $defs = null;
                if ($optional) { $q = $rl; $defs = self::hybrid($raw, $q, $rl + $dl, 1, $nv); }
                $p = $rl + $dl;
            } else {
                continue;   /* (index pages) */
            }
            $present = $defs === null ? $nv : array_sum($defs);
            if ($enc === 0) {
                $vals = $this->plain($raw, $p, $type, $present, $name);
            } elseif ($enc === 2 || $enc === 8) {   /* dictionary indices: the bit width, then the RLE / bit-packed hybrid */
                if ($dict === null) throw new \RuntimeException("{$this->path}: column '$name': a dictionary-encoded page without a dictionary");
                $bw = ord($raw[$p]); $p++;
                $idx = self::hybrid($raw, $p, strlen($raw), $bw, $present);
                $vals = [];
                foreach ($idx as $i) $vals[] = $dict[$i];
            } elseif ($enc === 3 && $type === 0) {   /* RLE booleans (data pages v2): a 4-byte length, the hybrid of width 1 */
                $q = $p + 4;
                $vals = array_map(fn($b) => $b === 1, self::hybrid($raw, $q, strlen($raw), 1, $present));
            } else {
                throw new \RuntimeException("{$this->path}: column '$name': encoding $enc (this reader: PLAIN, dictionary encodings, RLE booleans)");
            }
            if ($defs === null) { array_push($out, ...$vals); continue; }
            $k = 0;
            foreach ($defs as $d) $out[] = $d ? $vals[$k++] : null;
        }
        $this->data = '';
        return $out;
    }

    private function plain(string $raw, int &$p, int $type, int $n, string $name): array
    {
        $v = [];
        switch ($type) {
            case 6:   /* BYTE_ARRAY: 4-byte length, the bytes */
                for ($i = 0; $i < $n; $i++) { $l = unpack('V', substr($raw, $p, 4))[1]; $v[] = substr($raw, $p + 4, $l); $p += 4 + $l; }
                return $v;
            case 1: $v = $n ? array_values(unpack('l*', substr($raw, $p, 4 * $n))) : []; $p += 4 * $n; return $v;
            case 2: $v = $n ? array_values(unpack('q*', substr($raw, $p, 8 * $n))) : []; $p += 8 * $n; return $v;
            case 4: $v = $n ? array_values(unpack('g*', substr($raw, $p, 4 * $n))) : []; $p += 4 * $n; return $v;
            case 5: $v = $n ? array_values(unpack('e*', substr($raw, $p, 8 * $n))) : []; $p += 8 * $n; return $v;
            case 0:
                for ($i = 0; $i < $n; $i++) $v[] = (bool)((ord($raw[$p + ($i >> 3)]) >> ($i & 7)) & 1);
                $p += ($n + 7) >> 3;
                return $v;
        }
        throw new \RuntimeException("{$this->path}: column '$name' has the type " . (self::TYPES[$type] ?? $type) . ' (this reader: BYTE_ARRAY, INT32, INT64, FLOAT, DOUBLE, BOOLEAN)');
    }

    /** the RLE / bit-packed hybrid: $n values of $bw bits from $raw[$p .. $end) */
    private static function hybrid(string $raw, int &$p, int $end, int $bw, int $n): array
    {
        $out = [];
        $bytes = ($bw + 7) >> 3;
        while (count($out) < $n && $p < $end) {
            $h = self::uvarint($raw, $p);
            if ($h & 1) {   /* bit-packed: (h >> 1) groups of 8 values, little-endian bits */
                $cnt = ($h >> 1) * 8;
                $len = ($h >> 1) * $bw;
                $acc = 0; $bits = 0; $q = $p;
                $mask = (1 << $bw) - 1;
                for ($i = 0; $i < $cnt; $i++) {
                    while ($bits < $bw) { $acc |= ord($raw[$q++]) << $bits; $bits += 8; }
                    $out[] = $acc & $mask;
                    $acc >>= $bw; $bits -= $bw;
                }
                $p += $len;
            } else {   /* a run: (h >> 1) copies of one value */
                $val = 0;
                for ($i = 0; $i < $bytes; $i++) $val |= ord($raw[$p + $i]) << (8 * $i);
                $p += $bytes;
                for ($i = $h >> 1; $i > 0; $i--) $out[] = $val;
            }
        }
        return array_slice($out, 0, $n);
    }

    private function decompress(string $b, int $codec, int $size): string
    {
        return match ($codec) {
            0 => $b,
            1 => self::snappy($b),
            2 => gzdecode($b) ?: throw new \RuntimeException("{$this->path}: a gzip page does not decompress"),
        };
    }

    /** Snappy's raw format: the uncompressed length (varint), then literals and copies */
    public static function snappy(string $in): string
    {
        $p = 0;
        $n = self::uvarint($in, $p);
        $out = '';
        $len = strlen($in);
        while ($p < $len) {
            $t = ord($in[$p++]);
            switch ($t & 3) {
                case 0:
                    $l = $t >> 2;
                    if ($l >= 60) { $k = $l - 59; $l = 0; for ($i = 0; $i < $k; $i++) $l |= ord($in[$p + $i]) << (8 * $i); $p += $k; }
                    $out .= substr($in, $p, $l + 1);
                    $p += $l + 1;
                    continue 2;
                case 1: $l = (($t >> 2) & 7) + 4; $off = (($t >> 5) << 8) | ord($in[$p++]); break;
                case 2: $l = ($t >> 2) + 1; $off = ord($in[$p]) | (ord($in[$p + 1]) << 8); $p += 2; break;
                default: $l = ($t >> 2) + 1; $off = unpack('V', substr($in, $p, 4))[1]; $p += 4; break;
            }
            $start = strlen($out) - $off;
            if ($off >= $l) $out .= substr($out, $start, $l);
            else for ($i = 0; $i < $l; $i++) $out .= $out[$start + $i];   /* (an overlapping copy: a repeated pattern) */
        }
        if (strlen($out) !== $n) throw new \RuntimeException('snappy: ' . strlen($out) . " bytes, the header says $n");
        return $out;
    }

    /* ---- Thrift's compact protocol (the footer and the page headers) ---- */

    private static function uvarint(string $s, int &$p): int
    {
        $v = 0; $shift = 0;
        do { $b = ord($s[$p++]); $v |= ($b & 0x7f) << $shift; $shift += 7; } while ($b & 0x80);
        return $v;
    }

    private function zigzag(): int
    {
        $v = self::uvarint($this->data, $this->pos);
        return ($v >> 1) ^ -($v & 1);
    }

    /** a struct as field id => value */
    private function struct(): array
    {
        $out = [];
        $last = 0;
        while (true) {
            $b = ord($this->data[$this->pos++]);
            if ($b === 0) return $out;
            $type = $b & 0x0f;
            $delta = $b >> 4;
            $id = $delta ? $last + $delta : $this->zigzag();
            $last = $id;
            $out[$id] = $type === 1 ? true : ($type === 2 ? false : $this->value($type));
        }
    }

    private function value(int $type): mixed
    {
        switch ($type) {
            case 1: return true;
            case 2: return false;
            case 3: return ord($this->data[$this->pos++]) << 56 >> 56;
            case 4: case 5: case 6: return $this->zigzag();
            case 7: $v = unpack('e', substr($this->data, $this->pos, 8))[1]; $this->pos += 8; return $v;
            case 8: $l = self::uvarint($this->data, $this->pos); $v = substr($this->data, $this->pos, $l); $this->pos += $l; return $v;
            case 9: case 10:
                $h = ord($this->data[$this->pos++]);
                $n = $h >> 4; $et = $h & 0x0f;
                if ($n === 15) $n = self::uvarint($this->data, $this->pos);
                $v = [];
                for ($i = 0; $i < $n; $i++) $v[] = $et === 1 || $et === 2 ? ord($this->data[$this->pos++]) === 1 : $this->value($et);
                return $v;
            case 11:
                $n = self::uvarint($this->data, $this->pos);
                $v = [];
                if ($n === 0) return $v;
                $kt = ord($this->data[$this->pos++]);
                [$ktype, $vtype] = [$kt >> 4, $kt & 0x0f];
                for ($i = 0; $i < $n; $i++) { $k = $this->value($ktype); $v[] = [$k, $this->value($vtype)]; }
                return $v;
            case 12: return $this->struct();
        }
        throw new \RuntimeException("{$this->path}: Thrift compact type $type");
    }
}
