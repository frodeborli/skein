<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\gguf;

/**
 * The header of a GGUF file (llama.cpp's format, version 2 and 3): the metadata (key => value) and the tensor directory. Nothing of the tensor data is
 * read: Weights maps it.
 */
final class GgufFile
{
    /** the ggml types this package reads: name, block elements, block bytes; the dense ones map to Buffers' DType, the block-quantised ones to Skein\Quantized */
    public const TYPES = [
        0 => ['F32', 1, 4], 1 => ['F16', 1, 2], 2 => ['Q4_0', 32, 18], 3 => ['Q4_1', 32, 20], 6 => ['Q5_0', 32, 22], 7 => ['Q5_1', 32, 24],
        8 => ['Q8_0', 32, 34], 10 => ['Q2_K', 256, 84], 11 => ['Q3_K', 256, 110], 12 => ['Q4_K', 256, 144], 13 => ['Q5_K', 256, 176], 14 => ['Q6_K', 256, 210],
        20 => ['IQ4_NL', 32, 18], 21 => ['IQ3_S', 256, 110], 23 => ['IQ4_XS', 256, 136], 39 => ['MXFP4', 32, 17], 40 => ['NVFP4', 64, 36], 41 => ['Q1_0', 128, 18], 42 => ['Q2_0', 64, 18],
        24 => ['I8', 1, 1], 25 => ['I16', 1, 2], 26 => ['I32', 1, 4], 27 => ['I64', 1, 8], 28 => ['F64', 1, 8], 30 => ['BF16', 1, 2],
    ];

    public readonly int $version;
    /** @var array<string, mixed> */
    public readonly array $metadata;
    /** @var array<string, array{type: int, typeName: string, shape: list<int>, offset: int, length: int}> shape row-major (the reverse of ggml's ne) */
    public readonly array $tensors;
    public readonly int $dataOffset;

    /** (the file's size: every count, length and offset of the header is checked against it, the file being untrusted input) */
    private int $size = 0;

    public function __construct(public readonly string $path)
    {
        $fh = fopen($path, 'rb') ?: throw new \RuntimeException("Cannot open $path");
        $this->size = (int)fstat($fh)['size'];
        try {
            if (fread($fh, 4) !== 'GGUF') {
                throw new \RuntimeException("$path is not a GGUF file");
            }
            $this->version = $this->u32($fh);
            if ($this->version < 2 || $this->version > 3) {
                throw new \RuntimeException("$path: GGUF version {$this->version} is not supported");
            }
            $nt = $this->u64($fh);
            $nkv = $this->u64($fh);
            $metadata = [];
            for ($i = 0; $i < $nkv; $i++) {
                $key = $this->str($fh);
                $metadata[$key] = $this->value($fh, $this->u32($fh));
            }
            $this->metadata = $metadata;
            $infos = [];
            for ($i = 0; $i < $nt; $i++) {
                $name = $this->str($fh);
                $nd = $this->u32($fh);
                if ($nd > 4) throw new \RuntimeException("$path: the tensor '$name' has $nd dimensions (GGUF has at most 4)");
                $ne = [];
                for ($d = 0; $d < $nd; $d++) $ne[] = $this->u64($fh);
                $type = $this->u32($fh);
                if (isset($infos[$name])) throw new \RuntimeException("$path: the tensor '$name' is listed twice");
                $infos[$name] = [$type, array_reverse($ne), $this->u64($fh)];
            }
            $align = $this->metadata['general.alignment'] ?? 32;
            if (!is_int($align) || $align < 1 || $align > 1 << 20 || ($align & ($align - 1))) throw new \RuntimeException("$path: an alignment of " . json_encode($align) . " (a power of two)");
            $pos = ftell($fh);
            $this->dataOffset = intdiv($pos + $align - 1, $align) * $align;
        } finally {
            fclose($fh);
        }
        $tensors = [];
        foreach ($infos as $name => [$type, $shape, $off]) {
            [$tn, $be, $bb] = self::TYPES[$type] ?? ["type$type", 0, 0];
            $n = 1;
            foreach ($shape as $d) {
                $n *= $d;
                if ($d < 0 || !is_int($n) || $n > 1 << 53) throw new \RuntimeException("$path: the tensor '$name' has the shape " . json_encode($shape) . ", more elements than a file can hold");
            }
            if ($be && $n % $be) throw new \RuntimeException("$path: the tensor '$name' ($tn) has $n elements, not whole blocks of $be");
            $len = $be ? intdiv($n, $be) * $bb : 0;
            if ($off < 0 || $off > $this->size || $this->dataOffset + $off + $len > $this->size) throw new \RuntimeException("$path: the data of the tensor '$name' lies outside the file");
            $tensors[$name] = ['type' => $type, 'typeName' => $tn, 'shape' => $shape, 'offset' => $this->dataOffset + $off, 'length' => $len];
        }
        $this->tensors = $tensors;
    }

    /** $n more bytes of the file, which must have them */
    private function read($fh, int $n): string
    {
        if ($n < 0 || $n > $this->size - (int)ftell($fh)) throw new \RuntimeException("{$this->path}: the header says $n more bytes, past the end of the file");
        return $n ? (string)fread($fh, $n) : '';
    }

    private function u32($fh): int { return unpack('V', $this->read($fh, 4))[1]; }
    private function u64($fh): int { return unpack('P', $this->read($fh, 8))[1]; }
    private function str($fh): string { return $this->read($fh, $this->u64($fh)); }

    private function value($fh, int $t, int $depth = 0): mixed
    {
        return match ($t) {
            0 => unpack('C', $this->read($fh, 1))[1], 1 => unpack('c', $this->read($fh, 1))[1], 2 => unpack('v', $this->read($fh, 2))[1], 3 => unpack('s', $this->read($fh, 2))[1],
            4 => $this->u32($fh), 5 => unpack('l', $this->read($fh, 4))[1], 6 => unpack('g', $this->read($fh, 4))[1], 7 => ord($this->read($fh, 1)) !== 0,
            8 => $this->str($fh), 10 => $this->u64($fh), 11 => unpack('q', $this->read($fh, 8))[1], 12 => unpack('e', $this->read($fh, 8))[1],
            9 => $this->arr($fh, $depth),
            default => throw new \RuntimeException("{$this->path}: metadata value of type $t"),
        };
    }

    private function arr($fh, int $depth): array
    {
        if ($depth > 8) throw new \RuntimeException("{$this->path}: metadata arrays nested more than 8 deep");
        $t = $this->u32($fh);
        $n = $this->u64($fh);
        if ($n < 0 || $n > $this->size) throw new \RuntimeException("{$this->path}: a metadata array of $n elements, more than the file has bytes");
        $sizes = [0 => [1, 'C'], 1 => [1, 'c'], 2 => [2, 'v'], 3 => [2, 's'], 4 => [4, 'V'], 5 => [4, 'l'], 6 => [4, 'g'], 10 => [8, 'P'], 11 => [8, 'q'], 12 => [8, 'e']];
        if (isset($sizes[$t])) {   /* numbers: one read */
            [$sz, $f] = $sizes[$t];
            return $n ? array_values(unpack("$f*", $this->read($fh, $n * $sz))) : [];
        }
        $out = [];
        for ($i = 0; $i < $n; $i++) $out[] = $this->value($fh, $t, $depth + 1);
        return $out;
    }
}
