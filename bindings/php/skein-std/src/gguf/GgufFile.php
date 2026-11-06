<?php
namespace Skein\gguf;

/**
 * The header of a GGUF file (llama.cpp's format, version 2 and 3): the metadata (key => value) and the tensor directory. Nothing of the tensor data is
 * read: Weights maps it.
 */
final class GgufFile
{
    /** the ggml types this package reads: name, block elements, block bytes; the dense ones map to Buffers' DType, the block-quantised ones to Skein\quantized() */
    public const TYPES = [
        0 => ['F32', 1, 4], 1 => ['F16', 1, 2], 2 => ['Q4_0', 32, 18], 3 => ['Q4_1', 32, 20], 6 => ['Q5_0', 32, 22], 7 => ['Q5_1', 32, 24],
        8 => ['Q8_0', 32, 34], 10 => ['Q2_K', 256, 84], 11 => ['Q3_K', 256, 110], 12 => ['Q4_K', 256, 144], 13 => ['Q5_K', 256, 176], 14 => ['Q6_K', 256, 210],
        24 => ['I8', 1, 1], 25 => ['I16', 1, 2], 26 => ['I32', 1, 4], 27 => ['I64', 1, 8], 28 => ['F64', 1, 8], 30 => ['BF16', 1, 2],
    ];

    public private(set) int $version;
    /** @var array<string, mixed> */
    public private(set) array $metadata = [];
    /** @var array<string, array{type: int, typeName: string, shape: list<int>, offset: int, length: int}> shape row-major (the reverse of ggml's ne) */
    public private(set) array $tensors = [];
    public private(set) int $dataOffset = 0;

    public function __construct(public readonly string $path)
    {
        $fh = fopen($path, 'rb') ?: throw new \RuntimeException("Cannot open $path");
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
            for ($i = 0; $i < $nkv; $i++) {
                $key = $this->str($fh);
                $this->metadata[$key] = $this->value($fh, $this->u32($fh));
            }
            $infos = [];
            for ($i = 0; $i < $nt; $i++) {
                $name = $this->str($fh);
                $nd = $this->u32($fh);
                $ne = [];
                for ($d = 0; $d < $nd; $d++) $ne[] = $this->u64($fh);
                $type = $this->u32($fh);
                $infos[$name] = [$type, array_reverse($ne), $this->u64($fh)];
            }
            $align = (int)($this->metadata['general.alignment'] ?? 32);
            $pos = ftell($fh);
            $this->dataOffset = intdiv($pos + $align - 1, $align) * $align;
        } finally {
            fclose($fh);
        }
        foreach ($infos as $name => [$type, $shape, $off]) {
            [$tn, $be, $bb] = self::TYPES[$type] ?? ["type$type", 0, 0];
            $n = array_product($shape);
            $this->tensors[$name] = ['type' => $type, 'typeName' => $tn, 'shape' => $shape, 'offset' => $this->dataOffset + $off,
                'length' => $be ? intdiv($n, $be) * $bb : 0];
        }
    }

    private function u32($fh): int { return unpack('V', (string)fread($fh, 4))[1]; }
    private function u64($fh): int { return unpack('P', (string)fread($fh, 8))[1]; }
    private function str($fh): string { $n = $this->u64($fh); return $n ? (string)fread($fh, $n) : ''; }

    private function value($fh, int $t): mixed
    {
        return match ($t) {
            0 => unpack('C', fread($fh, 1))[1], 1 => unpack('c', fread($fh, 1))[1], 2 => unpack('v', fread($fh, 2))[1], 3 => unpack('s', fread($fh, 2))[1],
            4 => $this->u32($fh), 5 => unpack('l', fread($fh, 4))[1], 6 => unpack('g', fread($fh, 4))[1], 7 => ord(fread($fh, 1)) !== 0,
            8 => $this->str($fh), 10 => $this->u64($fh), 11 => unpack('q', fread($fh, 8))[1], 12 => unpack('e', fread($fh, 8))[1],
            9 => $this->arr($fh),
            default => throw new \RuntimeException("{$this->path}: metadata value of type $t"),
        };
    }

    private function arr($fh): array
    {
        $t = $this->u32($fh);
        $n = $this->u64($fh);
        $sizes = [0 => [1, 'C'], 1 => [1, 'c'], 2 => [2, 'v'], 3 => [2, 's'], 4 => [4, 'V'], 5 => [4, 'l'], 6 => [4, 'g'], 10 => [8, 'P'], 11 => [8, 'q'], 12 => [8, 'e']];
        if (isset($sizes[$t])) {   /* numbers: one read */
            [$sz, $f] = $sizes[$t];
            return $n ? array_values(unpack("$f*", (string)fread($fh, $n * $sz))) : [];
        }
        $out = [];
        for ($i = 0; $i < $n; $i++) $out[] = $this->value($fh, $t);
        return $out;
    }
}
