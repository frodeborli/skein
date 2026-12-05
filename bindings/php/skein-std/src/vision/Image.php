<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\vision;

use Buffers\{Buffer, DType, Tensor};
use Skein\{Clamp, Floor, Graph, Input, MatMul, Permute, Reshape};

/**
 * An RGB image: a host UInt8 tensor [height, width, 3]. load() reads a file (PNG, JPEG, WebP, GIF ... whatever ext-imagick or ext-gd reads; without
 * either, PNG files with fromPng(); an alpha channel is dropped as PIL's convert('RGB') drops it: the colour of a transparent pixel is kept, not
 * blended), fromRgb() takes the bytes.
 *
 * resize() is torchvision's antialiased resize of a UInt8 image (what transformers' image processors run, and PIL's Image.resize): a separable filter,
 * the horizontal pass and then the vertical one, each rounded to UInt8; the filter's weights are rounded to fixed point as torchvision's
 * (and PIL's) integer kernels round them. The passes are matrix products on the default project's device.
 */
final class Image
{
    public readonly int $height;
    public readonly int $width;

    /** @param Tensor $pixels UInt8 [height, width, 3] in host memory */
    public function __construct(public readonly Tensor $pixels)
    {
        if ($pixels->dtype !== DType::UInt8 || $pixels->ndim !== 3 || $pixels->shape[2] !== 3) {
            throw new \ValueError('An Image is a UInt8 tensor [height, width, 3], not ' . $pixels->dtype->name . ' ' . json_encode($pixels->shape->toArray()));
        }
        $this->height = $pixels->shape[0];
        $this->width = $pixels->shape[1];
    }

    /** an image from $width x $height RGB bytes, row by row */
    public static function fromRgb(string $bytes, int $width, int $height): self
    {
        if (strlen($bytes) !== 3 * $width * $height) throw new \ValueError(sprintf('%d bytes are not %d x %d RGB pixels (%d bytes)', strlen($bytes), $width, $height, 3 * $width * $height));
        return new self(Buffer::fromString($bytes)->view(DType::UInt8, [$height, $width, 3]));
    }

    /** an image file, read with ext-imagick or else ext-gd */
    public static function load(string $path): self
    {
        if (!is_file($path)) throw new \RuntimeException("No image file at $path");
        if (extension_loaded('imagick')) {
            $im = new \Imagick($path);
            $im->setIteratorIndex(0);   // (the first frame of an animation)
            $im->setImageColorspace(\Imagick::COLORSPACE_SRGB);
            $im->setImageFormat('RGB');
            $im->setImageDepth(8);
            return self::fromRgb($im->getImageBlob(), $im->getImageWidth(), $im->getImageHeight());
        }
        if (!extension_loaded('gd')) {
            $bytes = (string)file_get_contents($path);
            if (str_starts_with($bytes, "\x89PNG\r\n\x1a\n")) return self::fromPng($bytes);
            throw new \RuntimeException('Reading an image file other than a PNG needs ext-imagick or ext-gd; Image::fromRgb() takes the pixels');
        }
        $im = @imagecreatefromstring((string)file_get_contents($path)) ?: throw new \RuntimeException("ext-gd cannot read the image $path");
        if (!imageistruecolor($im)) imagepalettetotruecolor($im);
        [$w, $h] = [imagesx($im), imagesy($im)];
        $rows = [];
        for ($y = 0; $y < $h; $y++) {
            $row = [];
            for ($x = 0; $x < $w; $x++) {
                $c = imagecolorat($im, $x, $y);
                $row[] = ($c >> 16) & 255; $row[] = ($c >> 8) & 255; $row[] = $c & 255;
            }
            $rows[] = pack('C*', ...$row);
        }
        return self::fromRgb(implode('', $rows), $w, $h);
    }

    /**
     * A PNG file's bytes decoded in PHP (load() without ext-imagick and ext-gd): 8- and 16-bit grey, grey with alpha, RGB, RGBA and palette images
     * (16 bits: the high byte), not interlaced; alpha dropped.
     */
    public static function fromPng(string $png): self
    {
        $at = 8; $idat = ''; $plte = '';
        while ($at + 8 <= strlen($png)) {
            ['n' => $n, 't' => $type] = unpack('Nn/a4t', $png, $at);
            $data = substr($png, $at + 8, $n);
            $at += 12 + $n;
            if ($type === 'IHDR') ['w' => $w, 'h' => $h, 'd' => $depth, 'c' => $color, 'i' => $lace] = unpack('Nw/Nh/Cd/Cc/Ccm/Cf/Ci', $data);
            elseif ($type === 'PLTE') $plte = $data;
            elseif ($type === 'IDAT') $idat .= $data;
            elseif ($type === 'IEND') break;
        }
        if (!isset($w)) throw new \RuntimeException('Not a PNG file (no IHDR)');
        if ($lace) throw new \RuntimeException('An interlaced PNG is read with ext-imagick or ext-gd, not by the built-in reader');
        $ch = [0 => 1, 2 => 3, 3 => 1, 4 => 2, 6 => 4][$color] ?? throw new \RuntimeException("PNG colour type $color");
        if ($depth !== 8 && $depth !== 16) throw new \RuntimeException("PNG of $depth bits per sample: the built-in reader takes 8 and 16");
        $bpp = $ch * $depth / 8;
        $raw = gzuncompress($idat);
        if ($raw === false) throw new \RuntimeException('A PNG whose image data does not inflate');
        $stride = $w * $bpp;
        $prev = array_fill(0, $stride, 0);
        $out = [];
        for ($y = 0; $y < $h; $y++) {   // the filters (PNG 9.2), then the samples to RGB
            $f = ord($raw[$y * ($stride + 1)]);
            $cur = array_values(unpack('C*', substr($raw, $y * ($stride + 1) + 1, $stride)));
            if ($f > 4) throw new \RuntimeException("PNG filter $f");
            if ($f !== 0) for ($i = 0; $i < $stride; $i++) {
                $a = $i >= $bpp ? $cur[$i - $bpp] : 0; $b = $prev[$i];
                if ($f === 1) $q = $a;
                elseif ($f === 2) $q = $b;
                elseif ($f === 3) $q = ($a + $b) >> 1;
                else {
                    $c = $i >= $bpp ? $prev[$i - $bpp] : 0;
                    $pa = abs($b - $c); $pb = abs($a - $c); $pc = abs($a + $b - 2 * $c);
                    $q = $pa <= $pb && $pa <= $pc ? $a : ($pb <= $pc ? $b : $c);
                }
                $cur[$i] = ($cur[$i] + $q) & 255;
            }
            $prev = $cur;
            $px = $depth === 16 ? array_values(array_filter($cur, fn($k) => $k % 2 === 0, ARRAY_FILTER_USE_KEY)) : $cur;   // (the high bytes)
            $row = '';
            for ($x = 0; $x < $w; $x++) {
                $row .= match ($color) {
                    0, 4 => str_repeat(chr($px[$x * $ch]), 3),
                    3 => substr($plte, 3 * $px[$x], 3),
                    default => chr($px[$x * $ch]) . chr($px[$x * $ch + 1]) . chr($px[$x * $ch + 2]),
                };
            }
            $out[] = $row;
        }
        return self::fromRgb(implode('', $out), $w, $h);
    }

    /** @var array<string, Graph> the resize graphs by sizes */
    private static array $graphs = [];

    /** this image resized to $height x $width: torchvision's antialiased bicubic (or bilinear) resize of a UInt8 image (the class's note), computed in $project (default: the default project) */
    public function resize(int $height, int $width, string $filter = 'bicubic', ?\Skein\Project $project = null): self
    {
        if ($height === $this->height && $width === $this->width) return $this;
        $g = self::$graphs["$this->height,$this->width,$height,$width,$filter"] ??= new Graph(['y' => new \Skein\Cast(
            self::resized(new \Skein\Cast(new Input('x', DType::UInt8, [$this->height, $this->width, 3]), DType::Float32), $height, $width, $filter), DType::UInt8)]);
        [$y] = $project ? $project->compute($g, ['x' => $this->pixels]) : $g->compute(['x' => $this->pixels]);
        $y = $y->buffer->isHostAccessible() ? $y : $y->to(\Buffers\CpuDevice::get());
        return new self((new \Skein\Contiguous($y))->compute());
    }

    /**
     * The expression of resize() on pixels $x (Float32 [H, W, 3], the values 0 .. 255): Float32 [$height, $width, 3], whole numbers 0 .. 255. For a
     * pipeline that goes on in Float32 (QwenVision::preprocess()).
     */
    public static function resized(\Skein\Expression $x, int $height, int $width, string $filter = 'bicubic'): \Skein\Expression
    {
        [$h0, $w0] = [$x->shape[0], $x->shape[1]];
        if ($h0 === $height && $w0 === $width) return $x;
        // horizontal: [H, W, 3] as [H, 3, W] (a product over W) ... then vertical over H; each pass rounded half up to an integer and clamped, as the integer kernels
        $hx = new Permute($x, [0, 2, 1]);                                                                         // [H, 3, W]
        $hx = self::round(new MatMul($hx, new Permute(self::weights($w0, $width, $filter), [1, 0])));             // [H, 3, width]
        $vy = self::round(new MatMul(self::weights($h0, $height, $filter), new Reshape($hx, [$h0, 3 * $width])));   // [height, 3 * width]
        return new Permute(new Reshape($vy, [$height, 3, $width]), [0, 2, 1]);                                    // [height, width, 3]
    }

    private static function round(\Skein\Expression $x): \Skein\Expression
    {
        return new Clamp(new Floor($x + 0.5), 0, 255);
    }

    /**
     * The resampling matrix [out, in] of torchvision's antialiased resize (PIL's ImagingResample): output i is centred at (i + 0.5) in / out, the filter
     * (bicubic, a = -0.5, or the triangle) stretched by in / out when shrinking, the weights normalised to sum 1 and then rounded to the fixed point
     * of the integer kernels (int16 with as many fraction bits as the largest weight allows, at most 22).
     */
    public static function weights(int $in, int $out, string $filter = 'bicubic'): Tensor
    {
        [$f, $support] = match ($filter) {
            'bicubic' => [static function (float $x): float {
                $a = -0.5; $x = abs($x);
                if ($x < 1) return (($a + 2) * $x - ($a + 3)) * $x * $x + 1;
                if ($x < 2) return ((($x - 5) * $x + 8) * $x - 4) * $a;
                return 0.0;
            }, 2.0],
            'bilinear' => [static fn(float $x): float => max(0.0, 1.0 - abs($x)), 1.0],
            default => throw new \ValueError("The resize filters are 'bicubic' and 'bilinear', not '$filter'"),
        };
        $scale = $in / $out;
        $fs = max($scale, 1.0);
        $support *= $fs;
        $rows = [];
        $max = 0.0;
        for ($i = 0; $i < $out; $i++) {
            $center = $scale * ($i + 0.5);
            $xmin = max((int)($center - $support + 0.5), 0);
            $xmax = min((int)($center + $support + 0.5), $in);
            $w = [];
            $sum = 0.0;
            for ($j = $xmin; $j < $xmax; $j++) {
                $w[$j] = $f(($j - $center + 0.5) / $fs);
                $sum += $w[$j];
            }
            foreach ($w as $j => $v) {
                $w[$j] = $sum != 0.0 ? $v / $sum : 0.0;
                $max = max($max, $w[$j]);
            }
            $rows[] = $w;
        }
        $p = 0;
        while ($p < 22 && (int)(0.5 + $max * (1 << ($p + 1))) < (1 << 15)) $p++;
        $m = array_fill(0, $out * $in, 0.0);
        foreach ($rows as $i => $w) {
            foreach ($w as $j => $v) $m[$i * $in + $j] = (int)($v * (1 << $p) + ($v < 0 ? -0.5 : 0.5)) / (1 << $p);
        }
        return Buffer::fromString(pack('g*', ...$m))->view(DType::Float32, [$out, $in]);
    }
}
