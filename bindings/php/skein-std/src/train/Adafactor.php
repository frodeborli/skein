<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\train;

use Buffers\{DType, Tensor};
use Skein\{Cast, Expression, Maximum, Minimum, Pow, Sqrt, Sum};

/**
 * Adafactor (Shazeer and Stern 2018), torch.optim.Adafactor's update: second moments of a matrix (the last two dimensions) factored into a row and a
 * column statistic, a vector's kept whole; no first moment; the step relative to the parameter's RMS.
 *   w = t^beta2_decay;  rho = min(lr, 1 / sqrt(t));  alpha = max(eps2, RMS(p)) rho;  p <- p (1 - lr wd)
 *   matrix: r <- lerp(r, mean(g^2, -1), w), c <- lerp(c, mean(g^2, -2), w), v = (r c) / max(mean(r, -2), eps1);  vector: v <- lerp(v, g^2, w)
 *   u = g / sqrt(max(v, eps1^2));  p <- p - alpha u / max(1, RMS(u) / d)
 * eps1 null (the default): the machine epsilon of the parameter's dtype, as torch's.
 * State: a matrix "r.<name>" [..., rows, 1] and "c.<name>" [..., 1, cols]; a vector "v.<name>".
 */
final class Adafactor extends Optimizer
{
    public function __construct(public float $lr = 1e-2, public float $beta2Decay = -0.8, public ?float $eps1 = null, public float $eps2 = 1e-3,
        public float $d = 1.0, public float $weightDecay = 0.0, ?float $clipNorm = null)
    {
        $this->clipNorm = $clipNorm;
    }

    protected function prefix(): string { return 'adafactor'; }
    protected function slots(): array { return ['r', 'c', 'v']; }
    protected function hyperparameters(): array { return ['lr' => $this->lr, 'beta2_decay' => $this->beta2Decay, 'eps1' => $this->eps1 ?? 0.0, 'eps2' => $this->eps2, 'd' => $this->d, 'weight_decay' => $this->weightDecay]; }

    protected function slotShape(string $slot, array $shape): ?array
    {
        $nd = count($shape);
        if ($nd < 2) return $slot === 'v' ? $shape : null;
        if ($slot === 'v') return null;
        $shape[$slot === 'r' ? $nd - 1 : $nd - 2] = 1;
        return $shape;
    }

    protected function update(Tensor|Expression $p, Tensor|Expression $g, array $s, Tensor|Expression $t): array
    {
        $dt = $p->dtype;
        $t64 = new Cast($t, DType::Float64);
        $w = new Cast(new Pow($t64, $this->h('beta2_decay')), $dt);
        $rho = new Minimum($this->h('lr'), 1.0 / new Sqrt($t64));
        $sh = $p->shape->toArray();
        $nd = count($sh);
        $n = (float)array_product($sh);
        $wide = $dt === DType::Float64 ? DType::Float64 : DType::Float32;   /* the RMS in Float32 for narrower dtypes */
        $rms = fn($x) => new Cast(new Sqrt(new Sum(new Cast($x, $wide) * new Cast($x, $wide))) / new Sqrt($n), DType::Float64);
        $alpha = new Cast(new Maximum($this->h('eps2'), $rms($p)) * $rho, $dt);
        $p = $p * new Cast(1.0 - $this->h('lr') * $this->h('weight_decay'), $dt);
        $g2 = $g * $g;
        /* eps1 null: the machine epsilon of the parameter's dtype (torch's default) */
        $eps1 = $this->eps1 === null ? new Cast(match ($dt) { DType::Float64 => 2.220446049250313e-16, DType::BFloat16 => 0.0078125, DType::Float16 => 0.0009765625, default => 1.1920928955078125e-7 }, $dt) : new Cast($this->h('eps1'), $dt);
        $out = [];
        if ($nd >= 2) {
            $r = $s['r'] + (new Sum($g2, $nd - 1, true) / (float)$sh[$nd - 1] - $s['r']) * $w;
            $c = $s['c'] + (new Sum($g2, $nd - 2, true) / (float)$sh[$nd - 2] - $s['c']) * $w;
            $var = $r * $c / new Maximum(new Sum($r, $nd - 2, true) / (float)$sh[$nd - 2], $eps1);
            $out = ['r' => $r, 'c' => $c];
        } else {
            $var = $s['v'] + ($g2 - $s['v']) * $w;
            $out = ['v' => $var];
        }
        $u = $g / new Sqrt(new Maximum($var, $eps1 * $eps1));
        $denom = new Maximum($rms($u) / $this->h('d'), 1.0);
        return ['p' => $p - $u * new Cast($alpha / new Cast($denom, $dt), $dt)] + $out;
    }
}
