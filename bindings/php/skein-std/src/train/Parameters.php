<?php
namespace Skein\train;

use Buffers\{DType, Tensor};
use Skein\{Expression, Input};
use Skein\safetensors\Weights;

/**
 * A checkpoint's tensors as trainable parameters: converted() gives an Input named as the tensor (the model's graph reads the parameters as inputs, so
 * one compiled graph serves every training step), and $values holds the current value of each one asked for (initially the checkpoint's, in the dtype
 * asked for; a copy). Block-quantised tensors stay frozen weights (their dequantisation, as in Weights). Use it in place of Weights when building a model:
 * `new Skein\models\Llama(new Parameters($dir), Skein\models\config($dir))`.
 */
class Parameters extends Weights
{
    /** @var array<string, Input> */
    public array $inputs = [];

    /** @var array<string, Tensor> the current values, by name (bind them as the inputs: compute($params->values + ...)) */
    public array $values = [];

    /**
     * The parameters $names as one stacked parameter [count, ...] (a scan over the layers: CausalLM::$scanLayers): an Input named as the first with "layers.*."
     * for its layer, its value the stacked copy; the layers' own parameters are not made.
     */
    public function stacked(array $names, DType $dtype): Tensor|Expression
    {
        $name = preg_replace('/\.layers\.\d+\./', '.layers.*.', $names[0], 1);
        if (isset($this->inputs[$name])) return $this->inputs[$name];
        foreach ($names as $n) if (isset($this->inputs[$n])) throw new \LogicException("The parameter '$n' is used alone and stacked");
        $this->values[$name] = \Skein\contiguous(parent::stacked($names, $dtype))->compute();
        return $this->inputs[$name] = new Input($name, $dtype, $this->values[$name]->shape->toArray());
    }

    public function converted(string $name, DType $dtype): Tensor|Expression
    {
        if ($this->quantFormat($name) !== null || $this->layout($name) !== null) {   // (frozen: block-quantised and quantised layouts are not trained)
            return parent::converted($name, $dtype);
        }
        if (isset($this->inputs[$name])) {
            if ($this->inputs[$name]->dtype !== $dtype) throw new \LogicException("The parameter '$name' is used as {$this->inputs[$name]->dtype->name} and as {$dtype->name}");
            return $this->inputs[$name];
        }
        $this->values[$name] = \Skein\contiguous(\Skein\cast($this->get($name), $dtype))->compute();
        return $this->inputs[$name] = new Input($name, $dtype, $this->shape($name));
    }
}
