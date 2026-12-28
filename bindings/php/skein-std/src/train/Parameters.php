<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\train;

use Buffers\{DType, Tensor};
use Skein\{Cast, Contiguous, Expression, Input};
use Skein\safetensors\Weights;

/**
 * A checkpoint's tensors as trainable parameters: converted() gives an Input named as the tensor (the model's graph reads the parameters as inputs, so
 * one compiled graph serves every training step), and $values holds the current value of each one asked for (initially the checkpoint's, in the dtype
 * asked for; a copy). Block-quantised tensors stay frozen weights (their dequantisation, as in Weights). Use it in place of Weights when building a model:
 * `Skein\models\load($dir, weights: new Parameters($dir))`.
 */
class Parameters extends Weights
{
    /** @var array<string, Input> */
    public array $inputs = [];

    /** @var array<string, Tensor> the current values, by name (bind them as the inputs: compute($params->values + ...)) */
    public array $values = [];

    /**
     * Mixed precision: the dtype the parameters are kept and updated in (the master weights, usually Float32) when the model computes in a
     * narrower one (models\load($dir, DType::BFloat16, weights: $params)): the Inputs and values are in this dtype and the model reads them cast.
     * null: the model's dtype.
     */
    public ?DType $master = null;

    /**
     * Where the values are made (null: the default project). A Trainer on named devices sets its own, so that a model trained on ggml-cpu alone
     * makes and keeps its values in host memory, never on a GPU it was not given.
     */
    public ?\Skein\Project $project = null;

    /**
     * The parameters $names as one stacked parameter [count, ...] (a scan over the layers: CausalLM::$scanLayers): an Input named as the first with "layers.*."
     * for its layer, its value the stacked copy; the layers' own parameters are not made.
     */
    public function stacked(array $names, DType $dtype): Tensor|Expression
    {
        $name = preg_replace('/\.layers\.\d+\./', '.layers.*.', $names[0], 1);
        $keep = $this->master ?? $dtype;
        if (!isset($this->inputs[$name])) {
            foreach ($names as $n) if (isset($this->inputs[$n])) throw new \LogicException("The parameter '$n' is used alone and stacked: read it one way in the model (converted() or stacked()), the training graph has one input for it");
            $this->values[$name] = $this->made(parent::stacked($names, $keep));
            $this->inputs[$name] = new Input($name, $keep, $this->values[$name]->shape->toArray());
        }
        return $keep === $dtype ? $this->inputs[$name] : new Cast($this->inputs[$name], $dtype);
    }

    /**
     * A parameter's first value: $e (the checkpoint's tensor, converted) as a tensor of its own where the project computes. Computed as a named
     * model of the project that goes at once, so that its plan goes with it: the plan holds the checkpoint's tensor on the device, and kept for
     * the request (an Expression's recipe, or the plans a context keeps for graphs that are gone) a trainable Qwen3-0.6B left 2.4 GB of them
     * on the card beside its 3.0 GB of values.
     */
    private function made(Tensor|Expression $e): Tensor
    {
        $project = $this->project ?? \Skein\Project::default();
        $g = new \Skein\Graph(['value' => new Contiguous($e)]);
        $project->add($g, name: 'a parameter\'s first value');
        return $project->compute($g)[0];
    }

    /**
     * Sets the current values of parameters already read (a resumed checkpoint's), made where the project computes as the first values were (not host
     * memory they were loaded into), all in one graph: one compile for a model of any number of weights, bound by name
     *
     * @param array<string, Tensor> $values name => value
     */
    public function put(array $values): void
    {
        if (!$values) return;
        $project = $this->project ?? \Skein\Project::default();
        $outputs = [];
        foreach ($values as $name => $v) $outputs[$name] = new Contiguous(new Input($name, $v->dtype, $v->shape->toArray()));
        $g = new \Skein\Graph($outputs);
        $project->add($g, name: 'the resumed parameters');
        foreach ($project->compute($g, $values) as $i => $made) $this->values[array_keys($values)[$i]] = $made;
    }

    public function converted(string $name, DType $dtype): Tensor|Expression
    {
        if ($this->quantFormat($name) !== null || $this->layout($name) !== null) {   // (frozen: block-quantised and quantised layouts are not trained)
            return parent::converted($name, $dtype);
        }
        $keep = $this->master ?? $dtype;
        if (isset($this->inputs[$name])) {
            if ($this->inputs[$name]->dtype !== $keep) throw new \LogicException("The parameter '$name' is used as {$this->inputs[$name]->dtype->name} and as {$keep->name}: read it in one dtype (cast() its value where another is needed)");
        } else {
            $this->values[$name] = $this->made(new Cast($this->get($name), $keep));
            $this->inputs[$name] = new Input($name, $keep, $this->shape($name));
        }
        return $keep === $dtype ? $this->inputs[$name] : new Cast($this->inputs[$name], $dtype);
    }
}
