<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\models;

/** The shared settings of a model (CausalLM::config()): one object, shared by the model's copies (withNumerics()) and read by its Generators. */
final class Settings
{
    /** @var array<string, mixed> the keys that are set */
    public array $values = [];
    /** incremented by every change: a Generator applies the settings again when it sees a new version */
    public int $version = 0;
    /** @var ?array<string, array> conclusions of a tuning per target ("backend:name" => ['kernel', 'max_batch', ...]): CausalLM::autoTune(); null: none
     *  read yet (a Generator reads the default cache) */
    public ?array $tuned = null;
}
