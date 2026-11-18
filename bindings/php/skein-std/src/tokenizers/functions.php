<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\tokenizers;

/** the tokenizer of a tokenizer.json file, of a model directory that has one, or of a GGUF file's metadata */
function load(string $path): Tokenizer
{
    if (is_file($path) && str_ends_with(strtolower($path), '.gguf')) {
        return Tokenizer::fromGguf((new \Skein\gguf\GgufFile($path))->metadata);
    }
    return new Tokenizer(is_dir($path) ? "$path/tokenizer.json" : $path);
}
