<?php
namespace Skein\tokenizers;

/** the tokenizer of a tokenizer.json file, or of a model directory that has one */
function load(string $path): Tokenizer
{
    return new Tokenizer(is_dir($path) ? "$path/tokenizer.json" : $path);
}
