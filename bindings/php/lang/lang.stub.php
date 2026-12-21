<?php // SPDX-License-Identifier: MIT OR Apache-2.0

/**
 * @generate-function-entries
 * @generate-legacy-arginfo 80300
 */

namespace Skein\lang;

/**
 * Builds a SkeinLang script into Expressions (libskein's sk_lang_build, round 94): the script's value, a function, is called with $args and the
 * tensors of its result come back as Expressions, named as the script's record names them ("next", "kc"; "a.b" for a nested record). Nothing
 * runs: compute them, differentiate them (grad()), train them (a Parameter given as an argument stays the Parameter the Trainer finds) or add them
 * to a Project as any other Expressions. $args: name => Tensor|Expression (a tensor parameter), or name => [key => Tensor|Expression|Closure]
 * (a record: a checkpoint's tensors by their literal names; a field given as a Closure is called, without arguments, the first time the
 * script reads it, so only the tensors a model reads are made). $source: the script's text (null: read $path); $path also places its `use`s. $options:
 * 'merge_check', 'explain', 'pushdown', 'prune', 'kernels' (booleans; 'kernels' => true: parallel loops over rows and tiles become generated
 * kernels, skeinlang/README.md) and 'policy' => [key => value] as sk_lang_run takes them; 'checks' => false: positions
 * read from data (indices, slots) are used as they are, without run checks or a clamped copy (the caller vouches for them; out of bounds is
 * then undefined), so a backend sees the program's own reads and writes of a slot pool. 'numerics' => 'llama.cpp' | 'auto' | 'mixed': a product
 * whose weight is read from Q8_0, Q4_K, Q5_K or Q6_K blocks reads its activation quantised to Q8_1, as skein-std's model classes do under those
 * numerics (the graph's setting 'numerics' then resolves it per device); 'exact' (the default): as it is.
 *
 * The program's run checks (a position out of bounds, a key written twice) cannot fail inside a graph: they come back under 'checks', each with
 * 'bad' (Bool: must be false everywhere), 'value' (Int64: the value its message names at the first true element), 'message' ("{value}" where
 * that value goes), 'file', 'line' and 'column'. 'notes': the build's diagnostics (warnings; with 'explain' => true, which standard-library
 * calls became libskein's named operations and which loops ran element by element).
 *
 * @return array{outputs: array<string, \Skein\Expression>, checks: list<array{bad: \Skein\Expression, value: \Skein\Expression, message: string, file: string, line: int, column: int}>, notes: list<array>}
 */
function build(string $path, array $args = [], ?string $source = null, array $options = []): array {}

/**
 * The named functions of a SkeinLang file, for generators of typed facades (libskein's sk_lang_signatures, round 94): ['doc' => the file's
 * leading comment, 'functions' => [['name', 'line', 'doc' (the comment lines above it), 'params' => [['name', 'type' (as written, "i64[b, t]";
 * "" none), 'default' => bool]], 'returns' => ['params' => [...]] when its body is a lambda (a model of a config)]]]. $source: the text
 * (null: read $path).
 */
function signatures(string $path, ?string $source = null): array {}
