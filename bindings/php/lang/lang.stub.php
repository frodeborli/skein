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
 * to a Project as any other Expressions. $args: name => Tensor|Expression (a tensor parameter), or name => [key => Tensor|Expression] (a record:
 * a checkpoint's tensors by their literal names). $source: the script's text (null: read $path); $path also places its `use`s. $options:
 * 'merge_check', 'explain', 'pushdown', 'prune' (booleans) and 'policy' => [key => value] as sk_lang_run takes them.
 *
 * The program's run checks (a position out of bounds, a key written twice) cannot fail inside a graph: they come back under 'checks', each with
 * 'bad' (Bool: must be false everywhere), 'value' (Int64: the value its message names at the first true element), 'message' ("{value}" where
 * that value goes), 'file', 'line' and 'column'.
 *
 * @return array{outputs: array<string, \Skein\Expression>, checks: list<array{bad: \Skein\Expression, value: \Skein\Expression, message: string, file: string, line: int, column: int}>}
 */
function build(string $path, array $args = [], ?string $source = null, array $options = []): array {}
