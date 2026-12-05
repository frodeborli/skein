<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\chat;

/**
 * A model's chat template (the Jinja template of tokenizer_config.json, chat_template.jinja or a GGUF's tokenizer.chat_template) rendered as
 * transformers' apply_chat_template() renders it: jinja2 with trim_blocks and lstrip_blocks, the loop controls (break, continue), its tojson
 * (json.dumps: ", " and ": " separators, non-ASCII kept), raise_exception() and strftime_now(). Values print as Python's str() prints them
 * (None, True, ['a', 1], {'k': 'v'}). An error of the template (raise_exception(), an undefined value's attribute, a type error) is a
 * TemplateError.
 *
 * The Jinja subset is what chat templates use: {{ }}, {% if/elif/else %}, {% for x[, y] in ... [if ...] %} with loop.* and else, {% set %}
 * (names, namespace attributes, tuples, blocks), {% macro %} (positional and keyword arguments, defaults), {% generation %} (ignored), comments,
 * whitespace control (- and +); expressions with Python's operators, literals (lists, dicts, tuples), slices, attribute and item access, the
 * methods of strings, lists and dicts that templates call, filters (trim, tojson, length, string, default, items, replace, join, upper, lower,
 * first, last, list, map, select, reject, selectattr, rejectattr, sort, dictsort, unique, reverse, sum, min, max, int, float, abs, round,
 * capitalize, title, indent, format, safe, wordcount, batch) and tests (defined, undefined, none, string, number, integer, float, boolean,
 * true, false, mapping, iterable, sequence, callable, odd, even, divisibleby, in, eq/ne/lt/gt..., startingwith). Not: template inheritance,
 * include, import, autoescaping.
 *
 * $vars: values every render sees (bos_token, eos_token: fromModel() sets them from the model's tokenizer); render()'s $vars add to them.
 */
final class Template
{
    private array $nodes;
    /** the time strftime_now() formats (null: now) */
    public ?\DateTimeImmutable $now = null;

    public function __construct(public readonly string $source, private array $vars = [])
    {
        $this->nodes = (new JinjaParser($source))->parse();
    }

    /**
     * The template of a model: a GGUF file (tokenizer.chat_template; $name: one of its named templates, tokenizer.chat_template.<name>), or a
     * model directory (chat_template.jinja, chat_template.json, or tokenizer_config.json's chat_template: a string, or a list of named ones,
     * 'default' unless $name says), with bos_token and eos_token from it.
     */
    public static function fromModel(string $path, ?string $name = null): self
    {
        if (is_file($path) && str_ends_with(strtolower($path), '.gguf')) {
            $md = (new \Skein\gguf\GgufFile($path))->metadata;
            $key = $name === null ? 'tokenizer.chat_template' : "tokenizer.chat_template.$name";
            $src = $md[$key] ?? throw new \RuntimeException("$path has no $key");
            $tok = $md['tokenizer.ggml.tokens'] ?? [];
            $vars = [];
            foreach (['bos' => 'tokenizer.ggml.bos_token_id', 'eos' => 'tokenizer.ggml.eos_token_id'] as $k => $id) if (isset($md[$id], $tok[$md[$id]])) $vars["{$k}_token"] = $tok[$md[$id]];
            return new self($src, $vars);
        }
        $cfg = is_file("$path/tokenizer_config.json") ? json_decode(file_get_contents("$path/tokenizer_config.json"), true) : [];
        $tokenStr = fn($t) => is_array($t) ? ($t['content'] ?? '') : (string)$t;
        $vars = [];
        foreach (['bos_token', 'eos_token', 'unk_token', 'pad_token'] as $k) if (isset($cfg[$k])) $vars[$k] = $tokenStr($cfg[$k]);
        if (is_file("$path/chat_template.jinja") && $name === null) return new self(file_get_contents("$path/chat_template.jinja"), $vars);
        $t = is_file("$path/chat_template.json") ? (json_decode(file_get_contents("$path/chat_template.json"), true)['chat_template'] ?? null) : ($cfg['chat_template'] ?? null);
        if (is_array($t)) {
            $byName = array_column($t, 'template', 'name');
            $t = $byName[$name ?? 'default'] ?? throw new \RuntimeException("$path: no chat template named '" . ($name ?? 'default') . "' (" . implode(', ', array_keys($byName)) . ')');
        }
        if (!is_string($t)) throw new \RuntimeException("$path: no chat template (chat_template.jinja, chat_template.json or tokenizer_config.json's chat_template)");
        return new self($t, $vars);
    }

    /**
     * The prompt of a conversation.
     * @param list<array> $messages ['role' => ..., 'content' => string or a list of parts, 'tool_calls' => ..., 'reasoning_content' => ...]
     * @param ?list<array> $tools JSON schemas of the tools (['type' => 'function', 'function' => ['name' => ..., 'parameters' => ...]])
     * @param array<string, mixed> $vars more variables (enable_thinking, documents, date_string ...)
     */
    public function render(array $messages, ?array $tools = null, bool $addGenerationPrompt = true, array $vars = []): string
    {
        $g = ['messages' => $messages, 'tools' => $tools, 'documents' => null, 'add_generation_prompt' => $addGenerationPrompt] + $vars + $this->vars;
        return (new JinjaRuntime($this->now))->render($this->nodes, array_map([JinjaRuntime::class, 'import'], $g));
    }
}

/** an error of a template: raise_exception(), an undefined value used, a type error */
final class TemplateError extends \RuntimeException {}

/** @internal a Python dict (ordered); PHP arrays that are lists are lists */
final class JDict
{
    public function __construct(public array $items = []) {}
}

/** @internal namespace() */
final class JNamespace
{
    public function __construct(public array $items = []) {}
}

/** @internal an undefined value */
final class JUndefined
{
    public function __construct(public readonly string $name = '') {}
}

/** @internal a callable value (a macro, a builtin, a bound method) */
final class JCallable
{
    public function __construct(public readonly \Closure $fn) {}
}

/** @internal the template's tokens and syntax tree */
final class JinjaParser
{
    private array $toks = [];   // [type, value]: text, var (expression source), stmt (statement source)
    private int $at = 0;

    public function __construct(private readonly string $src) {}

    public function parse(): array
    {
        $this->lex();
        $nodes = $this->block([]);
        if ($this->at < count($this->toks)) throw new TemplateError('Unexpected {% ' . $this->toks[$this->at][1] . ' %}');
        return $nodes;
    }

    /** the template cut into text and tags, with jinja2's whitespace rules (trim_blocks, lstrip_blocks, - and +) applied */
    private function lex(): void
    {
        $s = $this->src;
        $n = strlen($s);
        $i = 0;
        $raw = [];   // [type, value, stripLeft ('-', '+', ''), stripRight]
        while ($i < $n) {
            $j = $i;
            $found = false;
            while (($j = strpos($s, '{', $j)) !== false && $j + 1 < $n) {
                $c = $s[$j + 1];
                if ($c === '{' || $c === '%' || $c === '#') { $found = true; break; }
                $j++;
            }
            if (!$found) { $raw[] = ['text', substr($s, $i)]; break; }
            if ($j > $i) $raw[] = ['text', substr($s, $i, $j - $i)];
            $kind = $s[$j + 1];
            $close = $kind === '{' ? '}}' : ($kind === '%' ? '%}' : '#}');
            $k = $j + 2;
            $left = ($k < $n && ($s[$k] === '-' || $s[$k] === '+')) ? $s[$k++] : '';
            if ($kind === '#') {
                $e = strpos($s, '#}', $k);
                if ($e === false) throw new TemplateError('Unclosed comment');
                $right = $s[$e - 1] === '-' ? '-' : '';
                $raw[] = ['comment', '', $left, $right];
                $i = $e + 2;
                continue;
            }
            // the end of the tag, outside string literals
            $q = null;
            for ($e = $k; $e < $n; $e++) {
                $c = $s[$e];
                if ($q !== null) { if ($c === '\\') $e++; elseif ($c === $q) $q = null; continue; }
                if ($c === '"' || $c === "'") { $q = $c; continue; }
                if (substr_compare($s, $close, $e, 2) === 0) break;
                if (($c === '-' || $c === '+') && $e + 2 < $n && substr_compare($s, $close, $e + 1, 2) === 0) break;
            }
            if ($e >= $n) throw new TemplateError("Unclosed tag at byte $j");
            $right = '';
            if ($s[$e] === '-' || $s[$e] === '+') { $right = $s[$e]; $inner = substr($s, $k, $e - $k); $e++; }
            else $inner = substr($s, $k, $e - $k);
            $raw[] = [$kind === '{' ? 'var' : 'stmt', trim($inner), $left, $right];
            $i = $e + 2;
        }
        // whitespace: '-' strips all whitespace on that side; lstrip_blocks the spaces before a block tag or comment on its own line (not with '+');
        // trim_blocks the first newline after one
        $m = count($raw);
        for ($t = 1; $t < $m; $t++) {   // lstrip_blocks first, on the source's text (the spaces between a line's start and the tag)
            [$type, , $left] = $raw[$t] + [2 => ''];
            if ($type === 'text' || $type === 'var' || $left !== '' || $raw[$t - 1][0] !== 'text') continue;
            $p = $raw[$t - 1][1];
            $nl = strrpos($p, "\n");
            $tail = $nl === false ? $p : substr($p, $nl + 1);
            if (strspn($tail, " \t") === strlen($tail) && ($nl !== false || $t - 1 === 0)) $raw[$t - 1][1] = substr($p, 0, $nl === false ? 0 : $nl + 1);
        }
        for ($t = 0; $t < $m; $t++) {
            if ($raw[$t][0] === 'text') continue;
            [$type, , $left, $right] = $raw[$t];
            if ($left === '-' && $t > 0 && $raw[$t - 1][0] === 'text') $raw[$t - 1][1] = rtrim($raw[$t - 1][1], " \t\n\r\x0B\f");
            if ($t + 1 < $m && $raw[$t + 1][0] === 'text') {
                $q = &$raw[$t + 1][1];
                if ($right === '-') $q = ltrim($q, " \t\n\r\x0B\f");
                elseif ($type !== 'var' && $right !== '+') {
                    if (str_starts_with($q, "\r\n")) $q = substr($q, 2); elseif (str_starts_with($q, "\n")) $q = substr($q, 1);
                }
                unset($q);
            }
        }
        foreach ($raw as $r) if ($r[0] !== 'comment' && !($r[0] === 'text' && $r[1] === '')) $this->toks[] = [$r[0], $r[1]];
    }

    /** nodes until a statement whose keyword is in $ends (left unconsumed) */
    private function block(array $ends): array
    {
        $out = [];
        while ($this->at < count($this->toks)) {
            [$type, $v] = $this->toks[$this->at];
            if ($type === 'text') { $out[] = ['text', $v]; $this->at++; continue; }
            if ($type === 'var') { $out[] = ['print', (new JinjaExpr($v))->whole()]; $this->at++; continue; }
            $kw = preg_match('/^([a-z_]+)/', $v, $m) ? $m[1] : '';
            if (in_array($kw, $ends, true)) return $out;
            $this->at++;
            $rest = trim(substr($v, strlen($kw)));
            switch ($kw) {
                case 'if':
                    $branches = [[(new JinjaExpr($rest))->whole(), $this->block(['elif', 'else', 'endif'])]];
                    $else = [];
                    while (true) {
                        [, $sv] = $this->toks[$this->at] ?? throw new TemplateError('{% if %} without {% endif %}');
                        $this->at++;
                        if (str_starts_with($sv, 'elif')) { $branches[] = [(new JinjaExpr(trim(substr($sv, 4))))->whole(), $this->block(['elif', 'else', 'endif'])]; continue; }
                        if (str_starts_with($sv, 'else')) { $else = $this->block(['endif']); $this->at++; }
                        break;
                    }
                    $out[] = ['if', $branches, $else];
                    break;
                case 'for':
                    if (!preg_match('/^(.+?)\s+in\s+(.+)$/s', $rest, $m)) throw new TemplateError("Bad {% for $rest %}");
                    $targets = array_map('trim', explode(',', trim($m[1], '() ')));
                    $e = new JinjaExpr($m[2]);
                    $iter = $e->expr(false);
                    $cond = $e->accept('name', 'if') ? $e->expr() : null;
                    $e->end();
                    $body = $this->block(['else', 'endfor']);
                    $else = [];
                    if (str_starts_with($this->toks[$this->at][1] ?? '', 'else')) { $this->at++; $else = $this->block(['endfor']); }
                    $this->at++;
                    $out[] = ['for', $targets, $iter, $cond, $body, $else];
                    break;
                case 'set':
                    if (preg_match('/^([A-Za-z_][\w.]*(?:\s*,\s*[A-Za-z_]\w*)*)\s*=(?!=)(.*)$/s', $rest, $m)) {
                        $out[] = ['set', array_map('trim', explode(',', $m[1])), (new JinjaExpr($m[2]))->whole()];
                    } else {   // a block set
                        $name = trim($rest);
                        $body = $this->block(['endset']);
                        $this->at++;
                        $out[] = ['setblock', $name, $body];
                    }
                    break;
                case 'macro':
                    if (!preg_match('/^(\w+)\s*\((.*)\)\s*$/s', $rest, $m)) throw new TemplateError("Bad {% macro $rest %}");
                    $params = [];
                    if (trim($m[2]) !== '') {
                        $e = new JinjaExpr($m[2]);
                        do {
                            $p = $e->need('name')[1];
                            $params[] = [$p, $e->accept('op', '=') ? $e->expr() : null];
                        } while ($e->accept('op', ','));
                        $e->end();
                    }
                    $body = $this->block(['endmacro']);
                    $this->at++;
                    $out[] = ['macro', $m[1], $params, $body];
                    break;
                case 'generation':   // (transformers' assistant mask marker: its content as it is)
                    $out[] = ['group', $this->block(['endgeneration'])];
                    $this->at++;
                    break;
                case 'break': case 'continue':
                    $out[] = [$kw];
                    break;
                case 'do':
                    $out[] = ['do', (new JinjaExpr($rest))->whole()];
                    break;
                default:
                    throw new TemplateError("Unsupported tag {% $v %}");
            }
        }
        if ($ends) throw new TemplateError('Missing {% ' . $ends[count($ends) - 1] . ' %}');
        return $out;
    }
}

/** @internal an expression's tokens and its tree: [kind, ...] arrays */
final class JinjaExpr
{
    private array $t = [];
    private int $i = 0;

    public function __construct(string $src)
    {
        $re = '/\s*(?:(?<num>\d+\.\d*(?:[eE][-+]?\d+)?|\d+(?:[eE][-+]?\d+)?)|(?<str>"(?:[^"\\\\]|\\\\.)*"|\'(?:[^\'\\\\]|\\\\.)*\')|(?<name>[A-Za-z_]\w*)|(?<op>\/\/|\*\*|==|!=|<=|>=|[-+*\/%~<>=()\[\]{}.,:|?!]))/As';
        $n = strlen($src);
        $at = 0;
        while ($at < $n) {
            if (strspn($src, " \t\n\r\x0B\f", $at) === $n - $at) break;
            if (!preg_match($re, $src, $m, 0, $at)) throw new TemplateError('Cannot read the expression at: ' . substr($src, $at, 40));
            $at += strlen($m[0]);
            if (($m['num'] ?? '') !== '') $this->t[] = ['num', str_contains($m['num'], '.') || stripos($m['num'], 'e') !== false ? (float)$m['num'] : (int)$m['num']];
            elseif (($m['str'] ?? '') !== '') $this->t[] = ['str', self::unquote($m['str'])];
            elseif (($m['name'] ?? '') !== '') $this->t[] = ['name', $m['name']];
            else $this->t[] = ['op', $m['op']];
        }
    }

    private static function unquote(string $s): string
    {
        $b = substr($s, 1, -1);
        return preg_replace_callback('/\\\\(u[0-9a-fA-F]{4}|x[0-9a-fA-F]{2}|.)/s', function ($m) {
            $c = $m[1];
            if ($c[0] === 'u' && strlen($c) === 5) return mb_chr(hexdec(substr($c, 1)), 'UTF-8');
            if ($c[0] === 'x' && strlen($c) === 3) return mb_chr(hexdec(substr($c, 1)), 'UTF-8');
            return ['n' => "\n", 't' => "\t", 'r' => "\r", '0' => "\0", '\\' => '\\', "'" => "'", '"' => '"', 'b' => "\x08", 'f' => "\f"][$c] ?? '\\' . $c;
        }, $b);
    }

    public function whole(): array
    {
        $e = $this->expr();
        $this->end();
        return $e;
    }

    public function end(): void
    {
        if ($this->i < count($this->t)) throw new TemplateError('Unexpected ' . json_encode($this->t[$this->i][1]) . ' in an expression');
    }

    private function peek(int $o = 0): ?array { return $this->t[$this->i + $o] ?? null; }

    public function accept(string $type, ?string $v = null): ?array
    {
        $p = $this->peek();
        if ($p !== null && $p[0] === $type && ($v === null || $p[1] === $v)) { $this->i++; return $p; }
        return null;
    }

    public function need(string $type, ?string $v = null): array
    {
        return $this->accept($type, $v) ?? throw new TemplateError("Expected $type " . ($v ?? '') . ', found ' . json_encode($this->peek()[1] ?? 'the end'));
    }

    /** a full expression; $ternary false: without "if ... else" (a for's iterable, which an "if" filter may follow) */
    public function expr(bool $ternary = true): array
    {
        $e = $this->or();
        if ($ternary && $this->accept('name', 'if')) {
            $c = $this->or();
            $else = $this->accept('name', 'else') ? $this->expr() : ['undef', ''];
            return ['cond', $c, $e, $else];
        }
        return $e;
    }

    private function or(): array { $e = $this->and(); while ($this->accept('name', 'or')) $e = ['or', $e, $this->and()]; return $e; }
    private function and(): array { $e = $this->not(); while ($this->accept('name', 'and')) $e = ['and', $e, $this->not()]; return $e; }
    private function not(): array { return $this->accept('name', 'not') ? ['not', $this->not()] : $this->compare(); }

    private function compare(): array
    {
        $e = $this->add();
        $chained = false;   // (a comparison of this loop: one in parentheses is an operand)
        while (true) {
            $p = $this->peek();
            if ($p && $p[0] === 'op' && in_array($p[1], ['==', '!=', '<', '>', '<=', '>='], true)) {   // (chained as Python's: a < b < c is a < b and b < c)
                $this->i++;
                $r = $this->add();
                $e = $chained ? ['chain', $e, $p[1], $r] : ['cmp', $p[1], $e, $r];
                $chained = true;
                continue;
            }
            if ($p && $p[0] === 'name' && $p[1] === 'in') { $this->i++; $e = ['in', $e, $this->add()]; continue; }
            if ($p && $p[0] === 'name' && $p[1] === 'not' && ($this->peek(1)[1] ?? null) === 'in') { $this->i += 2; $e = ['not', ['in', $e, $this->add()]]; continue; }
            return $e;
        }
    }

    private function add(): array
    {
        $e = $this->concat();
        while (($p = $this->peek()) && $p[0] === 'op' && ($p[1] === '+' || $p[1] === '-')) { $this->i++; $e = ['bin', $p[1], $e, $this->concat()]; }
        return $e;
    }

    private function concat(): array
    {
        $e = $this->mul();
        while ($this->accept('op', '~')) $e = ['bin', '~', $e, $this->mul()];
        return $e;
    }

    private function mul(): array
    {
        $e = $this->pow();
        while (($p = $this->peek()) && $p[0] === 'op' && in_array($p[1], ['*', '/', '//', '%'], true)) { $this->i++; $e = ['bin', $p[1], $e, $this->pow()]; }
        return $e;
    }

    private function pow(): array
    {
        $e = $this->unary();
        while ($this->accept('op', '**')) $e = ['bin', '**', $e, $this->unary()];
        return $e;
    }

    private function unary(): array
    {
        if ($this->accept('op', '-')) return $this->filters(['neg', $this->unary()]);
        if ($this->accept('op', '+')) return $this->unary();
        return $this->filters($this->postfix($this->primary()));
    }

    /** filters (| name(args)) and tests (is [not] name(args)) */
    private function filters(array $e): array
    {
        while (true) {
            if ($this->accept('op', '|')) {
                $name = $this->need('name')[1];
                [$args, $kw] = $this->peek() && $this->peek()[1] === '(' && $this->peek()[0] === 'op' ? $this->args() : [[], []];
                $e = ['filter', $name, $e, $args, $kw];
                continue;
            }
            if ($this->accept('name', 'is')) {
                $neg = (bool)$this->accept('name', 'not');
                $nt = $this->accept('name') ?? $this->need('op');
                $name = $nt[1];
                $args = [];
                if ($this->peek() && $this->peek() === ['op', '(']) [$args] = $this->args();
                elseif (($q = $this->peek()) && (in_array($q[0], ['num', 'str'], true) || ($q[0] === 'op' && in_array($q[1], ['[', '{'], true))
                    || ($q[0] === 'name' && !in_array($q[1], ['and', 'or', 'not', 'if', 'else', 'in', 'is'], true)))) $args = [$this->postfix($this->primary())];   // (is divisibleby 3, is in [1], is sameas x)
                $e = ['test', $name, $e, $args, $neg];
                continue;
            }
            return $e;
        }
    }

    private function postfix(array $e): array
    {
        while (true) {
            if ($this->accept('op', '.')) {
                $e = ['attr', $e, $this->accept('name')[1] ?? (string)$this->need('num')[1]];
            } elseif ($this->peek() === ['op', '[']) {
                $this->i++;
                $parts = [null, null, null];
                $slice = false;
                $k = 0;
                while (!$this->accept('op', ']')) {
                    if ($this->accept('op', ':')) { $slice = true; $k++; continue; }
                    $parts[$k] = $this->expr();
                }
                $e = $slice ? ['slice', $e, ...$parts] : ['item', $e, $parts[0]];
            } elseif ($this->peek() === ['op', '(']) {
                [$args, $kw] = $this->args();
                $e = ['call', $e, $args, $kw];
            } else {
                return $e;
            }
        }
    }

    /** (a, b, k=v): positional and keyword arguments */
    private function args(): array
    {
        $this->need('op', '(');
        $args = $kw = [];
        while (!$this->accept('op', ')')) {
            if ($this->peek()[0] === 'name' && ($this->peek(1) ?? null) === ['op', '=']) {
                $k = $this->need('name')[1]; $this->i++;
                $kw[$k] = $this->expr();
            } else {
                $args[] = $this->expr();
            }
            if (!$this->accept('op', ',')) { $this->need('op', ')'); break; }
        }
        return [$args, $kw];
    }

    private function primary(): array
    {
        $p = $this->peek() ?? throw new TemplateError('An expression ends too early');
        $this->i++;
        if ($p[0] === 'num' || $p[0] === 'str') {
            $v = $p[1];
            if ($p[0] === 'str') while (($q = $this->peek()) && $q[0] === 'str') { $v .= $q[1]; $this->i++; }   // ("a" "b": one string)
            return ['lit', $v];
        }
        if ($p[0] === 'name') {
            return match ($p[1]) {
                'true', 'True' => ['lit', true], 'false', 'False' => ['lit', false], 'none', 'None' => ['lit', null],
                default => ['var', $p[1]],
            };
        }
        if ($p[1] === '(') {
            if ($this->accept('op', ')')) return ['list', []];
            $e = $this->expr();
            if ($this->accept('op', ',')) {   // a tuple
                $items = [$e];
                while (!$this->accept('op', ')')) { $items[] = $this->expr(); if (!$this->accept('op', ',')) { $this->need('op', ')'); break; } }
                return ['list', $items];
            }
            $this->need('op', ')');
            return $e;
        }
        if ($p[1] === '[') {
            $items = [];
            while (!$this->accept('op', ']')) { $items[] = $this->expr(); if (!$this->accept('op', ',')) { $this->need('op', ']'); break; } }
            return ['list', $items];
        }
        if ($p[1] === '{') {
            $pairs = [];
            while (!$this->accept('op', '}')) {
                $k = $this->expr(); $this->need('op', ':'); $pairs[] = [$k, $this->expr()];
                if (!$this->accept('op', ',')) { $this->need('op', '}'); break; }
            }
            return ['dict', $pairs];
        }
        throw new TemplateError("Unexpected '{$p[1]}' in an expression");
    }
}

/** @internal renders a tree */
final class JinjaRuntime
{
    private array $scopes = [];
    private ?string $ctl = null;   // 'break' or 'continue' while unwinding a loop body

    public function __construct(private readonly ?\DateTimeImmutable $now) {}

    /** a PHP value as a template value: arrays that are not lists (and objects) become dicts, recursively */
    public static function import(mixed $v): mixed
    {
        if ($v instanceof JDict || $v instanceof JNamespace || $v instanceof JUndefined || $v instanceof JCallable) return $v;
        if ($v instanceof \JsonSerializable) $v = $v->jsonSerialize();
        if (is_object($v)) $v = get_object_vars($v) ?: new JDict();
        if ($v instanceof JDict) return $v;
        if (is_array($v)) {
            if (array_is_list($v)) return array_map([self::class, 'import'], $v);
            $d = [];
            foreach ($v as $k => $x) $d[(string)$k] = self::import($x);
            return new JDict($d);
        }
        return $v;
    }

    public function render(array $nodes, array $globals): string
    {
        $globals += [
            'raise_exception' => new JCallable(fn($msg = '') => throw new TemplateError((string)$msg)),
            'namespace' => new JCallable(fn(...$kw) => new JNamespace(array_filter($kw, 'is_string', ARRAY_FILTER_USE_KEY))),
            'range' => new JCallable(function ($a, $b = null, $c = 1) { if ($b === null) [$a, $b] = [0, $a]; $r = []; for ($i = $a; $c > 0 ? $i < $b : $i > $b; $i += $c) $r[] = $i; return $r; }),
            'strftime_now' => new JCallable(fn($f) => self::strftime((string)$f, $this->now ?? new \DateTimeImmutable())),
            'dict' => new JCallable(fn(...$kw) => new JDict(array_filter($kw, 'is_string', ARRAY_FILTER_USE_KEY))),
        ];
        $this->scopes = [$globals];
        return $this->nodes($nodes);
    }

    private function nodes(array $nodes): string
    {
        $out = '';
        foreach ($nodes as $n) {
            $out .= $this->node($n);
            if ($this->ctl !== null) break;
        }
        return $out;
    }

    private function lookup(string $name): mixed
    {
        for ($i = count($this->scopes) - 1; $i >= 0; $i--) if (array_key_exists($name, $this->scopes[$i])) return $this->scopes[$i][$name];
        return new JUndefined($name);
    }

    private function assign(string $name, mixed $v): void
    {
        $this->scopes[count($this->scopes) - 1][$name] = $v;
    }

    private function node(array $n): string
    {
        switch ($n[0]) {
            case 'text': return $n[1];
            case 'print': return self::str($this->eval($n[1]));
            case 'group': return $this->nodes($n[1]);
            case 'if':
                foreach ($n[1] as [$c, $body]) if (self::truthy($this->eval($c))) return $this->nodes($body);
                return $this->nodes($n[2]);
            case 'for': return $this->loop($n);
            case 'set':
                $v = $this->eval($n[2]);
                if (count($n[1]) > 1) {
                    $vals = self::iterable($v);
                    if (count($vals) !== count($n[1])) throw new TemplateError('Cannot unpack ' . count($vals) . ' values into ' . count($n[1]));
                    foreach ($n[1] as $k => $name) $this->assign($name, $vals[$k]);
                } elseif (str_contains($n[1][0], '.')) {
                    [$obj, $attr] = explode('.', $n[1][0], 2);
                    $ns = $this->lookup($obj);
                    if (!$ns instanceof JNamespace) throw new TemplateError("Cannot set an attribute of $obj (not a namespace())");
                    $ns->items[$attr] = $v;
                } else {
                    $this->assign($n[1][0], $v);
                }
                return '';
            case 'setblock':
                $this->assign($n[1], $this->nodes($n[2]));
                return '';
            case 'macro':
                $this->assign($n[1], $this->macro($n[2], $n[3]));
                return '';
            case 'break': case 'continue':
                $this->ctl = $n[0];
                return '';
            case 'do':
                $this->eval($n[1]);
                return '';
        }
        throw new TemplateError('Unknown node ' . $n[0]);
    }

    private function macro(array $params, array $body): JCallable
    {
        $defScopes = $this->scopes;   // (a macro sees the scopes where it was defined)
        return new JCallable(function (...$args) use ($params, $body, $defScopes) {
            $local = [];
            $pos = array_values(array_filter($args, 'is_int', ARRAY_FILTER_USE_KEY));
            foreach ($params as $k => [$name, $default]) {
                if (array_key_exists($k, $pos)) $local[$name] = $pos[$k];
                elseif (array_key_exists($name, $args)) $local[$name] = $args[$name];
                else $local[$name] = $default === null ? new JUndefined($name) : $this->eval($default);
            }
            $saved = $this->scopes;
            $this->scopes = [$this->scopes[0], ...array_slice($defScopes, 1), $local];   // (the top level as it is now: macros defined later, top-level sets)
            try { return $this->nodes($body); } finally { $this->scopes = $saved; }
        });
    }

    private function loop(array $n): string
    {
        [, $targets, $iterE, $cond, $body, $else] = $n;
        $items = self::iterable($this->eval($iterE), true);
        $this->scopes[] = [];
        try {
            if ($cond !== null) {   // (the loop filter: loop.* counts the items it keeps)
                $kept = [];
                foreach ($items as $it) { $this->bind($targets, $it); if (self::truthy($this->eval($cond))) $kept[] = $it; }
                $items = $kept;
            }
            $out = '';
            $len = count($items);
            foreach ($items as $k => $it) {
                $this->scopes[count($this->scopes) - 1] = [];
                $this->bind($targets, $it);
                $this->assign('loop', new JDict(['index0' => $k, 'index' => $k + 1, 'revindex' => $len - $k, 'revindex0' => $len - $k - 1, 'first' => $k === 0,
                    'last' => $k === $len - 1, 'length' => $len, 'previtem' => $k > 0 ? $items[$k - 1] : new JUndefined('previtem'),
                    'nextitem' => $k < $len - 1 ? $items[$k + 1] : new JUndefined('nextitem'),
                    'cycle' => new JCallable(fn(...$a) => $a[$k % count($a)])]));
                $out .= $this->nodes($body);
                $c = $this->ctl;
                $this->ctl = null;
                if ($c === 'break') break;
            }
            if ($len === 0) $out .= $this->nodes($else);
            return $out;
        } finally {
            array_pop($this->scopes);
        }
    }

    private function bind(array $targets, mixed $it): void
    {
        if (count($targets) === 1) { $this->assign($targets[0], $it); return; }
        $vals = self::iterable($it);
        foreach ($targets as $k => $t) $this->assign($t, $vals[$k] ?? new JUndefined($t));
    }

    /** the items a loop goes over: a list's, a dict's keys, a string's characters */
    private static function iterable(mixed $v, bool $undefinedEmpty = false): array
    {
        if (is_array($v)) return $v;
        if ($v instanceof JDict) return array_map('strval', array_keys($v->items));
        if (is_string($v)) return mb_str_split($v);
        if ($v instanceof JUndefined && $undefinedEmpty) return [];
        if ($v === null && $undefinedEmpty) throw new TemplateError("'NoneType' object is not iterable");
        throw new TemplateError(self::typeName($v) . ' is not iterable');
    }

    private function eval(array $e): mixed
    {
        switch ($e[0]) {
            case 'lit': return $e[1];
            case 'undef': return new JUndefined($e[1]);
            case 'var': return $this->lookup($e[1]);
            case 'list': return array_map(fn($x) => $this->eval($x), $e[1]);
            case 'dict':
                $d = [];
                foreach ($e[1] as [$k, $v]) $d[self::key($this->eval($k))] = $this->eval($v);
                return new JDict($d);
            case 'cond': return self::truthy($this->eval($e[1])) ? $this->eval($e[2]) : $this->eval($e[3]);
            case 'or': $a = $this->eval($e[1]); return self::truthy($a) ? $a : $this->eval($e[2]);
            case 'and': $a = $this->eval($e[1]); return !self::truthy($a) ? $a : $this->eval($e[2]);
            case 'not': return !self::truthy($this->eval($e[1]));
            case 'neg': $v = $this->eval($e[1]); self::num($v, '-'); return -$v;
            case 'cmp': return self::compare($e[1], $this->eval($e[2]), $this->eval($e[3]));
            case 'chain':   // [chain, left comparison, op, right]: the left one true, and its right operand op the new one
                if (!$this->eval($e[1])) return false;
                return self::compare($e[2], $this->eval($e[1][0] === 'cmp' ? $e[1][3] : $e[1][3]), $this->eval($e[3]));
            case 'in': return self::contains($this->eval($e[2]), $this->eval($e[1]));
            case 'bin': return self::binary($e[1], $this->eval($e[2]), $this->eval($e[3]));
            case 'attr': return $this->attr($this->eval($e[1]), $e[2]);
            case 'item': return $this->item($this->eval($e[1]), $this->eval($e[2]));
            case 'slice': return self::slice($this->eval($e[1]), $e[2] ? $this->eval($e[2]) : null, $e[3] ? $this->eval($e[3]) : null, $e[4] ? $this->eval($e[4]) : null);
            case 'call':
                $f = $this->eval($e[1]);
                if (!$f instanceof JCallable) throw new TemplateError(($e[1][0] === 'var' ? "'{$e[1][1]}'" : 'the value') . ' is ' . ($f instanceof JUndefined ? 'undefined' : 'not callable'));
                $args = array_map(fn($x) => $this->eval($x), $e[2]);
                foreach ($e[3] as $k => $x) $args[$k] = $this->eval($x);
                return ($f->fn)(...$args);
            case 'filter':
                $args = array_map(fn($x) => $this->eval($x), $e[3]);
                $kw = array_map(fn($x) => $this->eval($x), $e[4]);
                return $this->filter($e[1], $this->eval($e[2]), $args, $kw);
            case 'test':
                $r = $this->test($e[1], $this->eval($e[2]), array_map(fn($x) => $this->eval($x), $e[3]));
                return $e[4] ? !$r : $r;
        }
        throw new TemplateError('Unknown expression ' . $e[0]);
    }

    private static function key(mixed $k): string
    {
        if (is_string($k)) return $k;
        if (is_int($k) || is_float($k) || is_bool($k) || $k === null) return self::str($k);
        throw new TemplateError('Unhashable key ' . self::typeName($k));
    }

    private function attr(mixed $o, string $name): mixed
    {
        if ($o instanceof JUndefined) throw new TemplateError("'" . ($o->name ?: 'value') . "' is undefined (its attribute '$name')");
        if ($o instanceof JDict) {
            if (array_key_exists($name, $o->items)) return $o->items[$name];
            return $this->method($o, $name) ?? new JUndefined($name);
        }
        if ($o instanceof JNamespace) return array_key_exists($name, $o->items) ? $o->items[$name] : new JUndefined($name);
        if (is_array($o) && preg_match('/^\d+$/', $name)) return $o[(int)$name] ?? new JUndefined($name);
        return $this->method($o, $name) ?? new JUndefined($name);
    }

    private function item(mixed $o, mixed $k): mixed
    {
        if ($o instanceof JUndefined) throw new TemplateError("'" . ($o->name ?: 'value') . "' is undefined (its item " . self::repr($k) . ')');
        if ($o instanceof JDict) {
            $key = is_string($k) ? $k : self::key($k);
            return array_key_exists($key, $o->items) ? $o->items[$key] : new JUndefined(is_string($k) ? $k : '');
        }
        if ($o instanceof JNamespace) return $o->items[(string)$k] ?? new JUndefined((string)$k);
        if (is_array($o) || is_string($o)) {
            if (is_string($k)) return $this->attr($o, $k);
            if (!is_int($k) && !is_bool($k)) throw new TemplateError('Indices must be integers, not ' . self::typeName($k));
            $n = is_array($o) ? count($o) : mb_strlen($o);
            $i = $k < 0 ? $n + $k : (int)$k;
            if ($i < 0 || $i >= $n) return new JUndefined('');
            return is_array($o) ? $o[$i] : mb_substr($o, $i, 1);
        }
        if ($o === null) throw new TemplateError("'NoneType' object is not subscriptable");
        return new JUndefined('');
    }

    /** Python's slicing of a list or string */
    private static function slice(mixed $o, mixed $a, mixed $b, mixed $step): mixed
    {
        $isStr = is_string($o);
        $items = $isStr ? mb_str_split($o) : (is_array($o) ? $o : throw new TemplateError('Cannot slice ' . self::typeName($o)));
        $n = count($items);
        $step = $step ?? 1;
        if ($step == 0) throw new TemplateError('slice step cannot be zero');
        $norm = function ($v, $def) use ($n, $step) {
            if ($v === null) return $def;
            $v = (int)$v;
            if ($v < 0) $v += $n;
            return $step > 0 ? max(0, min($n, $v)) : max(-1, min($n - 1, $v));
        };
        $start = $norm($a, $step > 0 ? 0 : $n - 1);
        $stop = $norm($b, $step > 0 ? $n : -1);
        $r = [];
        for ($i = $start; $step > 0 ? $i < $stop : $i > $stop; $i += $step) $r[] = $items[$i];
        return $isStr ? implode('', $r) : $r;
    }

    /** the bound methods of strings, dicts and lists that templates call */
    private function method(mixed $o, string $name): ?JCallable
    {
        if (is_string($o)) {
            return match ($name) {
                'startswith' => new JCallable(fn($p) => self::anyOf($p, fn($x) => str_starts_with($o, (string)$x))),
                'endswith' => new JCallable(fn($p) => self::anyOf($p, fn($x) => str_ends_with($o, (string)$x))),
                'strip' => new JCallable(fn($c = null) => self::strip($o, $c, 3)),
                'lstrip' => new JCallable(fn($c = null) => self::strip($o, $c, 1)),
                'rstrip' => new JCallable(fn($c = null) => self::strip($o, $c, 2)),
                'split' => new JCallable(fn($sep = null, $max = -1) => self::split($o, $sep, (int)$max)),
                'rsplit' => new JCallable(fn($sep = null, $max = -1) => self::rsplit($o, $sep, (int)$max)),
                'splitlines' => new JCallable(fn() => preg_split('/\r\n|\r|\n/', rtrim($o, "\r\n")) ?: []),
                'upper' => new JCallable(fn() => mb_strtoupper($o)),
                'lower' => new JCallable(fn() => mb_strtolower($o)),
                'title' => new JCallable(fn() => mb_convert_case($o, MB_CASE_TITLE)),
                'capitalize' => new JCallable(fn() => mb_strtoupper(mb_substr($o, 0, 1)) . mb_strtolower(mb_substr($o, 1))),
                'replace' => new JCallable(fn($a, $b, $count = -1) => $count < 0 ? str_replace((string)$a, (string)$b, $o) : self::replaceN($o, (string)$a, (string)$b, (int)$count)),
                'find' => new JCallable(fn($s) => ($p = mb_strpos($o, (string)$s)) === false ? -1 : $p),
                'count' => new JCallable(fn($s) => substr_count($o, (string)$s)),
                'join' => new JCallable(fn($items) => implode($o, array_map([self::class, 'str'], self::iterable($items)))),
                'format' => new JCallable(fn(...$a) => self::pyformat($o, $a)),
                'isdigit' => new JCallable(fn() => preg_match('/^\d+$/', $o) === 1),
                default => null,
            };
        }
        if ($o instanceof JDict) {
            return match ($name) {
                'get' => new JCallable(fn($k, $d = null) => array_key_exists(self::key($k), $o->items) ? $o->items[self::key($k)] : $d),
                'items' => new JCallable(fn() => array_map(null, array_map('strval', array_keys($o->items)), array_values($o->items))),
                'keys' => new JCallable(fn() => array_map('strval', array_keys($o->items))),
                'values' => new JCallable(fn() => array_values($o->items)),
                default => null,
            };
        }
        if (is_array($o)) {
            return match ($name) {
                'index' => new JCallable(function ($x) use ($o) { foreach ($o as $i => $v) if (self::eq($v, $x)) return $i; throw new TemplateError('not in list'); }),
                'count' => new JCallable(fn($x) => count(array_filter($o, fn($v) => self::eq($v, $x)))),
                default => null,
            };
        }
        return null;
    }

    private static function anyOf(mixed $p, \Closure $f): bool
    {
        foreach (is_array($p) ? $p : [$p] as $x) if ($f($x)) return true;
        return false;
    }

    private static function strip(string $s, ?string $chars, int $sides): string
    {
        if ($chars === null) {
            $ws = '\s\x{85}\x{a0}\x{1680}\x{2000}-\x{200a}\x{2028}\x{2029}\x{202f}\x{205f}\x{3000}';
            if ($sides & 1) $s = preg_replace("/^[$ws]+/u", '', $s);
            if ($sides & 2) $s = preg_replace("/[$ws]+\$/u", '', $s);
            return $s;
        }
        $cs = preg_quote($chars, '/');
        if ($sides & 1) $s = preg_replace("/^[$cs]+/u", '', $s);
        if ($sides & 2) $s = preg_replace("/[$cs]+\$/u", '', $s);
        return $s;
    }

    private static function split(string $s, ?string $sep, int $max): array
    {
        if ($sep === null) {
            $s = self::strip($s, null, 1);
            if ($s === '') return [];
            return $max < 0 ? preg_split('/\s+/u', self::strip($s, null, 2)) : preg_split('/\s+/u', $s, $max + 1);
        }
        if ($sep === '') throw new TemplateError('empty separator');
        return $max < 0 ? explode($sep, $s) : explode($sep, $s, $max + 1);
    }

    private static function rsplit(string $s, ?string $sep, int $max): array
    {
        if ($max < 0 || $sep === null) return self::split($s, $sep, $max);
        $parts = explode($sep, $s);
        if (count($parts) <= $max + 1) return $parts;
        $head = implode($sep, array_slice($parts, 0, count($parts) - $max));
        return [$head, ...array_slice($parts, count($parts) - $max)];
    }

    private static function replaceN(string $s, string $a, string $b, int $n): string
    {
        if ($a === '') return $s;
        $out = '';
        while ($n-- > 0 && ($p = strpos($s, $a)) !== false) { $out .= substr($s, 0, $p) . $b; $s = substr($s, $p + strlen($a)); }
        return $out . $s;
    }

    private static function pyformat(string $f, array $a): string
    {
        $i = 0;
        return preg_replace_callback('/\{(\w*)\}/', function ($m) use ($a, &$i) { $k = $m[1] === '' ? $i++ : (preg_match('/^\d+$/', $m[1]) ? (int)$m[1] : $m[1]); return self::str($a[$k] ?? ''); }, $f);
    }

    public static function truthy(mixed $v): bool
    {
        if ($v instanceof JUndefined) return false;
        if ($v instanceof JDict) return $v->items !== [];
        if ($v instanceof JNamespace || $v instanceof JCallable) return true;
        if (is_array($v)) return $v !== [];
        if (is_string($v)) return $v !== '';
        if (is_float($v)) return $v != 0.0;
        return (bool)$v;
    }

    private static function num(mixed $v, string $op): void
    {
        if (!is_int($v) && !is_float($v) && !is_bool($v)) throw new TemplateError("Unsupported operand type for $op: " . self::typeName($v));
    }

    private static function binary(string $op, mixed $a, mixed $b): mixed
    {
        if ($op === '~') return self::str($a) . self::str($b);
        if ($op === '+') {
            if (is_string($a) && is_string($b)) return $a . $b;
            if (is_array($a) && is_array($b)) return [...$a, ...$b];
            if ($a instanceof JUndefined || $b instanceof JUndefined) throw new TemplateError('An undefined value in +');
            if (is_string($a) || is_string($b)) throw new TemplateError('can only concatenate str (not "' . self::typeName(is_string($a) ? $b : $a) . '") to str');
        }
        if ($op === '*' && (is_string($a) || is_array($a)) && is_int($b)) return is_string($a) ? str_repeat($a, max(0, $b)) : array_merge(...array_fill(0, max(0, $b), $a) ?: [[]]);
        if ($op === '%' && is_string($a)) return self::percent($a, is_array($b) ? $b : [$b]);
        self::num($a, $op); self::num($b, $op);
        return match ($op) {
            '+' => $a + $b, '-' => $a - $b, '*' => $a * $b,
            '/' => $b == 0 ? throw new TemplateError('division by zero') : $a / $b + 0.0,
            '//' => $b == 0 ? throw new TemplateError('division by zero') : (is_int($a) && is_int($b) ? intdiv($a - (($a % $b + $b) % $b), $b) : floor($a / $b)),
            '%' => $b == 0 ? throw new TemplateError('modulo by zero') : (is_int($a) && is_int($b) ? (($a % $b) + $b) % $b : fmod(fmod($a, $b) + $b, $b)),
            '**' => $a ** $b,
        };
    }

    /** "%s" % x (the %s and %d forms) */
    private static function percent(string $f, array $a): string
    {
        $i = 0;
        return preg_replace_callback('/%([sdr%])/', function ($m) use ($a, &$i) { return $m[1] === '%' ? '%' : ($m[1] === 'r' ? self::repr($a[$i++] ?? '') : self::str($a[$i++] ?? '')); }, $f);
    }

    public static function eq(mixed $a, mixed $b): bool
    {
        if ($a instanceof JUndefined || $b instanceof JUndefined) return $a instanceof JUndefined && $b instanceof JUndefined;
        $na = is_int($a) || is_float($a) || is_bool($a);
        $nb = is_int($b) || is_float($b) || is_bool($b);
        if ($na && $nb) return $a == $b;
        if ($a instanceof JDict && $b instanceof JDict) {
            if (count($a->items) !== count($b->items)) return false;
            foreach ($a->items as $k => $v) if (!array_key_exists($k, $b->items) || !self::eq($v, $b->items[$k])) return false;
            return true;
        }
        if (is_array($a) && is_array($b)) {
            if (count($a) !== count($b)) return false;
            foreach ($a as $k => $v) if (!self::eq($v, $b[$k])) return false;
            return true;
        }
        return $a === $b;
    }

    private static function compare(string $op, mixed $a, mixed $b): bool
    {
        if ($op === '==') return self::eq($a, $b);
        if ($op === '!=') return !self::eq($a, $b);
        $ok = ((is_int($a) || is_float($a) || is_bool($a)) && (is_int($b) || is_float($b) || is_bool($b))) || (is_string($a) && is_string($b)) || (is_array($a) && is_array($b));
        if (!$ok) throw new TemplateError("'$op' not supported between " . self::typeName($a) . ' and ' . self::typeName($b));
        $c = is_string($a) ? strcmp($a, $b) : ($a <=> $b);
        return match ($op) { '<' => $c < 0, '>' => $c > 0, '<=' => $c <= 0, '>=' => $c >= 0 };
    }

    private static function contains(mixed $hay, mixed $needle): bool
    {
        if (is_string($hay)) {
            if (!is_string($needle)) throw new TemplateError("'in <string>' requires string as left operand, not " . self::typeName($needle));
            return str_contains($hay, $needle);
        }
        if ($hay instanceof JDict) return is_string($needle) || is_int($needle) ? array_key_exists((string)$needle, $hay->items) : false;
        if ($hay instanceof JNamespace) return is_string($needle) && array_key_exists($needle, $hay->items);
        if (is_array($hay)) { foreach ($hay as $v) if (self::eq($v, $needle)) return true; return false; }
        if ($hay instanceof JUndefined) return false;   // (jinja2's Undefined iterates as empty)
        throw new TemplateError("argument of type '" . self::typeName($hay) . "' is not iterable");
    }

    public static function typeName(mixed $v): string
    {
        return match (true) {
            $v === null => 'NoneType', is_bool($v) => 'bool', is_int($v) => 'int', is_float($v) => 'float', is_string($v) => 'str',
            is_array($v) => 'list', $v instanceof JDict => 'dict', $v instanceof JUndefined => 'Undefined', $v instanceof JNamespace => 'Namespace', default => 'function',
        };
    }

    /** Python's str() */
    public static function str(mixed $v): string
    {
        if (is_string($v)) return $v;
        if ($v instanceof JUndefined) return '';
        return self::repr($v);
    }

    /** Python's repr() (str() for the items of lists and dicts) */
    public static function repr(mixed $v): string
    {
        if ($v === null) return 'None';
        if ($v === true) return 'True';
        if ($v === false) return 'False';
        if (is_int($v)) return (string)$v;
        if (is_float($v)) return self::float($v);
        if (is_string($v)) {
            $q = str_contains($v, "'") && !str_contains($v, '"') ? '"' : "'";
            $e = strtr($v, ['\\' => '\\\\', "\n" => '\\n', "\r" => '\\r', "\t" => '\\t']);
            return $q . ($q === "'" ? str_replace("'", "\\'", $e) : $e) . $q;
        }
        if (is_array($v)) return '[' . implode(', ', array_map([self::class, 'repr'], $v)) . ']';
        if ($v instanceof JDict) {
            $p = [];
            foreach ($v->items as $k => $x) $p[] = self::repr((string)$k) . ': ' . self::repr($x);
            return '{' . implode(', ', $p) . '}';
        }
        if ($v instanceof JNamespace) return '<Namespace ' . substr(self::repr(new JDict($v->items)), 1, -1) . '>';
        if ($v instanceof JUndefined) return '';
        return '<function>';
    }

    private static function float(float $v): string
    {
        if (is_nan($v)) return 'nan';
        if (is_infinite($v)) return $v > 0 ? 'inf' : '-inf';
        if ($v == floor($v) && abs($v) < 1e16) return sprintf('%.1f', $v);
        $s = json_encode($v, JSON_PRESERVE_ZERO_FRACTION);   // (the shortest round trip, as Python's repr)
        if (preg_match('/^(-?)(\d)(?:\.(\d+))?e([-+]?\d+)$/i', $s, $m)) {   // Python: 1e-05, 1.5e+20
            $exp = (int)$m[4];
            $frac = rtrim($m[3] ?? '', '0');
            return $m[1] . $m[2] . ($frac !== '' ? '.' . $frac : '') . 'e' . ($exp < 0 ? '-' : '+') . str_pad((string)abs($exp), 2, '0', STR_PAD_LEFT);
        }
        return $s;
    }

    /** json.dumps(ensure_ascii=False) with Python's separators (', ', ': '; ',' and ': ' with an indent) */
    public static function json(mixed $v, ?int $indent = null, ?array $sep = null, bool $sortKeys = false, int $level = 0): string
    {
        [$item, $kv] = $sep ?? ($indent === null ? [', ', ': '] : [',', ': ']);
        $nl = $indent === null ? '' : "\n" . str_repeat(' ', $indent * ($level + 1));
        $end = $indent === null ? '' : "\n" . str_repeat(' ', $indent * $level);
        if ($v instanceof JUndefined) throw new TemplateError('Object of type Undefined is not JSON serializable');
        if ($v === null) return 'null';
        if ($v === true) return 'true';
        if ($v === false) return 'false';
        if (is_int($v)) return (string)$v;
        if (is_float($v)) return is_nan($v) ? 'NaN' : (is_infinite($v) ? ($v > 0 ? 'Infinity' : '-Infinity') : self::float($v));
        if (is_string($v)) {
            return '"' . preg_replace_callback('/[\x00-\x1f"\\\\\x7f]/', fn($m) => match ($m[0]) {
                '"' => '\\"', '\\' => '\\\\', "\n" => '\\n', "\r" => '\\r', "\t" => '\\t', "\x08" => '\\b', "\f" => '\\f', "\x7f" => "\x7f",
                default => sprintf('\\u%04x', ord($m[0])),
            }, $v) . '"';
        }
        if (is_array($v)) {
            if ($v === []) return '[]';
            return '[' . $nl . implode($item . $nl, array_map(fn($x) => self::json($x, $indent, $sep, $sortKeys, $level + 1), $v)) . $end . ']';
        }
        if ($v instanceof JDict || $v instanceof JNamespace) {
            $items = $v->items;
            if ($items === []) return '{}';
            if ($sortKeys) ksort($items, SORT_STRING);
            $p = [];
            foreach ($items as $k => $x) $p[] = self::json((string)$k, null) . $kv . self::json($x, $indent, $sep, $sortKeys, $level + 1);
            return '{' . $nl . implode($item . $nl, $p) . $end . '}';
        }
        throw new TemplateError('Object of type ' . self::typeName($v) . ' is not JSON serializable');
    }

    private static function length(mixed $v): int
    {
        if (is_string($v)) return mb_strlen($v);
        if (is_array($v)) return count($v);
        if ($v instanceof JDict) return count($v->items);
        if ($v instanceof JUndefined) return 0;
        throw new TemplateError("object of type '" . self::typeName($v) . "' has no len()");
    }

    /** attribute access for filters' attribute= (a.b.c, or an index) */
    private function attrPath(mixed $v, string $path): mixed
    {
        foreach (explode('.', $path) as $p) $v = preg_match('/^\d+$/', $p) && is_array($v) ? ($v[(int)$p] ?? new JUndefined($p)) : $this->attr($v, $p);
        return $v;
    }

    private function filter(string $name, mixed $v, array $a, array $kw): mixed
    {
        switch ($name) {
            case 'trim': return self::strip(self::str($v), $a[0] ?? $kw['chars'] ?? null, 3);
            case 'tojson': return self::json($v, isset($a[0]) || isset($kw['indent']) ? (int)($a[0] ?? $kw['indent']) : null, isset($kw['separators']) ? $kw['separators'] : null, (bool)($kw['sort_keys'] ?? false));
            case 'length': case 'count': return self::length($v);
            case 'string': return self::str($v);
            case 'safe': case 'e': case 'escape': return $name === 'safe' ? $v : htmlspecialchars(self::str($v), ENT_QUOTES);
            case 'default': case 'd':
                $bool = (bool)($a[1] ?? $kw['boolean'] ?? false);
                return ($v instanceof JUndefined || ($bool && !self::truthy($v))) ? (array_key_exists(0, $a) ? $a[0] : (array_key_exists('default_value', $kw) ? $kw['default_value'] : '')) : $v;
            case 'items':
                if ($v instanceof JUndefined) return [];
                if (!$v instanceof JDict) throw new TemplateError('items: not a mapping');
                return array_map(null, array_map('strval', array_keys($v->items)), array_values($v->items)) ?: [];
            case 'dictsort':
                $items = $v instanceof JDict ? $v->items : [];
                $by = $a[1] ?? $kw['by'] ?? 'key';
                $cs = (bool)($a[0] ?? $kw['case_sensitive'] ?? false);
                $pairs = array_map(null, array_map('strval', array_keys($items)), array_values($items)) ?: [];
                usort($pairs, function ($x, $y) use ($by, $cs) { $p = $x[$by === 'value' ? 1 : 0]; $q = $y[$by === 'value' ? 1 : 0]; if (!$cs && is_string($p) && is_string($q)) { $p = mb_strtolower($p); $q = mb_strtolower($q); } return is_string($p) ? strcmp($p, $q) : $p <=> $q; });
                if ($a[2] ?? $kw['reverse'] ?? false) $pairs = array_reverse($pairs);
                return $pairs;
            case 'replace': return ($c = $a[2] ?? $kw['count'] ?? null) === null ? str_replace(self::str($a[0]), self::str($a[1]), self::str($v)) : self::replaceN(self::str($v), self::str($a[0]), self::str($a[1]), (int)$c);
            case 'upper': return mb_strtoupper(self::str($v));
            case 'lower': return mb_strtolower(self::str($v));
            case 'capitalize': $s = self::str($v); return mb_strtoupper(mb_substr($s, 0, 1)) . mb_strtolower(mb_substr($s, 1));
            case 'title': return mb_convert_case(self::str($v), MB_CASE_TITLE);
            case 'first': $l = self::iterable($v); return $l ? $l[0] : new JUndefined('first');
            case 'last': $l = self::iterable($v); return $l ? $l[count($l) - 1] : new JUndefined('last');
            case 'list': return self::iterable($v, true);
            case 'reverse': return is_string($v) ? implode('', array_reverse(mb_str_split($v))) : array_reverse(self::iterable($v));
            case 'join':
                $items = self::iterable($v, true);
                if (isset($a[1]) || isset($kw['attribute'])) $items = array_map(fn($x) => $this->attrPath($x, (string)($a[1] ?? $kw['attribute'])), $items);
                return implode(self::str($a[0] ?? $kw['d'] ?? ''), array_map([self::class, 'str'], $items));
            case 'map':
                $items = self::iterable($v, true);
                if (isset($kw['attribute'])) return array_map(fn($x) => ($r = $this->attrPath($x, (string)$kw['attribute'])) instanceof JUndefined && isset($kw['default']) ? $kw['default'] : $r, $items);
                $f = array_shift($a);
                return array_map(fn($x) => $this->filter((string)$f, $x, $a, $kw), $items);
            case 'select': case 'reject':
                $items = self::iterable($v, true);
                $t = array_shift($a);
                return array_values(array_filter($items, fn($x) => ($t === null ? self::truthy($x) : $this->test((string)$t, $x, $a)) === ($name === 'select')));
            case 'selectattr': case 'rejectattr':
                $items = self::iterable($v, true);
                $attr = (string)array_shift($a);
                $t = array_shift($a);
                return array_values(array_filter($items, fn($x) => ($t === null ? self::truthy($this->attrPath($x, $attr)) : $this->test((string)$t, $this->attrPath($x, $attr), $a)) === ($name === 'selectattr')));
            case 'unique':
                $out = [];
                foreach (self::iterable($v) as $x) { $dup = false; foreach ($out as $y) if (self::eq($x, $y)) { $dup = true; break; } if (!$dup) $out[] = $x; }
                return $out;
            case 'sort':
                $items = self::iterable($v);
                $attr = $kw['attribute'] ?? null;
                usort($items, function ($x, $y) use ($attr) { if ($attr !== null) { $x = $this->attrPath($x, (string)$attr); $y = $this->attrPath($y, (string)$attr); } return is_string($x) ? strcmp(mb_strtolower($x), mb_strtolower($y)) : $x <=> $y; });
                return ($a[0] ?? $kw['reverse'] ?? false) ? array_reverse($items) : $items;
            case 'sum': return array_sum(isset($kw['attribute']) ? array_map(fn($x) => $this->attrPath($x, (string)$kw['attribute']), self::iterable($v)) : self::iterable($v)) + ($kw['start'] ?? 0);
            case 'min': $l = self::iterable($v); return $l ? min($l) : new JUndefined('min');
            case 'max': $l = self::iterable($v); return $l ? max($l) : new JUndefined('max');
            case 'int': return is_numeric($v) ? (int)$v : (int)($a[0] ?? 0);
            case 'float': return is_numeric($v) ? (float)$v : (float)($a[0] ?? 0.0);
            case 'abs': self::num($v, 'abs'); return abs($v);
            case 'round': $p = (int)($a[0] ?? 0); return round((float)$v, $p);
            case 'wordcount': return count(preg_split('/\s+/u', trim(self::str($v)), -1, PREG_SPLIT_NO_EMPTY));
            case 'indent':
                $w = $a[0] ?? $kw['width'] ?? 4; $pad = is_string($w) ? $w : str_repeat(' ', (int)$w);
                $first = (bool)($a[1] ?? $kw['first'] ?? false); $blank = (bool)($a[2] ?? $kw['blank'] ?? false);
                $lines = explode("\n", self::str($v));
                foreach ($lines as $i => $l) if (($i > 0 || $first) && ($blank || trim($l) !== '')) $lines[$i] = $pad . $l;
                return implode("\n", $lines);
            case 'format': return self::percent(self::str($v), $a);
            case 'batch':
                $chunks = array_chunk(self::iterable($v), (int)$a[0]);
                if (isset($a[1]) && $chunks) while (count($chunks[count($chunks) - 1]) < (int)$a[0]) $chunks[count($chunks) - 1][] = $a[1];
                return $chunks;
        }
        throw new TemplateError("No filter named '$name'");
    }

    private function test(string $name, mixed $v, array $a): bool
    {
        return match ($name) {
            'defined' => !$v instanceof JUndefined,
            'undefined' => $v instanceof JUndefined,
            'none' => $v === null,
            'string' => is_string($v),
            'number' => (is_int($v) || is_float($v)) && !is_bool($v),
            'integer' => is_int($v),
            'float' => is_float($v),
            'boolean' => is_bool($v),
            'true' => $v === true,
            'false' => $v === false,
            'mapping' => $v instanceof JDict,
            'iterable' => is_array($v) || is_string($v) || $v instanceof JDict,
            'sequence' => is_array($v) || is_string($v) || $v instanceof JDict,
            'callable' => $v instanceof JCallable,
            'odd' => is_int($v) && $v % 2 !== 0,
            'even' => is_int($v) && $v % 2 === 0,
            'divisibleby' => is_int($v) && $v % (int)$a[0] === 0,
            'in' => self::contains($a[0], $v),
            'eq', 'equalto', '==' => self::eq($v, $a[0]),
            'ne', '!=' => !self::eq($v, $a[0]),
            'lt', 'lessthan', '<' => self::compare('<', $v, $a[0]),
            'le', '<=' => self::compare('<=', $v, $a[0]),
            'gt', 'greaterthan', '>' => self::compare('>', $v, $a[0]),
            'ge', '>=' => self::compare('>=', $v, $a[0]),
            'sameas' => $v === $a[0],
            'lower' => is_string($v) && mb_strtolower($v) === $v,
            'upper' => is_string($v) && mb_strtoupper($v) === $v,
            'startingwith' => is_string($v) && str_starts_with($v, (string)$a[0]),
            default => throw new TemplateError("No test named '$name'"),
        };
    }

    /** strftime() of the formats templates use (%d %b %Y %B %m %y %H %M %S %A %a %j %%) */
    private static function strftime(string $f, \DateTimeImmutable $t): string
    {
        return preg_replace_callback('/%([a-zA-Z%])/', fn($m) => match ($m[1]) {
            'd' => $t->format('d'), 'b' => $t->format('M'), 'B' => $t->format('F'), 'Y' => $t->format('Y'), 'y' => $t->format('y'), 'm' => $t->format('m'),
            'H' => $t->format('H'), 'M' => $t->format('i'), 'S' => $t->format('s'), 'A' => $t->format('l'), 'a' => $t->format('D'), 'j' => sprintf('%03d', (int)$t->format('z') + 1),
            'e' => $t->format('j'), '%' => '%', default => $m[0],
        }, $f);
    }
}
