<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\chat;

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
